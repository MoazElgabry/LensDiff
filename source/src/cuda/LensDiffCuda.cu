#include "LensDiffCuda.h"
#include "LensDiffCudaVkFFT.h"

#include "../core/LensDiffApertureImage.h"
#include "../core/LensDiffCpuReference.h"
#include "../core/LensDiffDiagnostics.h"
#include "../core/LensDiffPhase.h"
#include "../core/LensDiffSpectrum.h"

#include <cuda_runtime.h>
#include <cufft.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace {

constexpr float kPi = 3.14159265358979323846f;
constexpr float kGray18 = 0.18f;
constexpr float kMinimumSelectedCoreFloor = 0.2f;
constexpr float kZernikeDefocusNorm = 1.7320508075688772f;
constexpr float kZernikeAstigNorm = 2.4494897427831781f;
constexpr float kZernikeComaNorm = 2.8284271247461901f;
constexpr float kZernikeSphericalNorm = 2.2360679774997898f;
constexpr float kZernikeTrefoilNorm = 2.8284271247461901f;
constexpr float kZernikeSecondaryAstigNorm = 3.1622776601683795f;
constexpr float kZernikeQuadrafoilNorm = 3.1622776601683795f;
constexpr float kZernikeSecondaryComaNorm = 3.4641016151377544f;

// Recycles freed device blocks so per-frame locals (source planes,
// selection masks, effect buffers, ...) reuse the same addresses next frame.
// Previous code called cudaMalloc/cudaFree for every local buffer in
// RunLensDiffCuda, which cost ~20 ms/frame at 4K and rebuilt the driver
// spectrum each frame because the pointers moved. The pool is capped and
// falls back to evict/free when over budget.
struct CudaBufferPool {
    // Large per-zone FFT kernel stacks (256-513 MiB) live in the scratch
    // cache and are rarely freed/reused through this exact-size pool. If
    // they enter the bounded pool they can evict/crowd every small block
    // list, forcing per-frame cudaFree/cudaMalloc churn for the ~33 MiB
    // planes. Keep the pool for the frequently recycled smaller buffers.
    static constexpr std::size_t kMaxCacheableBlockBytes = 128ULL * 1024ULL * 1024ULL;

    std::mutex mutex;
    std::map<std::pair<int, std::size_t>, std::vector<void*>> freeLists;
    std::size_t cachedBytes = 0;
    std::size_t maxBytes = 2048ULL * 1024ULL * 1024ULL;

    CudaBufferPool() {
        if (const char* env = std::getenv("LENSDIFF_CUDA_BUFFER_POOL_MB")) {
            const int mb = std::atoi(env);
            if (mb > 0) {
                maxBytes = static_cast<std::size_t>(mb) * 1024ULL * 1024ULL;
            }
        }
    }

    void* acquire(int device, std::size_t bytes) {
        std::lock_guard<std::mutex> lock(mutex);
        auto key = std::make_pair(device, bytes);
        auto it = freeLists.find(key);
        if (it != freeLists.end() && !it->second.empty()) {
            void* ptr = it->second.back();
            it->second.pop_back();
            cachedBytes -= bytes;
            return ptr;
        }
        return nullptr;
    }

    void release(int device, std::size_t bytes, void* ptr) {
        if (ptr == nullptr) {
            return;
        }
        if (bytes > kMaxCacheableBlockBytes) {
            cudaFree(ptr);
            return;
        }
        std::lock_guard<std::mutex> lock(mutex);
        if (bytes <= maxBytes && cachedBytes + bytes <= maxBytes) {
            freeLists[std::make_pair(device, bytes)].push_back(ptr);
            cachedBytes += bytes;
            return;
        }
        cudaFree(ptr);
    }

    bool evictOne(int device, std::size_t minBytes) {
        std::lock_guard<std::mutex> lock(mutex);
        auto best = freeLists.end();
        for (auto it = freeLists.begin(); it != freeLists.end(); ++it) {
            if (it->first.first != device || it->second.empty() ||
                it->first.second < minBytes) {
                continue;
            }
            if (best == freeLists.end() || it->first.second > best->first.second) {
                best = it;
            }
        }
        if (best == freeLists.end()) {
            return false;
        }
        void* ptr = best->second.back();
        best->second.pop_back();
        cachedBytes -= best->first.second;
        cudaFree(ptr);
        return true;
    }

    void clear() {
        std::map<std::pair<int, std::size_t>, std::vector<void*>> retired;
        {
            std::lock_guard<std::mutex> lock(mutex);
            retired.swap(freeLists);
            cachedBytes = 0;
        }
        if (retired.empty()) {
            return;
        }
        int previousDevice = -1;
        const bool hadDevice = cudaGetDevice(&previousDevice) == cudaSuccess;
        int activeDevice = hadDevice ? previousDevice : -1;
        for (auto& entry : retired) {
            const int device = entry.first.first;
            if (device >= 0 && device != activeDevice) {
                if (cudaSetDevice(device) == cudaSuccess) {
                    activeDevice = device;
                }
            }
            for (void* ptr : entry.second) {
                if (ptr != nullptr) {
                    cudaFree(ptr);
                }
            }
        }
        if (hadDevice && previousDevice >= 0) {
            cudaSetDevice(previousDevice);
        }
    }
};

std::atomic<bool> gLensDiffCudaCacheTrimRequested {false};

CudaBufferPool& sharedCudaBufferPool() {
    // Intentionally leaked: avoids cudaFree during DLL/static teardown
    // after the CUDA context may already be gone.
    static CudaBufferPool* pool = new CudaBufferPool();
    return *pool;
}

template <typename T>
struct DeviceBuffer {
    T* ptr = nullptr;
    std::size_t count = 0;
    int device = -1;

    DeviceBuffer() = default;
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    DeviceBuffer(DeviceBuffer&& other) noexcept
        : ptr(other.ptr), count(other.count), device(other.device) {
        other.ptr = nullptr;
        other.count = 0;
        other.device = -1;
    }

    DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
        if (this != &other) {
            release();
            ptr = other.ptr;
            count = other.count;
            device = other.device;
            other.ptr = nullptr;
            other.count = 0;
            other.device = -1;
        }
        return *this;
    }

    ~DeviceBuffer() { release(); }

    bool allocate(std::size_t newCount) {
        if (newCount == 0) {
            release();
            return true;
        }
        if (ptr != nullptr && count == newCount) {
            return true;
        }
        release();
        int currentDevice = 0;
        if (cudaGetDevice(&currentDevice) != cudaSuccess) {
            currentDevice = 0;
        }
        const std::size_t bytes = newCount * sizeof(T);
        CudaBufferPool& pool = sharedCudaBufferPool();
        ptr = static_cast<T*>(pool.acquire(currentDevice, bytes));
        if (ptr == nullptr) {
            if (cudaMalloc(&ptr, bytes) != cudaSuccess) {
                ptr = nullptr;
                while (pool.evictOne(currentDevice, 1) && cudaMalloc(&ptr, bytes) != cudaSuccess) {
                    ptr = nullptr;
                }
                if (ptr == nullptr) {
                    count = 0;
                    device = -1;
                    return false;
                }
            }
        }
        count = newCount;
        device = currentDevice;
        return true;
    }

    void release() {
        if (ptr != nullptr) {
            sharedCudaBufferPool().release(device, count * sizeof(T), ptr);
            ptr = nullptr;
            count = 0;
            device = -1;
        }
    }
};

// Device-resident finalized PSF kernel state owned by a cache's
// LensDiffKernel::backendResident shared_ptr. All entries of a batched
// finalize share one DeviceBuffer allocation via shared_ptr storage.
struct CudaResidentKernelState {
    std::shared_ptr<DeviceBuffer<float>> storage;
    const float* ptr = nullptr;
    std::size_t count = 0;
    std::uint64_t sampledHash = 0;
};

const CudaResidentKernelState* cudaResidentKernelState(const LensDiffKernel& kernel) {
    if (!kernel.backendResident) {
        return nullptr;
    }
    return static_cast<const CudaResidentKernelState*>(kernel.backendResident.get());
}

std::size_t cudaKernelValueCount(const LensDiffKernel& kernel) {
    if (const CudaResidentKernelState* state = cudaResidentKernelState(kernel)) {
        return state->count;
    }
    return kernel.values.size();
}

const float* cudaKernelDeviceValues(const LensDiffKernel& kernel) {
    if (const CudaResidentKernelState* state = cudaResidentKernelState(kernel)) {
        return state->ptr;
    }
    return nullptr;
}

// Pageable cudaMemcpyAsync staging goes through a driver bounce buffer
// and throttles the PSF kernel readbacks to a few GB/s. A reused pinned
// staging buffer lets the copies run at PCIe speed and is then memcpy'd
// into the host vectors.
struct PinnedHostBuffer {
    float* ptr = nullptr;
    std::size_t capacity = 0;

    PinnedHostBuffer() = default;
    ~PinnedHostBuffer() { release(); }
    PinnedHostBuffer(const PinnedHostBuffer&) = delete;
    PinnedHostBuffer& operator=(const PinnedHostBuffer&) = delete;

    bool allocate(std::size_t count) {
        if (count == 0) {
            release();
            return true;
        }
        if (ptr != nullptr && capacity >= count) {
            return true;
        }
        release();
        if (cudaMallocHost(reinterpret_cast<void**>(&ptr), count * sizeof(float)) != cudaSuccess) {
            ptr = nullptr;
            capacity = 0;
            return false;
        }
        capacity = count;
        return true;
    }

    void release() {
        if (ptr != nullptr) {
            cudaFreeHost(ptr);
            ptr = nullptr;
            capacity = 0;
        }
    }
};

struct PackedHostImage {
    int width = 0;
    int height = 0;
    std::vector<float> pixels;
};

struct PlaneSet {
    DeviceBuffer<float> r;
    DeviceBuffer<float> g;
    DeviceBuffer<float> b;
};

struct SpectralPlaneSet {
    std::array<DeviceBuffer<float>, kLensDiffMaxSpectralBins> bins;
};

struct SpectralMapConfigGpu {
    int binCount = 0;
    float naturalMatrix[kLensDiffMaxSpectralBins * 3] = {0.0f};
    float styleMatrix[kLensDiffMaxSpectralBins * 3] = {0.0f};
};

struct KernelStatsHost {
    std::vector<float> sums;
    std::vector<int> counts;
    std::vector<float> ringEnergy;
    std::vector<float> ringPeak;
};

enum class CudaPlanLayoutKind : int {
    Single2D = 0,
    Batched2D = 1,
};

enum class CudaFftBackend : int {
    CuFFT = 0,
    VkFFT = 1,
};

enum class CudaFftSubsystem : int {
    GlobalRender = 0,
    PsfBank = 1,
    FieldRender = 2,
};

enum class CudaFftPolicy : int {
    Auto = 0,
    Legacy = 1,
    VkFFTFirst = 2,
};

enum class CudaFftBackendOverride : int {
    Default = 0,
    CuFFT = 1,
    VkFFT = 2,
};

struct CudaSubsystemFftStats {
    std::string requested = "default";
    std::string effective = "none";
    std::string fallback;
    int cufftPlanCacheHits = 0;
    int cufftPlanCacheMisses = 0;
    int vkfftPlanCacheHits = 0;
    int vkfftPlanCacheMisses = 0;
    double vkfftCompileInitMs = 0.0;
    std::size_t maxPlanWorkBytes = 0;
};

struct CudaPlanKey {
    int width = 0;
    int height = 0;
    int batchCount = 0;
    int layoutKind = 0;

    bool operator==(const CudaPlanKey& other) const {
        return width == other.width &&
               height == other.height &&
               batchCount == other.batchCount &&
               layoutKind == other.layoutKind;
    }
};

struct CudaPlanKeyHasher {
    std::size_t operator()(const CudaPlanKey& key) const noexcept {
        std::size_t hash = static_cast<std::size_t>(key.width);
        hash = hash * 1315423911u + static_cast<std::size_t>(key.height);
        hash = hash * 2654435761u + static_cast<std::size_t>(key.batchCount);
        hash = hash * 2246822519u + static_cast<std::size_t>(key.layoutKind);
        return hash;
    }
};

struct CudaPsfBuildContext {
    DeviceBuffer<float> rawPsf;
    DeviceBuffer<float> shiftedIntensity;
    DeviceBuffer<cufftComplex> rawSpectrum;
    DeviceBuffer<float> baseKernel;
    DeviceBuffer<float> meanKernel;
    DeviceBuffer<float> shapedKernel;
    DeviceBuffer<float> structureKernel;
    DeviceBuffer<float> ringSums;
    DeviceBuffer<int> ringCounts;
    DeviceBuffer<float> ringEnergy;
    DeviceBuffer<float> ringPeak;
    DeviceBuffer<float> cropCore;
    DeviceBuffer<float> cropFull;
    DeviceBuffer<float> cropStructure;
    DeviceBuffer<float> reductionScalarA;
    DeviceBuffer<float> reductionScalarB;
    DeviceBuffer<float> scalarScale;
    DeviceBuffer<float> tripleSums;
    DeviceBuffer<float> tripleScales;
    DeviceBuffer<float> totalEnergy;
    DeviceBuffer<float> globalPeak;
    PinnedHostBuffer pinnedCore;
    PinnedHostBuffer pinnedFull;
    PinnedHostBuffer pinnedStructure;
};

struct PersistentCudaPlanRepository {
    struct PlanEntry {
        cufftHandle handle = 0;
        DeviceBuffer<unsigned char> workspace;
        std::size_t workBytes = 0;
        bool inUse = false;
        std::uint64_t stamp = 0;
        cudaEvent_t readyEvent = nullptr;

        ~PlanEntry() {
            if (handle != 0) {
                cufftDestroy(handle);
                handle = 0;
            }
            if (readyEvent != nullptr) {
                cudaEventDestroy(readyEvent);
                readyEvent = nullptr;
            }
        }
    };

    std::mutex mutex;
    std::unordered_map<CudaPlanKey, std::vector<std::unique_ptr<PlanEntry>>, CudaPlanKeyHasher> entries;
    std::size_t totalWorkBytes = 0;
    std::uint64_t nextStamp = 0;
};

struct CudaPlanLease {
    PersistentCudaPlanRepository* repository = nullptr;
    PersistentCudaPlanRepository::PlanEntry* entry = nullptr;
    cufftHandle standaloneHandle = 0;
    cudaStream_t releaseStream = nullptr;

    CudaPlanLease() = default;
    CudaPlanLease(const CudaPlanLease&) = delete;
    CudaPlanLease& operator=(const CudaPlanLease&) = delete;

    CudaPlanLease(CudaPlanLease&& other) noexcept
        : repository(other.repository),
          entry(other.entry),
          standaloneHandle(other.standaloneHandle),
          releaseStream(other.releaseStream) {
        other.repository = nullptr;
        other.entry = nullptr;
        other.standaloneHandle = 0;
        other.releaseStream = nullptr;
    }

    CudaPlanLease& operator=(CudaPlanLease&& other) noexcept {
        if (this != &other) {
            release();
            repository = other.repository;
            entry = other.entry;
            standaloneHandle = other.standaloneHandle;
            releaseStream = other.releaseStream;
            other.repository = nullptr;
            other.entry = nullptr;
            other.standaloneHandle = 0;
            other.releaseStream = nullptr;
        }
        return *this;
    }

    ~CudaPlanLease() { release(); }

    cufftHandle handle() const { return entry != nullptr ? entry->handle : standaloneHandle; }
    std::size_t workBytes() const { return entry != nullptr ? entry->workBytes : 0; }

    void release() {
        if (standaloneHandle != 0) {
            cufftDestroy(standaloneHandle);
            standaloneHandle = 0;
        }
        if (repository == nullptr || entry == nullptr) {
            releaseStream = nullptr;
            return;
        }
        if (entry->readyEvent != nullptr && releaseStream != nullptr) {
            cudaEventRecord(entry->readyEvent, releaseStream);
        }
        std::lock_guard<std::mutex> lock(repository->mutex);
        entry->inUse = false;
        repository = nullptr;
        entry = nullptr;
        releaseStream = nullptr;
    }
};

struct CudaFftPlanLease {
    CudaFftBackend backend = CudaFftBackend::CuFFT;
    CudaPlanLease cufftLease;
    LensDiffCudaVkFFTPlanLease vkfftLease;

    CudaFftPlanLease() = default;
    CudaFftPlanLease(const CudaFftPlanLease&) = delete;
    CudaFftPlanLease& operator=(const CudaFftPlanLease&) = delete;

    CudaFftPlanLease(CudaFftPlanLease&&) noexcept = default;
    CudaFftPlanLease& operator=(CudaFftPlanLease&&) noexcept = default;

    void release() {
        cufftLease.release();
        vkfftLease.release();
    }

    std::size_t workBytes() const {
        return backend == CudaFftBackend::VkFFT ? vkfftLease.workBytes() : cufftLease.workBytes();
    }
};

struct CudaRenderTimingBreakdown {
    double psfBankMs = 0.0;
    double sourceFftMs = 0.0;
    double kernelFftMs = 0.0;
    double convolutionMs = 0.0;
    double fieldZonesMs = 0.0;
    double scatterMs = 0.0;
    double creativeFringeMs = 0.0;
    double nativeResampleMs = 0.0;
    double compositeMs = 0.0;
    double outputCopyMs = 0.0;
    int rgbSourceCacheHits = 0;
    int rgbSourceCacheMisses = 0;
    int scalarSourceCacheHits = 0;
    int scalarSourceCacheMisses = 0;
    int kernelCacheHits = 0;
    int kernelCacheMisses = 0;
    int cufftPlanCacheHits = 0;
    int cufftPlanCacheMisses = 0;
    int vkfftPlanCacheHits = 0;
    int vkfftPlanCacheMisses = 0;
    int fieldZoneBatchDepth = 0;
    int hostSyncCount = 0;
    std::size_t maxPlanWorkBytes = 0;
    double vkfftCompileInitMs = 0.0;
    std::uint64_t fieldScratchEstimateBytes = 0;
    std::uint64_t fieldKeyHash = 0;
    std::uint64_t psfKeyHash = 0;
    double validationMs = 0.0;
    float validationEffectMaxAbs = 0.0f;
    float validationCoreMaxAbs = 0.0f;
    float validationStructureMaxAbs = 0.0f;
    bool validationEnabled = false;
    bool validationRan = false;
    bool validationReferenceLegacy = false;
    std::string validationNote;
    std::string fieldBranch;
    std::string fieldWeightSpace;
    std::string fftPolicy = "vkfft-first";
    std::string fftRequested = "vkfft";
    std::string fftEffective = "vkfft";
    std::string fftFallbackNote;
    CudaSubsystemFftStats globalFft;
    CudaSubsystemFftStats psfFft;
    CudaSubsystemFftStats fieldFft;
};

struct CudaRenderContext {
    cudaStream_t stream = nullptr;
    PersistentCudaPlanRepository* planRepository = nullptr;
    CudaRenderTimingBreakdown* timing = nullptr;
    std::string* error = nullptr;
};

std::uint64_t hashBytesFnv1a64(const void* data, std::size_t byteCount) {
    const auto* bytes = static_cast<const std::uint8_t*>(data);
    std::uint64_t hash = 1469598103934665603ull;
    for (std::size_t index = 0; index < byteCount; ++index) {
        hash ^= static_cast<std::uint64_t>(bytes[index]);
        hash *= 1099511628211ull;
    }
    return hash;
}

std::uint64_t sampledKernelValueHash(const LensDiffKernel& kernel) {
    if (kernel.backendResident) {
        return kernel.backendResidentHash;
    }
    // Sampled hash spread over the whole kernel. Sampling only the
    // first/last bytes collided because tapered PSF borders are zero:
    // any two kernels with the same size then hashed identically and
    // phase-slider edits could reuse a stale cached spectrum.
    std::uint64_t valueHash = 1469598103934665603ull;
    const auto mix = [&valueHash](std::uint64_t value) {
        valueHash ^= value;
        valueHash *= 1099511628211ull;
    };
    const std::size_t count = kernel.values.size();
    mix(static_cast<std::uint64_t>(count));
    mix(static_cast<std::uint64_t>(static_cast<std::uint32_t>(kernel.size)));
    if (count == 0) {
        return valueHash;
    }
    constexpr std::size_t kMaxSamples = 16384U;
    const std::size_t stride = std::max<std::size_t>(1U, count / kMaxSamples);
    for (std::size_t i = 0; i < count; i += stride) {
        std::uint32_t bits = 0U;
        std::memcpy(&bits, &kernel.values[i], sizeof(bits));
        mix(static_cast<std::uint64_t>(bits));
    }
    std::uint32_t tailBits = 0U;
    std::memcpy(&tailBits, &kernel.values[count - 1U], sizeof(tailBits));
    mix(static_cast<std::uint64_t>(tailBits));
    return valueHash;
}

std::string persistentKernelSpectrumCacheKey(const std::string& cacheNamespace,
                                             int deviceId,
                                             const LensDiffKernel& kernel,
                                             int paddedWidth,
                                             int paddedHeight) {
    const std::uint64_t valueHash = sampledKernelValueHash(kernel);
    return cacheNamespace + ":" +
           std::to_string(deviceId) + ":" +
           std::to_string(kernel.size) + ":" +
           std::to_string(cudaKernelValueCount(kernel)) + ":" +
           std::to_string(paddedWidth) + "x" + std::to_string(paddedHeight) + ":" +
           std::to_string(static_cast<unsigned long long>(valueHash));
}

template <typename T>
struct CudaScratchEntry {
    DeviceBuffer<T> buffer;
    std::size_t bytes = 0;
    std::uint64_t generation = 0;
    std::uint64_t stamp = 0;
};

struct CudaPlaneSetScratchEntry {
    PlaneSet set;
    std::size_t bytes = 0;
    std::uint64_t generation = 0;
    std::uint64_t stamp = 0;
};

struct PersistentCudaKernelSpectrumCache {
    struct Entry {
        std::shared_ptr<DeviceBuffer<cufftComplex>> spectrum;
        std::size_t bytes = 0;
        std::uint64_t stamp = 0;
        cudaEvent_t readyEvent = nullptr;

        Entry() = default;
        Entry(const Entry&) = delete;
        Entry& operator=(const Entry&) = delete;

        Entry(Entry&& other) noexcept
            : spectrum(std::move(other.spectrum)),
              bytes(other.bytes),
              stamp(other.stamp),
              readyEvent(other.readyEvent) {
            other.bytes = 0;
            other.stamp = 0;
            other.readyEvent = nullptr;
        }

        Entry& operator=(Entry&& other) noexcept {
            if (this != &other) {
                release();
                spectrum = std::move(other.spectrum);
                bytes = other.bytes;
                stamp = other.stamp;
                readyEvent = other.readyEvent;
                other.bytes = 0;
                other.stamp = 0;
                other.readyEvent = nullptr;
            }
            return *this;
        }

        ~Entry() { release(); }

        void release() {
            if (readyEvent != nullptr) {
                cudaEventDestroy(readyEvent);
                readyEvent = nullptr;
            }
        }
    };

    std::mutex mutex;
    std::unordered_map<std::string, Entry> entries;
    std::size_t totalBytes = 0;
    std::uint64_t nextStamp = 0;
};

PersistentCudaKernelSpectrumCache& persistentCudaKernelSpectrumCache() {
    static PersistentCudaKernelSpectrumCache cache;
    return cache;
}

PersistentCudaPlanRepository& persistentCudaPlanRepository() {
    static PersistentCudaPlanRepository repository;
    return repository;
}

void trimPersistentCudaKernelSpectrumCache() {
    PersistentCudaKernelSpectrumCache& cache = persistentCudaKernelSpectrumCache();
    decltype(cache.entries) retired;
    {
        std::lock_guard<std::mutex> lock(cache.mutex);
        retired.swap(cache.entries);
        cache.totalBytes = 0;
    }
    // Retired entries destruct outside the lock; active renders keep their
    // shared_ptr references alive until they finish.
}

void trimPersistentCudaPlanRepository() {
    PersistentCudaPlanRepository& repository = persistentCudaPlanRepository();
    std::vector<std::unique_ptr<PersistentCudaPlanRepository::PlanEntry>> retired;
    {
        std::lock_guard<std::mutex> lock(repository.mutex);
        for (auto it = repository.entries.begin(); it != repository.entries.end();) {
            auto& pool = it->second;
            for (auto entryIt = pool.begin(); entryIt != pool.end();) {
                if (*entryIt && !(*entryIt)->inUse) {
                    repository.totalWorkBytes -= (*entryIt)->workBytes;
                    retired.push_back(std::move(*entryIt));
                    entryIt = pool.erase(entryIt);
                } else {
                    ++entryIt;
                }
            }
            if (pool.empty()) {
                it = repository.entries.erase(it);
            } else {
                ++it;
            }
        }
    }
    retired.clear();
}

bool LensDiffCudaFieldValidateEnabled() {
    const char* value = std::getenv("LENSDIFF_CUDA_FIELD_VALIDATE");
    if (value == nullptr || *value == '\0') {
        return false;
    }
    const std::string text(value);
    return text != "0" && text != "false" && text != "FALSE" && text != "off" && text != "OFF";
}

bool LensDiffCudaUseFrameWeightSpace() {
    const char* value = std::getenv("LENSDIFF_CUDA_FIELD_WEIGHT_SPACE");
    if (value == nullptr || *value == '\0') {
        return true;
    }
    const std::string text(value);
    if (text == "working" || text == "WORKING" || text == "Working") {
        return false;
    }
    return true;
}

bool LensDiffCudaExperimentalTiledFieldEnabled() {
    const char* value = std::getenv("LENSDIFF_CUDA_FIELD_TILED");
    if (value == nullptr || *value == '\0') {
        return false;
    }
    const std::string text(value);
    return text != "0" && text != "false" && text != "FALSE" && text != "off" && text != "OFF";
}

bool LensDiffCudaExperimentalStackedFieldEnabled(LensDiffSpectralMode spectralMode) {
    const char* value = std::getenv("LENSDIFF_CUDA_FIELD_STACKED");
    if (value != nullptr && *value != '\0') {
        const std::string text(value);
        return text != "0" && text != "false" && text != "FALSE" && text != "off" && text != "OFF";
    }
    // Stacked execution measured faster than per-zone legacy for Mono
    // (FHD 34 vs 78 ms, UHD 168 vs 333 ms, parity ~1e-6), but spectral
    // modes pay a max-kernel padding penalty that cancels the batching
    // win at FHD (89 vs 64 ms), so they stay on legacy by default.
    return spectralMode == LensDiffSpectralMode::Mono;
}

bool LensDiffCudaPersistentKernelCacheEnabled() {
    const char* value = std::getenv("LENSDIFF_CUDA_PERSISTENT_KERNEL_CACHE");
    if (value == nullptr || *value == '\0') {
        return false;
    }
    const std::string text(value);
    return text != "0" && text != "false" && text != "FALSE" && text != "off" && text != "OFF";
}

bool LensDiffCudaBatchedFieldCacheEnabled() {
    const char* value = std::getenv("LENSDIFF_CUDA_BATCHED_FIELD_CACHE");
    if (value == nullptr || *value == '\0') {
        return false;
    }
    const std::string text(value);
    return text != "0" && text != "false" && text != "FALSE" && text != "off" && text != "OFF";
}

std::uint64_t hashStringFnv1a64(const std::string& text) {
    return hashBytesFnv1a64(text.data(), text.size());
}

template <typename T>
void hashAppendValue(std::ostringstream& os, const T& value) {
    if constexpr (std::is_enum_v<T>) {
        os << static_cast<int>(value) << '|';
    } else {
        os << value << '|';
    }
}

std::uint64_t diagnosticFieldKeyHash(const LensDiffFieldKey& key) {
    std::ostringstream os;
    hashAppendValue(os, key.phaseFieldStrength);
    hashAppendValue(os, key.phaseFieldEdgeBias);
    hashAppendValue(os, key.phaseFieldDefocus);
    hashAppendValue(os, key.phaseFieldAstigRadial);
    hashAppendValue(os, key.phaseFieldAstigTangential);
    hashAppendValue(os, key.phaseFieldComaRadial);
    hashAppendValue(os, key.phaseFieldComaTangential);
    hashAppendValue(os, key.phaseFieldSpherical);
    hashAppendValue(os, key.phaseFieldTrefoilRadial);
    hashAppendValue(os, key.phaseFieldTrefoilTangential);
    hashAppendValue(os, key.phaseFieldSecondaryAstigRadial);
    hashAppendValue(os, key.phaseFieldSecondaryAstigTangential);
    hashAppendValue(os, key.phaseFieldQuadrafoilRadial);
    hashAppendValue(os, key.phaseFieldQuadrafoilTangential);
    hashAppendValue(os, key.phaseFieldSecondaryComaRadial);
    hashAppendValue(os, key.phaseFieldSecondaryComaTangential);
    return hashStringFnv1a64(os.str());
}

std::uint64_t diagnosticPsfKeyHash(const LensDiffPsfBankKey& key) {
    std::ostringstream os;
    hashAppendValue(os, key.apertureMode);
    hashAppendValue(os, key.apodizationMode);
    hashAppendValue(os, key.spectralMode);
    hashAppendValue(os, key.bladeCount);
    hashAppendValue(os, key.vaneCount);
    hashAppendValue(os, key.pupilResolution);
    hashAppendValue(os, key.frameShortSidePx);
    hashAppendValue(os, key.maxKernelRadiusPx);
    hashAppendValue(os, key.customAperturePath);
    hashAppendValue(os, key.customApertureNormalize);
    hashAppendValue(os, key.customApertureInvert);
    hashAppendValue(os, key.roundness);
    hashAppendValue(os, key.rotationDeg);
    hashAppendValue(os, key.centralObstruction);
    hashAppendValue(os, key.vaneThickness);
    hashAppendValue(os, key.diffractionScalePx);
    hashAppendValue(os, key.anisotropyEmphasis);
    hashAppendValue(os, key.phaseDefocus);
    hashAppendValue(os, key.phaseAstigmatism0);
    hashAppendValue(os, key.phaseAstigmatism45);
    hashAppendValue(os, key.phaseComaX);
    hashAppendValue(os, key.phaseComaY);
    hashAppendValue(os, key.phaseSpherical);
    hashAppendValue(os, key.phaseTrefoilX);
    hashAppendValue(os, key.phaseTrefoilY);
    hashAppendValue(os, key.phaseSecondaryAstigmatism0);
    hashAppendValue(os, key.phaseSecondaryAstigmatism45);
    hashAppendValue(os, key.phaseQuadrafoil0);
    hashAppendValue(os, key.phaseQuadrafoil45);
    hashAppendValue(os, key.phaseSecondaryComaX);
    hashAppendValue(os, key.phaseSecondaryComaY);
    hashAppendValue(os, key.pupilDecenterX);
    hashAppendValue(os, key.pupilDecenterY);
    hashAppendValue(os, key.chromaticFocus);
    hashAppendValue(os, key.chromaticSpread);
    return hashStringFnv1a64(os.str());
}

enum class FieldEffectKind : int {
    Full = 0,
    Core = 1,
    Structure = 2,
};

struct FieldZoneBatchPlan {
    std::vector<const LensDiffFieldZoneCache*> zones;
    LensDiffFieldKey fieldKey {};
    bool canonical3x3 = false;
};

struct FieldZoneSpectrumStacks {
    int paddedWidth = 0;
    int paddedHeight = 0;
    int zoneCount = 0;
    int spectralBinCount = 0;
    FieldEffectKind effectKind = FieldEffectKind::Full;
    DeviceBuffer<cufftComplex> spectrumStack;
    std::uint64_t stamp = 0;  // LRU stamp for the persistent cache
};

struct StackImageParamsCuda {
    int pixelCount = 0;
    int stackDepth = 0;
};

struct ZonePlaneStackParamsCuda {
    int pixelCount = 0;
    int zoneCount = 0;
    int binCount = 0;
};

struct ZonePlaneAccumulateParamsCuda {
    int pixelCount = 0;
    int zoneCount = 0;
    int binCount = 0;
    int binIndex = 0;
};

struct PupilRasterParamsCuda {
    int size = 0;
    int apertureMode = 0;
    int apodizationMode = 0;
    int bladeCount = 0;
    int vaneCount = 0;
    int customWidth = 0;
    int customHeight = 0;
    float roundness = 0.0f;
    float rotationRad = 0.0f;
    float outerRadius = 0.86f;
    float centralObstruction = 0.0f;
    float vaneThickness = 0.0f;
    float pupilDecenterX = 0.0f;
    float pupilDecenterY = 0.0f;
    float fitHalfWidth = 1.0f;
    float fitHalfHeight = 1.0f;
    float starInnerRadiusRatio = 0.5f;
};

struct PhaseRasterParamsCuda {
    int size = 0;
    int hasPhase = 0;
    float rotationRad = 0.0f;
    float outerRadius = 0.86f;
    float pupilDecenterX = 0.0f;
    float pupilDecenterY = 0.0f;
    float phaseDefocus = 0.0f;
    float phaseAstigmatism0 = 0.0f;
    float phaseAstigmatism45 = 0.0f;
    float phaseComaX = 0.0f;
    float phaseComaY = 0.0f;
    float phaseSpherical = 0.0f;
    float phaseTrefoilX = 0.0f;
    float phaseTrefoilY = 0.0f;
    float phaseSecondaryAstigmatism0 = 0.0f;
    float phaseSecondaryAstigmatism45 = 0.0f;
    float phaseQuadrafoil0 = 0.0f;
    float phaseQuadrafoil45 = 0.0f;
    float phaseSecondaryComaX = 0.0f;
    float phaseSecondaryComaY = 0.0f;
};

LensDiffKernel buildGaussianKernelHost(float radiusPx) {
    const int radius = std::max(1, static_cast<int>(std::ceil(std::max(0.5f, radiusPx))));
    LensDiffKernel kernel {};
    kernel.size = radius * 2 + 1;
    kernel.values.assign(static_cast<std::size_t>(kernel.size) * kernel.size, 0.0f);
    const float sigma = std::max(0.5f, radiusPx * 0.5f);
    float sum = 0.0f;
    for (int y = -radius; y <= radius; ++y) {
        for (int x = -radius; x <= radius; ++x) {
            const float value = std::exp(-(static_cast<float>(x * x + y * y) / (2.0f * sigma * sigma)));
            kernel.values[static_cast<std::size_t>(y + radius) * kernel.size + static_cast<std::size_t>(x + radius)] = value;
            sum += value;
        }
    }
    if (sum > 0.0f) {
        const float invSum = 1.0f / sum;
        for (float& value : kernel.values) {
            value *= invSum;
        }
    }
    return kernel;
}

// 1D counterpart of buildGaussianKernelHost: same sigma rule and
// truncation radius, normalized on its own. The product of the two
// passes equals the normalized 2D kernel (its value factors into
// exp(-x^2 / 2 sigma^2) * exp(-y^2 / 2 sigma^2)), so a separable blur
// with this kernel reproduces the FFT scatter convolution exactly,
// apart from float rounding.
std::vector<float> buildGaussian1DHost(float radiusPx) {
    const int radius = std::max(1, static_cast<int>(std::ceil(std::max(0.5f, radiusPx))));
    std::vector<float> kernel(static_cast<std::size_t>(radius) * 2U + 1U, 0.0f);
    const float sigma = std::max(0.5f, radiusPx * 0.5f);
    float sum = 0.0f;
    for (int offset = -radius; offset <= radius; ++offset) {
        const float value = std::exp(-(static_cast<float>(offset * offset) / (2.0f * sigma * sigma)));
        kernel[static_cast<std::size_t>(offset + radius)] = value;
        sum += value;
    }
    if (sum > 0.0f) {
        const float invSum = 1.0f / sum;
        for (float& value : kernel) {
            value *= invSum;
        }
    }
    return kernel;
}

int paddedAdaptiveSupportRadiusHost(int estimatedRadius, int maxRadius) {
    const int padding = std::max(6, std::min(24, static_cast<int>(std::ceil(std::max(1, estimatedRadius) * 0.05f))));
    return std::max(4, std::min(maxRadius, estimatedRadius + padding));
}

// Smallest 5-smooth size (>= value) with prime factors only 2, 3 and 5.
// Both backends handle these well: cuFFT uses mixed-radix plans and VkFFT
// uses its native radix stages (no Bluestein fallback). The previous
// power-of-two rule wasted up to 2x per dimension: at 1920x1080 with a
// 129-tap kernel it forced 4096x2048 instead of 2304x1458, and with a
// 35-tap kernel 2048x2048 instead of 2000x1125 (measured ~35% slower
// per transform on an RTX 5090). Padding must stay >= width + kernel - 1
// for linear (non-circular) convolution, which this preserves.
//
// Also require a multiple of 4 so the VkFFT R2C row pitch
// `2 * (paddedWidth / 2 + 1)` equals `paddedWidth + 2` (odd widths use a
// different pitch) and so `(paddedWidth + 2) * paddedHeight` slice strides
// stay 16-byte aligned for per-slice VkFFT buffer offsets.
int nextFastFourierSize(int value) {
    if (value <= 1) {
        return 1;
    }
    auto isFiveSmooth = [](int n) {
        while (n % 2 == 0) n /= 2;
        while (n % 3 == 0) n /= 3;
        while (n % 5 == 0) n /= 5;
        return n == 1;
    };
    for (int n = value; ; ++n) {
        if ((n % 4) == 0 && isFiveSmooth(n)) {
            return n;
        }
    }
}

bool checkCuda(cudaError_t status, const char* stage, std::string* error) {
    if (status == cudaSuccess) {
        return true;
    }
    if (error != nullptr) {
        *error = std::string(stage) + ": " + cudaGetErrorString(status);
    }
    return false;
}

bool checkCufft(cufftResult status, const char* stage, std::string* error) {
    if (status == CUFFT_SUCCESS) {
        return true;
    }
    if (error != nullptr) {
        *error = std::string(stage) + ": cufft-error-" + std::to_string(static_cast<int>(status));
    }
    return false;
}

bool cudaVkfftR2CPerSliceEnabled(int paddedWidth, int paddedHeight) {
    const char* value = std::getenv("LENSDIFF_CUDA_VKFFT_R2C_PER_SLICE");
    if (value != nullptr && *value != '\0') {
        const std::string text(value);
        return text != "0" && text != "false" && text != "FALSE" && text != "off" && text != "OFF";
    }
    // A single large R2C transform already saturates the GPU at 1440p+,
    // and VkFFT's batch>1 plan adds overhead there. Smaller frames still
    // benefit from submitting all slices in one batched plan.
    const std::uint64_t paddedPoints =
        static_cast<std::uint64_t>(std::max(0, paddedWidth)) *
        static_cast<std::uint64_t>(std::max(0, paddedHeight));
    return paddedPoints >= 4000000ULL;
}

bool cudaSplitFusedEnabled() {
    const char* value = std::getenv("LENSDIFF_CUDA_SPLIT_FUSED");
    if (value == nullptr || *value == '\0') {
        return true;
    }
    const std::string text(value);
    return text != "0" && text != "false" && text != "FALSE" && text != "off" && text != "OFF";
}

std::size_t cudaCurrentDeviceTotalMemoryBytes() {
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess) {
        return 0;
    }
    static thread_local int cachedDevice = -1;
    static thread_local std::size_t cachedTotal = 0;
    if (device != cachedDevice) {
        std::size_t freeBytes = 0;
        std::size_t totalBytes = 0;
        if (cudaMemGetInfo(&freeBytes, &totalBytes) != cudaSuccess || totalBytes == 0) {
            return 0;
        }
        cachedDevice = device;
        cachedTotal = totalBytes;
    }
    return cachedTotal;
}

bool execVkfftR2CSliceStack(LensDiffCudaVkFFTPlanLease* plan,
                            void* buffer,
                            bool inverse,
                            std::size_t sliceStrideFloats,
                            int sliceCount,
                            bool perSlice,
                            std::string* error) {
    if (buffer == nullptr || sliceCount <= 0) {
        if (error != nullptr) {
            *error = "cuda-vkfft-invalid-stack-exec";
        }
        return false;
    }
    if (!perSlice) {
        return lensDiffCudaVkFFTExecC2C(plan, buffer, inverse, error);
    }
    float* sliceBase = static_cast<float*>(buffer);
    for (int slice = 0; slice < sliceCount; ++slice) {
        if (!lensDiffCudaVkFFTExecC2C(plan,
                                      sliceBase + static_cast<std::size_t>(slice) * sliceStrideFloats,
                                      inverse,
                                      error)) {
            return false;
        }
    }
    return true;
}


__device__ float saturateDevice(float v) {
    return fminf(fmaxf(v, 0.0f), 1.0f);
}

__device__ float safeLumaDevice(float r, float g, float b) {
    return 0.2126f * r + 0.7152f * g + 0.0722f * b;
}

__device__ float softShoulderDevice(float v, float shoulder) {
    if (shoulder <= 0.0f) {
        return fmaxf(0.0f, v);
    }
    const float x = fmaxf(0.0f, v);
    return shoulder * (1.0f - expf(-x / shoulder));
}

__device__ float decodeTransferDevice(float x, int transfer) {
    switch (transfer) {
        case 1:
            return x <= 0.02740668f ? x / 10.44426855f : exp2f(x / 0.07329248f - 7.0f) - 0.0075f;
        case 0:
        default:
            return x;
    }
}

__device__ float encodeTransferDevice(float x, int transfer) {
    switch (transfer) {
        case 1:
            return x <= 0.00262409f ? (x * 10.44426855f)
                                    : ((log2f(fmaxf(x, 0.0f) + 0.0075f) + 7.0f) * 0.07329248f);
        case 0:
        default:
            return x;
    }
}

__device__ float atomicMaxFloatDevice(float* address, float value) {
    int* addressAsInt = reinterpret_cast<int*>(address);
    int old = *addressAsInt;
    int assumed = 0;
    while (__int_as_float(old) < value) {
        assumed = old;
        old = atomicCAS(addressAsInt, assumed, __float_as_int(value));
        if (assumed == old) {
            break;
        }
    }
    return __int_as_float(old);
}

__device__ void mulSpectralMatrixDevice(const float* matrix,
                                        int binCount,
                                        const float* bins,
                                        float* outR,
                                        float* outG,
                                        float* outB) {
    if (binCount <= 1) {
        *outR = bins[0];
        *outG = bins[0];
        *outB = bins[0];
        return;
    }
    *outR = 0.0f;
    *outG = 0.0f;
    *outB = 0.0f;
    const int count = min(binCount, kLensDiffMaxSpectralBins);
    for (int i = 0; i < count; ++i) {
        *outR += matrix[i] * bins[i];
        *outG += matrix[kLensDiffMaxSpectralBins + i] * bins[i];
        *outB += matrix[kLensDiffMaxSpectralBins * 2 + i] * bins[i];
    }
}

__device__ void mapSpectralBinsToRgbDevice(const float* spectralBins,
                                           const float* naturalMatrix,
                                           const float* styleMatrix,
                                           int binCount,
                                           float force,
                                           float saturation,
                                           int chromaticAffectsLuma,
                                           float* outR,
                                           float* outG,
                                           float* outB) {
    float naturalR = 0.0f;
    float naturalG = 0.0f;
    float naturalB = 0.0f;
    float styleR = 0.0f;
    float styleG = 0.0f;
    float styleB = 0.0f;
    mulSpectralMatrixDevice(naturalMatrix, binCount, spectralBins, &naturalR, &naturalG, &naturalB);
    mulSpectralMatrixDevice(styleMatrix, binCount, spectralBins, &styleR, &styleG, &styleB);

    float r = naturalR * (1.0f - force) + styleR * force;
    float g = naturalG * (1.0f - force) + styleG * force;
    float b = naturalB * (1.0f - force) + styleB * force;

    r = fmaxf(0.0f, r);
    g = fmaxf(0.0f, g);
    b = fmaxf(0.0f, b);

    const float gray = safeLumaDevice(r, g, b);
    r = gray + (r - gray) * saturation;
    g = gray + (g - gray) * saturation;
    b = gray + (b - gray) * saturation;

    if (chromaticAffectsLuma == 0) {
        const float targetLuma = safeLumaDevice(naturalR, naturalG, naturalB);
        const float currentLuma = safeLumaDevice(r, g, b);
        if (currentLuma > 1e-6f) {
            const float scaleLuma = targetLuma / currentLuma;
            r *= scaleLuma;
            g *= scaleLuma;
            b *= scaleLuma;
        }
    }
    *outR = r;
    *outG = g;
    *outB = b;
}

__global__ void packDecodeKernel(const float* src,
                                 std::size_t srcRowFloats,
                                 int width,
                                 int height,
                                 int transfer,
                                 float* r,
                                 float* g,
                                 float* b,
                                 float* a) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) {
        return;
    }

    const std::size_t srcIndex = static_cast<std::size_t>(y) * srcRowFloats + static_cast<std::size_t>(x) * 4U;
    const std::size_t index = static_cast<std::size_t>(y) * width + x;
    r[index] = decodeTransferDevice(src[srcIndex + 0], transfer);
    g[index] = decodeTransferDevice(src[srcIndex + 1], transfer);
    b[index] = decodeTransferDevice(src[srcIndex + 2], transfer);
    a[index] = src[srcIndex + 3];
}

__global__ void buildSelectionKernel(const float* r,
                                     const float* g,
                                     const float* b,
                                     int width,
                                     int height,
                                     int extractionMode,
                                     float thresholdStops,
                                     float softnessStops,
                                     float pointEmphasis,
                                     float* mask,
                                     float* driver) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) {
        return;
    }

    const std::size_t index = static_cast<std::size_t>(y) * width + x;
    const float rv = r[index];
    const float gv = g[index];
    const float bv = b[index];
    const float maxRgb = fmaxf(rv, fmaxf(gv, bv));
    const float signal = extractionMode == 1 ? safeLumaDevice(rv, gv, bv) : maxRgb;

    float gate = 0.0f;
    if (signal > 0.0f) {
        const float stops = log2f(fmaxf(signal, 1e-6f) / kGray18);
        const float edge0 = thresholdStops - softnessStops * 0.5f;
        const float edge1 = thresholdStops + softnessStops * 0.5f;
        const float t = saturateDevice((stops - edge0) / fmaxf(edge1 - edge0, 1e-4f));
        gate = t * t * (3.0f - 2.0f * t);
    }

    const float thresholdLinear = kGray18 * exp2f(thresholdStops);
    const float pointBoost = 1.0f + pointEmphasis * fmaxf(0.0f, maxRgb / fmaxf(thresholdLinear, 1e-4f) - 1.0f);
    mask[index] = saturateDevice(gate * pointBoost);
    driver[index] = signal;
}

__global__ void applyMaskRgbKernel(const float* srcR,
                                   const float* srcG,
                                   const float* srcB,
                                   const float* mask,
                                   int width,
                                   int height,
                                   float scale,
                                   float* outR,
                                   float* outG,
                                   float* outB) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) {
        return;
    }

    const std::size_t index = static_cast<std::size_t>(y) * width + x;
    const float m = mask[index] * scale;
    outR[index] = srcR[index] * m;
    outG[index] = srcG[index] * m;
    outB[index] = srcB[index] * m;
}

__global__ void applyMaskScalarKernel(const float* driver,
                                      const float* mask,
                                      int width,
                                      int height,
                                      float scale,
                                      float* out) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) {
        return;
    }
    const std::size_t index = static_cast<std::size_t>(y) * width + x;
    out[index] = driver[index] * mask[index] * scale;
}

// Block reduction: grid-stride accumulation, warp shuffle, then one
// atomicAdd per block. The previous one-atomic-per-pixel form took
// ~12 ms at 4K; this is memory-bandwidth bound (~0.3 ms).
__device__ inline float warpReduceSum(float value) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        value += __shfl_down_sync(0xffffffffu, value, offset);
    }
    return value;
}

__device__ inline float blockReduceSum(float value) {
    __shared__ float shared[32];
    // Linearise the block so both 1D (flat) and 2D (16x16) launches
    // reduce every thread in the block. Using threadIdx.x alone left
    // 2D blocks reducing only one row (and returned 0 for 16-wide
    // blocks, zeroing the energy-preserve input energy).
    const int linear = static_cast<int>(threadIdx.y * blockDim.x + threadIdx.x);
    const int blockThreads = static_cast<int>(blockDim.x * blockDim.y);
    const int lane = linear & 31;
    const int warp = linear >> 5;
    const int warpCount = (blockThreads + 31) >> 5;
    value = warpReduceSum(value);
    if (lane == 0) {
        shared[warp] = value;
    }
    __syncthreads();
    if (warp == 0) {
        value = (lane < warpCount) ? shared[lane] : 0.0f;
        value = warpReduceSum(value);
    }
    return (linear == 0) ? value : 0.0f;
}

// Fused buildSelection + applyMaskRgb + applyMaskScalar: computes the
// selection signal/mask once from the source RGB and writes the
// redistributed RGB planes and scalar driver directly, optionally
// accumulating the redistributed luma sum for energy preservation.
// Uses a linear 1D index so blockReduceSum sees the whole block.
__global__ void buildSelectionAndRedistributeKernel(const float* r,
                                                    const float* g,
                                                    const float* b,
                                                    int width,
                                                    int height,
                                                    int extractionMode,
                                                    float thresholdStops,
                                                    float softnessStops,
                                                    float pointEmphasis,
                                                    float scale,
                                                    float* outR,
                                                    float* outG,
                                                    float* outB,
                                                    float* outDriver,
                                                    float* energyAccum) {
    const std::size_t count = static_cast<std::size_t>(width) * static_cast<std::size_t>(height);
    const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    float localEnergy = 0.0f;
    if (index < count) {
        const float rv = r[index];
        const float gv = g[index];
        const float bv = b[index];
        const float maxRgb = fmaxf(rv, fmaxf(gv, bv));
        const float signal = extractionMode == 1 ? safeLumaDevice(rv, gv, bv) : maxRgb;

        float gate = 0.0f;
        if (signal > 0.0f) {
            const float stops = log2f(fmaxf(signal, 1e-6f) / kGray18);
            const float edge0 = thresholdStops - softnessStops * 0.5f;
            const float edge1 = thresholdStops + softnessStops * 0.5f;
            const float t = saturateDevice((stops - edge0) / fmaxf(edge1 - edge0, 1e-4f));
            gate = t * t * (3.0f - 2.0f * t);
        }

        const float thresholdLinear = kGray18 * exp2f(thresholdStops);
        const float pointBoost = 1.0f + pointEmphasis * fmaxf(0.0f, maxRgb / fmaxf(thresholdLinear, 1e-4f) - 1.0f);
        const float mask = saturateDevice(gate * pointBoost);
        const float m = mask * scale;
        const float rr = rv * m;
        const float gg = gv * m;
        const float bb = bv * m;
        outR[index] = rr;
        outG[index] = gg;
        outB[index] = bb;
        outDriver[index] = (signal * mask) * scale;
        if (energyAccum != nullptr) {
            localEnergy = safeLumaDevice(rr, gg, bb);
        }
    }
    if (energyAccum != nullptr) {
        const float reduced = blockReduceSum(localEnergy);
        if (threadIdx.x == 0) {
            atomicAdd(energyAccum, reduced);
        }
    }
}

// Fused packDecode + buildSelection + redistribute for the native
// (non-resampled) working resolution: one read of the packed source
// writes the decoded planes and the redistributed planes/driver, and
// optionally accumulates the redistributed luma sum for energy preserve.
__global__ void packDecodeAndRedistributeKernel(const float* src,
                                                std::size_t srcRowFloats,
                                                int width,
                                                int height,
                                                int transfer,
                                                int extractionMode,
                                                float thresholdStops,
                                                float softnessStops,
                                                float pointEmphasis,
                                                float scale,
                                                float* srcR,
                                                float* srcG,
                                                float* srcB,
                                                float* srcA,
                                                float* outR,
                                                float* outG,
                                                float* outB,
                                                float* outDriver,
                                                float* energyAccum) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    float localEnergy = 0.0f;
    if (x < width && y < height) {
        const std::size_t srcIndex =
            static_cast<std::size_t>(y) * srcRowFloats + static_cast<std::size_t>(x) * 4U;
        const std::size_t index = static_cast<std::size_t>(y) * width + static_cast<std::size_t>(x);
        const float rv = decodeTransferDevice(src[srcIndex + 0U], transfer);
        const float gv = decodeTransferDevice(src[srcIndex + 1U], transfer);
        const float bv = decodeTransferDevice(src[srcIndex + 2U], transfer);
        const float av = src[srcIndex + 3U];
        srcR[index] = rv;
        srcG[index] = gv;
        srcB[index] = bv;
        srcA[index] = av;

        const float maxRgb = fmaxf(rv, fmaxf(gv, bv));
        const float signal = extractionMode == 1 ? safeLumaDevice(rv, gv, bv) : maxRgb;
        float gate = 0.0f;
        if (signal > 0.0f) {
            const float stops = log2f(fmaxf(signal, 1e-6f) / kGray18);
            const float edge0 = thresholdStops - softnessStops * 0.5f;
            const float edge1 = thresholdStops + softnessStops * 0.5f;
            const float t = saturateDevice((stops - edge0) / fmaxf(edge1 - edge0, 1e-4f));
            gate = t * t * (3.0f - 2.0f * t);
        }
        const float thresholdLinear = kGray18 * exp2f(thresholdStops);
        const float pointBoost = 1.0f + pointEmphasis * fmaxf(0.0f, maxRgb / fmaxf(thresholdLinear, 1e-4f) - 1.0f);
        const float mask = saturateDevice(gate * pointBoost);
        const float m = mask * scale;
        const float rr = rv * m;
        const float gg = gv * m;
        const float bb = bv * m;
        outR[index] = rr;
        outG[index] = gg;
        outB[index] = bb;
        outDriver[index] = (signal * mask) * scale;
        if (energyAccum != nullptr) {
            localEnergy = safeLumaDevice(rr, gg, bb);
        }
    }
    if (energyAccum != nullptr) {
        const float reduced = blockReduceSum(localEnergy);
        if (threadIdx.x == 0 && threadIdx.y == 0) {
            atomicAdd(energyAccum, reduced);
        }
    }
}

__global__ void padRealToComplexKernel(const float* src,
                                       int width,
                                       int height,
                                       int paddedWidth,
                                       int paddedHeight,
                                       cufftComplex* dst) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= paddedWidth || y >= paddedHeight) {
        return;
    }
    const std::size_t index = static_cast<std::size_t>(y) * paddedWidth + x;
    float value = 0.0f;
    if (x < width && y < height) {
        value = src[static_cast<std::size_t>(y) * width + x];
    }
    dst[index].x = value;
    dst[index].y = 0.0f;
}

__global__ void padRealWindowToComplexKernel(const float* src,
                                             int srcWidth,
                                             int srcHeight,
                                             int windowX,
                                             int windowY,
                                             int windowWidth,
                                             int windowHeight,
                                             int paddedWidth,
                                             int paddedHeight,
                                             cufftComplex* dst) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= paddedWidth || y >= paddedHeight) {
        return;
    }
    const std::size_t index = static_cast<std::size_t>(y) * paddedWidth + x;
    float value = 0.0f;
    if (x < windowWidth && y < windowHeight) {
        const int srcX = windowX + x;
        const int srcY = windowY + y;
        if (srcX >= 0 && srcX < srcWidth && srcY >= 0 && srcY < srcHeight) {
            value = src[static_cast<std::size_t>(srcY) * srcWidth + srcX];
        }
    }
    dst[index].x = value;
    dst[index].y = 0.0f;
}

__global__ void scatterKernelToComplexKernel(const float* kernelValues,
                                             int kernelSize,
                                             int paddedWidth,
                                             int paddedHeight,
                                             cufftComplex* dst) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= kernelSize || y >= kernelSize) {
        return;
    }

    const int center = kernelSize / 2;
    const int px = (x - center + paddedWidth) % paddedWidth;
    const int py = (y - center + paddedHeight) % paddedHeight;
    const std::size_t dstIndex = static_cast<std::size_t>(py) * paddedWidth + px;
    const std::size_t srcIndex = static_cast<std::size_t>(y) * kernelSize + x;
    dst[dstIndex].x = kernelValues[srcIndex];
    dst[dstIndex].y = 0.0f;
}

__global__ void embedCenteredComplexPupilKernel(const float* amplitude,
                                                const float* phaseWaves,
                                                int srcSize,
                                                int dstSize,
                                                int offset,
                                                cufftComplex* dst) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= srcSize || y >= srcSize) {
        return;
    }

    const std::size_t srcIndex = static_cast<std::size_t>(y) * srcSize + x;
    const std::size_t dstIndex = static_cast<std::size_t>(y + offset) * dstSize + (x + offset);
    const float pupilAmplitude = amplitude[srcIndex];
    const float phaseRadians = phaseWaves != nullptr ? phaseWaves[srcIndex] * (2.0f * kPi) : 0.0f;
    dst[dstIndex].x = pupilAmplitude * cosf(phaseRadians);
    dst[dstIndex].y = pupilAmplitude * sinf(phaseRadians);
}

__device__ float sampleSquareBilinearDevice(const float* image, int size, float x, float y) {
    if (x < 0.0f || y < 0.0f || x > static_cast<float>(size - 1) || y > static_cast<float>(size - 1)) {
        return 0.0f;
    }
    const int x0 = static_cast<int>(floorf(x));
    const int y0 = static_cast<int>(floorf(y));
    const int x1 = min(x0 + 1, size - 1);
    const int y1 = min(y0 + 1, size - 1);
    const float tx = x - static_cast<float>(x0);
    const float ty = y - static_cast<float>(y0);
    const float v00 = image[static_cast<std::size_t>(y0) * size + x0];
    const float v10 = image[static_cast<std::size_t>(y0) * size + x1];
    const float v01 = image[static_cast<std::size_t>(y1) * size + x0];
    const float v11 = image[static_cast<std::size_t>(y1) * size + x1];
    const float vx0 = v00 + (v10 - v00) * tx;
    const float vx1 = v01 + (v11 - v01) * tx;
    return vx0 + (vx1 - vx0) * ty;
}

__device__ float samplePlaneBilinearDevice(const float* image, int width, int height, float x, float y) {
    if (x < 0.0f || y < 0.0f || x > static_cast<float>(width - 1) || y > static_cast<float>(height - 1)) {
        return 0.0f;
    }
    const int x0 = static_cast<int>(floorf(x));
    const int y0 = static_cast<int>(floorf(y));
    const int x1 = min(x0 + 1, width - 1);
    const int y1 = min(y0 + 1, height - 1);
    const float tx = x - static_cast<float>(x0);
    const float ty = y - static_cast<float>(y0);
    const float v00 = image[static_cast<std::size_t>(y0) * width + x0];
    const float v10 = image[static_cast<std::size_t>(y0) * width + x1];
    const float v01 = image[static_cast<std::size_t>(y1) * width + x0];
    const float v11 = image[static_cast<std::size_t>(y1) * width + x1];
    const float vx0 = v00 + (v10 - v00) * tx;
    const float vx1 = v01 + (v11 - v01) * tx;
    return vx0 + (vx1 - vx0) * ty;
}

__device__ float sampleSquareFilteredDevice(const float* image, int size, float x, float y, float footprint) {
    if (footprint <= 1.0f) {
        return sampleSquareBilinearDevice(image, size, x, y);
    }
    const int taps = max(2, min(6, static_cast<int>(ceilf(footprint))));
    const float step = footprint / static_cast<float>(taps);
    float sum = 0.0f;
    for (int ty = 0; ty < taps; ++ty) {
        const float oy = (static_cast<float>(ty) + 0.5f) * step - footprint * 0.5f;
        for (int tx = 0; tx < taps; ++tx) {
            const float ox = (static_cast<float>(tx) + 0.5f) * step - footprint * 0.5f;
            sum += sampleSquareBilinearDevice(image, size, x + ox, y + oy);
        }
    }
    return sum / static_cast<float>(taps * taps);
}

__global__ void resamplePlaneKernel(const float* src,
                                    int srcWidth,
                                    int srcHeight,
                                    float* dst,
                                    int dstWidth,
                                    int dstHeight) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= dstWidth || y >= dstHeight) {
        return;
    }
    const float scaleX = static_cast<float>(srcWidth) / static_cast<float>(max(1, dstWidth));
    const float scaleY = static_cast<float>(srcHeight) / static_cast<float>(max(1, dstHeight));
    const float sx = (static_cast<float>(x) + 0.5f) * scaleX - 0.5f;
    const float sy = (static_cast<float>(y) + 0.5f) * scaleY - 0.5f;
    dst[static_cast<std::size_t>(y) * dstWidth + x] = samplePlaneBilinearDevice(src, srcWidth, srcHeight, sx, sy);
}

__device__ float clampUnitDevice(float value) {
    return fminf(fmaxf(value, 0.0f), 1.0f);
}

__device__ float polygonMetricCuda(float nx,
                                   float ny,
                                   int bladeCount,
                                   float roundness,
                                   float rotationRad,
                                   float outerRadius) {
    const float radius = sqrtf(nx * nx + ny * ny);
    const float circleMetric = radius / fmaxf(outerRadius, 1e-5f);
    if (bladeCount < 3) {
        return circleMetric;
    }

    const float angle = atan2f(ny, nx) - rotationRad;
    const float sector = 2.0f * kPi / static_cast<float>(bladeCount);
    float local = fmodf(angle, sector);
    if (local < 0.0f) {
        local += sector;
    }
    local -= sector * 0.5f;
    const float polygonRadius = outerRadius * cosf(kPi / static_cast<float>(bladeCount)) /
                                fmaxf(cosf(local), 1e-4f);
    const float polygonMetricValue = radius / fmaxf(polygonRadius, 1e-5f);
    return circleMetric * roundness + polygonMetricValue * (1.0f - roundness);
}

__device__ bool blockedByVanesCuda(float nx,
                                   float ny,
                                   int vaneCount,
                                   float thickness,
                                   float rotationRad,
                                   float outerRadius) {
    if (vaneCount <= 0 || thickness <= 0.0f) {
        return false;
    }
    const float scaledThickness = thickness * outerRadius;
    const int lineCount = max(1, vaneCount);
    for (int i = 0; i < lineCount; ++i) {
        const float angle = rotationRad + static_cast<float>(i) * kPi / static_cast<float>(lineCount);
        const float cs = cosf(angle);
        const float sn = sinf(angle);
        const float xr = nx * cs + ny * sn;
        const float yr = -nx * sn + ny * cs;
        if (fabsf(yr) <= scaledThickness && fabsf(xr) <= outerRadius) {
            return true;
        }
    }
    return false;
}

__device__ float starMetricCuda(float nx,
                                float ny,
                                int points,
                                float innerRadiusRatio,
                                float rotationRad,
                                float outerRadius) {
    const float radius = sqrtf(nx * nx + ny * ny);
    if (radius <= 1e-6f) {
        return 0.0f;
    }

    const int pointCount = max(3, points);
    const float innerRadius = outerRadius * fminf(fmaxf(innerRadiusRatio, 0.1f), 0.95f);
    const float angle = atan2f(ny, nx) - rotationRad + kPi * 0.5f;
    const float sector = 2.0f * kPi / static_cast<float>(pointCount);
    float local = fmodf(angle, sector);
    if (local < 0.0f) {
        local += sector;
    }
    const float halfSector = sector * 0.5f;
    const float t = local <= halfSector
        ? local / fmaxf(halfSector, 1e-6f)
        : (sector - local) / fmaxf(halfSector, 1e-6f);
    const float boundaryRadius = innerRadius + (outerRadius - innerRadius) * clampUnitDevice(t);
    return radius / fmaxf(boundaryRadius, 1e-5f);
}

__device__ float distancePointToSegmentCuda(float px, float py, float ax, float ay, float bx, float by) {
    const float vx = bx - ax;
    const float vy = by - ay;
    const float len2 = vx * vx + vy * vy;
    if (len2 <= 1e-10f) {
        const float dx = px - ax;
        const float dy = py - ay;
        return sqrtf(dx * dx + dy * dy);
    }

    const float t = fminf(fmaxf(((px - ax) * vx + (py - ay) * vy) / len2, 0.0f), 1.0f);
    const float cx = ax + t * vx;
    const float cy = ay + t * vy;
    const float dx = px - cx;
    const float dy = py - cy;
    return sqrtf(dx * dx + dy * dy);
}

__device__ bool squareGridMaskOpenCuda(float nx,
                                       float ny,
                                       int bladeCount,
                                       float roundness,
                                       float rotationRad,
                                       float outerRadius) {
    const float cs = cosf(-rotationRad);
    const float sn = sinf(-rotationRad);
    const float rx = nx * cs - ny * sn;
    const float ry = nx * sn + ny * cs;
    const float squareHalf = outerRadius * 0.82f;
    if (fabsf(rx) > squareHalf || fabsf(ry) > squareHalf) {
        return false;
    }

    const int divisions = max(3, bladeCount);
    const float pitch = (2.0f * squareHalf) / static_cast<float>(divisions);
    const float clampedRoundness = clampUnitDevice(roundness);
    const float barHalf = pitch * (0.06f + (1.0f - clampedRoundness) * 0.12f);
    const float wrappedX = fmodf(rx + squareHalf, pitch);
    const float wrappedY = fmodf(ry + squareHalf, pitch);
    const float positiveX = wrappedX < 0.0f ? wrappedX + pitch : wrappedX;
    const float positiveY = wrappedY < 0.0f ? wrappedY + pitch : wrappedY;
    const float distX = fminf(positiveX, pitch - positiveX);
    const float distY = fminf(positiveY, pitch - positiveY);
    const float edgeDistX = fabsf(fabsf(rx) - squareHalf);
    const float edgeDistY = fabsf(fabsf(ry) - squareHalf);
    return distX <= barHalf || distY <= barHalf || edgeDistX <= barHalf || edgeDistY <= barHalf;
}

__device__ bool snowflakeMaskOpenCuda(float nx,
                                      float ny,
                                      int bladeCount,
                                      float roundness,
                                      float rotationRad,
                                      float outerRadius) {
    const float radius = sqrtf(nx * nx + ny * ny);
    if (radius > outerRadius) {
        return false;
    }

    const int branchLevels = max(2, min(5, max(2, bladeCount / 2)));
    const float mainLength = outerRadius * 0.92f;
    const float branchAngle = kPi / 5.5f;
    const float baseThickness = outerRadius * (0.045f + (1.0f - clampUnitDevice(roundness)) * 0.05f);
    float minDistance = 1e20f;
    for (int arm = 0; arm < 6; ++arm) {
        const float angle = rotationRad - kPi * 0.5f + static_cast<float>(arm) * (kPi / 3.0f);
        const float cs = cosf(angle);
        const float sn = sinf(angle);
        const float ex = cs * mainLength;
        const float ey = sn * mainLength;
        minDistance = fminf(minDistance, distancePointToSegmentCuda(nx, ny, 0.0f, 0.0f, ex, ey));

        for (int level = 0; level < branchLevels; ++level) {
            const float t = 0.34f + static_cast<float>(level) * (0.44f / max(1, branchLevels - 1));
            const float mx = cs * mainLength * t;
            const float my = sn * mainLength * t;
            const float branchLength = outerRadius * (0.16f + 0.03f * static_cast<float>(level));
            for (int side = -1; side <= 1; side += 2) {
                const float branchTheta = angle + static_cast<float>(side) * branchAngle;
                const float bx = mx + cosf(branchTheta) * branchLength;
                const float by = my + sinf(branchTheta) * branchLength;
                minDistance = fminf(minDistance, distancePointToSegmentCuda(nx, ny, mx, my, bx, by));
            }
        }
    }
    return minDistance <= baseThickness;
}

__device__ bool spiralMaskOpenCuda(float nx,
                                   float ny,
                                   int bladeCount,
                                   float roundness,
                                   float rotationRad,
                                   float outerRadius) {
    const float radius = sqrtf(nx * nx + ny * ny);
    if (radius > outerRadius) {
        return false;
    }
    const float radialNorm = radius / fmaxf(outerRadius, 1e-6f);
    const float angle = atan2f(ny, nx) - rotationRad;
    const float clampedRoundness = clampUnitDevice(roundness);
    const float twist = 4.0f + (1.0f - clampedRoundness) * 8.0f;
    const float opening = 0.18f + clampedRoundness * 0.26f;
    const float phase = static_cast<float>(max(3, bladeCount)) * angle + twist * radialNorm * (2.0f * kPi);
    const float band = 0.5f + 0.5f * cosf(phase);
    return band >= (1.0f - opening);
}

__device__ float apodizationWeightCuda(int mode, float radialNorm) {
    switch (mode) {
        case 1:
            return cosf(fminf(radialNorm, 1.0f) * (kPi * 0.5f));
        case 2:
            return expf(-4.0f * radialNorm * radialNorm);
        case 0:
        default:
            return 1.0f;
    }
}

__device__ float evaluatePhaseWavesCuda(const PhaseRasterParamsCuda& params, float px, float py) {
    const float sx = px - params.pupilDecenterX;
    const float sy = py - params.pupilDecenterY;
    const float r2 = sx * sx + sy * sy;
    if (r2 > 1.0f) {
        return 0.0f;
    }

    const float defocus = kZernikeDefocusNorm * (2.0f * r2 - 1.0f);
    const float astig0 = kZernikeAstigNorm * (sx * sx - sy * sy);
    const float astig45 = kZernikeAstigNorm * (2.0f * sx * sy);
    const float comaX = kZernikeComaNorm * ((3.0f * r2 - 2.0f) * sx);
    const float comaY = kZernikeComaNorm * ((3.0f * r2 - 2.0f) * sy);
    const float spherical = kZernikeSphericalNorm * (6.0f * r2 * r2 - 6.0f * r2 + 1.0f);
    const float trefoilX = kZernikeTrefoilNorm * (sx * sx * sx - 3.0f * sx * sy * sy);
    const float trefoilY = kZernikeTrefoilNorm * (3.0f * sx * sx * sy - sy * sy * sy);
    const float secondaryAstigRadial = 4.0f * r2 - 3.0f;
    const float secondaryAstig0 = kZernikeSecondaryAstigNorm * secondaryAstigRadial * (sx * sx - sy * sy);
    const float secondaryAstig45 = kZernikeSecondaryAstigNorm * secondaryAstigRadial * (2.0f * sx * sy);
    const float quadrafoil0 = kZernikeQuadrafoilNorm * (sx * sx * sx * sx - 6.0f * sx * sx * sy * sy + sy * sy * sy * sy);
    const float quadrafoil45 = kZernikeQuadrafoilNorm * (4.0f * sx * sy * (sx * sx - sy * sy));
    const float secondaryComaRadial = 10.0f * r2 * r2 - 12.0f * r2 + 3.0f;
    const float secondaryComaX = kZernikeSecondaryComaNorm * secondaryComaRadial * sx;
    const float secondaryComaY = kZernikeSecondaryComaNorm * secondaryComaRadial * sy;

    return params.phaseDefocus * defocus +
           params.phaseAstigmatism0 * astig0 +
           params.phaseAstigmatism45 * astig45 +
           params.phaseComaX * comaX +
           params.phaseComaY * comaY +
           params.phaseSpherical * spherical +
           params.phaseTrefoilX * trefoilX +
           params.phaseTrefoilY * trefoilY +
           params.phaseSecondaryAstigmatism0 * secondaryAstig0 +
           params.phaseSecondaryAstigmatism45 * secondaryAstig45 +
           params.phaseQuadrafoil0 * quadrafoil0 +
           params.phaseQuadrafoil45 * quadrafoil45 +
           params.phaseSecondaryComaX * secondaryComaX +
           params.phaseSecondaryComaY * secondaryComaY;
}

__global__ void buildPupilAmplitudeKernel(const float* customImage,
                                          const PupilRasterParamsCuda params,
                                          float* outPupil) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= params.size || y >= params.size) {
        return;
    }

    const std::size_t index = static_cast<std::size_t>(y) * params.size + x;
    outPupil[index] = 0.0f;

    const float nx = ((static_cast<float>(x) + 0.5f) / static_cast<float>(params.size) - 0.5f) * 2.0f;
    const float ny = ((static_cast<float>(y) + 0.5f) / static_cast<float>(params.size) - 0.5f) * 2.0f;
    const float dx = nx - params.pupilDecenterX;
    const float dy = ny - params.pupilDecenterY;
    const float radius = sqrtf(dx * dx + dy * dy);
    if (radius > params.outerRadius) {
        return;
    }

    if (params.apertureMode == static_cast<int>(LensDiffApertureMode::Custom)) {
        if (customImage == nullptr || params.customWidth <= 0 || params.customHeight <= 0) {
            return;
        }
        const float cs = cosf(-params.rotationRad);
        const float sn = sinf(-params.rotationRad);
        const float rx = dx * cs - dy * sn;
        const float ry = dx * sn + dy * cs;
        const float ux = rx / params.outerRadius;
        const float uy = ry / params.outerRadius;
        if (fabsf(ux) > params.fitHalfWidth || fabsf(uy) > params.fitHalfHeight) {
            return;
        }
        const float sx = ((ux / params.fitHalfWidth) * 0.5f + 0.5f) * static_cast<float>(params.customWidth - 1);
        const float sy = ((uy / params.fitHalfHeight) * 0.5f + 0.5f) * static_cast<float>(params.customHeight - 1);
        const float radialNorm = radius / params.outerRadius;
        const float sample = samplePlaneBilinearDevice(customImage, params.customWidth, params.customHeight, sx, sy);
        outPupil[index] = sample * apodizationWeightCuda(params.apodizationMode, radialNorm);
        return;
    }

    bool insideShape = false;
    const bool useHexagon = params.apertureMode == static_cast<int>(LensDiffApertureMode::Hexagon);
    const bool useStar = params.apertureMode == static_cast<int>(LensDiffApertureMode::Star);
    const bool useSpiral = params.apertureMode == static_cast<int>(LensDiffApertureMode::Spiral);
    const bool useSquareGrid = params.apertureMode == static_cast<int>(LensDiffApertureMode::SquareGrid);
    const bool useSnowflake = params.apertureMode == static_cast<int>(LensDiffApertureMode::Snowflake);

    if (params.apertureMode == static_cast<int>(LensDiffApertureMode::Polygon) || useHexagon) {
        const int sides = useHexagon ? 6 : max(3, params.bladeCount);
        insideShape = polygonMetricCuda(dx, dy, sides, params.roundness, params.rotationRad, params.outerRadius) <= 1.0f;
    } else if (useSquareGrid) {
        insideShape = squareGridMaskOpenCuda(dx, dy, max(3, params.bladeCount), params.roundness, params.rotationRad, params.outerRadius);
    } else if (useSnowflake) {
        insideShape = snowflakeMaskOpenCuda(dx, dy, max(3, params.bladeCount), params.roundness, params.rotationRad, params.outerRadius);
    } else if (useStar) {
        insideShape = starMetricCuda(dx, dy, max(3, params.bladeCount), params.starInnerRadiusRatio, params.rotationRad, params.outerRadius) <= 1.0f;
    } else if (useSpiral) {
        insideShape = spiralMaskOpenCuda(dx, dy, max(3, params.bladeCount), params.roundness, params.rotationRad, params.outerRadius);
    } else {
        const float metric = polygonMetricCuda(dx, dy, max(3, params.bladeCount), params.roundness, params.rotationRad, params.outerRadius);
        insideShape = params.apertureMode == static_cast<int>(LensDiffApertureMode::Circle) ? radius <= params.outerRadius : metric <= 1.0f;
    }

    if (!insideShape || radius < params.centralObstruction) {
        return;
    }
    if (blockedByVanesCuda(dx, dy, params.vaneCount, params.vaneThickness, params.rotationRad, params.outerRadius)) {
        return;
    }

    outPupil[index] = apodizationWeightCuda(params.apodizationMode, radius / params.outerRadius);
}

__global__ void buildPhaseWavesKernel(const PhaseRasterParamsCuda params, float* outPhase) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= params.size || y >= params.size) {
        return;
    }

    const std::size_t index = static_cast<std::size_t>(y) * params.size + x;
    outPhase[index] = 0.0f;
    if (params.hasPhase == 0) {
        return;
    }

    const float nx = ((static_cast<float>(x) + 0.5f) / static_cast<float>(params.size) - 0.5f) * 2.0f;
    const float ny = ((static_cast<float>(y) + 0.5f) / static_cast<float>(params.size) - 0.5f) * 2.0f;
    const float radius = sqrtf(nx * nx + ny * ny);
    if (radius > params.outerRadius) {
        return;
    }

    const float cs = cosf(-params.rotationRad);
    const float sn = sinf(-params.rotationRad);
    const float rx = nx * cs - ny * sn;
    const float ry = nx * sn + ny * cs;
    const float px = rx / params.outerRadius;
    const float py = ry / params.outerRadius;
    outPhase[index] = evaluatePhaseWavesCuda(params, px, py);
}

__global__ void resampleRawPsfKernel(const float* rawPsf,
                                     int rawSize,
                                     float invScale,
                                     int supportRadius,
                                     float* outKernel) {
    const int kernelSize = supportRadius * 2 + 1;
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= kernelSize || y >= kernelSize) {
        return;
    }

    const float rawCenter = (rawSize & 1) == 0 ? static_cast<float>(rawSize) * 0.5f
                                                : static_cast<float>(rawSize - 1) * 0.5f;
    const float kernelCenter = static_cast<float>(kernelSize - 1) * 0.5f;
    const float dx = static_cast<float>(x) - kernelCenter;
    const float dy = static_cast<float>(y) - kernelCenter;
    const float sx = rawCenter + dx * invScale;
    const float sy = rawCenter + dy * invScale;

    outKernel[static_cast<std::size_t>(y) * kernelSize + x] = sampleSquareFilteredDevice(rawPsf, rawSize, sx, sy, invScale);
}

__global__ void accumulateRadialProfileKernel(const float* kernel,
                                              int kernelSize,
                                              int radiusMax,
                                              float center,
                                              float* sums,
                                              int* counts) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= kernelSize || y >= kernelSize) {
        return;
    }
    const float dx = static_cast<float>(x) - center;
    const float dy = static_cast<float>(y) - center;
    const int r = min(radiusMax, static_cast<int>(roundf(sqrtf(dx * dx + dy * dy))));
    const float value = kernel[static_cast<std::size_t>(y) * kernelSize + x];
    atomicAdd(sums + r, value);
    atomicAdd(counts + r, 1);
}

// Shared-memory histogram variant of accumulateRadialProfileKernel.
// The original launched one thread per kernel pixel and issued two
// global atomics per pixel into a small ring table; at 4K Prismy that is
// ~1M heavily contended atomics per wavelength. Blocks here accumulate
// into shared memory and flush each ring bin once.
__global__ void accumulateRadialProfileSharedKernel(const float* kernel,
                                                    int kernelSize,
                                                    int radiusMax,
                                                    float center,
                                                    float* sums,
                                                    int* counts) {
    extern __shared__ float shared[];
    const int bins = radiusMax + 1;
    float* localSums = shared;
    int* localCounts = reinterpret_cast<int*>(shared + bins);
    const int linear = static_cast<int>(threadIdx.y * blockDim.x + threadIdx.x);
    const int blockThreads = static_cast<int>(blockDim.x * blockDim.y);
    for (int i = linear; i < bins; i += blockThreads) {
        localSums[i] = 0.0f;
        localCounts[i] = 0;
    }
    __syncthreads();
    const int strideX = static_cast<int>(gridDim.x * blockDim.x);
    const int strideY = static_cast<int>(gridDim.y * blockDim.y);
    for (int y = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y); y < kernelSize; y += strideY) {
        const float dy = static_cast<float>(y) - center;
        const float dy2 = dy * dy;
        for (int x = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); x < kernelSize; x += strideX) {
            const float dx = static_cast<float>(x) - center;
            const int r = min(radiusMax, static_cast<int>(roundf(sqrtf(dx * dx + dy2))));
            const float value = kernel[static_cast<std::size_t>(y) * kernelSize + x];
            atomicAdd(localSums + r, value);
            atomicAdd(localCounts + r, 1);
        }
    }
    __syncthreads();
    for (int i = linear; i < bins; i += blockThreads) {
        const int count = localCounts[i];
        if (count > 0) {
            atomicAdd(sums + i, localSums[i]);
            atomicAdd(counts + i, count);
        }
    }
}

__global__ void expandRadialMeanKernel(const float* sums,
                                       const int* counts,
                                       int kernelSize,
                                       int radiusMax,
                                       float center,
                                       float* meanKernel) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= kernelSize || y >= kernelSize) {
        return;
    }
    const float dx = static_cast<float>(x) - center;
    const float dy = static_cast<float>(y) - center;
    const int r = min(radiusMax, static_cast<int>(roundf(sqrtf(dx * dx + dy * dy))));
    const int count = max(1, counts[r]);
    meanKernel[static_cast<std::size_t>(y) * kernelSize + x] = sums[r] / static_cast<float>(count);
}

__global__ void scaleBufferKernel(float* values, std::size_t count, float scale) {
    const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= count) {
        return;
    }
    values[index] *= scale;
}

__global__ void reshapeKernel(const float* original,
                              const float* meanKernel,
                              std::size_t count,
                              float gain,
                              float* shapedKernel) {
    const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= count) {
        return;
    }
    const float meanValue = meanKernel[index];
    const float residual = original[index] - meanValue;
    shapedKernel[index] = fmaxf(0.0f, meanValue + residual * gain);
}

__global__ void positiveResidualKernelCuda(const float* fullKernel,
                                           const float* meanKernel,
                                           std::size_t count,
                                           float* residualKernel) {
    const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= count) {
        return;
    }
    residualKernel[index] = fmaxf(0.0f, fullKernel[index] - meanKernel[index]);
}

__global__ void accumulateSupportStatsKernel(const float* kernel,
                                             int kernelSize,
                                             int radiusMax,
                                             float center,
                                             float* ringEnergy,
                                             float* ringPeak,
                                             float* totalEnergy,
                                             float* globalPeak) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= kernelSize || y >= kernelSize) {
        return;
    }
    const float value = kernel[static_cast<std::size_t>(y) * kernelSize + x];
    const float dx = static_cast<float>(x) - center;
    const float dy = static_cast<float>(y) - center;
    const int r = min(radiusMax, static_cast<int>(ceilf(sqrtf(dx * dx + dy * dy))));
    atomicAdd(ringEnergy + r, value);
    atomicMaxFloatDevice(ringPeak + r, value);
    atomicAdd(totalEnergy, value);
    atomicMaxFloatDevice(globalPeak, value);
}

// Shared-memory histogram variant of accumulateSupportStatsKernel.
__global__ void accumulateSupportStatsSharedKernel(const float* kernel,
                                                   int kernelSize,
                                                   int radiusMax,
                                                   float center,
                                                   float* ringEnergy,
                                                   float* ringPeak,
                                                   float* totalEnergy,
                                                   float* globalPeak) {
    extern __shared__ float shared[];
    const int bins = radiusMax + 1;
    float* localEnergy = shared;
    float* localPeak = shared + bins;
    float* blockTotal = localPeak + bins;
    float* blockPeak = blockTotal + 1;
    const int linear = static_cast<int>(threadIdx.y * blockDim.x + threadIdx.x);
    const int blockThreads = static_cast<int>(blockDim.x * blockDim.y);
    for (int i = linear; i < bins; i += blockThreads) {
        localEnergy[i] = 0.0f;
        localPeak[i] = 0.0f;
    }
    if (linear == 0) {
        blockTotal[0] = 0.0f;
        blockPeak[0] = 0.0f;
    }
    __syncthreads();
    float threadTotal = 0.0f;
    float threadPeak = 0.0f;
    const int strideX = static_cast<int>(gridDim.x * blockDim.x);
    const int strideY = static_cast<int>(gridDim.y * blockDim.y);
    for (int y = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y); y < kernelSize; y += strideY) {
        const float dy = static_cast<float>(y) - center;
        const float dy2 = dy * dy;
        for (int x = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); x < kernelSize; x += strideX) {
            const float dx = static_cast<float>(x) - center;
            const int r = min(radiusMax, static_cast<int>(ceilf(sqrtf(dx * dx + dy2))));
            const float value = kernel[static_cast<std::size_t>(y) * kernelSize + x];
            atomicAdd(localEnergy + r, value);
            atomicMaxFloatDevice(localPeak + r, value);
            threadTotal += value;
            threadPeak = fmaxf(threadPeak, value);
        }
    }
    __syncthreads();
    for (int i = linear; i < bins; i += blockThreads) {
        if (localEnergy[i] != 0.0f) {
            atomicAdd(ringEnergy + i, localEnergy[i]);
        }
        if (localPeak[i] > 0.0f) {
            atomicMaxFloatDevice(ringPeak + i, localPeak[i]);
        }
    }
    const float reducedTotal = blockReduceSum(threadTotal);
    if (linear == 0) {
        blockTotal[0] = reducedTotal;
    }
    if (threadPeak > 0.0f) {
        atomicMaxFloatDevice(blockPeak, threadPeak);
    }
    __syncthreads();
    if (linear == 0) {
        if (blockTotal[0] > 0.0f) {
            atomicAdd(totalEnergy, blockTotal[0]);
        }
        if (blockPeak[0] > 0.0f) {
            atomicMaxFloatDevice(globalPeak, blockPeak[0]);
        }
    }
}

__global__ void cropKernelToRadiusCuda(const float* src,
                                       int srcSize,
                                       int radius,
                                       int dstSize,
                                       float* dst) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= dstSize || y >= dstSize) {
        return;
    }
    const int srcCenter = srcSize / 2;
    const int sx = srcCenter - radius + x;
    const int sy = srcCenter - radius + y;
    dst[static_cast<std::size_t>(y) * dstSize + x] = src[static_cast<std::size_t>(sy) * srcSize + sx];
}

__global__ void applySupportBoundaryTaperCuda(float* kernel,
                                              int size,
                                              int supportRadius) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= size || y >= size) {
        return;
    }
    const float center = static_cast<float>(size - 1) * 0.5f;
    const float extent = fmaxf(1.0f, static_cast<float>(supportRadius));
    const float fadeWidth = fmaxf(6.0f, fminf(24.0f, extent * 0.04f));
    const float fadeStart = fmaxf(0.0f, extent - fadeWidth);
    const float dx = static_cast<float>(x) - center;
    const float dy = static_cast<float>(y) - center;
    const float r2 = dx * dx + dy * dy;
    if (r2 <= fadeStart * fadeStart) {
        return;
    }
    const float radius = sqrtf(r2);
    float weight = 0.0f;
    if (radius < extent) {
        const float t = fminf(fmaxf((radius - fadeStart) / fmaxf(fadeWidth, 1e-6f), 0.0f), 1.0f);
        const float s = t * t * (3.0f - 2.0f * t);
        weight = fmaxf(0.0f, cosf(s * (kPi * 0.5f)));
    }
    kernel[static_cast<std::size_t>(y) * size + x] *= weight;
}

// ---------------------------------------------------------------------------
// Batched PSF-bank finalize kernels. Minimize per-wavelength syncs by running
// every bank/wavelength bin of one optics edit in shared launches over a
// leading batch dimension. Per-bin math is identical to the single-bank
// kernels above (same sample/radial/taper formulas and normalization).
// ---------------------------------------------------------------------------

__global__ void resampleRawPsfBatchedKernel(const float* const* rawPsfs,
                                            int rawSize,
                                            const float* invScales,
                                            int supportRadius,
                                            float* outKernels) {
    const int entry = static_cast<int>(blockIdx.z);
    const int kernelSize = supportRadius * 2 + 1;
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= kernelSize || y >= kernelSize) {
        return;
    }
    const float* rawPsf = rawPsfs[entry];
    const float invScale = invScales[entry];
    const float rawCenter = (rawSize & 1) == 0 ? static_cast<float>(rawSize) * 0.5f
                                               : static_cast<float>(rawSize - 1) * 0.5f;
    const float kernelCenter = static_cast<float>(kernelSize - 1) * 0.5f;
    const float dx = static_cast<float>(x) - kernelCenter;
    const float dy = static_cast<float>(y) - kernelCenter;
    const float sx = rawCenter + dx * invScale;
    const float sy = rawCenter + dy * invScale;
    const std::size_t kernelCount = static_cast<std::size_t>(kernelSize) * kernelSize;
    float* outKernel = outKernels + static_cast<std::size_t>(entry) * kernelCount;
    outKernel[static_cast<std::size_t>(y) * kernelSize + x] =
        sampleSquareFilteredDevice(rawPsf, rawSize, sx, sy, invScale);
}

__global__ void reduceEntryScalarSumKernel(const float* values,
                                           std::size_t countPerEntry,
                                           float* sums) {
    const int entry = static_cast<int>(blockIdx.z);
    const float* base = values + static_cast<std::size_t>(entry) * countPerEntry;
    float local = 0.0f;
    for (std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < countPerEntry;
         index += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
        local += base[index];
    }
    const float reduced = blockReduceSum(local);
    if (threadIdx.x == 0) {
        atomicAdd(sums + entry, reduced);
    }
}

__global__ void scaleBuffersByEntrySumKernel(float* values,
                                              std::size_t countPerEntry,
                                              int entryCount,
                                              const float* sums,
                                              float epsilon) {
    const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= countPerEntry * static_cast<std::size_t>(entryCount)) {
        return;
    }
    const std::size_t entry = index / countPerEntry;
    const float totalSum = sums[entry];
    const float scale = totalSum > epsilon ? (1.0f / totalSum) : 1.0f;
    values[index] *= scale;
}

__global__ void accumulateRadialProfileSharedBatchedKernel(const float* kernels,
                                                            int kernelSize,
                                                            int radiusMax,
                                                            float center,
                                                            float* sums,
                                                            int* counts) {
    extern __shared__ float shared[];
    const int entry = static_cast<int>(blockIdx.z);
    const int bins = radiusMax + 1;
    const int kernelCount = kernelSize * kernelSize;
    const float* kernel = kernels + static_cast<std::size_t>(entry) * kernelCount;
    float* entrySums = sums + static_cast<std::size_t>(entry) * bins;
    int* entryCounts = counts + static_cast<std::size_t>(entry) * bins;
    float* localSums = shared;
    int* localCounts = reinterpret_cast<int*>(shared + bins);
    const int linear = static_cast<int>(threadIdx.y * blockDim.x + threadIdx.x);
    const int blockThreads = static_cast<int>(blockDim.x * blockDim.y);
    for (int i = linear; i < bins; i += blockThreads) {
        localSums[i] = 0.0f;
        localCounts[i] = 0;
    }
    __syncthreads();
    const int strideX = static_cast<int>(gridDim.x * blockDim.x);
    const int strideY = static_cast<int>(gridDim.y * blockDim.y);
    for (int y = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y); y < kernelSize; y += strideY) {
        const float dy = static_cast<float>(y) - center;
        const float dy2 = dy * dy;
        for (int x = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); x < kernelSize; x += strideX) {
            const float dx = static_cast<float>(x) - center;
            const int r = min(radiusMax, static_cast<int>(roundf(sqrtf(dx * dx + dy2))));
            const float value = kernel[static_cast<std::size_t>(y) * kernelSize + x];
            atomicAdd(localSums + r, value);
            atomicAdd(localCounts + r, 1);
        }
    }
    __syncthreads();
    for (int i = linear; i < bins; i += blockThreads) {
        const int count = localCounts[i];
        if (count > 0) {
            atomicAdd(entrySums + i, localSums[i]);
            atomicAdd(entryCounts + i, count);
        }
    }
}

__global__ void expandRadialMeanBatchedKernel(const float* sums,
                                               const int* counts,
                                               int kernelSize,
                                               int radiusMax,
                                               float center,
                                               float* meanKernels) {
    const int entry = static_cast<int>(blockIdx.z);
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= kernelSize || y >= kernelSize) {
        return;
    }
    const int bins = radiusMax + 1;
    const int kernelCount = kernelSize * kernelSize;
    const float* entrySums = sums + static_cast<std::size_t>(entry) * bins;
    const int* entryCounts = counts + static_cast<std::size_t>(entry) * bins;
    float* meanKernel = meanKernels + static_cast<std::size_t>(entry) * kernelCount;
    const float dx = static_cast<float>(x) - center;
    const float dy = static_cast<float>(y) - center;
    const int r = min(radiusMax, static_cast<int>(roundf(sqrtf(dx * dx + dy * dy))));
    const int count = max(1, entryCounts[r]);
    meanKernel[static_cast<std::size_t>(y) * kernelSize + x] = entrySums[r] / static_cast<float>(count);
}

__global__ void reshapeKernelBatched(const float* original,
                                     const float* meanKernel,
                                     std::size_t countPerEntry,
                                     int entryCount,
                                     float gain,
                                     float* shapedKernel) {
    const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= countPerEntry * static_cast<std::size_t>(entryCount)) {
        return;
    }
    const float meanValue = meanKernel[index];
    const float residual = original[index] - meanValue;
    shapedKernel[index] = fmaxf(0.0f, meanValue + residual * gain);
}

__global__ void positiveResidualKernelBatched(const float* fullKernel,
                                              const float* meanKernel,
                                              std::size_t countPerEntry,
                                              int entryCount,
                                              float* residualKernel) {
    const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= countPerEntry * static_cast<std::size_t>(entryCount)) {
        return;
    }
    residualKernel[index] = fmaxf(0.0f, fullKernel[index] - meanKernel[index]);
}

__global__ void accumulateSupportStatsSharedBatchedKernel(const float* kernels,
                                                           int kernelSize,
                                                           int radiusMax,
                                                           float center,
                                                           float* ringEnergy,
                                                           float* ringPeak,
                                                           float* totalEnergy,
                                                           float* globalPeak) {
    extern __shared__ float shared[];
    const int entry = static_cast<int>(blockIdx.z);
    const int bins = radiusMax + 1;
    const int kernelCount = kernelSize * kernelSize;
    const float* kernel = kernels + static_cast<std::size_t>(entry) * kernelCount;
    float* entryEnergy = ringEnergy + static_cast<std::size_t>(entry) * bins;
    float* entryPeak = ringPeak + static_cast<std::size_t>(entry) * bins;
    float* localEnergy = shared;
    float* localPeak = shared + bins;
    float* blockTotal = localPeak + bins;
    float* blockPeak = blockTotal + 1;
    const int linear = static_cast<int>(threadIdx.y * blockDim.x + threadIdx.x);
    const int blockThreads = static_cast<int>(blockDim.x * blockDim.y);
    for (int i = linear; i < bins; i += blockThreads) {
        localEnergy[i] = 0.0f;
        localPeak[i] = 0.0f;
    }
    if (linear == 0) {
        blockTotal[0] = 0.0f;
        blockPeak[0] = 0.0f;
    }
    __syncthreads();
    float threadTotal = 0.0f;
    float threadPeak = 0.0f;
    const int strideX = static_cast<int>(gridDim.x * blockDim.x);
    const int strideY = static_cast<int>(gridDim.y * blockDim.y);
    for (int y = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y); y < kernelSize; y += strideY) {
        const float dy = static_cast<float>(y) - center;
        const float dy2 = dy * dy;
        for (int x = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); x < kernelSize; x += strideX) {
            const float dx = static_cast<float>(x) - center;
            const int r = min(radiusMax, static_cast<int>(ceilf(sqrtf(dx * dx + dy2))));
            const float value = kernel[static_cast<std::size_t>(y) * kernelSize + x];
            atomicAdd(localEnergy + r, value);
            atomicMaxFloatDevice(localPeak + r, value);
            threadTotal += value;
            threadPeak = fmaxf(threadPeak, value);
        }
    }
    __syncthreads();
    for (int i = linear; i < bins; i += blockThreads) {
        if (localEnergy[i] != 0.0f) {
            atomicAdd(entryEnergy + i, localEnergy[i]);
        }
        if (localPeak[i] > 0.0f) {
            atomicMaxFloatDevice(entryPeak + i, localPeak[i]);
        }
    }
    const float reducedTotal = blockReduceSum(threadTotal);
    if (linear == 0) {
        blockTotal[0] = reducedTotal;
    }
    if (threadPeak > 0.0f) {
        atomicMaxFloatDevice(blockPeak, threadPeak);
    }
    __syncthreads();
    if (linear == 0) {
        if (blockTotal[0] > 0.0f) {
            atomicAdd(totalEnergy + entry, blockTotal[0]);
        }
        if (blockPeak[0] > 0.0f) {
            atomicMaxFloatDevice(globalPeak + entry, blockPeak[0]);
        }
    }
}

__global__ void cropKernelToRadiusBatchedKernel(const float* sources,
                                                 int srcSize,
                                                 int radius,
                                                 int dstSize,
                                                 float* dsts) {
    const int entry = static_cast<int>(blockIdx.z);
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= dstSize || y >= dstSize) {
        return;
    }
    const std::size_t srcCount = static_cast<std::size_t>(srcSize) * srcSize;
    const std::size_t dstCount = static_cast<std::size_t>(dstSize) * dstSize;
    const float* src = sources + static_cast<std::size_t>(entry) * srcCount;
    float* dst = dsts + static_cast<std::size_t>(entry) * dstCount;
    const int srcCenter = srcSize / 2;
    const int sx = srcCenter - radius + x;
    const int sy = srcCenter - radius + y;
    dst[static_cast<std::size_t>(y) * dstSize + x] = src[static_cast<std::size_t>(sy) * srcSize + sx];
}

__global__ void applySupportBoundaryTaperBatchedKernel(float* kernels,
                                                        int size,
                                                        int supportRadius) {
    const int entry = static_cast<int>(blockIdx.z);
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= size || y >= size) {
        return;
    }
    const std::size_t count = static_cast<std::size_t>(size) * size;
    float* kernel = kernels + static_cast<std::size_t>(entry) * count;
    const float center = static_cast<float>(size - 1) * 0.5f;
    const float extent = fmaxf(1.0f, static_cast<float>(supportRadius));
    const float fadeWidth = fmaxf(6.0f, fminf(24.0f, extent * 0.04f));
    const float fadeStart = fmaxf(0.0f, extent - fadeWidth);
    const float dx = static_cast<float>(x) - center;
    const float dy = static_cast<float>(y) - center;
    const float r2 = dx * dx + dy * dy;
    if (r2 <= fadeStart * fadeStart) {
        return;
    }
    const float radius = sqrtf(r2);
    float weight = 0.0f;
    if (radius < extent) {
        const float t = fminf(fmaxf((radius - fadeStart) / fmaxf(fadeWidth, 1e-6f), 0.0f), 1.0f);
        const float s = t * t * (3.0f - 2.0f * t);
        weight = fmaxf(0.0f, cosf(s * (kPi * 0.5f)));
    }
    kernel[static_cast<std::size_t>(y) * size + x] *= weight;
}

__global__ void reduce3ScalarSumBatchedKernel(const float* a,
                                              const float* b,
                                              const float* c,
                                              std::size_t countPerEntry,
                                              float* sums) {
    const int entry = static_cast<int>(blockIdx.z);
    const std::size_t offset = static_cast<std::size_t>(entry) * countPerEntry;
    const float* entryA = a + offset;
    const float* entryB = b + offset;
    const float* entryC = c + offset;
    float localA = 0.0f;
    float localB = 0.0f;
    float localC = 0.0f;
    for (std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < countPerEntry;
         index += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
        localA += entryA[index];
        localB += entryB[index];
        localC += entryC[index];
    }
    const float reducedA = blockReduceSum(localA);
    __syncthreads();
    const float reducedB = blockReduceSum(localB);
    __syncthreads();
    const float reducedC = blockReduceSum(localC);
    if (threadIdx.x == 0) {
        atomicAdd(sums + entry * 3 + 0, reducedA);
        atomicAdd(sums + entry * 3 + 1, reducedB);
        atomicAdd(sums + entry * 3 + 2, reducedC);
    }
}

__global__ void scaleBuffers3ByEntrySumsKernel(float* a,
                                               float* b,
                                               float* c,
                                               std::size_t countPerEntry,
                                               int entryCount,
                                               const float* sums,
                                               float epsilon) {
    const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= countPerEntry * static_cast<std::size_t>(entryCount)) {
        return;
    }
    const std::size_t entry = index / countPerEntry;
    const float sumA = sums[entry * 3 + 0];
    const float sumB = sums[entry * 3 + 1];
    const float sumC = sums[entry * 3 + 2];
    const float scaleA = sumA > epsilon ? (1.0f / sumA) : 1.0f;
    const float scaleB = sumB > epsilon ? (1.0f / sumB) : 1.0f;
    const float scaleC = sumC > epsilon ? (1.0f / sumC) : 1.0f;
    a[index] *= scaleA;
    b[index] *= scaleB;
    c[index] *= scaleC;
}

__global__ void reduceSumKernel(const float* values,
                                std::size_t count,
                                float* outSum) {
    const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= count) {
        return;
    }
    atomicAdd(outSum, values[index]);
}

// Cheap content fingerprint for the persistent driver-spectrum
// cache: FNV-1a over every 127th sample. Lets the cache tell a
// reused source buffer with new content from the same frame.
__global__ void hashSampledSpectrumKernel(const float* values,
                                          std::size_t count,
                                          std::uint64_t* outHash) {
    __shared__ std::uint64_t shared[32];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const std::uint64_t threadId =
        static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    // Mix the sample index into the seed so identical (e.g. zero) values in
    // different warps/blocks cannot cancel in the XOR reduction. The old
    // kernel had every block race to overwrite outHash; zero-data blocks
    // produced a zero block hash and usually won, leaving the fingerprint at
    // 0 and disabling the persistent driver-spectrum cache entirely.
    std::uint64_t local = 1469598103934665603ULL ^ (threadId * 0x9E3779B97F4A7C15ULL);
    for (std::size_t index = threadId;
         index < count;
         index += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
        const std::uint32_t bits = static_cast<std::uint32_t>(__float_as_int(values[index]));
        local ^= static_cast<std::uint64_t>(bits);
        local *= 1099511628211ULL;
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        local ^= __shfl_down_sync(0xffffffffu, local, offset);
    }
    if (lane == 0) {
        shared[warp] = local;
    }
    __syncthreads();
    if (warp == 0) {
        std::uint64_t value = (lane < static_cast<int>(blockDim.x >> 5)) ? shared[lane] : 0ULL;
        for (int offset = 16; offset > 0; offset >>= 1) {
            value ^= __shfl_down_sync(0xffffffffu, value, offset);
        }
        if (lane == 0 && outHash != nullptr) {
            atomicXor(reinterpret_cast<unsigned long long*>(outHash),
                      static_cast<unsigned long long>(value));
        }
    }
}

__global__ void reduceScalarSumKernel(const float* values,
                                      std::size_t count,
                                      float* outSum) {
    float local = 0.0f;
    for (std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < count;
         index += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
        local += values[index];
    }
    const float reduced = blockReduceSum(local);
    if (threadIdx.x == 0) {
        atomicAdd(outSum, reduced);
    }
}

__global__ void extractShiftedIntensityKernel(const cufftComplex* spectrum,
                                              int size,
                                              float* shiftedIntensity) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= size || y >= size) {
        return;
    }

    const int sx = (x + size / 2) % size;
    const int sy = (y + size / 2) % size;
    const cufftComplex value = spectrum[static_cast<std::size_t>(sy) * size + sx];
    shiftedIntensity[static_cast<std::size_t>(y) * size + x] = value.x * value.x + value.y * value.y;
}

__global__ void embedCenteredComplexPupilBatchedKernel(const float* pupilStack,
                                                       const float* phaseStack,
                                                       int srcSize,
                                                       int dstSize,
                                                       int offset,
                                                       int bankCount,
                                                       cufftComplex* dstStack) {
    const int bank = static_cast<int>(blockIdx.z);
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (bank >= bankCount || x >= srcSize || y >= srcSize) {
        return;
    }
    const std::size_t srcCount = static_cast<std::size_t>(srcSize) * srcSize;
    const std::size_t dstCount = static_cast<std::size_t>(dstSize) * dstSize;
    const float* amplitude = pupilStack + static_cast<std::size_t>(bank) * srcCount;
    const float* phaseWaves = phaseStack + static_cast<std::size_t>(bank) * srcCount;
    cufftComplex* dst = dstStack + static_cast<std::size_t>(bank) * dstCount;
    const std::size_t srcIndex = static_cast<std::size_t>(y) * srcSize + x;
    const std::size_t dstIndex = static_cast<std::size_t>(y + offset) * dstSize + (x + offset);
    const float pupilAmplitude = amplitude[srcIndex];
    const float phaseRadians = phaseWaves[srcIndex] * (2.0f * kPi);
    dst[dstIndex].x = pupilAmplitude * cosf(phaseRadians);
    dst[dstIndex].y = pupilAmplitude * sinf(phaseRadians);
}

__global__ void extractShiftedIntensityBatchedKernel(const cufftComplex* spectra,
                                                     int size,
                                                     int bankCount,
                                                     float* shiftedIntensities) {
    const int bank = static_cast<int>(blockIdx.z);
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (bank >= bankCount || x >= size || y >= size) {
        return;
    }
    const std::size_t count = static_cast<std::size_t>(size) * size;
    const cufftComplex* spectrum = spectra + static_cast<std::size_t>(bank) * count;
    float* shiftedIntensity = shiftedIntensities + static_cast<std::size_t>(bank) * count;
    const int sx = (x + size / 2) % size;
    const int sy = (y + size / 2) % size;
    const cufftComplex value = spectrum[static_cast<std::size_t>(sy) * size + sx];
    shiftedIntensity[static_cast<std::size_t>(y) * size + x] = value.x * value.x + value.y * value.y;
}

__global__ void multiplySpectraKernel(const cufftComplex* a,
                                      const cufftComplex* b,
                                      cufftComplex* out,
                                      std::size_t count) {
    const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= count) {
        return;
    }

    const cufftComplex av = a[index];
    const cufftComplex bv = b[index];
    out[index].x = av.x * bv.x - av.y * bv.y;
    out[index].y = av.x * bv.y + av.y * bv.x;
}

__global__ void multiplyComplexPairsStackKernel(const cufftComplex* a,
                                                const cufftComplex* b,
                                                cufftComplex* out,
                                                std::size_t countPerSlice,
                                                int sliceCount,
                                                std::size_t sourceSliceStride = 0) {
    const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t totalCount = countPerSlice * static_cast<std::size_t>(max(0, sliceCount));
    if (index >= totalCount) {
        return;
    }
    // sourceSliceStride == 0: slices of `a` are contiguous (stack).
    // sourceSliceStride == 1: every slice reads the same single
    // spectrum at `a` (avoids replicating the driver spectrum).
    const cufftComplex av = sourceSliceStride == 1
        ? a[index % countPerSlice]
        : a[index];
    const cufftComplex bv = b[index];
    out[index].x = av.x * bv.x - av.y * bv.y;
    out[index].y = av.x * bv.y + av.y * bv.x;
}

// Shared-driver multiply: each thread loads its driver element once
// and loops over the kernel slices, instead of re-reading the driver
// once per slice. The float4 form processes two complex elements per
// thread when the slice count is even (16-byte aligned slices).
__global__ void multiplyComplexSharedDriverStackKernel(const cufftComplex* driver,
                                                       const cufftComplex* kernelStack,
                                                       cufftComplex* out,
                                                       std::size_t countPerSlice,
                                                       int sliceCount) {
    const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= countPerSlice) {
        return;
    }
    const cufftComplex av = driver[index];
    for (int s = 0; s < sliceCount; ++s) {
        const std::size_t offset = index + static_cast<std::size_t>(s) * countPerSlice;
        const cufftComplex bv = kernelStack[offset];
        cufftComplex result;
        result.x = av.x * bv.x - av.y * bv.y;
        result.y = av.x * bv.y + av.y * bv.x;
        out[offset] = result;
    }
}

__global__ void multiplyComplexSharedDriverStackVecKernel(const float4* driver,
                                                          const float4* kernelStack,
                                                          float4* out,
                                                          std::size_t pairCount,
                                                          int sliceCount) {
    const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= pairCount) {
        return;
    }
    const float4 d = driver[index];
    for (int s = 0; s < sliceCount; ++s) {
        const std::size_t offset = index + static_cast<std::size_t>(s) * pairCount;
        const float4 k = kernelStack[offset];
        float4 result;
        result.x = d.x * k.x - d.y * k.y;
        result.y = d.x * k.y + d.y * k.x;
        result.z = d.z * k.z - d.w * k.w;
        result.w = d.z * k.w + d.w * k.z;
        out[offset] = result;
    }
}

void launchMultiplyComplexPairsStack(const cufftComplex* imageSpectrum,
                                     const cufftComplex* kernelSpectrumStack,
                                     cufftComplex* out,
                                     std::size_t countPerSlice,
                                     int sliceCount,
                                     std::size_t sourceSliceStride,
                                     cudaStream_t stream) {
    const int block = 256;
    if (sliceCount <= 0 || countPerSlice == 0) {
        return;
    }
    if (sourceSliceStride == 1) {
        const bool vecOk = (countPerSlice % 2U == 0U) &&
                           (reinterpret_cast<std::uintptr_t>(imageSpectrum) % 16U == 0U) &&
                           (reinterpret_cast<std::uintptr_t>(kernelSpectrumStack) % 16U == 0U) &&
                           (reinterpret_cast<std::uintptr_t>(out) % 16U == 0U);
        if (vecOk) {
            const std::size_t pairCount = countPerSlice / 2U;
            const int grid = static_cast<int>((pairCount + block - 1) / block);
            multiplyComplexSharedDriverStackVecKernel<<<grid, block, 0, stream>>>(
                reinterpret_cast<const float4*>(imageSpectrum),
                reinterpret_cast<const float4*>(kernelSpectrumStack),
                reinterpret_cast<float4*>(out),
                pairCount,
                sliceCount);
            return;
        }
        const int grid = static_cast<int>((countPerSlice + block - 1) / block);
        multiplyComplexSharedDriverStackKernel<<<grid, block, 0, stream>>>(
            imageSpectrum, kernelSpectrumStack, out, countPerSlice, sliceCount);
        return;
    }
    const std::size_t totalCount = countPerSlice * static_cast<std::size_t>(sliceCount);
    const int grid = static_cast<int>((totalCount + block - 1) / block);
    multiplyComplexPairsStackKernel<<<grid, block, 0, stream>>>(
        imageSpectrum, kernelSpectrumStack, out, countPerSlice, sliceCount, sourceSliceStride);
}

__global__ void replicateComplexStackKernel(const cufftComplex* src,
                                            int srcSliceCount,
                                            int dstSliceCount,
                                            std::size_t countPerSlice,
                                            cufftComplex* dst) {
    const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t totalCount = countPerSlice * static_cast<std::size_t>(max(0, dstSliceCount));
    if (index >= totalCount) {
        return;
    }
    const int sliceIndex = static_cast<int>(index / countPerSlice);
    const std::size_t sliceOffset = index % countPerSlice;
    const int srcSlice = srcSliceCount > 0 ? sliceIndex % srcSliceCount : 0;
    dst[index] = src[static_cast<std::size_t>(srcSlice) * countPerSlice + sliceOffset];
}

__global__ void extractRealKernel(const cufftComplex* spectrum,
                                  int width,
                                  int height,
                                  int paddedWidth,
                                  float scale,
                                  float* out) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) {
        return;
    }

    const std::size_t outIndex = static_cast<std::size_t>(y) * width + x;
    const std::size_t srcIndex = static_cast<std::size_t>(y) * paddedWidth + x;
    out[outIndex] = fmaxf(0.0f, spectrum[srcIndex].x * scale);
}

__global__ void extractRealStackKernel(const cufftComplex* spectrum,
                                       int width,
                                       int height,
                                       int paddedWidth,
                                       std::size_t countPerSlice,
                                       int sliceCount,
                                       float scale,
                                       float* out) {
    const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t pixelCount = static_cast<std::size_t>(width) * height;
    const std::size_t totalCount = pixelCount * static_cast<std::size_t>(max(0, sliceCount));
    if (index >= totalCount) {
        return;
    }
    const int sliceIndex = static_cast<int>(index / pixelCount);
    const std::size_t pixelOffset = index % pixelCount;
    const int x = static_cast<int>(pixelOffset % static_cast<std::size_t>(width));
    const int y = static_cast<int>(pixelOffset / static_cast<std::size_t>(width));
    const std::size_t srcIndex = static_cast<std::size_t>(sliceIndex) * countPerSlice +
                                 static_cast<std::size_t>(y) * paddedWidth + static_cast<std::size_t>(x);
    out[index] = fmaxf(0.0f, spectrum[srcIndex].x * scale);
}

__global__ void packPlaneTripletsToRgbStackKernel(const float* planeStack,
                                                  std::size_t pixelCount,
                                                  int zoneCount,
                                                  float* outR,
                                                  float* outG,
                                                  float* outB) {
    const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t totalCount = pixelCount * static_cast<std::size_t>(max(0, zoneCount));
    if (index >= totalCount) {
        return;
    }
    const int zoneIndex = static_cast<int>(index / pixelCount);
    const std::size_t pixelOffset = index % pixelCount;
    const std::size_t stackBase = static_cast<std::size_t>(zoneIndex) * pixelCount * 3U;
    outR[index] = planeStack[stackBase + pixelOffset];
    outG[index] = planeStack[stackBase + pixelCount + pixelOffset];
    outB[index] = planeStack[stackBase + pixelCount * 2U + pixelOffset];
}

__global__ void applyShoulderKernel(float* r,
                                    float* g,
                                    float* b,
                                    std::size_t count,
                                    float shoulder) {
    const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= count) {
        return;
    }
    r[index] = softShoulderDevice(r[index], shoulder);
    g[index] = softShoulderDevice(g[index], shoulder);
    b[index] = softShoulderDevice(b[index], shoulder);
}

__global__ void applyShoulderStackKernel(float* r,
                                         float* g,
                                         float* b,
                                         std::size_t pixelCount,
                                         int stackDepth,
                                         float shoulder) {
    const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t totalCount = pixelCount * static_cast<std::size_t>(max(0, stackDepth));
    if (index >= totalCount) {
        return;
    }
    r[index] = softShoulderDevice(r[index], shoulder);
    g[index] = softShoulderDevice(g[index], shoulder);
    b[index] = softShoulderDevice(b[index], shoulder);
}

__global__ void combineRgbKernel(const float* aR,
                                 const float* aG,
                                 const float* aB,
                                 const float* bR,
                                 const float* bG,
                                 const float* bB,
                                 std::size_t count,
                                 float aGain,
                                 float bGain,
                                 float* outR,
                                 float* outG,
                                 float* outB) {
    const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= count) {
        return;
    }
    outR[index] = aR[index] * aGain + bR[index] * bGain;
    outG[index] = aG[index] * aGain + bG[index] * bGain;
    outB[index] = aB[index] * aGain + bB[index] * bGain;
}

// Separable Gaussian blur, horizontal pass. Each block covers a
// 512-pixel row tile with 128 threads, each thread producing 4
// adjacent outputs. Instead of re-reading the shared tile per output,
// the thread walks the input window once and updates all 4 outputs
// (sliding-window register blocking): 1 shared load and 1 weight
// load per input sample for 4 outputs. The shared tile is stored
// swizzled (index + index / 32) so the stride-4 thread access is
// bank-conflict free. Zero-fill outside the frame matches the FFT
// path's zero padding.
__global__ void separableGaussianHorizontalKernel(const float* srcR,
                                                  const float* srcG,
                                                  const float* srcB,
                                                  float* dstR,
                                                  float* dstG,
                                                  float* dstB,
                                                  const float* kernel,
                                                  int kernelRadius,
                                                  int width,
                                                  int height) {
    constexpr int kOutputsPerThread = 4;
    constexpr int kTileWidth = 512;
    constexpr int kThreads = 128;
    const int radius = kernelRadius;
    const int loadWidth = kTileWidth + 2 * radius;
    const int tileSharedCount = loadWidth + ((loadWidth - 1) >> 5) + 1;
    const int wpadLen = 2 * radius + 1 + 2 * (kOutputsPerThread - 1);
    extern __shared__ float smem[];
    float* tileR = smem;
    float* tileG = smem + tileSharedCount;
    float* tileB = smem + 2 * tileSharedCount;
    float* wpad = smem + 3 * tileSharedCount;
    const int tid = static_cast<int>(threadIdx.x);
    const int row = static_cast<int>(blockIdx.y);
    if (row >= height) {
        return;
    }
    const int baseX = static_cast<int>(blockIdx.x) * kTileWidth - radius;
    for (int index = tid; index < loadWidth; index += kThreads) {
        const int x = baseX + index;
        const int swz = index + (index >> 5);
        if (x >= 0 && x < width) {
            const std::size_t srcIndex = static_cast<std::size_t>(row) * static_cast<std::size_t>(width) +
                                         static_cast<std::size_t>(x);
            tileR[swz] = srcR[srcIndex];
            tileG[swz] = srcG[srcIndex];
            tileB[swz] = srcB[srcIndex];
        } else {
            tileR[swz] = 0.0f;
            tileG[swz] = 0.0f;
            tileB[swz] = 0.0f;
        }
    }
    for (int index = tid; index < wpadLen; index += kThreads) {
        const int sourceIndex = index - (kOutputsPerThread - 1);
        wpad[index] = (sourceIndex >= 0 && sourceIndex <= 2 * radius)
            ? kernel[static_cast<std::size_t>(sourceIndex)]
            : 0.0f;
    }
    __syncthreads();

    const int outBase = static_cast<int>(blockIdx.x) * kTileWidth + tid * kOutputsPerThread;
    if (outBase >= width) {
        return;
    }
    float outR[kOutputsPerThread] = {0.0f, 0.0f, 0.0f, 0.0f};
    float outG[kOutputsPerThread] = {0.0f, 0.0f, 0.0f, 0.0f};
    float outB[kOutputsPerThread] = {0.0f, 0.0f, 0.0f, 0.0f};
    constexpr int kPad = kOutputsPerThread - 1;
    float weights[kOutputsPerThread];
#pragma unroll
    for (int k = 0; k < kOutputsPerThread; ++k) {
        weights[k] = wpad[kPad - k];
    }
    const int windowQMax = 2 * radius + kPad;
    int tileIndex = tid * kOutputsPerThread;
    for (int q = 0; q <= windowQMax; ++q, ++tileIndex) {
        const int swz = tileIndex + (tileIndex >> 5);
        const float vR = tileR[swz];
        const float vG = tileG[swz];
        const float vB = tileB[swz];
#pragma unroll
        for (int k = 0; k < kOutputsPerThread; ++k) {
            const float w = weights[k];
            outR[k] = fmaf(w, vR, outR[k]);
            outG[k] = fmaf(w, vG, outG[k]);
            outB[k] = fmaf(w, vB, outB[k]);
        }
        if (q < windowQMax) {
#pragma unroll
            for (int k = kOutputsPerThread - 1; k >= 1; --k) {
                weights[k] = weights[k - 1];
            }
            weights[0] = wpad[kPad + q + 1];
        }
    }
    const std::size_t rowOffset = static_cast<std::size_t>(row) * static_cast<std::size_t>(width);
#pragma unroll
    for (int k = 0; k < kOutputsPerThread; ++k) {
        const int x = outBase + k;
        if (x < width) {
            const std::size_t dstIndex = rowOffset + static_cast<std::size_t>(x);
            dstR[dstIndex] = outR[k];
            dstG[dstIndex] = outG[k];
            dstB[dstIndex] = outB[k];
        }
    }
}

// Separable Gaussian blur, vertical pass. Each block covers a 16x64
// tile with 128 threads (16 x 8), each thread producing 8 adjacent
// outputs in one column using the same sliding-window register
// blocking as the horizontal pass (1 shared load per input row for 8
// outputs, 1 broadcast weight load). Channels are processed one at a
// time through a single shared tile (row stride 18 floats keeps the
// two rows of each warp on disjoint banks) to stay inside the 48 KB
// static shared-memory budget and keep occupancy.
__global__ void separableGaussianVerticalKernel(const float* srcR,
                                                const float* srcG,
                                                const float* srcB,
                                                float* dstR,
                                                float* dstG,
                                                float* dstB,
                                                const float* kernel,
                                                int kernelRadius,
                                                int width,
                                                int height,
                                                const float* baseR,
                                                const float* baseG,
                                                const float* baseB,
                                                float blendGain) {
    constexpr int kOutputsPerThread = 8;
    constexpr int kTileWidth = 16;
    constexpr int kTileHeight = 64;
    constexpr int kRowStride = 18;
    constexpr int kPad = kOutputsPerThread - 1;
    const int radius = kernelRadius;
    const int loadRows = kTileHeight + 2 * radius;
    const int wpadLen = 2 * radius + 1 + 2 * kPad;
    extern __shared__ float smem[];
    float* tile = smem;
    float* wpad = smem + loadRows * kRowStride;
    const int tx = static_cast<int>(threadIdx.x);
    const int ty = static_cast<int>(threadIdx.y);
    const int tid = ty * kTileWidth + tx;
    constexpr int kThreads = kTileWidth * (kTileHeight / kOutputsPerThread);
    for (int index = tid; index < wpadLen; index += kThreads) {
        const int sourceIndex = index - kPad;
        wpad[index] = (sourceIndex >= 0 && sourceIndex <= 2 * radius)
            ? kernel[static_cast<std::size_t>(sourceIndex)]
            : 0.0f;
    }
    const int baseX = static_cast<int>(blockIdx.x) * kTileWidth;
    const int tileBaseY = static_cast<int>(blockIdx.y) * kTileHeight - radius;
    const int outY0 = static_cast<int>(blockIdx.y) * kTileHeight + ty * kOutputsPerThread;
    const int x = baseX + tx;
    const int windowQMax = 2 * radius + kPad;
    const float* srcChannels[3] = {srcR, srcG, srcB};
    float* dstChannels[3] = {dstR, dstG, dstB};
    const float* baseChannels[3] = {baseR, baseG, baseB};
    for (int channel = 0; channel < 3; ++channel) {
        const float* src = srcChannels[channel];
        float* dst = dstChannels[channel];
        const float* base = baseChannels[channel];
        const int loadCount = loadRows * kTileWidth;
        for (int index = tid; index < loadCount; index += kThreads) {
            const int loadRow = index / kTileWidth;
            const int loadCol = index % kTileWidth;
            const int gx = baseX + loadCol;
            const int gy = tileBaseY + loadRow;
            float value = 0.0f;
            if (gx >= 0 && gx < width && gy >= 0 && gy < height) {
                value = src[static_cast<std::size_t>(gy) * static_cast<std::size_t>(width) +
                            static_cast<std::size_t>(gx)];
            }
            tile[loadRow * kRowStride + loadCol] = value;
        }
        __syncthreads();

        float out[kOutputsPerThread] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float weights[kOutputsPerThread];
#pragma unroll
        for (int k = 0; k < kOutputsPerThread; ++k) {
            weights[k] = wpad[kPad - k];
        }
        const int tileColumnBase = (ty * kOutputsPerThread) * kRowStride + tx;
        for (int q = 0; q <= windowQMax; ++q) {
            const float v = tile[tileColumnBase + q * kRowStride];
#pragma unroll
            for (int k = 0; k < kOutputsPerThread; ++k) {
                out[k] = fmaf(weights[k], v, out[k]);
            }
            if (q < windowQMax) {
#pragma unroll
                for (int k = kOutputsPerThread - 1; k >= 1; --k) {
                    weights[k] = weights[k - 1];
                }
                weights[0] = wpad[kPad + q + 1];
            }
        }
        if (x < width) {
#pragma unroll
            for (int k = 0; k < kOutputsPerThread; ++k) {
                const int y = outY0 + k;
                if (y < height) {
                    const std::size_t dstIndex =
                        static_cast<std::size_t>(y) * static_cast<std::size_t>(width) +
                        static_cast<std::size_t>(x);
                    const float value = base != nullptr
                        ? base[dstIndex] + blendGain * out[k]
                        : out[k];
                    dst[dstIndex] = value;
                }
            }
        }
        if (channel < 2) {
            __syncthreads();
        }
    }
}

__global__ void combineRgbStackKernel(const float* aR,
                                      const float* aG,
                                      const float* aB,
                                      const float* bR,
                                      const float* bG,
                                      const float* bB,
                                      std::size_t pixelCount,
                                      int stackDepth,
                                      float aGain,
                                      float bGain,
                                      float* outR,
                                      float* outG,
                                      float* outB) {
    const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t totalCount = pixelCount * static_cast<std::size_t>(max(0, stackDepth));
    if (index >= totalCount) {
        return;
    }
    outR[index] = aR[index] * aGain + bR[index] * bGain;
    outG[index] = aG[index] * aGain + bG[index] * bGain;
    outB[index] = aB[index] * aGain + bB[index] * bGain;
}

__device__ inline float fieldZoneWeightAtPixel(int localX,
                                               int localY,
                                               int tileOriginX,
                                               int tileOriginY,
                                               int frameX1,
                                               int frameY1,
                                               int frameWidth,
                                               int frameHeight,
                                               int zoneX,
                                               int zoneY,
                                               float gain) {
    const float denomX = static_cast<float>(max(1, frameWidth - 1));
    const float denomY = static_cast<float>(max(1, frameHeight - 1));
    const float px = (static_cast<float>(tileOriginX + localX - frameX1) / denomX) * 2.0f;
    const float py = (static_cast<float>(tileOriginY + localY - frameY1) / denomY) * 2.0f;
    const float wx = fmaxf(0.0f, 1.0f - fabsf(px - static_cast<float>(zoneX)));
    const float wy = fmaxf(0.0f, 1.0f - fabsf(py - static_cast<float>(zoneY)));
    return wx * wy * gain;
}

__global__ void accumulateWeightedRgbKernel(const float* srcR,
                                            const float* srcG,
                                            const float* srcB,
                                            int width,
                                            int height,
                                            int tileOriginX,
                                            int tileOriginY,
                                            int frameX1,
                                            int frameY1,
                                            int frameWidth,
                                            int frameHeight,
                                            int zoneX,
                                            int zoneY,
                                            float gain,
                                            float* dstR,
                                            float* dstG,
                                            float* dstB) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) {
        return;
    }

    const float weight = fieldZoneWeightAtPixel(
        x, y, tileOriginX, tileOriginY, frameX1, frameY1, frameWidth, frameHeight, zoneX, zoneY, gain);
    if (weight <= 0.0f) {
        return;
    }

    const std::size_t index = static_cast<std::size_t>(y) * width + x;
    dstR[index] += srcR[index] * weight;
    dstG[index] += srcG[index] * weight;
    dstB[index] += srcB[index] * weight;
}

__global__ void accumulateWeightedRgbLegacyKernel(const float* srcR,
                                                  const float* srcG,
                                                  const float* srcB,
                                                  int width,
                                                  int height,
                                                  int zoneX,
                                                  int zoneY,
                                                  float gain,
                                                  float* dstR,
                                                  float* dstG,
                                                  float* dstB) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) {
        return;
    }

    const float denomX = static_cast<float>(max(1, width - 1));
    const float denomY = static_cast<float>(max(1, height - 1));
    const float px = (static_cast<float>(x) / denomX) * 2.0f;
    const float py = (static_cast<float>(y) / denomY) * 2.0f;
    const float wx = fmaxf(0.0f, 1.0f - fabsf(px - static_cast<float>(zoneX)));
    const float wy = fmaxf(0.0f, 1.0f - fabsf(py - static_cast<float>(zoneY)));
    const float weight = wx * wy * gain;
    if (weight <= 0.0f) {
        return;
    }

    const std::size_t index = static_cast<std::size_t>(y) * width + x;
    dstR[index] += srcR[index] * weight;
    dstG[index] += srcG[index] * weight;
    dstB[index] += srcB[index] * weight;
}

__global__ void accumulateWeightedPlaneKernel(const float* srcPlane,
                                              int width,
                                              int height,
                                              int tileOriginX,
                                              int tileOriginY,
                                              int frameX1,
                                              int frameY1,
                                              int frameWidth,
                                              int frameHeight,
                                              int zoneX,
                                              int zoneY,
                                              float gain,
                                              float* dstPlane) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) {
        return;
    }

    const float weight = fieldZoneWeightAtPixel(
        x, y, tileOriginX, tileOriginY, frameX1, frameY1, frameWidth, frameHeight, zoneX, zoneY, gain);
    if (weight <= 0.0f) {
        return;
    }

    const std::size_t index = static_cast<std::size_t>(y) * width + x;
    dstPlane[index] += srcPlane[index] * weight;
}

__global__ void accumulateWeightedPlaneTileKernel(const float* srcPlane,
                                                  int srcWidth,
                                                  int srcHeight,
                                                  int srcOffsetX,
                                                  int srcOffsetY,
                                                  int tileWidth,
                                                  int tileHeight,
                                                  int dstTileX,
                                                  int dstTileY,
                                                  int dstWidth,
                                                  int dstHeight,
                                                  int frameX1,
                                                  int frameY1,
                                                  int frameWidth,
                                                  int frameHeight,
                                                  int zoneX,
                                                  int zoneY,
                                                  float gain,
                                                  float* dstPlane) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= tileWidth || y >= tileHeight) {
        return;
    }

    const int srcX = srcOffsetX + x;
    const int srcY = srcOffsetY + y;
    const int dstX = dstTileX + x;
    const int dstY = dstTileY + y;
    if (srcX < 0 || srcX >= srcWidth || srcY < 0 || srcY >= srcHeight ||
        dstX < 0 || dstX >= dstWidth || dstY < 0 || dstY >= dstHeight) {
        return;
    }

    const float weight = fieldZoneWeightAtPixel(
        x, y, dstTileX, dstTileY, frameX1, frameY1, frameWidth, frameHeight, zoneX, zoneY, gain);
    if (weight <= 0.0f) {
        return;
    }

    const std::size_t srcIndex = static_cast<std::size_t>(srcY) * srcWidth + srcX;
    const std::size_t dstIndex = static_cast<std::size_t>(dstY) * dstWidth + dstX;
    dstPlane[dstIndex] += srcPlane[srcIndex] * weight;
}

__global__ void accumulateWeightedRgbStackKernel(const float* srcR,
                                                 const float* srcG,
                                                 const float* srcB,
                                                 int width,
                                                 int height,
                                                 int tileOriginX,
                                                 int tileOriginY,
                                                 int frameX1,
                                                 int frameY1,
                                                 int frameWidth,
                                                 int frameHeight,
                                                 std::size_t pixelCount,
                                                 int zoneCount,
                                                 float* dstR,
                                                 float* dstG,
                                                 float* dstB) {
    const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= pixelCount) {
        return;
    }
    const int x = static_cast<int>(index % static_cast<std::size_t>(width));
    const int y = static_cast<int>(index / static_cast<std::size_t>(width));
    float outRv = 0.0f;
    float outGv = 0.0f;
    float outBv = 0.0f;
    for (int zoneIndex = 0; zoneIndex < zoneCount; ++zoneIndex) {
        const int zoneX = zoneIndex % 3;
        const int zoneY = zoneIndex / 3;
        const float weight = fieldZoneWeightAtPixel(
            x, y, tileOriginX, tileOriginY, frameX1, frameY1, frameWidth, frameHeight, zoneX, zoneY, 1.0f);
        if (weight <= 0.0f) {
            continue;
        }
        const std::size_t srcIndex = static_cast<std::size_t>(zoneIndex) * pixelCount + index;
        outRv += srcR[srcIndex] * weight;
        outGv += srcG[srcIndex] * weight;
        outBv += srcB[srcIndex] * weight;
    }
    dstR[index] = outRv;
    dstG[index] = outGv;
    dstB[index] = outBv;
}

__global__ void accumulateWeightedPlanesStackKernel(const float* planeStack,
                                                    std::size_t pixelCount,
                                                    int width,
                                                    int height,
                                                    int tileOriginX,
                                                    int tileOriginY,
                                                    int frameX1,
                                                    int frameY1,
                                                    int frameWidth,
                                                    int frameHeight,
                                                    int zoneCount,
                                                    int binCount,
                                                    int binIndex,
                                                    float* dstPlane) {
    const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= pixelCount) {
        return;
    }
    const int x = static_cast<int>(index % static_cast<std::size_t>(width));
    const int y = static_cast<int>(index / static_cast<std::size_t>(width));
    float outValue = 0.0f;
    for (int zoneIndex = 0; zoneIndex < zoneCount; ++zoneIndex) {
        const int zoneX = zoneIndex % 3;
        const int zoneY = zoneIndex / 3;
        const float weight = fieldZoneWeightAtPixel(
            x, y, tileOriginX, tileOriginY, frameX1, frameY1, frameWidth, frameHeight, zoneX, zoneY, 1.0f);
        if (weight <= 0.0f) {
            continue;
        }
        const std::size_t srcIndex = (static_cast<std::size_t>(zoneIndex) * binCount + static_cast<std::size_t>(binIndex)) * pixelCount + index;
        outValue += planeStack[srcIndex] * weight;
    }
    dstPlane[index] = outValue;
}

__global__ void applyCreativeFringeKernel(const float* srcR,
                                          const float* srcG,
                                          const float* srcB,
                                          int width,
                                          int height,
                                          float fringeAmount,
                                          float* outR,
                                          float* outG,
                                          float* outB,
                                          float* previewR,
                                          float* previewG,
                                          float* previewB) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) {
        return;
    }

    const float cx = static_cast<float>(max(0, width - 1)) * 0.5f;
    const float cy = static_cast<float>(max(0, height - 1)) * 0.5f;
    const float dx = static_cast<float>(x) - cx;
    const float dy = static_cast<float>(y) - cy;
    const float length = sqrtf(dx * dx + dy * dy);
    const float invLength = length > 1e-6f ? 1.0f / length : 0.0f;
    const float shiftX = dx * invLength * fringeAmount;
    const float shiftY = dy * invLength * fringeAmount;

    const std::size_t index = static_cast<std::size_t>(y) * width + x;
    const float red = samplePlaneBilinearDevice(srcR, width, height, static_cast<float>(x) + shiftX, static_cast<float>(y) + shiftY);
    const float green = samplePlaneBilinearDevice(srcG, width, height, static_cast<float>(x), static_cast<float>(y));
    const float blue = samplePlaneBilinearDevice(srcB, width, height, static_cast<float>(x) - shiftX, static_cast<float>(y) - shiftY);

    outR[index] = red;
    outG[index] = green;
    outB[index] = blue;
    if (previewR != nullptr && previewG != nullptr && previewB != nullptr) {
        previewR[index] = fabsf(red - srcR[index]);
        previewG[index] = fabsf(green - srcG[index]);
        previewB[index] = fabsf(blue - srcB[index]);
    }
}

__global__ void lumaReduceKernel(const float* r,
                                 const float* g,
                                 const float* b,
                                 std::size_t count,
                                 float* sum) {
    float local = 0.0f;
    for (std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < count;
         index += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
        local += safeLumaDevice(r[index], g[index], b[index]);
    }
    const float reduced = blockReduceSum(local);
    if (threadIdx.x == 0) {
        atomicAdd(sum, reduced);
    }
}

__global__ void scaleRgbKernel(float* r,
                               float* g,
                               float* b,
                               std::size_t count,
                               float scale) {
    const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= count) {
        return;
    }
    r[index] *= scale;
    g[index] *= scale;
    b[index] *= scale;
}

__global__ void scaleRgbByScalarKernel(float* r,
                                       float* g,
                                       float* b,
                                       std::size_t count,
                                       const float* scale) {
    const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= count) {
        return;
    }
    const float value = scale != nullptr ? scale[0] : 1.0f;
    r[index] *= value;
    g[index] *= value;
    b[index] *= value;
}

__global__ void computeScalarScaleKernel(const float* sum,
                                         float epsilon,
                                         float* outScale) {
    if (blockIdx.x != 0 || threadIdx.x != 0 || outScale == nullptr) {
        return;
    }
    const float value = (sum != nullptr) ? sum[0] : 0.0f;
    outScale[0] = value > epsilon ? 1.0f / value : 1.0f;
}

__global__ void computePreserveScaleKernelCuda(const float* inputEnergy,
                                               const float* effectEnergy,
                                               float epsilon,
                                               float* outScale) {
    if (blockIdx.x != 0 || threadIdx.x != 0 || outScale == nullptr) {
        return;
    }
    const float inputValue = (inputEnergy != nullptr) ? inputEnergy[0] : 0.0f;
    const float effectValue = (effectEnergy != nullptr) ? effectEnergy[0] : 0.0f;
    outScale[0] = effectValue > epsilon ? (inputValue / effectValue) : 1.0f;
}

__global__ void scaleBufferByScalarKernel(float* values,
                                          std::size_t count,
                                          const float* scale) {
    const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= count) {
        return;
    }
    values[index] *= (scale != nullptr ? scale[0] : 1.0f);
}

// Same arithmetic as computeScalarScaleKernel + scaleBufferByScalarKernel,
// fused into one launch: every thread recomputes the identical scalar from
// the reduced sum and scales its element.
__global__ void scaleBufferByNormalizedSumKernel(float* values,
                                                 std::size_t count,
                                                 const float* sum,
                                                 float epsilon) {
    const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= count) {
        return;
    }
    const float total = (sum != nullptr) ? sum[0] : 0.0f;
    const float scale = total > epsilon ? (1.0f / total) : 1.0f;
    values[index] *= scale;
}

// Fused three-buffer sum reduction for the final PSF bank normalization
// (core/full/structure): one pass over all three kernels instead of three
// separate reduce + scale pairs per wavelength.
__global__ void reduce3ScalarSumKernel(const float* a,
                                       const float* b,
                                       const float* c,
                                       std::size_t count,
                                       float* outSums) {
    float localA = 0.0f;
    float localB = 0.0f;
    float localC = 0.0f;
    for (std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < count;
         index += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
        localA += a[index];
        localB += b[index];
        localC += c[index];
    }
    const float reducedA = blockReduceSum(localA);
    __syncthreads();
    const float reducedB = blockReduceSum(localB);
    __syncthreads();
    const float reducedC = blockReduceSum(localC);
    if (threadIdx.x == 0) {
        atomicAdd(outSums + 0, reducedA);
        atomicAdd(outSums + 1, reducedB);
        atomicAdd(outSums + 2, reducedC);
    }
}

__global__ void computeScalarScale3Kernel(const float* sums,
                                          float epsilon,
                                          float* outScales) {
    if (blockIdx.x != 0 || threadIdx.x != 0 || outScales == nullptr) {
        return;
    }
    for (int i = 0; i < 3; ++i) {
        const float value = sums != nullptr ? sums[i] : 0.0f;
        outScales[i] = value > epsilon ? (1.0f / value) : 1.0f;
    }
}

__global__ void scaleBuffers3ByScalarKernel(float* a,
                                            float* b,
                                            float* c,
                                            std::size_t count,
                                            const float* scales) {
    const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= count) {
        return;
    }
    a[index] *= scales[0];
    b[index] *= scales[1];
    c[index] *= scales[2];
}

__global__ void mapSpectralKernel(const float* bin0,
                                  const float* bin1,
                                  const float* bin2,
                                  const float* bin3,
                                  const float* bin4,
                                  const float* bin5,
                                  const float* bin6,
                                  const float* bin7,
                                  const float* bin8,
                                  std::size_t count,
                                  SpectralMapConfigGpu config,
                                  float force,
                                  float saturation,
                                  int chromaticAffectsLuma,
                                  float* outR,
                                  float* outG,
                                  float* outB) {
    const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= count) {
        return;
    }

    float spectralBins[kLensDiffMaxSpectralBins] = {
        bin0[index],
        bin1[index],
        bin2[index],
        bin3[index],
        bin4[index],
        bin5[index],
        bin6[index],
        bin7[index],
        bin8[index],
    };

    float naturalR = 0.0f;
    float naturalG = 0.0f;
    float naturalB = 0.0f;
    float styleR = 0.0f;
    float styleG = 0.0f;
    float styleB = 0.0f;
    mulSpectralMatrixDevice(config.naturalMatrix, config.binCount, spectralBins, &naturalR, &naturalG, &naturalB);
    mulSpectralMatrixDevice(config.styleMatrix, config.binCount, spectralBins, &styleR, &styleG, &styleB);

    float r = naturalR * (1.0f - force) + styleR * force;
    float g = naturalG * (1.0f - force) + styleG * force;
    float b = naturalB * (1.0f - force) + styleB * force;

    r = fmaxf(0.0f, r);
    g = fmaxf(0.0f, g);
    b = fmaxf(0.0f, b);

    const float gray = safeLumaDevice(r, g, b);
    r = gray + (r - gray) * saturation;
    g = gray + (g - gray) * saturation;
    b = gray + (b - gray) * saturation;

    if (chromaticAffectsLuma == 0) {
        const float targetLuma = safeLumaDevice(naturalR, naturalG, naturalB);
        const float currentLuma = safeLumaDevice(r, g, b);
        if (currentLuma > 1e-6f) {
            const float scale = targetLuma / currentLuma;
            r *= scale;
            g *= scale;
            b *= scale;
        }
    }

    outR[index] = r;
    outG[index] = g;
    outB[index] = b;
}

// Fused extract+map for the VkFFT R2C stack: reads the clamped frame
// region straight out of the padded work stack (slice-major) and maps
// all active bins to RGB in one pass, skipping per-bin frame planes.
__global__ void mapSpectralR2CStackKernel(const float* workStack,
                                          int rowStrideFloats,
                                          std::size_t sliceStrideFloats,
                                          int width,
                                          int height,
                                          int binCount,
                                          float scale,
                                          SpectralMapConfigGpu config,
                                          float force,
                                          float saturation,
                                          int chromaticAffectsLuma,
                                          float* outR,
                                          float* outG,
                                          float* outB,
                                          float* energyAccum = nullptr) {
    const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t count = static_cast<std::size_t>(width) * static_cast<std::size_t>(height);
    float localEnergy = 0.0f;
    if (index < count) {
        const int y = static_cast<int>(index / static_cast<std::size_t>(width));
        const int x = static_cast<int>(index % static_cast<std::size_t>(width));
        const float* base = workStack +
            static_cast<std::size_t>(y) * static_cast<std::size_t>(rowStrideFloats) +
            static_cast<std::size_t>(x);

        float spectralBins[kLensDiffMaxSpectralBins] = {0.0f};
        const int localBinCount = min(binCount, kLensDiffMaxSpectralBins);
        for (int i = 0; i < localBinCount; ++i) {
            spectralBins[i] = fmaxf(0.0f, base[static_cast<std::size_t>(i) * sliceStrideFloats] * scale);
        }

        float naturalR = 0.0f;
        float naturalG = 0.0f;
        float naturalB = 0.0f;
        float styleR = 0.0f;
        float styleG = 0.0f;
        float styleB = 0.0f;
        mulSpectralMatrixDevice(config.naturalMatrix, config.binCount, spectralBins, &naturalR, &naturalG, &naturalB);
        mulSpectralMatrixDevice(config.styleMatrix, config.binCount, spectralBins, &styleR, &styleG, &styleB);

        float r = naturalR * (1.0f - force) + styleR * force;
        float g = naturalG * (1.0f - force) + styleG * force;
        float b = naturalB * (1.0f - force) + styleB * force;

        r = fmaxf(0.0f, r);
        g = fmaxf(0.0f, g);
        b = fmaxf(0.0f, b);

        const float gray = safeLumaDevice(r, g, b);
        r = gray + (r - gray) * saturation;
        g = gray + (g - gray) * saturation;
        b = gray + (b - gray) * saturation;

        if (chromaticAffectsLuma == 0) {
            const float targetLuma = safeLumaDevice(naturalR, naturalG, naturalB);
            const float currentLuma = safeLumaDevice(r, g, b);
            if (currentLuma > 1e-6f) {
                const float scaleLuma = targetLuma / currentLuma;
                r *= scaleLuma;
                g *= scaleLuma;
                b *= scaleLuma;
            }
        }

        outR[index] = r;
        outG[index] = g;
        outB[index] = b;
        if (energyAccum != nullptr) {
            localEnergy = safeLumaDevice(r, g, b);
        }
    }
    if (energyAccum != nullptr) {
        const float reduced = blockReduceSum(localEnergy);
        if (threadIdx.x == 0) {
            atomicAdd(energyAccum, reduced);
        }
    }
}

// Fused zone map + bilinear field-zone accumulation: reads the padded
// FFT work stack once and adds the weighted RGB contribution straight
// into the accumulated destination plane set. Pixels outside the zone's
// tent support return before touching the work stack (each 3x3 zone only
// covers between 25% and 100% of the frame).
__global__ void mapSpectralR2CStackAccumulateKernel(const float* workStack,
                                                    int rowStrideFloats,
                                                    std::size_t sliceStrideFloats,
                                                    int width,
                                                    int height,
                                                    int binCount,
                                                    float scale,
                                                    SpectralMapConfigGpu config,
                                                    float force,
                                                    float saturation,
                                                    int chromaticAffectsLuma,
                                                    int zoneX,
                                                    int zoneY,
                                                    int regionX,
                                                    int regionY,
                                                    int regionWidth,
                                                    int regionHeight,
                                                    float* outR,
                                                    float* outG,
                                                    float* outB) {
    const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t count =
        static_cast<std::size_t>(regionWidth) * static_cast<std::size_t>(regionHeight);
    if (index >= count) {
        return;
    }
    const int localY = static_cast<int>(index / static_cast<std::size_t>(regionWidth));
    const int x = regionX + static_cast<int>(index % static_cast<std::size_t>(regionWidth));
    const int y = regionY + localY;
    const std::size_t outIndex = static_cast<std::size_t>(y) * static_cast<std::size_t>(width) +
                                 static_cast<std::size_t>(x);
    const float denomX = static_cast<float>(max(1, width - 1));
    const float denomY = static_cast<float>(max(1, height - 1));
    const float px = (static_cast<float>(x) / denomX) * 2.0f;
    const float py = (static_cast<float>(y) / denomY) * 2.0f;
    const float wx = fmaxf(0.0f, 1.0f - fabsf(px - static_cast<float>(zoneX)));
    const float wy = fmaxf(0.0f, 1.0f - fabsf(py - static_cast<float>(zoneY)));
    const float weight = wx * wy;
    if (weight <= 0.0f) {
        return;
    }

    const float* base = workStack +
        static_cast<std::size_t>(y) * static_cast<std::size_t>(rowStrideFloats) +
        static_cast<std::size_t>(x);
    float spectralBins[kLensDiffMaxSpectralBins] = {0.0f};
    const int localBinCount = min(binCount, kLensDiffMaxSpectralBins);
    for (int i = 0; i < localBinCount; ++i) {
        spectralBins[i] = fmaxf(0.0f, base[static_cast<std::size_t>(i) * sliceStrideFloats] * scale);
    }

    float naturalR = 0.0f;
    float naturalG = 0.0f;
    float naturalB = 0.0f;
    float styleR = 0.0f;
    float styleG = 0.0f;
    float styleB = 0.0f;
    mulSpectralMatrixDevice(config.naturalMatrix, config.binCount, spectralBins, &naturalR, &naturalG, &naturalB);
    mulSpectralMatrixDevice(config.styleMatrix, config.binCount, spectralBins, &styleR, &styleG, &styleB);

    float r = naturalR * (1.0f - force) + styleR * force;
    float g = naturalG * (1.0f - force) + styleG * force;
    float b = naturalB * (1.0f - force) + styleB * force;

    r = fmaxf(0.0f, r);
    g = fmaxf(0.0f, g);
    b = fmaxf(0.0f, b);

    const float gray = safeLumaDevice(r, g, b);
    r = gray + (r - gray) * saturation;
    g = gray + (g - gray) * saturation;
    b = gray + (b - gray) * saturation;

    if (chromaticAffectsLuma == 0) {
        const float targetLuma = safeLumaDevice(naturalR, naturalG, naturalB);
        const float currentLuma = safeLumaDevice(r, g, b);
        if (currentLuma > 1e-6f) {
            const float scaleLuma = targetLuma / currentLuma;
            r *= scaleLuma;
            g *= scaleLuma;
            b *= scaleLuma;
        }
    }

    outR[outIndex] += r * weight;
    outG[outIndex] += g * weight;
    outB[outIndex] += b * weight;
}

// Fused Split field-zone map + shoulder + combine + weighted accumulate.
// Reads the Core slices followed by the Structure slices straight out of the
// padded R2C work stack, computes both RGB maps at this pixel, applies each
// effect's shoulder and the gain combine, and adds the weighted contribution
// to the final effect/core/structure planes. Replaces per-zone extraction,
// two full-frame maps, shoulder passes, combine and three accumulate passes.
__global__ void mapSpectralR2CSplitAccumulateKernel(const float* workStack,
                                                    int rowStrideFloats,
                                                    std::size_t sliceStrideFloats,
                                                    int width,
                                                    int height,
                                                    int binCount,
                                                    float scale,
                                                    SpectralMapConfigGpu config,
                                                    float force,
                                                    float saturation,
                                                    int chromaticAffectsLuma,
                                                    int zoneX,
                                                    int zoneY,
                                                    int regionX,
                                                    int regionY,
                                                    int regionWidth,
                                                    int regionHeight,
                                                    float coreShoulder,
                                                    float structureShoulder,
                                                    float coreGain,
                                                    float structureGain,
                                                    float* outEffectR,
                                                    float* outEffectG,
                                                    float* outEffectB,
                                                    float* outCoreR,
                                                    float* outCoreG,
                                                    float* outCoreB,
                                                    float* outStructureR,
                                                    float* outStructureG,
                                                    float* outStructureB) {
    const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t count =
        static_cast<std::size_t>(regionWidth) * static_cast<std::size_t>(regionHeight);
    if (index >= count) {
        return;
    }
    const int localY = static_cast<int>(index / static_cast<std::size_t>(regionWidth));
    const int x = regionX + static_cast<int>(index % static_cast<std::size_t>(regionWidth));
    const int y = regionY + localY;
    const std::size_t outIndex = static_cast<std::size_t>(y) * static_cast<std::size_t>(width) +
                                 static_cast<std::size_t>(x);
    const float denomX = static_cast<float>(max(1, width - 1));
    const float denomY = static_cast<float>(max(1, height - 1));
    const float px = (static_cast<float>(x) / denomX) * 2.0f;
    const float py = (static_cast<float>(y) / denomY) * 2.0f;
    const float wx = fmaxf(0.0f, 1.0f - fabsf(px - static_cast<float>(zoneX)));
    const float wy = fmaxf(0.0f, 1.0f - fabsf(py - static_cast<float>(zoneY)));
    const float weight = wx * wy;
    if (weight <= 0.0f) {
        return;
    }

    const float* base = workStack +
        static_cast<std::size_t>(y) * static_cast<std::size_t>(rowStrideFloats) +
        static_cast<std::size_t>(x);
    const int localBinCount = min(binCount, kLensDiffMaxSpectralBins);
    float coreBins[kLensDiffMaxSpectralBins] = {0.0f};
    float structureBins[kLensDiffMaxSpectralBins] = {0.0f};
    for (int i = 0; i < localBinCount; ++i) {
        coreBins[i] = fmaxf(0.0f,
                            base[static_cast<std::size_t>(i) * sliceStrideFloats] * scale);
        structureBins[i] = fmaxf(0.0f,
                                 base[static_cast<std::size_t>(localBinCount + i) * sliceStrideFloats] * scale);
    }

    float coreR = 0.0f;
    float coreG = 0.0f;
    float coreB = 0.0f;
    float structureR = 0.0f;
    float structureG = 0.0f;
    float structureB = 0.0f;
    mapSpectralBinsToRgbDevice(coreBins,
                               config.naturalMatrix,
                               config.styleMatrix,
                               config.binCount,
                               force,
                               saturation,
                               chromaticAffectsLuma,
                               &coreR,
                               &coreG,
                               &coreB);
    mapSpectralBinsToRgbDevice(structureBins,
                               config.naturalMatrix,
                               config.styleMatrix,
                               config.binCount,
                               force,
                               saturation,
                               chromaticAffectsLuma,
                               &structureR,
                               &structureG,
                               &structureB);

    if (coreShoulder > 0.0f) {
        coreR = softShoulderDevice(coreR, coreShoulder);
        coreG = softShoulderDevice(coreG, coreShoulder);
        coreB = softShoulderDevice(coreB, coreShoulder);
    }
    if (structureShoulder > 0.0f) {
        structureR = softShoulderDevice(structureR, structureShoulder);
        structureG = softShoulderDevice(structureG, structureShoulder);
        structureB = softShoulderDevice(structureB, structureShoulder);
    }

    if (outCoreR != nullptr) {
        outCoreR[outIndex] += coreR * weight;
        outCoreG[outIndex] += coreG * weight;
        outCoreB[outIndex] += coreB * weight;
    }
    if (outStructureR != nullptr) {
        outStructureR[outIndex] += structureR * weight;
        outStructureG[outIndex] += structureG * weight;
        outStructureB[outIndex] += structureB * weight;
    }
    const float effectR = coreR * coreGain + structureR * structureGain;
    const float effectG = coreG * coreGain + structureG * structureGain;
    const float effectB = coreB * coreGain + structureB * structureGain;
    outEffectR[outIndex] += effectR * weight;
    outEffectG[outIndex] += effectG * weight;
    outEffectB[outIndex] += effectB * weight;
}

__global__ void mapSpectralStackKernel(const float* planeStack,
                                       std::size_t pixelCount,
                                       int zoneCount,
                                       int binCount,
                                       SpectralMapConfigGpu config,
                                       float force,
                                       float saturation,
                                       int chromaticAffectsLuma,
                                       float* outR,
                                       float* outG,
                                       float* outB) {
    const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t totalCount = pixelCount * static_cast<std::size_t>(max(0, zoneCount));
    if (index >= totalCount) {
        return;
    }

    const int zoneIndex = static_cast<int>(index / pixelCount);
    const std::size_t pixelOffset = index % pixelCount;
    float spectralBins[kLensDiffMaxSpectralBins] = {0.0f};
    const int localBinCount = min(binCount, kLensDiffMaxSpectralBins);
    for (int i = 0; i < localBinCount; ++i) {
        const std::size_t srcIndex = (static_cast<std::size_t>(zoneIndex) * binCount + static_cast<std::size_t>(i)) * pixelCount + pixelOffset;
        spectralBins[i] = planeStack[srcIndex];
    }

    float naturalR = 0.0f;
    float naturalG = 0.0f;
    float naturalB = 0.0f;
    float styleR = 0.0f;
    float styleG = 0.0f;
    float styleB = 0.0f;
    mulSpectralMatrixDevice(config.naturalMatrix, config.binCount, spectralBins, &naturalR, &naturalG, &naturalB);
    mulSpectralMatrixDevice(config.styleMatrix, config.binCount, spectralBins, &styleR, &styleG, &styleB);

    float r = naturalR * (1.0f - force) + styleR * force;
    float g = naturalG * (1.0f - force) + styleG * force;
    float b = naturalB * (1.0f - force) + styleB * force;

    r = fmaxf(0.0f, r);
    g = fmaxf(0.0f, g);
    b = fmaxf(0.0f, b);

    const float gray = safeLumaDevice(r, g, b);
    r = gray + (r - gray) * saturation;
    g = gray + (g - gray) * saturation;
    b = gray + (b - gray) * saturation;

    if (chromaticAffectsLuma == 0) {
        const float targetLuma = safeLumaDevice(naturalR, naturalG, naturalB);
        const float currentLuma = safeLumaDevice(r, g, b);
        if (currentLuma > 1e-6f) {
            const float scale = targetLuma / currentLuma;
            r *= scale;
            g *= scale;
            b *= scale;
        }
    }

    outR[index] = r;
    outG[index] = g;
    outB[index] = b;
}

__global__ void packGrayDebugKernel(const float* gray,
                                    std::size_t count,
                                    float* packed) {
    const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= count) {
        return;
    }
    const float v = gray[index];
    packed[index * 4U + 0U] = v;
    packed[index * 4U + 1U] = v;
    packed[index * 4U + 2U] = v;
    packed[index * 4U + 3U] = 1.0f;
}

__global__ void packRgbDebugKernel(const float* r,
                                   const float* g,
                                   const float* b,
                                   const float* a,
                                   std::size_t count,
                                   float alphaValue,
                                   float* packed) {
    const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= count) {
        return;
    }
    packed[index * 4U + 0U] = r[index];
    packed[index * 4U + 1U] = g[index];
    packed[index * 4U + 2U] = b[index];
    packed[index * 4U + 3U] = a != nullptr ? a[index] : alphaValue;
}

__global__ void compositeFinalKernel(const float* srcR,
                                     const float* srcG,
                                     const float* srcB,
                                     const float* srcA,
                                     const float* redistR,
                                     const float* redistG,
                                     const float* redistB,
                                     const float* effectR,
                                     const float* effectG,
                                     const float* effectB,
                                     std::size_t count,
                                     float coreCompensation,
                                     float effectGain,
                                     float maxRedistributedSubtractScale,
                                     int transfer,
                                     const float* effectPreserveScale,
                                     float* packed) {
    const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= count) {
        return;
    }

    const float preserve = effectPreserveScale != nullptr ? effectPreserveScale[0] : 1.0f;
    const float scaledEffectR = effectR[index] * preserve;
    const float scaledEffectG = effectG[index] * preserve;
    const float scaledEffectB = effectB[index] * preserve;
    const float rawR = fmaxf(0.0f, srcR[index] - coreCompensation * redistR[index] + effectGain * scaledEffectR);
    const float rawG = fmaxf(0.0f, srcG[index] - coreCompensation * redistG[index] + effectGain * scaledEffectG);
    const float rawB = fmaxf(0.0f, srcB[index] - coreCompensation * redistB[index] + effectGain * scaledEffectB);

    const float floorR = fmaxf(0.0f, srcR[index] - redistR[index] * maxRedistributedSubtractScale);
    const float floorG = fmaxf(0.0f, srcG[index] - redistG[index] * maxRedistributedSubtractScale);
    const float floorB = fmaxf(0.0f, srcB[index] - redistB[index] * maxRedistributedSubtractScale);

    const float linearR = fmaxf(rawR, floorR);
    const float linearG = fmaxf(rawG, floorG);
    const float linearB = fmaxf(rawB, floorB);

    packed[index * 4U + 0U] = encodeTransferDevice(linearR, transfer);
    packed[index * 4U + 1U] = encodeTransferDevice(linearG, transfer);
    packed[index * 4U + 2U] = encodeTransferDevice(linearB, transfer);
    packed[index * 4U + 3U] = srcA[index];
}

bool createPlan(cufftHandle* plan,
                int width,
                int height,
                cudaStream_t stream,
                std::string* error) {
    if (!checkCufft(cufftPlan2d(plan, height, width, CUFFT_C2C), "cufftPlan2d", error)) {
        return false;
    }
    if (!checkCufft(cufftSetStream(*plan, stream), "cufftSetStream", error)) {
        cufftDestroy(*plan);
        *plan = 0;
        return false;
    }
    return true;
}

bool acquirePlan(PersistentCudaPlanRepository* repository,
                 int width,
                 int height,
                 int batchCount,
                 cudaStream_t stream,
                 CudaRenderTimingBreakdown* timing,
                 CudaPlanLease* outPlan,
                 std::string* error) {
    if (outPlan == nullptr || batchCount <= 0) {
        if (error) *error = "cuda-invalid-plan-cache-request";
        return false;
    }
    outPlan->release();
    if (repository == nullptr) {
        if (timing != nullptr) {
            ++timing->cufftPlanCacheMisses;
        }
        if (batchCount == 1) {
            return createPlan(&outPlan->standaloneHandle, width, height, stream, error);
        }
        const int n[2] = {height, width};
        if (!checkCufft(cufftPlanMany(&outPlan->standaloneHandle,
                                      2,
                                      const_cast<int*>(n),
                                      nullptr,
                                      1,
                                      width * height,
                                      nullptr,
                                      1,
                                      width * height,
                                      CUFFT_C2C,
                                      batchCount),
                        "cufftPlanMany-standalone",
                        error)) {
            return false;
        }
        if (!checkCufft(cufftSetStream(outPlan->standaloneHandle, stream), "cufftSetStream-standalone-plan-many", error)) {
            cufftDestroy(outPlan->standaloneHandle);
            outPlan->standaloneHandle = 0;
            return false;
        }
        return true;
    }
    const CudaPlanKey key {width, height, batchCount, static_cast<int>(batchCount > 1 ? CudaPlanLayoutKind::Batched2D
                                                                                       : CudaPlanLayoutKind::Single2D)};
    std::lock_guard<std::mutex> lock(repository->mutex);
    auto& pool = repository->entries[key];
    for (auto& entryPtr : pool) {
        if (entryPtr != nullptr && !entryPtr->inUse) {
            entryPtr->inUse = true;
            entryPtr->stamp = ++repository->nextStamp;
            if (timing != nullptr) {
                ++timing->cufftPlanCacheHits;
                timing->maxPlanWorkBytes = std::max(timing->maxPlanWorkBytes, entryPtr->workBytes);
            }
            if (entryPtr->readyEvent != nullptr &&
                !checkCuda(cudaStreamWaitEvent(stream, entryPtr->readyEvent, 0),
                           "cudaStreamWaitEvent-plan-cache",
                           error)) {
                entryPtr->inUse = false;
                return false;
            }
            if (!checkCufft(cufftSetStream(entryPtr->handle, stream), "cufftSetStream-cached", error) ||
                !checkCufft(cufftSetWorkArea(entryPtr->handle, entryPtr->workspace.ptr), "cufftSetWorkArea-cached", error)) {
                entryPtr->inUse = false;
                return false;
            }
            outPlan->repository = repository;
            outPlan->entry = entryPtr.get();
            outPlan->releaseStream = stream;
            return true;
        }
    }

    if (timing != nullptr) {
        ++timing->cufftPlanCacheMisses;
    }

    const int n[2] = {height, width};
    auto entry = std::make_unique<PersistentCudaPlanRepository::PlanEntry>();
    std::size_t workBytes = 0;
    if (!checkCufft(cufftCreate(&entry->handle), "cufftCreate", error) ||
        !checkCufft(cufftSetAutoAllocation(entry->handle, 0), "cufftSetAutoAllocation", error) ||
        !checkCufft(cufftMakePlanMany(entry->handle,
                                      2,
                                      const_cast<int*>(n),
                                      nullptr,
                                      1,
                                      width * height,
                                      nullptr,
                                      1,
                                      width * height,
                                      CUFFT_C2C,
                                      batchCount,
                                      &workBytes),
                    "cufftMakePlanMany",
                    error)) {
        return false;
    }
    if (!entry->workspace.allocate(std::max<std::size_t>(workBytes, 1U))) {
        if (error) *error = "cuda-alloc-cufft-workspace";
        return false;
    }
    if (!checkCuda(cudaEventCreateWithFlags(&entry->readyEvent, cudaEventDisableTiming),
                   "cudaEventCreateWithFlags-plan-cache",
                   error)) {
        return false;
    }
    entry->workBytes = workBytes;
    entry->inUse = true;
    entry->stamp = ++repository->nextStamp;
    if (!checkCufft(cufftSetWorkArea(entry->handle, entry->workspace.ptr), "cufftSetWorkArea", error) ||
        !checkCufft(cufftSetStream(entry->handle, stream), "cufftSetStream-plan-many", error)) {
        return false;
    }
    if (timing != nullptr) {
        timing->maxPlanWorkBytes = std::max(timing->maxPlanWorkBytes, entry->workBytes);
    }
    // LRU eviction: bound the cached cuFFT work areas so a long session
    // sweeping resolutions does not grow the cache without limit. The
    // new entry is inUse and not yet in the map, so it is never evicted.
    constexpr std::size_t kMaxCudaPlanCacheWorkBytes = 256U * 1024U * 1024U;
    while (repository->totalWorkBytes + entry->workBytes > kMaxCudaPlanCacheWorkBytes) {
        auto oldestIt = repository->entries.end();
        std::size_t oldestIndex = 0;
        std::uint64_t oldestStamp = UINT64_MAX;
        for (auto it = repository->entries.begin(); it != repository->entries.end(); ++it) {
            for (std::size_t i = 0; i < it->second.size(); ++i) {
                if (it->second[i] != nullptr && !it->second[i]->inUse &&
                    it->second[i]->stamp < oldestStamp) {
                    oldestStamp = it->second[i]->stamp;
                    oldestIt = it;
                    oldestIndex = i;
                }
            }
        }
        if (oldestIt == repository->entries.end()) {
            break;
        }
        repository->totalWorkBytes -= oldestIt->second[oldestIndex]->workBytes;
        oldestIt->second.erase(oldestIt->second.begin() + static_cast<std::ptrdiff_t>(oldestIndex));
    }
    repository->totalWorkBytes += entry->workBytes;
    auto* entryRaw = entry.get();
    pool.push_back(std::move(entry));
    outPlan->repository = repository;
    outPlan->entry = entryRaw;
    outPlan->releaseStream = stream;
    return true;
}

bool LensDiffCudaVkFFTStrictEnabled();
CudaFftPolicy LensDiffCudaFftPolicy();
CudaFftBackendOverride LensDiffCudaSubsystemFftOverride(CudaFftSubsystem subsystem);
const char* cudaFftBackendName(CudaFftBackend backend);
const char* cudaFftSubsystemName(CudaFftSubsystem subsystem);
const char* cudaFftPolicyName(CudaFftPolicy policy);
int cudaVkfftRepositoryTag(CudaFftSubsystem subsystem);
CudaSubsystemFftStats* cudaSubsystemFftStats(CudaRenderTimingBreakdown* timing, CudaFftSubsystem subsystem);
void recordCudaFftBackendUse(CudaRenderTimingBreakdown* timing, CudaFftSubsystem subsystem, CudaFftBackend backend);
void recordCudaFftFallback(CudaRenderTimingBreakdown* timing,
                           CudaFftSubsystem subsystem,
                           CudaFftBackend fromBackend,
                           CudaFftBackend toBackend,
                           const std::string& reason);
void recordCudaFftPolicySelection(CudaRenderTimingBreakdown* timing,
                                  CudaFftSubsystem subsystem,
                                  CudaFftBackend requestedBackend);
CudaFftBackend resolveCudaFftBackendForSubsystem(CudaFftSubsystem subsystem,
                                                 CudaFftBackend globalRequestedBackend,
                                                 CudaFftPolicy policy,
                                                 CudaRenderTimingBreakdown* timing);
bool usePersistentVkfftRepositoryForSubsystem(CudaFftSubsystem subsystem,
                                              CudaFftPolicy policy,
                                              bool persistentPlanRepositoryEnabled);

bool acquireFftPlan(CudaFftSubsystem subsystem,
                    CudaFftBackend requestedBackend,
                    bool vkfftStrict,
                    PersistentCudaPlanRepository* cufftRepository,
                    bool vkfftPersistentRepository,
                    int width,
                    int height,
                    int batchCount,
                    cudaStream_t stream,
                    CudaRenderTimingBreakdown* timing,
                    CudaFftPlanLease* outPlan,
                    std::string* error) {
    if (outPlan == nullptr) {
        if (error) {
            *error = "cuda-null-fft-plan-request";
        }
        return false;
    }
    outPlan->release();
    outPlan->backend = requestedBackend;
    if (requestedBackend == CudaFftBackend::VkFFT) {
        double initMs = 0.0;
        bool cacheHit = false;
        std::string vkfftError;
        if (lensDiffCudaVkFFTAcquirePlan(vkfftPersistentRepository,
                                         cudaVkfftRepositoryTag(subsystem),
                                         width,
                                         height,
                                         batchCount,
                                         stream,
                                         &initMs,
                                         &cacheHit,
                                         &outPlan->vkfftLease,
                                         &vkfftError)) {
            outPlan->backend = CudaFftBackend::VkFFT;
            if (timing != nullptr) {
                timing->vkfftCompileInitMs += initMs;
                if (cacheHit) {
                    ++timing->vkfftPlanCacheHits;
                } else {
                    ++timing->vkfftPlanCacheMisses;
                }
                timing->maxPlanWorkBytes = std::max(timing->maxPlanWorkBytes, outPlan->workBytes());
                if (CudaSubsystemFftStats* stats = cudaSubsystemFftStats(timing, subsystem)) {
                    stats->vkfftCompileInitMs += initMs;
                    if (cacheHit) {
                        ++stats->vkfftPlanCacheHits;
                    } else {
                        ++stats->vkfftPlanCacheMisses;
                    }
                    stats->maxPlanWorkBytes = std::max(stats->maxPlanWorkBytes, outPlan->workBytes());
                }
            }
            recordCudaFftBackendUse(timing, subsystem, CudaFftBackend::VkFFT);
            return true;
        }
        if (vkfftStrict) {
            if (error != nullptr) {
                *error = vkfftError;
            }
            return false;
        }
        recordCudaFftFallback(timing, subsystem, CudaFftBackend::VkFFT, CudaFftBackend::CuFFT, vkfftError);
    }

    if (!acquirePlan(cufftRepository, width, height, batchCount, stream, timing, &outPlan->cufftLease, error)) {
        return false;
    }
    if (timing != nullptr) {
        if (CudaSubsystemFftStats* stats = cudaSubsystemFftStats(timing, subsystem)) {
            if (outPlan->cufftLease.entry != nullptr) {
                ++stats->cufftPlanCacheHits;
                stats->maxPlanWorkBytes = std::max(stats->maxPlanWorkBytes, outPlan->workBytes());
            } else {
                ++stats->cufftPlanCacheMisses;
            }
        }
    }
    outPlan->backend = CudaFftBackend::CuFFT;
    recordCudaFftBackendUse(timing, subsystem, CudaFftBackend::CuFFT);
    return true;
}

bool execFftC2C(CudaFftPlanLease* plan,
                CudaFftSubsystem subsystem,
                DeviceBuffer<cufftComplex>& buffer,
                bool inverse,
                int width,
                int height,
                cudaStream_t stream,
                CudaRenderTimingBreakdown* timing,
                std::string* error,
                int batchCount = 1) {
    if (plan == nullptr) {
        if (error) {
            *error = "cuda-null-fft-plan";
        }
        return false;
    }
    if (plan->backend == CudaFftBackend::VkFFT) {
        if (lensDiffCudaVkFFTExecC2C(&plan->vkfftLease, buffer.ptr, inverse, error)) {
            return true;
        }
        if (LensDiffCudaVkFFTStrictEnabled()) {
            return false;
        }
        std::string fallbackReason = error != nullptr ? *error : "cuda-vkfft-exec-failed";
        recordCudaFftFallback(timing, subsystem, CudaFftBackend::VkFFT, CudaFftBackend::CuFFT, fallbackReason);
        plan->release();
        if (batchCount <= 1) {
            if (!createPlan(&plan->cufftLease.standaloneHandle, width, height, stream, error)) {
                return false;
            }
        } else {
            // Batched stacks (field zones / PSF bank) must keep their batch
            // count; a batch-1 plan would only transform the first slice.
            const int n[2] = {height, width};
            if (!checkCufft(cufftPlanMany(&plan->cufftLease.standaloneHandle,
                                          2,
                                          const_cast<int*>(n),
                                          nullptr,
                                          1,
                                          width * height,
                                          nullptr,
                                          1,
                                          width * height,
                                          CUFFT_C2C,
                                          batchCount),
                            "cufftPlanMany-vkfft-fallback",
                            error) ||
                !checkCufft(cufftSetStream(plan->cufftLease.standaloneHandle, stream),
                            "cufftSetStream-vkfft-fallback",
                            error)) {
                return false;
            }
        }
        plan->backend = CudaFftBackend::CuFFT;
        if (error != nullptr) {
            *error = fallbackReason;
        }
    }
    return checkCufft(cufftExecC2C(plan->cufftLease.handle(),
                                   buffer.ptr,
                                   buffer.ptr,
                                   inverse ? CUFFT_INVERSE : CUFFT_FORWARD),
                      inverse ? "cufftExecC2C-inverse-fallback" : "cufftExecC2C-forward-fallback",
                      error);
}

bool LensDiffCudaLegacyPipelineEnabled() {
    const char* value = std::getenv("LENSDIFF_CUDA_LEGACY_PIPELINE");
    if (value == nullptr || *value == '\0') {
        return false;
    }
    const std::string text(value);
    return text != "0" && text != "false" && text != "FALSE" && text != "off" && text != "OFF";
}

bool LensDiffCudaPersistentPlanRepositoryEnabled() {
    const char* value = std::getenv("LENSDIFF_CUDA_PERSISTENT_PLANS");
    if (value == nullptr || *value == '\0') {
        return false;
    }
    const std::string text(value);
    return text != "0" && text != "false" && text != "FALSE" && text != "off" && text != "OFF";
}

CudaFftPolicy LensDiffCudaFftPolicy() {
    const char* value = std::getenv("LENSDIFF_CUDA_FFT_POLICY");
    if (value == nullptr || *value == '\0') {
        return CudaFftPolicy::VkFFTFirst;
    }
    const std::string text(value);
    if (text == "legacy" || text == "LEGACY") {
        return CudaFftPolicy::Legacy;
    }
    if (text == "auto" || text == "AUTO") {
        return CudaFftPolicy::Auto;
    }
    return CudaFftPolicy::VkFFTFirst;
}

CudaFftBackendOverride parseCudaFftBackendOverrideEnv(const char* envName) {
    const char* value = std::getenv(envName);
    if (value == nullptr || *value == '\0') {
        return CudaFftBackendOverride::Default;
    }
    const std::string text(value);
    if (text == "cufft" || text == "CUFFT" || text == "cuFFT" || text == "CuFFT") {
        return CudaFftBackendOverride::CuFFT;
    }
    if (text == "vkfft" || text == "VKFFT" || text == "VkFFT") {
        return CudaFftBackendOverride::VkFFT;
    }
    return CudaFftBackendOverride::Default;
}

CudaFftBackendOverride LensDiffCudaSubsystemFftOverride(CudaFftSubsystem subsystem) {
    switch (subsystem) {
        case CudaFftSubsystem::PsfBank:
            return parseCudaFftBackendOverrideEnv("LENSDIFF_CUDA_PSF_FFT_BACKEND");
        case CudaFftSubsystem::FieldRender:
            return parseCudaFftBackendOverrideEnv("LENSDIFF_CUDA_FIELD_FFT_BACKEND");
        case CudaFftSubsystem::GlobalRender:
        default:
            return parseCudaFftBackendOverrideEnv("LENSDIFF_CUDA_GLOBAL_FFT_BACKEND");
    }
}

CudaFftBackend LensDiffCudaRequestedFftBackend() {
    const char* value = std::getenv("LENSDIFF_CUDA_FFT_BACKEND");
    if (value == nullptr || *value == '\0') {
        return CudaFftBackend::VkFFT;
    }
    const std::string text(value);
    if (text == "cufft" || text == "CUFFT" || text == "cuFFT" || text == "CuFFT") {
        return CudaFftBackend::CuFFT;
    }
    return CudaFftBackend::VkFFT;
}

bool LensDiffCudaVkFFTStrictEnabled() {
    const char* value = std::getenv("LENSDIFF_CUDA_VKFFT_STRICT");
    if (value == nullptr || *value == '\0') {
        return false;
    }
    const std::string text(value);
    return text != "0" && text != "false" && text != "FALSE" && text != "off" && text != "OFF";
}

const char* cudaFftBackendName(CudaFftBackend backend) {
    return backend == CudaFftBackend::VkFFT ? "vkfft" : "cufft";
}

const char* cudaFftSubsystemName(CudaFftSubsystem subsystem) {
    switch (subsystem) {
        case CudaFftSubsystem::PsfBank: return "psf";
        case CudaFftSubsystem::FieldRender: return "field";
        case CudaFftSubsystem::GlobalRender:
        default: return "global";
    }
}

const char* cudaFftPolicyName(CudaFftPolicy policy) {
    switch (policy) {
        case CudaFftPolicy::Legacy: return "legacy";
        case CudaFftPolicy::Auto: return "auto";
        case CudaFftPolicy::VkFFTFirst:
        default: return "vkfft-first";
    }
}

int cudaVkfftRepositoryTag(CudaFftSubsystem subsystem) {
    switch (subsystem) {
        case CudaFftSubsystem::PsfBank: return 1;
        case CudaFftSubsystem::FieldRender: return 2;
        case CudaFftSubsystem::GlobalRender:
        default: return 0;
    }
}

std::string cudaFftCacheNamespace(CudaFftSubsystem subsystem, CudaFftBackend backend) {
    return std::string(cudaFftSubsystemName(subsystem)) + ":" + cudaFftBackendName(backend);
}

CudaSubsystemFftStats* cudaSubsystemFftStats(CudaRenderTimingBreakdown* timing, CudaFftSubsystem subsystem) {
    if (timing == nullptr) {
        return nullptr;
    }
    switch (subsystem) {
        case CudaFftSubsystem::PsfBank: return &timing->psfFft;
        case CudaFftSubsystem::FieldRender: return &timing->fieldFft;
        case CudaFftSubsystem::GlobalRender:
        default: return &timing->globalFft;
    }
}

void recordCudaFftPolicySelection(CudaRenderTimingBreakdown* timing,
                                  CudaFftSubsystem subsystem,
                                  CudaFftBackend requestedBackend) {
    if (CudaSubsystemFftStats* stats = cudaSubsystemFftStats(timing, subsystem)) {
        stats->requested = cudaFftBackendName(requestedBackend);
    }
}

CudaFftBackend resolveCudaFftBackendForSubsystem(CudaFftSubsystem subsystem,
                                                 CudaFftBackend globalRequestedBackend,
                                                 CudaFftPolicy policy,
                                                 CudaRenderTimingBreakdown* timing) {
    const CudaFftBackendOverride backendOverride = LensDiffCudaSubsystemFftOverride(subsystem);
    if (backendOverride == CudaFftBackendOverride::CuFFT) {
        recordCudaFftPolicySelection(timing, subsystem, CudaFftBackend::CuFFT);
        return CudaFftBackend::CuFFT;
    }
    if (backendOverride == CudaFftBackendOverride::VkFFT) {
        recordCudaFftPolicySelection(timing, subsystem, CudaFftBackend::VkFFT);
        return CudaFftBackend::VkFFT;
    }

    CudaFftBackend resolved = globalRequestedBackend;
    if (policy == CudaFftPolicy::Legacy) {
        resolved = CudaFftBackend::CuFFT;
    }
    recordCudaFftPolicySelection(timing, subsystem, resolved);
    return resolved;
}

bool usePersistentVkfftRepositoryForSubsystem(CudaFftSubsystem subsystem,
                                              CudaFftPolicy policy,
                                              bool persistentPlanRepositoryEnabled) {
    if (policy == CudaFftPolicy::Legacy) {
        return persistentPlanRepositoryEnabled;
    }
    if (subsystem == CudaFftSubsystem::PsfBank || subsystem == CudaFftSubsystem::FieldRender) {
        return true;
    }
    return persistentPlanRepositoryEnabled || policy == CudaFftPolicy::VkFFTFirst || policy == CudaFftPolicy::Auto;
}

void recordCudaFftBackendUse(CudaRenderTimingBreakdown* timing, CudaFftSubsystem subsystem, CudaFftBackend backend) {
    if (timing == nullptr) {
        return;
    }
    const std::string name(cudaFftBackendName(backend));
    if (timing->fftEffective.empty()) {
        timing->fftEffective = name;
    } else if (timing->fftEffective != name && timing->fftEffective != "mixed") {
        timing->fftEffective = "mixed";
    }
    if (CudaSubsystemFftStats* stats = cudaSubsystemFftStats(timing, subsystem)) {
        if (stats->effective == "none") {
            stats->effective = name;
        } else if (stats->effective != name && stats->effective != "mixed") {
            stats->effective = "mixed";
        }
    }
}

void recordCudaFftFallback(CudaRenderTimingBreakdown* timing,
                           CudaFftSubsystem subsystem,
                           CudaFftBackend fromBackend,
                           CudaFftBackend toBackend,
                           const std::string& reason) {
    if (timing == nullptr) {
        return;
    }
    recordCudaFftBackendUse(timing, subsystem, toBackend);
    if (!timing->fftFallbackNote.empty()) {
        timing->fftFallbackNote += ";";
    }
    timing->fftFallbackNote += std::string(cudaFftBackendName(fromBackend)) +
                               "->" + cudaFftBackendName(toBackend) +
                               ":" + reason;
    if (CudaSubsystemFftStats* stats = cudaSubsystemFftStats(timing, subsystem)) {
        if (!stats->fallback.empty()) {
            stats->fallback += ";";
        }
        stats->fallback += std::string(cudaFftBackendName(fromBackend)) + "->" +
                           cudaFftBackendName(toBackend) + ":" + reason;
    }
}

FieldZoneBatchPlan buildFieldZoneBatchPlan(const LensDiffPsfBankCache& cache) {
    FieldZoneBatchPlan plan {};
    plan.fieldKey = cache.fieldKey;
    plan.canonical3x3 = cache.fieldGridSize == 3 && cache.fieldZones.size() == 9U;
    if (!plan.canonical3x3) {
        return plan;
    }
    plan.zones.reserve(cache.fieldZones.size());
    for (int zoneY = 0; zoneY < 3; ++zoneY) {
        for (int zoneX = 0; zoneX < 3; ++zoneX) {
            auto it = std::find_if(cache.fieldZones.begin(),
                                   cache.fieldZones.end(),
                                   [&](const LensDiffFieldZoneCache& zone) {
                                       return zone.zoneX == zoneX && zone.zoneY == zoneY;
                                   });
            if (it == cache.fieldZones.end()) {
                plan.zones.clear();
                plan.canonical3x3 = false;
                return plan;
            }
            plan.zones.push_back(&(*it));
        }
    }
    return plan;
}

bool reduceFloatToScalarGpu(const DeviceBuffer<float>& buffer,
                            std::size_t count,
                            DeviceBuffer<float>* scratch,
                            cudaStream_t stream,
                            std::string* error) {
    if (scratch == nullptr) {
        if (error) *error = "cuda-null-reduce-scratch";
        return false;
    }
    if (!scratch->allocate(1)) {
        if (error) *error = "cuda-alloc-reduce-scratch";
        return false;
    }
    if (!checkCuda(cudaMemsetAsync(scratch->ptr, 0, sizeof(float), stream), "cudaMemsetAsync-reduce-scalar", error)) {
        return false;
    }
    const int block = 256;
    const int grid = static_cast<int>((count + block - 1) / block);
    reduceScalarSumKernel<<<grid, block, 0, stream>>>(buffer.ptr, count, scratch->ptr);
    return checkCuda(cudaGetLastError(), "reduceScalarSumKernel", error);
}

bool normalizeDeviceBufferGpu(DeviceBuffer<float>& buffer,
                              std::size_t count,
                              DeviceBuffer<float>* sumScratch,
                              DeviceBuffer<float>* scaleScratch,
                              cudaStream_t stream,
                              std::string* error) {
    if (count == 0) {
        return true;
    }
    if (sumScratch == nullptr || scaleScratch == nullptr) {
        if (error) *error = "cuda-null-normalize-scratch";
        return false;
    }
    (void)scaleScratch;
    if (!reduceFloatToScalarGpu(buffer, count, sumScratch, stream, error)) {
        return false;
    }
    const int block = 256;
    const int grid = static_cast<int>((count + block - 1) / block);
    scaleBufferByNormalizedSumKernel<<<grid, block, 0, stream>>>(buffer.ptr, count, sumScratch->ptr, 1e-6f);
    return checkCuda(cudaGetLastError(), "scaleBufferByNormalizedSumKernel", error);
}

bool normalize3DeviceBuffersGpu(DeviceBuffer<float>& a,
                                DeviceBuffer<float>& b,
                                DeviceBuffer<float>& c,
                                std::size_t count,
                                DeviceBuffer<float>* sumsScratch,
                                DeviceBuffer<float>* scalesScratch,
                                cudaStream_t stream,
                                std::string* error) {
    if (count == 0) {
        return true;
    }
    if (sumsScratch == nullptr || scalesScratch == nullptr) {
        if (error) *error = "cuda-null-normalize3-scratch";
        return false;
    }
    if (!sumsScratch->allocate(3) || !scalesScratch->allocate(3)) {
        if (error) *error = "cuda-alloc-normalize3-scratch";
        return false;
    }
    if (!checkCuda(cudaMemsetAsync(sumsScratch->ptr, 0, 3 * sizeof(float), stream),
                   "cudaMemsetAsync-reduce3-scalar", error)) {
        return false;
    }
    const int block = 256;
    const int grid = static_cast<int>((count + block - 1) / block);
    reduce3ScalarSumKernel<<<grid, block, 0, stream>>>(a.ptr, b.ptr, c.ptr, count, sumsScratch->ptr);
    if (!checkCuda(cudaGetLastError(), "reduce3ScalarSumKernel", error)) {
        return false;
    }
    computeScalarScale3Kernel<<<1, 1, 0, stream>>>(sumsScratch->ptr, 1e-6f, scalesScratch->ptr);
    if (!checkCuda(cudaGetLastError(), "computeScalarScale3Kernel", error)) {
        return false;
    }
    scaleBuffers3ByScalarKernel<<<grid, block, 0, stream>>>(a.ptr, b.ptr, c.ptr, count, scalesScratch->ptr);
    return checkCuda(cudaGetLastError(), "scaleBuffers3ByScalarKernel", error);
}

bool makeImageSpectrum(const float* src,
                       CudaFftSubsystem subsystem,
                       int width,
                       int height,
                       int paddedWidth,
                       int paddedHeight,
                       CudaFftPlanLease* plan,
                       cudaStream_t stream,
                       CudaRenderTimingBreakdown* timing,
                       DeviceBuffer<cufftComplex>& out,
                       std::string* error) {
    const std::size_t count = static_cast<std::size_t>(paddedWidth) * paddedHeight;
    if (!out.allocate(count)) {
        if (error) *error = "cuda-alloc-image-spectrum";
        return false;
    }

    dim3 block(16, 16);
    dim3 grid((paddedWidth + block.x - 1) / block.x, (paddedHeight + block.y - 1) / block.y);
    padRealToComplexKernel<<<grid, block, 0, stream>>>(src, width, height, paddedWidth, paddedHeight, out.ptr);
    if (!checkCuda(cudaGetLastError(), "padRealToComplexKernel", error)) {
        return false;
    }
    return execFftC2C(plan, subsystem, out, false, paddedWidth, paddedHeight, stream, timing, error);
}

bool makeImageSpectrumWindow(const float* src,
                             int srcWidth,
                             int srcHeight,
                             int windowX,
                             int windowY,
                             int windowWidth,
                             int windowHeight,
                             int paddedWidth,
                             int paddedHeight,
                             CudaFftPlanLease* plan,
                             cudaStream_t stream,
                             CudaRenderTimingBreakdown* timing,
                             DeviceBuffer<cufftComplex>& out,
                             std::string* error) {
    const std::size_t count = static_cast<std::size_t>(paddedWidth) * paddedHeight;
    if (!out.allocate(count)) {
        if (error) *error = "cuda-alloc-image-spectrum-window";
        return false;
    }

    dim3 block(16, 16);
    dim3 grid((paddedWidth + block.x - 1) / block.x, (paddedHeight + block.y - 1) / block.y);
    padRealWindowToComplexKernel<<<grid, block, 0, stream>>>(
        src,
        srcWidth,
        srcHeight,
        windowX,
        windowY,
        windowWidth,
        windowHeight,
        paddedWidth,
        paddedHeight,
        out.ptr);
    if (!checkCuda(cudaGetLastError(), "padRealWindowToComplexKernel", error)) {
        return false;
    }

    return execFftC2C(plan, CudaFftSubsystem::GlobalRender, out, false, paddedWidth, paddedHeight, stream, timing, error);
}

bool makeKernelSpectrum(const LensDiffKernel& kernel,
                        CudaFftSubsystem subsystem,
                        int paddedWidth,
                        int paddedHeight,
                        CudaFftPlanLease* plan,
                        cudaStream_t stream,
                        CudaRenderTimingBreakdown* timing,
                        DeviceBuffer<float>& deviceKernel,
                        DeviceBuffer<cufftComplex>& out,
                        std::string* error) {
    const std::size_t kernelCount = cudaKernelValueCount(kernel);
    const float* residentValues = cudaKernelDeviceValues(kernel);
    const std::size_t paddedCount = static_cast<std::size_t>(paddedWidth) * paddedHeight;
    if ((residentValues == nullptr && !deviceKernel.allocate(kernelCount)) || !out.allocate(paddedCount)) {
        if (error) *error = "cuda-alloc-kernel-spectrum";
        return false;
    }

    if (residentValues == nullptr &&
        !checkCuda(cudaMemcpyAsync(deviceKernel.ptr,
                                   kernel.values.data(),
                                   kernelCount * sizeof(float),
                                   cudaMemcpyHostToDevice,
                                   stream),
                   "cudaMemcpyAsync-kernel-values",
                   error)) {
        return false;
    }

    if (!checkCuda(cudaMemsetAsync(out.ptr, 0, paddedCount * sizeof(cufftComplex), stream),
                   "cudaMemsetAsync-kernel-spectrum",
                   error)) {
        return false;
    }

    dim3 block(16, 16);
    dim3 grid((kernel.size + block.x - 1) / block.x, (kernel.size + block.y - 1) / block.y);
    scatterKernelToComplexKernel<<<grid, block, 0, stream>>>(
        residentValues != nullptr ? residentValues : deviceKernel.ptr,
        kernel.size, paddedWidth, paddedHeight, out.ptr);
    if (!checkCuda(cudaGetLastError(), "scatterKernelToComplexKernel", error)) {
        return false;
    }

    return execFftC2C(plan, subsystem, out, false, paddedWidth, paddedHeight, stream, timing, error);
}

bool convolveSpectrumToPlane(const DeviceBuffer<cufftComplex>& imageSpectrum,
                             const DeviceBuffer<cufftComplex>& kernelSpectrum,
                             CudaFftSubsystem subsystem,
                             int width,
                             int height,
                             int paddedWidth,
                             int paddedHeight,
                             CudaFftPlanLease* plan,
                             cudaStream_t stream,
                             CudaRenderTimingBreakdown* timing,
                             DeviceBuffer<cufftComplex>& tempSpectrum,
                             DeviceBuffer<float>& outPlane,
                             std::string* error) {
    const std::size_t paddedCount = static_cast<std::size_t>(paddedWidth) * paddedHeight;
    const std::size_t planeCount = static_cast<std::size_t>(width) * height;
    if (!tempSpectrum.allocate(paddedCount) || !outPlane.allocate(planeCount)) {
        if (error) *error = "cuda-alloc-convolution-temp";
        return false;
    }

    const int multiplyBlock = 256;
    const int multiplyGrid = static_cast<int>((paddedCount + multiplyBlock - 1) / multiplyBlock);
    multiplySpectraKernel<<<multiplyGrid, multiplyBlock, 0, stream>>>(imageSpectrum.ptr, kernelSpectrum.ptr, tempSpectrum.ptr, paddedCount);
    if (!checkCuda(cudaGetLastError(), "multiplySpectraKernel", error)) {
        return false;
    }

    if (!execFftC2C(plan, subsystem, tempSpectrum, true, paddedWidth, paddedHeight, stream, timing, error)) {
        return false;
    }

    dim3 block(16, 16);
    dim3 grid((width + block.x - 1) / block.x, (height + block.y - 1) / block.y);
    const float scale = 1.0f / static_cast<float>(paddedWidth * paddedHeight);
    extractRealKernel<<<grid, block, 0, stream>>>(tempSpectrum.ptr, width, height, paddedWidth, scale, outPlane.ptr);
    return checkCuda(cudaGetLastError(), "extractRealKernel", error);
}

bool convolveSpectrumStackToPlaneStack(const DeviceBuffer<cufftComplex>& imageSpectrumStack,
                                       const DeviceBuffer<cufftComplex>& kernelSpectrumStack,
                                       CudaFftSubsystem subsystem,
                                       int width,
                                       int height,
                                       int paddedWidth,
                                       int paddedHeight,
                                       int batchCount,
                                       CudaFftPlanLease* plan,
                                       cudaStream_t stream,
                                       DeviceBuffer<cufftComplex>& tempSpectrum,
                                       DeviceBuffer<float>& outPlaneStack,
                                       CudaRenderTimingBreakdown* timing,
                                       std::string* error,
                                       std::size_t sourceSliceStride = 0) {
    const std::size_t paddedCount = static_cast<std::size_t>(paddedWidth) * paddedHeight;
    const std::size_t planeCount = static_cast<std::size_t>(width) * height;
    const std::size_t stackSpectrumCount = paddedCount * static_cast<std::size_t>(batchCount);
    const std::size_t stackPlaneCount = planeCount * static_cast<std::size_t>(batchCount);
    if (!tempSpectrum.allocate(stackSpectrumCount) || !outPlaneStack.allocate(stackPlaneCount)) {
        if (error) *error = "cuda-alloc-convolution-stack-temp";
        return false;
    }

    launchMultiplyComplexPairsStack(imageSpectrumStack.ptr,
                                    kernelSpectrumStack.ptr,
                                    tempSpectrum.ptr,
                                    paddedCount,
                                    batchCount,
                                    sourceSliceStride,
                                    stream);
    if (!checkCuda(cudaGetLastError(), "multiplyComplexPairsStackKernel", error) ||
        !execFftC2C(plan, subsystem, tempSpectrum, true, paddedWidth, paddedHeight, stream, timing, error, batchCount)) {
        return false;
    }

    const int block = 256;
    const int grid = static_cast<int>((stackPlaneCount + block - 1) / block);
    const float scale = 1.0f / static_cast<float>(paddedWidth * paddedHeight);
    extractRealStackKernel<<<grid, block, 0, stream>>>(tempSpectrum.ptr,
                                                       width,
                                                       height,
                                                       paddedWidth,
                                                       paddedCount,
                                                       batchCount,
                                                       scale,
                                                       outPlaneStack.ptr);
    return checkCuda(cudaGetLastError(), "extractRealStackKernel", error);
}

__global__ void padRealToFloatKernel(const float* src,
                                     int width,
                                     int height,
                                     int paddedWidth,
                                     int paddedHeight,
                                     float* dst) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= paddedWidth || y >= paddedHeight) {
        return;
    }
    const std::size_t index = static_cast<std::size_t>(y) * paddedWidth + x;
    dst[index] = (x < width && y < height) ? src[static_cast<std::size_t>(y) * width + x] : 0.0f;
}

__global__ void scatterKernelToFloatKernel(const float* kernelValues,
                                           int kernelSize,
                                           int paddedWidth,
                                           int paddedHeight,
                                           float* dst) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= kernelSize || y >= kernelSize) {
        return;
    }
    const int center = kernelSize / 2;
    const int px = (x - center + paddedWidth) % paddedWidth;
    const int py = (y - center + paddedHeight) % paddedHeight;
    dst[static_cast<std::size_t>(py) * paddedWidth + px] =
        kernelValues[static_cast<std::size_t>(y) * kernelSize + x];
}

// VkFFT R2C rows use a float stride of paddedWidth + 2 (half-width
// complex rows). These variants write the padded real plane with that
// row pitch so a VkFFTAppend can transform it in place.
__global__ void padRealToFloatStrideKernel(const float* src,
                                           int width,
                                           int height,
                                           int paddedWidth,
                                           int paddedHeight,
                                           int rowStrideFloats,
                                           float* dst) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= paddedWidth || y >= paddedHeight) {
        return;
    }
    dst[static_cast<std::size_t>(y) * static_cast<std::size_t>(rowStrideFloats) +
        static_cast<std::size_t>(x)] =
        (x < width && y < height) ? src[static_cast<std::size_t>(y) * width + x] : 0.0f;
}

__global__ void scatterKernelToFloatStrideKernel(const float* kernelValues,
                                                 int kernelSize,
                                                 int paddedWidth,
                                                 int paddedHeight,
                                                 int rowStrideFloats,
                                                 float* dst) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= kernelSize || y >= kernelSize) {
        return;
    }
    const int center = kernelSize / 2;
    const int px = (x - center + paddedWidth) % paddedWidth;
    const int py = (y - center + paddedHeight) % paddedHeight;
    dst[static_cast<std::size_t>(py) * static_cast<std::size_t>(rowStrideFloats) +
        static_cast<std::size_t>(px)] =
        kernelValues[static_cast<std::size_t>(y) * kernelSize + x];
}

// Scatter a centered convolution kernel directly into one slice of a
// batched VkFFT R2C work stack (row stride paddedWidth + 2 floats,
// slice stride sliceStrideFloats floats). Used to build the entire
// (effect x bin) kernel spectrum stack with a single batched forward
// FFT instead of one single-slice FFT per kernel.
__global__ void scatterKernelToFloatStrideSliceKernel(const float* kernelValues,
                                                      int kernelSize,
                                                      int paddedWidth,
                                                      int paddedHeight,
                                                      int rowStrideFloats,
                                                      std::size_t sliceStrideFloats,
                                                      int sliceIndex,
                                                      float* dst) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= kernelSize || y >= kernelSize) {
        return;
    }
    const int center = kernelSize / 2;
    const int px = (x - center + paddedWidth) % paddedWidth;
    const int py = (y - center + paddedHeight) % paddedHeight;
    dst[sliceStrideFloats * static_cast<std::size_t>(sliceIndex) +
        static_cast<std::size_t>(py) * static_cast<std::size_t>(rowStrideFloats) +
        static_cast<std::size_t>(px)] =
        kernelValues[static_cast<std::size_t>(y) * kernelSize + x];
}

// Parallel device content fingerprint for lazy host bins, so finalized
// kernels can stay device-resident without downloading host values. It is
// only used as a cache key and need not match the host FNV-1a bit-for-bit.
__global__ void sampledKernelValueHashesKernel(const float* values,
                                               std::size_t countPerEntry,
                                               int kernelSize,
                                               int entryCount,
                                               std::uint64_t* outHashes) {
    const int lane = threadIdx.x & 31;
    const int entry = static_cast<int>((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
    if (entry >= entryCount) {
        return;
    }
    std::uint64_t valueHash = 1469598103934665603ULL ^
        (static_cast<std::uint64_t>(lane + 1) * 0x9E3779B97F4A7C15ULL);
    const float* entryValues = values + static_cast<std::size_t>(entry) * countPerEntry;
    if (countPerEntry > 0) {
        constexpr std::size_t kMaxSamples = 16384U;
        const std::size_t rawStride = countPerEntry / kMaxSamples;
        const std::size_t stride = rawStride > 1U ? rawStride : 1U;
        const std::size_t sampleCount = (countPerEntry + stride - 1U) / stride;
        for (std::size_t sample = static_cast<std::size_t>(lane);
             sample < sampleCount;
             sample += 32U) {
            const std::uint32_t bits = __float_as_uint(entryValues[sample * stride]);
            valueHash ^= static_cast<std::uint64_t>(bits) ^
                (static_cast<std::uint64_t>(sample) * 0x9E3779B97F4A7C15ULL);
            valueHash *= 1099511628211ULL;
        }
        if (lane == 31) {
            const std::uint32_t tailBits = __float_as_uint(entryValues[countPerEntry - 1U]);
            valueHash ^= static_cast<std::uint64_t>(tailBits);
            valueHash *= 1099511628211ULL;
        }
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        valueHash ^= __shfl_down_sync(0xffffffffu, valueHash, offset);
    }
    if (lane == 0) {
        valueHash ^= static_cast<std::uint64_t>(countPerEntry);
        valueHash *= 1099511628211ULL;
        valueHash ^= static_cast<std::uint64_t>(static_cast<std::uint32_t>(kernelSize));
        valueHash *= 1099511628211ULL;
        outHashes[entry] = valueHash;
    }
}

// Copy half-width complex rows between row layouts given in floats
// per row: the contiguous halfCount layout (row stride 2 * halfWidth)
// and the VkFFT R2C layout (row stride paddedWidth + 2).
__global__ void repackHalfSpectrumKernel(const float* src,
                                         float* dst,
                                         int halfWidth,
                                         int paddedHeight,
                                         int srcRowStrideFloats,
                                         int dstRowStrideFloats) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= halfWidth || y >= paddedHeight) {
        return;
    }
    const std::size_t srcIndex = static_cast<std::size_t>(y) * static_cast<std::size_t>(srcRowStrideFloats) +
                                 2U * static_cast<std::size_t>(x);
    const std::size_t dstIndex = static_cast<std::size_t>(y) * static_cast<std::size_t>(dstRowStrideFloats) +
                                 2U * static_cast<std::size_t>(x);
    dst[dstIndex] = src[srcIndex];
    dst[dstIndex + 1] = src[srcIndex + 1];
}

// After an inverse R2C, extract one frame-sized, 1/N-clamped plane
// from a strided padded real row layout.
__global__ void extractClampR2CPlaneKernel(const float* src,
                                           int rowStrideFloats,
                                           int width,
                                           int height,
                                           float scale,
                                           float* dst) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) {
        return;
    }
    dst[static_cast<std::size_t>(y) * width + x] = fmaxf(
        0.0f, src[static_cast<std::size_t>(y) * static_cast<std::size_t>(rowStrideFloats) +
                  static_cast<std::size_t>(x)] * scale);
}

// Multiply a driver stack (RGB slices) by a single kernel spectrum in
// place: each thread loads the kernel element once and loops the
// slices. Used by the Mono RGB path, where all three channels share the
// same monochrome PSF.
__global__ void multiplyComplexSharedKernelOverStackKernel(const cufftComplex* kernelSpec,
                                                           cufftComplex* data,
                                                           std::size_t countPerSlice,
                                                           int sliceCount) {
    const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= countPerSlice) {
        return;
    }
    const cufftComplex k = kernelSpec[index];
    for (int s = 0; s < sliceCount; ++s) {
        const std::size_t offset = index + static_cast<std::size_t>(s) * countPerSlice;
        const cufftComplex d = data[offset];
        cufftComplex result;
        result.x = k.x * d.x - k.y * d.y;
        result.y = k.x * d.y + k.y * d.x;
        data[offset] = result;
    }
}

// Extract R, G and B 1/N-clamped frame planes from an inverse R2C RGB
// work stack (row stride paddedWidth + 2 floats, slice-major).
__global__ void extractClampRgbR2CStackKernel(const float* workStack,
                                              int rowStrideFloats,
                                              std::size_t sliceStrideFloats,
                                              int width,
                                              int height,
                                              float scale,
                                              float* outR,
                                              float* outG,
                                              float* outB) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) {
        return;
    }
    const std::size_t index = static_cast<std::size_t>(y) * width + x;
    const std::size_t base = static_cast<std::size_t>(y) * static_cast<std::size_t>(rowStrideFloats) +
                             static_cast<std::size_t>(x);
    outR[index] = fmaxf(0.0f, workStack[base] * scale);
    outG[index] = fmaxf(0.0f, workStack[base + sliceStrideFloats] * scale);
    outB[index] = fmaxf(0.0f, workStack[base + 2U * sliceStrideFloats] * scale);
}

__global__ void scaleClampStackKernel(float* values, std::size_t count, float scale) {
    const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= count) {
        return;
    }
    values[index] = fmaxf(0.0f, values[index] * scale);
}

bool createPlanR2C(cufftHandle* plan, int width, int height, cudaStream_t stream, std::string* error) {
    const int n[2] = {height, width};
    const int halfWidth = width / 2 + 1;
    // Embed arrays are in {rows, cols} order; R2C halves the cols.
    const int inEmbed[2] = {height, width};
    const int outEmbed[2] = {height, halfWidth};
    if (!checkCufft(cufftPlanMany(plan, 2, const_cast<int*>(n), const_cast<int*>(inEmbed), 1, width * height,
                                  const_cast<int*>(outEmbed), 1, halfWidth * height,
                                  CUFFT_R2C, 1),
                    "cufftPlanMany-r2c", error) ||
        !checkCufft(cufftSetStream(*plan, stream), "cufftSetStream-r2c", error)) {
        cufftDestroy(*plan);
        *plan = 0;
        return false;
    }
    return true;
}

bool createPlanC2RBatch(cufftHandle* plan, int width, int height, int batchCount, cudaStream_t stream,
                        std::string* error) {
    const int n[2] = {height, width};
    const int halfWidth = width / 2 + 1;
    // Embed arrays are in {rows, cols} order; C2R expands the cols.
    const int inEmbed[2] = {height, halfWidth};
    const int outEmbed[2] = {height, width};
    if (!checkCufft(cufftPlanMany(plan, 2, const_cast<int*>(n), const_cast<int*>(inEmbed), 1,
                                  halfWidth * height, const_cast<int*>(outEmbed), 1, width * height,
                                  CUFFT_C2R, batchCount),
                    "cufftPlanMany-c2r", error) ||
        !checkCufft(cufftSetStream(*plan, cudaStreamDefault), "cufftSetStream-c2r", error)) {
        cufftDestroy(*plan);
        *plan = 0;
        return false;
    }
    return true;
}

// Real->half-complex driver spectrum (cuFFT R2C). The half-width
// spectrum halves FFT and multiply traffic vs the C2C path.
bool makeImageSpectrumR2C(const float* src,
                          int width,
                          int height,
                          int paddedWidth,
                          int paddedHeight,
                          cufftHandle plan,
                          cudaStream_t stream,
                          DeviceBuffer<float>& paddedReal,
                          DeviceBuffer<cufftComplex>& out,
                          std::string* error) {
    const std::size_t paddedCount = static_cast<std::size_t>(paddedWidth) * paddedHeight;
    const std::size_t halfCount = static_cast<std::size_t>(paddedWidth / 2 + 1) * paddedHeight;
    if (!paddedReal.allocate(paddedCount) || !out.allocate(halfCount)) {
        if (error) *error = "cuda-alloc-image-spectrum-r2c";
        return false;
    }
    dim3 block(16, 16);
    dim3 grid((paddedWidth + block.x - 1) / block.x, (paddedHeight + block.y - 1) / block.y);
    padRealToFloatKernel<<<grid, block, 0, stream>>>(src, width, height, paddedWidth, paddedHeight, paddedReal.ptr);
    if (!checkCuda(cudaGetLastError(), "padRealToFloatKernel", error)) {
        return false;
    }
    return checkCufft(cufftExecR2C(plan, paddedReal.ptr, out.ptr), "cufftExecR2C", error);
}

bool makeKernelSpectrumR2C(const LensDiffKernel& kernel,
                           int paddedWidth,
                           int paddedHeight,
                           cufftHandle plan,
                           cudaStream_t stream,
                           DeviceBuffer<float>& deviceKernel,
                           DeviceBuffer<float>& paddedReal,
                           DeviceBuffer<cufftComplex>& out,
                           std::string* error) {
    const std::size_t kernelCount = cudaKernelValueCount(kernel);
    const float* residentValues = cudaKernelDeviceValues(kernel);
    const std::size_t paddedCount = static_cast<std::size_t>(paddedWidth) * paddedHeight;
    const std::size_t halfCount = static_cast<std::size_t>(paddedWidth / 2 + 1) * paddedHeight;
    if ((residentValues == nullptr && !deviceKernel.allocate(kernelCount)) ||
        !paddedReal.allocate(paddedCount) || !out.allocate(halfCount)) {
        if (error) *error = "cuda-alloc-kernel-spectrum-r2c";
        return false;
    }
    if ((residentValues == nullptr &&
         !checkCuda(cudaMemcpyAsync(deviceKernel.ptr, kernel.values.data(), kernelCount * sizeof(float),
                                    cudaMemcpyHostToDevice, stream),
                    "cudaMemcpyAsync-kernel-values-r2c", error)) ||
        !checkCuda(cudaMemsetAsync(paddedReal.ptr, 0, paddedCount * sizeof(float), stream),
                   "cudaMemsetAsync-kernel-spectrum-r2c", error)) {
        return false;
    }
    dim3 block(16, 16);
    dim3 grid((kernel.size + block.x - 1) / block.x, (kernel.size + block.y - 1) / block.y);
    scatterKernelToFloatKernel<<<grid, block, 0, stream>>>(
        residentValues != nullptr ? residentValues : deviceKernel.ptr,
        kernel.size, paddedWidth, paddedHeight, paddedReal.ptr);
    if (!checkCuda(cudaGetLastError(), "scatterKernelToFloatKernel", error)) {
        return false;
    }
    return checkCufft(cufftExecR2C(plan, paddedReal.ptr, out.ptr), "cufftExecR2C-kernel", error);
}

// Multiply driver x kernel stacks at half width, inverse C2R directly
// into the float plane stack (no extract pass), then apply the same
// 1/N clamp the C2C path applies after its inverse.
bool convolveSpectrumStackR2CToPlaneStack(const DeviceBuffer<cufftComplex>& imageSpectrum,
                                          const DeviceBuffer<cufftComplex>& kernelSpectrumStack,
                                          int width,
                                          int height,
                                          int paddedWidth,
                                          int paddedHeight,
                                          int batchCount,
                                          cufftHandle plan,
                                          cudaStream_t stream,
                                          DeviceBuffer<cufftComplex>& tempSpectrum,
                                          DeviceBuffer<float>& outPlaneStack,
                                          bool applyScaleClamp,
                                          CudaRenderTimingBreakdown* timing,
                                          std::string* error) {
    const std::size_t halfCount = static_cast<std::size_t>(paddedWidth / 2 + 1) * paddedHeight;
    const std::size_t paddedCount = static_cast<std::size_t>(paddedWidth) * paddedHeight;
    // The C2R inverse writes full padded planes; the caller crops
    // them down to frame size when scattering into SpectralPlaneSets.
    if (!tempSpectrum.allocate(halfCount * static_cast<std::size_t>(batchCount)) ||
        !outPlaneStack.allocate(paddedCount * static_cast<std::size_t>(batchCount))) {
        if (error) *error = "cuda-alloc-convolution-r2c-stack";
        return false;
    }
    launchMultiplyComplexPairsStack(imageSpectrum.ptr,
                                    kernelSpectrumStack.ptr,
                                    tempSpectrum.ptr,
                                    halfCount,
                                    batchCount,
                                    1,
                                    stream);
    if (!checkCuda(cudaGetLastError(), "multiplyComplexPairsStackKernel-r2c", error)) {
        return false;
    }
    const auto execStart = std::chrono::steady_clock::now();
    if (!checkCufft(cufftExecC2R(plan, tempSpectrum.ptr, outPlaneStack.ptr), "cufftExecC2R", error)) {
        return false;
    }
    if (timing != nullptr) {
        timing->convolutionMs += std::chrono::duration_cast<std::chrono::duration<double, std::milli>>(
                                     std::chrono::steady_clock::now() - execStart)
                                     .count();
    }
    if (applyScaleClamp) {
        const std::size_t stackPaddedCount = paddedCount * static_cast<std::size_t>(batchCount);
        const int block = 256;
        const int grid = static_cast<int>((stackPaddedCount + block - 1) / block);
        scaleClampStackKernel<<<grid, block, 0, stream>>>(outPlaneStack.ptr, stackPaddedCount,
                                                          1.0f / static_cast<float>(paddedWidth * paddedHeight));
        return checkCuda(cudaGetLastError(), "scaleClampStackKernel", error);
    }
    return true;
}

// VkFFT R2C driver spectrum. The R2C work layout (paddedWidth + 2
// floats per row, 2 * (paddedWidth / 2 + 1)) is byte-identical to the
// contiguous half-width complex layout the multiply kernel expects,
// so the transform runs in place in `out` (no repack copy).
bool makeImageSpectrumVkFFTR2C(const float* src,
                               int width,
                               int height,
                               int paddedWidth,
                               int paddedHeight,
                               LensDiffCudaVkFFTPlanLease* plan,
                               cudaStream_t stream,
                               DeviceBuffer<cufftComplex>& out,
                               std::string* error) {
    const int halfWidth = paddedWidth / 2 + 1;
    const std::size_t halfCount = static_cast<std::size_t>(halfWidth) * paddedHeight;
    if (!out.allocate(halfCount)) {
        if (error) *error = "cuda-alloc-image-spectrum-vkfft-r2c";
        return false;
    }
    dim3 block(16, 16);
    dim3 grid((paddedWidth + block.x - 1) / block.x, (paddedHeight + block.y - 1) / block.y);
    padRealToFloatStrideKernel<<<grid, block, 0, stream>>>(src, width, height, paddedWidth,
                                                           paddedHeight, 2 * halfWidth,
                                                           reinterpret_cast<float*>(out.ptr));
    if (!checkCuda(cudaGetLastError(), "padRealToFloatStrideKernel", error) ||
        !lensDiffCudaVkFFTExecC2C(plan, out.ptr, false, error)) {
        return false;
    }
    return true;
}

bool makeKernelSpectrumVkFFTR2C(const LensDiffKernel& kernel,
                                int paddedWidth,
                                int paddedHeight,
                                LensDiffCudaVkFFTPlanLease* plan,
                                cudaStream_t stream,
                                DeviceBuffer<float>& deviceKernel,
                                DeviceBuffer<cufftComplex>& out,
                                std::string* error) {
    const int halfWidth = paddedWidth / 2 + 1;
    const std::size_t halfCount = static_cast<std::size_t>(halfWidth) * paddedHeight;
    const std::size_t kernelCount = cudaKernelValueCount(kernel);
    const float* residentValues = cudaKernelDeviceValues(kernel);
    if ((residentValues == nullptr && !deviceKernel.allocate(kernelCount)) ||
        !out.allocate(halfCount)) {
        if (error) *error = "cuda-alloc-kernel-spectrum-vkfft-r2c";
        return false;
    }
    if ((residentValues == nullptr &&
         !checkCuda(cudaMemcpyAsync(deviceKernel.ptr, kernel.values.data(), kernelCount * sizeof(float),
                                    cudaMemcpyHostToDevice, stream),
                    "cudaMemcpyAsync-kernel-values-vkfft-r2c", error)) ||
        !checkCuda(cudaMemsetAsync(out.ptr, 0, halfCount * sizeof(cufftComplex), stream),
                   "cudaMemsetAsync-kernel-spectrum-vkfft-r2c", error)) {
        return false;
    }
    dim3 block(16, 16);
    dim3 grid((kernel.size + block.x - 1) / block.x, (kernel.size + block.y - 1) / block.y);
    scatterKernelToFloatStrideKernel<<<grid, block, 0, stream>>>(
        residentValues != nullptr ? residentValues : deviceKernel.ptr,
        kernel.size, paddedWidth, paddedHeight, 2 * halfWidth,
        reinterpret_cast<float*>(out.ptr));
    if (!checkCuda(cudaGetLastError(), "scatterKernelToFloatStrideKernel", error) ||
        !lensDiffCudaVkFFTExecC2C(plan, out.ptr, false, error)) {
        return false;
    }
    return true;
}

// Multiply driver x kernel stacks at half width directly into the
// VkFFT R2C work layout (same byte layout as the contiguous half
// spectrum, slice-major), inverse each slice in place, then either
// extract the 1/N-clamped frame planes into outPlanes (slice order)
// or leave the padded work stack for a fused extract+map pass.
bool convolveSpectrumStackVkFFTR2CToPlanes(const DeviceBuffer<cufftComplex>& imageSpectrum,
                                           const DeviceBuffer<cufftComplex>& kernelSpectrumStack,
                                           int width,
                                           int height,
                                           int paddedWidth,
                                           int paddedHeight,
                                           int batchCount,
                                           LensDiffCudaVkFFTPlanLease* plan,
                                           cudaStream_t stream,
                                           DeviceBuffer<float>& workStack,
                                           const std::vector<DeviceBuffer<float>*>* outPlanes,
                                           CudaRenderTimingBreakdown* timing,
                                           std::string* error,
                                           bool perSliceInverse = false) {
    const int halfWidth = paddedWidth / 2 + 1;
    const std::size_t halfCount = static_cast<std::size_t>(halfWidth) * paddedHeight;
    if (outPlanes != nullptr && static_cast<int>(outPlanes->size()) < batchCount) {
        if (error) *error = "cuda-vkfft-r2c-plane-count";
        return false;
    }
    if (!workStack.allocate(static_cast<std::size_t>(paddedWidth + 2) * paddedHeight *
                            static_cast<std::size_t>(batchCount))) {
        if (error) *error = "cuda-alloc-convolution-vkfft-r2c";
        return false;
    }
    launchMultiplyComplexPairsStack(imageSpectrum.ptr,
                                    kernelSpectrumStack.ptr,
                                    reinterpret_cast<cufftComplex*>(workStack.ptr),
                                    halfCount,
                                    batchCount,
                                    1,
                                    stream);
    if (!checkCuda(cudaGetLastError(), "multiplyComplexPairsStackKernel-vkfft-r2c", error)) {
        return false;
    }
    const auto execStart = std::chrono::steady_clock::now();
    const std::size_t sliceStrideFloats =
        static_cast<std::size_t>(paddedWidth + 2) * static_cast<std::size_t>(paddedHeight);
    const bool ok = execVkfftR2CSliceStack(plan,
                                           workStack.ptr,
                                           true,
                                           sliceStrideFloats,
                                           batchCount,
                                           perSliceInverse,
                                           error);
    if (timing != nullptr) {
        timing->convolutionMs += std::chrono::duration_cast<std::chrono::duration<double, std::milli>>(
                                     std::chrono::steady_clock::now() - execStart)
                                     .count();
    }
    if (!ok) {
        return false;
    }
    if (outPlanes == nullptr) {
        return true;
    }
    dim3 block(16, 16);
    dim3 extractGrid((width + block.x - 1) / block.x, (height + block.y - 1) / block.y);
    const float scale = 1.0f / static_cast<float>(paddedWidth * paddedHeight);
    for (int slice = 0; slice < batchCount; ++slice) {
        extractClampR2CPlaneKernel<<<extractGrid, block, 0, stream>>>(
            workStack.ptr + static_cast<std::size_t>(paddedWidth + 2) * paddedHeight *
                static_cast<std::size_t>(slice),
            paddedWidth + 2, width, height, scale, (*outPlanes)[static_cast<std::size_t>(slice)]->ptr);
    }
    return checkCuda(cudaGetLastError(), "extractClampR2CPlaneKernel", error);
}

bool downloadFloatBuffer(const DeviceBuffer<float>& buffer,
                         std::size_t count,
                         cudaStream_t stream,
                         std::vector<float>* out,
                         const char* stage,
                         std::string* error) {
    if (out == nullptr) {
        if (error) *error = "cuda-null-download-target";
        return false;
    }
    out->assign(count, 0.0f);
    if (count == 0) {
        return true;
    }
    if (!checkCuda(cudaMemcpyAsync(out->data(), buffer.ptr, count * sizeof(float), cudaMemcpyDeviceToHost, stream), stage, error)) {
        return false;
    }
    return checkCuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize-download-float-buffer", error);
}

bool buildPupilAmplitudeOnCuda(const LensDiffParams& params,
                               int pupilSize,
                               cudaStream_t stream,
                               DeviceBuffer<float>* devicePupil,
                               std::string* error) {
    if (devicePupil == nullptr) {
        if (error) *error = "cuda-null-device-pupil";
        return false;
    }
    const std::size_t pupilCount = static_cast<std::size_t>(pupilSize) * pupilSize;
    if (!devicePupil->allocate(pupilCount)) {
        if (error) *error = "cuda-alloc-device-pupil";
        return false;
    }

    DeviceBuffer<float> deviceCustomImage;
    const float* customImagePtr = nullptr;
    PupilRasterParamsCuda rasterParams {};
    rasterParams.size = pupilSize;
    rasterParams.apertureMode = static_cast<int>(params.apertureMode);
    rasterParams.apodizationMode = static_cast<int>(params.apodizationMode);
    rasterParams.bladeCount = params.bladeCount;
    rasterParams.vaneCount = params.vaneCount;
    rasterParams.roundness = static_cast<float>(params.roundness);
    rasterParams.rotationRad = static_cast<float>(params.rotationDeg * kPi / 180.0);
    rasterParams.outerRadius = 0.86f;
    rasterParams.centralObstruction = static_cast<float>(fmax(0.0, fmin(0.95, params.centralObstruction))) * rasterParams.outerRadius;
    rasterParams.vaneThickness = static_cast<float>(fmax(0.0, params.vaneThickness));
    rasterParams.pupilDecenterX = static_cast<float>(params.pupilDecenterX);
    rasterParams.pupilDecenterY = static_cast<float>(params.pupilDecenterY);
    rasterParams.starInnerRadiusRatio = 0.18f + rasterParams.roundness * 0.62f;

    if (params.apertureMode == LensDiffApertureMode::Custom) {
        LensDiffApertureImage image;
        std::string imageError;
        if (LoadLensDiffPreparedApertureImage(params.customAperturePath,
                                              params.customApertureNormalize,
                                              params.customApertureInvert,
                                              &image,
                                              &imageError) &&
            image.width > 0 &&
            image.height > 0 &&
            !image.values.empty()) {
            rasterParams.customWidth = image.width;
            rasterParams.customHeight = image.height;
            const float imageAspect = static_cast<float>(image.width) / static_cast<float>(max(1, image.height));
            rasterParams.fitHalfWidth = imageAspect >= 1.0f ? 1.0f : imageAspect;
            rasterParams.fitHalfHeight = imageAspect >= 1.0f ? 1.0f / imageAspect : 1.0f;
            if (!deviceCustomImage.allocate(image.values.size())) {
                if (error) *error = "cuda-alloc-custom-aperture-image";
                return false;
            }
            if (!checkCuda(cudaMemcpyAsync(deviceCustomImage.ptr,
                                           image.values.data(),
                                           image.values.size() * sizeof(float),
                                           cudaMemcpyHostToDevice,
                                           stream),
                           "cudaMemcpyAsync-custom-aperture-image",
                           error)) {
                return false;
            }
            customImagePtr = deviceCustomImage.ptr;
        } else {
            rasterParams.customWidth = 0;
            rasterParams.customHeight = 0;
            rasterParams.fitHalfWidth = 1.0f;
            rasterParams.fitHalfHeight = 1.0f;
        }
    }

    dim3 block(16, 16);
    dim3 grid((pupilSize + block.x - 1) / block.x, (pupilSize + block.y - 1) / block.y);
    buildPupilAmplitudeKernel<<<grid, block, 0, stream>>>(customImagePtr, rasterParams, devicePupil->ptr);
    return checkCuda(cudaGetLastError(), "buildPupilAmplitudeKernel", error);
}

bool buildPhaseWavesOnCuda(const LensDiffParams& params,
                           int pupilSize,
                           cudaStream_t stream,
                           DeviceBuffer<float>* devicePhase,
                           bool* hasPhase,
                           std::string* error) {
    if (devicePhase == nullptr) {
        if (error) *error = "cuda-null-device-phase";
        return false;
    }
    const std::size_t pupilCount = static_cast<std::size_t>(pupilSize) * pupilSize;
    const bool usePhase = HasLensDiffNonFlatPhase(params);
    if (hasPhase != nullptr) {
        *hasPhase = usePhase;
    }
    if (!devicePhase->allocate(pupilCount)) {
        if (error) *error = "cuda-alloc-device-phase";
        return false;
    }

    PhaseRasterParamsCuda rasterParams {};
    rasterParams.size = pupilSize;
    rasterParams.hasPhase = usePhase ? 1 : 0;
    rasterParams.rotationRad = static_cast<float>(params.rotationDeg * kPi / 180.0);
    rasterParams.outerRadius = 0.86f;
    rasterParams.pupilDecenterX = static_cast<float>(params.pupilDecenterX);
    rasterParams.pupilDecenterY = static_cast<float>(params.pupilDecenterY);
    rasterParams.phaseDefocus = static_cast<float>(params.phaseDefocus);
    rasterParams.phaseAstigmatism0 = static_cast<float>(params.phaseAstigmatism0);
    rasterParams.phaseAstigmatism45 = static_cast<float>(params.phaseAstigmatism45);
    rasterParams.phaseComaX = static_cast<float>(params.phaseComaX);
    rasterParams.phaseComaY = static_cast<float>(params.phaseComaY);
    rasterParams.phaseSpherical = static_cast<float>(params.phaseSpherical);
    rasterParams.phaseTrefoilX = static_cast<float>(params.phaseTrefoilX);
    rasterParams.phaseTrefoilY = static_cast<float>(params.phaseTrefoilY);
    rasterParams.phaseSecondaryAstigmatism0 = static_cast<float>(params.phaseSecondaryAstigmatism0);
    rasterParams.phaseSecondaryAstigmatism45 = static_cast<float>(params.phaseSecondaryAstigmatism45);
    rasterParams.phaseQuadrafoil0 = static_cast<float>(params.phaseQuadrafoil0);
    rasterParams.phaseQuadrafoil45 = static_cast<float>(params.phaseQuadrafoil45);
    rasterParams.phaseSecondaryComaX = static_cast<float>(params.phaseSecondaryComaX);
    rasterParams.phaseSecondaryComaY = static_cast<float>(params.phaseSecondaryComaY);

    dim3 block(16, 16);
    dim3 grid((pupilSize + block.x - 1) / block.x, (pupilSize + block.y - 1) / block.y);
    buildPhaseWavesKernel<<<grid, block, 0, stream>>>(rasterParams, devicePhase->ptr);
    return checkCuda(cudaGetLastError(), "buildPhaseWavesKernel", error);
}

bool buildShiftedRawPsfOnCuda(const DeviceBuffer<float>& devicePupil,
                              const DeviceBuffer<float>* devicePhase,
                              int pupilSize,
                              int rawPsfSize,
                              CudaFftPolicy fftPolicy,
                              CudaFftBackend requestedFftBackend,
                              bool vkfftStrict,
                              cudaStream_t stream,
                              CudaPsfBuildContext* buildContext,
                              DeviceBuffer<float>* deviceShiftedRawPsf,
                              std::vector<float>* shiftedRawPsfDisplay,
                              CudaRenderTimingBreakdown* timing,
                              std::string* error) {
    if (deviceShiftedRawPsf == nullptr || buildContext == nullptr) {
        if (error) *error = "missing-shifted-raw-psf-device-output";
        return false;
    }

    const std::size_t rawCount = static_cast<std::size_t>(rawPsfSize) * rawPsfSize;
    const bool usePhase = devicePhase != nullptr && devicePhase->ptr != nullptr;

    if (!buildContext->shiftedIntensity.allocate(rawCount) ||
        !deviceShiftedRawPsf->allocate(rawCount) ||
        !buildContext->rawSpectrum.allocate(rawCount)) {
        if (error) *error = "cuda-alloc-raw-psf-build";
        return false;
    }

    if (!checkCuda(cudaMemsetAsync(buildContext->rawSpectrum.ptr, 0, rawCount * sizeof(cufftComplex), stream),
                   "cudaMemsetAsync-raw-psf-spectrum",
                   error)) {
        return false;
    }

    const int offset = std::max(0, (rawPsfSize - pupilSize) / 2);
    dim3 block(16, 16);
    dim3 pupilGrid((pupilSize + block.x - 1) / block.x, (pupilSize + block.y - 1) / block.y);
    embedCenteredComplexPupilKernel<<<pupilGrid, block, 0, stream>>>(
        devicePupil.ptr,
        usePhase ? devicePhase->ptr : nullptr,
        pupilSize,
        rawPsfSize,
        offset,
        buildContext->rawSpectrum.ptr);
    if (!checkCuda(cudaGetLastError(), "embedCenteredComplexPupilKernel", error)) {
        return false;
    }

    CudaFftPlanLease fftPlan;
    const CudaFftBackend psfFftBackend =
        resolveCudaFftBackendForSubsystem(CudaFftSubsystem::PsfBank, requestedFftBackend, fftPolicy, timing);
    if (!acquireFftPlan(CudaFftSubsystem::PsfBank,
                        psfFftBackend,
                        vkfftStrict,
                        nullptr,
                        usePersistentVkfftRepositoryForSubsystem(CudaFftSubsystem::PsfBank, fftPolicy, false),
                        rawPsfSize,
                        rawPsfSize,
                        1,
                        stream,
                        timing,
                        &fftPlan,
                        error)) {
        return false;
    }

    const bool fftOk = execFftC2C(&fftPlan, CudaFftSubsystem::PsfBank, buildContext->rawSpectrum, false, rawPsfSize, rawPsfSize, stream, timing, error);
    if (!fftOk) {
        return false;
    }

    dim3 rawGrid((rawPsfSize + block.x - 1) / block.x, (rawPsfSize + block.y - 1) / block.y);
    extractShiftedIntensityKernel<<<rawGrid, block, 0, stream>>>(buildContext->rawSpectrum.ptr,
                                                                 rawPsfSize,
                                                                 buildContext->shiftedIntensity.ptr);
    if (!checkCuda(cudaGetLastError(), "extractShiftedIntensityKernel", error)) {
        return false;
    }
    if (!normalizeDeviceBufferGpu(buildContext->shiftedIntensity,
                                  rawCount,
                                  &buildContext->reductionScalarA,
                                  &buildContext->reductionScalarB,
                                  stream,
                                  error)) {
        return false;
    }
    if (!checkCuda(cudaMemcpyAsync(deviceShiftedRawPsf->ptr,
                                   buildContext->shiftedIntensity.ptr,
                                   rawCount * sizeof(float),
                                   cudaMemcpyDeviceToDevice,
                                   stream),
                   "cudaMemcpyAsync-raw-psf-device-copy",
                   error)) {
        return false;
    }
    if (shiftedRawPsfDisplay != nullptr) {
        shiftedRawPsfDisplay->assign(rawCount, 0.0f);
        if (!checkCuda(cudaMemcpyAsync(shiftedRawPsfDisplay->data(),
                                       deviceShiftedRawPsf->ptr,
                                       rawCount * sizeof(float),
                                       cudaMemcpyDeviceToHost,
                                       stream),
                       "cudaMemcpyAsync-raw-psf-readback",
                       error) ||
            !checkCuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize-raw-psf-readback", error)) {
            return false;
        }
    }
    return true;
}

std::vector<float> radialMeanProfileCuda(const std::vector<float>& image, int size) {
    const int radiusMax = size / 2;
    std::vector<float> sums(static_cast<std::size_t>(radiusMax + 1), 0.0f);
    std::vector<int> counts(static_cast<std::size_t>(radiusMax + 1), 0);
    const float center = (size & 1) == 0 ? static_cast<float>(size) * 0.5f
                                         : static_cast<float>(size - 1) * 0.5f;
    for (int y = 0; y < size; ++y) {
        for (int x = 0; x < size; ++x) {
            const float dx = static_cast<float>(x) - center;
            const float dy = static_cast<float>(y) - center;
            const int r = std::min(radiusMax, static_cast<int>(std::round(std::sqrt(dx * dx + dy * dy))));
            sums[static_cast<std::size_t>(r)] += image[static_cast<std::size_t>(y) * size + x];
            counts[static_cast<std::size_t>(r)] += 1;
        }
    }
    std::vector<float> profile(static_cast<std::size_t>(radiusMax + 1), 0.0f);
    for (int r = 0; r <= radiusMax; ++r) {
        profile[static_cast<std::size_t>(r)] = sums[static_cast<std::size_t>(r)] / static_cast<float>(std::max(1, counts[static_cast<std::size_t>(r)]));
    }
    return profile;
}

float refineParabolicMinimumCuda(float left, float center, float right) {
    const float denom = left - 2.0f * center + right;
    if (std::abs(denom) < 1e-6f) {
        return 0.0f;
    }
    return std::max(-0.5f, std::min(0.5f, 0.5f * (left - right) / denom));
}

float estimateFirstMinimumRadiusCuda(const std::vector<float>& shiftedRawPsf, int size) {
    const std::vector<float> profile = radialMeanProfileCuda(shiftedRawPsf, size);
    if (profile.size() < 4U) {
        return 1.0f;
    }
    std::vector<float> smooth(profile.size(), 0.0f);
    for (std::size_t i = 0; i < profile.size(); ++i) {
        const float left = profile[i == 0 ? 0 : i - 1];
        const float center = profile[i];
        const float right = profile[i + 1 < profile.size() ? i + 1 : i];
        smooth[i] = (left + 2.0f * center + right) * 0.25f;
    }
    int bestIndex = 1;
    float bestValue = smooth[1];
    int descentCount = smooth[1] < smooth[0] ? 1 : 0;
    for (int i = 2; i + 1 < static_cast<int>(smooth.size()); ++i) {
        if (smooth[static_cast<std::size_t>(i)] <= smooth[static_cast<std::size_t>(i - 1)]) {
            descentCount += 1;
            if (smooth[static_cast<std::size_t>(i)] < bestValue) {
                bestValue = smooth[static_cast<std::size_t>(i)];
                bestIndex = i;
            }
            continue;
        }
        if (descentCount >= 2 && bestIndex > 0 && bestIndex + 1 < static_cast<int>(smooth.size())) {
            const float offset = refineParabolicMinimumCuda(smooth[static_cast<std::size_t>(bestIndex - 1)],
                                                            smooth[static_cast<std::size_t>(bestIndex)],
                                                            smooth[static_cast<std::size_t>(bestIndex + 1)]);
            return std::max(1.0f, static_cast<float>(bestIndex) + offset);
        }
        bestIndex = i;
        bestValue = smooth[static_cast<std::size_t>(i)];
        descentCount = 0;
    }
    const int fallbackLimit = std::max(2, std::min<int>(static_cast<int>(smooth.size()) - 1, std::max(4, size / 8)));
    bestIndex = 1;
    bestValue = smooth[1];
    for (int i = 2; i <= fallbackLimit; ++i) {
        if (smooth[static_cast<std::size_t>(i)] < bestValue) {
            bestValue = smooth[static_cast<std::size_t>(i)];
            bestIndex = i;
        }
    }
    if (bestIndex > 0 && bestIndex + 1 < static_cast<int>(smooth.size())) {
        const float offset = refineParabolicMinimumCuda(smooth[static_cast<std::size_t>(bestIndex - 1)],
                                                        smooth[static_cast<std::size_t>(bestIndex)],
                                                        smooth[static_cast<std::size_t>(bestIndex + 1)]);
        return std::max(1.0f, static_cast<float>(bestIndex) + offset);
    }
    return static_cast<float>(bestIndex);
}

std::vector<float> wavelengthsForModeCuda(LensDiffSpectralMode mode) {
    switch (mode) {
        case LensDiffSpectralMode::Spectral9:
            return {420.0f, 450.0f, 480.0f, 510.0f, 540.0f, 570.0f, 600.0f, 630.0f, 660.0f};
        case LensDiffSpectralMode::Spectral5:
            return {440.0f, 490.0f, 540.0f, 590.0f, 640.0f};
        case LensDiffSpectralMode::Tristimulus:
            return {460.0f, 550.0f, 610.0f};
        case LensDiffSpectralMode::Mono:
        default:
            return {550.0f};
    }
}

bool buildBaseKernelsFromRawPsfOnCuda(const std::vector<float>& rawPsf,
                                      int rawPsfSize,
                                      const std::vector<float>& wavelengths,
                                      float scaleBase,
                                      int supportRadius,
                                      cudaStream_t stream,
                                      std::vector<LensDiffKernel>* outKernels,
                                      std::string* error) {
    if (outKernels == nullptr) {
        if (error) *error = "missing-base-kernel-output";
        return false;
    }

    const int kernelSize = supportRadius * 2 + 1;
    const std::size_t rawCount = static_cast<std::size_t>(rawPsfSize) * rawPsfSize;
    const std::size_t kernelCount = static_cast<std::size_t>(kernelSize) * kernelSize;
    DeviceBuffer<float> deviceRawPsf;
    DeviceBuffer<float> deviceKernel;
    if (!deviceRawPsf.allocate(rawCount) || !deviceKernel.allocate(kernelCount)) {
        if (error) *error = "cuda-alloc-base-kernels";
        return false;
    }
    if (!checkCuda(cudaMemcpyAsync(deviceRawPsf.ptr,
                                   rawPsf.data(),
                                   rawCount * sizeof(float),
                                   cudaMemcpyHostToDevice,
                                   stream),
                   "cudaMemcpyAsync-upload-raw-psf",
                   error)) {
        return false;
    }

    dim3 block(16, 16);
    dim3 grid((kernelSize + block.x - 1) / block.x, (kernelSize + block.y - 1) / block.y);
    std::vector<float> hostKernel(kernelCount, 0.0f);
    outKernels->clear();
    outKernels->reserve(wavelengths.size());
    for (float wavelength : wavelengths) {
        const float scaleFactor = scaleBase * (wavelength / 550.0f);
        const float invScale = 1.0f / std::max(scaleFactor, 0.05f);
        resampleRawPsfKernel<<<grid, block, 0, stream>>>(deviceRawPsf.ptr, rawPsfSize, invScale, supportRadius, deviceKernel.ptr);
        if (!checkCuda(cudaGetLastError(), "resampleRawPsfKernel", error)) {
            return false;
        }
        if (!checkCuda(cudaMemcpyAsync(hostKernel.data(),
                                       deviceKernel.ptr,
                                       kernelCount * sizeof(float),
                                       cudaMemcpyDeviceToHost,
                                       stream),
                       "cudaMemcpyAsync-download-base-kernel",
                       error)) {
            return false;
        }
        if (!checkCuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize-base-kernel", error)) {
            return false;
        }
        float sum = 0.0f;
        for (float value : hostKernel) {
            sum += value;
        }
        if (sum > 0.0f) {
            const float invSum = 1.0f / sum;
            for (float& value : hostKernel) {
                value *= invSum;
            }
        }
        LensDiffKernel kernel {};
        kernel.size = kernelSize;
        kernel.values = hostKernel;
        outKernels->push_back(std::move(kernel));
    }
    return true;
}

bool normalizeDeviceBuffer(DeviceBuffer<float>& buffer,
                           std::size_t count,
                           cudaStream_t stream,
                           std::string* error) {
    if (count == 0) {
        return true;
    }
    float hostSum = 0.0f;
    DeviceBuffer<float> deviceSum;
    if (!deviceSum.allocate(1)) {
        if (error) *error = "cuda-alloc-normalize-sum";
        return false;
    }
    if (!checkCuda(cudaMemsetAsync(deviceSum.ptr, 0, sizeof(float), stream), "cudaMemsetAsync-normalize-sum", error)) {
        return false;
    }
    const int block = 256;
    const int grid = static_cast<int>((count + block - 1) / block);
    lumaReduceKernel<<<grid, block, 0, stream>>>(buffer.ptr, buffer.ptr, buffer.ptr, count, deviceSum.ptr);
    if (!checkCuda(cudaGetLastError(), "lumaReduceKernel-normalize", error)) {
        return false;
    }
    if (!checkCuda(cudaMemcpyAsync(&hostSum, deviceSum.ptr, sizeof(float), cudaMemcpyDeviceToHost, stream), "cudaMemcpyAsync-normalize-sum", error)) {
        return false;
    }
    if (!checkCuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize-normalize-sum", error)) {
        return false;
    }
    if (hostSum <= 0.0f) {
        return true;
    }
    scaleBufferKernel<<<grid, block, 0, stream>>>(buffer.ptr, count, 1.0f / hostSum);
    return checkCuda(cudaGetLastError(), "scaleBufferKernel-normalize", error);
}

bool buildAzimuthalMeanKernelOnCuda(const LensDiffKernel& baseKernel,
                                    cudaStream_t stream,
                                    DeviceBuffer<float>* meanKernel,
                                    KernelStatsHost* outStats,
                                    std::string* error) {
    if (meanKernel == nullptr || outStats == nullptr) {
        if (error) *error = "cuda-null-mean-kernel-target";
        return false;
    }
    const int kernelSize = baseKernel.size;
    const std::size_t kernelCount = baseKernel.values.size();
    const int radiusMax = kernelSize / 2;
    DeviceBuffer<float> deviceBaseKernel;
    DeviceBuffer<float> deviceSums;
    DeviceBuffer<int> deviceCounts;
    if (!deviceBaseKernel.allocate(kernelCount) || !deviceSums.allocate(static_cast<std::size_t>(radiusMax + 1)) ||
        !deviceCounts.allocate(static_cast<std::size_t>(radiusMax + 1)) || !meanKernel->allocate(kernelCount)) {
        if (error) *error = "cuda-alloc-mean-kernel";
        return false;
    }
    if (!checkCuda(cudaMemcpyAsync(deviceBaseKernel.ptr,
                                   baseKernel.values.data(),
                                   kernelCount * sizeof(float),
                                   cudaMemcpyHostToDevice,
                                   stream),
                   "cudaMemcpyAsync-upload-base-kernel-mean",
                   error)) {
        return false;
    }
    if (!checkCuda(cudaMemsetAsync(deviceSums.ptr, 0, static_cast<std::size_t>(radiusMax + 1) * sizeof(float), stream),
                   "cudaMemsetAsync-radial-sums",
                   error) ||
        !checkCuda(cudaMemsetAsync(deviceCounts.ptr, 0, static_cast<std::size_t>(radiusMax + 1) * sizeof(int), stream),
                   "cudaMemsetAsync-radial-counts",
                   error)) {
        return false;
    }

    dim3 block2d(16, 16);
    dim3 grid2d((kernelSize + block2d.x - 1) / block2d.x, (kernelSize + block2d.y - 1) / block2d.y);
    const float center = static_cast<float>(kernelSize - 1) * 0.5f;
    accumulateRadialProfileKernel<<<grid2d, block2d, 0, stream>>>(deviceBaseKernel.ptr, kernelSize, radiusMax, center, deviceSums.ptr, deviceCounts.ptr);
    if (!checkCuda(cudaGetLastError(), "accumulateRadialProfileKernel", error)) {
        return false;
    }
    expandRadialMeanKernel<<<grid2d, block2d, 0, stream>>>(deviceSums.ptr, deviceCounts.ptr, kernelSize, radiusMax, center, meanKernel->ptr);
    if (!checkCuda(cudaGetLastError(), "expandRadialMeanKernel", error)) {
        return false;
    }
    if (!normalizeDeviceBuffer(*meanKernel, kernelCount, stream, error)) {
        return false;
    }

    outStats->sums.assign(static_cast<std::size_t>(radiusMax + 1), 0.0f);
    outStats->counts.assign(static_cast<std::size_t>(radiusMax + 1), 0);
    if (!checkCuda(cudaMemcpyAsync(outStats->sums.data(),
                                   deviceSums.ptr,
                                   static_cast<std::size_t>(radiusMax + 1) * sizeof(float),
                                   cudaMemcpyDeviceToHost,
                                   stream),
                   "cudaMemcpyAsync-download-radial-sums",
                   error) ||
        !checkCuda(cudaMemcpyAsync(outStats->counts.data(),
                                   deviceCounts.ptr,
                                   static_cast<std::size_t>(radiusMax + 1) * sizeof(int),
                                   cudaMemcpyDeviceToHost,
                                   stream),
                   "cudaMemcpyAsync-download-radial-counts",
                   error)) {
        return false;
    }
    return checkCuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize-mean-kernel", error);
}

bool buildShapedKernelOnCuda(const LensDiffKernel& baseKernel,
                             const DeviceBuffer<float>& meanKernel,
                             float anisotropyEmphasis,
                             cudaStream_t stream,
                             DeviceBuffer<float>* shapedKernel,
                             std::string* error) {
    if (shapedKernel == nullptr) {
        if (error) *error = "cuda-null-shaped-kernel-target";
        return false;
    }
    const std::size_t kernelCount = baseKernel.values.size();
    DeviceBuffer<float> deviceBaseKernel;
    if (!deviceBaseKernel.allocate(kernelCount) || !shapedKernel->allocate(kernelCount)) {
        if (error) *error = "cuda-alloc-shaped-kernel";
        return false;
    }
    if (!checkCuda(cudaMemcpyAsync(deviceBaseKernel.ptr,
                                   baseKernel.values.data(),
                                   kernelCount * sizeof(float),
                                   cudaMemcpyHostToDevice,
                                   stream),
                   "cudaMemcpyAsync-upload-base-kernel-shaped",
                   error)) {
        return false;
    }
    const float gain = 1.0f + std::max(0.0f, anisotropyEmphasis) * 4.0f;
    const int block = 256;
    const int grid = static_cast<int>((kernelCount + block - 1) / block);
    reshapeKernel<<<grid, block, 0, stream>>>(deviceBaseKernel.ptr, meanKernel.ptr, kernelCount, gain, shapedKernel->ptr);
    if (!checkCuda(cudaGetLastError(), "reshapeKernel", error)) {
        return false;
    }
    return normalizeDeviceBuffer(*shapedKernel, kernelCount, stream, error);
}

bool buildStructureKernelOnCuda(const DeviceBuffer<float>& shapedKernel,
                                const DeviceBuffer<float>& meanKernel,
                                std::size_t kernelCount,
                                cudaStream_t stream,
                                DeviceBuffer<float>* structureKernel,
                                std::string* error) {
    if (structureKernel == nullptr) {
        if (error) *error = "cuda-null-structure-kernel-target";
        return false;
    }
    if (!structureKernel->allocate(kernelCount)) {
        if (error) *error = "cuda-alloc-structure-kernel";
        return false;
    }
    const int block = 256;
    const int grid = static_cast<int>((kernelCount + block - 1) / block);
    positiveResidualKernelCuda<<<grid, block, 0, stream>>>(shapedKernel.ptr, meanKernel.ptr, kernelCount, structureKernel->ptr);
    if (!checkCuda(cudaGetLastError(), "positiveResidualKernelCuda", error)) {
        return false;
    }
    return normalizeDeviceBuffer(*structureKernel, kernelCount, stream, error);
}

bool computeAdaptiveSupportStatsOnCuda(const DeviceBuffer<float>& shapedKernel,
                                       int kernelSize,
                                       int maxRadius,
                                       cudaStream_t stream,
                                       KernelStatsHost* outStats,
                                       float* outTotalEnergy,
                                       float* outGlobalPeak,
                                       std::string* error) {
    if (outStats == nullptr || outTotalEnergy == nullptr || outGlobalPeak == nullptr) {
        if (error) *error = "cuda-null-support-stats-target";
        return false;
    }
    const int radiusMax = std::min(maxRadius, kernelSize / 2);
    DeviceBuffer<float> deviceRingEnergy;
    DeviceBuffer<float> deviceRingPeak;
    DeviceBuffer<float> deviceTotalEnergy;
    DeviceBuffer<float> deviceGlobalPeak;
    if (!deviceRingEnergy.allocate(static_cast<std::size_t>(radiusMax + 1)) ||
        !deviceRingPeak.allocate(static_cast<std::size_t>(radiusMax + 1)) ||
        !deviceTotalEnergy.allocate(1) ||
        !deviceGlobalPeak.allocate(1)) {
        if (error) *error = "cuda-alloc-support-stats";
        return false;
    }
    if (!checkCuda(cudaMemsetAsync(deviceRingEnergy.ptr, 0, static_cast<std::size_t>(radiusMax + 1) * sizeof(float), stream),
                   "cudaMemsetAsync-ring-energy",
                   error) ||
        !checkCuda(cudaMemsetAsync(deviceRingPeak.ptr, 0, static_cast<std::size_t>(radiusMax + 1) * sizeof(float), stream),
                   "cudaMemsetAsync-ring-peak",
                   error) ||
        !checkCuda(cudaMemsetAsync(deviceTotalEnergy.ptr, 0, sizeof(float), stream), "cudaMemsetAsync-total-energy", error) ||
        !checkCuda(cudaMemsetAsync(deviceGlobalPeak.ptr, 0, sizeof(float), stream), "cudaMemsetAsync-global-peak", error)) {
        return false;
    }
    dim3 block2d(16, 16);
    dim3 grid2d((kernelSize + block2d.x - 1) / block2d.x, (kernelSize + block2d.y - 1) / block2d.y);
    const float center = static_cast<float>(kernelSize - 1) * 0.5f;
    accumulateSupportStatsKernel<<<grid2d, block2d, 0, stream>>>(
        shapedKernel.ptr, kernelSize, radiusMax, center, deviceRingEnergy.ptr, deviceRingPeak.ptr, deviceTotalEnergy.ptr, deviceGlobalPeak.ptr);
    if (!checkCuda(cudaGetLastError(), "accumulateSupportStatsKernel", error)) {
        return false;
    }

    outStats->ringEnergy.assign(static_cast<std::size_t>(radiusMax + 1), 0.0f);
    outStats->ringPeak.assign(static_cast<std::size_t>(radiusMax + 1), 0.0f);
    if (!checkCuda(cudaMemcpyAsync(outStats->ringEnergy.data(),
                                   deviceRingEnergy.ptr,
                                   static_cast<std::size_t>(radiusMax + 1) * sizeof(float),
                                   cudaMemcpyDeviceToHost,
                                   stream),
                   "cudaMemcpyAsync-download-ring-energy",
                   error) ||
        !checkCuda(cudaMemcpyAsync(outStats->ringPeak.data(),
                                   deviceRingPeak.ptr,
                                   static_cast<std::size_t>(radiusMax + 1) * sizeof(float),
                                   cudaMemcpyDeviceToHost,
                                   stream),
                   "cudaMemcpyAsync-download-ring-peak",
                   error) ||
        !checkCuda(cudaMemcpyAsync(outTotalEnergy, deviceTotalEnergy.ptr, sizeof(float), cudaMemcpyDeviceToHost, stream),
                   "cudaMemcpyAsync-download-total-energy",
                   error) ||
        !checkCuda(cudaMemcpyAsync(outGlobalPeak, deviceGlobalPeak.ptr, sizeof(float), cudaMemcpyDeviceToHost, stream),
                   "cudaMemcpyAsync-download-global-peak",
                   error)) {
        return false;
    }
    return checkCuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize-support-stats", error);
}

int estimateAdaptiveSupportRadiusFromStats(const KernelStatsHost& stats, int maxRadius, float totalEnergy, float globalPeak) {
    const int radiusMax = std::min(maxRadius, static_cast<int>(stats.ringEnergy.size()) - 1);
    if (radiusMax < 0 || totalEnergy <= 1e-6f || globalPeak <= 1e-6f) {
        return std::max(4, maxRadius);
    }
    static const bool debugSupport = std::getenv("LENSDIFF_DEBUG_SUPPORT") != nullptr;
    std::vector<float> outsidePeak(static_cast<std::size_t>(radiusMax + 2), 0.0f);
    for (int r = radiusMax; r >= 0; --r) {
        outsidePeak[static_cast<std::size_t>(r)] = std::max(stats.ringPeak[static_cast<std::size_t>(r)], outsidePeak[static_cast<std::size_t>(r + 1)]);
    }
    float cumulativeEnergy = 0.0f;
    for (int r = 0; r <= radiusMax; ++r) {
        cumulativeEnergy += stats.ringEnergy[static_cast<std::size_t>(r)];
        const float captured = cumulativeEnergy / totalEnergy;
        const float remainingPeak = outsidePeak[static_cast<std::size_t>(std::min(radiusMax + 1, r + 1))];
        if (debugSupport && (r % 20 == 0 || r == radiusMax)) {
            std::fprintf(stderr, "DBG support r=%d captured=%.6f remainingPeak/peak=%.5f\n",
                         r, captured, globalPeak > 0.0f ? remainingPeak / globalPeak : 0.0f);
        }
        if (captured >= 0.9999f && remainingPeak <= globalPeak * 2e-4f) {
            return std::max(4, r + 1);
        }
    }
    return std::max(4, radiusMax);
}

bool downloadCroppedKernel(const DeviceBuffer<float>& srcKernel,
                           int srcSize,
                           int radius,
                           cudaStream_t stream,
                           LensDiffKernel* outKernel,
                           std::string* error) {
    if (outKernel == nullptr) {
        if (error) *error = "cuda-null-download-kernel-target";
        return false;
    }
    const int clampedRadius = std::max(1, std::min(radius, srcSize / 2));
    const int dstSize = clampedRadius * 2 + 1;
    const std::size_t dstCount = static_cast<std::size_t>(dstSize) * dstSize;
    DeviceBuffer<float> deviceCropped;
    DeviceBuffer<float> deviceSum;
    if (!deviceCropped.allocate(dstCount)) {
        if (error) *error = "cuda-alloc-cropped-kernel";
        return false;
    }
    if (!deviceSum.allocate(1)) {
        if (error) *error = "cuda-alloc-cropped-kernel-sum";
        return false;
    }
    dim3 block2d(16, 16);
    dim3 grid2d((dstSize + block2d.x - 1) / block2d.x, (dstSize + block2d.y - 1) / block2d.y);
    cropKernelToRadiusCuda<<<grid2d, block2d, 0, stream>>>(srcKernel.ptr, srcSize, clampedRadius, dstSize, deviceCropped.ptr);
    if (!checkCuda(cudaGetLastError(), "cropKernelToRadiusCuda", error)) {
        return false;
    }
    applySupportBoundaryTaperCuda<<<grid2d, block2d, 0, stream>>>(deviceCropped.ptr, dstSize, clampedRadius);
    if (!checkCuda(cudaGetLastError(), "applySupportBoundaryTaperCuda", error)) {
        return false;
    }
    if (!checkCuda(cudaMemsetAsync(deviceSum.ptr, 0, sizeof(float), stream), "cudaMemsetAsync-cropped-kernel-sum", error)) {
        return false;
    }
    const int sumBlock = 256;
    const int sumGrid = static_cast<int>((dstCount + sumBlock - 1) / sumBlock);
    reduceSumKernel<<<sumGrid, sumBlock, 0, stream>>>(deviceCropped.ptr, dstCount, deviceSum.ptr);
    if (!checkCuda(cudaGetLastError(), "reduceSumKernel-cropped-kernel", error)) {
        return false;
    }
    float sum = 0.0f;
    if (!checkCuda(cudaMemcpyAsync(&sum, deviceSum.ptr, sizeof(float), cudaMemcpyDeviceToHost, stream),
                   "cudaMemcpyAsync-cropped-kernel-sum",
                   error)) {
        return false;
    }
    if (!checkCuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize-cropped-kernel-sum", error)) {
        return false;
    }
    if (sum > 0.0f) {
        scaleBufferKernel<<<sumGrid, sumBlock, 0, stream>>>(deviceCropped.ptr, dstCount, 1.0f / sum);
        if (!checkCuda(cudaGetLastError(), "scaleBufferKernel-cropped-kernel", error)) {
            return false;
        }
    }
    outKernel->size = dstSize;
    outKernel->values.assign(dstCount, 0.0f);
    if (!checkCuda(cudaMemcpyAsync(outKernel->values.data(),
                                   deviceCropped.ptr,
                                   dstCount * sizeof(float),
                                   cudaMemcpyDeviceToHost,
                                   stream),
                   "cudaMemcpyAsync-download-cropped-kernel",
                   error)) {
        return false;
    }
    if (!checkCuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize-download-cropped-kernel", error)) {
        return false;
    }
    return true;
}

bool cudaDebugEnvEnabled(const char* name) {
    const char* value = std::getenv(name);
    if (value == nullptr || *value == '\0') {
        return false;
    }
    const std::string text(value);
    return text != "0" && text != "false" && text != "FALSE" && text != "off" && text != "OFF";
}

bool cudaPsfNeedsCoreStructure(const LensDiffParams& params);

bool finalizePsfBankLegacyOnCuda(const LensDiffParams& params,
                                 const LensDiffPsfBankKey& key,
                                 const std::vector<float>& pupil,
                                 const std::vector<float>& phaseWaves,
                                 int pupilSize,
                                 const DeviceBuffer<float>& rawPsf,
                                 int rawPsfSize,
                                 const std::vector<float>& wavelengths,
                                 float scaleBase,
                                 float kernelRadiusScale,
                                 cudaStream_t stream,
                                 LensDiffPsfBankCache* cache,
                                 CudaPsfBuildContext* buildContext,
                                 std::string* error) {
    if (cache == nullptr) {
        if (error) *error = "cuda-null-psf-cache";
        return false;
    }
    CudaPsfBuildContext localContext {};
    CudaPsfBuildContext* psfContext = buildContext != nullptr ? buildContext : &localContext;
    *cache = {};
    cache->valid = true;
    cache->key = key;
    cache->supportRadiusPx = 4;
    cache->pupilDisplay = pupil;
    cache->pupilDisplaySize = pupil.empty() ? 0 : pupilSize;
    cache->phaseDisplay = phaseWaves;
    cache->phaseDisplaySize = phaseWaves.empty() ? 0 : pupilSize;
    const bool keepCoreStructure =
        cudaPsfNeedsCoreStructure(params) || cudaDebugEnvEnabled("LENSDIFF_PSF_FULL_BINS");
    cache->trimmedCoreStructure = !keepCoreStructure;
    cache->bins.clear();
    cache->bins.reserve(wavelengths.size());

    const int maxKernelRadiusPx = std::max(4, ResolveLensDiffMaxKernelRadiusPx(params));
    const int kernelSize = maxKernelRadiusPx * 2 + 1;
    const int radiusMax = kernelSize / 2;
    const std::size_t kernelCount = static_cast<std::size_t>(kernelSize) * kernelSize;
    if (!psfContext->baseKernel.allocate(kernelCount) ||
        !psfContext->meanKernel.allocate(kernelCount) ||
        !psfContext->shapedKernel.allocate(kernelCount) ||
        !psfContext->structureKernel.allocate(kernelCount) ||
        !psfContext->ringSums.allocate(static_cast<std::size_t>(radiusMax + 1)) ||
        !psfContext->ringCounts.allocate(static_cast<std::size_t>(radiusMax + 1)) ||
        !psfContext->ringEnergy.allocate(static_cast<std::size_t>(radiusMax + 1)) ||
        !psfContext->ringPeak.allocate(static_cast<std::size_t>(radiusMax + 1)) ||
        !psfContext->totalEnergy.allocate(1) ||
        !psfContext->globalPeak.allocate(1)) {
        if (error) *error = "cuda-alloc-psf-build-context";
        return false;
    }

    dim3 block2d(16, 16);
    dim3 kernelGrid((kernelSize + block2d.x - 1) / block2d.x, (kernelSize + block2d.y - 1) / block2d.y);
    const bool legacyAccumulators = cudaDebugEnvEnabled("LENSDIFF_PSF_LEGACY_ACCUM");
    const int sharedGridDim = std::min(16, std::max(1, (kernelSize + 15) / 16));
    dim3 sharedStatsGrid(sharedGridDim, sharedGridDim);
    const std::size_t radialSharedBytes = static_cast<std::size_t>(radiusMax + 1) * (sizeof(float) + sizeof(int));
    const std::size_t supportSharedBytes = static_cast<std::size_t>(radiusMax + 1) * sizeof(float) * 2U +
                                           sizeof(float) * 2U;
    const bool useSharedAccumulators = !legacyAccumulators && radiusMax + 1 <= 4096;

    for (std::size_t i = 0; i < wavelengths.size(); ++i) {
        const auto wavelengthStart = std::chrono::steady_clock::now();
        const float wavelength = wavelengths[i];
        // scaleBase is defined at the fixed reference short side; stretch
        // it to the working kernel radius so the working kernel covers
        // the same angular extent of the raw PSF.
        const float scaleFactor = scaleBase * (wavelength / 550.0f) * kernelRadiusScale;
        const float invScale = 1.0f / std::max(scaleFactor, 0.05f);
        const auto finalizeStart = std::chrono::steady_clock::now();

        if (!checkCuda(cudaMemsetAsync(psfContext->ringSums.ptr, 0, static_cast<std::size_t>(radiusMax + 1) * sizeof(float), stream),
                       "cudaMemsetAsync-psf-ring-sums",
                       error) ||
            !checkCuda(cudaMemsetAsync(psfContext->ringCounts.ptr, 0, static_cast<std::size_t>(radiusMax + 1) * sizeof(int), stream),
                       "cudaMemsetAsync-psf-ring-counts",
                       error) ||
            !checkCuda(cudaMemsetAsync(psfContext->ringEnergy.ptr, 0, static_cast<std::size_t>(radiusMax + 1) * sizeof(float), stream),
                       "cudaMemsetAsync-psf-ring-energy",
                       error) ||
            !checkCuda(cudaMemsetAsync(psfContext->ringPeak.ptr, 0, static_cast<std::size_t>(radiusMax + 1) * sizeof(float), stream),
                       "cudaMemsetAsync-psf-ring-peak",
                       error) ||
            !checkCuda(cudaMemsetAsync(psfContext->totalEnergy.ptr, 0, sizeof(float), stream), "cudaMemsetAsync-psf-total-energy", error) ||
            !checkCuda(cudaMemsetAsync(psfContext->globalPeak.ptr, 0, sizeof(float), stream), "cudaMemsetAsync-psf-global-peak", error)) {
            return false;
        }

        resampleRawPsfKernel<<<kernelGrid, block2d, 0, stream>>>(rawPsf.ptr, rawPsfSize, invScale, maxKernelRadiusPx, psfContext->baseKernel.ptr);
        if (!checkCuda(cudaGetLastError(), "resampleRawPsfKernel-psf-finalize", error) ||
            !normalizeDeviceBufferGpu(psfContext->baseKernel, kernelCount, &psfContext->reductionScalarA, &psfContext->scalarScale, stream, error)) {
            return false;
        }

        const float center = static_cast<float>(kernelSize - 1) * 0.5f;
        if (useSharedAccumulators) {
            accumulateRadialProfileSharedKernel<<<sharedStatsGrid, block2d, radialSharedBytes, stream>>>(
                psfContext->baseKernel.ptr,
                kernelSize,
                radiusMax,
                center,
                psfContext->ringSums.ptr,
                psfContext->ringCounts.ptr);
        } else {
            accumulateRadialProfileKernel<<<kernelGrid, block2d, 0, stream>>>(psfContext->baseKernel.ptr,
                                                                               kernelSize,
                                                                               radiusMax,
                                                                               center,
                                                                               psfContext->ringSums.ptr,
                                                                               psfContext->ringCounts.ptr);
        }
        if (!checkCuda(cudaGetLastError(), "accumulateRadialProfileKernel-psf-finalize", error)) {
            return false;
        }
        expandRadialMeanKernel<<<kernelGrid, block2d, 0, stream>>>(psfContext->ringSums.ptr,
                                                                   psfContext->ringCounts.ptr,
                                                                   kernelSize,
                                                                   radiusMax,
                                                                   center,
                                                                   psfContext->meanKernel.ptr);
        if (!checkCuda(cudaGetLastError(), "expandRadialMeanKernel-psf-finalize", error) ||
            !normalizeDeviceBufferGpu(psfContext->meanKernel, kernelCount, &psfContext->reductionScalarA, &psfContext->scalarScale, stream, error)) {
            return false;
        }

        const float gain = 1.0f + std::max(0.0f, static_cast<float>(params.anisotropyEmphasis)) * 4.0f;
        const int flatBlock = 256;
        const int flatGrid = static_cast<int>((kernelCount + flatBlock - 1) / flatBlock);
        reshapeKernel<<<flatGrid, flatBlock, 0, stream>>>(psfContext->baseKernel.ptr,
                                                          psfContext->meanKernel.ptr,
                                                          kernelCount,
                                                          gain,
                                                          psfContext->shapedKernel.ptr);
        if (!checkCuda(cudaGetLastError(), "reshapeKernel-psf-finalize", error) ||
            !normalizeDeviceBufferGpu(psfContext->shapedKernel, kernelCount, &psfContext->reductionScalarA, &psfContext->scalarScale, stream, error)) {
            return false;
        }

        if (keepCoreStructure) {
            positiveResidualKernelCuda<<<flatGrid, flatBlock, 0, stream>>>(psfContext->shapedKernel.ptr,
                                                                           psfContext->meanKernel.ptr,
                                                                           kernelCount,
                                                                           psfContext->structureKernel.ptr);
            if (!checkCuda(cudaGetLastError(), "positiveResidualKernelCuda-psf-finalize", error) ||
                !normalizeDeviceBufferGpu(psfContext->structureKernel, kernelCount, &psfContext->reductionScalarA, &psfContext->scalarScale, stream, error)) {
                return false;
            }
        }

        if (useSharedAccumulators) {
            accumulateSupportStatsSharedKernel<<<sharedStatsGrid, block2d, supportSharedBytes, stream>>>(
                psfContext->shapedKernel.ptr,
                kernelSize,
                radiusMax,
                center,
                psfContext->ringEnergy.ptr,
                psfContext->ringPeak.ptr,
                psfContext->totalEnergy.ptr,
                psfContext->globalPeak.ptr);
        } else {
            accumulateSupportStatsKernel<<<kernelGrid, block2d, 0, stream>>>(psfContext->shapedKernel.ptr,
                                                                              kernelSize,
                                                                              radiusMax,
                                                                              center,
                                                                              psfContext->ringEnergy.ptr,
                                                                              psfContext->ringPeak.ptr,
                                                                              psfContext->totalEnergy.ptr,
                                                                              psfContext->globalPeak.ptr);
        }
        if (!checkCuda(cudaGetLastError(), "accumulateSupportStatsKernel-psf-finalize", error)) {
            return false;
        }

        KernelStatsHost stats;
        stats.ringEnergy.assign(static_cast<std::size_t>(radiusMax + 1), 0.0f);
        stats.ringPeak.assign(static_cast<std::size_t>(radiusMax + 1), 0.0f);
        float totalEnergy = 0.0f;
        float globalPeak = 0.0f;
        if (!checkCuda(cudaMemcpyAsync(stats.ringEnergy.data(),
                                       psfContext->ringEnergy.ptr,
                                       static_cast<std::size_t>(radiusMax + 1) * sizeof(float),
                                       cudaMemcpyDeviceToHost,
                                       stream),
                       "cudaMemcpyAsync-psf-ring-energy-readback",
                       error) ||
            !checkCuda(cudaMemcpyAsync(stats.ringPeak.data(),
                                       psfContext->ringPeak.ptr,
                                       static_cast<std::size_t>(radiusMax + 1) * sizeof(float),
                                       cudaMemcpyDeviceToHost,
                                       stream),
                       "cudaMemcpyAsync-psf-ring-peak-readback",
                       error) ||
            !checkCuda(cudaMemcpyAsync(&totalEnergy, psfContext->totalEnergy.ptr, sizeof(float), cudaMemcpyDeviceToHost, stream),
                       "cudaMemcpyAsync-psf-total-energy-readback",
                       error) ||
            !checkCuda(cudaMemcpyAsync(&globalPeak, psfContext->globalPeak.ptr, sizeof(float), cudaMemcpyDeviceToHost, stream),
                       "cudaMemcpyAsync-psf-global-peak-readback",
                       error) ||
            !checkCuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize-psf-support-readback", error)) {
            return false;
        }
        if (LensDiffTimingEnabled()) {
            LogLensDiffTimingStage(
                "cuda-psf-wavelength-finalize",
                std::chrono::duration_cast<std::chrono::duration<double, std::milli>>(
                    std::chrono::steady_clock::now() - finalizeStart)
                    .count(),
                "nm=" + std::to_string(static_cast<int>(std::lround(wavelength))));
        }

        const auto readbackStart = std::chrono::steady_clock::now();
        const int effectiveRadius = paddedAdaptiveSupportRadiusHost(
            estimateAdaptiveSupportRadiusFromStats(stats, maxKernelRadiusPx, totalEnergy, globalPeak),
            maxKernelRadiusPx);
        if (LensDiffTimingEnabled()) {
            LogLensDiffTimingStage(
                "cuda-psf-support-radius-readback",
                std::chrono::duration_cast<std::chrono::duration<double, std::milli>>(
                    std::chrono::steady_clock::now() - readbackStart)
                    .count(),
                "nm=" + std::to_string(static_cast<int>(std::lround(wavelength))) +
                    ",radius=" + std::to_string(effectiveRadius));
        }

        const int croppedSize = effectiveRadius * 2 + 1;
        const std::size_t croppedCount = static_cast<std::size_t>(croppedSize) * croppedSize;
        const bool cropIsIdentity = croppedSize == kernelSize;
        const auto cropStart = std::chrono::steady_clock::now();
        dim3 cropGrid((croppedSize + block2d.x - 1) / block2d.x, (croppedSize + block2d.y - 1) / block2d.y);
        LensDiffPsfBin bin {};
        bin.wavelengthNm = wavelength;
        if (keepCoreStructure) {
            DeviceBuffer<float>* corePtr = &psfContext->meanKernel;
            DeviceBuffer<float>* fullPtr = &psfContext->shapedKernel;
            DeviceBuffer<float>* structurePtr = &psfContext->structureKernel;
            if (!cropIsIdentity) {
                if (!psfContext->cropCore.allocate(croppedCount) ||
                    !psfContext->cropFull.allocate(croppedCount) ||
                    !psfContext->cropStructure.allocate(croppedCount)) {
                    if (error) *error = "cuda-alloc-psf-crop";
                    return false;
                }
                corePtr = &psfContext->cropCore;
                fullPtr = &psfContext->cropFull;
                structurePtr = &psfContext->cropStructure;
                cropKernelToRadiusCuda<<<cropGrid, block2d, 0, stream>>>(psfContext->meanKernel.ptr,
                                                                         kernelSize,
                                                                         effectiveRadius,
                                                                         croppedSize,
                                                                         corePtr->ptr);
                cropKernelToRadiusCuda<<<cropGrid, block2d, 0, stream>>>(psfContext->shapedKernel.ptr,
                                                                         kernelSize,
                                                                         effectiveRadius,
                                                                         croppedSize,
                                                                         fullPtr->ptr);
                cropKernelToRadiusCuda<<<cropGrid, block2d, 0, stream>>>(psfContext->structureKernel.ptr,
                                                                         kernelSize,
                                                                         effectiveRadius,
                                                                         croppedSize,
                                                                         structurePtr->ptr);
                if (!checkCuda(cudaGetLastError(), "cropKernelToRadiusCuda-psf-finalize", error)) {
                    return false;
                }
            }
            applySupportBoundaryTaperCuda<<<cropGrid, block2d, 0, stream>>>(corePtr->ptr, croppedSize, effectiveRadius);
            applySupportBoundaryTaperCuda<<<cropGrid, block2d, 0, stream>>>(fullPtr->ptr, croppedSize, effectiveRadius);
            applySupportBoundaryTaperCuda<<<cropGrid, block2d, 0, stream>>>(structurePtr->ptr, croppedSize, effectiveRadius);
            if (!checkCuda(cudaGetLastError(), "applySupportBoundaryTaperCuda-psf-finalize", error) ||
                !normalize3DeviceBuffersGpu(*corePtr, *fullPtr, *structurePtr, croppedCount,
                                            &psfContext->tripleSums, &psfContext->tripleScales,
                                            stream, error)) {
                return false;
            }
            bin.core.size = croppedSize;
            bin.full.size = croppedSize;
            bin.structure.size = croppedSize;
            const std::size_t readbackBytes = croppedCount * sizeof(float);
            if (!psfContext->pinnedCore.allocate(croppedCount) ||
                !psfContext->pinnedFull.allocate(croppedCount) ||
                !psfContext->pinnedStructure.allocate(croppedCount)) {
                if (error) *error = "cuda-pinned-psf-crop";
                return false;
            }
            if (!checkCuda(cudaMemcpyAsync(psfContext->pinnedCore.ptr,
                                           corePtr->ptr,
                                           readbackBytes,
                                           cudaMemcpyDeviceToHost,
                                           stream),
                           "cudaMemcpyAsync-crop-core-readback", error) ||
                !checkCuda(cudaMemcpyAsync(psfContext->pinnedFull.ptr,
                                           fullPtr->ptr,
                                           readbackBytes,
                                           cudaMemcpyDeviceToHost,
                                           stream),
                           "cudaMemcpyAsync-crop-full-readback", error) ||
                !checkCuda(cudaMemcpyAsync(psfContext->pinnedStructure.ptr,
                                           structurePtr->ptr,
                                           readbackBytes,
                                           cudaMemcpyDeviceToHost,
                                           stream),
                           "cudaMemcpyAsync-crop-structure-readback", error) ||
                !checkCuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize-psf-crop-readback", error)) {
                return false;
            }
            bin.core.values.resize(croppedCount);
            bin.full.values.resize(croppedCount);
            bin.structure.values.resize(croppedCount);
            std::memcpy(bin.core.values.data(), psfContext->pinnedCore.ptr, readbackBytes);
            std::memcpy(bin.full.values.data(), psfContext->pinnedFull.ptr, readbackBytes);
            std::memcpy(bin.structure.values.data(), psfContext->pinnedStructure.ptr, readbackBytes);
        } else {
            // Physical look only consumes bin.full; skip the core/structure
            // crop, taper, normalization and 4 MiB of host readback per
            // wavelength. CPU/Metal/OpenCL treat the cache as invalid via
            // the trimmedCoreStructure flag if they are selected later.
            DeviceBuffer<float>* fullPtr = &psfContext->shapedKernel;
            if (!cropIsIdentity) {
                if (!psfContext->cropFull.allocate(croppedCount)) {
                    if (error) *error = "cuda-alloc-psf-crop-full";
                    return false;
                }
                fullPtr = &psfContext->cropFull;
                cropKernelToRadiusCuda<<<cropGrid, block2d, 0, stream>>>(psfContext->shapedKernel.ptr,
                                                                         kernelSize,
                                                                         effectiveRadius,
                                                                         croppedSize,
                                                                         fullPtr->ptr);
                if (!checkCuda(cudaGetLastError(), "cropKernelToRadiusCuda-psf-finalize", error)) {
                    return false;
                }
            }
            applySupportBoundaryTaperCuda<<<cropGrid, block2d, 0, stream>>>(fullPtr->ptr, croppedSize, effectiveRadius);
            if (!checkCuda(cudaGetLastError(), "applySupportBoundaryTaperCuda-psf-finalize", error) ||
                !normalizeDeviceBufferGpu(*fullPtr, croppedCount, &psfContext->reductionScalarA, &psfContext->scalarScale, stream, error)) {
                return false;
            }
            bin.full.size = croppedSize;
            const std::size_t readbackBytes = croppedCount * sizeof(float);
            if (!psfContext->pinnedFull.allocate(croppedCount)) {
                if (error) *error = "cuda-pinned-psf-crop-full";
                return false;
            }
            if (!checkCuda(cudaMemcpyAsync(psfContext->pinnedFull.ptr,
                                           fullPtr->ptr,
                                           readbackBytes,
                                           cudaMemcpyDeviceToHost,
                                           stream),
                           "cudaMemcpyAsync-crop-full-readback", error) ||
                !checkCuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize-psf-crop-readback", error)) {
                return false;
            }
            bin.full.values.resize(croppedCount);
            std::memcpy(bin.full.values.data(), psfContext->pinnedFull.ptr, readbackBytes);
        }
        if (LensDiffTimingEnabled()) {
            LogLensDiffTimingStage(
                "cuda-psf-crop-normalize",
                std::chrono::duration_cast<std::chrono::duration<double, std::milli>>(
                    std::chrono::steady_clock::now() - cropStart)
                    .count(),
                "nm=" + std::to_string(static_cast<int>(std::lround(wavelength))) +
                    ",cropped=" + std::to_string(croppedSize));
        }

        cache->supportRadiusPx = std::max(cache->supportRadiusPx, effectiveRadius);
        cache->bins.push_back(std::move(bin));
        if (LensDiffTimingEnabled()) {
            LogLensDiffTimingStage(
                "cuda-psf-wavelength-total",
                std::chrono::duration_cast<std::chrono::duration<double, std::milli>>(
                    std::chrono::steady_clock::now() - wavelengthStart)
                    .count(),
                "nm=" + std::to_string(static_cast<int>(std::lround(wavelength))));
        }
    }
    return true;
}

struct CudaPsfFinalizeJob {
    LensDiffParams params;
    LensDiffPsfBankKey key;
    std::vector<float> pupil;
    std::vector<float> phaseWaves;
    int pupilSize = 0;
    const float* rawPsfData = nullptr;
    const DeviceBuffer<float>* rawPsfBuffer = nullptr;
    int rawPsfSize = 0;
    std::vector<float> wavelengths;
    float scaleBase = 1.0f;
    float kernelRadiusScale = 1.0f;
    LensDiffPsfBankCache* cache = nullptr;
};

int estimateAdaptiveSupportRadiusRawCuda(const float* ringEnergy,
                                         const float* ringPeak,
                                         int radiusMax,
                                         int maxRadius,
                                         float totalEnergy,
                                         float globalPeak) {
    const int limit = std::min(maxRadius, radiusMax);
    if (limit < 0 || totalEnergy <= 1e-6f || globalPeak <= 1e-6f) {
        return std::max(4, maxRadius);
    }
    static const bool debugSupport = std::getenv("LENSDIFF_DEBUG_SUPPORT") != nullptr;
    std::vector<float> outsidePeak(static_cast<std::size_t>(limit + 2), 0.0f);
    for (int r = limit; r >= 0; --r) {
        outsidePeak[static_cast<std::size_t>(r)] = std::max(
            ringPeak[static_cast<std::size_t>(r)],
            outsidePeak[static_cast<std::size_t>(r + 1)]);
    }
    float cumulativeEnergy = 0.0f;
    for (int r = 0; r <= limit; ++r) {
        cumulativeEnergy += ringEnergy[static_cast<std::size_t>(r)];
        const float captured = cumulativeEnergy / totalEnergy;
        const float remainingPeak = outsidePeak[static_cast<std::size_t>(std::min(limit + 1, r + 1))];
        if (debugSupport && (r % 20 == 0 || r == limit)) {
            std::fprintf(stderr, "DBG support r=%d captured=%.6f remainingPeak/peak=%.5f\n",
                         r, captured, globalPeak > 0.0f ? remainingPeak / globalPeak : 0.0f);
        }
        if (captured >= 0.9999f && remainingPeak <= globalPeak * 2e-4f) {
            return std::max(4, r + 1);
        }
    }
    return std::max(4, limit);
}

PinnedHostBuffer& cudaPsfStatsPinnedScratch() {
    static thread_local PinnedHostBuffer buffer;
    return buffer;
}

PinnedHostBuffer& cudaPsfCropPinnedScratch() {
    static thread_local PinnedHostBuffer buffer;
    return buffer;
}

PinnedHostBuffer& cudaPsfHashPinnedScratch() {
    static thread_local PinnedHostBuffer buffer;
    return buffer;
}

bool cudaPsfDebugNeedsHostBins(LensDiffDebugView view) {
    return view == LensDiffDebugView::Psf ||
           view == LensDiffDebugView::Otf ||
           view == LensDiffDebugView::FieldPsf ||
           view == LensDiffDebugView::ChromaticSplit;
}

bool cudaLazyHostBinsEnabled() {
    const char* value = std::getenv("LENSDIFF_CUDA_LAZY_HOST_BINS");
    if (value == nullptr || *value == '\0') {
        return true;
    }
    const std::string text(value);
    return text != "0" && text != "false" && text != "FALSE" && text != "off" && text != "OFF";
}

bool finalizePsfBanksBatchedCuda(std::vector<CudaPsfFinalizeJob>& jobs,
                                 cudaStream_t stream,
                                 std::string* error) {
    if (jobs.empty()) {
        return true;
    }

    auto runLegacyFallback = [&]() -> bool {
        for (CudaPsfFinalizeJob& job : jobs) {
            if (job.cache == nullptr || job.rawPsfData == nullptr) {
                if (error) *error = "cuda-psf-batched-fallback-missing-buffer";
                return false;
            }
            DeviceBuffer<float> rawCopy;
            const DeviceBuffer<float>* rawBuffer = job.rawPsfBuffer;
            if (rawBuffer == nullptr) {
                const std::size_t rawCount =
                    static_cast<std::size_t>(job.rawPsfSize) * static_cast<std::size_t>(job.rawPsfSize);
                if (!rawCopy.allocate(rawCount) ||
                    !checkCuda(cudaMemcpyAsync(rawCopy.ptr,
                                               job.rawPsfData,
                                               rawCount * sizeof(float),
                                               cudaMemcpyDeviceToDevice,
                                               stream),
                               "cudaMemcpyAsync-psf-fallback-raw-copy", error)) {
                    return false;
                }
                rawBuffer = &rawCopy;
            }
            if (!finalizePsfBankLegacyOnCuda(job.params,
                                             job.key,
                                             job.pupil,
                                             job.phaseWaves,
                                             job.pupilSize,
                                             *rawBuffer,
                                             job.rawPsfSize,
                                             job.wavelengths,
                                             job.scaleBase,
                                             job.kernelRadiusScale,
                                             stream,
                                             job.cache,
                                             nullptr,
                                             error)) {
                return false;
            }
        }
        return true;
    };

    if (cudaDebugEnvEnabled("LENSDIFF_PSF_LEGACY_ACCUM") ||
        cudaDebugEnvEnabled("LENSDIFF_CUDA_LEGACY_PSF_FINALIZE")) {
        return runLegacyFallback();
    }

    const LensDiffParams& baseParams = jobs.front().params;
    const int binCount = static_cast<int>(jobs.front().wavelengths.size());
    const int maxKernelRadiusPx = std::max(4, ResolveLensDiffMaxKernelRadiusPx(baseParams));
    const int kernelSize = maxKernelRadiusPx * 2 + 1;
    const int radiusMax = kernelSize / 2;
    const std::size_t kernelCount = static_cast<std::size_t>(kernelSize) * kernelSize;
    const bool keepCoreStructure =
        cudaPsfNeedsCoreStructure(baseParams) || cudaDebugEnvEnabled("LENSDIFF_PSF_FULL_BINS");
    const float gain = 1.0f + std::max(0.0f, static_cast<float>(baseParams.anisotropyEmphasis)) * 4.0f;
    const int rawPsfSize0 = jobs.front().rawPsfSize;
    if (binCount <= 0 || radiusMax + 1 > 4096) {
        return runLegacyFallback();
    }
    for (const CudaPsfFinalizeJob& job : jobs) {
        if (job.cache == nullptr || job.rawPsfData == nullptr || job.rawPsfBuffer == nullptr ||
            static_cast<int>(job.wavelengths.size()) != binCount ||
            job.rawPsfSize != rawPsfSize0 || job.rawPsfSize <= 0) {
            return runLegacyFallback();
        }
        if (std::max(4, ResolveLensDiffMaxKernelRadiusPx(job.params)) != maxKernelRadiusPx) {
            return runLegacyFallback();
        }
        const bool jobKeepCore =
            cudaPsfNeedsCoreStructure(job.params) || cudaDebugEnvEnabled("LENSDIFF_PSF_FULL_BINS");
        const float jobGain = 1.0f + std::max(0.0f, static_cast<float>(job.params.anisotropyEmphasis)) * 4.0f;
        if (jobKeepCore != keepCoreStructure || jobGain != gain) {
            return runLegacyFallback();
        }
    }

    const int entryCount = static_cast<int>(jobs.size()) * binCount;
    const std::size_t totalKernelCount = static_cast<std::size_t>(entryCount) * kernelCount;
    const int ringBins = radiusMax + 1;
    const std::size_t totalRingCount = static_cast<std::size_t>(entryCount) * ringBins;

    // Raw-PSF pointer table and per-entry inverse resample scale.
    std::vector<const float*> rawPtrsHost(static_cast<std::size_t>(entryCount), nullptr);
    std::vector<float> invScalesHost(static_cast<std::size_t>(entryCount), 1.0f);
    std::vector<int> jobForEntry(static_cast<std::size_t>(entryCount), 0);
    std::vector<int> binForEntry(static_cast<std::size_t>(entryCount), 0);
    for (int jobIndex = 0; jobIndex < static_cast<int>(jobs.size()); ++jobIndex) {
        const CudaPsfFinalizeJob& job = jobs[static_cast<std::size_t>(jobIndex)];
        for (int binIndex = 0; binIndex < binCount; ++binIndex) {
            const int entry = jobIndex * binCount + binIndex;
            const float wavelength = job.wavelengths[static_cast<std::size_t>(binIndex)];
            const float scaleFactor = job.scaleBase * (wavelength / 550.0f) * job.kernelRadiusScale;
            rawPtrsHost[static_cast<std::size_t>(entry)] = job.rawPsfData;
            invScalesHost[static_cast<std::size_t>(entry)] = 1.0f / std::max(scaleFactor, 0.05f);
            jobForEntry[static_cast<std::size_t>(entry)] = jobIndex;
            binForEntry[static_cast<std::size_t>(entry)] = binIndex;
        }
    }

    DeviceBuffer<const float*> rawPsfPtrs;
    DeviceBuffer<float> invScales;
    DeviceBuffer<float> baseKernels;
    DeviceBuffer<float> meanKernels;
    DeviceBuffer<float> shapedKernels;
    DeviceBuffer<float> structureKernels;
    DeviceBuffer<float> ringSums;
    DeviceBuffer<int> ringCounts;
    DeviceBuffer<float> ringEnergy;
    DeviceBuffer<float> ringPeak;
    DeviceBuffer<float> totalEnergy;
    DeviceBuffer<float> globalPeak;
    DeviceBuffer<float> normSums;
    const bool allocated =
        rawPsfPtrs.allocate(static_cast<std::size_t>(entryCount)) &&
        invScales.allocate(static_cast<std::size_t>(entryCount)) &&
        baseKernels.allocate(totalKernelCount) &&
        meanKernels.allocate(totalKernelCount) &&
        shapedKernels.allocate(totalKernelCount) &&
        (!keepCoreStructure || structureKernels.allocate(totalKernelCount)) &&
        ringSums.allocate(totalRingCount) &&
        ringCounts.allocate(totalRingCount) &&
        ringEnergy.allocate(totalRingCount) &&
        ringPeak.allocate(totalRingCount) &&
        totalEnergy.allocate(static_cast<std::size_t>(entryCount)) &&
        globalPeak.allocate(static_cast<std::size_t>(entryCount)) &&
        normSums.allocate(static_cast<std::size_t>(entryCount) * (keepCoreStructure ? 3U : 1U));
    if (!allocated) {
        return runLegacyFallback();
    }

    if (!checkCuda(cudaMemcpyAsync(rawPsfPtrs.ptr,
                                   rawPtrsHost.data(),
                                   rawPtrsHost.size() * sizeof(const float*),
                                   cudaMemcpyHostToDevice,
                                   stream),
                   "cudaMemcpyAsync-psf-raw-ptr-table", error) ||
        !checkCuda(cudaMemcpyAsync(invScales.ptr,
                                   invScalesHost.data(),
                                   invScalesHost.size() * sizeof(float),
                                   cudaMemcpyHostToDevice,
                                   stream),
                   "cudaMemcpyAsync-psf-inv-scales", error) ||
        !checkCuda(cudaMemsetAsync(ringSums.ptr, 0, totalRingCount * sizeof(float), stream),
                   "cudaMemsetAsync-psf-ring-sums-batched", error) ||
        !checkCuda(cudaMemsetAsync(ringCounts.ptr, 0, totalRingCount * sizeof(int), stream),
                   "cudaMemsetAsync-psf-ring-counts-batched", error) ||
        !checkCuda(cudaMemsetAsync(ringEnergy.ptr, 0, totalRingCount * sizeof(float), stream),
                   "cudaMemsetAsync-psf-ring-energy-batched", error) ||
        !checkCuda(cudaMemsetAsync(ringPeak.ptr, 0, totalRingCount * sizeof(float), stream),
                   "cudaMemsetAsync-psf-ring-peak-batched", error) ||
        !checkCuda(cudaMemsetAsync(totalEnergy.ptr, 0, static_cast<std::size_t>(entryCount) * sizeof(float), stream),
                   "cudaMemsetAsync-psf-total-energy-batched", error) ||
        !checkCuda(cudaMemsetAsync(globalPeak.ptr, 0, static_cast<std::size_t>(entryCount) * sizeof(float), stream),
                   "cudaMemsetAsync-psf-global-peak-batched", error)) {
        return false;
    }

    dim3 block2d(16, 16);
    dim3 kernelGrid((kernelSize + block2d.x - 1) / block2d.x,
                    (kernelSize + block2d.y - 1) / block2d.y,
                    static_cast<unsigned int>(entryCount));
    const int flatBlock = 256;
    const int flatGrid = static_cast<int>((totalKernelCount + flatBlock - 1) / flatBlock);
    const int normGrid = static_cast<int>((kernelCount + flatBlock - 1) / flatBlock);
    const int sharedGridDim = std::min(16, std::max(1, (kernelSize + 15) / 16));
    dim3 sharedStatsGrid(static_cast<unsigned int>(sharedGridDim),
                         static_cast<unsigned int>(sharedGridDim),
                         static_cast<unsigned int>(entryCount));
    const std::size_t radialSharedBytes =
        static_cast<std::size_t>(ringBins) * (sizeof(float) + sizeof(int));
    const std::size_t supportSharedBytes =
        static_cast<std::size_t>(ringBins) * sizeof(float) * 2U + sizeof(float) * 2U;
    const float center = static_cast<float>(kernelSize - 1) * 0.5f;

    // Stage 1: resample + shape + support stats for every entry in one series
    // of grid-z launches (instead of per-bin launches with host syncs).
    const auto finalizeStart = std::chrono::steady_clock::now();
    resampleRawPsfBatchedKernel<<<kernelGrid, block2d, 0, stream>>>(
        rawPsfPtrs.ptr, rawPsfSize0, invScales.ptr, maxKernelRadiusPx, baseKernels.ptr);
    if (!checkCuda(cudaGetLastError(), "resampleRawPsfBatchedKernel", error) ||
        !checkCuda(cudaMemsetAsync(normSums.ptr, 0, static_cast<std::size_t>(entryCount) * sizeof(float), stream),
                   "cudaMemsetAsync-psf-norm-base", error)) {
        return false;
    }
    reduceEntryScalarSumKernel<<<dim3(static_cast<unsigned int>(normGrid), 1, static_cast<unsigned int>(entryCount)),
                                 flatBlock, 0, stream>>>(baseKernels.ptr, kernelCount, normSums.ptr);
    if (!checkCuda(cudaGetLastError(), "reduceEntryScalarSumKernel-psf-base", error)) {
        return false;
    }
    scaleBuffersByEntrySumKernel<<<static_cast<unsigned int>(flatGrid), flatBlock, 0, stream>>>(
        baseKernels.ptr, kernelCount, entryCount, normSums.ptr, 1e-6f);
    if (!checkCuda(cudaGetLastError(), "scaleBuffersByEntrySumKernel-psf-base", error)) {
        return false;
    }

    accumulateRadialProfileSharedBatchedKernel<<<sharedStatsGrid, block2d, radialSharedBytes, stream>>>(
        baseKernels.ptr, kernelSize, radiusMax, center, ringSums.ptr, ringCounts.ptr);
    if (!checkCuda(cudaGetLastError(), "accumulateRadialProfileSharedBatchedKernel", error)) {
        return false;
    }
    expandRadialMeanBatchedKernel<<<kernelGrid, block2d, 0, stream>>>(
        ringSums.ptr, ringCounts.ptr, kernelSize, radiusMax, center, meanKernels.ptr);
    if (!checkCuda(cudaGetLastError(), "expandRadialMeanBatchedKernel", error) ||
        !checkCuda(cudaMemsetAsync(normSums.ptr, 0, static_cast<std::size_t>(entryCount) * sizeof(float), stream),
                   "cudaMemsetAsync-psf-norm-mean", error)) {
        return false;
    }
    reduceEntryScalarSumKernel<<<dim3(static_cast<unsigned int>(normGrid), 1, static_cast<unsigned int>(entryCount)),
                                 flatBlock, 0, stream>>>(meanKernels.ptr, kernelCount, normSums.ptr);
    if (!checkCuda(cudaGetLastError(), "reduceEntryScalarSumKernel-psf-mean", error)) {
        return false;
    }
    scaleBuffersByEntrySumKernel<<<static_cast<unsigned int>(flatGrid), flatBlock, 0, stream>>>(
        meanKernels.ptr, kernelCount, entryCount, normSums.ptr, 1e-6f);
    if (!checkCuda(cudaGetLastError(), "scaleBuffersByEntrySumKernel-psf-mean", error)) {
        return false;
    }

    reshapeKernelBatched<<<static_cast<unsigned int>(flatGrid), flatBlock, 0, stream>>>(
        baseKernels.ptr, meanKernels.ptr, kernelCount, entryCount, gain, shapedKernels.ptr);
    if (!checkCuda(cudaGetLastError(), "reshapeKernelBatched-psf", error) ||
        !checkCuda(cudaMemsetAsync(normSums.ptr, 0, static_cast<std::size_t>(entryCount) * sizeof(float), stream),
                   "cudaMemsetAsync-psf-norm-shaped", error)) {
        return false;
    }
    reduceEntryScalarSumKernel<<<dim3(static_cast<unsigned int>(normGrid), 1, static_cast<unsigned int>(entryCount)),
                                 flatBlock, 0, stream>>>(shapedKernels.ptr, kernelCount, normSums.ptr);
    if (!checkCuda(cudaGetLastError(), "reduceEntryScalarSumKernel-psf-shaped", error)) {
        return false;
    }
    scaleBuffersByEntrySumKernel<<<static_cast<unsigned int>(flatGrid), flatBlock, 0, stream>>>(
        shapedKernels.ptr, kernelCount, entryCount, normSums.ptr, 1e-6f);
    if (!checkCuda(cudaGetLastError(), "scaleBuffersByEntrySumKernel-psf-shaped", error)) {
        return false;
    }

    if (keepCoreStructure) {
        positiveResidualKernelBatched<<<static_cast<unsigned int>(flatGrid), flatBlock, 0, stream>>>(
            shapedKernels.ptr, meanKernels.ptr, kernelCount, entryCount, structureKernels.ptr);
        if (!checkCuda(cudaGetLastError(), "positiveResidualKernelBatched-psf", error) ||
            !checkCuda(cudaMemsetAsync(normSums.ptr, 0, static_cast<std::size_t>(entryCount) * sizeof(float), stream),
                       "cudaMemsetAsync-psf-norm-structure", error)) {
            return false;
        }
        reduceEntryScalarSumKernel<<<dim3(static_cast<unsigned int>(normGrid), 1, static_cast<unsigned int>(entryCount)),
                                     flatBlock, 0, stream>>>(structureKernels.ptr, kernelCount, normSums.ptr);
        if (!checkCuda(cudaGetLastError(), "reduceEntryScalarSumKernel-psf-structure", error)) {
            return false;
        }
        scaleBuffersByEntrySumKernel<<<static_cast<unsigned int>(flatGrid), flatBlock, 0, stream>>>(
            structureKernels.ptr, kernelCount, entryCount, normSums.ptr, 1e-6f);
        if (!checkCuda(cudaGetLastError(), "scaleBuffersByEntrySumKernel-psf-structure", error)) {
            return false;
        }
    }

    accumulateSupportStatsSharedBatchedKernel<<<sharedStatsGrid, block2d, supportSharedBytes, stream>>>(
        shapedKernels.ptr, kernelSize, radiusMax, center,
        ringEnergy.ptr, ringPeak.ptr, totalEnergy.ptr, globalPeak.ptr);
    if (!checkCuda(cudaGetLastError(), "accumulateSupportStatsSharedBatchedKernel", error)) {
        return false;
    }

    const std::size_t statRingFloats = totalRingCount;
    const std::size_t statTotalFloats = statRingFloats * 2U + static_cast<std::size_t>(entryCount) * 2U;
    PinnedHostBuffer& statsPinned = cudaPsfStatsPinnedScratch();
    if (!statsPinned.allocate(statTotalFloats)) {
        if (error) *error = "cuda-pinned-psf-stats-batched";
        return false;
    }
    if (!checkCuda(cudaMemcpyAsync(statsPinned.ptr,
                                   ringEnergy.ptr,
                                   statRingFloats * sizeof(float),
                                   cudaMemcpyDeviceToHost,
                                   stream),
                   "cudaMemcpyAsync-psf-batched-ring-energy", error) ||
        !checkCuda(cudaMemcpyAsync(statsPinned.ptr + statRingFloats,
                                   ringPeak.ptr,
                                   statRingFloats * sizeof(float),
                                   cudaMemcpyDeviceToHost,
                                   stream),
                   "cudaMemcpyAsync-psf-batched-ring-peak", error) ||
        !checkCuda(cudaMemcpyAsync(statsPinned.ptr + statRingFloats * 2U,
                                   totalEnergy.ptr,
                                   static_cast<std::size_t>(entryCount) * sizeof(float),
                                   cudaMemcpyDeviceToHost,
                                   stream),
                   "cudaMemcpyAsync-psf-batched-total-energy", error) ||
        !checkCuda(cudaMemcpyAsync(statsPinned.ptr + statRingFloats * 2U + static_cast<std::size_t>(entryCount),
                                   globalPeak.ptr,
                                   static_cast<std::size_t>(entryCount) * sizeof(float),
                                   cudaMemcpyDeviceToHost,
                                   stream),
                   "cudaMemcpyAsync-psf-batched-global-peak", error) ||
        !checkCuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize-psf-batched-support", error)) {
        return false;
    }
    if (LensDiffTimingEnabled()) {
        LogLensDiffTimingStage(
            "cuda-psf-batched-stage1",
            std::chrono::duration_cast<std::chrono::duration<double, std::milli>>(
                std::chrono::steady_clock::now() - finalizeStart)
                .count(),
            "entries=" + std::to_string(entryCount) + ",kernelSize=" + std::to_string(kernelSize));
    }

    const float* hostRingEnergy = statsPinned.ptr;
    const float* hostRingPeak = statsPinned.ptr + statRingFloats;
    const float* hostTotalEnergy = statsPinned.ptr + statRingFloats * 2U;
    const float* hostGlobalPeak = hostTotalEnergy + entryCount;

    std::vector<int> effectiveRadii(static_cast<std::size_t>(entryCount), 4);
    bool allSameRadius = true;
    int firstRadius = -1;
    int totalCroppedCount = 0;
    for (int entry = 0; entry < entryCount; ++entry) {
        const std::size_t ringOffset = static_cast<std::size_t>(entry) * ringBins;
        const int estimated = estimateAdaptiveSupportRadiusRawCuda(
            hostRingEnergy + ringOffset,
            hostRingPeak + ringOffset,
            radiusMax,
            maxKernelRadiusPx,
            hostTotalEnergy[entry],
            hostGlobalPeak[entry]);
        const int effective = paddedAdaptiveSupportRadiusHost(estimated, maxKernelRadiusPx);
        effectiveRadii[static_cast<std::size_t>(entry)] = effective;
        if (firstRadius < 0) {
            firstRadius = effective;
        } else if (effective != firstRadius) {
            allSameRadius = false;
        }
        const int croppedSize = effective * 2 + 1;
        totalCroppedCount += croppedSize * croppedSize;
    }

    bool deferHostBins = allSameRadius && cudaLazyHostBinsEnabled();
    if (deferHostBins) {
        if (cudaPsfDebugNeedsHostBins(baseParams.debugView)) {
            deferHostBins = false;
        }
        for (const CudaPsfFinalizeJob& job : jobs) {
            if (cudaPsfDebugNeedsHostBins(job.params.debugView)) {
                deferHostBins = false;
                break;
            }
        }
    }

    // Initialize cache output structures up front so the crop stage can fill
    // bin vectors directly from the pinned readback buffer.
    for (int jobIndex = 0; jobIndex < static_cast<int>(jobs.size()); ++jobIndex) {
        CudaPsfFinalizeJob& job = jobs[static_cast<std::size_t>(jobIndex)];
        LensDiffPsfBankCache* cache = job.cache;
        *cache = {};
        cache->valid = true;
        cache->key = job.key;
        cache->supportRadiusPx = 4;
        cache->pupilDisplay = job.pupil;
        cache->pupilDisplaySize = job.pupil.empty() ? 0 : job.pupilSize;
        cache->phaseDisplay = job.phaseWaves;
        cache->phaseDisplaySize = job.phaseWaves.empty() ? 0 : job.pupilSize;
        cache->trimmedCoreStructure = !keepCoreStructure;
        cache->bins.clear();
        cache->bins.resize(static_cast<std::size_t>(binCount));
        for (int binIndex = 0; binIndex < binCount; ++binIndex) {
            const int entry = jobIndex * binCount + binIndex;
            const int effective = effectiveRadii[static_cast<std::size_t>(entry)];
            const int croppedSize = effective * 2 + 1;
            const std::size_t croppedCount = static_cast<std::size_t>(croppedSize) * croppedSize;
            cache->supportRadiusPx = std::max(cache->supportRadiusPx, effective);
            LensDiffPsfBin& bin = cache->bins[static_cast<std::size_t>(binIndex)];
            bin.wavelengthNm = job.wavelengths[static_cast<std::size_t>(binIndex)];
            bin.full.size = croppedSize;
            if (!deferHostBins) {
                bin.full.values.resize(croppedCount);
            }
            if (keepCoreStructure) {
                bin.core.size = croppedSize;
                bin.structure.size = croppedSize;
                if (!deferHostBins) {
                    bin.core.values.resize(croppedCount);
                    bin.structure.values.resize(croppedCount);
                }
            }
        }
    }

    PinnedHostBuffer& cropPinned = cudaPsfCropPinnedScratch();
    const auto cropStart = std::chrono::steady_clock::now();
    if (allSameRadius) {
        const int croppedSize = firstRadius * 2 + 1;
        const std::size_t croppedCount = static_cast<std::size_t>(croppedSize) * croppedSize;
        const int chunkEntries = 8;
        DeviceBuffer<float> cropCore;
        DeviceBuffer<float> cropFull;
        DeviceBuffer<float> cropStructure;
        DeviceBuffer<float> cropSums;
        const std::size_t chunkCount = static_cast<std::size_t>(std::min(chunkEntries, entryCount));
        if (!cropFull.allocate(chunkCount * croppedCount) ||
            (keepCoreStructure &&
             (!cropCore.allocate(chunkCount * croppedCount) ||
              !cropStructure.allocate(chunkCount * croppedCount) ||
              !cropSums.allocate(chunkCount * 3U)))) {
            if (error) *error = "cuda-alloc-psf-batched-crop";
            return false;
        }
        if (!keepCoreStructure && !cropSums.allocate(chunkCount)) {
            if (error) *error = "cuda-alloc-psf-batched-crop-sums";
            return false;
        }
        std::shared_ptr<DeviceBuffer<float>> residentFull;
        std::shared_ptr<DeviceBuffer<float>> residentCore;
        std::shared_ptr<DeviceBuffer<float>> residentStructure;
        if (deferHostBins) {
            residentFull = std::make_shared<DeviceBuffer<float>>();
            if (!residentFull->allocate(static_cast<std::size_t>(entryCount) * croppedCount) ||
                (keepCoreStructure &&
                 (!(residentCore = std::make_shared<DeviceBuffer<float>>())->allocate(
                      static_cast<std::size_t>(entryCount) * croppedCount) ||
                  !(residentStructure = std::make_shared<DeviceBuffer<float>>())->allocate(
                      static_cast<std::size_t>(entryCount) * croppedCount)))) {
                if (error) *error = "cuda-alloc-psf-resident-bins";
                return false;
            }
        }
        const int cropBlock = 16;
        dim3 cropBlock2d(16, 16);
        dim3 cropGrid((croppedSize + cropBlock2d.x - 1) / cropBlock2d.x,
                      (croppedSize + cropBlock2d.y - 1) / cropBlock2d.y);
        const int cropNormGrid = static_cast<int>((croppedCount + flatBlock - 1) / flatBlock);
        for (int start = 0; start < entryCount; start += chunkEntries) {
            const int count = std::min(chunkEntries, entryCount - start);
            dim3 chunkGrid(cropGrid.x, cropGrid.y, static_cast<unsigned int>(count));
            const std::size_t sourceOffset = static_cast<std::size_t>(start) * kernelCount;
            cropKernelToRadiusBatchedKernel<<<chunkGrid, cropBlock2d, 0, stream>>>(
                shapedKernels.ptr + sourceOffset, kernelSize, firstRadius, croppedSize, cropFull.ptr);
            if (keepCoreStructure) {
                cropKernelToRadiusBatchedKernel<<<chunkGrid, cropBlock2d, 0, stream>>>(
                    meanKernels.ptr + sourceOffset, kernelSize, firstRadius, croppedSize, cropCore.ptr);
                cropKernelToRadiusBatchedKernel<<<chunkGrid, cropBlock2d, 0, stream>>>(
                    structureKernels.ptr + sourceOffset, kernelSize, firstRadius, croppedSize, cropStructure.ptr);
            }
            if (!checkCuda(cudaGetLastError(), "cropKernelToRadiusBatchedKernel-psf", error)) {
                return false;
            }
            applySupportBoundaryTaperBatchedKernel<<<chunkGrid, cropBlock2d, 0, stream>>>(
                cropFull.ptr, croppedSize, firstRadius);
            if (keepCoreStructure) {
                applySupportBoundaryTaperBatchedKernel<<<chunkGrid, cropBlock2d, 0, stream>>>(
                    cropCore.ptr, croppedSize, firstRadius);
                applySupportBoundaryTaperBatchedKernel<<<chunkGrid, cropBlock2d, 0, stream>>>(
                    cropStructure.ptr, croppedSize, firstRadius);
            }
            if (!checkCuda(cudaGetLastError(), "applySupportBoundaryTaperBatchedKernel-psf", error)) {
                return false;
            }
            const std::size_t chunkElements = static_cast<std::size_t>(count) * croppedCount;
            const int chunkFlatGrid = static_cast<int>((chunkElements + flatBlock - 1) / flatBlock);
            if (keepCoreStructure) {
                if (!checkCuda(cudaMemsetAsync(cropSums.ptr, 0, static_cast<std::size_t>(count) * 3U * sizeof(float), stream),
                               "cudaMemsetAsync-psf-crop-sums", error)) {
                    return false;
                }
                reduce3ScalarSumBatchedKernel<<<dim3(static_cast<unsigned int>(cropNormGrid), 1,
                                                     static_cast<unsigned int>(count)),
                                                flatBlock, 0, stream>>>(
                    cropCore.ptr, cropFull.ptr, cropStructure.ptr, croppedCount, cropSums.ptr);
                if (!checkCuda(cudaGetLastError(), "reduce3ScalarSumBatchedKernel-psf-crop", error)) {
                    return false;
                }
                scaleBuffers3ByEntrySumsKernel<<<static_cast<unsigned int>(chunkFlatGrid), flatBlock, 0, stream>>>(
                    cropCore.ptr, cropFull.ptr, cropStructure.ptr, croppedCount, count, cropSums.ptr, 1e-6f);
                if (!checkCuda(cudaGetLastError(), "scaleBuffers3ByEntrySumsKernel-psf-crop", error)) {
                    return false;
                }
            } else {
                if (!checkCuda(cudaMemsetAsync(cropSums.ptr, 0, static_cast<std::size_t>(count) * sizeof(float), stream),
                               "cudaMemsetAsync-psf-crop-sums-single", error)) {
                    return false;
                }
                reduceEntryScalarSumKernel<<<dim3(static_cast<unsigned int>(cropNormGrid), 1,
                                                  static_cast<unsigned int>(count)),
                                             flatBlock, 0, stream>>>(
                    cropFull.ptr, croppedCount, cropSums.ptr);
                if (!checkCuda(cudaGetLastError(), "reduceEntryScalarSumKernel-psf-crop", error)) {
                    return false;
                }
                scaleBuffersByEntrySumKernel<<<static_cast<unsigned int>(chunkFlatGrid), flatBlock, 0, stream>>>(
                    cropFull.ptr, croppedCount, count, cropSums.ptr, 1e-6f);
                if (!checkCuda(cudaGetLastError(), "scaleBuffersByEntrySumKernel-psf-crop", error)) {
                    return false;
                }
            }
            if (deferHostBins) {
                const std::size_t destOffset = static_cast<std::size_t>(start) * croppedCount;
                if (!checkCuda(cudaMemcpyAsync(residentFull->ptr + destOffset,
                                               cropFull.ptr,
                                               chunkElements * sizeof(float),
                                               cudaMemcpyDeviceToDevice,
                                               stream),
                               "cudaMemcpyAsync-psf-resident-full", error)) {
                    return false;
                }
                if (keepCoreStructure &&
                    (!checkCuda(cudaMemcpyAsync(residentCore->ptr + destOffset,
                                                cropCore.ptr,
                                                chunkElements * sizeof(float),
                                                cudaMemcpyDeviceToDevice,
                                                stream),
                                "cudaMemcpyAsync-psf-resident-core", error) ||
                     !checkCuda(cudaMemcpyAsync(residentStructure->ptr + destOffset,
                                                cropStructure.ptr,
                                                chunkElements * sizeof(float),
                                                cudaMemcpyDeviceToDevice,
                                                stream),
                                "cudaMemcpyAsync-psf-resident-structure", error))) {
                    return false;
                }
                continue;
            }
            const std::size_t copyFloats = chunkElements * (keepCoreStructure ? 3U : 1U);
            if (!cropPinned.allocate(copyFloats)) {
                if (error) *error = "cuda-pinned-psf-crop-batched";
                return false;
            }
            if (keepCoreStructure) {
                if (!checkCuda(cudaMemcpyAsync(cropPinned.ptr,
                                               cropCore.ptr,
                                               chunkElements * sizeof(float),
                                               cudaMemcpyDeviceToHost,
                                               stream),
                               "cudaMemcpyAsync-psf-batched-crop-core", error) ||
                    !checkCuda(cudaMemcpyAsync(cropPinned.ptr + chunkElements,
                                               cropFull.ptr,
                                               chunkElements * sizeof(float),
                                               cudaMemcpyDeviceToHost,
                                               stream),
                               "cudaMemcpyAsync-psf-batched-crop-full", error) ||
                    !checkCuda(cudaMemcpyAsync(cropPinned.ptr + chunkElements * 2U,
                                               cropStructure.ptr,
                                               chunkElements * sizeof(float),
                                               cudaMemcpyDeviceToHost,
                                               stream),
                               "cudaMemcpyAsync-psf-batched-crop-structure", error)) {
                    return false;
                }
            } else if (!checkCuda(cudaMemcpyAsync(cropPinned.ptr,
                                                  cropFull.ptr,
                                                  chunkElements * sizeof(float),
                                                  cudaMemcpyDeviceToHost,
                                                  stream),
                                "cudaMemcpyAsync-psf-batched-crop-full-only", error)) {
                return false;
            }
            if (!checkCuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize-psf-batched-crop", error)) {
                return false;
            }
            for (int local = 0; local < count; ++local) {
                const int entry = start + local;
                CudaPsfFinalizeJob& job = jobs[static_cast<std::size_t>(jobForEntry[static_cast<std::size_t>(entry)])];
                const int binIndex = binForEntry[static_cast<std::size_t>(entry)];
                LensDiffPsfBin& bin = job.cache->bins[static_cast<std::size_t>(binIndex)];
                const std::size_t localOffset = static_cast<std::size_t>(local) * croppedCount;
                std::memcpy(bin.full.values.data(),
                            cropPinned.ptr + (keepCoreStructure ? (chunkElements + localOffset) : localOffset),
                            croppedCount * sizeof(float));
                if (keepCoreStructure) {
                    std::memcpy(bin.core.values.data(),
                                cropPinned.ptr + localOffset,
                                croppedCount * sizeof(float));
                    std::memcpy(bin.structure.values.data(),
                                cropPinned.ptr + (chunkElements * 2U + localOffset),
                                croppedCount * sizeof(float));
                }
            }
        }
        if (deferHostBins) {
            const int hashCount = entryCount * (keepCoreStructure ? 3 : 1);
            DeviceBuffer<std::uint64_t> hashDevice;
            if (!hashDevice.allocate(static_cast<std::size_t>(hashCount))) {
                if (error) *error = "cuda-alloc-psf-resident-hashes";
                return false;
            }
            const unsigned int hashBlocks = static_cast<unsigned int>((entryCount + 7) / 8);
            sampledKernelValueHashesKernel<<<hashBlocks, 256, 0, stream>>>(
                residentFull->ptr, croppedCount, croppedSize, entryCount, hashDevice.ptr);
            if (keepCoreStructure) {
                sampledKernelValueHashesKernel<<<hashBlocks, 256, 0, stream>>>(
                    residentCore->ptr, croppedCount, croppedSize, entryCount,
                    hashDevice.ptr + entryCount);
                sampledKernelValueHashesKernel<<<hashBlocks, 256, 0, stream>>>(
                    residentStructure->ptr, croppedCount, croppedSize, entryCount,
                    hashDevice.ptr + static_cast<std::size_t>(entryCount) * 2U);
            }
            if (!checkCuda(cudaGetLastError(), "sampledKernelValueHashesKernel-psf", error)) {
                return false;
            }
            PinnedHostBuffer& hashPinned = cudaPsfHashPinnedScratch();
            if (!hashPinned.allocate(static_cast<std::size_t>(hashCount) * 2U)) {
                if (error) *error = "cuda-alloc-psf-resident-hashes-pinned";
                return false;
            }
            if (!checkCuda(cudaMemcpyAsync(hashPinned.ptr,
                                           hashDevice.ptr,
                                           static_cast<std::size_t>(hashCount) * sizeof(std::uint64_t),
                                           cudaMemcpyDeviceToHost,
                                           stream),
                           "cudaMemcpyAsync-psf-resident-hashes", error) ||
                !checkCuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize-psf-resident-hashes", error)) {
                return false;
            }
            const std::uint64_t* hostHashes = reinterpret_cast<const std::uint64_t*>(hashPinned.ptr);
            for (int jobIndex = 0; jobIndex < static_cast<int>(jobs.size()); ++jobIndex) {
                CudaPsfFinalizeJob& job = jobs[static_cast<std::size_t>(jobIndex)];
                LensDiffPsfBankCache* cache = job.cache;
                for (int binIndex = 0; binIndex < binCount; ++binIndex) {
                    const int entry = jobIndex * binCount + binIndex;
                    LensDiffPsfBin& bin = cache->bins[static_cast<std::size_t>(binIndex)];
                    auto attach = [&](LensDiffKernel& kernel,
                                      const std::shared_ptr<DeviceBuffer<float>>& storage,
                                      std::size_t hashOffset) {
                        auto state = std::make_shared<CudaResidentKernelState>();
                        state->storage = storage;
                        state->ptr = storage->ptr + static_cast<std::size_t>(entry) * croppedCount;
                        state->count = croppedCount;
                        const std::uint64_t hash = hostHashes[hashOffset + static_cast<std::size_t>(entry)];
                        state->sampledHash = hash;
                        kernel.values.clear();
                        kernel.backendResidentHash = hash;
                        kernel.backendResident = std::move(state);
                    };
                    attach(bin.full, residentFull, 0);
                    if (keepCoreStructure) {
                        attach(bin.core, residentCore, static_cast<std::size_t>(entryCount));
                        attach(bin.structure, residentStructure, static_cast<std::size_t>(entryCount) * 2U);
                    }
                }
                cache->hostBinsDeferred = true;
            }
            if (LensDiffTimingEnabled()) {
                LogLensDiffTimingStage(
                    "cuda-psf-batched-stage2",
                    std::chrono::duration_cast<std::chrono::duration<double, std::milli>>(
                        std::chrono::steady_clock::now() - cropStart)
                        .count(),
                    "entries=" + std::to_string(entryCount) +
                        ",cropped=" + std::to_string(firstRadius * 2 + 1) +
                        ",uniform=1,lazy=1");
            }
            return true;
        }
    } else {
        // Different effective radii per entry: process one entry at a time.
        DeviceBuffer<float> cropCore;
        DeviceBuffer<float> cropFull;
        DeviceBuffer<float> cropStructure;
        DeviceBuffer<float> cropSums;
        std::vector<float> copyScratch;
        for (int entry = 0; entry < entryCount; ++entry) {
            const int effective = effectiveRadii[static_cast<std::size_t>(entry)];
            const int croppedSize = effective * 2 + 1;
            const std::size_t croppedCount = static_cast<std::size_t>(croppedSize) * croppedSize;
            if (!cropFull.allocate(croppedCount) ||
                (keepCoreStructure && (!cropCore.allocate(croppedCount) ||
                                       !cropStructure.allocate(croppedCount)))) {
                if (error) *error = "cuda-alloc-psf-single-crop";
                return false;
            }
            if (!cropSums.allocate(keepCoreStructure ? 3U : 1U)) {
                if (error) *error = "cuda-alloc-psf-single-crop-sums";
                return false;
            }
            dim3 cropBlock2d(16, 16);
            dim3 cropGrid((croppedSize + cropBlock2d.x - 1) / cropBlock2d.x,
                          (croppedSize + cropBlock2d.y - 1) / cropBlock2d.y);
            const std::size_t sourceOffset = static_cast<std::size_t>(entry) * kernelCount;
            cropKernelToRadiusCuda<<<cropGrid, cropBlock2d, 0, stream>>>(
                shapedKernels.ptr + sourceOffset, kernelSize, effective, croppedSize, cropFull.ptr);
            if (keepCoreStructure) {
                cropKernelToRadiusCuda<<<cropGrid, cropBlock2d, 0, stream>>>(
                    meanKernels.ptr + sourceOffset, kernelSize, effective, croppedSize, cropCore.ptr);
                cropKernelToRadiusCuda<<<cropGrid, cropBlock2d, 0, stream>>>(
                    structureKernels.ptr + sourceOffset, kernelSize, effective, croppedSize, cropStructure.ptr);
            }
            if (!checkCuda(cudaGetLastError(), "cropKernelToRadiusCuda-psf-single", error)) {
                return false;
            }
            applySupportBoundaryTaperCuda<<<cropGrid, cropBlock2d, 0, stream>>>(cropFull.ptr, croppedSize, effective);
            if (keepCoreStructure) {
                applySupportBoundaryTaperCuda<<<cropGrid, cropBlock2d, 0, stream>>>(cropCore.ptr, croppedSize, effective);
                applySupportBoundaryTaperCuda<<<cropGrid, cropBlock2d, 0, stream>>>(cropStructure.ptr, croppedSize, effective);
            }
            if (!checkCuda(cudaGetLastError(), "applySupportBoundaryTaperCuda-psf-single", error)) {
                return false;
            }
            const int sumFlatGrid = static_cast<int>((croppedCount + flatBlock - 1) / flatBlock);
            if (keepCoreStructure) {
                if (!checkCuda(cudaMemsetAsync(cropSums.ptr, 0, 3U * sizeof(float), stream),
                               "cudaMemsetAsync-psf-single-crop-sums", error)) {
                    return false;
                }
                reduce3ScalarSumKernel<<<sumFlatGrid, flatBlock, 0, stream>>>(
                    cropCore.ptr, cropFull.ptr, cropStructure.ptr, croppedCount, cropSums.ptr);
                if (!checkCuda(cudaGetLastError(), "reduce3ScalarSumKernel-psf-single-crop", error)) {
                    return false;
                }
                DeviceBuffer<float> cropScales;
                if (!cropScales.allocate(3)) {
                    if (error) *error = "cuda-alloc-psf-single-crop-scales";
                    return false;
                }
                computeScalarScale3Kernel<<<1, 1, 0, stream>>>(cropSums.ptr, 1e-6f, cropScales.ptr);
                if (!checkCuda(cudaGetLastError(), "computeScalarScale3Kernel-psf-single-crop", error)) {
                    return false;
                }
                scaleBuffers3ByScalarKernel<<<sumFlatGrid, flatBlock, 0, stream>>>(
                    cropCore.ptr, cropFull.ptr, cropStructure.ptr, croppedCount, cropScales.ptr);
                if (!checkCuda(cudaGetLastError(), "scaleBuffers3ByScalarKernel-psf-single-crop", error)) {
                    return false;
                }
            } else {
                if (!checkCuda(cudaMemsetAsync(cropSums.ptr, 0, sizeof(float), stream),
                               "cudaMemsetAsync-psf-single-crop-sum", error)) {
                    return false;
                }
                reduceScalarSumKernel<<<sumFlatGrid, flatBlock, 0, stream>>>(
                    cropFull.ptr, croppedCount, cropSums.ptr);
                if (!checkCuda(cudaGetLastError(), "reduceScalarSumKernel-psf-single-crop", error)) {
                    return false;
                }
                scaleBufferByNormalizedSumKernel<<<sumFlatGrid, flatBlock, 0, stream>>>(
                    cropFull.ptr, croppedCount, cropSums.ptr, 1e-6f);
                if (!checkCuda(cudaGetLastError(), "scaleBufferByNormalizedSumKernel-psf-single-crop", error)) {
                    return false;
                }
            }
            const std::size_t readbackFloats = croppedCount * (keepCoreStructure ? 3U : 1U);
            if (!cropPinned.allocate(readbackFloats)) {
                if (error) *error = "cuda-pinned-psf-crop-single";
                return false;
            }
            if (!checkCuda(cudaMemcpyAsync(cropPinned.ptr,
                                           cropFull.ptr,
                                           croppedCount * sizeof(float),
                                           cudaMemcpyDeviceToHost,
                                           stream),
                           "cudaMemcpyAsync-psf-single-crop-full", error)) {
                return false;
            }
            if (keepCoreStructure && (!checkCuda(cudaMemcpyAsync(cropPinned.ptr + croppedCount,
                                                                 cropCore.ptr,
                                                                 croppedCount * sizeof(float),
                                                                 cudaMemcpyDeviceToHost,
                                                                 stream),
                                            "cudaMemcpyAsync-psf-single-crop-core", error) ||
                                      !checkCuda(cudaMemcpyAsync(cropPinned.ptr + croppedCount * 2U,
                                                                 cropStructure.ptr,
                                                                 croppedCount * sizeof(float),
                                                                 cudaMemcpyDeviceToHost,
                                                                 stream),
                                            "cudaMemcpyAsync-psf-single-crop-structure", error))) {
                return false;
            }
            if (!checkCuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize-psf-single-crop", error)) {
                return false;
            }
            CudaPsfFinalizeJob& job = jobs[static_cast<std::size_t>(jobForEntry[static_cast<std::size_t>(entry)])];
            const int binIndex = binForEntry[static_cast<std::size_t>(entry)];
            LensDiffPsfBin& bin = job.cache->bins[static_cast<std::size_t>(binIndex)];
            std::memcpy(bin.full.values.data(), cropPinned.ptr, croppedCount * sizeof(float));
            if (keepCoreStructure) {
                std::memcpy(bin.core.values.data(), cropPinned.ptr + croppedCount, croppedCount * sizeof(float));
                std::memcpy(bin.structure.values.data(), cropPinned.ptr + croppedCount * 2U, croppedCount * sizeof(float));
            }
        }
    }
    if (LensDiffTimingEnabled()) {
        LogLensDiffTimingStage(
            "cuda-psf-batched-stage2",
            std::chrono::duration_cast<std::chrono::duration<double, std::milli>>(
                std::chrono::steady_clock::now() - cropStart)
                .count(),
            "entries=" + std::to_string(entryCount) + ",cropped=" + std::to_string(firstRadius * 2 + 1) +
                ",uniform=" + std::to_string(allSameRadius ? 1 : 0));
    }
    return true;
}

bool finalizePsfBankOnCuda(const LensDiffParams& params,
                           const LensDiffPsfBankKey& key,
                           const std::vector<float>& pupil,
                           const std::vector<float>& phaseWaves,
                           int pupilSize,
                           const DeviceBuffer<float>& rawPsf,
                           int rawPsfSize,
                           const std::vector<float>& wavelengths,
                           float scaleBase,
                           float kernelRadiusScale,
                           cudaStream_t stream,
                           LensDiffPsfBankCache* cache,
                           CudaPsfBuildContext* buildContext,
                           std::string* error) {
    (void)buildContext;
    CudaPsfFinalizeJob job;
    job.params = params;
    job.key = key;
    job.pupil = pupil;
    job.phaseWaves = phaseWaves;
    job.pupilSize = pupilSize;
    job.rawPsfData = rawPsf.ptr;
    job.rawPsfBuffer = &rawPsf;
    job.rawPsfSize = rawPsfSize;
    job.wavelengths = wavelengths;
    job.scaleBase = scaleBase;
    job.kernelRadiusScale = kernelRadiusScale;
    job.cache = cache;
    std::vector<CudaPsfFinalizeJob> jobs;
    jobs.push_back(std::move(job));
    return finalizePsfBanksBatchedCuda(jobs, stream, error);
}

bool computeEnergySum(const DeviceBuffer<float>& r,
                      const DeviceBuffer<float>& g,
                      const DeviceBuffer<float>& b,
                      std::size_t count,
                      cudaStream_t stream,
                      float* outSum,
                      std::string* error) {
    DeviceBuffer<float> deviceSum;
    if (!deviceSum.allocate(1)) {
        if (error) *error = "cuda-alloc-energy-sum";
        return false;
    }
    if (!checkCuda(cudaMemsetAsync(deviceSum.ptr, 0, sizeof(float), stream), "cudaMemsetAsync-energy-sum", error)) {
        return false;
    }

    const int block = 256;
    const int grid = static_cast<int>((count + block - 1) / block);
    lumaReduceKernel<<<grid, block, 0, stream>>>(r.ptr, g.ptr, b.ptr, count, deviceSum.ptr);
    if (!checkCuda(cudaGetLastError(), "lumaReduceKernel", error)) {
        return false;
    }
    if (!checkCuda(cudaMemcpyAsync(outSum, deviceSum.ptr, sizeof(float), cudaMemcpyDeviceToHost, stream), "cudaMemcpyAsync-energy-readback", error)) {
        return false;
    }
    if (!checkCuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize-energy-readback", error)) {
        return false;
    }
    return true;
}

// Returns true when the final packed frame can be written straight into
// the destination buffer (full-frame copy, contiguous rows), so the
// composite kernel can skip the extra full-frame D2D copy.
bool resolveDirectPackedDestination(const LensDiffRenderRequest& request,
                                    int packedWidth,
                                    int packedHeight,
                                    float** outPtr) {
    if (outPtr == nullptr || request.dst.data == nullptr) {
        return false;
    }
    const LensDiffImageRect outputRect {
        std::max(request.renderWindow.x1, request.dst.bounds.x1),
        std::max(request.renderWindow.y1, request.dst.bounds.y1),
        std::min(request.renderWindow.x2, request.dst.bounds.x2),
        std::min(request.renderWindow.y2, request.dst.bounds.y2),
    };
    if (outputRect.width() != packedWidth || outputRect.height() != packedHeight) {
        return false;
    }
    const int srcOffsetX = outputRect.x1 - request.src.bounds.x1;
    const int srcOffsetY = outputRect.y1 - request.src.bounds.y1;
    if (srcOffsetX != 0 || srcOffsetY != 0) {
        return false;
    }
    const std::size_t packedRowBytes = static_cast<std::size_t>(packedWidth) * 4U * sizeof(float);
    if (static_cast<std::size_t>(request.dst.rowBytes) != packedRowBytes) {
        return false;
    }
    auto* dstBytes = static_cast<std::uint8_t*>(request.dst.data);
    const std::size_t dstOffset =
        static_cast<std::size_t>(outputRect.y1 - request.dst.bounds.y1) * static_cast<std::size_t>(request.dst.rowBytes) +
        static_cast<std::size_t>(outputRect.x1 - request.dst.bounds.x1) * 4U * sizeof(float);
    *outPtr = reinterpret_cast<float*>(dstBytes + dstOffset);
    return true;
}

bool copyPackedToDestination(const LensDiffRenderRequest& request,
                             const float* packedSrc,
                             int packedWidth,
                             int packedHeight,
                             cudaStream_t stream,
                             cudaMemcpyKind copyKind,
                             std::string* error) {
    const LensDiffImageRect outputRect {
        std::max(request.renderWindow.x1, request.dst.bounds.x1),
        std::max(request.renderWindow.y1, request.dst.bounds.y1),
        std::min(request.renderWindow.x2, request.dst.bounds.x2),
        std::min(request.renderWindow.y2, request.dst.bounds.y2),
    };
    if (outputRect.width() <= 0 || outputRect.height() <= 0) {
        return true;
    }

    const int srcOffsetX = outputRect.x1 - request.src.bounds.x1;
    const int srcOffsetY = outputRect.y1 - request.src.bounds.y1;
    if (srcOffsetX < 0 || srcOffsetY < 0 || srcOffsetX + outputRect.width() > packedWidth || srcOffsetY + outputRect.height() > packedHeight) {
        if (error) *error = "packed-output-copy-out-of-range";
        return false;
    }

    auto* dstBytes = static_cast<std::uint8_t*>(request.dst.data);
    auto* srcBytes = reinterpret_cast<const std::uint8_t*>(packedSrc);
    const std::size_t dstOffset = static_cast<std::size_t>(outputRect.y1 - request.dst.bounds.y1) * static_cast<std::size_t>(request.dst.rowBytes) +
                                  static_cast<std::size_t>(outputRect.x1 - request.dst.bounds.x1) * 4U * sizeof(float);
    const std::size_t srcOffset = (static_cast<std::size_t>(srcOffsetY) * packedWidth + static_cast<std::size_t>(srcOffsetX)) * 4U * sizeof(float);
    const std::size_t copyBytesPerRow = static_cast<std::size_t>(outputRect.width()) * 4U * sizeof(float);
    return checkCuda(cudaMemcpy2DAsync(dstBytes + dstOffset,
                                       static_cast<std::size_t>(request.dst.rowBytes),
                                       srcBytes + srcOffset,
                                       static_cast<std::size_t>(packedWidth) * 4U * sizeof(float),
                                       copyBytesPerRow,
                                       static_cast<std::size_t>(outputRect.height()),
                                       copyKind,
                                       stream),
                     "cudaMemcpy2DAsync-packed-output",
                     error);
}

bool createStaticDebugImage(const LensDiffParams& params,
                            const LensDiffPsfBankCache& cache,
                            int outWidth,
                            int outHeight,
                            PackedHostImage* outImage) {
    if (outImage == nullptr) return false;
    outImage->width = outWidth;
    outImage->height = outHeight;
    LensDiffPsfBankCache* mutableCache = const_cast<LensDiffPsfBankCache*>(&cache);
    outImage->pixels = GetLensDiffStaticDebugRgbaCached(params, mutableCache, outWidth, outHeight);
    return true;
}

bool cudaPsfNeedsCoreStructure(const LensDiffParams& params) {
    return params.lookMode == LensDiffLookMode::Split ||
           params.debugView == LensDiffDebugView::Core ||
           params.debugView == LensDiffDebugView::Structure;
}

bool cudaPsfDebugNeedsDisplay(LensDiffDebugView view) {
    return view == LensDiffDebugView::Pupil ||
           view == LensDiffDebugView::Phase ||
           view == LensDiffDebugView::PhaseEdge;
}

bool cudaPsfDisplayReady(const LensDiffPsfBankCache& cache, int pupilSize) {
    return cache.pupilDisplaySize == pupilSize &&
           cache.pupilDisplay.size() == static_cast<std::size_t>(pupilSize) * static_cast<std::size_t>(pupilSize);
}

// Circular-aperture reference raw PSF used to normalize the diffraction
// scale. The CPU path runs a full 2D FFT for this scalar (~54 ms after the
// Bluestein plan cache, still noticeable on every new pupil/raw-size pair).
// Build the reference PSF with the same GPU kernels as the real raw PSF and
// run the identical host first-minimum estimator on the downloaded result.
// Cached by (pupilSize, rawPsfSize); bounded and mutex-protected.
bool getReferenceRawPsfGpuCuda(int pupilSize,
                               int rawPsfSize,
                               CudaFftPolicy fftPolicy,
                               CudaFftBackend requestedFftBackend,
                               bool vkfftStrict,
                               CudaRenderTimingBreakdown* timing,
                               cudaStream_t stream,
                               std::shared_ptr<const std::vector<float>>* outRawPsf,
                               std::string* error) {
    if (outRawPsf == nullptr) {
        if (error) *error = "cuda-null-reference-raw-psf";
        return false;
    }
    static std::mutex referenceCacheMutex;
    static std::map<std::pair<int, int>, std::shared_ptr<const std::vector<float>>> referenceCache;
    const std::pair<int, int> cacheKey {pupilSize, rawPsfSize};
    {
        std::lock_guard<std::mutex> lock(referenceCacheMutex);
        auto found = referenceCache.find(cacheKey);
        if (found != referenceCache.end()) {
            *outRawPsf = found->second;
            return true;
        }
    }

    LensDiffParams referenceParams {};
    referenceParams.apertureMode = LensDiffApertureMode::Circle;
    referenceParams.apodizationMode = LensDiffApodizationMode::Flat;
    referenceParams.roundness = 1.0;
    referenceParams.pupilResolution = pupilSize;
    DeviceBuffer<float> devicePupil;
    if (!buildPupilAmplitudeOnCuda(referenceParams, pupilSize, stream, &devicePupil, error)) {
        return false;
    }
    CudaPsfBuildContext context {};
    if (!buildShiftedRawPsfOnCuda(devicePupil,
                                  nullptr,
                                  pupilSize,
                                  rawPsfSize,
                                  fftPolicy,
                                  requestedFftBackend,
                                  vkfftStrict,
                                  stream,
                                  &context,
                                  &context.rawPsf,
                                  nullptr,
                                  timing,
                                  error)) {
        return false;
    }
    std::vector<float> hostRawPsf;
    if (!downloadFloatBuffer(context.rawPsf,
                             static_cast<std::size_t>(rawPsfSize) * rawPsfSize,
                             stream,
                             &hostRawPsf,
                             "cudaMemcpyAsync-download-reference-raw-psf",
                             error)) {
        return false;
    }
    auto shared = std::make_shared<const std::vector<float>>(std::move(hostRawPsf));
    {
        std::lock_guard<std::mutex> lock(referenceCacheMutex);
        if (referenceCache.size() >= 16U) {
            referenceCache.erase(referenceCache.begin());
        }
        referenceCache.emplace(cacheKey, shared);
    }
    *outRawPsf = std::move(shared);
    return true;
}

float resolveReferenceFirstZeroRadiusCuda(const LensDiffParams&,
                                          int pupilSize,
                                          int rawPsfSize,
                                          CudaFftPolicy,
                                          CudaFftBackend,
                                          bool,
                                          CudaRenderTimingBreakdown*,
                                          cudaStream_t,
                                          std::string*,
                                          bool* ok) {
    if (ok != nullptr) {
        *ok = true;
    }
    return GetLensDiffReferenceFirstZeroRadius(pupilSize, rawPsfSize);
}

bool buildPsfBankGlobalOnlyCuda(const LensDiffParams& params,
                                LensDiffPsfBankCache& cache,
                                CudaPsfBuildContext* buildContext,
                                CudaFftPolicy fftPolicy,
                                CudaFftBackend requestedFftBackend,
                                bool vkfftStrict,
                                CudaRenderTimingBreakdown* timing,
                                cudaStream_t stream,
                                std::string* error) {
    const LensDiffPsfBankKey key = MakeLensDiffPsfBankKey(params);
    const bool needDisplay = cudaPsfDebugNeedsDisplay(params.debugView);
    const bool hostBinsReady = !cudaPsfDebugNeedsHostBins(params.debugView) || !cache.hostBinsDeferred;
    if (cache.valid && cache.key == key &&
        !(cudaPsfNeedsCoreStructure(params) && cache.trimmedCoreStructure) &&
        hostBinsReady &&
        (!needDisplay || cudaPsfDisplayReady(cache, GetLensDiffEffectivePupilResolution(params.pupilResolution)))) {
        return true;
    }
    LensDiffScopedTimer timer("cuda-psf-bank-global");

    const int pupilSize = GetLensDiffEffectivePupilResolution(params.pupilResolution);
    // Raw PSF grid is decoupled from the working kernel radius and snapped
    // to an even 5-smooth FFT size; only the final kernel resampling scales
    // to the working radius. Legacy calibration keeps the old grid policy.
    const int rawPsfSize = ChooseLensDiffRawPsfSize(params);
    DeviceBuffer<float> devicePupil;
    DeviceBuffer<float> devicePhase;
    bool hasPhase = false;
    if (!buildPupilAmplitudeOnCuda(params, pupilSize, stream, &devicePupil, error) ||
        !buildPhaseWavesOnCuda(params, pupilSize, stream, &devicePhase, &hasPhase, error)) {
        return false;
    }

    CudaPsfBuildContext localBuildContext {};
    CudaPsfBuildContext* psfContext = buildContext != nullptr ? buildContext : &localBuildContext;
    if (!buildShiftedRawPsfOnCuda(devicePupil,
                                  hasPhase ? &devicePhase : nullptr,
                                  pupilSize,
                                  rawPsfSize,
                                  fftPolicy,
                                  requestedFftBackend,
                                  vkfftStrict,
                                  stream,
                                  psfContext,
                                  &psfContext->rawPsf,
                                  nullptr,
                                  timing,
                                  error)) {
        return false;
    }

    // Pupil/phase display buffers are only consumed by the Pupil/Phase
    // debug views; skipping the two per-bank D2H copies and syncs saves
    // ~20 synchronizations per optics edit on normal renders.
    std::vector<float> pupil;
    std::vector<float> phaseWaves;
    if (needDisplay) {
        if (!downloadFloatBuffer(devicePupil,
                                 static_cast<std::size_t>(pupilSize) * pupilSize,
                                 stream,
                                 &pupil,
                                 "cudaMemcpyAsync-download-pupil-display",
                                 error)) {
            return false;
        }
        if (hasPhase) {
            if (!downloadFloatBuffer(devicePhase,
                                     static_cast<std::size_t>(pupilSize) * pupilSize,
                                     stream,
                                     &phaseWaves,
                                     "cudaMemcpyAsync-download-phase-display",
                                     error)) {
                return false;
            }
        } else {
            phaseWaves.assign(static_cast<std::size_t>(pupilSize) * pupilSize, 0.0f);
        }
        if (phaseWaves.size() != pupil.size()) {
            phaseWaves.assign(pupil.size(), 0.0f);
        }
    }

    bool referenceOk = true;
    const float referenceFirstZeroRadius = resolveReferenceFirstZeroRadiusCuda(
        params, pupilSize, rawPsfSize, fftPolicy, requestedFftBackend, vkfftStrict,
        timing, stream, error, &referenceOk);
    if (!referenceOk) {
        return false;
    }
    const float scaleBase = static_cast<float>(std::max(1.0, ResolveLensDiffDiffractionScalePx(params))) / referenceFirstZeroRadius;
    const std::vector<float> wavelengths = wavelengthsForModeCuda(params.spectralMode);

    return finalizePsfBankOnCuda(params,
                                 key,
                                 pupil,
                                 phaseWaves,
                                 pupilSize,
                                 psfContext->rawPsf,
                                 rawPsfSize,
                                 wavelengths,
                                 scaleBase,
                                 ResolveLensDiffKernelRadiusScale(params),
                                 stream,
                                 &cache,
                                 psfContext,
                                  error);
}

bool buildFieldZoneCachesBatchedCuda(const LensDiffParams& params,
                                     LensDiffPsfBankCache* cache,
                                     CudaPsfBuildContext* buildContext,
                                     CudaFftPolicy fftPolicy,
                                     CudaFftBackend requestedFftBackend,
                                     bool vkfftStrict,
                                     CudaRenderTimingBreakdown* timing,
                                     cudaStream_t stream,
                                     std::string* error) {
    if (cache == nullptr || buildContext == nullptr) {
        if (error) *error = "cuda-null-field-zone-batch-cache";
        return false;
    }
    const int pupilSize = GetLensDiffEffectivePupilResolution(params.pupilResolution);
    const int rawPsfSize = ChooseLensDiffRawPsfSize(params);
    const std::size_t rawCount = static_cast<std::size_t>(rawPsfSize) * rawPsfSize;
    constexpr int zoneCount = 9;
    const bool needDisplay = cudaPsfDebugNeedsDisplay(params.debugView);

    struct ZonePrep {
        LensDiffFieldZoneCache zone;
        std::vector<float> pupil;
        std::vector<float> phase;
    };
    std::array<ZonePrep, zoneCount> zonePrep {};
    DeviceBuffer<cufftComplex> batchedSpectrum;
    DeviceBuffer<float> batchedShiftedIntensity;
    if (!batchedSpectrum.allocate(rawCount * zoneCount) ||
        !batchedShiftedIntensity.allocate(rawCount * zoneCount)) {
        if (error) *error = "cuda-alloc-field-zone-batch";
        return false;
    }
    if (!checkCuda(cudaMemsetAsync(batchedSpectrum.ptr,
                                   0,
                                   rawCount * zoneCount * sizeof(cufftComplex),
                                   stream),
                   "cudaMemsetAsync-field-zone-batch-spectrum",
                   error)) {
        return false;
    }

    const int offset = std::max(0, (rawPsfSize - pupilSize) / 2);
    dim3 block2d(16, 16);
    dim3 pupilGrid((pupilSize + block2d.x - 1) / block2d.x, (pupilSize + block2d.y - 1) / block2d.y);
    for (int zoneY = 0; zoneY < 3; ++zoneY) {
        for (int zoneX = 0; zoneX < 3; ++zoneX) {
            const int zoneIndex = zoneY * 3 + zoneX;
            const float normalizedX = static_cast<float>(zoneX - 1);
            const float normalizedY = static_cast<float>(zoneY - 1);
            ZonePrep& prep = zonePrep[static_cast<std::size_t>(zoneIndex)];
            prep.zone.zoneX = zoneX;
            prep.zone.zoneY = zoneY;
            prep.zone.normalizedX = normalizedX;
            prep.zone.normalizedY = normalizedY;
            prep.zone.radialNorm = std::min(1.0f, std::sqrt(normalizedX * normalizedX + normalizedY * normalizedY) / std::sqrt(2.0f));
            prep.zone.resolvedParams = ResolveLensDiffFieldZoneParams(params, normalizedX, normalizedY);

            DeviceBuffer<float> devicePupil;
            DeviceBuffer<float> devicePhase;
            bool hasPhase = false;
            if (!buildPupilAmplitudeOnCuda(prep.zone.resolvedParams, pupilSize, stream, &devicePupil, error) ||
                !buildPhaseWavesOnCuda(prep.zone.resolvedParams, pupilSize, stream, &devicePhase, &hasPhase, error)) {
                return false;
            }
            if (needDisplay) {
                if (!downloadFloatBuffer(devicePupil,
                                         static_cast<std::size_t>(pupilSize) * pupilSize,
                                         stream,
                                         &prep.pupil,
                                         "cudaMemcpyAsync-download-field-zone-pupil",
                                         error)) {
                    return false;
                }
                if (hasPhase) {
                    if (!downloadFloatBuffer(devicePhase,
                                             static_cast<std::size_t>(pupilSize) * pupilSize,
                                             stream,
                                             &prep.phase,
                                             "cudaMemcpyAsync-download-field-zone-phase",
                                             error)) {
                        return false;
                    }
                } else {
                    prep.phase.assign(static_cast<std::size_t>(pupilSize) * pupilSize, 0.0f);
                }
            }

            embedCenteredComplexPupilKernel<<<pupilGrid, block2d, 0, stream>>>(devicePupil.ptr,
                                                                               hasPhase ? devicePhase.ptr : nullptr,
                                                                               pupilSize,
                                                                               rawPsfSize,
                                                                               offset,
                                                                               batchedSpectrum.ptr + rawCount * static_cast<std::size_t>(zoneIndex));
            if (!checkCuda(cudaGetLastError(), "embedCenteredComplexPupilKernel-field-zone-batch", error)) {
                return false;
            }
        }
    }

    CudaFftPlanLease batchPlan;
    const CudaFftBackend psfFftBackend =
        resolveCudaFftBackendForSubsystem(CudaFftSubsystem::PsfBank, requestedFftBackend, fftPolicy, timing);
    if (!acquireFftPlan(CudaFftSubsystem::PsfBank,
                        psfFftBackend,
                        vkfftStrict,
                        nullptr,
                        usePersistentVkfftRepositoryForSubsystem(CudaFftSubsystem::PsfBank, fftPolicy, false),
                        rawPsfSize,
                        rawPsfSize,
                        zoneCount,
                        stream,
                        timing,
                        &batchPlan,
                        error)) {
        return false;
    }
    const bool fftOk = execFftC2C(&batchPlan, CudaFftSubsystem::PsfBank, batchedSpectrum, false, rawPsfSize, rawPsfSize, stream, timing, error, zoneCount);
    if (!fftOk) {
        return false;
    }

    dim3 rawGrid((rawPsfSize + block2d.x - 1) / block2d.x, (rawPsfSize + block2d.y - 1) / block2d.y);
    for (int zoneIndex = 0; zoneIndex < zoneCount; ++zoneIndex) {
        extractShiftedIntensityKernel<<<rawGrid, block2d, 0, stream>>>(
            batchedSpectrum.ptr + rawCount * static_cast<std::size_t>(zoneIndex),
            rawPsfSize,
            batchedShiftedIntensity.ptr + rawCount * static_cast<std::size_t>(zoneIndex));
        if (!checkCuda(cudaGetLastError(), "extractShiftedIntensityKernel-field-zone-batch", error)) {
            return false;
        }
    }

    bool referenceOk = true;
    const float referenceFirstZeroRadius = resolveReferenceFirstZeroRadiusCuda(
        params, pupilSize, rawPsfSize, fftPolicy, requestedFftBackend, vkfftStrict,
        timing, stream, error, &referenceOk);
    if (!referenceOk) {
        return false;
    }
    cache->fieldGridSize = 3;
    cache->fieldKey = MakeLensDiffFieldKey(params);
    cache->fieldZones.clear();
    cache->fieldZones.reserve(zoneCount);
    for (int zoneIndex = 0; zoneIndex < zoneCount; ++zoneIndex) {
        ZonePrep& prep = zonePrep[static_cast<std::size_t>(zoneIndex)];
        if (!buildContext->rawPsf.allocate(rawCount) ||
            !checkCuda(cudaMemcpyAsync(buildContext->rawPsf.ptr,
                                       batchedShiftedIntensity.ptr + rawCount * static_cast<std::size_t>(zoneIndex),
                                       rawCount * sizeof(float),
                                       cudaMemcpyDeviceToDevice,
                                       stream),
                       "cudaMemcpyAsync-field-zone-raw-psf-slice",
                       error)) {
            return false;
        }
        LensDiffPsfBankCache zoneCache {};
        const float scaleBase = static_cast<float>(std::max(1.0, ResolveLensDiffDiffractionScalePx(prep.zone.resolvedParams))) / referenceFirstZeroRadius;
        const std::vector<float> wavelengths = wavelengthsForModeCuda(prep.zone.resolvedParams.spectralMode);
        const LensDiffPsfBankKey key = MakeLensDiffPsfBankKey(prep.zone.resolvedParams);
        if (!finalizePsfBankOnCuda(prep.zone.resolvedParams,
                                   key,
                                   prep.pupil,
                                   prep.phase,
                                   pupilSize,
                                   buildContext->rawPsf,
                                   rawPsfSize,
                                   wavelengths,
                                   scaleBase,
                                   ResolveLensDiffKernelRadiusScale(prep.zone.resolvedParams),
                                   stream,
                                   &zoneCache,
                                   buildContext,
                                   error)) {
            return false;
        }
        prep.zone.key = zoneCache.key;
        prep.zone.bins = std::move(zoneCache.bins);
        prep.zone.supportRadiusPx = zoneCache.supportRadiusPx;
        prep.zone.pupilDisplaySize = zoneCache.pupilDisplaySize;
        prep.zone.pupilDisplay = std::move(zoneCache.pupilDisplay);
        prep.zone.phaseDisplaySize = zoneCache.phaseDisplaySize;
        prep.zone.phaseDisplay = std::move(zoneCache.phaseDisplay);
        prep.zone.hostBinsDeferred = zoneCache.hostBinsDeferred;
        prep.zone.backendStateId = zoneCache.backendStateId;
        cache->fieldZones.push_back(std::move(prep.zone));
    }
    return true;
}

bool buildFieldZoneCachesLegacyCuda(const LensDiffParams& params,
                                    LensDiffPsfBankCache* cache,
                                    CudaPsfBuildContext* buildContext,
                                    CudaFftPolicy fftPolicy,
                                    CudaFftBackend requestedFftBackend,
                                    bool vkfftStrict,
                                    CudaRenderTimingBreakdown* timing,
                                    cudaStream_t stream,
                                    std::string* error) {
    if (cache == nullptr) {
        if (error) *error = "cuda-null-field-zone-legacy-cache";
        return false;
    }
    CudaPsfBuildContext localBuildContext {};
    CudaPsfBuildContext* psfContext = buildContext != nullptr ? buildContext : &localBuildContext;
    const LensDiffFieldKey fieldKey = MakeLensDiffFieldKey(params);
    cache->fieldGridSize = 3;
    cache->fieldKey = fieldKey;
    cache->fieldZones.clear();
    cache->fieldZones.reserve(9);
    for (int zoneY = 0; zoneY < 3; ++zoneY) {
        for (int zoneX = 0; zoneX < 3; ++zoneX) {
            const float normalizedX = static_cast<float>(zoneX - 1);
            const float normalizedY = static_cast<float>(zoneY - 1);
            LensDiffFieldZoneCache zone {};
            zone.zoneX = zoneX;
            zone.zoneY = zoneY;
            zone.normalizedX = normalizedX;
            zone.normalizedY = normalizedY;
            zone.radialNorm = std::min(1.0f,
                                       std::sqrt(normalizedX * normalizedX + normalizedY * normalizedY) /
                                           std::sqrt(2.0f));
            zone.resolvedParams = ResolveLensDiffFieldZoneParams(params, normalizedX, normalizedY);

            LensDiffPsfBankCache zoneCache {};
            if (!buildPsfBankGlobalOnlyCuda(zone.resolvedParams,
                                           zoneCache,
                                           psfContext,
                                           fftPolicy,
                                           requestedFftBackend,
                                           vkfftStrict,
                                           timing,
                                           stream,
                                           error)) {
                return false;
            }
            zone.key = zoneCache.key;
            zone.bins = std::move(zoneCache.bins);
            zone.supportRadiusPx = zoneCache.supportRadiusPx;
            zone.pupilDisplaySize = zoneCache.pupilDisplaySize;
            zone.pupilDisplay = std::move(zoneCache.pupilDisplay);
            zone.phaseDisplaySize = zoneCache.phaseDisplaySize;
            zone.phaseDisplay = std::move(zoneCache.phaseDisplay);
            zone.hostBinsDeferred = zoneCache.hostBinsDeferred;
            zone.backendStateId = zoneCache.backendStateId;
            cache->fieldZones.push_back(std::move(zone));
        }
    }
    return true;
}


// Builds the shifted raw PSF for one PSF bank (global or field zone) into
// caller-owned device storage. Reuses buildContext's shiftedIntensity and
// rawSpectrum scratch across consecutive banks in an optics edit.
bool buildRawPsfForBankCuda(const LensDiffParams& params,
                            int pupilSize,
                            int rawPsfSize,
                            bool needDisplay,
                            CudaFftPolicy fftPolicy,
                            CudaFftBackend requestedFftBackend,
                            bool vkfftStrict,
                            cudaStream_t stream,
                            CudaPsfBuildContext* scratchContext,
                            DeviceBuffer<float>* outRawPsf,
                            std::vector<float>* outPupilDisplay,
                            std::vector<float>* outPhaseDisplay,
                            CudaRenderTimingBreakdown* timing,
                            std::string* error) {
    if (outRawPsf == nullptr || scratchContext == nullptr) {
        if (error) *error = "cuda-null-psf-raw-helper";
        return false;
    }
    DeviceBuffer<float> devicePupil;
    DeviceBuffer<float> devicePhase;
    bool hasPhase = false;
    if (!buildPupilAmplitudeOnCuda(params, pupilSize, stream, &devicePupil, error) ||
        !buildPhaseWavesOnCuda(params, pupilSize, stream, &devicePhase, &hasPhase, error)) {
        return false;
    }
    if (!buildShiftedRawPsfOnCuda(devicePupil,
                                  hasPhase ? &devicePhase : nullptr,
                                  pupilSize,
                                  rawPsfSize,
                                  fftPolicy,
                                  requestedFftBackend,
                                  vkfftStrict,
                                  stream,
                                  scratchContext,
                                  outRawPsf,
                                  nullptr,
                                  timing,
                                  error)) {
        return false;
    }
    if (outPupilDisplay != nullptr) {
        outPupilDisplay->clear();
    }
    if (outPhaseDisplay != nullptr) {
        outPhaseDisplay->clear();
    }
    if (needDisplay) {
        if (outPupilDisplay == nullptr || outPhaseDisplay == nullptr) {
            if (error) *error = "cuda-psf-display-output-null";
            return false;
        }
        if (!downloadFloatBuffer(devicePupil,
                                 static_cast<std::size_t>(pupilSize) * pupilSize,
                                 stream,
                                 outPupilDisplay,
                                 "cudaMemcpyAsync-download-pupil-display",
                                 error)) {
            return false;
        }
        if (hasPhase) {
            if (!downloadFloatBuffer(devicePhase,
                                     static_cast<std::size_t>(pupilSize) * pupilSize,
                                     stream,
                                     outPhaseDisplay,
                                     "cudaMemcpyAsync-download-phase-display",
                                     error)) {
                return false;
            }
        } else {
            outPhaseDisplay->assign(static_cast<std::size_t>(pupilSize) * pupilSize, 0.0f);
        }
        if (outPhaseDisplay->size() != outPupilDisplay->size()) {
            outPhaseDisplay->assign(outPupilDisplay->size(), 0.0f);
        }
    }
    return true;
}

// Batched raw-PSF synthesis: builds pupil/phase rasters for every bank,
// embeds all of them into one batch spectrum stack, runs one batched forward
// FFT, extracts shifted intensities and normalizes each slice. Mirrors the
// per-bank buildShiftedRawPsfOnCuda math at a fraction of the launch/sync cost.
bool buildRawPsfStackForBanksCuda(const std::vector<LensDiffParams>& bankParams,
                                  int pupilSize,
                                  int rawPsfSize,
                                  CudaFftPolicy fftPolicy,
                                  CudaFftBackend requestedFftBackend,
                                  bool vkfftStrict,
                                  cudaStream_t stream,
                                  CudaRenderTimingBreakdown* timing,
                                  DeviceBuffer<float>* outRawPsfStack,
                                  std::string* error) {
    if (bankParams.empty() || outRawPsfStack == nullptr || pupilSize <= 0 || rawPsfSize <= 0) {
        if (error) *error = "cuda-psf-batch-raw-invalid";
        return false;
    }
    const int bankCount = static_cast<int>(bankParams.size());
    const std::size_t pupilCount = static_cast<std::size_t>(pupilSize) * pupilSize;
    const std::size_t rawCount = static_cast<std::size_t>(rawPsfSize) * rawPsfSize;
    const std::size_t totalRawCount = rawCount * static_cast<std::size_t>(bankCount);
    DeviceBuffer<float> pupilStack;
    DeviceBuffer<float> phaseStack;
    DeviceBuffer<cufftComplex> rawSpectrumStack;
    DeviceBuffer<float> normSums;
    DeviceBuffer<float> scratchPupil;
    DeviceBuffer<float> scratchPhase;
    if (!pupilStack.allocate(pupilCount * static_cast<std::size_t>(bankCount)) ||
        !phaseStack.allocate(pupilCount * static_cast<std::size_t>(bankCount)) ||
        !rawSpectrumStack.allocate(rawCount * static_cast<std::size_t>(bankCount)) ||
        !outRawPsfStack->allocate(totalRawCount) ||
        !normSums.allocate(static_cast<std::size_t>(bankCount))) {
        if (error) *error = "cuda-alloc-psf-batch-raw-stack";
        return false;
    }

    for (int bank = 0; bank < bankCount; ++bank) {
        const LensDiffParams& bankParamsRef = bankParams[static_cast<std::size_t>(bank)];
        if (!buildPupilAmplitudeOnCuda(bankParamsRef, pupilSize, stream, &scratchPupil, error)) {
            return false;
        }
        if (!checkCuda(cudaMemcpyAsync(pupilStack.ptr + pupilCount * static_cast<std::size_t>(bank),
                                       scratchPupil.ptr,
                                       pupilCount * sizeof(float),
                                       cudaMemcpyDeviceToDevice,
                                       stream),
                       "cudaMemcpyAsync-psf-batch-pupil-copy", error)) {
            return false;
        }
        if (!buildPhaseWavesOnCuda(bankParamsRef, pupilSize, stream, &scratchPhase, nullptr, error)) {
            return false;
        }
        if (!checkCuda(cudaMemcpyAsync(phaseStack.ptr + pupilCount * static_cast<std::size_t>(bank),
                                       scratchPhase.ptr,
                                       pupilCount * sizeof(float),
                                       cudaMemcpyDeviceToDevice,
                                       stream),
                       "cudaMemcpyAsync-psf-batch-phase-copy", error)) {
            return false;
        }
    }

    if (!checkCuda(cudaMemsetAsync(rawSpectrumStack.ptr,
                                   0,
                                   rawCount * static_cast<std::size_t>(bankCount) * sizeof(cufftComplex),
                                   stream),
                   "cudaMemsetAsync-psf-batch-spectrum", error)) {
        return false;
    }
    const int offset = std::max(0, (rawPsfSize - pupilSize) / 2);
    dim3 block(16, 16);
    dim3 pupilGrid((pupilSize + block.x - 1) / block.x,
                   (pupilSize + block.y - 1) / block.y,
                   static_cast<unsigned int>(bankCount));
    embedCenteredComplexPupilBatchedKernel<<<pupilGrid, block, 0, stream>>>(
        pupilStack.ptr,
        phaseStack.ptr,
        pupilSize,
        rawPsfSize,
        offset,
        bankCount,
        rawSpectrumStack.ptr);
    if (!checkCuda(cudaGetLastError(), "embedCenteredComplexPupilBatchedKernel", error)) {
        return false;
    }

    CudaFftPlanLease fftPlan;
    const CudaFftBackend psfFftBackend =
        resolveCudaFftBackendForSubsystem(CudaFftSubsystem::PsfBank, requestedFftBackend, fftPolicy, timing);
    if (!acquireFftPlan(CudaFftSubsystem::PsfBank,
                        psfFftBackend,
                        vkfftStrict,
                        nullptr,
                        usePersistentVkfftRepositoryForSubsystem(CudaFftSubsystem::PsfBank, fftPolicy, false),
                        rawPsfSize,
                        rawPsfSize,
                        bankCount,
                        stream,
                        timing,
                        &fftPlan,
                        error)) {
        return false;
    }
    if (!execFftC2C(&fftPlan,
                    CudaFftSubsystem::PsfBank,
                    rawSpectrumStack,
                    false,
                    rawPsfSize,
                    rawPsfSize,
                    stream,
                    timing,
                    error,
                    bankCount)) {
        return false;
    }

    dim3 rawGrid((rawPsfSize + block.x - 1) / block.x,
                 (rawPsfSize + block.y - 1) / block.y,
                 static_cast<unsigned int>(bankCount));
    extractShiftedIntensityBatchedKernel<<<rawGrid, block, 0, stream>>>(
        rawSpectrumStack.ptr, rawPsfSize, bankCount, outRawPsfStack->ptr);
    if (!checkCuda(cudaGetLastError(), "extractShiftedIntensityBatchedKernel", error) ||
        !checkCuda(cudaMemsetAsync(normSums.ptr, 0, static_cast<std::size_t>(bankCount) * sizeof(float), stream),
                   "cudaMemsetAsync-psf-batch-raw-norm-sums", error)) {
        return false;
    }
    const int flatBlock = 256;
    const int reduceGrid = static_cast<int>((rawCount + flatBlock - 1) / flatBlock);
    reduceEntryScalarSumKernel<<<dim3(static_cast<unsigned int>(reduceGrid), 1,
                                      static_cast<unsigned int>(bankCount)),
                                 flatBlock, 0, stream>>>(
        outRawPsfStack->ptr, rawCount, normSums.ptr);
    if (!checkCuda(cudaGetLastError(), "reduceEntryScalarSumKernel-psf-batch-raw", error)) {
        return false;
    }
    const int scaleGrid = static_cast<int>((totalRawCount + flatBlock - 1) / flatBlock);
    scaleBuffersByEntrySumKernel<<<static_cast<unsigned int>(scaleGrid), flatBlock, 0, stream>>>(
        outRawPsfStack->ptr, rawCount, bankCount, normSums.ptr, 1e-6f);
    return checkCuda(cudaGetLastError(), "scaleBuffersByEntrySumKernel-psf-batch-raw", error);
}

// Default field-phase path: build the raw PSFs for the global bank and all
// nine field zones, then finalize all banks together in one batched series
// of GPU passes (two host syncs per optics edit instead of ~100). Falls back
// to the legacy per-bank builder for the old batched-field-cache toggle or
// non-uniform geometry.
bool buildPsfBankWithFieldBatchedFinalizeCuda(const LensDiffParams& params,
                                              LensDiffPsfBankCache& cache,
                                              CudaFftPolicy fftPolicy,
                                              CudaFftBackend requestedFftBackend,
                                              bool vkfftStrict,
                                              CudaRenderTimingBreakdown* timing,
                                              cudaStream_t stream,
                                              std::string* error) {
    LensDiffScopedTimer timer("cuda-psf-field-batched");
    const LensDiffPsfBankKey key = MakeLensDiffPsfBankKey(params);
    const LensDiffFieldKey fieldKey = MakeLensDiffFieldKey(params);
    const int pupilSize = GetLensDiffEffectivePupilResolution(params.pupilResolution);
    const int rawPsfSize = ChooseLensDiffRawPsfSize(params);
    const bool needDisplay = cudaPsfDebugNeedsDisplay(params.debugView);
    const bool hostBinsReady = !cudaPsfDebugNeedsHostBins(params.debugView) || !cache.hostBinsDeferred;
    const bool globalReusable =
        cache.valid && cache.key == key &&
        !(cudaPsfNeedsCoreStructure(params) && cache.trimmedCoreStructure) &&
        hostBinsReady &&
        (!needDisplay || cudaPsfDisplayReady(cache, pupilSize));

    struct BankPlan {
        LensDiffParams params;
        int pupilSize = 0;
        int rawPsfSize = 0;
        int zoneIndex = -1;  // -1 = global bank
        std::vector<float> pupilDisplay;
        std::vector<float> phaseDisplay;
    };
    std::array<LensDiffFieldZoneCache, 9> zoneMeta {};
    std::vector<BankPlan> plans;
    plans.reserve(globalReusable ? 9U : 10U);
    if (!globalReusable) {
        BankPlan plan;
        plan.params = params;
        plan.pupilSize = pupilSize;
        plan.rawPsfSize = rawPsfSize;
        plan.zoneIndex = -1;
        plans.push_back(std::move(plan));
    }
    for (int zoneY = 0; zoneY < 3; ++zoneY) {
        for (int zoneX = 0; zoneX < 3; ++zoneX) {
            const int zoneIndex = zoneY * 3 + zoneX;
            const float normalizedX = static_cast<float>(zoneX - 1);
            const float normalizedY = static_cast<float>(zoneY - 1);
            LensDiffFieldZoneCache& meta = zoneMeta[static_cast<std::size_t>(zoneIndex)];
            meta.zoneX = zoneX;
            meta.zoneY = zoneY;
            meta.normalizedX = normalizedX;
            meta.normalizedY = normalizedY;
            meta.radialNorm = std::min(
                1.0f, std::sqrt(normalizedX * normalizedX + normalizedY * normalizedY) / std::sqrt(2.0f));
            meta.resolvedParams = ResolveLensDiffFieldZoneParams(params, normalizedX, normalizedY);
            BankPlan plan;
            plan.params = meta.resolvedParams;
            plan.pupilSize = GetLensDiffEffectivePupilResolution(meta.resolvedParams.pupilResolution);
            plan.rawPsfSize = ChooseLensDiffRawPsfSize(plan.params);
            plan.zoneIndex = zoneIndex;
            plans.push_back(std::move(plan));
        }
    }

    bool uniformGeometry = !plans.empty();
    for (const BankPlan& plan : plans) {
        if (plan.pupilSize != pupilSize || plan.rawPsfSize != rawPsfSize) {
            uniformGeometry = false;
            break;
        }
    }
    // VkFFT's batched Bluestein C2C path for these non-smooth raw sizes
    // measured slower than ten batch=1 transforms (101 ms vs 64 ms per edit),
    // so only enable it explicitly for experiments.
    const bool useBatchedRaw =
        cudaDebugEnvEnabled("LENSDIFF_CUDA_BATCHED_RAW_PSF") &&
        uniformGeometry && !needDisplay && params.apertureMode != LensDiffApertureMode::Custom;

    std::vector<DeviceBuffer<float>> rawStorage;
    DeviceBuffer<float> rawStack;
    std::vector<float> rawPtrsHost(plans.size(), 0.0f);
    if (useBatchedRaw) {
        std::vector<LensDiffParams> bankParams;
        bankParams.reserve(plans.size());
        for (const BankPlan& plan : plans) {
            bankParams.push_back(plan.params);
        }
        if (!buildRawPsfStackForBanksCuda(bankParams,
                                          pupilSize,
                                          rawPsfSize,
                                          fftPolicy,
                                          requestedFftBackend,
                                          vkfftStrict,
                                          stream,
                                          timing,
                                          &rawStack,
                                          error)) {
            return false;
        }
    } else {
        rawStorage.resize(plans.size());
        CudaPsfBuildContext scratchContext {};
        for (std::size_t i = 0; i < plans.size(); ++i) {
            BankPlan& plan = plans[i];
            if (!buildRawPsfForBankCuda(plan.params,
                                        plan.pupilSize,
                                        plan.rawPsfSize,
                                        needDisplay,
                                        fftPolicy,
                                        requestedFftBackend,
                                        vkfftStrict,
                                        stream,
                                        &scratchContext,
                                        &rawStorage[i],
                                        &plan.pupilDisplay,
                                        &plan.phaseDisplay,
                                        timing,
                                        error)) {
                return false;
            }
        }
    }

    bool referenceOk = true;
    const float referenceFirstZeroRadius = resolveReferenceFirstZeroRadiusCuda(
        params, pupilSize, rawPsfSize, fftPolicy, requestedFftBackend, vkfftStrict,
        timing, stream, error, &referenceOk);
    if (!referenceOk) {
        return false;
    }

    const std::size_t rawCount = static_cast<std::size_t>(rawPsfSize) * rawPsfSize;
    const bool legacyFinalize =
        cudaDebugEnvEnabled("LENSDIFF_PSF_LEGACY_ACCUM") ||
        cudaDebugEnvEnabled("LENSDIFF_CUDA_LEGACY_PSF_FINALIZE");
    if (useBatchedRaw && legacyFinalize) {
        // Legacy finalize expects a DeviceBuffer owner per bank; copy slices
        // out only for the A/B parity path.
        rawStorage.resize(plans.size());
        for (std::size_t i = 0; i < plans.size(); ++i) {
            if (!rawStorage[i].allocate(rawCount) ||
                !checkCuda(cudaMemcpyAsync(rawStorage[i].ptr,
                                           rawStack.ptr + rawCount * i,
                                           rawCount * sizeof(float),
                                           cudaMemcpyDeviceToDevice,
                                           stream),
                           "cudaMemcpyAsync-psf-legacy-raw-slice", error)) {
                return false;
            }
        }
    }

    std::vector<CudaPsfFinalizeJob> jobs;
    jobs.reserve(plans.size());
    for (std::size_t i = 0; i < plans.size(); ++i) {
        const BankPlan& plan = plans[i];
        CudaPsfFinalizeJob job;
        job.params = plan.params;
        job.key = MakeLensDiffPsfBankKey(plan.params);
        job.pupil = plan.pupilDisplay;
        job.phaseWaves = plan.phaseDisplay;
        job.pupilSize = plan.pupilSize;
        if (legacyFinalize && useBatchedRaw) {
            job.rawPsfData = rawStorage[i].ptr;
            job.rawPsfBuffer = &rawStorage[i];
        } else if (useBatchedRaw) {
            job.rawPsfData = rawStack.ptr + rawCount * i;
            job.rawPsfBuffer = nullptr;
        } else {
            job.rawPsfData = rawStorage[i].ptr;
            job.rawPsfBuffer = &rawStorage[i];
        }
        job.rawPsfSize = plan.rawPsfSize;
        job.wavelengths = wavelengthsForModeCuda(plan.params.spectralMode);
        job.scaleBase =
            static_cast<float>(std::max(1.0, ResolveLensDiffDiffractionScalePx(plan.params))) /
            referenceFirstZeroRadius;
        job.kernelRadiusScale = ResolveLensDiffKernelRadiusScale(plan.params);
        jobs.push_back(std::move(job));
    }

    std::vector<LensDiffPsfBankCache> results(jobs.size());
    for (std::size_t i = 0; i < jobs.size(); ++i) {
        jobs[i].cache = &results[i];
    }
    if (!finalizePsfBanksBatchedCuda(jobs, stream, error)) {
        return false;
    }

    std::size_t resultOffset = 0;
    if (!globalReusable) {
        cache = std::move(results[0]);
        resultOffset = 1;
    }
    cache.fieldGridSize = 3;
    cache.fieldKey = fieldKey;
    cache.fieldZones.clear();
    cache.fieldZones.reserve(9);
    for (int zoneIndex = 0; zoneIndex < 9; ++zoneIndex) {
        LensDiffPsfBankCache& zoneCache = results[resultOffset + static_cast<std::size_t>(zoneIndex)];
        LensDiffFieldZoneCache& meta = zoneMeta[static_cast<std::size_t>(zoneIndex)];
        meta.key = zoneCache.key;
        meta.bins = std::move(zoneCache.bins);
        meta.supportRadiusPx = zoneCache.supportRadiusPx;
        meta.pupilDisplaySize = zoneCache.pupilDisplaySize;
        meta.pupilDisplay = std::move(zoneCache.pupilDisplay);
        meta.phaseDisplaySize = zoneCache.phaseDisplaySize;
        meta.phaseDisplay = std::move(zoneCache.phaseDisplay);
        meta.hostBinsDeferred = zoneCache.hostBinsDeferred;
        meta.backendStateId = zoneCache.backendStateId;
        cache.fieldZones.push_back(std::move(meta));
    }
    return true;
}

bool ensurePsfBankCuda(const LensDiffParams& params,
                       LensDiffPsfBankCache& cache,
                       CudaFftPolicy fftPolicy,
                       CudaFftBackend requestedFftBackend,
                       bool vkfftStrict,
                       CudaRenderTimingBreakdown* timing,
                       cudaStream_t stream,
                       std::string* error) {
    const LensDiffPsfBankKey key = MakeLensDiffPsfBankKey(params);
    const bool needFieldZones = HasLensDiffFieldPhase(params);
    const LensDiffFieldKey fieldKey = MakeLensDiffFieldKey(params);
    const bool canReuseFieldZones = needFieldZones &&
                                    cache.fieldGridSize == 3 &&
                                    cache.fieldZones.size() == 9U &&
                                    cache.fieldKey == fieldKey;
    const int pupilSize = GetLensDiffEffectivePupilResolution(params.pupilResolution);
    const bool displayReady = !cudaPsfDebugNeedsDisplay(params.debugView) ||
                              cudaPsfDisplayReady(cache, pupilSize);
    const bool trimmedReady = !(cudaPsfNeedsCoreStructure(params) && cache.trimmedCoreStructure);
    const bool hostBinsReady = !cudaPsfDebugNeedsHostBins(params.debugView) || !cache.hostBinsDeferred;
    if (cache.valid && cache.key == key &&
        displayReady &&
        trimmedReady &&
        hostBinsReady &&
        ((!needFieldZones && cache.fieldZones.empty()) || canReuseFieldZones)) {
        return true;
    }

    if (needFieldZones && !LensDiffCudaBatchedFieldCacheEnabled()) {
        return buildPsfBankWithFieldBatchedFinalizeCuda(params,
                                                       cache,
                                                       fftPolicy,
                                                       requestedFftBackend,
                                                       vkfftStrict,
                                                       timing,
                                                       stream,
                                                       error);
    }

    CudaPsfBuildContext buildContext {};
    if (!buildPsfBankGlobalOnlyCuda(params,
                                    cache,
                                    &buildContext,
                                    fftPolicy,
                                    requestedFftBackend,
                                    vkfftStrict,
                                    timing,
                                    stream,
                                    error)) {
        return false;
    }
    if (!needFieldZones) {
        cache.fieldGridSize = 0;
        cache.fieldKey = {};
        cache.fieldZones.clear();
        return true;
    }

    LensDiffScopedTimer timer("cuda-field-zones");
    if (LensDiffCudaBatchedFieldCacheEnabled()) {
        if (!buildFieldZoneCachesBatchedCuda(params,
                                             &cache,
                                             &buildContext,
                                             fftPolicy,
                                             requestedFftBackend,
                                             vkfftStrict,
                                             timing,
                                             stream,
                                             error)) {
            return false;
        }
    } else if (!buildFieldZoneCachesLegacyCuda(params,
                                               &cache,
                                               &buildContext,
                                               fftPolicy,
                                               requestedFftBackend,
                                               vkfftStrict,
                                               timing,
                                               stream,
                                               error)) {
        return false;
    }
    return true;
}

} // namespace

bool MaterializeLensDiffCudaPsfBanks(LensDiffPsfBankCache& cache) {
    bool hasDeferred = cache.hostBinsDeferred;
    if (!hasDeferred) {
        for (const LensDiffFieldZoneCache& zone : cache.fieldZones) {
            if (zone.hostBinsDeferred) {
                hasDeferred = true;
                break;
            }
        }
    }
    auto materializeKernel = [](LensDiffKernel& kernel) -> bool {
        const CudaResidentKernelState* state = cudaResidentKernelState(kernel);
        if (state == nullptr) {
            return true;
        }
        if (state->ptr == nullptr || state->storage == nullptr) {
            return false;
        }
        if (kernel.values.size() != state->count) {
            kernel.values.resize(state->count);
        }
        if (state->count > 0 &&
            cudaMemcpy(kernel.values.data(),
                       state->ptr,
                       state->count * sizeof(float),
                       cudaMemcpyDeviceToHost) != cudaSuccess) {
            return false;
        }
        return true;
    };
    if (hasDeferred && cudaDeviceSynchronize() != cudaSuccess) {
        return false;
    }
    for (LensDiffPsfBin& bin : cache.bins) {
        if (!materializeKernel(bin.full) ||
            !materializeKernel(bin.core) ||
            !materializeKernel(bin.structure)) {
            return false;
        }
    }
    for (LensDiffFieldZoneCache& zone : cache.fieldZones) {
        for (LensDiffPsfBin& bin : zone.bins) {
            if (!materializeKernel(bin.full) ||
                !materializeKernel(bin.core) ||
                !materializeKernel(bin.structure)) {
                return false;
            }
        }
        zone.hostBinsDeferred = false;
    }
    cache.hostBinsDeferred = false;
    return true;
}

bool RunLensDiffCuda(const LensDiffRenderRequest& request,
                     const LensDiffParams& params,
                     LensDiffPsfBankCache& cache,
                     std::string* error) {
    if (!request.hostEnabledCudaRender) {
        if (error) {
            *error = "cuda-render-not-enabled-by-host";
        }
        return false;
    }
    if (request.src.data == nullptr || request.dst.data == nullptr) {
        if (error) {
            *error = "missing-source-or-destination-cuda-buffer";
        }
        return false;
    }

    // Hosts that enable CUDA render without supplying a stream still expect
    // synchronous completion before the render action returns. Use a stable
    // per-thread fallback stream (never destroyed while the process lives) so
    // stream-keyed scratch caches reuse the same keys across frames instead of
    // churning allocations, and synchronize before returning to the host.
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(request.cudaStream);
    struct FallbackStreamSync {
        cudaStream_t stream = nullptr;
        ~FallbackStreamSync() {
            if (stream != nullptr) {
                cudaStreamSynchronize(stream);
            }
        }
    } fallbackStreamSync;
    if (stream == nullptr) {
        struct ThreadFallbackStream {
            cudaStream_t stream = nullptr;
            bool ensure(std::string* streamError) {
                if (stream != nullptr) {
                    return true;
                }
                return checkCuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
                                 "cudaStreamCreate-internal",
                                 streamError);
            }
        };
        thread_local ThreadFallbackStream fallback;
        if (!fallback.ensure(error)) {
            return false;
        }
        stream = fallback.stream;
        fallbackStreamSync.stream = stream;
    }
    const bool legacyPipeline = LensDiffCudaLegacyPipelineEnabled();
    const bool validateField = LensDiffCudaFieldValidateEnabled();
    const bool useFrameWeightSpace = LensDiffCudaUseFrameWeightSpace();
    const bool stackedFieldEnabled = LensDiffCudaExperimentalStackedFieldEnabled(params.spectralMode);
    const CudaFftPolicy fftPolicy = LensDiffCudaFftPolicy();
    const CudaFftBackend requestedFftBackend = LensDiffCudaRequestedFftBackend();
    const bool vkfftStrict = LensDiffCudaVkFFTStrictEnabled();
    const CudaFftBackend globalRequestedFftBackend =
        resolveCudaFftBackendForSubsystem(CudaFftSubsystem::GlobalRender, requestedFftBackend, fftPolicy, nullptr);
    const CudaFftBackend psfRequestedFftBackend =
        resolveCudaFftBackendForSubsystem(CudaFftSubsystem::PsfBank, requestedFftBackend, fftPolicy, nullptr);
    const CudaFftBackend fieldRequestedFftBackend =
        resolveCudaFftBackendForSubsystem(CudaFftSubsystem::FieldRender, requestedFftBackend, fftPolicy, nullptr);
    const bool nonFieldExecution = !HasLensDiffFieldPhase(params);
    const bool persistentKernelCacheEnabled = nonFieldExecution || LensDiffCudaPersistentKernelCacheEnabled();
    // Release caches belonging to a previous optical shape before allocating
    // this frame's buffers. Explicit plugin shape-change notifications use the
    // request flag; direct backend callers are covered by the PSF/field key
    // comparison so stale geometry never accumulates.
    bool trimRequested = gLensDiffCudaCacheTrimRequested.exchange(false, std::memory_order_acq_rel);
    if (!trimRequested && cache.valid) {
        const LensDiffPsfBankKey currentKey = MakeLensDiffPsfBankKey(params);
        const LensDiffFieldKey currentFieldKey = MakeLensDiffFieldKey(params);
        if (!(cache.key == currentKey) || !(cache.fieldKey == currentFieldKey)) {
            trimRequested = true;
        }
    }
    if (trimRequested) {
        cudaPsfStatsPinnedScratch().release();
        cudaPsfCropPinnedScratch().release();
        cudaPsfHashPinnedScratch().release();
        trimPersistentCudaKernelSpectrumCache();
        trimPersistentCudaPlanRepository();
        lensDiffCudaVkFFTClearUnusedPlans();
        sharedCudaBufferPool().clear();
    }
    // Cache rollback-toggle environment reads once per render so hot per-zone
    // code does not call std::getenv repeatedly, while still honoring toggles
    // changed between renders (used by the runtime rollback harnesses).
    const bool splitFusedConfigEnabled = cudaSplitFusedEnabled();
    const char* vkfftR2CEnvConfig = std::getenv("LENSDIFF_CUDA_VKFFT_R2C");
    const bool vkfftR2CConfigEnabled =
        vkfftR2CEnvConfig == nullptr || std::strcmp(vkfftR2CEnvConfig, "0") != 0;
    // cuFFT plans are cached across frames for field renders too (the
    // VkFFT repository already was). Previously field frames rebuilt
    // every cufftMakePlanMany per frame unless
    // LENSDIFF_CUDA_PERSISTENT_PLANS was set.
    const bool persistentPlanRepositoryEnabled = true;
    CudaRenderTimingBreakdown timing {};
    PersistentCudaPlanRepository* planRepository = persistentPlanRepositoryEnabled ? &persistentCudaPlanRepository() : nullptr;
    timing.validationEnabled = validateField;
    timing.fieldWeightSpace = useFrameWeightSpace ? "frame" : "working";
    timing.fftPolicy = cudaFftPolicyName(fftPolicy);
    timing.fftRequested = cudaFftBackendName(requestedFftBackend);
    timing.fftEffective.clear();
    timing.globalFft.requested = cudaFftBackendName(globalRequestedFftBackend);
    timing.psfFft.requested = cudaFftBackendName(psfRequestedFftBackend);
    timing.fieldFft.requested = cudaFftBackendName(fieldRequestedFftBackend);
    auto timeCall = [&](double& accumulator, auto&& fn) {
        const auto start = std::chrono::steady_clock::now();
        auto result = fn();
        accumulator += std::chrono::duration_cast<std::chrono::duration<double, std::milli>>(
                           std::chrono::steady_clock::now() - start)
                           .count();
        return result;
    };
    auto logTimingBreakdown = [&]() {
        if (!LensDiffTimingEnabled()) {
            return;
        }
        LogLensDiffTimingStage(
            "cuda-stage-psf-bank",
            timing.psfBankMs,
            "legacy=" + std::to_string(legacyPipeline ? 1 : 0) +
                ",policy=" + timing.fftPolicy +
                ",requested=" + timing.psfFft.requested +
                ",effective=" + timing.psfFft.effective +
                ",cufftPlanHits=" + std::to_string(timing.psfFft.cufftPlanCacheHits) +
                ",cufftPlanMisses=" + std::to_string(timing.psfFft.cufftPlanCacheMisses) +
                ",vkfftPlanHits=" + std::to_string(timing.psfFft.vkfftPlanCacheHits) +
                ",vkfftPlanMisses=" + std::to_string(timing.psfFft.vkfftPlanCacheMisses) +
                ",vkfftInitMs=" + std::to_string(timing.psfFft.vkfftCompileInitMs) +
                ",maxWorkBytes=" + std::to_string(static_cast<unsigned long long>(timing.psfFft.maxPlanWorkBytes)) +
                (timing.psfFft.fallback.empty() ? std::string() : ",fallback=" + timing.psfFft.fallback));
        LogLensDiffTimingStage(
            "cuda-stage-source-fft",
            timing.sourceFftMs,
            "rgbHits=" + std::to_string(timing.rgbSourceCacheHits) +
                ",rgbMisses=" + std::to_string(timing.rgbSourceCacheMisses) +
                ",scalarHits=" + std::to_string(timing.scalarSourceCacheHits) +
                ",scalarMisses=" + std::to_string(timing.scalarSourceCacheMisses));
        LogLensDiffTimingStage(
            "cuda-stage-kernel-fft",
            timing.kernelFftMs,
            "hits=" + std::to_string(timing.kernelCacheHits) +
                ",misses=" + std::to_string(timing.kernelCacheMisses) +
                ",cufftPlanHits=" + std::to_string(timing.cufftPlanCacheHits) +
                ",cufftPlanMisses=" + std::to_string(timing.cufftPlanCacheMisses) +
                ",vkfftPlanHits=" + std::to_string(timing.vkfftPlanCacheHits) +
                ",vkfftPlanMisses=" + std::to_string(timing.vkfftPlanCacheMisses) +
                ",vkfftInitMs=" + std::to_string(timing.vkfftCompileInitMs) +
                ",maxWorkBytes=" + std::to_string(static_cast<unsigned long long>(timing.maxPlanWorkBytes)) +
                ",policy=" + timing.fftPolicy +
                ",requested=" + timing.globalFft.requested +
                ",effective=" + timing.globalFft.effective +
                (timing.globalFft.fallback.empty() ? std::string() : ",fallback=" + timing.globalFft.fallback));
        LogLensDiffTimingStage("cuda-stage-convolution", timing.convolutionMs);
        LogLensDiffTimingStage(
            "cuda-stage-field-zones",
            timing.fieldZonesMs,
            "legacy=" + std::to_string(legacyPipeline ? 1 : 0) +
                ",batchDepth=" + std::to_string(timing.fieldZoneBatchDepth) +
                ",hostSyncs=" + std::to_string(timing.hostSyncCount) +
                ",branch=" + timing.fieldBranch +
                ",weightSpace=" + timing.fieldWeightSpace +
                ",policy=" + timing.fftPolicy +
                ",requested=" + timing.fieldFft.requested +
                ",effective=" + timing.fieldFft.effective +
                ",cufftPlanHits=" + std::to_string(timing.fieldFft.cufftPlanCacheHits) +
                ",cufftPlanMisses=" + std::to_string(timing.fieldFft.cufftPlanCacheMisses) +
                ",vkfftPlanHits=" + std::to_string(timing.fieldFft.vkfftPlanCacheHits) +
                ",vkfftPlanMisses=" + std::to_string(timing.fieldFft.vkfftPlanCacheMisses) +
                ",vkfftInitMs=" + std::to_string(timing.fieldFft.vkfftCompileInitMs) +
                ",maxWorkBytes=" + std::to_string(static_cast<unsigned long long>(timing.fieldFft.maxPlanWorkBytes)) +
                (timing.fieldFft.fallback.empty() ? std::string() : ",fallback=" + timing.fieldFft.fallback) +
                ",fieldKeyHash=" + std::to_string(static_cast<unsigned long long>(timing.fieldKeyHash)) +
                ",psfKeyHash=" + std::to_string(static_cast<unsigned long long>(timing.psfKeyHash)) +
                ",scratchEstimate=" + std::to_string(static_cast<unsigned long long>(timing.fieldScratchEstimateBytes)) +
                ",frameBounds=(" + std::to_string(request.frameBounds.x1) + "," + std::to_string(request.frameBounds.y1) +
                    ")-(" + std::to_string(request.frameBounds.x2) + "," + std::to_string(request.frameBounds.y2) + ")");
        LogLensDiffTimingStage("cuda-stage-scatter", timing.scatterMs);
        LogLensDiffTimingStage("cuda-stage-creative-fringe", timing.creativeFringeMs);
        LogLensDiffTimingStage("cuda-stage-native-resample", timing.nativeResampleMs);
        LogLensDiffTimingStage("cuda-stage-composite", timing.compositeMs);
        LogLensDiffTimingStage("cuda-stage-output-copy", timing.outputCopyMs);
        if (timing.validationEnabled && timing.validationRan) {
            LogLensDiffTimingStage(
                "cuda-stage-field-validation",
                timing.validationMs,
                "referenceLegacy=" + std::to_string(timing.validationReferenceLegacy ? 1 : 0) +
                    ",effectMaxAbs=" + std::to_string(timing.validationEffectMaxAbs) +
                    ",coreMaxAbs=" + std::to_string(timing.validationCoreMaxAbs) +
                    ",structureMaxAbs=" + std::to_string(timing.validationStructureMaxAbs) +
                    (timing.validationNote.empty() ? std::string() : ("," + timing.validationNote)));
        }
    };
    if (!timeCall(timing.psfBankMs, [&] {
            return ensurePsfBankCuda(params, cache, fftPolicy, requestedFftBackend, vkfftStrict, &timing, stream, error);
        })) {
        return false;
    }
    const LensDiffSpectrumConfig spectrumConfig = BuildLensDiffSpectrumConfig(params, cache.bins);

    const int nativeWidth = request.src.bounds.width();
    const int nativeHeight = request.src.bounds.height();
    const std::size_t nativePixelCount = static_cast<std::size_t>(nativeWidth) * nativeHeight;
    const double workingScale = ResolveLensDiffEffectWorkingScale(params);
    const bool resolutionAwareActive = params.resolutionAware && std::abs(workingScale - 1.0) > 1e-6;
    const int width = resolutionAwareActive ? std::max(1, static_cast<int>(std::lround(nativeWidth * workingScale))) : nativeWidth;
    const int height = resolutionAwareActive ? std::max(1, static_cast<int>(std::lround(nativeHeight * workingScale))) : nativeHeight;
    const std::size_t pixelCount = static_cast<std::size_t>(width) * height;
    const std::size_t srcRowFloats = static_cast<std::size_t>(request.src.rowBytes) / sizeof(float);
    const int inputTransfer = static_cast<int>(params.inputTransfer);
    const LensDiffImageRect fieldFrameBounds =
        useFrameWeightSpace
            ? ((request.frameBounds.width() > 0 && request.frameBounds.height() > 0) ? request.frameBounds : request.src.bounds)
            : LensDiffImageRect {0, 0, width, height};
    const int fieldTileOriginX = useFrameWeightSpace ? request.src.bounds.x1 : 0;
    const int fieldTileOriginY = useFrameWeightSpace ? request.src.bounds.y1 : 0;
    const int fieldFrameX1 = fieldFrameBounds.x1;
    const int fieldFrameY1 = fieldFrameBounds.y1;
    const int fieldFrameWidth = std::max(1, fieldFrameBounds.width());
    const int fieldFrameHeight = std::max(1, fieldFrameBounds.height());
    timing.fieldKeyHash = diagnosticFieldKeyHash(cache.fieldKey);
    timing.psfKeyHash = diagnosticPsfKeyHash(cache.key);

    const bool staticDebug = params.debugView == LensDiffDebugView::Pupil ||
                             params.debugView == LensDiffDebugView::Psf ||
                             params.debugView == LensDiffDebugView::Otf ||
                             params.debugView == LensDiffDebugView::Phase ||
                             params.debugView == LensDiffDebugView::PhaseEdge ||
                             params.debugView == LensDiffDebugView::FieldPsf ||
                             params.debugView == LensDiffDebugView::ChromaticSplit;
    if (staticDebug) {
        PackedHostImage debugImage;
        if (!createStaticDebugImage(params, cache, nativeWidth, nativeHeight, &debugImage)) {
            if (error) *error = "failed-to-build-static-debug-image";
            return false;
        }
        return copyPackedToDestination(request, debugImage.pixels.data(), debugImage.width, debugImage.height, stream, cudaMemcpyHostToDevice, error);
    }

    DeviceBuffer<float> nativeSrcR;
    DeviceBuffer<float> nativeSrcG;
    DeviceBuffer<float> nativeSrcB;
    DeviceBuffer<float> nativeSrcA;
    DeviceBuffer<float> srcR;
    DeviceBuffer<float> srcG;
    DeviceBuffer<float> srcB;
    DeviceBuffer<float> selectionMask;
    DeviceBuffer<float> driver;
    DeviceBuffer<float> redistributedR;
    DeviceBuffer<float> redistributedG;
    DeviceBuffer<float> redistributedB;
    DeviceBuffer<float> redistributedDriver;
    DeviceBuffer<float> packedOutput;
    const bool energyPreserve = params.energyMode == LensDiffEnergyMode::Preserve;
    DeviceBuffer<float> inputEnergy;
    DeviceBuffer<float> effectEnergy;
    DeviceBuffer<float> preserveScale;
    bool effectEnergyFused = false;
    const bool selectionDebug = params.debugView == LensDiffDebugView::Selection;

    if (!nativeSrcR.allocate(nativePixelCount) || !nativeSrcG.allocate(nativePixelCount) ||
        !nativeSrcB.allocate(nativePixelCount) || !nativeSrcA.allocate(nativePixelCount) ||
        !packedOutput.allocate(nativePixelCount * 4U) ||
        (resolutionAwareActive && (!srcR.allocate(pixelCount) || !srcG.allocate(pixelCount) || !srcB.allocate(pixelCount))) ||
        (selectionDebug && (!selectionMask.allocate(pixelCount) || !driver.allocate(pixelCount))) ||
        !redistributedR.allocate(pixelCount) || !redistributedG.allocate(pixelCount) || !redistributedB.allocate(pixelCount) ||
        !redistributedDriver.allocate(pixelCount) ||
        (energyPreserve && (!inputEnergy.allocate(1) || !effectEnergy.allocate(1) || !preserveScale.allocate(1)))) {
        if (error) *error = "cuda-alloc-base-images";
        return false;
    }

    dim3 block2d(16, 16);
    dim3 grid2d((width + block2d.x - 1) / block2d.x, (height + block2d.y - 1) / block2d.y);
    dim3 nativeGrid2d((nativeWidth + block2d.x - 1) / block2d.x, (nativeHeight + block2d.y - 1) / block2d.y);
    const int flatBlock = 256;
    const int flatGrid = static_cast<int>((pixelCount + flatBlock - 1) / flatBlock);
    const int nativeFlatGrid = static_cast<int>((nativePixelCount + flatBlock - 1) / flatBlock);
    const float* srcDevice = static_cast<const float*>(request.src.data);

    const float redistributionScale = 1.0f - static_cast<float>(std::clamp(params.corePreserve, 0.0, 1.0));
    const bool fusedNativeSelection = !resolutionAwareActive && !selectionDebug;
    if (fusedNativeSelection) {
        if (energyPreserve &&
            (!checkCuda(cudaMemsetAsync(inputEnergy.ptr, 0, sizeof(float), stream),
                        "cudaMemsetAsync-input-energy", error) ||
             !checkCuda(cudaMemsetAsync(effectEnergy.ptr, 0, sizeof(float), stream),
                        "cudaMemsetAsync-effect-energy", error))) {
            return false;
        }
        packDecodeAndRedistributeKernel<<<nativeGrid2d, block2d, 0, stream>>>(
            srcDevice,
            srcRowFloats,
            nativeWidth,
            nativeHeight,
            inputTransfer,
            params.extractionMode == LensDiffExtractionMode::Luma ? 1 : 0,
            static_cast<float>(params.threshold),
            static_cast<float>(std::max(0.01, params.softnessStops)),
            static_cast<float>(std::max(0.0, params.pointEmphasis)),
            redistributionScale,
            nativeSrcR.ptr,
            nativeSrcG.ptr,
            nativeSrcB.ptr,
            nativeSrcA.ptr,
            redistributedR.ptr,
            redistributedG.ptr,
            redistributedB.ptr,
            redistributedDriver.ptr,
            energyPreserve ? inputEnergy.ptr : nullptr);
        if (!checkCuda(cudaGetLastError(), "packDecodeAndRedistributeKernel", error)) {
            return false;
        }
    } else {
        packDecodeKernel<<<nativeGrid2d, block2d, 0, stream>>>(srcDevice,
                                                                srcRowFloats,
                                                                nativeWidth,
                                                                nativeHeight,
                                                                inputTransfer,
                                                                nativeSrcR.ptr,
                                                                nativeSrcG.ptr,
                                                                nativeSrcB.ptr,
                                                                nativeSrcA.ptr);
        if (!checkCuda(cudaGetLastError(), "packDecodeKernel", error)) {
            return false;
        }

        const DeviceBuffer<float>* effectSrcR = &nativeSrcR;
        const DeviceBuffer<float>* effectSrcG = &nativeSrcG;
        const DeviceBuffer<float>* effectSrcB = &nativeSrcB;
        if (resolutionAwareActive) {
            resamplePlaneKernel<<<grid2d, block2d, 0, stream>>>(nativeSrcR.ptr, nativeWidth, nativeHeight, srcR.ptr, width, height);
            resamplePlaneKernel<<<grid2d, block2d, 0, stream>>>(nativeSrcG.ptr, nativeWidth, nativeHeight, srcG.ptr, width, height);
            resamplePlaneKernel<<<grid2d, block2d, 0, stream>>>(nativeSrcB.ptr, nativeWidth, nativeHeight, srcB.ptr, width, height);
            if (!checkCuda(cudaGetLastError(), "resamplePlaneKernel-src", error)) {
                return false;
            }
            effectSrcR = &srcR;
            effectSrcG = &srcG;
            effectSrcB = &srcB;
        }

        if (selectionDebug) {
            buildSelectionKernel<<<grid2d, block2d, 0, stream>>>(effectSrcR->ptr,
                                                                  effectSrcG->ptr,
                                                                  effectSrcB->ptr,
                                                                  width,
                                                                  height,
                                                                  params.extractionMode == LensDiffExtractionMode::Luma ? 1 : 0,
                                                                  static_cast<float>(params.threshold),
                                                                  static_cast<float>(std::max(0.01, params.softnessStops)),
                                                                  static_cast<float>(std::max(0.0, params.pointEmphasis)),
                                                                  selectionMask.ptr,
                                                                  driver.ptr);
            if (!checkCuda(cudaGetLastError(), "buildSelectionKernel", error)) {
                return false;
            }
            if (resolutionAwareActive) {
                DeviceBuffer<float> selectionMaskDisplay;
                if (!selectionMaskDisplay.allocate(nativePixelCount)) {
                    if (error) *error = "cuda-alloc-selection-display";
                    return false;
                }
                resamplePlaneKernel<<<nativeGrid2d, block2d, 0, stream>>>(selectionMask.ptr,
                                                                           width,
                                                                           height,
                                                                           selectionMaskDisplay.ptr,
                                                                           nativeWidth,
                                                                           nativeHeight);
                if (!checkCuda(cudaGetLastError(), "resamplePlaneKernel-selection-display", error)) {
                    return false;
                }
                packGrayDebugKernel<<<nativeFlatGrid, flatBlock, 0, stream>>>(selectionMaskDisplay.ptr, nativePixelCount, packedOutput.ptr);
            } else {
                packGrayDebugKernel<<<flatGrid, flatBlock, 0, stream>>>(selectionMask.ptr, pixelCount, packedOutput.ptr);
            }
            if (!checkCuda(cudaGetLastError(), "packGrayDebugKernel-selection", error)) {
                return false;
            }
            return copyPackedToDestination(request, packedOutput.ptr, nativeWidth, nativeHeight, stream, cudaMemcpyDeviceToDevice, error);
        }

        if (energyPreserve &&
            (!checkCuda(cudaMemsetAsync(inputEnergy.ptr, 0, sizeof(float), stream),
                        "cudaMemsetAsync-input-energy", error) ||
             !checkCuda(cudaMemsetAsync(effectEnergy.ptr, 0, sizeof(float), stream),
                        "cudaMemsetAsync-effect-energy", error))) {
            return false;
        }
        buildSelectionAndRedistributeKernel<<<flatGrid, flatBlock, 0, stream>>>(effectSrcR->ptr,
                                                                               effectSrcG->ptr,
                                                                               effectSrcB->ptr,
                                                                               width,
                                                                               height,
                                                                               params.extractionMode == LensDiffExtractionMode::Luma ? 1 : 0,
                                                                               static_cast<float>(params.threshold),
                                                                               static_cast<float>(std::max(0.01, params.softnessStops)),
                                                                               static_cast<float>(std::max(0.0, params.pointEmphasis)),
                                                                               redistributionScale,
                                                                               redistributedR.ptr,
                                                                               redistributedG.ptr,
                                                                               redistributedB.ptr,
                                                                               redistributedDriver.ptr,
                                                                               energyPreserve ? inputEnergy.ptr : nullptr);
        if (!checkCuda(cudaGetLastError(), "buildSelectionAndRedistributeKernel", error)) {
            return false;
        }
    }

    const bool splitMode = params.lookMode == LensDiffLookMode::Split;
    const bool needCore = splitMode || params.debugView == LensDiffDebugView::Core;
    const bool needStructure = splitMode || params.debugView == LensDiffDebugView::Structure;
    const bool splitFusedEffectOnly =
        splitMode && params.debugView == LensDiffDebugView::Final &&
        !legacyPipeline && !validateField &&
        !cudaDebugEnvEnabled("LENSDIFF_CUDA_LEGACY_ZONE_ACCUM") &&
        params.spectralMode != LensDiffSpectralMode::Mono &&
        cache.fieldGridSize == 3 && cache.fieldZones.size() == 9U &&
        fieldRequestedFftBackend == CudaFftBackend::VkFFT && vkfftR2CConfigEnabled &&
        splitFusedConfigEnabled;
    auto allocatePlaneSetCount = [&](PlaneSet& set, std::size_t count) -> bool {
        return set.r.allocate(count) && set.g.allocate(count) && set.b.allocate(count);
    };
    auto allocatePlaneSet = [&](PlaneSet& set) -> bool {
        return allocatePlaneSetCount(set, pixelCount);
    };
    auto clearPlaneSet = [&](PlaneSet& set, const char* stage) -> bool {
        return checkCuda(cudaMemsetAsync(set.r.ptr, 0, pixelCount * sizeof(float), stream), stage, error) &&
               checkCuda(cudaMemsetAsync(set.g.ptr, 0, pixelCount * sizeof(float), stream), stage, error) &&
               checkCuda(cudaMemsetAsync(set.b.ptr, 0, pixelCount * sizeof(float), stream), stage, error);
    };
    auto copyPlaneSet = [&](const PlaneSet& src, PlaneSet& dst, const char* stage) -> bool {
        return checkCuda(cudaMemcpyAsync(dst.r.ptr, src.r.ptr, pixelCount * sizeof(float), cudaMemcpyDeviceToDevice, stream), stage, error) &&
               checkCuda(cudaMemcpyAsync(dst.g.ptr, src.g.ptr, pixelCount * sizeof(float), cudaMemcpyDeviceToDevice, stream), stage, error) &&
               checkCuda(cudaMemcpyAsync(dst.b.ptr, src.b.ptr, pixelCount * sizeof(float), cudaMemcpyDeviceToDevice, stream), stage, error);
    };
    auto allocateNativePlaneSet = [&](PlaneSet& set) -> bool {
        return set.r.allocate(nativePixelCount) && set.g.allocate(nativePixelCount) && set.b.allocate(nativePixelCount);
    };
    auto resamplePlaneToNative = [&](const DeviceBuffer<float>& srcPlane,
                                     DeviceBuffer<float>& dstPlane,
                                     const char* stage) -> bool {
        if (!dstPlane.allocate(nativePixelCount)) {
            if (error) *error = stage;
            return false;
        }
        resamplePlaneKernel<<<nativeGrid2d, block2d, 0, stream>>>(srcPlane.ptr, width, height, dstPlane.ptr, nativeWidth, nativeHeight);
        return checkCuda(cudaGetLastError(), stage, error);
    };
    auto resamplePlaneSetToNative = [&](const PlaneSet& srcSet,
                                        PlaneSet& dstSet,
                                        const char* stage) -> bool {
        if (!allocateNativePlaneSet(dstSet)) {
            if (error) *error = stage;
            return false;
        }
        return resamplePlaneToNative(srcSet.r, dstSet.r, stage) &&
               resamplePlaneToNative(srcSet.g, dstSet.g, stage) &&
               resamplePlaneToNative(srcSet.b, dstSet.b, stage);
    };
    std::unordered_map<std::string, DeviceBuffer<cufftComplex>> rgbSourceSpectrumCache;
    std::unordered_map<std::string, DeviceBuffer<cufftComplex>> rgbSourceStackCache;
    std::unordered_map<std::string, DeviceBuffer<cufftComplex>> kernelSpectrumStackCache;
    std::unordered_map<std::string, DeviceBuffer<cufftComplex>> scalarSourceSpectrumCache;
    // Persistent driver spectra across frames, keyed by namespace +
    // padded dims. A hit requires the same source pointer and a
    // matching sampled-content fingerprint, so a host-reused buffer
    // with new frame content recomputes instead of going stale.
    struct PersistentDriverSpectrumEntry {
        std::shared_ptr<DeviceBuffer<cufftComplex>> spectrum;
        std::uint64_t fingerprint = 0;
        const float* sourcePtr = nullptr;
        std::uint64_t stamp = 0;
    };
    static std::mutex persistentDriverSpectrumMutex;
    static std::unordered_map<std::string, PersistentDriverSpectrumEntry> persistentDriverSpectrumCache;
    static std::size_t persistentDriverSpectrumBytes = 0;
    static std::uint64_t persistentDriverSpectrumStamp = 0;
    // Keeps persistent driver spectra alive for the full render even if
    // another thread evicts/clears the shared cache mid-frame.
    std::vector<std::shared_ptr<DeviceBuffer<cufftComplex>>> persistentDriverSpectrumKeepAlive;
    auto retainPersistentDriverSpectrum =
        [&](const std::shared_ptr<DeviceBuffer<cufftComplex>>& spectrum) -> DeviceBuffer<cufftComplex>* {
            if (!spectrum) {
                return nullptr;
            }
            DeviceBuffer<cufftComplex>* ptr = spectrum.get();
            persistentDriverSpectrumKeepAlive.push_back(spectrum);
            return ptr;
        };
    auto storePersistentDriverSpectrumLocked =
        [&](auto& cache,
            std::size_t& cacheBytes,
            std::uint64_t& stampCounter,
            const std::string& key,
            const std::shared_ptr<DeviceBuffer<cufftComplex>>& spectrum,
            std::uint64_t fingerprint,
            const float* sourcePtr,
            std::size_t budget) -> bool {
            if (!spectrum || spectrum->ptr == nullptr) {
                return false;
            }
            const std::size_t bytes = spectrum->count * sizeof(cufftComplex);
            auto existing = cache.find(key);
            if (existing != cache.end()) {
                cacheBytes -= existing->second.spectrum
                    ? existing->second.spectrum->count * sizeof(cufftComplex)
                    : 0;
                cache.erase(existing);
            }
            while (!cache.empty() && cacheBytes + bytes > budget) {
                auto oldest = cache.end();
                for (auto it = cache.begin(); it != cache.end(); ++it) {
                    if (oldest == cache.end() || it->second.stamp < oldest->second.stamp) {
                        oldest = it;
                    }
                }
                if (oldest == cache.end()) {
                    break;
                }
                cacheBytes -= oldest->second.spectrum
                    ? oldest->second.spectrum->count * sizeof(cufftComplex)
                    : 0;
                cache.erase(oldest);
            }
            if (cacheBytes + bytes > budget) {
                return false;
            }
            PersistentDriverSpectrumEntry entry;
            entry.spectrum = spectrum;
            entry.fingerprint = fingerprint;
            entry.sourcePtr = sourcePtr;
            entry.stamp = ++stampCounter;
            cache.emplace(key, std::move(entry));
            cacheBytes += bytes;
            return true;
        };
    std::unordered_map<std::string, std::shared_ptr<DeviceBuffer<cufftComplex>>> kernelSpectrumCache;
    // Persistent across renders (static): the stack is hundreds of MiB,
    // so rebuilding it every frame dominated the stacked field path.
    // Bounded at 3 GiB with oldest-first eviction.
    static std::mutex persistentFieldKernelStackMutex;
    static std::unordered_map<std::string, std::shared_ptr<FieldZoneSpectrumStacks>>
        persistentFieldKernelStackCache;
    static std::size_t persistentFieldKernelStackBytes = 0;
    static std::uint64_t persistentFieldKernelStackStamp = 0;
    std::vector<std::shared_ptr<FieldZoneSpectrumStacks>> persistentFieldKernelStackKeepAlive;
    // Keys of (effect x bin) kernel stacks whose contents are already
    // filled in their getComplexScratch buffer for this PSF/field key.
    static std::unordered_set<std::string> spectralKernelStackBuiltKeys;
    // Half-width (cuFFT R2C) kernel spectra, keyed by kernel pointer.
    static std::mutex r2cKernelSpectrumMutex;
    static std::unordered_map<std::string, std::shared_ptr<DeviceBuffer<cufftComplex>>> r2cKernelSpectrumCache;
    static std::unordered_map<std::string, std::uint64_t> r2cKernelSpectrumStamps;
    static std::size_t r2cKernelSpectrumBytes = 0;
    static std::unordered_set<std::string> r2cKernelStackBuiltKeys;
    struct CufftR2CPlanCacheEntry {
        cufftHandle handle = 0;
        std::mutex useMutex;

        ~CufftR2CPlanCacheEntry() {
            if (handle != 0) {
                cufftDestroy(handle);
                handle = 0;
            }
        }
    };
    static std::unordered_map<std::string, std::shared_ptr<CufftR2CPlanCacheEntry>> r2cPlanCache;
    static std::unordered_map<std::string, std::shared_ptr<CufftR2CPlanCacheEntry>> c2rPlanCache;
    static std::unordered_map<std::string, PersistentDriverSpectrumEntry> r2cDriverSpectrumCache;
    static std::size_t r2cDriverSpectrumBytes = 0;
    // Half-width (VkFFT R2C) kernel spectra and driver spectra, keyed
    // like the cuFFT R2C caches but with a ":vkfft" suffix.
    static std::unordered_map<std::string, std::shared_ptr<DeviceBuffer<cufftComplex>>> vkfftR2CKernelSpectrumCache;
    static std::unordered_map<std::string, std::uint64_t> vkfftR2CKernelSpectrumStamps;
    static std::size_t vkfftR2CKernelSpectrumBytes = 0;
    static std::unordered_set<std::string> vkfftR2CKernelStackBuiltKeys;
    // Content key currently stored in each stable VkFFT R2C kernel-stack
    // scratch slot (per field zone). Keeps the giant stack buffers resident
    // across optics edits and rebuilds their contents in place instead of
    // reallocating ~2.4 GiB per edit.
    static std::unordered_map<std::string, std::string> vkfftR2CStackSlotContent;
    static std::unordered_map<std::string, PersistentDriverSpectrumEntry> vkfftR2CDriverSpectrumCache;
    static std::size_t vkfftR2CDriverSpectrumBytes = 0;
    std::unordered_map<std::string, DeviceBuffer<cufftComplex>> fieldReplicatedSpectrumCache;
    // Persistent across renders: these hold the multi-hundred-MiB
    // convolution stacks, and re-allocating them every frame cost
    // ~50 ms of cudaMalloc time in the stacked field path. Bounded with
    // generation-aware oldest-first eviction so parameter sweeps (new
    // padded dims / PSF hashes every edit) cannot accumulate GPU memory.
    static std::mutex scratchCacheMutex;
    static std::unordered_set<std::uint64_t> activeScratchGenerations;
    static std::unordered_map<std::string, CudaScratchEntry<cufftComplex>> complexScratchCache;
    static std::unordered_map<std::string, CudaScratchEntry<float>> floatScratchCache;
    static std::unordered_map<std::string, CudaPlaneSetScratchEntry> planeSetScratchCache;
    static std::size_t complexScratchBytes = 0;
    static std::size_t floatScratchBytes = 0;
    static std::size_t planeSetScratchBytes = 0;
    static std::uint64_t scratchCacheGeneration = 0;
    static std::uint64_t scratchCacheStamp = 0;
    std::uint64_t currentScratchGeneration = 0;
    {
        std::lock_guard<std::mutex> lock(scratchCacheMutex);
        if (++scratchCacheGeneration == 0) {
            ++scratchCacheGeneration;
        }
        currentScratchGeneration = scratchCacheGeneration;
        activeScratchGenerations.insert(currentScratchGeneration);
    }
    std::shared_ptr<void> scratchRenderGuard(
        reinterpret_cast<void*>(1),
        [currentScratchGeneration](void*) {
            std::lock_guard<std::mutex> lock(scratchCacheMutex);
            activeScratchGenerations.erase(currentScratchGeneration);
        });
    if (trimRequested) {
        {
            std::lock_guard<std::mutex> lock(persistentDriverSpectrumMutex);
            persistentDriverSpectrumCache.clear();
            persistentDriverSpectrumBytes = 0;
        }
        {
            std::lock_guard<std::mutex> lock(persistentFieldKernelStackMutex);
            persistentFieldKernelStackCache.clear();
            persistentFieldKernelStackBytes = 0;
            spectralKernelStackBuiltKeys.clear();
        }
        {
            std::lock_guard<std::mutex> lock(r2cKernelSpectrumMutex);
            r2cKernelSpectrumCache.clear();
            r2cKernelSpectrumStamps.clear();
            r2cKernelSpectrumBytes = 0;
            r2cKernelStackBuiltKeys.clear();
            r2cPlanCache.clear();
            c2rPlanCache.clear();
            r2cDriverSpectrumCache.clear();
            r2cDriverSpectrumBytes = 0;
            vkfftR2CKernelSpectrumCache.clear();
            vkfftR2CKernelSpectrumStamps.clear();
            vkfftR2CKernelSpectrumBytes = 0;
            vkfftR2CKernelStackBuiltKeys.clear();
            vkfftR2CStackSlotContent.clear();
            vkfftR2CDriverSpectrumCache.clear();
            vkfftR2CDriverSpectrumBytes = 0;
        }
        {
            std::lock_guard<std::mutex> lock(scratchCacheMutex);
            auto evictInactiveScratch = [&](auto& cache, std::size_t& totalBytes) {
                for (auto it = cache.begin(); it != cache.end();) {
                    const bool active =
                        it->second.generation != 0 &&
                        activeScratchGenerations.find(it->second.generation) !=
                            activeScratchGenerations.end();
                    if (active) {
                        ++it;
                        continue;
                    }
                    totalBytes = totalBytes >= it->second.bytes
                        ? totalBytes - it->second.bytes
                        : 0;
                    it = cache.erase(it);
                }
            };
            evictInactiveScratch(complexScratchCache, complexScratchBytes);
            evictInactiveScratch(floatScratchCache, floatScratchBytes);
            evictInactiveScratch(planeSetScratchCache, planeSetScratchBytes);
        }
        sharedCudaBufferPool().clear();
    }
    // Complex scratch holds the per-zone kernel stacks; at 4K a 9-zone
    // physical field render needs 9 * ~256 MiB (~2.3 GiB), while split
    // mode builds Core+Structure stacks for ~4.5 GiB. Default holds one
    // mode's full set (split fits with ~500 MiB headroom) without forcing
    // both Physical and Split sets to stay resident at once; mode switches
    // evict the old set through the bounded buffer pool, whose large-block
    // exclusion prevents 256-513 MiB stack blocks from clogging the small
    // plane reuse lists. Constrained systems can lower the budgets further
    // through the existing env knobs.
    std::size_t kScratchCacheBudgetBytes = 1536ULL * 1024ULL * 1024ULL;
    std::size_t kComplexScratchBudgetBytes = 5120ULL * 1024ULL * 1024ULL;
    std::size_t kDriverSpectrumBudgetBytes = 512ULL * 1024ULL * 1024ULL;
    bool explicitDriverBudget = false;
    if (const char* driverBudgetEnv = std::getenv("LENSDIFF_CUDA_DRIVER_SPECTRUM_CACHE_MB")) {
        const int driverBudgetMb = std::atoi(driverBudgetEnv);
        if (driverBudgetMb > 0) {
            kDriverSpectrumBudgetBytes =
                static_cast<std::size_t>(driverBudgetMb) * 1024ULL * 1024ULL;
            explicitDriverBudget = true;
        }
    }
    if (!explicitDriverBudget) {
        const std::size_t totalDeviceBytes = cudaCurrentDeviceTotalMemoryBytes();
        if (totalDeviceBytes > 0) {
            const std::size_t driverAutoCap = std::max<std::size_t>(
                128ULL * 1024ULL * 1024ULL, totalDeviceBytes / 16ULL);
            kDriverSpectrumBudgetBytes = std::min(kDriverSpectrumBudgetBytes, driverAutoCap);
        }
    }
    bool explicitComplexBudget = false;
    if (const char* scratchBudgetEnv = std::getenv("LENSDIFF_CUDA_SCRATCH_CACHE_MB")) {
        if (const int scratchBudgetMb = std::atoi(scratchBudgetEnv); scratchBudgetMb > 0) {
            kScratchCacheBudgetBytes =
                static_cast<std::size_t>(scratchBudgetMb) * 1024ULL * 1024ULL;
            kComplexScratchBudgetBytes = kScratchCacheBudgetBytes;
            explicitComplexBudget = true;
        }
    }
    if (const char* complexBudgetEnv = std::getenv("LENSDIFF_CUDA_COMPLEX_SCRATCH_MB")) {
        if (const int complexBudgetMb = std::atoi(complexBudgetEnv); complexBudgetMb > 0) {
            kComplexScratchBudgetBytes =
                static_cast<std::size_t>(complexBudgetMb) * 1024ULL * 1024ULL;
            explicitComplexBudget = true;
        }
    }
    if (!explicitComplexBudget) {
        const std::size_t totalDeviceBytes = cudaCurrentDeviceTotalMemoryBytes();
        if (totalDeviceBytes > 0) {
            // Keep large FFT stack retention to roughly one third of VRAM
            // on smaller cards; the zone-stack slot ring below then caps
            // peak stack memory to the same budget instead of requiring
            // all nine zone stacks at once.
            const std::size_t autoCap = std::max<std::size_t>(
                256ULL * 1024ULL * 1024ULL, totalDeviceBytes / 3ULL);
            kComplexScratchBudgetBytes = std::min(kComplexScratchBudgetBytes, autoCap);
        }
    }
    static std::uint64_t r2cKernelSpectrumStamp = 0;
    constexpr std::size_t kR2CKernelSpectrumBudgetBytes = 1536ULL * 1024ULL * 1024ULL;
    std::unordered_map<std::string, SpectralPlaneSet> spectralPlaneScratchCache;
    std::unordered_map<std::string, DeviceBuffer<cufftComplex>> fieldRgbTripletSpectrumCache;
    const FieldZoneBatchPlan fieldPlan = buildFieldZoneBatchPlan(cache);
    const std::string globalCacheNamespace = cudaFftCacheNamespace(CudaFftSubsystem::GlobalRender, globalRequestedFftBackend);
    const std::string fieldCacheNamespace = cudaFftCacheNamespace(CudaFftSubsystem::FieldRender, fieldRequestedFftBackend);
    auto sourceSpectrumCacheKey = [&](const std::string& cacheNamespace,
                                      const void* ptr,
                                      int paddedWidth,
                                      int paddedHeight,
                                      int channels) {
        return cacheNamespace + ":" +
               std::to_string(reinterpret_cast<std::uintptr_t>(ptr)) + ":" +
               std::to_string(paddedWidth) + "x" + std::to_string(paddedHeight) +
               ":" + std::to_string(channels);
    };
    auto windowSourceSpectrumCacheKey = [&](const std::string& cacheNamespace,
                                            const void* ptr,
                                            int windowX,
                                            int windowY,
                                            int windowWidth,
                                            int windowHeight,
                                            int paddedWidth,
                                            int paddedHeight,
                                            int channels) {
        return cacheNamespace + ":" +
               std::to_string(reinterpret_cast<std::uintptr_t>(ptr)) + ":" +
               std::to_string(windowX) + "," + std::to_string(windowY) + "," +
               std::to_string(windowWidth) + "x" + std::to_string(windowHeight) + ":" +
               std::to_string(paddedWidth) + "x" + std::to_string(paddedHeight) + ":" +
               std::to_string(channels);
    };
    auto kernelSpectrumCacheKey = [&](const std::string& cacheNamespace,
                                      const LensDiffKernel& kernel,
                                      int paddedWidth,
                                      int paddedHeight) {
        return cacheNamespace + ":" +
               std::to_string(static_cast<unsigned long long>(sampledKernelValueHash(kernel))) + ":" +
               std::to_string(kernel.size) + ":" +
               std::to_string(paddedWidth) + "x" + std::to_string(paddedHeight);
    };
    auto fieldStackCacheKey = [&](int paddedWidth,
                                  int paddedHeight,
                                  FieldEffectKind effectKind,
                                  int binCount,
                                  int repeatPerKernel,
                                  int zoneStart,
                                  int zoneCount) {
        // The stack contents are fully determined by the zone kernels,
        // which are determined by the PSF bank key plus the field key;
        // both hashes (and the FFT backend namespace) are in the key so
        // a persistent cache stays valid across frames.
        return fieldCacheNamespace + ":" +
                std::to_string(static_cast<unsigned long long>(timing.psfKeyHash)) + ":" +
                std::to_string(static_cast<unsigned long long>(timing.fieldKeyHash)) + ":" +
                std::to_string(paddedWidth) + "x" + std::to_string(paddedHeight) + ":" +
                std::to_string(static_cast<int>(effectKind)) + ":" +
                std::to_string(binCount) + ":" + std::to_string(repeatPerKernel) + ":" +
                std::to_string(zoneStart) + ":" + std::to_string(zoneCount);
    };
    auto estimateStackWorkingBytes = [&](int paddedWidth, int paddedHeight, int sliceCount) -> std::uint64_t {
        const std::uint64_t paddedCount = static_cast<std::uint64_t>(paddedWidth) * static_cast<std::uint64_t>(paddedHeight);
        const std::uint64_t planeCount = static_cast<std::uint64_t>(pixelCount);
        const std::uint64_t slices = static_cast<std::uint64_t>(std::max(0, sliceCount));
        return slices * (paddedCount * static_cast<std::uint64_t>(sizeof(cufftComplex)) * 3ULL +
                         planeCount * static_cast<std::uint64_t>(sizeof(float)));
    };
    // Budget for the giant (zone x channel/bin) FFT stacks. Overridable
    // with LENSDIFF_CUDA_FIELD_STACK_BUDGET_MB (MiB) to test stacked
    // execution at larger working resolutions.
    std::uint64_t kFieldStackBudgetBytes = 4096ULL * 1024ULL * 1024ULL;
    if (const char* budgetEnv = std::getenv("LENSDIFF_CUDA_FIELD_STACK_BUDGET_MB")) {
        if (const int budgetMb = std::atoi(budgetEnv); budgetMb > 0) {
            kFieldStackBudgetBytes = static_cast<std::uint64_t>(budgetMb) * 1024ULL * 1024ULL;
        }
    }
    auto getPlanForDimsFor = [&](CudaFftSubsystem subsystem,
                                 int paddedWidth,
                                 int paddedHeight,
                                 int batchCount,
                                 CudaFftPlanLease* outPlan) -> bool {
        const CudaFftBackend subsystemBackend =
            subsystem == CudaFftSubsystem::PsfBank ? psfRequestedFftBackend :
            (subsystem == CudaFftSubsystem::FieldRender ? fieldRequestedFftBackend : globalRequestedFftBackend);
        return acquireFftPlan(subsystem,
                              subsystemBackend,
                              vkfftStrict,
                              planRepository,
                              usePersistentVkfftRepositoryForSubsystem(subsystem, fftPolicy, persistentPlanRepositoryEnabled),
                              paddedWidth,
                              paddedHeight,
                              batchCount,
                              stream,
                              &timing,
                              outPlan,
                              error);
    };
    auto getPlanForDims = [&](int paddedWidth, int paddedHeight, int batchCount, CudaFftPlanLease* outPlan) -> bool {
        return getPlanForDimsFor(CudaFftSubsystem::GlobalRender, paddedWidth, paddedHeight, batchCount, outPlan);
    };
    auto acquireDirectPlanForSubsystem = [&](CudaFftSubsystem subsystem,
                                             int paddedWidth,
                                             int paddedHeight,
                                             int batchCount,
                                             CudaFftPlanLease* outPlan) -> bool {
        const CudaFftBackend subsystemBackend =
            subsystem == CudaFftSubsystem::PsfBank ? psfRequestedFftBackend :
            (subsystem == CudaFftSubsystem::FieldRender ? fieldRequestedFftBackend : globalRequestedFftBackend);
        return acquireFftPlan(subsystem,
                              subsystemBackend,
                              vkfftStrict,
                              nullptr,
                              usePersistentVkfftRepositoryForSubsystem(subsystem, fftPolicy, persistentPlanRepositoryEnabled),
                              paddedWidth,
                              paddedHeight,
                              batchCount,
                              stream,
                              &timing,
                              outPlan,
                              error);
    };
    auto evictScratchCache = [&](auto& cache,
                                 std::size_t& totalBytes,
                                 std::size_t incomingBytes,
                                 std::size_t replacingBytes,
                                 std::size_t budgetBytes) {
        if (totalBytes - replacingBytes + incomingBytes <= budgetBytes) {
            return;
        }
        while (!cache.empty() &&
               totalBytes - replacingBytes + incomingBytes > budgetBytes) {
            auto oldest = cache.end();
            std::uint64_t oldestStamp = ~0ULL;
            for (auto entry = cache.begin(); entry != cache.end(); ++entry) {
                if (entry->second.generation != 0 &&
                    activeScratchGenerations.find(entry->second.generation) !=
                        activeScratchGenerations.end()) {
                    continue;
                }
                if (entry->second.stamp < oldestStamp) {
                    oldestStamp = entry->second.stamp;
                    oldest = entry;
                }
            }
            if (oldest == cache.end()) {
                break;
            }
            totalBytes -= oldest->second.bytes;
            cache.erase(oldest);
        }
    };
    auto getComplexScratch = [&](const std::string& key,
                                 std::size_t elementCount,
                                 DeviceBuffer<cufftComplex>** outBuffer,
                                 bool* outFresh = nullptr) -> bool {
        if (outBuffer == nullptr) {
            if (error) *error = "cuda-null-complex-scratch";
            return false;
        }
        std::lock_guard<std::mutex> scratchLock(scratchCacheMutex);
        int currentDevice = 0;
        cudaGetDevice(&currentDevice);
        const std::string cacheKey = std::to_string(currentDevice) + ":" +
            std::to_string(reinterpret_cast<std::uintptr_t>(stream)) + ":" + key;
        const std::size_t requestedBytes = elementCount * sizeof(cufftComplex);
        auto it = complexScratchCache.find(cacheKey);
        const std::size_t oldBytes = it == complexScratchCache.end() ? 0 : it->second.bytes;
        const bool hadContents = it != complexScratchCache.end() &&
                                 it->second.buffer.ptr != nullptr &&
                                 it->second.buffer.count == elementCount;
        if (it != complexScratchCache.end()) {
            it->second.generation = currentScratchGeneration;
            it->second.stamp = ++scratchCacheStamp;
        }
        evictScratchCache(complexScratchCache, complexScratchBytes, requestedBytes, oldBytes,
                          kComplexScratchBudgetBytes);
        if (it == complexScratchCache.end()) {
            it = complexScratchCache.emplace(cacheKey, CudaScratchEntry<cufftComplex> {}).first;
        }
        if (!it->second.buffer.allocate(elementCount)) {
            if (error) *error = "cuda-alloc-complex-scratch";
            return false;
        }
        const std::size_t actualBytes = it->second.buffer.count * sizeof(cufftComplex);
        complexScratchBytes = complexScratchBytes - oldBytes + actualBytes;
        it->second.bytes = actualBytes;
        it->second.generation = currentScratchGeneration;
        it->second.stamp = ++scratchCacheStamp;
        if (outFresh != nullptr) {
            *outFresh = !hadContents;
        }
        *outBuffer = &it->second.buffer;
        return true;
    };
    auto getFloatScratch = [&](const std::string& key,
                               std::size_t elementCount,
                               DeviceBuffer<float>** outBuffer) -> bool {
        if (outBuffer == nullptr) {
            if (error) *error = "cuda-null-float-scratch";
            return false;
        }
        std::lock_guard<std::mutex> scratchLock(scratchCacheMutex);
        int currentDevice = 0;
        cudaGetDevice(&currentDevice);
        const std::string cacheKey = std::to_string(currentDevice) + ":" +
            std::to_string(reinterpret_cast<std::uintptr_t>(stream)) + ":" + key;
        const std::size_t requestedBytes = elementCount * sizeof(float);
        auto it = floatScratchCache.find(cacheKey);
        const std::size_t oldBytes = it == floatScratchCache.end() ? 0 : it->second.bytes;
        if (it != floatScratchCache.end()) {
            it->second.generation = currentScratchGeneration;
            it->second.stamp = ++scratchCacheStamp;
        }
        evictScratchCache(floatScratchCache, floatScratchBytes, requestedBytes, oldBytes,
                          kScratchCacheBudgetBytes);
        if (it == floatScratchCache.end()) {
            it = floatScratchCache.emplace(cacheKey, CudaScratchEntry<float> {}).first;
        }
        if (!it->second.buffer.allocate(elementCount)) {
            if (error) *error = "cuda-alloc-float-scratch";
            return false;
        }
        const std::size_t actualBytes = it->second.buffer.count * sizeof(float);
        floatScratchBytes = floatScratchBytes - oldBytes + actualBytes;
        it->second.bytes = actualBytes;
        it->second.generation = currentScratchGeneration;
        it->second.stamp = ++scratchCacheStamp;
        *outBuffer = &it->second.buffer;
        return true;
    };
    auto getPlaneSetScratch = [&](const std::string& key,
                                  std::size_t elementCount,
                                  PlaneSet** outSet) -> bool {
        if (outSet == nullptr) {
            if (error) *error = "cuda-null-plane-scratch";
            return false;
        }
        std::lock_guard<std::mutex> scratchLock(scratchCacheMutex);
        int currentDevice = 0;
        cudaGetDevice(&currentDevice);
        const std::string cacheKey = std::to_string(currentDevice) + ":" +
            std::to_string(reinterpret_cast<std::uintptr_t>(stream)) + ":" + key;
        const std::size_t requestedBytes = elementCount * sizeof(float) * 3ULL;
        auto it = planeSetScratchCache.find(cacheKey);
        const std::size_t oldBytes = it == planeSetScratchCache.end() ? 0 : it->second.bytes;
        if (it != planeSetScratchCache.end()) {
            it->second.generation = currentScratchGeneration;
            it->second.stamp = ++scratchCacheStamp;
        }
        evictScratchCache(planeSetScratchCache, planeSetScratchBytes, requestedBytes, oldBytes,
                          kScratchCacheBudgetBytes);
        if (it == planeSetScratchCache.end()) {
            it = planeSetScratchCache.emplace(cacheKey, CudaPlaneSetScratchEntry {}).first;
        }
        if (!allocatePlaneSetCount(it->second.set, elementCount)) {
            if (error) *error = "cuda-alloc-plane-scratch";
            return false;
        }
        const std::size_t actualBytes =
            (it->second.set.r.count + it->second.set.g.count + it->second.set.b.count) * sizeof(float);
        planeSetScratchBytes = planeSetScratchBytes - oldBytes + actualBytes;
        it->second.bytes = actualBytes;
        it->second.generation = currentScratchGeneration;
        it->second.stamp = ++scratchCacheStamp;
        *outSet = &it->second.set;
        return true;
    };
    auto getSpectralPlaneScratch = [&](const std::string& key,
                                       SpectralPlaneSet** outSet) -> bool {
        if (outSet == nullptr) {
            if (error) *error = "cuda-null-spectral-scratch";
            return false;
        }
        auto it = spectralPlaneScratchCache.find(key);
        if (it == spectralPlaneScratchCache.end()) {
            it = spectralPlaneScratchCache.emplace(key, SpectralPlaneSet {}).first;
        }
        for (auto& plane : it->second.bins) {
            if (!plane.allocate(pixelCount)) {
                if (error) *error = "cuda-alloc-spectral-scratch";
                return false;
            }
        }
        *outSet = &it->second;
        return true;
    };
    auto insertR2CKernelSpectrumCache = [&](auto& cache,
                                            auto& stamps,
                                            std::size_t& totalBytes,
                                            const std::string& key,
                                            const std::shared_ptr<DeviceBuffer<cufftComplex>>& spectrum) {
        const std::size_t bytes = spectrum ? spectrum->count * sizeof(cufftComplex) : 0;
        auto existing = cache.find(key);
        if (existing != cache.end()) {
            totalBytes -= existing->second ? existing->second->count * sizeof(cufftComplex) : 0;
            existing->second = spectrum;
        } else {
            while (!cache.empty() && totalBytes + bytes > kR2CKernelSpectrumBudgetBytes) {
                auto oldest = cache.end();
                std::uint64_t oldestStamp = ~0ULL;
                for (auto entry = cache.begin(); entry != cache.end(); ++entry) {
                    auto stampIt = stamps.find(entry->first);
                    const std::uint64_t stamp = stampIt == stamps.end() ? 0 : stampIt->second;
                    if (stamp < oldestStamp) {
                        oldestStamp = stamp;
                        oldest = entry;
                    }
                }
                if (oldest == cache.end()) {
                    break;
                }
                totalBytes -= oldest->second ? oldest->second->count * sizeof(cufftComplex) : 0;
                stamps.erase(oldest->first);
                cache.erase(oldest);
            }
            cache.emplace(key, spectrum);
        }
        stamps[key] = ++r2cKernelSpectrumStamp;
        totalBytes += bytes;
    };
    // Sampled-content fingerprint of the source plane (0 on failure).
    // Used to validate persistent driver spectra across frames.
    auto computeSourceFingerprint = [&](const DeviceBuffer<float>& source) -> std::uint64_t {
        DeviceBuffer<float> deviceHash;
        std::uint64_t hostHash = 0;
        if (!deviceHash.allocate(2)) {
            return 0;
        }
        const int block = 256;
        const int grid = std::min(1024, std::max(1, static_cast<int>(
            (static_cast<std::size_t>(width) * height + block - 1) / block)));
        std::uint64_t* deviceHashPtr = reinterpret_cast<std::uint64_t*>(deviceHash.ptr);
        if (cudaMemsetAsync(deviceHashPtr, 0, sizeof(std::uint64_t), stream) != cudaSuccess) {
            return 0;
        }
        hashSampledSpectrumKernel<<<grid, block, 0, stream>>>(source.ptr,
                                                              static_cast<std::size_t>(width) * height,
                                                              deviceHashPtr);
        if (cudaGetLastError() != cudaSuccess ||
            cudaMemcpyAsync(&hostHash, deviceHashPtr, sizeof(std::uint64_t), cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
            cudaStreamSynchronize(stream) != cudaSuccess) {
            return 0;
        }
        return hostHash != 0 ? hostHash : 1ULL;
    };
    // The same source buffer is fingerprinted once per render; field
    // zones all read the same redistributed driver, so computing the
    // hash per zone cost eight extra device syncs every 4K frame.
    std::unordered_map<const float*, std::uint64_t> frameSourceFingerprintCache;
    auto computeSourceFingerprintOnce = [&](const DeviceBuffer<float>& source) -> std::uint64_t {
        auto cached = frameSourceFingerprintCache.find(source.ptr);
        if (cached != frameSourceFingerprintCache.end()) {
            return cached->second;
        }
        const std::uint64_t hash = computeSourceFingerprint(source);
        frameSourceFingerprintCache.emplace(source.ptr, hash);
        return hash;
    };
    auto getScalarSourceSpectrumFor = [&](CudaFftSubsystem subsystem,
                                          const std::string& cacheNamespace,
                                          const DeviceBuffer<float>& source,
                                          int paddedWidth,
                                          int paddedHeight,
                                          DeviceBuffer<cufftComplex>** outSpectrum) -> bool {
        if (outSpectrum == nullptr) {
            return false;
        }
        const std::string key = sourceSpectrumCacheKey(cacheNamespace, source.ptr, paddedWidth, paddedHeight, 1);
        auto it = scalarSourceSpectrumCache.find(key);
        if (it != scalarSourceSpectrumCache.end()) {
            ++timing.scalarSourceCacheHits;
            *outSpectrum = &it->second;
            return true;
        }
        ++timing.scalarSourceCacheMisses;
        // Persistent hit: same buffer pointer and same sampled
        // content as the previous frame.
        {
            const std::uint64_t hostHash = computeSourceFingerprintOnce(source);
            if (hostHash != 0) {
                const std::string persistentKey = cacheNamespace + ":" + std::to_string(width) + "x" +
                    std::to_string(height) + ":" +
                    std::to_string(paddedWidth) + "x" + std::to_string(paddedHeight) + ":driver";
                {
                    std::lock_guard<std::mutex> lock(persistentDriverSpectrumMutex);
                    auto persistentIt = persistentDriverSpectrumCache.find(persistentKey);
                    if (persistentIt != persistentDriverSpectrumCache.end() &&
                        persistentIt->second.sourcePtr == source.ptr &&
                        persistentIt->second.fingerprint == hostHash &&
                        persistentIt->second.spectrum &&
                        persistentIt->second.spectrum->ptr != nullptr) {
                        persistentIt->second.stamp = ++persistentDriverSpectrumStamp;
                        ++timing.scalarSourceCacheHits;
                        *outSpectrum = retainPersistentDriverSpectrum(persistentIt->second.spectrum);
                        return true;
                    }
                }
                CudaFftPlanLease plan;
                auto spectrum = std::make_shared<DeviceBuffer<cufftComplex>>();
                if (getPlanForDimsFor(subsystem, paddedWidth, paddedHeight, 1, &plan) &&
                    timeCall(timing.sourceFftMs, [&] {
                        return makeImageSpectrum(source.ptr, subsystem, width, height, paddedWidth,
                                                 paddedHeight, &plan, stream, &timing, *spectrum, error);
                    })) {
                    {
                        std::lock_guard<std::mutex> lock(persistentDriverSpectrumMutex);
                        storePersistentDriverSpectrumLocked(
                            persistentDriverSpectrumCache,
                            persistentDriverSpectrumBytes,
                            persistentDriverSpectrumStamp,
                            persistentKey,
                            spectrum,
                            hostHash,
                            source.ptr,
                            kDriverSpectrumBudgetBytes);
                    }
                    *outSpectrum = retainPersistentDriverSpectrum(spectrum);
                    return true;
                }
                if (error && error->empty()) *error = "cuda-driver-spectrum";
                return false;
            }
        }
        CudaFftPlanLease plan;
        DeviceBuffer<cufftComplex> spectrum;
        if (!getPlanForDimsFor(subsystem, paddedWidth, paddedHeight, 1, &plan) ||
            !timeCall(timing.sourceFftMs, [&] {
                return makeImageSpectrum(source.ptr, subsystem, width, height, paddedWidth, paddedHeight, &plan, stream, &timing, spectrum, error);
            })) {
            return false;
        }
        auto insert = scalarSourceSpectrumCache.emplace(key, std::move(spectrum));
        *outSpectrum = &insert.first->second;
        return true;
    };
    auto getScalarSourceSpectrum = [&](const DeviceBuffer<float>& source,
                                       int paddedWidth,
                                       int paddedHeight,
                                       DeviceBuffer<cufftComplex>** outSpectrum) -> bool {
        return getScalarSourceSpectrumFor(CudaFftSubsystem::GlobalRender,
                                          globalCacheNamespace,
                                          source,
                                          paddedWidth,
                                          paddedHeight,
                                          outSpectrum);
    };
    auto getFieldScalarSourceSpectrum = [&](const DeviceBuffer<float>& source,
                                            int paddedWidth,
                                            int paddedHeight,
                                            DeviceBuffer<cufftComplex>** outSpectrum) -> bool {
        return getScalarSourceSpectrumFor(CudaFftSubsystem::FieldRender,
                                          fieldCacheNamespace,
                                          source,
                                          paddedWidth,
                                          paddedHeight,
                                          outSpectrum);
    };
    auto getScalarSourceSpectrumWindowFor = [&](CudaFftSubsystem subsystem,
                                                const std::string& cacheNamespace,
                                                const DeviceBuffer<float>& source,
                                                int windowX,
                                                int windowY,
                                                int windowWidth,
                                                int windowHeight,
                                                int paddedWidth,
                                                int paddedHeight,
                                                DeviceBuffer<cufftComplex>** outSpectrum) -> bool {
        if (outSpectrum == nullptr) {
            return false;
        }
        const std::string key = windowSourceSpectrumCacheKey(cacheNamespace,
                                                             source.ptr,
                                                             windowX,
                                                             windowY,
                                                             windowWidth,
                                                             windowHeight,
                                                             paddedWidth,
                                                             paddedHeight,
                                                             1);
        auto it = scalarSourceSpectrumCache.find(key);
        if (it != scalarSourceSpectrumCache.end()) {
            ++timing.scalarSourceCacheHits;
            *outSpectrum = &it->second;
            return true;
        }
        ++timing.scalarSourceCacheMisses;
        CudaFftPlanLease plan;
        DeviceBuffer<cufftComplex> spectrum;
        if (!getPlanForDimsFor(subsystem, paddedWidth, paddedHeight, 1, &plan) ||
            !timeCall(timing.sourceFftMs, [&] {
                return makeImageSpectrumWindow(source.ptr,
                                               width,
                                               height,
                                               windowX,
                                               windowY,
                                               windowWidth,
                                               windowHeight,
                                               paddedWidth,
                                               paddedHeight,
                                               &plan,
                                               stream,
                                               &timing,
                                               spectrum,
                                               error);
            })) {
            return false;
        }
        auto insert = scalarSourceSpectrumCache.emplace(key, std::move(spectrum));
        *outSpectrum = &insert.first->second;
        return true;
    };
    auto getScalarSourceSpectrumWindow = [&](const DeviceBuffer<float>& source,
                                             int windowX,
                                             int windowY,
                                             int windowWidth,
                                             int windowHeight,
                                             int paddedWidth,
                                             int paddedHeight,
                                             DeviceBuffer<cufftComplex>** outSpectrum) -> bool {
        return getScalarSourceSpectrumWindowFor(CudaFftSubsystem::GlobalRender,
                                                globalCacheNamespace,
                                                source,
                                                windowX,
                                                windowY,
                                                windowWidth,
                                                windowHeight,
                                                paddedWidth,
                                                paddedHeight,
                                                outSpectrum);
    };
    auto getFieldScalarSourceSpectrumWindow = [&](const DeviceBuffer<float>& source,
                                                  int windowX,
                                                  int windowY,
                                                  int windowWidth,
                                                  int windowHeight,
                                                  int paddedWidth,
                                                  int paddedHeight,
                                                  DeviceBuffer<cufftComplex>** outSpectrum) -> bool {
        return getScalarSourceSpectrumWindowFor(CudaFftSubsystem::FieldRender,
                                                fieldCacheNamespace,
                                                source,
                                                windowX,
                                                windowY,
                                                windowWidth,
                                                windowHeight,
                                                paddedWidth,
                                                paddedHeight,
                                                outSpectrum);
    };
    auto getKernelSpectrumFor = [&](CudaFftSubsystem subsystem,
                                    const std::string& cacheNamespace,
                                    const LensDiffKernel& kernel,
                                    int paddedWidth,
                                    int paddedHeight,
                                    DeviceBuffer<cufftComplex>** outSpectrum) -> bool {
        if (outSpectrum == nullptr) {
            return false;
        }
        const std::string key = kernelSpectrumCacheKey(cacheNamespace, kernel, paddedWidth, paddedHeight);
        auto it = kernelSpectrumCache.find(key);
        if (it != kernelSpectrumCache.end()) {
            ++timing.kernelCacheHits;
            *outSpectrum = it->second.get();
            return true;
        }
        int currentDevice = 0;
        if (!checkCuda(cudaGetDevice(&currentDevice), "cudaGetDevice-kernel-spectrum-cache", error)) {
            return false;
        }
        const std::string persistentKey =
            persistentKernelSpectrumCacheKey(cacheNamespace, currentDevice, kernel, paddedWidth, paddedHeight);
        if (persistentKernelCacheEnabled) {
            auto& persistentCache = persistentCudaKernelSpectrumCache();
            std::lock_guard<std::mutex> lock(persistentCache.mutex);
            auto persistentIt = persistentCache.entries.find(persistentKey);
            if (persistentIt != persistentCache.entries.end() &&
                persistentIt->second.spectrum != nullptr &&
                persistentIt->second.spectrum->ptr != nullptr) {
                if (persistentIt->second.readyEvent != nullptr &&
                    !checkCuda(cudaStreamWaitEvent(stream, persistentIt->second.readyEvent, 0),
                               "cudaStreamWaitEvent-kernel-spectrum-cache",
                               error)) {
                    return false;
                }
                ++timing.kernelCacheHits;
                persistentIt->second.stamp = ++persistentCache.nextStamp;
                auto insert = kernelSpectrumCache.emplace(key, persistentIt->second.spectrum);
                *outSpectrum = insert.first->second.get();
                return true;
            }
        }
        ++timing.kernelCacheMisses;
        CudaFftPlanLease plan;
        DeviceBuffer<float> deviceKernel;
        DeviceBuffer<cufftComplex> spectrum;
        std::shared_ptr<DeviceBuffer<cufftComplex>> sharedSpectrum;
        if (!getPlanForDimsFor(subsystem, paddedWidth, paddedHeight, 1, &plan) ||
            !timeCall(timing.kernelFftMs, [&] {
                return makeKernelSpectrum(kernel, subsystem, paddedWidth, paddedHeight, &plan, stream, &timing, deviceKernel, spectrum, error);
            })) {
            return false;
        }
        sharedSpectrum = std::make_shared<DeviceBuffer<cufftComplex>>();
        *sharedSpectrum = std::move(spectrum);
        if (persistentKernelCacheEnabled) {
            cudaEvent_t readyEvent = nullptr;
            if (!checkCuda(cudaEventCreateWithFlags(&readyEvent, cudaEventDisableTiming),
                           "cudaEventCreateWithFlags-kernel-spectrum-cache",
                           error) ||
                !checkCuda(cudaEventRecord(readyEvent, stream),
                           "cudaEventRecord-kernel-spectrum-cache",
                           error)) {
                if (readyEvent != nullptr) {
                    cudaEventDestroy(readyEvent);
                }
                return false;
            }
            auto& persistentCache = persistentCudaKernelSpectrumCache();
            std::lock_guard<std::mutex> lock(persistentCache.mutex);
            constexpr std::size_t kMaxPersistentKernelSpectrumBytes = 2048U * 1024U * 1024U;
            const std::size_t spectrumBytes = sharedSpectrum->count * sizeof(cufftComplex);
            auto existingIt = persistentCache.entries.find(persistentKey);
            if (existingIt != persistentCache.entries.end()) {
                persistentCache.totalBytes -= existingIt->second.bytes;
                persistentCache.entries.erase(existingIt);
            }
            while (persistentCache.totalBytes + spectrumBytes > kMaxPersistentKernelSpectrumBytes &&
                   !persistentCache.entries.empty()) {
                auto oldestIt = persistentCache.entries.begin();
                for (auto entryIt = std::next(persistentCache.entries.begin());
                     entryIt != persistentCache.entries.end();
                     ++entryIt) {
                    if (entryIt->second.stamp < oldestIt->second.stamp) {
                        oldestIt = entryIt;
                    }
                }
                persistentCache.totalBytes -= oldestIt->second.bytes;
                persistentCache.entries.erase(oldestIt);
            }
            if (spectrumBytes <= kMaxPersistentKernelSpectrumBytes) {
                PersistentCudaKernelSpectrumCache::Entry entry {};
                entry.spectrum = sharedSpectrum;
                entry.bytes = spectrumBytes;
                entry.stamp = ++persistentCache.nextStamp;
                entry.readyEvent = readyEvent;
                persistentCache.totalBytes += entry.bytes;
                persistentCache.entries[persistentKey] = std::move(entry);
            } else {
                cudaEventDestroy(readyEvent);
            }
        }
        auto insert = kernelSpectrumCache.emplace(key, std::move(sharedSpectrum));
        *outSpectrum = insert.first->second.get();
        return true;
    };
    auto getKernelSpectrum = [&](const LensDiffKernel& kernel,
                                 int paddedWidth,
                                 int paddedHeight,
                                 DeviceBuffer<cufftComplex>** outSpectrum) -> bool {
        return getKernelSpectrumFor(CudaFftSubsystem::GlobalRender,
                                    globalCacheNamespace,
                                    kernel,
                                    paddedWidth,
                                    paddedHeight,
                                    outSpectrum);
    };
    auto getFieldKernelSpectrum = [&](const LensDiffKernel& kernel,
                                      int paddedWidth,
                                      int paddedHeight,
                                      DeviceBuffer<cufftComplex>** outSpectrum) -> bool {
        return getKernelSpectrumFor(CudaFftSubsystem::FieldRender,
                                    fieldCacheNamespace,
                                    kernel,
                                    paddedWidth,
                                    paddedHeight,
                                    outSpectrum);
    };
    auto getRgbPlaneSpectrumFor = [&](CudaFftSubsystem subsystem,
                                      const std::string& cacheNamespace,
                                      const DeviceBuffer<float>& source,
                                      int paddedWidth,
                                      int paddedHeight,
                                      DeviceBuffer<cufftComplex>** outSpectrum) -> bool {
        if (outSpectrum == nullptr) {
            return false;
        }
        const std::string key = sourceSpectrumCacheKey(cacheNamespace, source.ptr, paddedWidth, paddedHeight, 3);
        auto it = rgbSourceSpectrumCache.find(key);
        if (it != rgbSourceSpectrumCache.end()) {
            ++timing.rgbSourceCacheHits;
            *outSpectrum = &it->second;
            return true;
        }
        ++timing.rgbSourceCacheMisses;
        CudaFftPlanLease plan;
        DeviceBuffer<cufftComplex> spectrum;
        if (!getPlanForDimsFor(subsystem, paddedWidth, paddedHeight, 1, &plan) ||
            !timeCall(timing.sourceFftMs, [&] {
                return makeImageSpectrum(source.ptr, subsystem, width, height, paddedWidth, paddedHeight, &plan, stream, &timing, spectrum, error);
            })) {
            return false;
        }
        auto insert = rgbSourceSpectrumCache.emplace(key, std::move(spectrum));
        *outSpectrum = &insert.first->second;
        return true;
    };
    auto getRgbPlaneSpectrum = [&](const DeviceBuffer<float>& source,
                                   int paddedWidth,
                                   int paddedHeight,
                                   DeviceBuffer<cufftComplex>** outSpectrum) -> bool {
        return getRgbPlaneSpectrumFor(CudaFftSubsystem::GlobalRender,
                                      globalCacheNamespace,
                                      source,
                                      paddedWidth,
                                      paddedHeight,
                                      outSpectrum);
    };
    auto getFieldRgbPlaneSpectrum = [&](const DeviceBuffer<float>& source,
                                        int paddedWidth,
                                        int paddedHeight,
                                        DeviceBuffer<cufftComplex>** outSpectrum) -> bool {
        return getRgbPlaneSpectrumFor(CudaFftSubsystem::FieldRender,
                                      fieldCacheNamespace,
                                      source,
                                      paddedWidth,
                                      paddedHeight,
                                      outSpectrum);
    };

    // Forward pass for all three channels in one batch=3 FFT: pad each
    // plane directly into its stack slice (offset pointer into the same
    // pad kernel), then a single plan/launch instead of three batch=1
    // passes. Cached for the frame by source pointers + padded dims.
    auto getRgbSourceStack = [&](const DeviceBuffer<float>& srcR,
                                 const DeviceBuffer<float>& srcG,
                                 const DeviceBuffer<float>& srcB,
                                 int paddedWidth,
                                 int paddedHeight,
                                 DeviceBuffer<cufftComplex>** outStack) -> bool {
        if (outStack == nullptr) {
            return false;
        }
        const std::string key = globalCacheNamespace + ":" +
            std::to_string(reinterpret_cast<std::uintptr_t>(srcR.ptr)) + ":" +
            std::to_string(reinterpret_cast<std::uintptr_t>(srcG.ptr)) + ":" +
            std::to_string(reinterpret_cast<std::uintptr_t>(srcB.ptr)) + ":" +
            std::to_string(paddedWidth) + "x" + std::to_string(paddedHeight) + ":rgbstack3-src";
        auto it = rgbSourceStackCache.find(key);
        if (it != rgbSourceStackCache.end()) {
            ++timing.rgbSourceCacheHits;
            *outStack = &it->second;
            return true;
        }
        ++timing.rgbSourceCacheMisses;
        const std::size_t paddedCount = static_cast<std::size_t>(paddedWidth) * paddedHeight;
        DeviceBuffer<cufftComplex> stack;
        if (!stack.allocate(paddedCount * 3U)) {
            if (error) *error = "cuda-alloc-rgb-source-stack-fft";
            return false;
        }
        dim3 block(16, 16);
        dim3 grid((paddedWidth + block.x - 1) / block.x, (paddedHeight + block.y - 1) / block.y);
        const DeviceBuffer<float>* sources[3] = {&srcR, &srcG, &srcB};
        for (int slice = 0; slice < 3; ++slice) {
            padRealToComplexKernel<<<grid, block, 0, stream>>>(
                sources[slice]->ptr, width, height, paddedWidth, paddedHeight,
                stack.ptr + static_cast<std::size_t>(slice) * paddedCount);
        }
        if (!checkCuda(cudaGetLastError(), "padRealToComplexKernel-rgb-stack", error)) {
            return false;
        }
        CudaFftPlanLease plan;
        if (!getPlanForDims(paddedWidth, paddedHeight, 3, &plan) ||
            !timeCall(timing.sourceFftMs, [&] {
                return execFftC2C(&plan, CudaFftSubsystem::GlobalRender, stack, false,
                                  paddedWidth, paddedHeight, stream, &timing, error, 3);
            })) {
            return false;
        }
        auto insert = rgbSourceStackCache.emplace(key, std::move(stack));
        *outStack = &insert.first->second;
        return true;
    };

    // Pack three single-channel spectra into one contiguous batch=3 stack.
    // When useCache is set the stack is kept for the frame (the source
    // spectra come from rgbSourceSpectrumCache and are stable); otherwise
    // it is built fresh into outLocal, for callers whose spectra are
    // function-local buffers.
    auto packRgbSourceStack = [&](const std::string& cacheNamespace,
                                  const DeviceBuffer<cufftComplex>* specR,
                                  const DeviceBuffer<cufftComplex>* specG,
                                  const DeviceBuffer<cufftComplex>* specB,
                                  int paddedWidth,
                                  int paddedHeight,
                                  bool useCache,
                                  DeviceBuffer<cufftComplex>* outLocal,
                                  DeviceBuffer<cufftComplex>** outStack) -> bool {
        const std::size_t paddedCount = static_cast<std::size_t>(paddedWidth) * paddedHeight;
        if (useCache) {
            const std::string key = cacheNamespace + ":" +
                std::to_string(reinterpret_cast<std::uintptr_t>(specR->ptr)) + ":" +
                std::to_string(reinterpret_cast<std::uintptr_t>(specG->ptr)) + ":" +
                std::to_string(reinterpret_cast<std::uintptr_t>(specB->ptr)) + ":" +
                std::to_string(paddedWidth) + "x" + std::to_string(paddedHeight) + ":rgbstack3";
            auto it = rgbSourceStackCache.find(key);
            if (it != rgbSourceStackCache.end()) {
                *outStack = &it->second;
                return true;
            }
            DeviceBuffer<cufftComplex> stack;
            if (!stack.allocate(paddedCount * 3U)) {
                if (error) *error = "cuda-alloc-rgb-source-stack";
                return false;
            }
            if (!checkCuda(cudaMemcpyAsync(stack.ptr, specR->ptr, paddedCount * sizeof(cufftComplex),
                                           cudaMemcpyDeviceToDevice, stream),
                           "cudaMemcpyAsync-rgb-source-stack-r", error) ||
                !checkCuda(cudaMemcpyAsync(stack.ptr + paddedCount, specG->ptr,
                                           paddedCount * sizeof(cufftComplex),
                                           cudaMemcpyDeviceToDevice, stream),
                           "cudaMemcpyAsync-rgb-source-stack-g", error) ||
                !checkCuda(cudaMemcpyAsync(stack.ptr + paddedCount * 2U, specB->ptr,
                                           paddedCount * sizeof(cufftComplex),
                                           cudaMemcpyDeviceToDevice, stream),
                           "cudaMemcpyAsync-rgb-source-stack-b", error)) {
                return false;
            }
            auto insert = rgbSourceStackCache.emplace(key, std::move(stack));
            *outStack = &insert.first->second;
            return true;
        }
        if (outLocal == nullptr || outStack == nullptr) {
            return false;
        }
        if (!outLocal->allocate(paddedCount * 3U)) {
            if (error) *error = "cuda-alloc-rgb-source-stack-local";
            return false;
        }
        if (!checkCuda(cudaMemcpyAsync(outLocal->ptr, specR->ptr, paddedCount * sizeof(cufftComplex),
                                       cudaMemcpyDeviceToDevice, stream),
                       "cudaMemcpyAsync-rgb-source-stack-local-r", error) ||
            !checkCuda(cudaMemcpyAsync(outLocal->ptr + paddedCount, specG->ptr,
                                       paddedCount * sizeof(cufftComplex),
                                       cudaMemcpyDeviceToDevice, stream),
                       "cudaMemcpyAsync-rgb-source-stack-local-g", error) ||
            !checkCuda(cudaMemcpyAsync(outLocal->ptr + paddedCount * 2U, specB->ptr,
                                       paddedCount * sizeof(cufftComplex),
                                       cudaMemcpyDeviceToDevice, stream),
                       "cudaMemcpyAsync-rgb-source-stack-local-b", error)) {
            return false;
        }
        *outStack = outLocal;
        return true;
    };

    // Replicate one kernel spectrum into three contiguous batch=3 slices.
    auto packKernelSpectrumStack = [&](const std::string& cacheNamespace,
                                       const DeviceBuffer<cufftComplex>* kernelSpec,
                                       int paddedWidth,
                                       int paddedHeight,
                                       bool useCache,
                                       DeviceBuffer<cufftComplex>* outLocal,
                                       DeviceBuffer<cufftComplex>** outStack) -> bool {
        const std::size_t paddedCount = static_cast<std::size_t>(paddedWidth) * paddedHeight;
        if (useCache) {
            const std::string key = cacheNamespace + ":" +
                std::to_string(reinterpret_cast<std::uintptr_t>(kernelSpec->ptr)) + ":" +
                std::to_string(paddedWidth) + "x" + std::to_string(paddedHeight) + ":kernelstack3";
            auto it = kernelSpectrumStackCache.find(key);
            if (it != kernelSpectrumStackCache.end()) {
                *outStack = &it->second;
                return true;
            }
            DeviceBuffer<cufftComplex> stack;
            if (!stack.allocate(paddedCount * 3U)) {
                if (error) *error = "cuda-alloc-kernel-source-stack";
                return false;
            }
            for (int slice = 0; slice < 3; ++slice) {
                if (!checkCuda(cudaMemcpyAsync(stack.ptr + static_cast<std::size_t>(slice) * paddedCount,
                                               kernelSpec->ptr,
                                               paddedCount * sizeof(cufftComplex),
                                               cudaMemcpyDeviceToDevice, stream),
                               "cudaMemcpyAsync-kernel-source-stack", error)) {
                    return false;
                }
            }
            auto insert = kernelSpectrumStackCache.emplace(key, std::move(stack));
            *outStack = &insert.first->second;
            return true;
        }
        if (outLocal == nullptr || outStack == nullptr) {
            return false;
        }
        if (!outLocal->allocate(paddedCount * 3U)) {
            if (error) *error = "cuda-alloc-kernel-source-stack-local";
            return false;
        }
        for (int slice = 0; slice < 3; ++slice) {
            if (!checkCuda(cudaMemcpyAsync(outLocal->ptr + static_cast<std::size_t>(slice) * paddedCount,
                                           kernelSpec->ptr,
                                           paddedCount * sizeof(cufftComplex),
                                           cudaMemcpyDeviceToDevice, stream),
                           "cudaMemcpyAsync-kernel-source-stack-local", error)) {
                return false;
            }
        }
        *outStack = outLocal;
        return true;
    };

    // One batch=3 inverse FFT for all three channels, instead of three
    // batch=1 passes. Same math and scaling as convolveSpectrumToPlane;
    // only the plan decomposition may differ, at ~1e-6 rounding level.
    auto convolveRgbBatched = [&](CudaFftSubsystem subsystem,
                                  const std::string& cacheNamespace,
                                  const DeviceBuffer<cufftComplex>* imageStack,
                                  const DeviceBuffer<cufftComplex>* kernelSpec,
                                  CudaFftPlanLease* plan,
                                  PlaneSet& dst,
                                  int paddedWidth,
                                  int paddedHeight,
                                  bool useKernelStackCache) -> bool {
        DeviceBuffer<cufftComplex> kernelStackLocal;
        DeviceBuffer<cufftComplex>* kernelStack = nullptr;
        if (!packKernelSpectrumStack(cacheNamespace, kernelSpec, paddedWidth, paddedHeight,
                                     useKernelStackCache, &kernelStackLocal, &kernelStack)) {
            return false;
        }
        DeviceBuffer<cufftComplex> tempSpectrum;
        DeviceBuffer<float> outStack;
        if (!convolveSpectrumStackToPlaneStack(*imageStack, *kernelStack, subsystem,
                                               width, height, paddedWidth, paddedHeight, 3,
                                               plan, stream, tempSpectrum, outStack,
                                               &timing, error) ||
            !allocatePlaneSet(dst)) {
            return false;
        }
        const std::size_t planeCount = static_cast<std::size_t>(width) * height;
        return checkCuda(cudaMemcpyAsync(dst.r.ptr, outStack.ptr, planeCount * sizeof(float),
                                         cudaMemcpyDeviceToDevice, stream),
                         "cudaMemcpyAsync-rgb-batched-r", error) &&
               checkCuda(cudaMemcpyAsync(dst.g.ptr, outStack.ptr + planeCount,
                                         planeCount * sizeof(float),
                                         cudaMemcpyDeviceToDevice, stream),
                         "cudaMemcpyAsync-rgb-batched-g", error) &&
               checkCuda(cudaMemcpyAsync(dst.b.ptr, outStack.ptr + planeCount * 2U,
                                         planeCount * sizeof(float),
                                         cudaMemcpyDeviceToDevice, stream),
                         "cudaMemcpyAsync-rgb-batched-b", error);
    };

    auto convolvePlaneSet = [&](const DeviceBuffer<float>& srcRPlane,
                                const DeviceBuffer<float>& srcGPlane,
                                const DeviceBuffer<float>& srcBPlane,
                                const LensDiffKernel& kernel,
                                PlaneSet& dst,
                                const char* stagePrefix) -> bool {
        const int paddedWidth = nextFastFourierSize(width + kernel.size - 1);
        const int paddedHeight = nextFastFourierSize(height + kernel.size - 1);
        CudaFftPlanLease plan;
        DeviceBuffer<cufftComplex>* imageStack = nullptr;
        DeviceBuffer<cufftComplex>* kernelSpec = nullptr;
        // Both directions are single batch=3 transforms; the forward
        // stack is cached for the frame by getRgbSourceStack.
        const bool ok = getPlanForDims(paddedWidth, paddedHeight, 3, &plan) &&
                        getRgbSourceStack(srcRPlane, srcGPlane, srcBPlane,
                                          paddedWidth, paddedHeight, &imageStack) &&
                        getKernelSpectrum(kernel, paddedWidth, paddedHeight, &kernelSpec) &&
                        convolveRgbBatched(CudaFftSubsystem::GlobalRender, globalCacheNamespace,
                                           imageStack, kernelSpec,
                                           &plan, dst, paddedWidth, paddedHeight, true);
        if (!ok && error && error->empty()) {
            *error = stagePrefix;
        }
        return ok;
    };

    auto renderFromBins = [&](const std::vector<LensDiffPsfBin>& bins,
                              PlaneSet& outEffect,
                              PlaneSet* outCore,
                              PlaneSet* outStructure) -> bool {
        if (!allocatePlaneSet(outEffect)) {
            if (error) *error = "cuda-alloc-zone-effect";
            return false;
        }
        const bool localNeedCore = splitMode || outCore != nullptr;
        const bool localNeedStructure = splitMode || outStructure != nullptr;
        PlaneSet localCorePlanes;
        PlaneSet localStructurePlanes;
        PlaneSet* corePlanes = outCore != nullptr ? outCore : &localCorePlanes;
        PlaneSet* structurePlanes = outStructure != nullptr ? outStructure : &localStructurePlanes;
        if ((localNeedCore && !allocatePlaneSet(*corePlanes)) ||
            (localNeedStructure && !allocatePlaneSet(*structurePlanes))) {
            if (error) *error = "cuda-alloc-zone-split";
            return false;
        }

        if (params.spectralMode == LensDiffSpectralMode::Mono) {
            PlaneSet fullEffect;
            if (!splitMode && !allocatePlaneSet(fullEffect)) {
                if (error) *error = "cuda-alloc-zone-full";
                return false;
            }

            if (!splitMode && !convolvePlaneSet(redistributedR, redistributedG, redistributedB, bins.front().full, fullEffect, "cuda-convolve-zone-full")) {
                return false;
            }
            if (localNeedCore && !convolvePlaneSet(redistributedR, redistributedG, redistributedB, bins.front().core, *corePlanes, "cuda-convolve-zone-core")) {
                return false;
            }
            if (localNeedStructure && !convolvePlaneSet(redistributedR, redistributedG, redistributedB, bins.front().structure, *structurePlanes, "cuda-convolve-zone-structure")) {
                return false;
            }

            if (splitMode) {
                if (params.coreShoulder > 0.0) {
                    applyShoulderKernel<<<flatGrid, flatBlock, 0, stream>>>(
                        corePlanes->r.ptr, corePlanes->g.ptr, corePlanes->b.ptr, pixelCount, static_cast<float>(params.coreShoulder));
                    if (!checkCuda(cudaGetLastError(), "applyShoulderKernel-zone-core", error)) {
                        return false;
                    }
                }
                if (params.structureShoulder > 0.0) {
                    applyShoulderKernel<<<flatGrid, flatBlock, 0, stream>>>(
                        structurePlanes->r.ptr, structurePlanes->g.ptr, structurePlanes->b.ptr, pixelCount, static_cast<float>(params.structureShoulder));
                    if (!checkCuda(cudaGetLastError(), "applyShoulderKernel-zone-structure", error)) {
                        return false;
                    }
                }
                combineRgbKernel<<<flatGrid, flatBlock, 0, stream>>>(
                    corePlanes->r.ptr, corePlanes->g.ptr, corePlanes->b.ptr,
                    structurePlanes->r.ptr, structurePlanes->g.ptr, structurePlanes->b.ptr,
                    pixelCount,
                    static_cast<float>(std::max(0.0, params.coreGain)),
                    static_cast<float>(std::max(0.0, params.structureGain)),
                    outEffect.r.ptr, outEffect.g.ptr, outEffect.b.ptr);
                return checkCuda(cudaGetLastError(), "combineRgbKernel-zone-mono", error);
            }
            return copyPlaneSet(fullEffect, outEffect, "cudaMemcpyAsync-zone-effect");
        }

        const LensDiffSpectrumConfig zoneSpectrumConfig = BuildLensDiffSpectrumConfig(params, bins);
        const int paddedWidth = nextFastFourierSize(width + bins.front().full.size - 1);
        const int paddedHeight = nextFastFourierSize(height + bins.front().full.size - 1);
        CudaFftPlanLease plan;
        DeviceBuffer<cufftComplex> tempSpectrum;
        DeviceBuffer<cufftComplex>* driverSpectrum = nullptr;
        SpectralPlaneSet fullBins;
        SpectralPlaneSet coreBins;
        SpectralPlaneSet structureBins;

        // Only the active bins are allocated; inactive slots are never
        // read (mapBins substitutes bins[0] for them), which avoids up
        // to 18 full-frame allocations + memsets for 3-bin modes.
        auto allocateSpectral = [&](SpectralPlaneSet& set, int activeBins) -> bool {
            for (int i = 0; i < activeBins; ++i) {
                if (!set.bins[static_cast<std::size_t>(i)].allocate(pixelCount)) {
                    return false;
                }
            }
            return true;
        };
        auto convolveBins = [&](const std::vector<LensDiffKernel>& kernels, SpectralPlaneSet& dst) -> bool {
            const int activeBins = std::min<int>(static_cast<int>(kernels.size()), kLensDiffMaxSpectralBins);
            for (int i = 0; i < activeBins; ++i) {
                DeviceBuffer<cufftComplex>* kernelSpectrum = nullptr;
                if (!getKernelSpectrum(kernels[static_cast<std::size_t>(i)],
                                       paddedWidth,
                                       paddedHeight,
                                       &kernelSpectrum) ||
                    !timeCall(timing.convolutionMs, [&] {
                        return convolveSpectrumToPlane(*driverSpectrum,
                                             *kernelSpectrum,
                                             CudaFftSubsystem::GlobalRender,
                                             width,
                                             height,
                                             paddedWidth,
                                             paddedHeight,
                                              &plan,
                                              stream,
                                              &timing,
                                              tempSpectrum,
                                              dst.bins[static_cast<std::size_t>(i)],
                                              error);
                    })) {
                    return false;
                }
            }
            return true;
        };
        auto mapBins = [&](const SpectralPlaneSet& srcBins, PlaneSet& dst) -> bool {
            SpectralMapConfigGpu mapConfig {};
            mapConfig.binCount = zoneSpectrumConfig.binCount;
            for (int i = 0; i < kLensDiffMaxSpectralBins * 3; ++i) {
                mapConfig.naturalMatrix[static_cast<std::size_t>(i)] = zoneSpectrumConfig.naturalMatrix[static_cast<std::size_t>(i)];
                mapConfig.styleMatrix[static_cast<std::size_t>(i)] = zoneSpectrumConfig.styleMatrix[static_cast<std::size_t>(i)];
            }
            // Inactive slots (not allocated) substitute bins[0]; the
            // kernel only reads bins < binCount.
            const float* binPtrs[kLensDiffMaxSpectralBins];
            for (int i = 0; i < kLensDiffMaxSpectralBins; ++i) {
                binPtrs[i] = i < zoneSpectrumConfig.binCount ? srcBins.bins[static_cast<std::size_t>(i)].ptr
                                                            : srcBins.bins[0].ptr;
            }
            mapSpectralKernel<<<flatGrid, flatBlock, 0, stream>>>(
                binPtrs[0], binPtrs[1], binPtrs[2],
                binPtrs[3], binPtrs[4], binPtrs[5],
                binPtrs[6], binPtrs[7], binPtrs[8],
                pixelCount,
                mapConfig,
                static_cast<float>(std::clamp(params.spectrumForce, 0.0, 1.0)),
                static_cast<float>(std::max(0.0, params.spectrumSaturation)),
                params.chromaticAffectsLuma ? 1 : 0,
                dst.r.ptr, dst.g.ptr, dst.b.ptr);
            return checkCuda(cudaGetLastError(), "mapSpectralKernel-zone", error);
        };

        if (!getPlanForDims(paddedWidth, paddedHeight, 1, &plan)) {
            return false;
        }
        bool ok = getScalarSourceSpectrum(redistributedDriver, paddedWidth, paddedHeight, &driverSpectrum);
        if (ok && !splitMode) {
            ok = allocateSpectral(fullBins, zoneSpectrumConfig.binCount);
        }
        if (ok && localNeedCore) {
            ok = allocateSpectral(coreBins, zoneSpectrumConfig.binCount);
        }
        if (ok && localNeedStructure) {
            ok = allocateSpectral(structureBins, zoneSpectrumConfig.binCount);
        }
        if (!ok) {
            if (error && error->empty()) *error = "cuda-alloc-zone-spectral";
            return false;
        }

        if (ok && !splitMode) {
            std::vector<LensDiffKernel> kernels;
            kernels.reserve(bins.size());
            for (const auto& bin : bins) kernels.push_back(bin.full);
            ok = convolveBins(kernels, fullBins);
        }
        if (ok && localNeedCore) {
            std::vector<LensDiffKernel> kernels;
            kernels.reserve(bins.size());
            for (const auto& bin : bins) kernels.push_back(bin.core);
            ok = convolveBins(kernels, coreBins);
        }
        if (ok && localNeedStructure) {
            std::vector<LensDiffKernel> kernels;
            kernels.reserve(bins.size());
            for (const auto& bin : bins) kernels.push_back(bin.structure);
            ok = convolveBins(kernels, structureBins);
        }
        if (ok && !splitMode) {
            ok = mapBins(fullBins, outEffect);
        }
        if (ok && localNeedCore) {
            ok = mapBins(coreBins, *corePlanes);
        }
        if (ok && localNeedStructure) {
            ok = mapBins(structureBins, *structurePlanes);
        }
        if (!ok) {
            return false;
        }

        if (splitMode) {
            if (params.coreShoulder > 0.0) {
                applyShoulderKernel<<<flatGrid, flatBlock, 0, stream>>>(
                    corePlanes->r.ptr, corePlanes->g.ptr, corePlanes->b.ptr, pixelCount, static_cast<float>(params.coreShoulder));
                if (!checkCuda(cudaGetLastError(), "applyShoulderKernel-zone-core-spectral", error)) {
                    return false;
                }
            }
            if (params.structureShoulder > 0.0) {
                applyShoulderKernel<<<flatGrid, flatBlock, 0, stream>>>(
                    structurePlanes->r.ptr, structurePlanes->g.ptr, structurePlanes->b.ptr, pixelCount, static_cast<float>(params.structureShoulder));
                if (!checkCuda(cudaGetLastError(), "applyShoulderKernel-zone-structure-spectral", error)) {
                    return false;
                }
            }
            combineRgbKernel<<<flatGrid, flatBlock, 0, stream>>>(
                corePlanes->r.ptr, corePlanes->g.ptr, corePlanes->b.ptr,
                structurePlanes->r.ptr, structurePlanes->g.ptr, structurePlanes->b.ptr,
                pixelCount,
                static_cast<float>(std::max(0.0, params.coreGain)),
                static_cast<float>(std::max(0.0, params.structureGain)),
                outEffect.r.ptr, outEffect.g.ptr, outEffect.b.ptr);
            ok = checkCuda(cudaGetLastError(), "combineRgbKernel-zone-spectral", error);
        }
        return ok;
    };
    auto kernelForEffect = [&](const LensDiffPsfBin& bin, FieldEffectKind effectKind) -> const LensDiffKernel& {
        switch (effectKind) {
            case FieldEffectKind::Core: return bin.core;
            case FieldEffectKind::Structure: return bin.structure;
            case FieldEffectKind::Full:
            default: return bin.full;
        }
    };
    auto buildFieldKernelSpectrumStack = [&](FieldEffectKind effectKind,
                                             int paddedWidth,
                                             int paddedHeight,
                                             int binCount,
                                             int repeatPerKernel,
                                             int zoneStart,
                                             int zoneCount,
                                             DeviceBuffer<cufftComplex>** outStack) -> bool {
        if (outStack == nullptr || !fieldPlan.canonical3x3 || zoneStart < 0 || zoneCount <= 0 ||
            zoneStart + zoneCount > static_cast<int>(fieldPlan.zones.size())) {
            return false;
        }
        const std::string key = fieldStackCacheKey(
            paddedWidth, paddedHeight, effectKind, binCount, repeatPerKernel, zoneStart, zoneCount);
        {
            std::lock_guard<std::mutex> lock(persistentFieldKernelStackMutex);
            auto it = persistentFieldKernelStackCache.find(key);
            if (it != persistentFieldKernelStackCache.end() && it->second) {
                it->second->stamp = ++persistentFieldKernelStackStamp;
                persistentFieldKernelStackKeepAlive.push_back(it->second);
                *outStack = &it->second->spectrumStack;
                return true;
            }
        }
        auto stacks = std::make_shared<FieldZoneSpectrumStacks>();
        stacks->paddedWidth = paddedWidth;
        stacks->paddedHeight = paddedHeight;
        stacks->zoneCount = zoneCount;
        stacks->spectralBinCount = binCount;
        stacks->effectKind = effectKind;
        const std::size_t paddedCount = static_cast<std::size_t>(paddedWidth) * paddedHeight;
        const int sliceCount = stacks->zoneCount * binCount * repeatPerKernel;
        if (!stacks->spectrumStack.allocate(paddedCount * static_cast<std::size_t>(sliceCount))) {
            if (error) *error = "cuda-alloc-field-kernel-spectrum-stack";
            return false;
        }
        const auto buildStart = std::chrono::steady_clock::now();
        for (int localZoneIndex = 0; localZoneIndex < stacks->zoneCount; ++localZoneIndex) {
            const int zoneIndex = zoneStart + localZoneIndex;
            const LensDiffFieldZoneCache* zone = fieldPlan.zones[static_cast<std::size_t>(zoneIndex)];
            for (int binIndex = 0; binIndex < binCount; ++binIndex) {
                DeviceBuffer<cufftComplex>* kernelSpectrum = nullptr;
                if (zone == nullptr ||
                    !getFieldKernelSpectrum(kernelForEffect(zone->bins[static_cast<std::size_t>(binIndex)], effectKind),
                                       paddedWidth,
                                       paddedHeight,
                                       &kernelSpectrum)) {
                    return false;
                }
                for (int repeat = 0; repeat < repeatPerKernel; ++repeat) {
                    const int dstSlice = (localZoneIndex * binCount + binIndex) * repeatPerKernel + repeat;
                    if (!checkCuda(cudaMemcpyAsync(stacks->spectrumStack.ptr + paddedCount * static_cast<std::size_t>(dstSlice),
                                                   kernelSpectrum->ptr,
                                                   paddedCount * sizeof(cufftComplex),
                                                   cudaMemcpyDeviceToDevice,
                                                   stream),
                                   "cudaMemcpyAsync-field-kernel-spectrum-stack",
                                   error)) {
                        return false;
                    }
                }
            }
        }
        if (LensDiffTimingEnabled()) {
            LogLensDiffTimingStage(
                "cuda-stage-zone-kernel-stack-build",
                std::chrono::duration_cast<std::chrono::duration<double, std::milli>>(
                    std::chrono::steady_clock::now() - buildStart)
                    .count(),
                "zones=" + std::to_string(stacks->zoneCount) +
                    ",bins=" + std::to_string(binCount));
        }
        {
            std::lock_guard<std::mutex> lock(persistentFieldKernelStackMutex);
            auto existing = persistentFieldKernelStackCache.find(key);
            if (existing != persistentFieldKernelStackCache.end() && existing->second) {
                existing->second->stamp = ++persistentFieldKernelStackStamp;
                persistentFieldKernelStackKeepAlive.push_back(existing->second);
                *outStack = &existing->second->spectrumStack;
                return true;
            }
            constexpr std::size_t kMaxPersistentFieldKernelStackBytes = 3ULL * 1024ULL * 1024ULL * 1024ULL;
            const std::size_t stackBytes = stacks->spectrumStack.count * sizeof(cufftComplex);
            while (persistentFieldKernelStackBytes + stackBytes > kMaxPersistentFieldKernelStackBytes &&
                   !persistentFieldKernelStackCache.empty()) {
                auto oldestIt = persistentFieldKernelStackCache.begin();
                for (auto entryIt = std::next(persistentFieldKernelStackCache.begin());
                     entryIt != persistentFieldKernelStackCache.end(); ++entryIt) {
                    if (entryIt->second->stamp < oldestIt->second->stamp) {
                        oldestIt = entryIt;
                    }
                }
                persistentFieldKernelStackBytes -= oldestIt->second->spectrumStack.count * sizeof(cufftComplex);
                persistentFieldKernelStackCache.erase(oldestIt);
            }
            stacks->stamp = ++persistentFieldKernelStackStamp;
            persistentFieldKernelStackCache.emplace(key, stacks);
            persistentFieldKernelStackBytes += stacks->spectrumStack.count * sizeof(cufftComplex);
            persistentFieldKernelStackKeepAlive.push_back(stacks);
            *outStack = &stacks->spectrumStack;
        }
        return true;
    };
    auto getReplicatedSpectrumStack = [&](const DeviceBuffer<cufftComplex>& srcSpectrum,
                                          const std::string& key,
                                          int srcSliceCount,
                                          int dstSliceCount,
                                          int paddedWidth,
                                          int paddedHeight,
                                          DeviceBuffer<cufftComplex>** outStack) -> bool {
        if (outStack == nullptr) {
            return false;
        }
        auto it = fieldReplicatedSpectrumCache.find(key);
        if (it != fieldReplicatedSpectrumCache.end()) {
            *outStack = &it->second;
            return true;
        }
        const std::size_t paddedCount = static_cast<std::size_t>(paddedWidth) * paddedHeight;
        DeviceBuffer<cufftComplex> stack;
        if (!stack.allocate(paddedCount * static_cast<std::size_t>(dstSliceCount))) {
            if (error) *error = "cuda-alloc-field-replicated-spectrum-stack";
            return false;
        }
        const int block = 256;
        const int grid = static_cast<int>(((paddedCount * static_cast<std::size_t>(dstSliceCount)) + block - 1) / block);
        replicateComplexStackKernel<<<grid, block, 0, stream>>>(srcSpectrum.ptr,
                                                                srcSliceCount,
                                                                dstSliceCount,
                                                                paddedCount,
                                                                stack.ptr);
        if (!checkCuda(cudaGetLastError(), "replicateComplexStackKernel", error)) {
            return false;
        }
        auto insert = fieldReplicatedSpectrumCache.emplace(key, std::move(stack));
        *outStack = &insert.first->second;
        return true;
    };
    auto getRgbTripletSpectrumStack = [&](int paddedWidth,
                                          int paddedHeight,
                                          DeviceBuffer<cufftComplex>** outStack) -> bool {
        if (outStack == nullptr) {
            if (error) *error = "cuda-null-rgb-triplet-stack";
            return false;
        }
        const std::string key = fieldCacheNamespace + ":field-rgb-triplet:" + std::to_string(paddedWidth) + "x" + std::to_string(paddedHeight);
        auto it = fieldRgbTripletSpectrumCache.find(key);
        if (it != fieldRgbTripletSpectrumCache.end()) {
            *outStack = &it->second;
            return true;
        }
        DeviceBuffer<cufftComplex>* srcR = nullptr;
        DeviceBuffer<cufftComplex>* srcG = nullptr;
        DeviceBuffer<cufftComplex>* srcB = nullptr;
        if (!getFieldRgbPlaneSpectrum(redistributedR, paddedWidth, paddedHeight, &srcR) ||
            !getFieldRgbPlaneSpectrum(redistributedG, paddedWidth, paddedHeight, &srcG) ||
            !getFieldRgbPlaneSpectrum(redistributedB, paddedWidth, paddedHeight, &srcB)) {
            return false;
        }
        const std::size_t paddedCount = static_cast<std::size_t>(paddedWidth) * paddedHeight;
        DeviceBuffer<cufftComplex> stack;
        if (!stack.allocate(paddedCount * 3U)) {
            if (error) *error = "cuda-alloc-rgb-triplet-spectrum-stack";
            return false;
        }
        if (!checkCuda(cudaMemcpyAsync(stack.ptr,
                                       srcR->ptr,
                                       paddedCount * sizeof(cufftComplex),
                                       cudaMemcpyDeviceToDevice,
                                       stream),
                       "cudaMemcpyAsync-rgb-triplet-spectrum-r",
                       error) ||
            !checkCuda(cudaMemcpyAsync(stack.ptr + paddedCount,
                                       srcG->ptr,
                                       paddedCount * sizeof(cufftComplex),
                                       cudaMemcpyDeviceToDevice,
                                       stream),
                       "cudaMemcpyAsync-rgb-triplet-spectrum-g",
                       error) ||
            !checkCuda(cudaMemcpyAsync(stack.ptr + paddedCount * 2U,
                                       srcB->ptr,
                                       paddedCount * sizeof(cufftComplex),
                                       cudaMemcpyDeviceToDevice,
                                       stream),
                       "cudaMemcpyAsync-rgb-triplet-spectrum-b",
                       error)) {
            return false;
        }
    auto insert = fieldRgbTripletSpectrumCache.emplace(key, std::move(stack));
        *outStack = &insert.first->second;
        return true;
    };
    int tiledFieldTileWidth = 0;
    int tiledFieldTileHeight = 0;
    int tiledFieldChunkZones = 0;
    std::uint64_t tiledFieldWorkingBytes = 0;
    auto estimateTiledSpectralWorkingBytes = [&](int maxKernelSize,
                                                 int tileWidth,
                                                 int tileHeight,
                                                 int chunkZoneCount,
                                                 int binCount) -> std::uint64_t {
        const int patchWidth = std::min(width, tileWidth + maxKernelSize - 1);
        const int patchHeight = std::min(height, tileHeight + maxKernelSize - 1);
        const int paddedWidth = nextFastFourierSize(patchWidth + maxKernelSize - 1);
        const int paddedHeight = nextFastFourierSize(patchHeight + maxKernelSize - 1);
        return estimateStackWorkingBytes(paddedWidth, paddedHeight, chunkZoneCount * binCount);
    };
    auto chooseTiledSpectralFieldLayout = [&](FieldEffectKind effectKind,
                                              int* outMaxKernelSize,
                                              int* outTileWidth,
                                              int* outTileHeight,
                                              int* outChunkZones,
                                              std::uint64_t* outWorkingBytes) -> bool {
        if (outMaxKernelSize == nullptr || outTileWidth == nullptr || outTileHeight == nullptr ||
            outChunkZones == nullptr || outWorkingBytes == nullptr ||
            !fieldPlan.canonical3x3 || params.spectralMode == LensDiffSpectralMode::Mono) {
            return false;
        }
        const int zoneCount = static_cast<int>(fieldPlan.zones.size());
        const int binCount = std::min<int>(static_cast<int>(fieldPlan.zones.front()->bins.size()), kLensDiffMaxSpectralBins);
        int maxKernelSize = 1;
        for (const LensDiffFieldZoneCache* zone : fieldPlan.zones) {
            for (int binIndex = 0; binIndex < binCount; ++binIndex) {
                maxKernelSize = std::max(maxKernelSize,
                                         kernelForEffect(zone->bins[static_cast<std::size_t>(binIndex)], effectKind).size);
            }
        }
        int tileWidth = std::min(width, 1024);
        int tileHeight = std::min(height, 1024);
        tileWidth = std::max(64, tileWidth);
        tileHeight = std::max(64, tileHeight);
        const std::uint64_t targetBudgetBytes = kFieldStackBudgetBytes * 3ULL / 4ULL;
        while (true) {
            const std::uint64_t oneZoneBytes = std::max<std::uint64_t>(
                1ULL,
                estimateTiledSpectralWorkingBytes(maxKernelSize, tileWidth, tileHeight, 1, binCount));
            int chunkZones = static_cast<int>(targetBudgetBytes / oneZoneBytes);
            chunkZones = std::max(1, std::min(zoneCount, chunkZones));
            std::uint64_t workingBytes =
                estimateTiledSpectralWorkingBytes(maxKernelSize, tileWidth, tileHeight, chunkZones, binCount);
            while (workingBytes > targetBudgetBytes && chunkZones > 1) {
                --chunkZones;
                workingBytes =
                    estimateTiledSpectralWorkingBytes(maxKernelSize, tileWidth, tileHeight, chunkZones, binCount);
            }
            if (workingBytes <= targetBudgetBytes || (tileWidth <= 64 && tileHeight <= 64 && chunkZones == 1)) {
                *outMaxKernelSize = maxKernelSize;
                *outTileWidth = tileWidth;
                *outTileHeight = tileHeight;
                *outChunkZones = chunkZones;
                *outWorkingBytes = workingBytes;
                return true;
            }
            if (tileWidth >= tileHeight && tileWidth > 64) {
                tileWidth = std::max(64, (tileWidth + 1) / 2);
            } else if (tileHeight > 64) {
                tileHeight = std::max(64, (tileHeight + 1) / 2);
            } else {
                *outMaxKernelSize = maxKernelSize;
                *outTileWidth = tileWidth;
                *outTileHeight = tileHeight;
                *outChunkZones = 1;
                *outWorkingBytes = workingBytes;
                return true;
            }
        }
    };
    auto renderFieldZonesSpectralTiled = [&](FieldEffectKind effectKind, PlaneSet* outPlaneSet) -> bool {
        if (outPlaneSet == nullptr || !fieldPlan.canonical3x3 || params.spectralMode == LensDiffSpectralMode::Mono) {
            return false;
        }
        const int zoneCount = static_cast<int>(fieldPlan.zones.size());
        const int binCount = std::min<int>(static_cast<int>(fieldPlan.zones.front()->bins.size()), kLensDiffMaxSpectralBins);
        int maxKernelSize = 1;
        int tileWidth = std::min(width, 512);
        int tileHeight = std::min(height, 512);
        int chunkZoneCount = 1;
        std::uint64_t workingBytes = 0;
        if (!chooseTiledSpectralFieldLayout(effectKind,
                                            &maxKernelSize,
                                            &tileWidth,
                                            &tileHeight,
                                            &chunkZoneCount,
                                            &workingBytes)) {
            return false;
        }
        tiledFieldTileWidth = tileWidth;
        tiledFieldTileHeight = tileHeight;
        tiledFieldChunkZones = chunkZoneCount;
        tiledFieldWorkingBytes = workingBytes;
        timing.fieldZoneBatchDepth = std::max(timing.fieldZoneBatchDepth, chunkZoneCount);

        SpectralPlaneSet* weightedPlanes = nullptr;
        if (!getSpectralPlaneScratch("field-weighted-planes:" + std::to_string(binCount), &weightedPlanes)) {
            return false;
        }
        for (int binIndex = 0; binIndex < kLensDiffMaxSpectralBins; ++binIndex) {
            if (!checkCuda(cudaMemsetAsync(weightedPlanes->bins[static_cast<std::size_t>(binIndex)].ptr,
                                           0,
                                           pixelCount * sizeof(float),
                                           stream),
                           "cudaMemsetAsync-field-weighted-plane-reset",
                           error)) {
                return false;
            }
        }

        const auto convolutionStart = std::chrono::steady_clock::now();
        std::size_t tileCount = 0;
        for (int tileY = 0; tileY < height; tileY += tileHeight) {
            const int activeTileHeight = std::min(tileHeight, height - tileY);
            for (int tileX = 0; tileX < width; tileX += tileWidth) {
                const int activeTileWidth = std::min(tileWidth, width - tileX);
                const int patchX = std::max(0, tileX - (maxKernelSize - 1) / 2);
                const int patchY = std::max(0, tileY - (maxKernelSize - 1) / 2);
                const int patchWidth = std::min(width, tileX + activeTileWidth + maxKernelSize / 2) - patchX;
                const int patchHeight = std::min(height, tileY + activeTileHeight + maxKernelSize / 2) - patchY;
                const int patchOffsetX = tileX - patchX;
                const int patchOffsetY = tileY - patchY;
                const int paddedWidth = nextFastFourierSize(patchWidth + maxKernelSize - 1);
                const int paddedHeight = nextFastFourierSize(patchHeight + maxKernelSize - 1);
                const std::size_t patchPixelCount = static_cast<std::size_t>(patchWidth) * patchHeight;
                const std::size_t paddedCount = static_cast<std::size_t>(paddedWidth) * paddedHeight;
                DeviceBuffer<cufftComplex>* driverSpectrum = nullptr;
                if (!getFieldScalarSourceSpectrumWindow(redistributedDriver,
                                                  patchX,
                                                  patchY,
                                                  patchWidth,
                                                  patchHeight,
                                                  paddedWidth,
                                                  paddedHeight,
                                                  &driverSpectrum)) {
                    return false;
                }
                for (int zoneBase = 0; zoneBase < zoneCount; zoneBase += chunkZoneCount) {
                    const int activeZoneCount = std::min(chunkZoneCount, zoneCount - zoneBase);
                    DeviceBuffer<cufftComplex>* sourceStack = nullptr;
                    DeviceBuffer<cufftComplex>* kernelStack = nullptr;
                    if (!getReplicatedSpectrumStack(*driverSpectrum,
                                        fieldCacheNamespace + ":field-driver-tile:" + std::to_string(patchX) + "," + std::to_string(patchY) +
                                                        ":" + std::to_string(patchWidth) + "x" + std::to_string(patchHeight) + ":" +
                                                        std::to_string(paddedWidth) + "x" + std::to_string(paddedHeight) + ":" +
                                                        std::to_string(activeZoneCount * binCount),
                                                    1,
                                                    activeZoneCount * binCount,
                                                    paddedWidth,
                                                    paddedHeight,
                                                    &sourceStack) ||
                        !buildFieldKernelSpectrumStack(effectKind,
                                                       paddedWidth,
                                                       paddedHeight,
                                                       binCount,
                                                       1,
                                                       zoneBase,
                                                       activeZoneCount,
                                                       &kernelStack)) {
                        return false;
                    }
                    CudaFftPlanLease plan;
                    if (!getPlanForDimsFor(CudaFftSubsystem::FieldRender,
                                           paddedWidth,
                                           paddedHeight,
                                           activeZoneCount * binCount,
                                           &plan)) {
                        return false;
                    }
                    DeviceBuffer<cufftComplex>* tempSpectrum = nullptr;
                    DeviceBuffer<float>* planeStack = nullptr;
                    if (!getComplexScratch("field-tile-temp-spectrum:" + std::to_string(paddedWidth) + "x" +
                                               std::to_string(paddedHeight) + ":" + std::to_string(activeZoneCount * binCount),
                                           paddedCount * static_cast<std::size_t>(activeZoneCount * binCount),
                                           &tempSpectrum) ||
                        !getFloatScratch("field-tile-plane-stack:" + std::to_string(patchWidth) + "x" +
                                             std::to_string(patchHeight) + ":" + std::to_string(activeZoneCount) + ":" +
                                             std::to_string(binCount),
                                         patchPixelCount * static_cast<std::size_t>(activeZoneCount * binCount),
                                         &planeStack)) {
                        return false;
                    }
                    if (!timeCall(timing.convolutionMs, [&] {
                            return convolveSpectrumStackToPlaneStack(*sourceStack,
                                                                     *kernelStack,
                                                                     CudaFftSubsystem::FieldRender,
                                                                     patchWidth,
                                                                     patchHeight,
                                                                     paddedWidth,
                                                                     paddedHeight,
                                                                     activeZoneCount * binCount,
                                                                     &plan,
                                                                     stream,
                                                                     *tempSpectrum,
                                                                     *planeStack,
                                                                     &timing,
                                                                     error);
                        })) {
                        return false;
                    }
                    dim3 tileGrid((activeTileWidth + block2d.x - 1) / block2d.x,
                                  (activeTileHeight + block2d.y - 1) / block2d.y);
                    for (int localZoneIndex = 0; localZoneIndex < activeZoneCount; ++localZoneIndex) {
                        const LensDiffFieldZoneCache* zone =
                            fieldPlan.zones[static_cast<std::size_t>(zoneBase + localZoneIndex)];
                        if (zone == nullptr) {
                            continue;
                        }
                        for (int binIndex = 0; binIndex < binCount; ++binIndex) {
                            float* srcPlane = planeStack->ptr +
                                patchPixelCount * (static_cast<std::size_t>(localZoneIndex) * static_cast<std::size_t>(binCount) +
                                                   static_cast<std::size_t>(binIndex));
                            accumulateWeightedPlaneTileKernel<<<tileGrid, block2d, 0, stream>>>(
                                srcPlane,
                                patchWidth,
                                patchHeight,
                                patchOffsetX,
                                patchOffsetY,
                                activeTileWidth,
                                activeTileHeight,
                                tileX,
                                tileY,
                                width,
                                height,
                                fieldFrameX1,
                                fieldFrameY1,
                                fieldFrameWidth,
                                fieldFrameHeight,
                                zone->zoneX,
                                zone->zoneY,
                                1.0f,
                                weightedPlanes->bins[static_cast<std::size_t>(binIndex)].ptr);
                            if (!checkCuda(cudaGetLastError(), "accumulateWeightedPlaneTileKernel", error)) {
                                return false;
                            }
                        }
                    }
                }
                ++tileCount;
            }
        }
        if (LensDiffTimingEnabled()) {
            LogLensDiffTimingStage(
                "cuda-stage-zone-convolution-stack",
                std::chrono::duration_cast<std::chrono::duration<double, std::milli>>(
                    std::chrono::steady_clock::now() - convolutionStart)
                    .count(),
                "zones=" + std::to_string(zoneCount) +
                    ",bins=" + std::to_string(binCount) +
                    ",mode=tiled" +
                    ",chunkZones=" + std::to_string(chunkZoneCount) +
                    ",tile=" + std::to_string(tileWidth) + "x" + std::to_string(tileHeight) +
                    ",tiles=" + std::to_string(tileCount));
        }

        if (!allocatePlaneSet(*outPlaneSet)) {
            if (error) *error = "cuda-alloc-field-tiled-effect";
            return false;
        }
        SpectralMapConfigGpu mapConfig {};
        mapConfig.binCount = spectrumConfig.binCount;
        for (int matrixIndex = 0; matrixIndex < kLensDiffMaxSpectralBins * 3; ++matrixIndex) {
            mapConfig.naturalMatrix[static_cast<std::size_t>(matrixIndex)] = spectrumConfig.naturalMatrix[static_cast<std::size_t>(matrixIndex)];
            mapConfig.styleMatrix[static_cast<std::size_t>(matrixIndex)] = spectrumConfig.styleMatrix[static_cast<std::size_t>(matrixIndex)];
        }
        mapSpectralKernel<<<flatGrid, flatBlock, 0, stream>>>(
            weightedPlanes->bins[0].ptr, weightedPlanes->bins[1].ptr, weightedPlanes->bins[2].ptr,
            weightedPlanes->bins[3].ptr, weightedPlanes->bins[4].ptr, weightedPlanes->bins[5].ptr,
            weightedPlanes->bins[6].ptr, weightedPlanes->bins[7].ptr, weightedPlanes->bins[8].ptr,
            pixelCount,
            mapConfig,
            static_cast<float>(std::clamp(params.spectrumForce, 0.0, 1.0)),
            static_cast<float>(std::max(0.0, params.spectrumSaturation)),
            params.chromaticAffectsLuma ? 1 : 0,
            outPlaneSet->r.ptr, outPlaneSet->g.ptr, outPlaneSet->b.ptr);
        return checkCuda(cudaGetLastError(), "mapSpectralKernel-field-tiled", error);
    };
    auto renderFieldZonesStackedSpectral = [&](FieldEffectKind effectKind, PlaneSet* outPlaneSet) -> bool {
        if (outPlaneSet == nullptr || !fieldPlan.canonical3x3 || params.spectralMode == LensDiffSpectralMode::Mono) {
            return false;
        }
        const int zoneCount = static_cast<int>(fieldPlan.zones.size());
        const int binCount = std::min<int>(static_cast<int>(fieldPlan.zones.front()->bins.size()), kLensDiffMaxSpectralBins);
        int maxKernelSize = 1;
        for (const LensDiffFieldZoneCache* zone : fieldPlan.zones) {
            for (int binIndex = 0; binIndex < binCount; ++binIndex) {
                maxKernelSize = std::max(maxKernelSize,
                                         kernelForEffect(zone->bins[static_cast<std::size_t>(binIndex)], effectKind).size);
            }
        }
        const int paddedWidth = nextFastFourierSize(width + maxKernelSize - 1);
        const int paddedHeight = nextFastFourierSize(height + maxKernelSize - 1);
        DeviceBuffer<cufftComplex>* driverSpectrum = nullptr;
        DeviceBuffer<cufftComplex>* sourceStack = nullptr;
        DeviceBuffer<cufftComplex>* kernelStack = nullptr;
        if (!getFieldScalarSourceSpectrum(redistributedDriver, paddedWidth, paddedHeight, &driverSpectrum) ||
            !getReplicatedSpectrumStack(*driverSpectrum,
                                        fieldCacheNamespace + ":field-driver:" + std::to_string(paddedWidth) + "x" + std::to_string(paddedHeight) +
                                            ":" + std::to_string(zoneCount * binCount),
                                        1,
                                        zoneCount * binCount,
                                        paddedWidth,
                                        paddedHeight,
                                        &sourceStack) ||
            !buildFieldKernelSpectrumStack(effectKind, paddedWidth, paddedHeight, binCount, 1, 0, zoneCount, &kernelStack)) {
            return false;
        }

        CudaFftPlanLease plan;
        if (!getPlanForDimsFor(CudaFftSubsystem::FieldRender, paddedWidth, paddedHeight, zoneCount * binCount, &plan)) {
            return false;
        }
        DeviceBuffer<cufftComplex>* tempSpectrum = nullptr;
        DeviceBuffer<float>* planeStack = nullptr;
        const std::size_t paddedCount = static_cast<std::size_t>(paddedWidth) * paddedHeight;
        if (!getComplexScratch("field-temp-spectrum:" + std::to_string(paddedWidth) + "x" + std::to_string(paddedHeight) +
                                   ":" + std::to_string(zoneCount * binCount),
                               paddedCount * static_cast<std::size_t>(zoneCount * binCount),
                               &tempSpectrum) ||
            !getFloatScratch("field-plane-stack:" + std::to_string(paddedWidth) + "x" + std::to_string(paddedHeight) +
                                 ":" + std::to_string(zoneCount) + ":" + std::to_string(binCount),
                             pixelCount * static_cast<std::size_t>(zoneCount * binCount),
                             &planeStack)) {
            return false;
        }
        const auto convolutionStart = std::chrono::steady_clock::now();
        if (!timeCall(timing.convolutionMs, [&] {
                return convolveSpectrumStackToPlaneStack(*sourceStack,
                                                         *kernelStack,
                                                         CudaFftSubsystem::FieldRender,
                                                         width,
                                                         height,
                                                         paddedWidth,
                                                         paddedHeight,
                                                         zoneCount * binCount,
                                                         &plan,
                                                         stream,
                                                         *tempSpectrum,
                                                         *planeStack,
                                                         &timing,
                                                         error);
            })) {
            return false;
        }
        if (LensDiffTimingEnabled()) {
            LogLensDiffTimingStage(
                "cuda-stage-zone-convolution-stack",
                std::chrono::duration_cast<std::chrono::duration<double, std::milli>>(
                    std::chrono::steady_clock::now() - convolutionStart)
                    .count(),
                "zones=" + std::to_string(zoneCount) +
                    ",bins=" + std::to_string(binCount));
        }

        SpectralPlaneSet* weightedPlanes = nullptr;
        if (!getSpectralPlaneScratch("field-weighted-planes:" + std::to_string(binCount), &weightedPlanes)) {
            return false;
        }
        const auto accumulateStart = std::chrono::steady_clock::now();
        for (int binIndex = 0; binIndex < binCount; ++binIndex) {
            accumulateWeightedPlanesStackKernel<<<flatGrid, flatBlock, 0, stream>>>(planeStack->ptr,
                                                                                     pixelCount,
                                                                                     width,
                                                                                     height,
                                                                                     fieldTileOriginX,
                                                                                     fieldTileOriginY,
                                                                                     fieldFrameX1,
                                                                                     fieldFrameY1,
                                                                                     fieldFrameWidth,
                                                                                     fieldFrameHeight,
                                                                                     zoneCount,
                                                                                     binCount,
                                                                                     binIndex,
                                                                                     weightedPlanes->bins[static_cast<std::size_t>(binIndex)].ptr);
            if (!checkCuda(cudaGetLastError(), "accumulateWeightedPlanesStackKernel", error)) {
                return false;
            }
        }
        for (int binIndex = binCount; binIndex < kLensDiffMaxSpectralBins; ++binIndex) {
            if (!checkCuda(cudaMemsetAsync(weightedPlanes->bins[static_cast<std::size_t>(binIndex)].ptr,
                                           0,
                                           pixelCount * sizeof(float),
                                           stream),
                           "cudaMemsetAsync-field-weighted-plane-zero",
                           error)) {
                return false;
            }
        }
        if (LensDiffTimingEnabled()) {
            LogLensDiffTimingStage(
                "cuda-stage-zone-weighted-accumulate",
                std::chrono::duration_cast<std::chrono::duration<double, std::milli>>(
                    std::chrono::steady_clock::now() - accumulateStart)
                    .count(),
                "zones=" + std::to_string(zoneCount) +
                    ",bins=" + std::to_string(binCount));
        }

        if (!allocatePlaneSet(*outPlaneSet)) {
            if (error) *error = "cuda-alloc-field-stacked-effect";
            return false;
        }
        SpectralMapConfigGpu mapConfig {};
        mapConfig.binCount = spectrumConfig.binCount;
        for (int matrixIndex = 0; matrixIndex < kLensDiffMaxSpectralBins * 3; ++matrixIndex) {
            mapConfig.naturalMatrix[static_cast<std::size_t>(matrixIndex)] = spectrumConfig.naturalMatrix[static_cast<std::size_t>(matrixIndex)];
            mapConfig.styleMatrix[static_cast<std::size_t>(matrixIndex)] = spectrumConfig.styleMatrix[static_cast<std::size_t>(matrixIndex)];
        }
        mapSpectralKernel<<<flatGrid, flatBlock, 0, stream>>>(
            weightedPlanes->bins[0].ptr, weightedPlanes->bins[1].ptr, weightedPlanes->bins[2].ptr,
            weightedPlanes->bins[3].ptr, weightedPlanes->bins[4].ptr, weightedPlanes->bins[5].ptr,
            weightedPlanes->bins[6].ptr, weightedPlanes->bins[7].ptr, weightedPlanes->bins[8].ptr,
            pixelCount,
            mapConfig,
            static_cast<float>(std::clamp(params.spectrumForce, 0.0, 1.0)),
            static_cast<float>(std::max(0.0, params.spectrumSaturation)),
            params.chromaticAffectsLuma ? 1 : 0,
            outPlaneSet->r.ptr, outPlaneSet->g.ptr, outPlaneSet->b.ptr);
        return checkCuda(cudaGetLastError(), "mapSpectralKernel-field-stacked", error);
    };
    auto renderFieldZonesSpectralMicroBatched = [&](FieldEffectKind effectKind, PlaneSet* outPlaneSet) -> bool {
        if (outPlaneSet == nullptr || !fieldPlan.canonical3x3 || params.spectralMode == LensDiffSpectralMode::Mono) {
            return false;
        }
        const int zoneCount = static_cast<int>(fieldPlan.zones.size());
        const int binCount = std::min<int>(static_cast<int>(fieldPlan.zones.front()->bins.size()), kLensDiffMaxSpectralBins);
        int maxKernelSize = 1;
        for (const LensDiffFieldZoneCache* zone : fieldPlan.zones) {
            for (int binIndex = 0; binIndex < binCount; ++binIndex) {
                maxKernelSize = std::max(maxKernelSize,
                                         kernelForEffect(zone->bins[static_cast<std::size_t>(binIndex)], effectKind).size);
            }
        }
        const int paddedWidth = nextFastFourierSize(width + maxKernelSize - 1);
        const int paddedHeight = nextFastFourierSize(height + maxKernelSize - 1);
        DeviceBuffer<cufftComplex>* driverSpectrum = nullptr;
        if (!getFieldScalarSourceSpectrum(redistributedDriver, paddedWidth, paddedHeight, &driverSpectrum)) {
            return false;
        }
        SpectralPlaneSet* weightedPlanes = nullptr;
        if (!getSpectralPlaneScratch("field-weighted-planes:" + std::to_string(binCount), &weightedPlanes)) {
            return false;
        }
        for (int binIndex = 0; binIndex < kLensDiffMaxSpectralBins; ++binIndex) {
            if (!checkCuda(cudaMemsetAsync(weightedPlanes->bins[static_cast<std::size_t>(binIndex)].ptr,
                                           0,
                                           pixelCount * sizeof(float),
                                           stream),
                           "cudaMemsetAsync-field-weighted-plane-reset",
                           error)) {
                return false;
            }
        }

        const std::uint64_t perZoneStackBytes = std::max<std::uint64_t>(
            1ULL,
            estimateStackWorkingBytes(paddedWidth, paddedHeight, binCount));
        const std::uint64_t targetBudgetBytes = kFieldStackBudgetBytes * 3ULL / 4ULL;
        int chunkZoneCount = static_cast<int>(targetBudgetBytes / perZoneStackBytes);
        chunkZoneCount = std::max(1, std::min(zoneCount, chunkZoneCount));
        timing.fieldZoneBatchDepth = std::max(timing.fieldZoneBatchDepth, chunkZoneCount);

        const auto convolutionStart = std::chrono::steady_clock::now();
        const std::size_t paddedCount = static_cast<std::size_t>(paddedWidth) * paddedHeight;
        for (int zoneBase = 0; zoneBase < zoneCount; zoneBase += chunkZoneCount) {
            const int activeZoneCount = std::min(chunkZoneCount, zoneCount - zoneBase);
            DeviceBuffer<cufftComplex>* sourceStack = nullptr;
            DeviceBuffer<cufftComplex>* kernelStack = nullptr;
            if (!getReplicatedSpectrumStack(*driverSpectrum,
                                            "field-driver-chunk:" + std::to_string(paddedWidth) + "x" +
                                                std::to_string(paddedHeight) + ":" +
                                                std::to_string(activeZoneCount * binCount),
                                            1,
                                            activeZoneCount * binCount,
                                            paddedWidth,
                                            paddedHeight,
                                            &sourceStack) ||
                !buildFieldKernelSpectrumStack(effectKind,
                                               paddedWidth,
                                               paddedHeight,
                                               binCount,
                                               1,
                                               zoneBase,
                                               activeZoneCount,
                                               &kernelStack)) {
                return false;
            }
            CudaFftPlanLease plan;
            if (!getPlanForDimsFor(CudaFftSubsystem::FieldRender,
                                   paddedWidth,
                                   paddedHeight,
                                   activeZoneCount * binCount,
                                   &plan)) {
                return false;
            }
            DeviceBuffer<cufftComplex>* tempSpectrum = nullptr;
            DeviceBuffer<float>* planeStack = nullptr;
            if (!getComplexScratch("field-micro-temp-spectrum:" + std::to_string(paddedWidth) + "x" +
                                       std::to_string(paddedHeight) + ":" + std::to_string(activeZoneCount * binCount),
                                   paddedCount * static_cast<std::size_t>(activeZoneCount * binCount),
                                   &tempSpectrum) ||
                !getFloatScratch("field-micro-plane-stack:" + std::to_string(paddedWidth) + "x" +
                                     std::to_string(paddedHeight) + ":" + std::to_string(activeZoneCount) + ":" +
                                     std::to_string(binCount),
                                 pixelCount * static_cast<std::size_t>(activeZoneCount * binCount),
                                 &planeStack)) {
                return false;
            }
            if (!timeCall(timing.convolutionMs, [&] {
                    return convolveSpectrumStackToPlaneStack(*sourceStack,
                                                             *kernelStack,
                                                             CudaFftSubsystem::FieldRender,
                                                             width,
                                                             height,
                                                             paddedWidth,
                                                             paddedHeight,
                                                             activeZoneCount * binCount,
                                                             &plan,
                                                             stream,
                                                             *tempSpectrum,
                                                             *planeStack,
                                                             &timing,
                                                             error);
                })) {
                return false;
            }
            for (int localZoneIndex = 0; localZoneIndex < activeZoneCount; ++localZoneIndex) {
                const LensDiffFieldZoneCache* zone = fieldPlan.zones[static_cast<std::size_t>(zoneBase + localZoneIndex)];
                if (zone == nullptr) {
                    continue;
                }
                for (int binIndex = 0; binIndex < binCount; ++binIndex) {
                    float* srcPlane = planeStack->ptr +
                        pixelCount * (static_cast<std::size_t>(localZoneIndex) * static_cast<std::size_t>(binCount) +
                                      static_cast<std::size_t>(binIndex));
                    accumulateWeightedPlaneKernel<<<grid2d, block2d, 0, stream>>>(srcPlane,
                                                                                   width,
                                                                                   height,
                                                                                   fieldTileOriginX,
                                                                                   fieldTileOriginY,
                                                                                   fieldFrameX1,
                                                                                   fieldFrameY1,
                                                                                   fieldFrameWidth,
                                                                                   fieldFrameHeight,
                                                                                   zone->zoneX,
                                                                                   zone->zoneY,
                                                                                   1.0f,
                                                                                   weightedPlanes->bins[static_cast<std::size_t>(binIndex)].ptr);
                    if (!checkCuda(cudaGetLastError(), "accumulateWeightedPlaneKernel", error)) {
                        return false;
                    }
                }
            }
        }
        if (LensDiffTimingEnabled()) {
            LogLensDiffTimingStage(
                "cuda-stage-zone-convolution-stack",
                std::chrono::duration_cast<std::chrono::duration<double, std::milli>>(
                    std::chrono::steady_clock::now() - convolutionStart)
                    .count(),
                "zones=" + std::to_string(zoneCount) +
                    ",bins=" + std::to_string(binCount) +
                    ",mode=" + std::string(chunkZoneCount > 1 ? "chunked" : "micro") +
                    ",chunkZones=" + std::to_string(chunkZoneCount));
        }

        if (!allocatePlaneSet(*outPlaneSet)) {
            if (error) *error = "cuda-alloc-field-micro-effect";
            return false;
        }
        SpectralMapConfigGpu mapConfig {};
        mapConfig.binCount = spectrumConfig.binCount;
        for (int matrixIndex = 0; matrixIndex < kLensDiffMaxSpectralBins * 3; ++matrixIndex) {
            mapConfig.naturalMatrix[static_cast<std::size_t>(matrixIndex)] = spectrumConfig.naturalMatrix[static_cast<std::size_t>(matrixIndex)];
            mapConfig.styleMatrix[static_cast<std::size_t>(matrixIndex)] = spectrumConfig.styleMatrix[static_cast<std::size_t>(matrixIndex)];
        }
        mapSpectralKernel<<<flatGrid, flatBlock, 0, stream>>>(
            weightedPlanes->bins[0].ptr, weightedPlanes->bins[1].ptr, weightedPlanes->bins[2].ptr,
            weightedPlanes->bins[3].ptr, weightedPlanes->bins[4].ptr, weightedPlanes->bins[5].ptr,
            weightedPlanes->bins[6].ptr, weightedPlanes->bins[7].ptr, weightedPlanes->bins[8].ptr,
            pixelCount,
            mapConfig,
            static_cast<float>(std::clamp(params.spectrumForce, 0.0, 1.0)),
            static_cast<float>(std::max(0.0, params.spectrumSaturation)),
            params.chromaticAffectsLuma ? 1 : 0,
            outPlaneSet->r.ptr, outPlaneSet->g.ptr, outPlaneSet->b.ptr);
        return checkCuda(cudaGetLastError(), "mapSpectralKernel-field-micro", error);
    };
    auto allocatePlaneSetStack = [&](PlaneSet& set, int stackDepth) -> bool {
        const std::size_t stackCount = pixelCount * static_cast<std::size_t>(stackDepth);
        return set.r.allocate(stackCount) && set.g.allocate(stackCount) && set.b.allocate(stackCount);
    };
    auto packPlaneTripletsToRgbStack = [&](const DeviceBuffer<float>& planeStack,
                                           int zoneCount,
                                           PlaneSet* outStack) -> bool {
        if (outStack == nullptr || !allocatePlaneSetStack(*outStack, zoneCount)) {
            if (error) *error = "cuda-alloc-pack-rgb-stack";
            return false;
        }
        const int block = 256;
        const int grid = static_cast<int>(((pixelCount * static_cast<std::size_t>(zoneCount)) + block - 1) / block);
        packPlaneTripletsToRgbStackKernel<<<grid, block, 0, stream>>>(planeStack.ptr,
                                                                      pixelCount,
                                                                      zoneCount,
                                                                      outStack->r.ptr,
                                                                      outStack->g.ptr,
                                                                      outStack->b.ptr);
        return checkCuda(cudaGetLastError(), "packPlaneTripletsToRgbStackKernel", error);
    };
    auto applyShoulderStack = [&](PlaneSet& stack, int stackDepth, float shoulder) -> bool {
        if (shoulder <= 0.0f) {
            return true;
        }
        const std::size_t stackCount = pixelCount * static_cast<std::size_t>(stackDepth);
        const int block = 256;
        const int grid = static_cast<int>((stackCount + block - 1) / block);
        applyShoulderStackKernel<<<grid, block, 0, stream>>>(stack.r.ptr,
                                                             stack.g.ptr,
                                                             stack.b.ptr,
                                                             pixelCount,
                                                             stackDepth,
                                                             shoulder);
        return checkCuda(cudaGetLastError(), "applyShoulderStackKernel", error);
    };
    auto combineRgbStack = [&](const PlaneSet& a,
                               const PlaneSet& b,
                               int stackDepth,
                               PlaneSet* outStack) -> bool {
        if (outStack == nullptr || !allocatePlaneSetStack(*outStack, stackDepth)) {
            if (error) *error = "cuda-alloc-combine-rgb-stack";
            return false;
        }
        const std::size_t stackCount = pixelCount * static_cast<std::size_t>(stackDepth);
        const int block = 256;
        const int grid = static_cast<int>((stackCount + block - 1) / block);
        combineRgbStackKernel<<<grid, block, 0, stream>>>(a.r.ptr,
                                                          a.g.ptr,
                                                          a.b.ptr,
                                                          b.r.ptr,
                                                          b.g.ptr,
                                                          b.b.ptr,
                                                          pixelCount,
                                                          stackDepth,
                                                          static_cast<float>(std::max(0.0, params.coreGain)),
                                                          static_cast<float>(std::max(0.0, params.structureGain)),
                                                          outStack->r.ptr,
                                                          outStack->g.ptr,
                                                          outStack->b.ptr);
        return checkCuda(cudaGetLastError(), "combineRgbStackKernel", error);
    };
    auto accumulateWeightedRgbStack = [&](const PlaneSet& stack,
                                          int zoneCount,
                                          PlaneSet* outSet) -> bool {
        if (outSet == nullptr || !allocatePlaneSet(*outSet)) {
            if (error) *error = "cuda-alloc-accumulate-rgb-stack";
            return false;
        }
        const int block = 256;
        const int grid = static_cast<int>((pixelCount + block - 1) / block);
        accumulateWeightedRgbStackKernel<<<grid, block, 0, stream>>>(stack.r.ptr,
                                                                      stack.g.ptr,
                                                                      stack.b.ptr,
                                                                      width,
                                                                      height,
                                                                      fieldTileOriginX,
                                                                      fieldTileOriginY,
                                                                      fieldFrameX1,
                                                                      fieldFrameY1,
                                                                      fieldFrameWidth,
                                                                      fieldFrameHeight,
                                                                      pixelCount,
                                                                      zoneCount,
                                                                      outSet->r.ptr,
                                                                      outSet->g.ptr,
                                                                     outSet->b.ptr);
        return checkCuda(cudaGetLastError(), "accumulateWeightedRgbStackKernel", error);
    };
    auto mapSpectralPlaneStackToRgbStack = [&](const DeviceBuffer<float>& planeStack,
                                               int zoneCount,
                                               int binCount,
                                               PlaneSet* outStack) -> bool {
        if (outStack == nullptr || !allocatePlaneSetStack(*outStack, zoneCount)) {
            if (error) *error = "cuda-alloc-map-spectral-stack";
            return false;
        }
        SpectralMapConfigGpu mapConfig {};
        mapConfig.binCount = spectrumConfig.binCount;
        for (int matrixIndex = 0; matrixIndex < kLensDiffMaxSpectralBins * 3; ++matrixIndex) {
            mapConfig.naturalMatrix[static_cast<std::size_t>(matrixIndex)] = spectrumConfig.naturalMatrix[static_cast<std::size_t>(matrixIndex)];
            mapConfig.styleMatrix[static_cast<std::size_t>(matrixIndex)] = spectrumConfig.styleMatrix[static_cast<std::size_t>(matrixIndex)];
        }
        const int block = 256;
        const int grid = static_cast<int>(((pixelCount * static_cast<std::size_t>(zoneCount)) + block - 1) / block);
        mapSpectralStackKernel<<<grid, block, 0, stream>>>(planeStack.ptr,
                                                           pixelCount,
                                                           zoneCount,
                                                           binCount,
                                                           mapConfig,
                                                           static_cast<float>(std::clamp(params.spectrumForce, 0.0, 1.0)),
                                                           static_cast<float>(std::max(0.0, params.spectrumSaturation)),
                                                           params.chromaticAffectsLuma ? 1 : 0,
                                                           outStack->r.ptr,
                                                           outStack->g.ptr,
                                                           outStack->b.ptr);
        return checkCuda(cudaGetLastError(), "mapSpectralStackKernel", error);
    };
    auto convolveMonoFieldStack = [&](FieldEffectKind effectKind, PlaneSet* outStack) -> bool {
        if (outStack == nullptr || !fieldPlan.canonical3x3) {
            return false;
        }
        const int zoneCount = static_cast<int>(fieldPlan.zones.size());
        int maxKernelSize = 1;
        for (const LensDiffFieldZoneCache* zone : fieldPlan.zones) {
            maxKernelSize = std::max(maxKernelSize, kernelForEffect(zone->bins.front(), effectKind).size);
        }
        const int paddedWidth = nextFastFourierSize(width + maxKernelSize - 1);
        const int paddedHeight = nextFastFourierSize(height + maxKernelSize - 1);
        DeviceBuffer<cufftComplex>* rgbTripletSpectrum = nullptr;
        DeviceBuffer<cufftComplex>* sourceStack = nullptr;
        DeviceBuffer<cufftComplex>* kernelStack = nullptr;
        if (!getRgbTripletSpectrumStack(paddedWidth, paddedHeight, &rgbTripletSpectrum) ||
            !getReplicatedSpectrumStack(*rgbTripletSpectrum,
                                            fieldCacheNamespace + ":field-rgb-triplet-replicated:" + std::to_string(paddedWidth) + "x" +
                                            std::to_string(paddedHeight) + ":" + std::to_string(zoneCount * 3),
                                        3,
                                        zoneCount * 3,
                                        paddedWidth,
                                        paddedHeight,
                                        &sourceStack)) {
            return false;
        }
        if (!buildFieldKernelSpectrumStack(effectKind, paddedWidth, paddedHeight, 1, 3, 0, zoneCount, &kernelStack)) {
            return false;
        }
        CudaFftPlanLease plan;
        if (!getPlanForDimsFor(CudaFftSubsystem::FieldRender, paddedWidth, paddedHeight, zoneCount * 3, &plan)) {
            return false;
        }
        const std::size_t paddedCount = static_cast<std::size_t>(paddedWidth) * paddedHeight;
        DeviceBuffer<cufftComplex>* tempSpectrum = nullptr;
        DeviceBuffer<float>* planeStack = nullptr;
        if (!getComplexScratch("field-mono-temp-spectrum:" + std::to_string(paddedWidth) + "x" +
                                   std::to_string(paddedHeight) + ":" + std::to_string(zoneCount * 3),
                               paddedCount * static_cast<std::size_t>(zoneCount * 3),
                               &tempSpectrum) ||
            !getFloatScratch("field-mono-plane-stack:" + std::to_string(paddedWidth) + "x" +
                                 std::to_string(paddedHeight) + ":" + std::to_string(zoneCount),
                             pixelCount * static_cast<std::size_t>(zoneCount * 3),
                             &planeStack)) {
            return false;
        }
        if (!timeCall(timing.convolutionMs, [&] {
                return convolveSpectrumStackToPlaneStack(*sourceStack,
                                                         *kernelStack,
                                                         CudaFftSubsystem::FieldRender,
                                                         width,
                                                         height,
                                                         paddedWidth,
                                                         paddedHeight,
                                                         zoneCount * 3,
                                                          &plan,
                                                          stream,
                                                          *tempSpectrum,
                                                          *planeStack,
                                                          &timing,
                                                          error);
            })) {
            return false;
        }
        if (!packPlaneTripletsToRgbStack(*planeStack, zoneCount, outStack)) {
            return false;
        }
        return true;
    };
    auto convolvePlaneSetStable = [&](const DeviceBuffer<float>& srcRPlane,
                                      const DeviceBuffer<float>& srcGPlane,
                                      const DeviceBuffer<float>& srcBPlane,
                                      const LensDiffKernel& kernel,
                                      CudaFftSubsystem subsystem,
                                      PlaneSet& dst,
                                      const char* stagePrefix) -> bool {
        const int paddedWidth = nextFastFourierSize(width + kernel.size - 1);
        const int paddedHeight = nextFastFourierSize(height + kernel.size - 1);
        CudaFftPlanLease forwardPlan;
        CudaFftPlanLease inversePlan;
        DeviceBuffer<cufftComplex> imageSpecR;
        DeviceBuffer<cufftComplex> imageSpecG;
        DeviceBuffer<cufftComplex> imageSpecB;
        DeviceBuffer<cufftComplex> kernelSpec;
        DeviceBuffer<cufftComplex> imageStackLocal;
        DeviceBuffer<cufftComplex>* imageStack = nullptr;
        DeviceBuffer<float> deviceKernel;
        const std::string& stackCacheNamespace =
            subsystem == CudaFftSubsystem::FieldRender ? fieldCacheNamespace : globalCacheNamespace;
        const bool ok =
            acquireDirectPlanForSubsystem(subsystem, paddedWidth, paddedHeight, 1, &forwardPlan) &&
            makeImageSpectrum(srcRPlane.ptr, subsystem, width, height, paddedWidth, paddedHeight, &forwardPlan, stream, &timing, imageSpecR, error) &&
            makeImageSpectrum(srcGPlane.ptr, subsystem, width, height, paddedWidth, paddedHeight, &forwardPlan, stream, &timing, imageSpecG, error) &&
            makeImageSpectrum(srcBPlane.ptr, subsystem, width, height, paddedWidth, paddedHeight, &forwardPlan, stream, &timing, imageSpecB, error) &&
            makeKernelSpectrum(kernel, subsystem, paddedWidth, paddedHeight, &forwardPlan, stream, &timing, deviceKernel, kernelSpec, error) &&
            acquireDirectPlanForSubsystem(subsystem, paddedWidth, paddedHeight, 3, &inversePlan) &&
            packRgbSourceStack(stackCacheNamespace, &imageSpecR, &imageSpecG, &imageSpecB,
                               paddedWidth, paddedHeight, false, &imageStackLocal, &imageStack) &&
            convolveRgbBatched(subsystem, stackCacheNamespace, imageStack,
                               &kernelSpec, &inversePlan, dst, paddedWidth, paddedHeight, false);
        if (!ok && error && error->empty()) {
            *error = stagePrefix;
        }
        return ok;
    };
    // Mono RGB fast path (VkFFT half-width R2C): pad the three
    // redistributed channels into one slice-major work stack, run one
    // batched forward R2C over all channels, multiply in place by the
    // cached single kernel spectrum, run one batched inverse R2C and
    // extract R/G/B directly. Replaces 3 separate C2C forwards + an
    // uncached kernel FFT + 3 C2C inverses, which dominated large-kernel
    // Mono presets like Fogy at 4K.
    auto convolveMonoRgbVkFFTR2CStable = [&](const DeviceBuffer<float>& srcRPlane,
                                             const DeviceBuffer<float>& srcGPlane,
                                             const DeviceBuffer<float>& srcBPlane,
                                             const LensDiffKernel& kernel,
                                             CudaFftSubsystem subsystem,
                                             PlaneSet& dst,
                                             const char* stagePrefix) -> bool {
        const int paddedWidth = nextFastFourierSize(width + kernel.size - 1);
        const int paddedHeight = nextFastFourierSize(height + kernel.size - 1);
        const int halfWidth = paddedWidth / 2 + 1;
        const std::size_t halfCount = static_cast<std::size_t>(halfWidth) *
                                      static_cast<std::size_t>(paddedHeight);
        const std::size_t workSliceFloats =
            static_cast<std::size_t>(paddedWidth + 2) * static_cast<std::size_t>(paddedHeight);
        const std::string stackDims =
            std::to_string(paddedWidth) + "x" + std::to_string(paddedHeight);
        const std::string& cacheNamespace =
            subsystem == CudaFftSubsystem::FieldRender ? fieldCacheNamespace : globalCacheNamespace;

        const bool perSliceR2C = cudaVkfftR2CPerSliceEnabled(paddedWidth, paddedHeight);
        LensDiffCudaVkFFTPlanLease rgbPlan;
        LensDiffCudaVkFFTPlanLease kernelPlan;
        if (!lensDiffCudaVkFFTAcquirePlan(
                usePersistentVkfftRepositoryForSubsystem(subsystem, fftPolicy, persistentPlanRepositoryEnabled),
                cudaVkfftRepositoryTag(subsystem), paddedWidth, paddedHeight, perSliceR2C ? 1 : 3, stream,
                &timing.vkfftCompileInitMs, nullptr, &rgbPlan, error, 1) ||
            (!perSliceR2C && !lensDiffCudaVkFFTAcquirePlan(
                usePersistentVkfftRepositoryForSubsystem(subsystem, fftPolicy, persistentPlanRepositoryEnabled),
                cudaVkfftRepositoryTag(subsystem), paddedWidth, paddedHeight, 1, stream,
                &timing.vkfftCompileInitMs, nullptr, &kernelPlan, error, 1))) {
            return false;
        }
        LensDiffCudaVkFFTPlanLease* kernelPlanPtr = perSliceR2C ? &rgbPlan : &kernelPlan;

        std::shared_ptr<DeviceBuffer<cufftComplex>> kernelSpectrum;
        const std::string cacheKey = cacheNamespace + ":" +
            std::to_string(static_cast<unsigned long long>(sampledKernelValueHash(kernel))) + ":" +
            std::to_string(kernel.size) + ":" + stackDims + ":vkfft-r2c";
        {
            std::lock_guard<std::mutex> lock(r2cKernelSpectrumMutex);
            auto it = vkfftR2CKernelSpectrumCache.find(cacheKey);
            if (it != vkfftR2CKernelSpectrumCache.end()) {
                kernelSpectrum = it->second;
                vkfftR2CKernelSpectrumStamps[cacheKey] = ++r2cKernelSpectrumStamp;
                ++timing.kernelCacheHits;
            }
        }
        if (!kernelSpectrum) {
            ++timing.kernelCacheMisses;
            auto built = std::make_shared<DeviceBuffer<cufftComplex>>();
            DeviceBuffer<float> deviceKernel;
            if (!timeCall(timing.kernelFftMs, [&] {
                    return makeKernelSpectrumVkFFTR2C(kernel, paddedWidth, paddedHeight,
                                                      kernelPlanPtr, stream, deviceKernel,
                                                      *built, error);
                })) {
                return false;
            }
            std::lock_guard<std::mutex> lock(r2cKernelSpectrumMutex);
            kernelSpectrum = built;
            insertR2CKernelSpectrumCache(vkfftR2CKernelSpectrumCache,
                                         vkfftR2CKernelSpectrumStamps,
                                         vkfftR2CKernelSpectrumBytes,
                                         cacheKey,
                                         built);
        }

        DeviceBuffer<float>* workStack = nullptr;
        if (!getFloatScratch("render-mono-rgb-vkfft-r2c:" + cacheNamespace + ":" + stackDims,
                             workSliceFloats * 3U,
                             &workStack)) {
            return false;
        }
        dim3 block(16, 16);
        dim3 padGrid((paddedWidth + block.x - 1) / block.x,
                     (paddedHeight + block.y - 1) / block.y);
        padRealToFloatStrideKernel<<<padGrid, block, 0, stream>>>(
            srcRPlane.ptr, width, height, paddedWidth, paddedHeight,
            2 * halfWidth, workStack->ptr);
        padRealToFloatStrideKernel<<<padGrid, block, 0, stream>>>(
            srcGPlane.ptr, width, height, paddedWidth, paddedHeight,
            2 * halfWidth, workStack->ptr + workSliceFloats);
        padRealToFloatStrideKernel<<<padGrid, block, 0, stream>>>(
            srcBPlane.ptr, width, height, paddedWidth, paddedHeight,
            2 * halfWidth, workStack->ptr + 2U * workSliceFloats);
        if (!checkCuda(cudaGetLastError(), "padRealToFloatStrideKernel-mono-rgb", error) ||
            !timeCall(timing.sourceFftMs, [&] {
                return execVkfftR2CSliceStack(&rgbPlan,
                                              workStack->ptr,
                                              false,
                                              workSliceFloats,
                                              3,
                                              perSliceR2C,
                                              error);
            })) {
            return false;
        }
        const int mulBlock = 256;
        const int mulGrid = static_cast<int>((halfCount + mulBlock - 1) / mulBlock);
        multiplyComplexSharedKernelOverStackKernel<<<mulGrid, mulBlock, 0, stream>>>(
            kernelSpectrum->ptr,
            reinterpret_cast<cufftComplex*>(workStack->ptr),
            halfCount,
            3);
        if (!checkCuda(cudaGetLastError(), "multiplyComplexSharedKernelOverStackKernel", error)) {
            return false;
        }
        if (!timeCall(timing.convolutionMs, [&] {
                return execVkfftR2CSliceStack(&rgbPlan,
                                              workStack->ptr,
                                              true,
                                              workSliceFloats,
                                              3,
                                              perSliceR2C,
                                              error);
            })) {
            return false;
        }

        dim3 extractGrid((width + block.x - 1) / block.x,
                         (height + block.y - 1) / block.y);
        const float invScale = 1.0f / static_cast<float>(paddedWidth * paddedHeight);
        extractClampRgbR2CStackKernel<<<extractGrid, block, 0, stream>>>(
            workStack->ptr,
            paddedWidth + 2,
            workSliceFloats,
            width,
            height,
            invScale,
            dst.r.ptr,
            dst.g.ptr,
            dst.b.ptr);
        if (!checkCuda(cudaGetLastError(), "extractClampRgbR2CStackKernel", error)) {
            if (error != nullptr && error->empty()) *error = stagePrefix;
            return false;
        }
        return true;
    };
    auto renderFromBinsStable = [&](CudaFftSubsystem subsystem,
                                    const std::vector<LensDiffPsfBin>& bins,
                                    PlaneSet& outEffect,
                                    PlaneSet* outCore,
                                    PlaneSet* outStructure,
                                    float* outEffectEnergyAccum,
                                    int stackSlot,
                                    PlaneSet* fusedAccumTarget,
                                    int fusedZoneX,
                                    int fusedZoneY,
                                    bool* outFusedAccumulated) -> bool {
        if (!allocatePlaneSet(outEffect)) {
            if (error) *error = "cuda-alloc-zone-effect";
            return false;
        }
        const bool localNeedCore = outCore != nullptr;
        const bool localNeedStructure = outStructure != nullptr;
        if ((localNeedCore && !allocatePlaneSet(*outCore)) ||
            (localNeedStructure && !allocatePlaneSet(*outStructure))) {
            if (error) *error = "cuda-alloc-zone-split";
            return false;
        }

        if (params.spectralMode == LensDiffSpectralMode::Mono) {
            const bool useMonoR2C = vkfftR2CConfigEnabled;
            const CudaFftBackend monoBackend =
                subsystem == CudaFftSubsystem::FieldRender ? fieldRequestedFftBackend : globalRequestedFftBackend;
            const bool fastMonoRgbR2C =
                !splitMode && !localNeedCore && !localNeedStructure &&
                monoBackend == CudaFftBackend::VkFFT && useMonoR2C;
            if (fastMonoRgbR2C) {
                if (!convolveMonoRgbVkFFTR2CStable(redistributedR, redistributedG, redistributedB,
                                                   bins.front().full, subsystem, outEffect,
                                                   "cuda-convolve-zone-full")) {
                    return false;
                }
                return true;
            }
            PlaneSet fullEffect;
            if (!splitMode && !allocatePlaneSet(fullEffect)) {
                if (error) *error = "cuda-alloc-zone-full";
                return false;
            }

            if (!splitMode &&
                !convolvePlaneSetStable(redistributedR, redistributedG, redistributedB, bins.front().full, subsystem, fullEffect, "cuda-convolve-zone-full")) {
                return false;
            }
            if (localNeedCore &&
                !convolvePlaneSetStable(redistributedR, redistributedG, redistributedB, bins.front().core, subsystem, *outCore, "cuda-convolve-zone-core")) {
                return false;
            }
            if (localNeedStructure &&
                !convolvePlaneSetStable(redistributedR, redistributedG, redistributedB, bins.front().structure, subsystem, *outStructure, "cuda-convolve-zone-structure")) {
                return false;
            }

            if (splitMode) {
                if (params.coreShoulder > 0.0) {
                    applyShoulderKernel<<<flatGrid, flatBlock, 0, stream>>>(
                        outCore->r.ptr, outCore->g.ptr, outCore->b.ptr, pixelCount, static_cast<float>(params.coreShoulder));
                    if (!checkCuda(cudaGetLastError(), "applyShoulderKernel-zone-core", error)) {
                        return false;
                    }
                }
                if (params.structureShoulder > 0.0) {
                    applyShoulderKernel<<<flatGrid, flatBlock, 0, stream>>>(
                        outStructure->r.ptr, outStructure->g.ptr, outStructure->b.ptr, pixelCount, static_cast<float>(params.structureShoulder));
                    if (!checkCuda(cudaGetLastError(), "applyShoulderKernel-zone-structure", error)) {
                        return false;
                    }
                }
                combineRgbKernel<<<flatGrid, flatBlock, 0, stream>>>(
                    outCore->r.ptr, outCore->g.ptr, outCore->b.ptr,
                    outStructure->r.ptr, outStructure->g.ptr, outStructure->b.ptr,
                    pixelCount,
                    static_cast<float>(std::max(0.0, params.coreGain)),
                    static_cast<float>(std::max(0.0, params.structureGain)),
                    outEffect.r.ptr, outEffect.g.ptr, outEffect.b.ptr);
                return checkCuda(cudaGetLastError(), "combineRgbKernel-zone-mono", error);
            }
            return copyPlaneSet(fullEffect, outEffect, "cudaMemcpyAsync-zone-effect");
        }

        const LensDiffSpectrumConfig zoneSpectrumConfig = BuildLensDiffSpectrumConfig(params, bins);
        const CudaFftBackend spectralBackend =
            subsystem == CudaFftSubsystem::FieldRender ? fieldRequestedFftBackend : globalRequestedFftBackend;
        const bool useVkfftR2C = vkfftR2CConfigEnabled;
        const bool fusedSplitAccum =
            splitMode && fusedAccumTarget != nullptr &&
            spectralBackend == CudaFftBackend::VkFFT && useVkfftR2C &&
            params.spectralMode != LensDiffSpectralMode::Mono &&
            zoneSpectrumConfig.binCount <= kLensDiffMaxSpectralBins &&
            splitFusedConfigEnabled;
        // Effects to convolve: Full for physical look, Core+Structure
        // for split look. All needed kernels share one padded grid.
        struct SpectralEffectWork {
            FieldEffectKind kind;
            SpectralPlaneSet* binsOut;
        };
        SpectralPlaneSet fullBins;
        SpectralPlaneSet coreBins;
        SpectralPlaneSet structureBins;
        std::vector<SpectralEffectWork> effectWork;
        if (!splitMode) {
            effectWork.push_back({FieldEffectKind::Full, &fullBins});
            if (localNeedCore) effectWork.push_back({FieldEffectKind::Core, &coreBins});
            if (localNeedStructure) effectWork.push_back({FieldEffectKind::Structure, &structureBins});
        } else {
            if (fusedSplitAccum || localNeedCore) effectWork.push_back({FieldEffectKind::Core, &coreBins});
            if (fusedSplitAccum || localNeedStructure) effectWork.push_back({FieldEffectKind::Structure, &structureBins});
        }
        int maxKernelSize = 1;
        for (const auto& bin : bins) {
            for (const auto& work : effectWork) {
                maxKernelSize = std::max(maxKernelSize, kernelForEffect(bin, work.kind).size);
            }
        }
        if (std::getenv("LENSDIFF_DEBUG_KERNEL_SIZES")) {
            for (const auto& bin : bins) {
                std::fprintf(stderr, "DBG kernel nm=%.0f full=%d core=%d structure=%d\n", bin.wavelengthNm,
                             bin.full.size, bin.core.size, bin.structure.size);
            }
            std::fprintf(stderr, "DBG spectral maxKernel=%d padded=%dx%d\n", maxKernelSize,
                         nextFastFourierSize(width + maxKernelSize - 1),
                         nextFastFourierSize(height + maxKernelSize - 1));
        }
        const int paddedWidth = nextFastFourierSize(width + maxKernelSize - 1);
        const int paddedHeight = nextFastFourierSize(height + maxKernelSize - 1);
        const std::string& spectralCacheNamespace =
            subsystem == CudaFftSubsystem::FieldRender ? fieldCacheNamespace : globalCacheNamespace;

        // Only the active bins are allocated; inactive slots are never
        // read (mapBins substitutes bins[0] for them), which avoids up
        // to 18 full-frame allocations + memsets for 3-bin modes.
        auto allocateSpectral = [&](SpectralPlaneSet& set, int activeBins) -> bool {
            for (int i = 0; i < activeBins; ++i) {
                if (!set.bins[static_cast<std::size_t>(i)].allocate(pixelCount)) {
                    return false;
                }
            }
            return true;
        };
        auto mapBinsStable = [&](const SpectralPlaneSet& srcBins, PlaneSet& dst) -> bool {
            SpectralMapConfigGpu mapConfig {};
            mapConfig.binCount = zoneSpectrumConfig.binCount;
            for (int i = 0; i < kLensDiffMaxSpectralBins * 3; ++i) {
                mapConfig.naturalMatrix[static_cast<std::size_t>(i)] = zoneSpectrumConfig.naturalMatrix[static_cast<std::size_t>(i)];
                mapConfig.styleMatrix[static_cast<std::size_t>(i)] = zoneSpectrumConfig.styleMatrix[static_cast<std::size_t>(i)];
            }
            // Inactive slots (not allocated) substitute bins[0]; the
            // kernel only reads bins < binCount.
            const float* binPtrs[kLensDiffMaxSpectralBins];
            for (int i = 0; i < kLensDiffMaxSpectralBins; ++i) {
                binPtrs[i] = i < zoneSpectrumConfig.binCount ? srcBins.bins[static_cast<std::size_t>(i)].ptr
                                                            : srcBins.bins[0].ptr;
            }
            mapSpectralKernel<<<flatGrid, flatBlock, 0, stream>>>(
                binPtrs[0], binPtrs[1], binPtrs[2],
                binPtrs[3], binPtrs[4], binPtrs[5],
                binPtrs[6], binPtrs[7], binPtrs[8],
                pixelCount,
                mapConfig,
                static_cast<float>(std::clamp(params.spectrumForce, 0.0, 1.0)),
                static_cast<float>(std::max(0.0, params.spectrumSaturation)),
                params.chromaticAffectsLuma ? 1 : 0,
                dst.r.ptr, dst.g.ptr, dst.b.ptr);
            return checkCuda(cudaGetLastError(), "mapSpectralKernel-zone", error);
        };
        bool fusedSpectralMapDone = false;
        bool fusedAccumDone = false;
        auto runFusedR2CMapAccumulate = [&](const float* stackPtr,
                                            int rowStrideFloats,
                                            std::size_t sliceStrideFloats,
                                            int zoneX,
                                            int zoneY,
                                            const char* stageName) -> bool {
            SpectralMapConfigGpu mapConfig {};
            mapConfig.binCount = zoneSpectrumConfig.binCount;
            for (int i = 0; i < kLensDiffMaxSpectralBins * 3; ++i) {
                mapConfig.naturalMatrix[static_cast<std::size_t>(i)] =
                    zoneSpectrumConfig.naturalMatrix[static_cast<std::size_t>(i)];
                mapConfig.styleMatrix[static_cast<std::size_t>(i)] =
                    zoneSpectrumConfig.styleMatrix[static_cast<std::size_t>(i)];
            }
            const float invScale = 1.0f / static_cast<float>(paddedWidth * paddedHeight);
            const int regionX = zoneX == 2 ? width / 2 : 0;
            const int regionY = zoneY == 2 ? height / 2 : 0;
            const int regionEndX = zoneX == 0 ? width / 2 : width;
            const int regionEndY = zoneY == 0 ? height / 2 : height;
            const int regionWidth = std::max(0, regionEndX - regionX);
            const int regionHeight = std::max(0, regionEndY - regionY);
            const int regionGrid = static_cast<int>(
                (static_cast<std::size_t>(regionWidth) * static_cast<std::size_t>(regionHeight) +
                 flatBlock - 1) / flatBlock);
            mapSpectralR2CStackAccumulateKernel<<<regionGrid, flatBlock, 0, stream>>>(
                stackPtr,
                rowStrideFloats,
                sliceStrideFloats,
                width,
                height,
                zoneSpectrumConfig.binCount,
                invScale,
                mapConfig,
                static_cast<float>(std::clamp(params.spectrumForce, 0.0, 1.0)),
                static_cast<float>(std::max(0.0, params.spectrumSaturation)),
                params.chromaticAffectsLuma ? 1 : 0,
                zoneX,
                zoneY,
                regionX,
                regionY,
                regionWidth,
                regionHeight,
                fusedAccumTarget->r.ptr,
                fusedAccumTarget->g.ptr,
                fusedAccumTarget->b.ptr);
            const bool mapOk = checkCuda(cudaGetLastError(), stageName, error);
            if (mapOk) {
                fusedSpectralMapDone = true;
                fusedAccumDone = true;
                if (outFusedAccumulated != nullptr) {
                    *outFusedAccumulated = true;
                }
            }
            return mapOk;
        };
        auto runFusedR2CMap = [&](const float* stackPtr,
                                  int rowStrideFloats,
                                  std::size_t sliceStrideFloats,
                                  const char* stageName) -> bool {
            SpectralMapConfigGpu mapConfig {};
            mapConfig.binCount = zoneSpectrumConfig.binCount;
            for (int i = 0; i < kLensDiffMaxSpectralBins * 3; ++i) {
                mapConfig.naturalMatrix[static_cast<std::size_t>(i)] =
                    zoneSpectrumConfig.naturalMatrix[static_cast<std::size_t>(i)];
                mapConfig.styleMatrix[static_cast<std::size_t>(i)] =
                    zoneSpectrumConfig.styleMatrix[static_cast<std::size_t>(i)];
            }
            const float invScale = 1.0f / static_cast<float>(paddedWidth * paddedHeight);
            mapSpectralR2CStackKernel<<<flatGrid, flatBlock, 0, stream>>>(
                stackPtr,
                rowStrideFloats,
                sliceStrideFloats,
                width,
                height,
                zoneSpectrumConfig.binCount,
                invScale,
                mapConfig,
                static_cast<float>(std::clamp(params.spectrumForce, 0.0, 1.0)),
                static_cast<float>(std::max(0.0, params.spectrumSaturation)),
                params.chromaticAffectsLuma ? 1 : 0,
                outEffect.r.ptr,
                outEffect.g.ptr,
                outEffect.b.ptr,
                outEffectEnergyAccum);
            const bool mapOk = checkCuda(cudaGetLastError(), stageName, error);
            if (mapOk) {
                fusedSpectralMapDone = true;
                if (outEffectEnergyAccum != nullptr) {
                    effectEnergyFused = true;
                }
            }
            return mapOk;
        };

        const bool fuseR2CMapToRgb =
            ((spectralBackend == CudaFftBackend::VkFFT && useVkfftR2C) ||
             spectralBackend == CudaFftBackend::CuFFT) &&
            !splitMode && !localNeedCore && !localNeedStructure &&
            zoneSpectrumConfig.binCount <= kLensDiffMaxSpectralBins;
        bool ok = !effectWork.empty();
        if (ok && !splitMode && !fuseR2CMapToRgb) {
            ok = allocateSpectral(fullBins, zoneSpectrumConfig.binCount);
        }
        if (ok && localNeedCore && !fusedSplitAccum) {
            ok = allocateSpectral(coreBins, zoneSpectrumConfig.binCount);
        }
        if (ok && localNeedStructure && !fusedSplitAccum) {
            ok = allocateSpectral(structureBins, zoneSpectrumConfig.binCount);
        }
        if (!ok) {
            if (error && error->empty()) *error = "cuda-alloc-zone-spectral";
            return false;
        }

        // One driver forward FFT (cached per frame), kernel spectra
        // from the persistent kernel-spectrum cache, and a single
        // batched inverse over (effect x bin) slices instead of one
        // forward + inverse pair per bin per effect. Split mode at
        // 4K previously ran 21 FFTs; steady state is now 1 forward
        // + 1 batch=10 inverse.
        const int activeBins = std::min<int>(static_cast<int>(bins.size()), kLensDiffMaxSpectralBins);
        const int sliceCount = static_cast<int>(effectWork.size()) * activeBins;
        const std::string stackDims = std::to_string(paddedWidth) + "x" + std::to_string(paddedHeight);
        // Kernel-stack cache keys must include the actual kernel values:
        // field-phase zones have different PSFs per zone while sharing
        // psf/field hashes and dimensions, so without this every zone
        // would reuse the first zone's spectrum stack.
        std::uint64_t kernelStackSignature = 1469598103934665603ull;
        for (const auto& work : effectWork) {
            for (int binIndex = 0; binIndex < activeBins; ++binIndex) {
                kernelStackSignature ^= sampledKernelValueHash(
                    kernelForEffect(bins[static_cast<std::size_t>(binIndex)], work.kind));
                kernelStackSignature *= 1099511628211ull;
            }
        }
        const std::string kernelStackSignatureText =
            ":" + std::to_string(static_cast<unsigned long long>(kernelStackSignature));
        DeviceBuffer<cufftComplex>* driverSpectrum = nullptr;
        DeviceBuffer<cufftComplex>* kernelStack = nullptr;
        DeviceBuffer<cufftComplex>* tempSpectrum = nullptr;
        DeviceBuffer<float>* planeStack = nullptr;
        CudaFftPlanLease plan;
        // cuFFT subsystems use the half-width R2C/C2R form: driver and
        // kernel spectra are half as wide, and the inverse writes real
        // planes directly. VkFFT subsystems keep the C2C batched path.
        if (spectralBackend == CudaFftBackend::CuFFT) {
            const std::size_t halfCount = static_cast<std::size_t>(paddedWidth / 2 + 1) * paddedHeight;
            std::string r2cKernelStackKey = spectralCacheNamespace + ":" +
                std::to_string(static_cast<unsigned long long>(timing.psfKeyHash)) + ":" +
                std::to_string(static_cast<unsigned long long>(timing.fieldKeyHash)) + ":" + stackDims + ":" +
                std::to_string(sliceCount) + kernelStackSignatureText + ":r2c:";
            for (const auto& work : effectWork) {
                r2cKernelStackKey += std::to_string(static_cast<int>(work.kind)) + ",";
            }
            bool r2cStackBuilt = false;
            {
                std::lock_guard<std::mutex> lock(r2cKernelSpectrumMutex);
                r2cStackBuilt = r2cKernelStackBuiltKeys.count(r2cKernelStackKey) != 0;
            }
            DeviceBuffer<float> driverPaddedReal;
            DeviceBuffer<cufftComplex> driverR2CLocal;
            DeviceBuffer<cufftComplex>* driverR2C = &driverR2CLocal;
            DeviceBuffer<cufftComplex>* r2cKernelStack = nullptr;
            DeviceBuffer<cufftComplex>* r2cTempSpectrum = nullptr;
            DeviceBuffer<float>* r2cPlaneStack = nullptr;
            auto getOrCreateCufftR2CPlan =
                [&](auto& cache,
                    const std::string& key,
                    bool isInverse,
                    int batchCount,
                    std::shared_ptr<CufftR2CPlanCacheEntry>* outEntry) -> bool {
                    {
                        std::lock_guard<std::mutex> lock(r2cKernelSpectrumMutex);
                        auto it = cache.find(key);
                        if (it != cache.end() && it->second && it->second->handle != 0) {
                            *outEntry = it->second;
                            return true;
                        }
                    }
                    cufftHandle newHandle = 0;
                    if (!(isInverse
                              ? createPlanC2RBatch(&newHandle, paddedWidth, paddedHeight,
                                                   batchCount, stream, error)
                              : createPlanR2C(&newHandle, paddedWidth, paddedHeight, stream, error))) {
                        return false;
                    }
                    auto newEntry = std::make_shared<CufftR2CPlanCacheEntry>();
                    newEntry->handle = newHandle;
                    std::lock_guard<std::mutex> lock(r2cKernelSpectrumMutex);
                    auto it = cache.find(key);
                    if (it != cache.end() && it->second && it->second->handle != 0) {
                        *outEntry = it->second;
                        newEntry->handle = 0;
                        cufftDestroy(newHandle);
                    } else {
                        // Bound the plan caches by dropping entries that no
                        // render currently holds; this cache only grows with
                        // padded geometry and stream churn.
                        constexpr std::size_t kMaxCufftR2CPlanEntries = 64U;
                        if (cache.size() >= kMaxCufftR2CPlanEntries) {
                            for (auto evict = cache.begin();
                                 evict != cache.end() && cache.size() >= kMaxCufftR2CPlanEntries;) {
                                if (evict->second && evict->second.use_count() == 1) {
                                    evict = cache.erase(evict);
                                } else {
                                    ++evict;
                                }
                            }
                        }
                        cache[key] = newEntry;
                        *outEntry = newEntry;
                    }
                    return true;
                };
            const std::string planStreamKey =
                std::to_string(reinterpret_cast<std::uintptr_t>(stream)) + ":";
            std::shared_ptr<CufftR2CPlanCacheEntry> r2cPlanEntry;
            std::shared_ptr<CufftR2CPlanCacheEntry> c2rPlanEntry;
            ok = ok && getOrCreateCufftR2CPlan(
                           r2cPlanCache, planStreamKey + stackDims + ":r2c", false, 1, &r2cPlanEntry);
            ok = ok && getOrCreateCufftR2CPlan(
                           c2rPlanCache,
                           planStreamKey + stackDims + ":" + std::to_string(sliceCount) + ":c2r",
                           true,
                           sliceCount,
                           &c2rPlanEntry);
            std::unique_lock<std::mutex> r2cPlanLock;
            std::unique_lock<std::mutex> c2rPlanLock;
            cufftHandle r2cPlan = 0;
            cufftHandle c2rPlan = 0;
            if (ok) {
                // cuFFT plans are single-stream-use; serialize use of a
                // cached plan across concurrent renders and bind it to the
                // caller's stream.
                r2cPlanLock = std::unique_lock<std::mutex>(r2cPlanEntry->useMutex);
                c2rPlanLock = std::unique_lock<std::mutex>(c2rPlanEntry->useMutex);
                r2cPlan = r2cPlanEntry->handle;
                c2rPlan = c2rPlanEntry->handle;
                ok = checkCufft(cufftSetStream(r2cPlan, stream), "cufftSetStream-r2c-cache", error) &&
                     checkCufft(cufftSetStream(c2rPlan, stream), "cufftSetStream-c2r-cache", error);
            }
            // Persistent half-width driver spectrum, fingerprinted
            // like the C2C cache above.
            {
                const std::uint64_t driverHash = computeSourceFingerprintOnce(redistributedDriver);
                const std::string driverKey = spectralCacheNamespace + ":" + std::to_string(width) + "x" +
                    std::to_string(height) + ":" + stackDims + ":driver-r2c";
                std::shared_ptr<DeviceBuffer<cufftComplex>> persistentSpectrum;
                {
                    std::lock_guard<std::mutex> lock(r2cKernelSpectrumMutex);
                    auto driverIt = r2cDriverSpectrumCache.find(driverKey);
                    if (driverHash != 0 && driverIt != r2cDriverSpectrumCache.end() &&
                        driverIt->second.sourcePtr == redistributedDriver.ptr &&
                        driverIt->second.fingerprint == driverHash &&
                        driverIt->second.spectrum &&
                        driverIt->second.spectrum->ptr != nullptr) {
                        driverIt->second.stamp = ++r2cKernelSpectrumStamp;
                        persistentSpectrum = driverIt->second.spectrum;
                    }
                }
                if (persistentSpectrum) {
                    driverR2C = retainPersistentDriverSpectrum(persistentSpectrum);
                } else {
                    ok = ok && makeImageSpectrumR2C(redistributedDriver.ptr, width, height, paddedWidth,
                                                    paddedHeight, r2cPlan, stream, driverPaddedReal,
                                                    driverR2CLocal, error);
                    if (ok && driverHash != 0) {
                        auto built = std::make_shared<DeviceBuffer<cufftComplex>>(std::move(driverR2CLocal));
                        {
                            std::lock_guard<std::mutex> lock(r2cKernelSpectrumMutex);
                            storePersistentDriverSpectrumLocked(
                                r2cDriverSpectrumCache,
                                r2cDriverSpectrumBytes,
                                r2cKernelSpectrumStamp,
                                driverKey,
                                built,
                                driverHash,
                                redistributedDriver.ptr,
                                kDriverSpectrumBudgetBytes);
                        }
                        driverR2C = retainPersistentDriverSpectrum(built);
                    }
                }
            }
            bool r2cStackScratchFresh = false;
            const std::string r2cZoneTempKey = spectralCacheNamespace + ":" + stackDims + ":" +
                std::to_string(sliceCount) + ":" +
                std::to_string(reinterpret_cast<std::uintptr_t>(stream));
            ok = ok &&
                 getComplexScratch("render-kernel-stack-r2c:" + r2cKernelStackKey,
                                   halfCount * static_cast<std::size_t>(sliceCount), &r2cKernelStack,
                                   &r2cStackScratchFresh) &&
                 getComplexScratch("render-temp-spectrum-r2c:" + r2cZoneTempKey,
                                   halfCount * static_cast<std::size_t>(sliceCount), &r2cTempSpectrum) &&
                 getFloatScratch("render-plane-stack-r2c:" + r2cZoneTempKey,
                                 static_cast<std::size_t>(paddedWidth) * static_cast<std::size_t>(paddedHeight) *
                                     static_cast<std::size_t>(sliceCount),
                                 &r2cPlaneStack);
            // A rebuilt scratch buffer has no kernel contents yet even if
            // its key was built earlier (then evicted), so rebuild.
            if (r2cStackScratchFresh) {
                r2cStackBuilt = false;
            }
            if (ok && !r2cStackBuilt) {
                DeviceBuffer<float> deviceKernel;
                DeviceBuffer<float> paddedReal;
                for (int effectIndex = 0; effectIndex < static_cast<int>(effectWork.size()) && ok; ++effectIndex) {
                    for (int binIndex = 0; binIndex < activeBins && ok; ++binIndex) {
                        const LensDiffKernel& kernel = kernelForEffect(
                            bins[static_cast<std::size_t>(binIndex)],
                            effectWork[static_cast<std::size_t>(effectIndex)].kind);
                        const std::string cacheKey = spectralCacheNamespace + ":" +
                            std::to_string(static_cast<unsigned long long>(sampledKernelValueHash(kernel))) + ":" +
                            std::to_string(kernel.size) + ":" + stackDims + ":r2c";
                        std::shared_ptr<DeviceBuffer<cufftComplex>> kernelSpectrumShared;
                        DeviceBuffer<cufftComplex>* kernelSpectrum = nullptr;
                        {
                            std::lock_guard<std::mutex> lock(r2cKernelSpectrumMutex);
                            auto it = r2cKernelSpectrumCache.find(cacheKey);
                            if (it != r2cKernelSpectrumCache.end() && it->second) {
                                kernelSpectrumShared = it->second;
                                kernelSpectrum = kernelSpectrumShared.get();
                                r2cKernelSpectrumStamps[cacheKey] = ++r2cKernelSpectrumStamp;
                            }
                        }
                        if (kernelSpectrum == nullptr) {
                            auto built = std::make_shared<DeviceBuffer<cufftComplex>>();
                            ok = makeKernelSpectrumR2C(kernel, paddedWidth, paddedHeight, r2cPlan, stream,
                                                        deviceKernel, paddedReal, *built, error);
                            if (ok) {
                                std::lock_guard<std::mutex> lock(r2cKernelSpectrumMutex);
                                insertR2CKernelSpectrumCache(r2cKernelSpectrumCache,
                                                             r2cKernelSpectrumStamps,
                                                             r2cKernelSpectrumBytes,
                                                             cacheKey,
                                                             built);
                                kernelSpectrumShared = built;
                                kernelSpectrum = kernelSpectrumShared.get();
                            }
                        }
                        if (ok) {
                            const int slice = effectIndex * activeBins + binIndex;
                            ok = checkCuda(cudaMemcpyAsync(r2cKernelStack->ptr + halfCount * static_cast<std::size_t>(slice),
                                                           kernelSpectrum->ptr,
                                                           halfCount * sizeof(cufftComplex),
                                                           cudaMemcpyDeviceToDevice, stream),
                                           "cudaMemcpyAsync-render-kernel-stack-r2c", error);
                        }
                    }
                }
                if (ok) {
                    std::lock_guard<std::mutex> lock(r2cKernelSpectrumMutex);
                    if (r2cKernelStackBuiltKeys.size() > 2048U) {
                        r2cKernelStackBuiltKeys.clear();
                    }
                    r2cKernelStackBuiltKeys.insert(r2cKernelStackKey);
                }
            }
            if (ok) {
                ok = timeCall(timing.convolutionMs, [&] {
                    return convolveSpectrumStackR2CToPlaneStack(*driverR2C, *r2cKernelStack, width, height,
                                                                paddedWidth, paddedHeight, sliceCount, c2rPlan,
                                                                stream, *r2cTempSpectrum, *r2cPlaneStack,
                                                                !fuseR2CMapToRgb, &timing, error);
                });
            }
            if (ok && fuseR2CMapToRgb) {
                ok = runFusedR2CMap(r2cPlaneStack->ptr,
                                    paddedWidth,
                                    static_cast<std::size_t>(paddedWidth) *
                                        static_cast<std::size_t>(paddedHeight),
                                    "mapSpectralR2CStackKernel-cufft");
            }
            // Crop each padded plane down to the frame.
            if (ok && !fuseR2CMapToRgb) {
                for (int effectIndex = 0; effectIndex < static_cast<int>(effectWork.size()) && ok; ++effectIndex) {
                    SpectralPlaneSet* dst = effectWork[static_cast<std::size_t>(effectIndex)].binsOut;
                    for (int binIndex = 0; binIndex < activeBins && ok; ++binIndex) {
                        const int slice = effectIndex * activeBins + binIndex;
                        ok = checkCuda(cudaMemcpy2DAsync(dst->bins[static_cast<std::size_t>(binIndex)].ptr,
                                                         static_cast<std::size_t>(width) * sizeof(float),
                                                         r2cPlaneStack->ptr +
                                                             static_cast<std::size_t>(paddedWidth) *
                                                                 static_cast<std::size_t>(paddedHeight) *
                                                                 static_cast<std::size_t>(slice),
                                                         static_cast<std::size_t>(paddedWidth) * sizeof(float),
                                                         static_cast<std::size_t>(width) * sizeof(float),
                                                         static_cast<std::size_t>(height), cudaMemcpyDeviceToDevice,
                                                         stream),
                                                       "cudaMemcpy2DAsync-render-plane-stack-r2c", error);
                    }
                }
            }
            // Plans stay cached in r2cPlanCache / c2rPlanCache.
            if (!ok && error && error->empty()) *error = "cuda-convolve-spectral-r2c";
        } else if (spectralBackend == CudaFftBackend::VkFFT && useVkfftR2C) {
            // VkFFT half-width form, mirroring the cuFFT R2C branch:
            // driver and kernel spectra are half as wide and the
            // inverse writes real planes directly.
            const std::size_t halfCount = static_cast<std::size_t>(paddedWidth / 2 + 1) * paddedHeight;
            std::string vkfftR2CKernelStackKey = spectralCacheNamespace + ":" +
                stackDims + ":" +
                std::to_string(sliceCount) + kernelStackSignatureText + ":vkfft-r2c:";
            for (const auto& work : effectWork) {
                vkfftR2CKernelStackKey += std::to_string(static_cast<int>(work.kind)) + ",";
            }
            std::string vkfftR2CScratchSlotKey = spectralCacheNamespace + ":" + stackDims + ":" +
                std::to_string(sliceCount) + ":";
            for (const auto& work : effectWork) {
                vkfftR2CScratchSlotKey += std::to_string(static_cast<int>(work.kind)) + ",";
            }
            if (stackSlot >= 0) {
                vkfftR2CScratchSlotKey += ":slot=" + std::to_string(stackSlot);
            }
            bool vkfftR2CStackBuilt = false;
            {
                std::lock_guard<std::mutex> lock(r2cKernelSpectrumMutex);
                auto it = vkfftR2CStackSlotContent.find(vkfftR2CScratchSlotKey);
                vkfftR2CStackBuilt = it != vkfftR2CStackSlotContent.end() &&
                                     it->second == vkfftR2CKernelStackKey;
            }
            DeviceBuffer<cufftComplex> driverR2CLocal;
            DeviceBuffer<cufftComplex>* driverR2C = &driverR2CLocal;
            DeviceBuffer<cufftComplex>* vkfftR2CKernelStack = nullptr;
            DeviceBuffer<float>* vkfftR2CWorkStack = nullptr;
            LensDiffCudaVkFFTPlanLease driverPlan;
            LensDiffCudaVkFFTPlanLease inversePlan;
            const bool perSliceR2C = cudaVkfftR2CPerSliceEnabled(paddedWidth, paddedHeight);
            auto acquireBranchPlan = [&](int batchCount, LensDiffCudaVkFFTPlanLease* lease) -> bool {
                double initMs = 0.0;
                bool cacheHit = false;
                if (!lensDiffCudaVkFFTAcquirePlan(
                        usePersistentVkfftRepositoryForSubsystem(subsystem, fftPolicy, persistentPlanRepositoryEnabled),
                        cudaVkfftRepositoryTag(subsystem), paddedWidth, paddedHeight, batchCount, stream,
                        &initMs, &cacheHit, lease, error, 1)) {
                    return false;
                }
                timing.vkfftCompileInitMs += initMs;
                if (cacheHit) {
                    ++timing.vkfftPlanCacheHits;
                } else {
                    ++timing.vkfftPlanCacheMisses;
                }
                timing.maxPlanWorkBytes = std::max(timing.maxPlanWorkBytes, lease->workBytes());
                if (CudaSubsystemFftStats* stats = cudaSubsystemFftStats(&timing, subsystem)) {
                    stats->vkfftCompileInitMs += initMs;
                    if (cacheHit) {
                        ++stats->vkfftPlanCacheHits;
                    } else {
                        ++stats->vkfftPlanCacheMisses;
                    }
                    stats->maxPlanWorkBytes = std::max(stats->maxPlanWorkBytes, lease->workBytes());
                }
                return true;
            };
            ok = acquireBranchPlan(1, &driverPlan) &&
                 (perSliceR2C || acquireBranchPlan(sliceCount, &inversePlan));
            LensDiffCudaVkFFTPlanLease* inversePlanPtr =
                perSliceR2C ? &driverPlan : &inversePlan;
            if (ok) {
                const std::uint64_t driverHash = computeSourceFingerprintOnce(redistributedDriver);
                const std::string driverKey = spectralCacheNamespace + ":" + std::to_string(width) + "x" +
                    std::to_string(height) + ":" + stackDims + ":driver-vkfft-r2c";
                std::shared_ptr<DeviceBuffer<cufftComplex>> persistentSpectrum;
                {
                    std::lock_guard<std::mutex> lock(r2cKernelSpectrumMutex);
                    auto driverIt = vkfftR2CDriverSpectrumCache.find(driverKey);
                    if (driverHash != 0 && driverIt != vkfftR2CDriverSpectrumCache.end() &&
                        driverIt->second.sourcePtr == redistributedDriver.ptr &&
                        driverIt->second.fingerprint == driverHash &&
                        driverIt->second.spectrum &&
                        driverIt->second.spectrum->ptr != nullptr) {
                        driverIt->second.stamp = ++r2cKernelSpectrumStamp;
                        persistentSpectrum = driverIt->second.spectrum;
                    }
                }
                if (persistentSpectrum) {
                    driverR2C = retainPersistentDriverSpectrum(persistentSpectrum);
                } else {
                    ok = makeImageSpectrumVkFFTR2C(redistributedDriver.ptr, width, height, paddedWidth,
                                                   paddedHeight, &driverPlan, stream,
                                                   driverR2CLocal, error);
                    if (ok && driverHash != 0) {
                        auto built = std::make_shared<DeviceBuffer<cufftComplex>>(std::move(driverR2CLocal));
                        {
                            std::lock_guard<std::mutex> lock(r2cKernelSpectrumMutex);
                            storePersistentDriverSpectrumLocked(
                                vkfftR2CDriverSpectrumCache,
                                vkfftR2CDriverSpectrumBytes,
                                r2cKernelSpectrumStamp,
                                driverKey,
                                built,
                                driverHash,
                                redistributedDriver.ptr,
                                kDriverSpectrumBudgetBytes);
                        }
                        driverR2C = retainPersistentDriverSpectrum(built);
                    }
                }
            }
            bool vkfftR2CScratchFresh = false;
            ok = ok &&
                 getComplexScratch("render-kernel-stack-vkfft-r2c:" + vkfftR2CScratchSlotKey,
                                   halfCount * static_cast<std::size_t>(sliceCount), &vkfftR2CKernelStack,
                                   &vkfftR2CScratchFresh) &&
                 getFloatScratch("render-work-stack-vkfft-r2c:" + spectralCacheNamespace + ":" + stackDims +
                                     ":" + std::to_string(sliceCount) + ":" +
                                     std::to_string(reinterpret_cast<std::uintptr_t>(stream)),
                                 static_cast<std::size_t>(paddedWidth + 2) * paddedHeight *
                                     static_cast<std::size_t>(sliceCount),
                                 &vkfftR2CWorkStack);
            if (vkfftR2CScratchFresh) {
                vkfftR2CStackBuilt = false;
            }
            if (ok && !vkfftR2CStackBuilt) {
                // Build all (effect x bin) kernel spectra in place. Large
                // grids use repeated batch=1 R2C transforms (VkFFT's batch>1
                // plan is slower per slice there); smaller grids keep the one
                // batched forward transform.
                ok = timeCall(timing.kernelFftMs, [&] {
                    const std::size_t rowStrideFloats = static_cast<std::size_t>(paddedWidth + 2);
                    const std::size_t sliceStrideFloats = rowStrideFloats * static_cast<std::size_t>(paddedHeight);
                    if (!checkCuda(cudaMemsetAsync(vkfftR2CKernelStack->ptr,
                                                   0,
                                                   halfCount * static_cast<std::size_t>(sliceCount) *
                                                       sizeof(cufftComplex),
                                                   stream),
                                   "cudaMemsetAsync-render-kernel-stack-vkfft-r2c", error)) {
                        return false;
                    }
                    // Slice kernels: CUDA lazy host bins retain finalized
                    // kernels device-resident, so scatter directly from the
                    // cached device buffers. Fall back to the packed host
                    // staging upload when any slice still has host values.
                    std::vector<const LensDiffKernel*> sliceKernels(static_cast<std::size_t>(sliceCount), nullptr);
                    std::vector<const float*> residentSliceValues(static_cast<std::size_t>(sliceCount), nullptr);
                    bool allSlicesResident = true;
                    std::size_t totalKernelValues = 0;
                    for (int effectIndex = 0; effectIndex < static_cast<int>(effectWork.size()); ++effectIndex) {
                        for (int binIndex = 0; binIndex < activeBins; ++binIndex) {
                            const int slice = effectIndex * activeBins + binIndex;
                            const LensDiffKernel& kernel = kernelForEffect(
                                bins[static_cast<std::size_t>(binIndex)],
                                effectWork[static_cast<std::size_t>(effectIndex)].kind);
                            sliceKernels[static_cast<std::size_t>(slice)] = &kernel;
                            const float* resident = cudaKernelDeviceValues(kernel);
                            residentSliceValues[static_cast<std::size_t>(slice)] = resident;
                            if (resident == nullptr) {
                                allSlicesResident = false;
                            }
                            totalKernelValues += cudaKernelValueCount(kernel);
                        }
                    }
                    DeviceBuffer<float> deviceKernel;
                    std::vector<std::size_t> sliceOffsets(static_cast<std::size_t>(sliceCount), 0);
                    if (!allSlicesResident) {
                        std::vector<float> packedKernelValues;
                        if (totalKernelValues > 0) {
                            packedKernelValues.reserve(totalKernelValues);
                            for (int slice = 0; slice < sliceCount; ++slice) {
                                sliceOffsets[static_cast<std::size_t>(slice)] = packedKernelValues.size();
                                const LensDiffKernel* kernel = sliceKernels[static_cast<std::size_t>(slice)];
                                if (kernel != nullptr && !kernel->values.empty()) {
                                    packedKernelValues.insert(packedKernelValues.end(),
                                                              kernel->values.begin(), kernel->values.end());
                                }
                            }
                        }
                        if (!packedKernelValues.empty()) {
                            if (!deviceKernel.allocate(packedKernelValues.size())) {
                                if (error) *error = "cuda-alloc-kernel-stack-vkfft-r2c";
                                return false;
                            }
                            if (!checkCuda(cudaMemcpyAsync(deviceKernel.ptr,
                                                           packedKernelValues.data(),
                                                           packedKernelValues.size() * sizeof(float),
                                                           cudaMemcpyHostToDevice,
                                                           stream),
                                           "cudaMemcpyAsync-kernel-values-stack-vkfft-r2c", error)) {
                                return false;
                            }
                        }
                    }
                    dim3 block(16, 16);
                    for (int slice = 0; slice < sliceCount; ++slice) {
                        const LensDiffKernel* kernel = sliceKernels[static_cast<std::size_t>(slice)];
                        if (kernel == nullptr || kernel->size <= 0) {
                            continue;
                        }
                        const float* sliceValues =
                            allSlicesResident
                                ? residentSliceValues[static_cast<std::size_t>(slice)]
                                : (kernel->values.empty()
                                       ? nullptr
                                       : deviceKernel.ptr + sliceOffsets[static_cast<std::size_t>(slice)]);
                        if (sliceValues == nullptr) {
                            continue;
                        }
                        dim3 grid((kernel->size + block.x - 1) / block.x,
                                  (kernel->size + block.y - 1) / block.y);
                        scatterKernelToFloatStrideSliceKernel<<<grid, block, 0, stream>>>(
                            sliceValues,
                            kernel->size,
                            paddedWidth,
                            paddedHeight,
                            static_cast<int>(rowStrideFloats),
                            sliceStrideFloats,
                            slice,
                            reinterpret_cast<float*>(vkfftR2CKernelStack->ptr));
                        if (!checkCuda(cudaGetLastError(),
                                       "scatterKernelToFloatStrideSliceKernel", error)) {
                            return false;
                        }
                    }
                    return execVkfftR2CSliceStack(inversePlanPtr,
                                                  vkfftR2CKernelStack->ptr,
                                                  false,
                                                  sliceStrideFloats,
                                                  sliceCount,
                                                  perSliceR2C,
                                                  error) &&
                           checkCuda(cudaGetLastError(), "cudaVkFFTExec-kernel-stack-forward", error);
                });
                if (ok) {
                    std::lock_guard<std::mutex> lock(r2cKernelSpectrumMutex);
                    if (vkfftR2CStackSlotContent.size() > 256U) {
                        vkfftR2CStackSlotContent.clear();
                    }
                    vkfftR2CStackSlotContent[vkfftR2CScratchSlotKey] = vkfftR2CKernelStackKey;
                }
            }
            if (ok) {
                std::vector<DeviceBuffer<float>*> outPlanes;
                const bool skipPlaneExtraction = fuseR2CMapToRgb || fusedSplitAccum;
                if (!skipPlaneExtraction) {
                    outPlanes.reserve(static_cast<std::size_t>(sliceCount));
                    for (const auto& work : effectWork) {
                        for (int binIndex = 0; binIndex < activeBins; ++binIndex) {
                            outPlanes.push_back(&work.binsOut->bins[static_cast<std::size_t>(binIndex)]);
                        }
                    }
                }
                const std::vector<DeviceBuffer<float>*>* outPlanesPtr =
                    skipPlaneExtraction ? nullptr : &outPlanes;
                ok = timeCall(timing.convolutionMs, [&] {
                    return convolveSpectrumStackVkFFTR2CToPlanes(*driverR2C, *vkfftR2CKernelStack, width, height,
                                                                 paddedWidth, paddedHeight, sliceCount,
                                                                 inversePlanPtr, stream, *vkfftR2CWorkStack,
                                                                 outPlanesPtr, &timing, error, perSliceR2C);
                });
                if (ok && fuseR2CMapToRgb) {
                    const std::size_t rowStrideFloats = static_cast<std::size_t>(paddedWidth + 2);
                    const std::size_t sliceStrideFloats = rowStrideFloats * static_cast<std::size_t>(paddedHeight);
                    if (fusedAccumTarget != nullptr && outFusedAccumulated != nullptr) {
                        ok = runFusedR2CMapAccumulate(vkfftR2CWorkStack->ptr,
                                                      static_cast<int>(rowStrideFloats),
                                                      sliceStrideFloats,
                                                      fusedZoneX,
                                                      fusedZoneY,
                                                      "mapSpectralR2CStackAccumulateKernel");
                    } else {
                        ok = runFusedR2CMap(vkfftR2CWorkStack->ptr,
                                            static_cast<int>(rowStrideFloats),
                                            sliceStrideFloats,
                                            "mapSpectralR2CStackKernel");
                    }
                } else if (ok && fusedSplitAccum) {
                    const std::size_t rowStrideFloats = static_cast<std::size_t>(paddedWidth + 2);
                    const std::size_t sliceStrideFloats =
                        rowStrideFloats * static_cast<std::size_t>(paddedHeight);
                    const float invScale = 1.0f / static_cast<float>(paddedWidth * paddedHeight);
                    SpectralMapConfigGpu mapConfig {};
                    mapConfig.binCount = zoneSpectrumConfig.binCount;
                    for (int i = 0; i < kLensDiffMaxSpectralBins * 3; ++i) {
                        mapConfig.naturalMatrix[static_cast<std::size_t>(i)] =
                            zoneSpectrumConfig.naturalMatrix[static_cast<std::size_t>(i)];
                        mapConfig.styleMatrix[static_cast<std::size_t>(i)] =
                            zoneSpectrumConfig.styleMatrix[static_cast<std::size_t>(i)];
                    }
                    const int regionX = fusedZoneX == 2 ? width / 2 : 0;
                    const int regionY = fusedZoneY == 2 ? height / 2 : 0;
                    const int regionEndX = fusedZoneX == 0 ? width / 2 : width;
                    const int regionEndY = fusedZoneY == 0 ? height / 2 : height;
                    const int regionWidth = std::max(0, regionEndX - regionX);
                    const int regionHeight = std::max(0, regionEndY - regionY);
                    const int regionGrid = static_cast<int>(
                        (static_cast<std::size_t>(regionWidth) * static_cast<std::size_t>(regionHeight) +
                         flatBlock - 1) / flatBlock);
                    mapSpectralR2CSplitAccumulateKernel<<<regionGrid, flatBlock, 0, stream>>>(
                        vkfftR2CWorkStack->ptr,
                        static_cast<int>(rowStrideFloats),
                        sliceStrideFloats,
                        width,
                        height,
                        zoneSpectrumConfig.binCount,
                        invScale,
                        mapConfig,
                        static_cast<float>(std::clamp(params.spectrumForce, 0.0, 1.0)),
                        static_cast<float>(std::max(0.0, params.spectrumSaturation)),
                        params.chromaticAffectsLuma ? 1 : 0,
                        fusedZoneX,
                        fusedZoneY,
                        regionX,
                        regionY,
                        regionWidth,
                        regionHeight,
                        static_cast<float>(params.coreShoulder),
                        static_cast<float>(params.structureShoulder),
                        static_cast<float>(std::max(0.0, params.coreGain)),
                        static_cast<float>(std::max(0.0, params.structureGain)),
                        outEffect.r.ptr,
                        outEffect.g.ptr,
                        outEffect.b.ptr,
                        outCore != nullptr ? outCore->r.ptr : nullptr,
                        outCore != nullptr ? outCore->g.ptr : nullptr,
                        outCore != nullptr ? outCore->b.ptr : nullptr,
                        outStructure != nullptr ? outStructure->r.ptr : nullptr,
                        outStructure != nullptr ? outStructure->g.ptr : nullptr,
                        outStructure != nullptr ? outStructure->b.ptr : nullptr);
                    ok = checkCuda(cudaGetLastError(),
                                   "mapSpectralR2CSplitAccumulateKernel",
                                   error);
                    if (ok) {
                        fusedSpectralMapDone = true;
                        fusedAccumDone = true;
                        if (outFusedAccumulated != nullptr) {
                            *outFusedAccumulated = true;
                        }
                    }
                }
            }
            if (!ok && error && error->empty()) *error = "cuda-convolve-spectral-vkfft-r2c";
        } else {
        std::string spectralKernelStackKey = spectralCacheNamespace + ":" +
            std::to_string(static_cast<unsigned long long>(timing.psfKeyHash)) + ":" +
            std::to_string(static_cast<unsigned long long>(timing.fieldKeyHash)) + ":" + stackDims + ":" +
            std::to_string(sliceCount) + kernelStackSignatureText + ":";
        for (const auto& work : effectWork) {
            spectralKernelStackKey += std::to_string(static_cast<int>(work.kind)) + ",";
        }
        bool kernelStackBuilt = false;
        {
            std::lock_guard<std::mutex> lock(persistentFieldKernelStackMutex);
            kernelStackBuilt = spectralKernelStackBuiltKeys.count(spectralKernelStackKey) != 0;
        }
        bool kernelStackScratchFresh = false;
        ok = getScalarSourceSpectrumFor(subsystem, spectralCacheNamespace, redistributedDriver,
                                        paddedWidth, paddedHeight, &driverSpectrum) &&
             getComplexScratch("render-kernel-stack:" + spectralKernelStackKey,
                               static_cast<std::size_t>(paddedWidth) * static_cast<std::size_t>(paddedHeight) *
                                   static_cast<std::size_t>(sliceCount),
                               &kernelStack, &kernelStackScratchFresh) &&
             getComplexScratch("render-temp-spectrum:" + spectralCacheNamespace + ":" + stackDims + ":" +
                                   std::to_string(sliceCount),
                               static_cast<std::size_t>(paddedWidth) * static_cast<std::size_t>(paddedHeight) *
                                   static_cast<std::size_t>(sliceCount),
                               &tempSpectrum) &&
             getFloatScratch("render-plane-stack:" + spectralCacheNamespace + ":" + stackDims + ":" +
                                 std::to_string(sliceCount),
                             pixelCount * static_cast<std::size_t>(sliceCount),
                             &planeStack) &&
             getPlanForDimsFor(subsystem, paddedWidth, paddedHeight, sliceCount, &plan);
        if (kernelStackScratchFresh) {
            kernelStackBuilt = false;
        }
        if (ok) {
            const std::size_t paddedCount = static_cast<std::size_t>(paddedWidth) * paddedHeight;
            // Fill the kernel stack from cached kernel spectra, once
            // per PSF/field key; the scratch buffer persists across
            // frames, so later renders reuse the contents.
            if (ok && !kernelStackBuilt) {
                for (int effectIndex = 0; effectIndex < static_cast<int>(effectWork.size()) && ok; ++effectIndex) {
                    for (int binIndex = 0; binIndex < activeBins && ok; ++binIndex) {
                        DeviceBuffer<cufftComplex>* kernelSpectrum = nullptr;
                        ok = getKernelSpectrumFor(subsystem, spectralCacheNamespace,
                                                  kernelForEffect(bins[static_cast<std::size_t>(binIndex)],
                                                                  effectWork[static_cast<std::size_t>(effectIndex)].kind),
                                                  paddedWidth, paddedHeight, &kernelSpectrum);
                        if (ok) {
                            const int slice = effectIndex * activeBins + binIndex;
                            ok = checkCuda(cudaMemcpyAsync(kernelStack->ptr + paddedCount * static_cast<std::size_t>(slice),
                                                           kernelSpectrum->ptr,
                                                           paddedCount * sizeof(cufftComplex),
                                                           cudaMemcpyDeviceToDevice, stream),
                                           "cudaMemcpyAsync-render-kernel-stack", error);
                        }
                    }
                }
                if (ok) {
                    std::lock_guard<std::mutex> lock(persistentFieldKernelStackMutex);
                    if (spectralKernelStackBuiltKeys.size() > 2048U) {
                        spectralKernelStackBuiltKeys.clear();
                    }
                    spectralKernelStackBuiltKeys.insert(spectralKernelStackKey);
                }
            }
            if (ok) {
                // Multiply against the single driver spectrum (stride
                // 1) instead of a replicated source stack.
                ok = timeCall(timing.convolutionMs, [&] {
                    return convolveSpectrumStackToPlaneStack(*driverSpectrum, *kernelStack, subsystem, width,
                                                             height, paddedWidth, paddedHeight, sliceCount, &plan,
                                                             stream, *tempSpectrum, *planeStack, &timing, error, 1);
                });
            }
            // Scatter the plane stack into per-effect SpectralPlaneSets.
            for (int effectIndex = 0; effectIndex < static_cast<int>(effectWork.size()) && ok; ++effectIndex) {
                SpectralPlaneSet* dst = effectWork[static_cast<std::size_t>(effectIndex)].binsOut;
                for (int binIndex = 0; binIndex < activeBins && ok; ++binIndex) {
                    const int slice = effectIndex * activeBins + binIndex;
                    ok = checkCuda(cudaMemcpyAsync(dst->bins[static_cast<std::size_t>(binIndex)].ptr,
                                                   planeStack->ptr + pixelCount * static_cast<std::size_t>(slice),
                                                   pixelCount * sizeof(float),
                                                   cudaMemcpyDeviceToDevice, stream),
                                   "cudaMemcpyAsync-render-plane-stack", error);
                }
            }
        }
        if (!ok && error && error->empty()) *error = "cuda-convolve-spectral-stack";
        }  // end C2C batched path
        if (ok && !splitMode && !fusedSpectralMapDone) {
            ok = mapBinsStable(fullBins, outEffect);
        }
        if (ok && localNeedCore && !fusedSplitAccum) {
            ok = mapBinsStable(coreBins, *outCore);
        }
        if (ok && localNeedStructure && !fusedSplitAccum) {
            ok = mapBinsStable(structureBins, *outStructure);
        }
        if (!ok) {
            return false;
        }

        if (splitMode && !fusedSplitAccum) {
            if (params.coreShoulder > 0.0) {
                applyShoulderKernel<<<flatGrid, flatBlock, 0, stream>>>(
                    outCore->r.ptr, outCore->g.ptr, outCore->b.ptr, pixelCount, static_cast<float>(params.coreShoulder));
                if (!checkCuda(cudaGetLastError(), "applyShoulderKernel-zone-core-spectral", error)) {
                    return false;
                }
            }
            if (params.structureShoulder > 0.0) {
                applyShoulderKernel<<<flatGrid, flatBlock, 0, stream>>>(
                    outStructure->r.ptr, outStructure->g.ptr, outStructure->b.ptr, pixelCount, static_cast<float>(params.structureShoulder));
                if (!checkCuda(cudaGetLastError(), "applyShoulderKernel-zone-structure-spectral", error)) {
                    return false;
                }
            }
            combineRgbKernel<<<flatGrid, flatBlock, 0, stream>>>(
                outCore->r.ptr, outCore->g.ptr, outCore->b.ptr,
                outStructure->r.ptr, outStructure->g.ptr, outStructure->b.ptr,
                pixelCount,
                static_cast<float>(std::max(0.0, params.coreGain)),
                static_cast<float>(std::max(0.0, params.structureGain)),
                outEffect.r.ptr, outEffect.g.ptr, outEffect.b.ptr);
            ok = checkCuda(cudaGetLastError(), "combineRgbKernel-zone-spectral", error);
        }
        return ok;
    };
    auto renderFieldZonesStackedMono = [&](FieldEffectKind effectKind, PlaneSet* outPlaneSet) -> bool {
        PlaneSet* rgbStack = nullptr;
        const int zoneCount = static_cast<int>(fieldPlan.zones.size());
        if (!getPlaneSetScratch("field-mono-rgb-stack:" + std::to_string(static_cast<int>(effectKind)),
                                pixelCount * static_cast<std::size_t>(zoneCount),
                                &rgbStack)) {
            return false;
        }
        return convolveMonoFieldStack(effectKind, rgbStack) &&
               accumulateWeightedRgbStack(*rgbStack, zoneCount, outPlaneSet);
    };
    auto renderFieldZonesStackedSplit = [&](PlaneSet* outEffect, PlaneSet* outCore, PlaneSet* outStructure) -> bool {
        if (!fieldPlan.canonical3x3 || outEffect == nullptr) {
            return false;
        }
        const int zoneCount = static_cast<int>(fieldPlan.zones.size());
        PlaneSet* coreStack = nullptr;
        PlaneSet* structureStack = nullptr;
        if (!getPlaneSetScratch("field-split-core-stack", pixelCount * static_cast<std::size_t>(zoneCount), &coreStack) ||
            !getPlaneSetScratch("field-split-structure-stack", pixelCount * static_cast<std::size_t>(zoneCount), &structureStack)) {
            return false;
        }
        if (params.spectralMode == LensDiffSpectralMode::Mono) {
            if (!convolveMonoFieldStack(FieldEffectKind::Core, coreStack) ||
                !convolveMonoFieldStack(FieldEffectKind::Structure, structureStack) ||
                !applyShoulderStack(*coreStack, zoneCount, static_cast<float>(params.coreShoulder)) ||
                !applyShoulderStack(*structureStack, zoneCount, static_cast<float>(params.structureShoulder))) {
                return false;
            }
            PlaneSet* effectStack = nullptr;
            if (!getPlaneSetScratch("field-split-effect-stack", pixelCount * static_cast<std::size_t>(zoneCount), &effectStack) ||
                !combineRgbStack(*coreStack, *structureStack, zoneCount, effectStack) ||
                !accumulateWeightedRgbStack(*effectStack, zoneCount, outEffect)) {
                return false;
            }
            if (outCore != nullptr && !accumulateWeightedRgbStack(*coreStack, zoneCount, outCore)) {
                return false;
            }
            if (outStructure != nullptr && !accumulateWeightedRgbStack(*structureStack, zoneCount, outStructure)) {
                return false;
            }
            return true;
        }
        DeviceBuffer<float>* corePlaneStack = nullptr;
        DeviceBuffer<float>* structurePlaneStack = nullptr;
        int binCount = std::min<int>(static_cast<int>(fieldPlan.zones.front()->bins.size()), kLensDiffMaxSpectralBins);
        auto convolveSpectralStack = [&](FieldEffectKind effectKind, DeviceBuffer<float>* outPlaneStack) -> bool {
            int maxKernelSize = 1;
            for (const LensDiffFieldZoneCache* zone : fieldPlan.zones) {
                for (int binIndex = 0; binIndex < binCount; ++binIndex) {
                    maxKernelSize = std::max(maxKernelSize, kernelForEffect(zone->bins[static_cast<std::size_t>(binIndex)], effectKind).size);
                }
            }
            const int paddedWidth = nextFastFourierSize(width + maxKernelSize - 1);
            const int paddedHeight = nextFastFourierSize(height + maxKernelSize - 1);
            DeviceBuffer<cufftComplex>* driverSpectrum = nullptr;
            DeviceBuffer<cufftComplex>* sourceStack = nullptr;
            DeviceBuffer<cufftComplex>* kernelStack = nullptr;
            if (!getFieldScalarSourceSpectrum(redistributedDriver, paddedWidth, paddedHeight, &driverSpectrum) ||
                !getReplicatedSpectrumStack(*driverSpectrum,
                                            fieldCacheNamespace + ":field-split-driver:" + std::to_string(paddedWidth) + "x" + std::to_string(paddedHeight) +
                                                ":" + std::to_string(zoneCount * binCount),
                                            1,
                                            zoneCount * binCount,
                                            paddedWidth,
                                            paddedHeight,
                                            &sourceStack) ||
                !buildFieldKernelSpectrumStack(effectKind, paddedWidth, paddedHeight, binCount, 1, 0, zoneCount, &kernelStack)) {
                return false;
            }
            CudaFftPlanLease plan;
            if (!getPlanForDimsFor(CudaFftSubsystem::FieldRender, paddedWidth, paddedHeight, zoneCount * binCount, &plan)) {
                return false;
            }
            const std::size_t paddedCount = static_cast<std::size_t>(paddedWidth) * paddedHeight;
            DeviceBuffer<cufftComplex>* tempSpectrum = nullptr;
            if (!getComplexScratch("field-split-temp-spectrum:" + std::to_string(static_cast<int>(effectKind)) + ":" +
                                       std::to_string(paddedWidth) + "x" + std::to_string(paddedHeight) + ":" +
                                       std::to_string(zoneCount * binCount),
                                   paddedCount * static_cast<std::size_t>(zoneCount * binCount),
                                   &tempSpectrum)) {
                return false;
            }
            return timeCall(timing.convolutionMs, [&] {
                return convolveSpectrumStackToPlaneStack(*sourceStack,
                                                         *kernelStack,
                                                         CudaFftSubsystem::FieldRender,
                                                         width,
                                                         height,
                                                         paddedWidth,
                                                         paddedHeight,
                                                         zoneCount * binCount,
                                                         &plan,
                                                         stream,
                                                         *tempSpectrum,
                                                         *outPlaneStack,
                                                         &timing,
                                                         error);
            });
        };
        if (!getFloatScratch("field-split-plane-stack-core:" + std::to_string(binCount),
                             pixelCount * static_cast<std::size_t>(zoneCount * binCount),
                             &corePlaneStack) ||
            !getFloatScratch("field-split-plane-stack-structure:" + std::to_string(binCount),
                             pixelCount * static_cast<std::size_t>(zoneCount * binCount),
                             &structurePlaneStack) ||
            !convolveSpectralStack(FieldEffectKind::Core, corePlaneStack) ||
            !convolveSpectralStack(FieldEffectKind::Structure, structurePlaneStack) ||
            !mapSpectralPlaneStackToRgbStack(*corePlaneStack, zoneCount, binCount, coreStack) ||
            !mapSpectralPlaneStackToRgbStack(*structurePlaneStack, zoneCount, binCount, structureStack) ||
            !applyShoulderStack(*coreStack, zoneCount, static_cast<float>(params.coreShoulder)) ||
            !applyShoulderStack(*structureStack, zoneCount, static_cast<float>(params.structureShoulder))) {
            return false;
        }
        PlaneSet* effectStack = nullptr;
        if (!getPlaneSetScratch("field-split-effect-stack", pixelCount * static_cast<std::size_t>(zoneCount), &effectStack) ||
            !combineRgbStack(*coreStack, *structureStack, zoneCount, effectStack) ||
            !accumulateWeightedRgbStack(*effectStack, zoneCount, outEffect)) {
            return false;
        }
        if (outCore != nullptr && !accumulateWeightedRgbStack(*coreStack, zoneCount, outCore)) {
            return false;
        }
        if (outStructure != nullptr && !accumulateWeightedRgbStack(*structureStack, zoneCount, outStructure)) {
            return false;
        }
        return true;
    };
    auto accumulateFieldZone = [&](const PlaneSet& src, int zoneX, int zoneY, float gain, PlaneSet& dst) -> bool {
        accumulateWeightedRgbLegacyKernel<<<grid2d, block2d, 0, stream>>>(
            src.r.ptr, src.g.ptr, src.b.ptr,
            width, height,
            zoneX, zoneY, gain,
            dst.r.ptr, dst.g.ptr, dst.b.ptr);
        return checkCuda(cudaGetLastError(), "accumulateWeightedRgbLegacyKernel-field-zone", error);
    };

    auto cudaVkfftFusedConvEnabled = [&]() -> bool {
        const char* value = std::getenv("LENSDIFF_CUDA_VKFFT_FUSED_CONV");
        if (value == nullptr || *value == '\0') {
            return false;
        }
        const std::string text(value);
        return text != "0" && text != "false" && text != "FALSE" && text != "off" && text != "OFF";
    };
    auto renderFieldZonesFusedVkFFTConvolution = [&](PlaneSet* outEffect, std::string* fusedError) -> bool {
        if (outEffect == nullptr || fusedError == nullptr) {
            return false;
        }
        const int zoneCount = static_cast<int>(cache.fieldZones.size());
        if (zoneCount <= 0) {
            return false;
        }
        const int binCount = static_cast<int>(cache.fieldZones.front().bins.size());
        if (binCount <= 0 || binCount > kLensDiffMaxSpectralBins) {
            return false;
        }
        int maxKernelSize = 1;
        for (const LensDiffFieldZoneCache& zone : cache.fieldZones) {
            if (static_cast<int>(zone.bins.size()) != binCount) {
                return false;
            }
            int zoneMaxSize = 1;
            for (const LensDiffPsfBin& bin : zone.bins) {
                zoneMaxSize = std::max(zoneMaxSize, bin.full.size);
            }
            maxKernelSize = std::max(maxKernelSize, zoneMaxSize);
        }
        // Keep the padded domain identical to the per-zone legacy result.
        for (const LensDiffFieldZoneCache& zone : cache.fieldZones) {
            int zoneMaxSize = 1;
            for (const LensDiffPsfBin& bin : zone.bins) {
                zoneMaxSize = std::max(zoneMaxSize, bin.full.size);
            }
            if (zoneMaxSize != maxKernelSize) {
                return false;
            }
        }
        const int paddedWidth = nextFastFourierSize(width + maxKernelSize - 1);
        const int paddedHeight = nextFastFourierSize(height + maxKernelSize - 1);
        if (paddedWidth <= 0 || paddedHeight <= 0 || (paddedWidth & 1) != 0) {
            return false;
        }
        const int sliceCount = zoneCount * binCount;
        const std::size_t rowStrideFloats = static_cast<std::size_t>(paddedWidth + 2);
        const std::size_t sliceStrideFloats = rowStrideFloats * static_cast<std::size_t>(paddedHeight);
        const std::size_t halfWidth = static_cast<std::size_t>(paddedWidth / 2 + 1);
        const std::size_t halfCount = halfWidth * static_cast<std::size_t>(paddedHeight);
        const std::string stackDims = std::to_string(paddedWidth) + "x" + std::to_string(paddedHeight);
        const std::string slotKey =
            "fused-vkfft-r2c:" + fieldCacheNamespace + ":" + stackDims + ":" +
            std::to_string(sliceCount) + ":" +
            std::to_string(reinterpret_cast<std::uintptr_t>(stream));
        const std::string stackScratchKey = "render-kernel-stack-vkfft-r2c:" + slotKey;
        const std::string workScratchKey = "render-work-stack-vkfft-r2c:" + slotKey;
        const std::string inputScratchKey = "field-fused-conv-input:" + stackDims + ":" +
            std::to_string(reinterpret_cast<std::uintptr_t>(stream));

        std::vector<const LensDiffKernel*> sliceKernels(static_cast<std::size_t>(sliceCount), nullptr);
        std::vector<const float*> residentSliceValues(static_cast<std::size_t>(sliceCount), nullptr);
        bool allSlicesResident = true;
        std::size_t totalKernelValues = 0;
        std::uint64_t kernelStackSignature = 1469598103934665603ull;
        int slice = 0;
        for (const LensDiffFieldZoneCache& zone : cache.fieldZones) {
            for (int binIndex = 0; binIndex < binCount; ++binIndex) {
                const LensDiffKernel& kernel = kernelForEffect(
                    zone.bins[static_cast<std::size_t>(binIndex)], FieldEffectKind::Full);
                if (kernel.size != maxKernelSize) {
                    return false;
                }
                sliceKernels[static_cast<std::size_t>(slice)] = &kernel;
                const float* resident = cudaKernelDeviceValues(kernel);
                residentSliceValues[static_cast<std::size_t>(slice)] = resident;
                if (resident == nullptr) {
                    allSlicesResident = false;
                }
                totalKernelValues += cudaKernelValueCount(kernel);
                kernelStackSignature ^= sampledKernelValueHash(kernel);
                kernelStackSignature *= 1099511628211ull;
                ++slice;
            }
        }
        const std::string contentKey =
            fieldCacheNamespace + ":" +
            std::to_string(static_cast<unsigned long long>(timing.psfKeyHash)) + ":" +
            std::to_string(static_cast<unsigned long long>(timing.fieldKeyHash)) + ":" +
            stackDims + ":" + std::to_string(sliceCount) + ":" +
            std::to_string(static_cast<unsigned long long>(kernelStackSignature)) + ":fused";

        DeviceBuffer<cufftComplex>* kernelStack = nullptr;
        bool kernelStackFresh = false;
        if (!getComplexScratch(stackScratchKey,
                               halfCount * static_cast<std::size_t>(sliceCount),
                               &kernelStack,
                               &kernelStackFresh)) {
            if (fusedError->empty() && error != nullptr) *fusedError = *error;
            return false;
        }
        bool kernelStackBuilt = false;
        {
            std::lock_guard<std::mutex> lock(r2cKernelSpectrumMutex);
            auto it = vkfftR2CStackSlotContent.find(slotKey);
            kernelStackBuilt = it != vkfftR2CStackSlotContent.end() && it->second == contentKey;
        }
        if (kernelStackFresh) {
            kernelStackBuilt = false;
        }
        const bool persistentRepo = usePersistentVkfftRepositoryForSubsystem(
            CudaFftSubsystem::FieldRender, fftPolicy, persistentPlanRepositoryEnabled);
        const int repoTag = cudaVkfftRepositoryTag(CudaFftSubsystem::FieldRender);
        auto notePlanInit = [&](double initMs, bool hit) {
            timing.vkfftCompileInitMs += initMs;
            if (hit) {
                ++timing.vkfftPlanCacheHits;
            } else {
                ++timing.vkfftPlanCacheMisses;
            }
            timing.maxPlanWorkBytes = std::max(timing.maxPlanWorkBytes, std::size_t{0});
            if (CudaSubsystemFftStats* stats = cudaSubsystemFftStats(&timing, CudaFftSubsystem::FieldRender)) {
                stats->vkfftCompileInitMs += initMs;
                if (hit) {
                    ++stats->vkfftPlanCacheHits;
                } else {
                    ++stats->vkfftPlanCacheMisses;
                }
            }
        };
        if (!kernelStackBuilt) {
            LensDiffCudaVkFFTPlanLease forwardPlan;
            double initMs = 0.0;
            bool cacheHit = false;
            if (!lensDiffCudaVkFFTAcquirePlan(persistentRepo,
                                              repoTag,
                                              paddedWidth,
                                              paddedHeight,
                                              sliceCount,
                                              stream,
                                              &initMs,
                                              &cacheHit,
                                              &forwardPlan,
                                              fusedError,
                                              1)) {
                return false;
            }
            notePlanInit(initMs, cacheHit);
            const bool built = timeCall(timing.kernelFftMs, [&] {
                if (!checkCuda(cudaMemsetAsync(kernelStack->ptr,
                                               0,
                                               halfCount * static_cast<std::size_t>(sliceCount) *
                                                   sizeof(cufftComplex),
                                               stream),
                               "cudaMemsetAsync-fused-kernel-stack-vkfft-r2c", fusedError)) {
                    return false;
                }
                DeviceBuffer<float> deviceKernel;
                std::vector<std::size_t> sliceOffsets(static_cast<std::size_t>(sliceCount), 0);
                if (!allSlicesResident) {
                    std::vector<float> packedKernelValues;
                    if (totalKernelValues > 0) {
                        packedKernelValues.reserve(totalKernelValues);
                        for (int index = 0; index < sliceCount; ++index) {
                            sliceOffsets[static_cast<std::size_t>(index)] = packedKernelValues.size();
                            const LensDiffKernel* kernel = sliceKernels[static_cast<std::size_t>(index)];
                            if (kernel != nullptr && !kernel->values.empty()) {
                                packedKernelValues.insert(packedKernelValues.end(),
                                                          kernel->values.begin(), kernel->values.end());
                            }
                        }
                    }
                    if (!packedKernelValues.empty()) {
                        if (!deviceKernel.allocate(packedKernelValues.size())) {
                            if (fusedError->empty()) *fusedError = "cuda-alloc-fused-kernel-stack-vkfft-r2c";
                            return false;
                        }
                        if (!checkCuda(cudaMemcpyAsync(deviceKernel.ptr,
                                                       packedKernelValues.data(),
                                                       packedKernelValues.size() * sizeof(float),
                                                       cudaMemcpyHostToDevice,
                                                       stream),
                                       "cudaMemcpyAsync-fused-kernel-values-vkfft-r2c", fusedError)) {
                            return false;
                        }
                    }
                }
                dim3 block(16, 16);
                for (int index = 0; index < sliceCount; ++index) {
                    const LensDiffKernel* kernel = sliceKernels[static_cast<std::size_t>(index)];
                    if (kernel == nullptr || kernel->size <= 0) {
                        continue;
                    }
                    const float* sliceValues =
                        allSlicesResident
                            ? residentSliceValues[static_cast<std::size_t>(index)]
                            : (kernel->values.empty()
                                   ? nullptr
                                   : deviceKernel.ptr + sliceOffsets[static_cast<std::size_t>(index)]);
                    if (sliceValues == nullptr) {
                        continue;
                    }
                    dim3 grid((kernel->size + block.x - 1) / block.x,
                              (kernel->size + block.y - 1) / block.y);
                    scatterKernelToFloatStrideSliceKernel<<<grid, block, 0, stream>>>(
                        sliceValues,
                        kernel->size,
                        paddedWidth,
                        paddedHeight,
                        static_cast<int>(rowStrideFloats),
                        sliceStrideFloats,
                        index,
                        reinterpret_cast<float*>(kernelStack->ptr));
                    if (!checkCuda(cudaGetLastError(), "scatterKernelToFloatStrideSliceKernel-fused", fusedError)) {
                        return false;
                    }
                }
                return lensDiffCudaVkFFTExecC2C(&forwardPlan,
                                                 kernelStack->ptr,
                                                 false,
                                                 fusedError) &&
                       checkCuda(cudaGetLastError(), "cudaVkFFTExec-fused-kernel-stack-forward", fusedError);
            });
            if (!built) {
                return false;
            }
            std::lock_guard<std::mutex> lock(r2cKernelSpectrumMutex);
            if (vkfftR2CStackSlotContent.size() > 256U) {
                vkfftR2CStackSlotContent.clear();
            }
            vkfftR2CStackSlotContent[slotKey] = contentKey;
        }

        LensDiffCudaVkFFTPlanLease convolutionPlan;
        double convInitMs = 0.0;
        bool convCacheHit = false;
        if (!lensDiffCudaVkFFTAcquireConvolutionPlan(persistentRepo,
                                                     repoTag,
                                                     paddedWidth,
                                                     paddedHeight,
                                                     sliceCount,
                                                     stream,
                                                     &convInitMs,
                                                     &convCacheHit,
                                                     &convolutionPlan,
                                                     fusedError)) {
            return false;
        }
        notePlanInit(convInitMs, convCacheHit);
        timing.maxPlanWorkBytes = std::max(timing.maxPlanWorkBytes, convolutionPlan.workBytes());

        DeviceBuffer<float>* paddedInput = nullptr;
        if (!getFloatScratch(inputScratchKey,
                             static_cast<std::size_t>(paddedWidth) * static_cast<std::size_t>(paddedHeight),
                             &paddedInput)) {
            if (fusedError->empty() && error != nullptr) *fusedError = *error;
            return false;
        }
        DeviceBuffer<float>* workStack = nullptr;
        if (!getFloatScratch(workScratchKey,
                             sliceStrideFloats * static_cast<std::size_t>(sliceCount),
                             &workStack)) {
            if (fusedError->empty() && error != nullptr) *fusedError = *error;
            return false;
        }

        dim3 padBlock(16, 16);
        dim3 padGrid((paddedWidth + padBlock.x - 1) / padBlock.x,
                     (paddedHeight + padBlock.y - 1) / padBlock.y);
        padRealToFloatKernel<<<padGrid, padBlock, 0, stream>>>(
            redistributedDriver.ptr, width, height, paddedWidth, paddedHeight, paddedInput->ptr);
        if (!checkCuda(cudaGetLastError(), "padRealToFloatKernel-fused-conv", fusedError)) {
            return false;
        }
        if (!timeCall(timing.convolutionMs, [&] {
                return lensDiffCudaVkFFTExecConvolution(&convolutionPlan,
                                                       paddedInput->ptr,
                                                       kernelStack->ptr,
                                                       workStack->ptr,
                                                       fusedError);
            })) {
            return false;
        }

        const LensDiffSpectrumConfig fusedSpectrumConfig =
            BuildLensDiffSpectrumConfig(params, cache.fieldZones.front().bins);
        SpectralMapConfigGpu mapConfig {};
        mapConfig.binCount = fusedSpectrumConfig.binCount;
        for (int i = 0; i < kLensDiffMaxSpectralBins * 3; ++i) {
            mapConfig.naturalMatrix[static_cast<std::size_t>(i)] =
                fusedSpectrumConfig.naturalMatrix[static_cast<std::size_t>(i)];
            mapConfig.styleMatrix[static_cast<std::size_t>(i)] =
                fusedSpectrumConfig.styleMatrix[static_cast<std::size_t>(i)];
        }
        for (int zoneIndex = 0; zoneIndex < zoneCount; ++zoneIndex) {
            const LensDiffFieldZoneCache& zone = cache.fieldZones[static_cast<std::size_t>(zoneIndex)];
            const float* zoneStack = workStack->ptr +
                static_cast<std::size_t>(zoneIndex * binCount) * sliceStrideFloats;
            const int regionX = zone.zoneX == 2 ? width / 2 : 0;
            const int regionY = zone.zoneY == 2 ? height / 2 : 0;
            const int regionEndX = zone.zoneX == 0 ? width / 2 : width;
            const int regionEndY = zone.zoneY == 0 ? height / 2 : height;
            const int regionWidth = std::max(0, regionEndX - regionX);
            const int regionHeight = std::max(0, regionEndY - regionY);
            const int regionGrid = static_cast<int>(
                (static_cast<std::size_t>(regionWidth) * static_cast<std::size_t>(regionHeight) +
                 flatBlock - 1) / flatBlock);
            mapSpectralR2CStackAccumulateKernel<<<regionGrid, flatBlock, 0, stream>>>(
                zoneStack,
                static_cast<int>(rowStrideFloats),
                sliceStrideFloats,
                width,
                height,
                binCount,
                1.0f,
                mapConfig,
                static_cast<float>(std::clamp(params.spectrumForce, 0.0, 1.0)),
                static_cast<float>(std::max(0.0, params.spectrumSaturation)),
                params.chromaticAffectsLuma ? 1 : 0,
                zone.zoneX,
                zone.zoneY,
                regionX,
                regionY,
                regionWidth,
                regionHeight,
                outEffect->r.ptr,
                outEffect->g.ptr,
                outEffect->b.ptr);
            if (!checkCuda(cudaGetLastError(), "mapSpectralR2CStackAccumulateKernel-fused", fusedError)) {
                return false;
            }
        }
        return true;
    };

    auto renderFieldZonesLegacy = [&](PlaneSet* outEffect, PlaneSet* outCore, PlaneSet* outStructure) -> bool {
        if (outEffect == nullptr) {
            return false;
        }
        if (!allocatePlaneSet(*outEffect) ||
            (outCore != nullptr && !allocatePlaneSet(*outCore)) ||
            (outStructure != nullptr && !allocatePlaneSet(*outStructure))) {
            if (error) *error = "cuda-alloc-field-accum";
            return false;
        }
        if (!clearPlaneSet(*outEffect, "cudaMemsetAsync-field-effect") ||
            (outCore != nullptr && !clearPlaneSet(*outCore, "cudaMemsetAsync-field-core")) ||
            (outStructure != nullptr && !clearPlaneSet(*outStructure, "cudaMemsetAsync-field-structure"))) {
            return false;
        }
        const bool legacyZoneAccum = cudaDebugEnvEnabled("LENSDIFF_CUDA_LEGACY_ZONE_ACCUM");
        const bool useVkfftR2C = vkfftR2CConfigEnabled;
        const bool fusedConvEligible =
            outCore == nullptr && outStructure == nullptr && !splitMode && !legacyPipeline &&
            !legacyZoneAccum && params.spectralMode != LensDiffSpectralMode::Mono &&
            cache.fieldGridSize == 3 && cache.fieldZones.size() == 9U &&
            fieldRequestedFftBackend == CudaFftBackend::VkFFT && useVkfftR2C &&
            cudaVkfftFusedConvEnabled();
        if (fusedConvEligible) {
            std::string fusedError;
            if (renderFieldZonesFusedVkFFTConvolution(outEffect, &fusedError)) {
                return true;
            }
            if (error != nullptr) {
                error->clear();
            }
            if (!clearPlaneSet(*outEffect, "cudaMemsetAsync-field-effect-fused-fallback")) {
                return false;
            }
        }
        // Bound how many per-zone kernel-stack scratch slots are kept
        // simultaneously so a constrained VRAM budget actually caps peak
        // memory (slots are reused in a ring when the budget cannot hold all
        // nine zones). Zones are evaluated sequentially, so reusing a slot
        // later in the same render is stream-ordered and safe; it simply
        // rebuilds that zone's stack on the next frame.
        int zoneStackSlotCount = 9;
        {
            std::size_t maxStackBytes = 0;
            for (const auto& zone : cache.fieldZones) {
                const int activeBins = std::min<int>(
                    static_cast<int>(zone.bins.size()), kLensDiffMaxSpectralBins);
                if (activeBins <= 0) {
                    continue;
                }
                int effectCount = 0;
                int maxKernelSize = 0;
                auto considerSize = [&](const LensDiffKernel& kernel) {
                    if (kernel.size > maxKernelSize) {
                        maxKernelSize = kernel.size;
                    }
                };
                for (int b = 0; b < activeBins; ++b) {
                    const LensDiffPsfBin& bin = zone.bins[static_cast<std::size_t>(b)];
                    if (!splitMode) {
                        considerSize(bin.full);
                        if (outCore != nullptr) {
                            considerSize(bin.core);
                        }
                        if (outStructure != nullptr) {
                            considerSize(bin.structure);
                        }
                    } else {
                        // Split mode always builds Core + Structure stacks,
                        // including the effect-only final path that skips
                        // writing the Core/Structure output planes.
                        considerSize(bin.core);
                        considerSize(bin.structure);
                    }
                }
                if (!splitMode) {
                    effectCount = 1 + (outCore != nullptr ? 1 : 0) + (outStructure != nullptr ? 1 : 0);
                } else {
                    effectCount = 2;
                }
                if (effectCount <= 0) {
                    continue;
                }
                if (maxKernelSize <= 0) {
                    for (int b = 0; b < activeBins; ++b) {
                        considerSize(zone.bins[static_cast<std::size_t>(b)].full);
                    }
                    maxKernelSize = std::max(1, maxKernelSize);
                }
                const int paddedWidth = nextFastFourierSize(width + maxKernelSize - 1);
                const int paddedHeight = nextFastFourierSize(height + maxKernelSize - 1);
                const std::size_t halfCount =
                    static_cast<std::size_t>(paddedWidth / 2 + 1) *
                    static_cast<std::size_t>(paddedHeight);
                const std::size_t stackBytes =
                    halfCount * static_cast<std::size_t>(effectCount * activeBins) *
                    sizeof(cufftComplex);
                maxStackBytes = std::max(maxStackBytes, stackBytes);
            }
            if (maxStackBytes > 0) {
                const std::size_t slots = kComplexScratchBudgetBytes / maxStackBytes;
                zoneStackSlotCount =
                    static_cast<int>(std::clamp<std::size_t>(slots, 1ULL, 9ULL));
            }
        }
        auto zoneStackSlot = [&](const LensDiffFieldZoneCache& zone) -> int {
            const int baseSlot = zone.zoneY * 3 + zone.zoneX;
            return zoneStackSlotCount >= 9 ? baseSlot : (baseSlot % zoneStackSlotCount);
        };
        const bool splitFusedOutputsValid =
            (outCore != nullptr && outStructure != nullptr) ||
            (outCore == nullptr && outStructure == nullptr);
        const bool splitFusedEligible =
            splitMode && splitFusedOutputsValid &&
            !legacyPipeline && !legacyZoneAccum && !validateField &&
            params.spectralMode != LensDiffSpectralMode::Mono &&
            cache.fieldGridSize == 3 && cache.fieldZones.size() == 9U &&
            fieldRequestedFftBackend == CudaFftBackend::VkFFT && useVkfftR2C &&
            splitFusedConfigEnabled;
        PlaneSet splitFallbackCoreStorage;
        PlaneSet splitFallbackStructureStorage;
        PlaneSet* legacyCoreOutput = outCore;
        PlaneSet* legacyStructureOutput = outStructure;
        if (splitFusedEligible) {
            bool allFused = true;
            for (const auto& zone : cache.fieldZones) {
                bool zoneFusedAccumulated = false;
                if (!renderFromBinsStable(CudaFftSubsystem::FieldRender,
                                          zone.bins,
                                          *outEffect,
                                          outCore,
                                          outStructure,
                                          nullptr,
                                          zoneStackSlot(zone),
                                          outEffect,
                                          zone.zoneX,
                                          zone.zoneY,
                                          &zoneFusedAccumulated)) {
                    return false;
                }
                if (!zoneFusedAccumulated) {
                    allFused = false;
                    break;
                }
            }
            if (allFused) {
                return true;
            }
            // Unexpected partial fused fallback: clear partial accumulation
            // and run the legacy per-zone gather path below. The effect-only
            // final path has no Core/Structure output planes, so allocate
            // temporary accumulators for the fallback (which still needs
            // them to combine each zone's split effect).
            if (outCore == nullptr && outStructure == nullptr) {
                if (!allocatePlaneSet(splitFallbackCoreStorage) ||
                    !allocatePlaneSet(splitFallbackStructureStorage) ||
                    !clearPlaneSet(splitFallbackCoreStorage,
                                   "cudaMemsetAsync-field-core-split-fallback-temp") ||
                    !clearPlaneSet(splitFallbackStructureStorage,
                                   "cudaMemsetAsync-field-structure-split-fallback-temp")) {
                    return false;
                }
                legacyCoreOutput = &splitFallbackCoreStorage;
                legacyStructureOutput = &splitFallbackStructureStorage;
            }
            if (!clearPlaneSet(*outEffect, "cudaMemsetAsync-field-effect-split-fused-fallback") ||
                (outCore != nullptr &&
                 !clearPlaneSet(*outCore, "cudaMemsetAsync-field-core-split-fused-fallback")) ||
                (outStructure != nullptr &&
                 !clearPlaneSet(*outStructure, "cudaMemsetAsync-field-structure-split-fused-fallback"))) {
                return false;
            }
        }
        for (const auto& zone : cache.fieldZones) {
            PlaneSet zoneEffect;
            PlaneSet zoneCore;
            PlaneSet zoneStructure;
            bool zoneFusedAccumulated = false;
            if (!renderFromBinsStable(CudaFftSubsystem::FieldRender,
                                      zone.bins,
                                      zoneEffect,
                                      legacyCoreOutput != nullptr ? &zoneCore : nullptr,
                                      legacyStructureOutput != nullptr ? &zoneStructure : nullptr,
                                      nullptr,
                                      zoneStackSlot(zone),
                                      (legacyZoneAccum || legacyCoreOutput != nullptr || legacyStructureOutput != nullptr) ? nullptr : outEffect,
                                      zone.zoneX,
                                      zone.zoneY,
                                      &zoneFusedAccumulated)) {
                return false;
            }
            if (!zoneFusedAccumulated &&
                (!accumulateFieldZone(zoneEffect, zone.zoneX, zone.zoneY, 1.0f, *outEffect) ||
                 (legacyCoreOutput != nullptr && !accumulateFieldZone(zoneCore, zone.zoneX, zone.zoneY, 1.0f, *legacyCoreOutput)) ||
                 (legacyStructureOutput != nullptr && !accumulateFieldZone(zoneStructure, zone.zoneX, zone.zoneY, 1.0f, *legacyStructureOutput)))) {
                return false;
            }
        }
        return true;
    };
    auto downloadDeviceBuffer = [&](const DeviceBuffer<float>& buffer, std::vector<float>* host) -> bool {
        if (host == nullptr) {
            return false;
        }
        host->assign(buffer.count, 0.0f);
        if (buffer.count == 0) {
            return true;
        }
        if (!checkCuda(cudaMemcpyAsync(host->data(),
                                       buffer.ptr,
                                       buffer.count * sizeof(float),
                                       cudaMemcpyDeviceToHost,
                                       stream),
                       "cudaMemcpyAsync-download-validation",
                       error)) {
            return false;
        }
        ++timing.hostSyncCount;
        return checkCuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize-validation", error);
    };
    auto comparePlaneBuffers = [&](const DeviceBuffer<float>& fast,
                                   const DeviceBuffer<float>& reference,
                                   float* outMaxAbs,
                                   std::uint64_t* outFastHash,
                                   std::uint64_t* outReferenceHash) -> bool {
        std::vector<float> fastHost;
        std::vector<float> referenceHost;
        if (!downloadDeviceBuffer(fast, &fastHost) || !downloadDeviceBuffer(reference, &referenceHost)) {
            return false;
        }
        float maxAbs = 0.0f;
        const std::size_t count = std::min(fastHost.size(), referenceHost.size());
        for (std::size_t index = 0; index < count; ++index) {
            maxAbs = std::max(maxAbs, std::abs(fastHost[index] - referenceHost[index]));
        }
        if (outMaxAbs != nullptr) {
            *outMaxAbs = maxAbs;
        }
        if (outFastHash != nullptr) {
            *outFastHash = hashBytesFnv1a64(fastHost.data(), fastHost.size() * sizeof(float));
        }
        if (outReferenceHash != nullptr) {
            *outReferenceHash = hashBytesFnv1a64(referenceHost.data(), referenceHost.size() * sizeof(float));
        }
        return true;
    };
    auto comparePlaneSets = [&](const PlaneSet& fast,
                                const PlaneSet& reference,
                                float* outMaxAbs,
                                const char* label) -> bool {
        float maxAbs = 0.0f;
        std::uint64_t fastHashR = 0;
        std::uint64_t fastHashG = 0;
        std::uint64_t fastHashB = 0;
        std::uint64_t referenceHashR = 0;
        std::uint64_t referenceHashG = 0;
        std::uint64_t referenceHashB = 0;
        float planeMaxR = 0.0f;
        float planeMaxG = 0.0f;
        float planeMaxB = 0.0f;
        if (!comparePlaneBuffers(fast.r, reference.r, &planeMaxR, &fastHashR, &referenceHashR) ||
            !comparePlaneBuffers(fast.g, reference.g, &planeMaxG, &fastHashG, &referenceHashG) ||
            !comparePlaneBuffers(fast.b, reference.b, &planeMaxB, &fastHashB, &referenceHashB)) {
            return false;
        }
        maxAbs = std::max(planeMaxR, std::max(planeMaxG, planeMaxB));
        if (outMaxAbs != nullptr) {
            *outMaxAbs = std::max(*outMaxAbs, maxAbs);
        }
        if (!timing.validationNote.empty()) {
            timing.validationNote += ",";
        }
        timing.validationNote += std::string(label) + "HashFast=" + std::to_string(static_cast<unsigned long long>(fastHashR ^ fastHashG ^ fastHashB));
        timing.validationNote += "," + std::string(label) + "HashLegacy=" + std::to_string(static_cast<unsigned long long>(referenceHashR ^ referenceHashG ^ referenceHashB));
        return true;
    };
    auto estimateStackedFieldBytes = [&]() -> std::uint64_t {
        if (!fieldPlan.canonical3x3) {
            return 0;
        }
        const int zoneCount = static_cast<int>(fieldPlan.zones.size());
        if (splitMode) {
            if (params.spectralMode == LensDiffSpectralMode::Mono) {
                int maxCoreKernel = 1;
                int maxStructureKernel = 1;
                for (const LensDiffFieldZoneCache* zone : fieldPlan.zones) {
                    maxCoreKernel = std::max(maxCoreKernel, kernelForEffect(zone->bins.front(), FieldEffectKind::Core).size);
                    maxStructureKernel = std::max(maxStructureKernel, kernelForEffect(zone->bins.front(), FieldEffectKind::Structure).size);
                }
                const int paddedWidthCore = nextFastFourierSize(width + maxCoreKernel - 1);
                const int paddedHeightCore = nextFastFourierSize(height + maxCoreKernel - 1);
                const int paddedWidthStructure = nextFastFourierSize(width + maxStructureKernel - 1);
                const int paddedHeightStructure = nextFastFourierSize(height + maxStructureKernel - 1);
                return estimateStackWorkingBytes(paddedWidthCore, paddedHeightCore, zoneCount * 3) +
                       estimateStackWorkingBytes(paddedWidthStructure, paddedHeightStructure, zoneCount * 3) +
                       static_cast<std::uint64_t>(pixelCount) * static_cast<std::uint64_t>(zoneCount) * sizeof(float) * 9ULL;
            }
            const int binCount = std::min<int>(static_cast<int>(fieldPlan.zones.front()->bins.size()), kLensDiffMaxSpectralBins);
            int maxCoreKernel = 1;
            int maxStructureKernel = 1;
            for (const LensDiffFieldZoneCache* zone : fieldPlan.zones) {
                for (int binIndex = 0; binIndex < binCount; ++binIndex) {
                    maxCoreKernel = std::max(maxCoreKernel, kernelForEffect(zone->bins[static_cast<std::size_t>(binIndex)], FieldEffectKind::Core).size);
                    maxStructureKernel = std::max(maxStructureKernel, kernelForEffect(zone->bins[static_cast<std::size_t>(binIndex)], FieldEffectKind::Structure).size);
                }
            }
            const int paddedWidthCore = nextFastFourierSize(width + maxCoreKernel - 1);
            const int paddedHeightCore = nextFastFourierSize(height + maxCoreKernel - 1);
            const int paddedWidthStructure = nextFastFourierSize(width + maxStructureKernel - 1);
            const int paddedHeightStructure = nextFastFourierSize(height + maxStructureKernel - 1);
            return estimateStackWorkingBytes(paddedWidthCore, paddedHeightCore, zoneCount * binCount) +
                   estimateStackWorkingBytes(paddedWidthStructure, paddedHeightStructure, zoneCount * binCount) +
                   static_cast<std::uint64_t>(pixelCount) * static_cast<std::uint64_t>(zoneCount) * sizeof(float) * 9ULL;
        }
        if (params.spectralMode == LensDiffSpectralMode::Mono) {
            int maxKernelSize = 1;
            for (const LensDiffFieldZoneCache* zone : fieldPlan.zones) {
                maxKernelSize = std::max(maxKernelSize, kernelForEffect(zone->bins.front(), FieldEffectKind::Full).size);
            }
            const int paddedWidth = nextFastFourierSize(width + maxKernelSize - 1);
            const int paddedHeight = nextFastFourierSize(height + maxKernelSize - 1);
            return estimateStackWorkingBytes(paddedWidth, paddedHeight, zoneCount * 3) +
                   static_cast<std::uint64_t>(pixelCount) * static_cast<std::uint64_t>(zoneCount) * sizeof(float) * 3ULL;
        }
        const int binCount = std::min<int>(static_cast<int>(fieldPlan.zones.front()->bins.size()), kLensDiffMaxSpectralBins);
        int maxKernelSize = 1;
        for (const LensDiffFieldZoneCache* zone : fieldPlan.zones) {
            for (int binIndex = 0; binIndex < binCount; ++binIndex) {
                maxKernelSize = std::max(maxKernelSize,
                                         kernelForEffect(zone->bins[static_cast<std::size_t>(binIndex)], FieldEffectKind::Full).size);
            }
        }
        const int paddedWidth = nextFastFourierSize(width + maxKernelSize - 1);
        const int paddedHeight = nextFastFourierSize(height + maxKernelSize - 1);
        return estimateStackWorkingBytes(paddedWidth, paddedHeight, zoneCount * binCount);
    };
    const std::uint64_t estimatedFieldStackBytes = estimateStackedFieldBytes();
    const bool preferTiledSpectralField =
        stackedFieldEnabled &&
        LensDiffCudaExperimentalTiledFieldEnabled() &&
        fieldPlan.canonical3x3 &&
        !splitMode &&
        params.spectralMode != LensDiffSpectralMode::Mono &&
        estimatedFieldStackBytes > kFieldStackBudgetBytes;
    const bool preferLegacySizedFieldExecution =
        stackedFieldEnabled &&
        fieldPlan.canonical3x3 &&
        !preferTiledSpectralField &&
        estimatedFieldStackBytes > kFieldStackBudgetBytes;
    timing.fieldScratchEstimateBytes = estimatedFieldStackBytes;

    PlaneSet effect;
    PlaneSet coreEffect;
    PlaneSet structureEffect;
    const bool shouldRunFieldValidation =
        validateField && !cache.fieldZones.empty() && !legacyPipeline;
    if (cache.fieldZones.empty()) {
        timing.fieldBranch = "global";
        const char* oldGlobalEnv = std::getenv("LENSDIFF_CUDA_OLD_GLOBAL_PATH");
        const bool useOldGlobalPath = oldGlobalEnv != nullptr && std::strcmp(oldGlobalEnv, "0") != 0;
        if (!(useOldGlobalPath
                  ? renderFromBins(cache.bins,
                                   effect,
                                   needCore ? &coreEffect : nullptr,
                                   needStructure ? &structureEffect : nullptr)
                  : renderFromBinsStable(CudaFftSubsystem::GlobalRender,
                                         cache.bins,
                                         effect,
                                         needCore ? &coreEffect : nullptr,
                                         needStructure ? &structureEffect : nullptr,
                                         energyPreserve ? effectEnergy.ptr : nullptr,
                                         -1,
                                         nullptr,
                                         0,
                                         0,
                                         nullptr))) {
            return false;
        }
    } else if (stackedFieldEnabled && fieldPlan.canonical3x3 && splitMode && !preferLegacySizedFieldExecution) {
        timing.fieldBranch = "stacked-split";
        const auto fieldZonesStart = std::chrono::steady_clock::now();
        timing.fieldZoneBatchDepth = std::max(timing.fieldZoneBatchDepth, static_cast<int>(fieldPlan.zones.size()));
        if (!renderFieldZonesStackedSplit(&effect, needCore ? &coreEffect : nullptr, needStructure ? &structureEffect : nullptr)) {
            return false;
        }
        timing.fieldZonesMs += std::chrono::duration_cast<std::chrono::duration<double, std::milli>>(
                                    std::chrono::steady_clock::now() - fieldZonesStart)
                                    .count();
    } else if (preferTiledSpectralField) {
        timing.fieldBranch = "tiled-spectral";
        const auto fieldZonesStart = std::chrono::steady_clock::now();
        if (!renderFieldZonesSpectralTiled(FieldEffectKind::Full, &effect) ||
            (needCore && !renderFieldZonesSpectralTiled(FieldEffectKind::Core, &coreEffect)) ||
            (needStructure && !renderFieldZonesSpectralTiled(FieldEffectKind::Structure, &structureEffect))) {
            return false;
        }
        if (tiledFieldWorkingBytes > 0) {
            timing.fieldScratchEstimateBytes = tiledFieldWorkingBytes;
        }
        timing.fieldZonesMs += std::chrono::duration_cast<std::chrono::duration<double, std::milli>>(
                                    std::chrono::steady_clock::now() - fieldZonesStart)
                                    .count();
    } else if (stackedFieldEnabled && fieldPlan.canonical3x3 && params.spectralMode == LensDiffSpectralMode::Mono && !preferLegacySizedFieldExecution) {
        timing.fieldBranch = "stacked-mono";
        const auto fieldZonesStart = std::chrono::steady_clock::now();
        timing.fieldZoneBatchDepth = std::max(timing.fieldZoneBatchDepth, static_cast<int>(fieldPlan.zones.size()));
        if (!renderFieldZonesStackedMono(FieldEffectKind::Full, &effect) ||
            (needCore && !renderFieldZonesStackedMono(FieldEffectKind::Core, &coreEffect)) ||
            (needStructure && !renderFieldZonesStackedMono(FieldEffectKind::Structure, &structureEffect))) {
            return false;
        }
        timing.fieldZonesMs += std::chrono::duration_cast<std::chrono::duration<double, std::milli>>(
                                    std::chrono::steady_clock::now() - fieldZonesStart)
                                    .count();
    } else if (stackedFieldEnabled && fieldPlan.canonical3x3 && !preferLegacySizedFieldExecution) {
        timing.fieldBranch = "stacked-spectral";
        const auto fieldZonesStart = std::chrono::steady_clock::now();
        timing.fieldZoneBatchDepth = std::max(timing.fieldZoneBatchDepth, static_cast<int>(fieldPlan.zones.size()));
        if (!renderFieldZonesStackedSpectral(FieldEffectKind::Full, &effect) ||
            (needCore && !renderFieldZonesStackedSpectral(FieldEffectKind::Core, &coreEffect)) ||
            (needStructure && !renderFieldZonesStackedSpectral(FieldEffectKind::Structure, &structureEffect))) {
            return false;
        }
        timing.fieldZonesMs += std::chrono::duration_cast<std::chrono::duration<double, std::milli>>(
                                    std::chrono::steady_clock::now() - fieldZonesStart)
                                    .count();
    } else {
        timing.fieldBranch = "legacy";
        const auto fieldZonesStart = std::chrono::steady_clock::now();
        timing.fieldZoneBatchDepth = std::max(timing.fieldZoneBatchDepth, static_cast<int>(cache.fieldZones.size()));
        if (!renderFieldZonesLegacy(&effect,
                                    needCore && !splitFusedEffectOnly ? &coreEffect : nullptr,
                                    needStructure && !splitFusedEffectOnly ? &structureEffect : nullptr)) {
            return false;
        }
        timing.fieldZonesMs += std::chrono::duration_cast<std::chrono::duration<double, std::milli>>(
                                   std::chrono::steady_clock::now() - fieldZonesStart)
                                   .count();
    }
    if (shouldRunFieldValidation && timing.fieldBranch != "legacy" && timing.fieldBranch != "global") {
        PlaneSet legacyEffect;
        PlaneSet legacyCore;
        PlaneSet legacyStructure;
        const auto validationStart = std::chrono::steady_clock::now();
        timing.validationReferenceLegacy = true;
        if (!renderFieldZonesLegacy(&legacyEffect, needCore ? &legacyCore : nullptr, needStructure ? &legacyStructure : nullptr) ||
            !comparePlaneSets(effect, legacyEffect, &timing.validationEffectMaxAbs, "effect") ||
            (needCore && !comparePlaneSets(coreEffect, legacyCore, &timing.validationCoreMaxAbs, "core")) ||
            (needStructure && !comparePlaneSets(structureEffect, legacyStructure, &timing.validationStructureMaxAbs, "structure"))) {
            return false;
        }
        timing.validationRan = true;
        timing.validationMs += std::chrono::duration_cast<std::chrono::duration<double, std::milli>>(
                                   std::chrono::steady_clock::now() - validationStart)
                                   .count();
    }

    // Energy preserve: input energy was accumulated by the fused
    // selection/redistribute kernel, and (when the fused VkFFT R2C map
    // ran) effect energy by the map kernel; only fall back to a standalone
    // luma reduction when a different render path produced the effect.
    // The effect scale is folded into compositeFinalKernel because
    // scatter, creative fringe, and combine are all linear in RGB, so
    // every later pixel pass combines exactly as if the planes had been
    // scaled in place (saving one full-frame read+write pass).
    const bool preserveScaleDeferred =
        energyPreserve && params.debugView == LensDiffDebugView::Final;
    if (energyPreserve) {
        if (!effectEnergyFused) {
            lumaReduceKernel<<<flatGrid, flatBlock, 0, stream>>>(effect.r.ptr, effect.g.ptr, effect.b.ptr, pixelCount, effectEnergy.ptr);
            if (!checkCuda(cudaGetLastError(), "lumaReduceKernel-preserve", error)) {
                return false;
            }
        }
        computePreserveScaleKernelCuda<<<1, 1, 0, stream>>>(inputEnergy.ptr, effectEnergy.ptr, 1e-6f, preserveScale.ptr);
        if (!checkCuda(cudaGetLastError(), "computePreserveScaleKernelCuda", error)) {
            return false;
        }
        if (!preserveScaleDeferred) {
            scaleRgbByScalarKernel<<<flatGrid, flatBlock, 0, stream>>>(effect.r.ptr, effect.g.ptr, effect.b.ptr, pixelCount, preserveScale.ptr);
            if (!checkCuda(cudaGetLastError(), "scaleRgbByScalarKernel-preserve", error)) {
                return false;
            }
        }
    }

    PlaneSet scatterPreview;
    const double scatterRadiusPx = ResolveLensDiffScatterRadiusPx(params);
    const bool scatterActive = params.scatterAmount > 1e-6 && scatterRadiusPx > 0.25;
    const bool scatterDebug = params.debugView == LensDiffDebugView::Scatter;
    if (scatterActive || scatterDebug) {
        if (!timeCall(timing.scatterMs, [&] {
                if (scatterActive) {
                    const char* scatterSpatialEnv = std::getenv("LENSDIFF_CUDA_SCATTER_SPATIAL");
                    const bool useSpatialScatter = scatterSpatialEnv == nullptr
                        ? scatterRadiusPx <= 256.0
                        : (std::strcmp(scatterSpatialEnv, "0") != 0 && scatterRadiusPx <= 256.0);
                    if (useSpatialScatter) {
                        // Separable spatial Gaussian: the same discrete
                        // kernel as the FFT path, but two tiled passes
                        // instead of a padded batch=3 FFT pair. The
                        // vertical pass also folds in the combine
                        // (effect + amount * blur), avoiding a separate
                        // full-frame pass and scatter preview buffer.
                        if (scatterDebug && !allocatePlaneSet(scatterPreview)) {
                            if (error) *error = "cuda-alloc-scatter-preview";
                            return false;
                        }
                        const std::vector<float> kernel1d =
                            buildGaussian1DHost(static_cast<float>(scatterRadiusPx));
                        const int kernelRadius = static_cast<int>((kernel1d.size() - 1) / 2U);
                        PlaneSet scatterTmp;
                        DeviceBuffer<float> deviceKernel1d;
                        if (!allocatePlaneSet(scatterTmp) ||
                            !deviceKernel1d.allocate(kernel1d.size()) ||
                            checkCuda(cudaMemcpyAsync(deviceKernel1d.ptr, kernel1d.data(),
                                                       kernel1d.size() * sizeof(float),
                                                       cudaMemcpyHostToDevice, stream),
                                      "cudaMemcpyAsync-scatter-kernel1d", error) == false) {
                            return false;
                        }
                        const std::size_t loadWidth =
                            512U + 2U * static_cast<std::size_t>(kernelRadius);
                        const std::size_t horizontalSharedFloats =
                            3U * (loadWidth + ((loadWidth - 1U) >> 5) + 1U) +
                            (2U * static_cast<std::size_t>(kernelRadius) + 1U + 2U * 3U);
                        const std::size_t horizontalSharedBytes = horizontalSharedFloats * sizeof(float);
                        const dim3 horizontalGrid((width + 511) / 512, height);
                        separableGaussianHorizontalKernel<<<horizontalGrid, 128, horizontalSharedBytes, stream>>>(
                            effect.r.ptr, effect.g.ptr, effect.b.ptr,
                            scatterTmp.r.ptr, scatterTmp.g.ptr, scatterTmp.b.ptr,
                            deviceKernel1d.ptr, kernelRadius, width, height);
                        const std::size_t loadRows =
                            64U + 2U * static_cast<std::size_t>(kernelRadius);
                        const std::size_t verticalSharedFloats =
                            loadRows * 18U + (2U * static_cast<std::size_t>(kernelRadius) + 1U + 2U * 7U);
                        const std::size_t verticalSharedBytes = verticalSharedFloats * sizeof(float);
                        const dim3 verticalGrid((width + 15) / 16, (height + 63) / 64);
                        if (scatterDebug) {
                            separableGaussianVerticalKernel<<<verticalGrid, dim3(16, 8), verticalSharedBytes, stream>>>(
                                scatterTmp.r.ptr, scatterTmp.g.ptr, scatterTmp.b.ptr,
                                scatterPreview.r.ptr, scatterPreview.g.ptr, scatterPreview.b.ptr,
                                deviceKernel1d.ptr, kernelRadius, width, height,
                                nullptr, nullptr, nullptr, 0.0f);
                        } else {
                            const float scatterAmount = static_cast<float>(std::max(0.0, params.scatterAmount));
                            separableGaussianVerticalKernel<<<verticalGrid, dim3(16, 8), verticalSharedBytes, stream>>>(
                                scatterTmp.r.ptr, scatterTmp.g.ptr, scatterTmp.b.ptr,
                                effect.r.ptr, effect.g.ptr, effect.b.ptr,
                                deviceKernel1d.ptr, kernelRadius, width, height,
                                effect.r.ptr, effect.g.ptr, effect.b.ptr, scatterAmount);
                        }
                        if (!checkCuda(cudaGetLastError(), "separableGaussian-scatter", error)) {
                            return false;
                        }
                    } else {
                        if (!allocatePlaneSet(scatterPreview)) {
                            if (error) *error = "cuda-alloc-scatter-preview";
                            return false;
                        }
                        const LensDiffKernel scatterKernel = buildGaussianKernelHost(static_cast<float>(scatterRadiusPx));
                        if (!convolvePlaneSet(effect.r, effect.g, effect.b, scatterKernel, scatterPreview, "cuda-convolve-scatter")) {
                            return false;
                        }
                        combineRgbKernel<<<flatGrid, flatBlock, 0, stream>>>(
                            effect.r.ptr, effect.g.ptr, effect.b.ptr,
                            scatterPreview.r.ptr, scatterPreview.g.ptr, scatterPreview.b.ptr,
                            pixelCount,
                            1.0f,
                            static_cast<float>(std::max(0.0, params.scatterAmount)),
                            effect.r.ptr, effect.g.ptr, effect.b.ptr);
                        if (!checkCuda(cudaGetLastError(), "combineRgbKernel-scatter", error)) {
                            return false;
                        }
                    }
                } else if (!allocatePlaneSet(scatterPreview) ||
                           !clearPlaneSet(scatterPreview, "cudaMemsetAsync-scatter-preview")) {
                    if (error != nullptr && error->empty()) {
                        *error = "cuda-alloc-scatter-preview";
                    }
                    return false;
                }
                return true;
            })) {
            return false;
        }
    }

    PlaneSet creativeFringePreview;
    const double creativeFringePx = ResolveLensDiffCreativeFringePx(params);
    const bool creativeFringeActive = creativeFringePx > 1e-6;
    const bool creativeFringeDebug = params.debugView == LensDiffDebugView::CreativeFringe;
    if (creativeFringeActive || creativeFringeDebug) {
        if (!timeCall(timing.creativeFringeMs, [&] {
                PlaneSet fringedEffect;
                if (!allocatePlaneSet(fringedEffect) ||
                    (creativeFringeDebug && !allocatePlaneSet(creativeFringePreview))) {
                    if (error) *error = "cuda-alloc-creative-fringe";
                    return false;
                }
                if (creativeFringeActive) {
                    applyCreativeFringeKernel<<<grid2d, block2d, 0, stream>>>(
                        effect.r.ptr, effect.g.ptr, effect.b.ptr,
                        width, height,
                        static_cast<float>(std::max(0.0, creativeFringePx)),
                        fringedEffect.r.ptr, fringedEffect.g.ptr, fringedEffect.b.ptr,
                        creativeFringeDebug ? creativeFringePreview.r.ptr : nullptr,
                        creativeFringeDebug ? creativeFringePreview.g.ptr : nullptr,
                        creativeFringeDebug ? creativeFringePreview.b.ptr : nullptr);
                    if (!checkCuda(cudaGetLastError(), "applyCreativeFringeKernel", error)) {
                        return false;
                    }
                    // Swap the buffers instead of copying the fringed
                    // result back over `effect` (three 4K D2D copies).
                    std::swap(effect, fringedEffect);
                } else if (!clearPlaneSet(creativeFringePreview, "cudaMemsetAsync-creative-preview")) {
                    return false;
                }
                return true;
            })) {
            return false;
        }
    }

    const float effectGain = params.energyMode == LensDiffEnergyMode::Preserve
        ? static_cast<float>(std::clamp(params.effectGain, 0.0, 1.0))
        : static_cast<float>(std::max(0.0, params.effectGain));
    const float coreCompensation = params.energyMode == LensDiffEnergyMode::Preserve
        ? effectGain
        : static_cast<float>(std::max(0.0, params.coreCompensation));
    const float protectedCoreFraction = std::max(
        kMinimumSelectedCoreFloor,
        static_cast<float>(std::clamp(params.corePreserve, 0.0, 1.0)));
    const float maxRedistributedSubtractScale = redistributionScale > 1e-6f
        ? (1.0f - protectedCoreFraction) / redistributionScale
        : 0.0f;

    float* compositeDestination = packedOutput.ptr;
    const bool directCompositeOutput =
        params.debugView == LensDiffDebugView::Final &&
        resolveDirectPackedDestination(request, nativeWidth, nativeHeight, &compositeDestination);
    if (!timeCall(timing.compositeMs, [&] {
            if (params.debugView == LensDiffDebugView::Core) {
                if (resolutionAwareActive) {
                    PlaneSet display;
                    if (!timeCall(timing.nativeResampleMs, [&] {
                            return resamplePlaneSetToNative(coreEffect, display, "cuda-resample-core-display");
                        })) {
                        return false;
                    }
                    packRgbDebugKernel<<<nativeFlatGrid, flatBlock, 0, stream>>>(display.r.ptr, display.g.ptr, display.b.ptr, nullptr, nativePixelCount, 1.0f, packedOutput.ptr);
                } else {
                    packRgbDebugKernel<<<flatGrid, flatBlock, 0, stream>>>(coreEffect.r.ptr, coreEffect.g.ptr, coreEffect.b.ptr, nullptr, pixelCount, 1.0f, packedOutput.ptr);
                }
                return checkCuda(cudaGetLastError(), "packRgbDebugKernel-core", error);
            } else if (params.debugView == LensDiffDebugView::Structure) {
                if (resolutionAwareActive) {
                    PlaneSet display;
                    if (!timeCall(timing.nativeResampleMs, [&] {
                            return resamplePlaneSetToNative(structureEffect, display, "cuda-resample-structure-display");
                        })) {
                        return false;
                    }
                    packRgbDebugKernel<<<nativeFlatGrid, flatBlock, 0, stream>>>(display.r.ptr, display.g.ptr, display.b.ptr, nullptr, nativePixelCount, 1.0f, packedOutput.ptr);
                } else {
                    packRgbDebugKernel<<<flatGrid, flatBlock, 0, stream>>>(structureEffect.r.ptr, structureEffect.g.ptr, structureEffect.b.ptr, nullptr, pixelCount, 1.0f, packedOutput.ptr);
                }
                return checkCuda(cudaGetLastError(), "packRgbDebugKernel-structure", error);
            } else if (params.debugView == LensDiffDebugView::Effect) {
                if (resolutionAwareActive) {
                    PlaneSet display;
                    if (!timeCall(timing.nativeResampleMs, [&] {
                            return resamplePlaneSetToNative(effect, display, "cuda-resample-effect-display");
                        })) {
                        return false;
                    }
                    packRgbDebugKernel<<<nativeFlatGrid, flatBlock, 0, stream>>>(display.r.ptr, display.g.ptr, display.b.ptr, nullptr, nativePixelCount, 1.0f, packedOutput.ptr);
                } else {
                    packRgbDebugKernel<<<flatGrid, flatBlock, 0, stream>>>(effect.r.ptr, effect.g.ptr, effect.b.ptr, nullptr, pixelCount, 1.0f, packedOutput.ptr);
                }
                return checkCuda(cudaGetLastError(), "packRgbDebugKernel-effect", error);
            } else if (params.debugView == LensDiffDebugView::Scatter) {
                if (resolutionAwareActive) {
                    PlaneSet display;
                    if (!timeCall(timing.nativeResampleMs, [&] {
                            return resamplePlaneSetToNative(scatterPreview, display, "cuda-resample-scatter-display");
                        })) {
                        return false;
                    }
                    packRgbDebugKernel<<<nativeFlatGrid, flatBlock, 0, stream>>>(display.r.ptr, display.g.ptr, display.b.ptr, nullptr, nativePixelCount, 1.0f, packedOutput.ptr);
                } else {
                    packRgbDebugKernel<<<flatGrid, flatBlock, 0, stream>>>(scatterPreview.r.ptr, scatterPreview.g.ptr, scatterPreview.b.ptr, nullptr, pixelCount, 1.0f, packedOutput.ptr);
                }
                return checkCuda(cudaGetLastError(), "packRgbDebugKernel-scatter", error);
            } else if (params.debugView == LensDiffDebugView::CreativeFringe) {
                if (resolutionAwareActive) {
                    PlaneSet display;
                    if (!timeCall(timing.nativeResampleMs, [&] {
                            return resamplePlaneSetToNative(creativeFringePreview, display, "cuda-resample-creative-display");
                        })) {
                        return false;
                    }
                    packRgbDebugKernel<<<nativeFlatGrid, flatBlock, 0, stream>>>(display.r.ptr, display.g.ptr, display.b.ptr, nullptr, nativePixelCount, 1.0f, packedOutput.ptr);
                } else {
                    packRgbDebugKernel<<<flatGrid, flatBlock, 0, stream>>>(creativeFringePreview.r.ptr, creativeFringePreview.g.ptr, creativeFringePreview.b.ptr, nullptr, pixelCount, 1.0f, packedOutput.ptr);
                }
                return checkCuda(cudaGetLastError(), "packRgbDebugKernel-creative-fringe", error);
            }

            DeviceBuffer<float> redistributedRDisplay;
            DeviceBuffer<float> redistributedGDisplay;
            DeviceBuffer<float> redistributedBDisplay;
            DeviceBuffer<float> effectRDisplay;
            DeviceBuffer<float> effectGDisplay;
            DeviceBuffer<float> effectBDisplay;
            const DeviceBuffer<float>* compositeRedistR = &redistributedR;
            const DeviceBuffer<float>* compositeRedistG = &redistributedG;
            const DeviceBuffer<float>* compositeRedistB = &redistributedB;
            const DeviceBuffer<float>* compositeEffectR = &effect.r;
            const DeviceBuffer<float>* compositeEffectG = &effect.g;
            const DeviceBuffer<float>* compositeEffectB = &effect.b;
            std::size_t compositeCount = pixelCount;
            int compositeFlatGrid = flatGrid;
            if (resolutionAwareActive) {
                if (!timeCall(timing.nativeResampleMs, [&] {
                        return resamplePlaneToNative(redistributedR, redistributedRDisplay, "cuda-resample-redistributed-r") &&
                               resamplePlaneToNative(redistributedG, redistributedGDisplay, "cuda-resample-redistributed-g") &&
                               resamplePlaneToNative(redistributedB, redistributedBDisplay, "cuda-resample-redistributed-b") &&
                               resamplePlaneToNative(effect.r, effectRDisplay, "cuda-resample-effect-r") &&
                               resamplePlaneToNative(effect.g, effectGDisplay, "cuda-resample-effect-g") &&
                               resamplePlaneToNative(effect.b, effectBDisplay, "cuda-resample-effect-b");
                    })) {
                    return false;
                }
                compositeRedistR = &redistributedRDisplay;
                compositeRedistG = &redistributedGDisplay;
                compositeRedistB = &redistributedBDisplay;
                compositeEffectR = &effectRDisplay;
                compositeEffectG = &effectGDisplay;
                compositeEffectB = &effectBDisplay;
                compositeCount = nativePixelCount;
                compositeFlatGrid = nativeFlatGrid;
            }
            compositeFinalKernel<<<compositeFlatGrid, flatBlock, 0, stream>>>(nativeSrcR.ptr,
                                                                               nativeSrcG.ptr,
                                                                               nativeSrcB.ptr,
                                                                               nativeSrcA.ptr,
                                                                               compositeRedistR->ptr,
                                                                               compositeRedistG->ptr,
                                                                               compositeRedistB->ptr,
                                                                               compositeEffectR->ptr,
                                                                               compositeEffectG->ptr,
                                                                               compositeEffectB->ptr,
                                                                               compositeCount,
                                                                               coreCompensation,
                                                                               effectGain,
                                                                               maxRedistributedSubtractScale,
                                                                               inputTransfer,
                                                                               preserveScaleDeferred ? preserveScale.ptr : nullptr,
                                                                               compositeDestination);
            return checkCuda(cudaGetLastError(), "compositeFinalKernel", error);
        })) {
        return false;
    }

    if (directCompositeOutput) {
        logTimingBreakdown();
        return true;
    }
    bool copyOk = false;
    if (!timeCall(timing.outputCopyMs, [&] {
            copyOk = copyPackedToDestination(request, packedOutput.ptr, nativeWidth, nativeHeight, stream, cudaMemcpyDeviceToDevice, error);
            return copyOk;
        })) {
        return false;
    }
    logTimingBreakdown();
    return copyOk;
}

void RequestLensDiffCudaCacheTrim() {
    gLensDiffCudaCacheTrimRequested.store(true, std::memory_order_release);
}
