#include "LensDiffCudaVkFFT.h"

#ifndef VKFFT_BACKEND
#define VKFFT_BACKEND 1
#endif

#include <vkFFT.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

struct RawCudaBuffer {
    void* ptr = nullptr;
    std::size_t bytes = 0;

    RawCudaBuffer() = default;
    RawCudaBuffer(const RawCudaBuffer&) = delete;
    RawCudaBuffer& operator=(const RawCudaBuffer&) = delete;

    RawCudaBuffer(RawCudaBuffer&& other) noexcept
        : ptr(other.ptr), bytes(other.bytes) {
        other.ptr = nullptr;
        other.bytes = 0;
    }

    RawCudaBuffer& operator=(RawCudaBuffer&& other) noexcept {
        if (this != &other) {
            release();
            ptr = other.ptr;
            bytes = other.bytes;
            other.ptr = nullptr;
            other.bytes = 0;
        }
        return *this;
    }

    ~RawCudaBuffer() { release(); }

    bool allocate(std::size_t newBytes) {
        if (newBytes == 0) {
            release();
            return true;
        }
        if (ptr != nullptr && bytes == newBytes) {
            return true;
        }
        release();
        if (cudaMalloc(&ptr, newBytes) != cudaSuccess) {
            ptr = nullptr;
            bytes = 0;
            return false;
        }
        bytes = newBytes;
        return true;
    }

    void release() {
        if (ptr != nullptr) {
            cudaFree(ptr);
            ptr = nullptr;
            bytes = 0;
        }
    }
};

bool vkfftDiskCacheEnabled() {
    const char* value = std::getenv("LENSDIFF_VKFFT_DISK_CACHE");
    if (value == nullptr || *value == '\0') {
        return true;
    }
    const std::string text(value);
    return text != "0" && text != "false" && text != "FALSE" && text != "off" && text != "OFF";
}

std::string vkfftDiskCachePath(int deviceId, int width, int height, int batchCount, int performR2C,
                               int convolutionKernels) {
    if (!vkfftDiskCacheEnabled()) {
        return {};
    }
    const char* localAppData = std::getenv("LOCALAPPDATA");
    if (localAppData == nullptr || *localAppData == '\0') {
        return {};
    }
    cudaDeviceProp properties {};
    if (cudaGetDeviceProperties(&properties, deviceId) != cudaSuccess) {
        return {};
    }
    int runtimeVersion = 0;
    cudaRuntimeGetVersion(&runtimeVersion);
    std::ostringstream key;
    // Bump the version token whenever the vendored VkFFT or plan configuration changes.
    key << "lensdiff-cuda-vkfft-3|" << properties.name << "|" << properties.major << "."
        << properties.minor << "|" << runtimeVersion << "|" << width << "x" << height << "|batch="
        << batchCount << "|r2c=" << performR2C << "|conv=" << convolutionKernels;
    const std::string keyText = key.str();
    std::uint64_t hash = 1469598103934665603ull;
    for (unsigned char c : keyText) {
        hash ^= static_cast<std::uint64_t>(c);
        hash *= 1099511628211ull;
    }
    std::error_code ec;
    std::filesystem::path directory = std::filesystem::path(localAppData) / "LensDiff" / "VkFFTCache";
    std::filesystem::create_directories(directory, ec);
    if (ec) {
        return {};
    }
    std::ostringstream filename;
    filename << std::hex << std::setfill('0') << std::setw(16) << hash << ".bin";
    return (directory / filename.str()).string();
}

bool readVkFFTBinary(const std::string& path, std::vector<char>* outBytes) {
    if (path.empty() || outBytes == nullptr) {
        return false;
    }
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) {
        return false;
    }
    const std::streamoff size = file.tellg();
    if (size <= 16 || size > 512LL * 1024LL * 1024LL) {
        return false;
    }
    outBytes->resize(static_cast<std::size_t>(size));
    file.seekg(0, std::ios::beg);
    if (!file.read(outBytes->data(), static_cast<std::streamsize>(outBytes->size()))) {
        outBytes->clear();
        return false;
    }
    return true;
}

void writeVkFFTBinary(const std::string& path, const void* bytes, std::size_t size) {
    if (path.empty() || bytes == nullptr || size <= 16) {
        return;
    }
    const std::string tempPath = path + ".tmp";
    {
        std::ofstream file(tempPath, std::ios::binary | std::ios::trunc);
        if (!file) {
            return;
        }
        file.write(static_cast<const char*>(bytes), static_cast<std::streamsize>(size));
        if (!file) {
            return;
        }
    }
    std::error_code ec;
    std::filesystem::rename(tempPath, path, ec);
    if (ec) {
        std::filesystem::remove(path, ec);
        std::filesystem::rename(tempPath, path, ec);
    }
    if (ec) {
        std::filesystem::remove(tempPath, ec);
        return;
    }
    // Bound the cache: keep the most recent 64 compiled plans.
    const std::filesystem::path directory = std::filesystem::path(path).parent_path();
    std::vector<std::pair<std::filesystem::file_time_type, std::filesystem::path>> entries;
    for (std::filesystem::directory_iterator it(directory, ec), end; !ec && it != end; it.increment(ec)) {
        if (!it->is_regular_file(ec) || it->path().extension() != ".bin") {
            continue;
        }
        entries.emplace_back(it->last_write_time(ec), it->path());
    }
    if (entries.size() > 64U) {
        std::sort(entries.begin(), entries.end(), [](const auto& a, const auto& b) {
            return a.first < b.first;
        });
        const std::size_t removeCount = entries.size() - 64U;
        for (std::size_t i = 0; i < removeCount; ++i) {
            std::error_code removeEc;
            std::filesystem::remove(entries[i].second, removeEc);
        }
    }
}

struct VkFFTPlanKey {
    int deviceId = 0;
    int repositoryTag = 0;
    int width = 0;
    int height = 0;
    int batchCount = 0;
    int useLut = 0;
    int performR2C = 0;
    int convolutionKernels = 0;

    bool operator==(const VkFFTPlanKey& other) const {
        return deviceId == other.deviceId &&
               repositoryTag == other.repositoryTag &&
               width == other.width &&
               height == other.height &&
               batchCount == other.batchCount &&
               useLut == other.useLut &&
               performR2C == other.performR2C &&
               convolutionKernels == other.convolutionKernels;
    }
};

struct VkFFTPlanKeyHasher {
    std::size_t operator()(const VkFFTPlanKey& key) const noexcept {
        std::size_t hash = static_cast<std::size_t>(key.deviceId);
        hash = hash * 40503u + static_cast<std::size_t>(key.repositoryTag);
        hash = hash * 1315423911u + static_cast<std::size_t>(key.width);
        hash = hash * 2654435761u + static_cast<std::size_t>(key.height);
        hash = hash * 2246822519u + static_cast<std::size_t>(key.batchCount);
        hash = hash * 3266489917u + static_cast<std::size_t>(key.useLut);
        hash = hash * 668265263u + static_cast<std::size_t>(key.performR2C);
        hash = hash * 2246822519u + static_cast<std::size_t>(key.convolutionKernels);
        return hash;
    }
};

struct PersistentVkFFTPlanRepository {
    struct PlanEntry {
        VkFFTApplication app {};
        RawCudaBuffer placeholderBuffer;
        std::size_t placeholderBytes = 0;
        std::size_t planBytes = 0;
        std::size_t tempBytes = 0;
        CUdevice device = 0;
        cudaStream_t stream = nullptr;
        bool initialized = false;
        bool inUse = false;
        std::uint64_t stamp = 0;
        cudaEvent_t readyEvent = nullptr;

        ~PlanEntry() {
            if (initialized) {
                deleteVkFFT(&app);
                initialized = false;
            }
            if (readyEvent != nullptr) {
                cudaEventDestroy(readyEvent);
                readyEvent = nullptr;
            }
        }
    };

    std::mutex mutex;
    std::unordered_map<VkFFTPlanKey, std::vector<std::unique_ptr<PlanEntry>>, VkFFTPlanKeyHasher> entries;
    std::size_t totalBytes = 0;
    std::uint64_t nextStamp = 0;
};

PersistentVkFFTPlanRepository& persistentVkFFTPlanRepository() {
    static PersistentVkFFTPlanRepository repository;
    return repository;
}

void clearUnusedVkFFTPlans() {
    PersistentVkFFTPlanRepository& repository = persistentVkFFTPlanRepository();
    std::vector<std::unique_ptr<PersistentVkFFTPlanRepository::PlanEntry>> retired;
    {
        std::lock_guard<std::mutex> lock(repository.mutex);
        for (auto it = repository.entries.begin(); it != repository.entries.end();) {
            auto& pool = it->second;
            for (auto entryIt = pool.begin(); entryIt != pool.end();) {
                if (*entryIt && !(*entryIt)->inUse) {
                    repository.totalBytes -= ((*entryIt)->planBytes + (*entryIt)->tempBytes);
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
    // retired destructs here, outside the repository lock.
    retired.clear();
}

bool makePlanEntry(int width,
                   int height,
                   int batchCount,
                   int performR2C,
                   int convolutionKernels,
                   cudaStream_t stream,
                   double* outInitMs,
                   std::unique_ptr<PersistentVkFFTPlanRepository::PlanEntry>* outEntry,
                   std::string* error) {
    if (outEntry == nullptr) {
        if (error) {
            *error = "cuda-vkfft-null-entry";
        }
        return false;
    }

    int deviceId = 0;
    if (cudaGetDevice(&deviceId) != cudaSuccess) {
        if (error) {
            *error = "cuda-vkfft-get-device-failed";
        }
        return false;
    }

    auto entry = std::make_unique<PersistentVkFFTPlanRepository::PlanEntry>();
    if (cuDeviceGet(&entry->device, deviceId) != CUDA_SUCCESS) {
        if (error) {
            *error = "cuda-vkfft-cuDeviceGet-failed";
        }
        return false;
    }

    // R2C plans work on the half-width layout ((width/2+1) complex
    // columns), C2C plans need the full complex grid. The placeholder
    // buffer only exists to satisfy initializeVkFFT; every append passes
    // an explicit launch buffer, so it is released right after init to
    // avoid holding hundreds of MiB per cached plan.
    const std::size_t halfSliceBytes =
        (performR2C != 0)
            ? static_cast<std::size_t>(width / 2 + 1) *
                  static_cast<std::size_t>(height) * sizeof(float) * 2u
            : static_cast<std::size_t>(width) *
                  static_cast<std::size_t>(height) * sizeof(float) * 2u;
    const bool convolutionPlan = convolutionKernels > 0;
    const std::size_t logicalOutputBytes =
        convolutionPlan
            ? halfSliceBytes * static_cast<std::size_t>(convolutionKernels)
            : halfSliceBytes * static_cast<std::size_t>(batchCount);
    const std::size_t placeholderAllocBytes =
        convolutionPlan
            ? std::max<std::size_t>(1u, std::min<std::size_t>(logicalOutputBytes, 4u * 1024u * 1024u))
            : std::max<std::size_t>(logicalOutputBytes, 1u);
    if (!entry->placeholderBuffer.allocate(placeholderAllocBytes)) {
        if (error) {
            *error = "cuda-vkfft-placeholder-buffer-allocation-failed";
        }
        return false;
    }
    entry->placeholderBytes = logicalOutputBytes;
    entry->planBytes = logicalOutputBytes;
    entry->stream = stream;

    void* placeholderPtr = entry->placeholderBuffer.ptr;
    pfUINT bufferSize = static_cast<pfUINT>(logicalOutputBytes);
    pfUINT tempBufferSize = 0;
    VkFFTConfiguration configuration {};
    configuration.FFTdim = 2;
    configuration.size[0] = static_cast<pfUINT>(width);
    configuration.size[1] = static_cast<pfUINT>(height);
    configuration.numberBatches = static_cast<pfUINT>(convolutionPlan ? 1 : batchCount);
    configuration.device = &entry->device;
    configuration.stream = &entry->stream;
    configuration.num_streams = 1;
    configuration.buffer = &placeholderPtr;
    configuration.bufferSize = &bufferSize;
    configuration.tempBufferSize = &tempBufferSize;
    configuration.useLUT = 1;
    configuration.performR2C = performR2C != 0 ? 1 : 0;
    configuration.makeForwardPlanOnly = 0;
    configuration.makeInversePlanOnly = 0;

    void* placeholderInputPtr = placeholderPtr;
    void* placeholderKernelPtr = placeholderPtr;
    pfUINT inputBufferSize = static_cast<pfUINT>(
        static_cast<std::size_t>(width) * static_cast<std::size_t>(height) * sizeof(float));
    pfUINT kernelBufferSize = static_cast<pfUINT>(logicalOutputBytes);
    if (convolutionPlan) {
        configuration.performConvolution = 1;
        configuration.numberKernels = static_cast<pfUINT>(convolutionKernels);
        configuration.coordinateFeatures = 1;
        configuration.isInputFormatted = 1;
        configuration.isOutputFormatted = 0;
        configuration.normalize = 1;
        configuration.inputBuffer = &placeholderInputPtr;
        configuration.inputBufferSize = &inputBufferSize;
        configuration.kernel = &placeholderKernelPtr;
        configuration.kernelSize = &kernelBufferSize;
    }

    const std::string diskCachePath =
        vkfftDiskCachePath(deviceId, width, height, batchCount, performR2C, convolutionKernels);
    std::vector<char> cachedBinary;
    bool triedLoad = false;
    if (!diskCachePath.empty() && readVkFFTBinary(diskCachePath, &cachedBinary)) {
        configuration.loadApplicationFromString = 1;
        configuration.loadApplicationString = cachedBinary.data();
        configuration.saveApplicationToString = 0;
        triedLoad = true;
    } else if (!diskCachePath.empty()) {
        configuration.saveApplicationToString = 1;
    }

    auto initStart = std::chrono::steady_clock::now();
    VkFFTResult result = initializeVkFFT(&entry->app, configuration);
    if (result != VKFFT_SUCCESS && triedLoad) {
        // Corrupt or incompatible cache entry: fall back to a fresh compile.
        deleteVkFFT(&entry->app);
        entry->app = {};
        entry->initialized = false;
        configuration.loadApplicationFromString = 0;
        configuration.loadApplicationString = nullptr;
        configuration.saveApplicationToString = diskCachePath.empty() ? 0 : 1;
        triedLoad = false;
        initStart = std::chrono::steady_clock::now();
        result = initializeVkFFT(&entry->app, configuration);
    }
    const double initMs = std::chrono::duration_cast<std::chrono::duration<double, std::milli>>(
                              std::chrono::steady_clock::now() - initStart)
                              .count();
    if (outInitMs != nullptr) {
        *outInitMs = initMs;
    }
    if (result != VKFFT_SUCCESS) {
        if (error != nullptr) {
            *error = "cuda-vkfft-init-failed:" + std::string(getVkFFTErrorString(result));
        }
        return false;
    }
    if (!triedLoad && !diskCachePath.empty()) {
        if (entry->app.saveApplicationString != nullptr && entry->app.applicationStringSize > 16U) {
            writeVkFFTBinary(diskCachePath, entry->app.saveApplicationString, entry->app.applicationStringSize);
        }
    }

    if (cudaEventCreateWithFlags(&entry->readyEvent, cudaEventDisableTiming) != cudaSuccess) {
        if (error != nullptr) {
            *error = "cuda-vkfft-ready-event-create-failed";
        }
        deleteVkFFT(&entry->app);
        entry->initialized = false;
        return false;
    }

    entry->tempBytes = static_cast<std::size_t>(tempBufferSize);
    // The device-side buffer pointer table is refreshed from the launch
    // buffer on every append, so the initialization placeholder can be
    // returned to the driver now.
    entry->placeholderBuffer.release();
    entry->initialized = true;
    *outEntry = std::move(entry);
    return true;
}

PersistentVkFFTPlanRepository::PlanEntry* entryFromLease(const LensDiffCudaVkFFTPlanLease& lease) {
    return static_cast<PersistentVkFFTPlanRepository::PlanEntry*>(lease.entry);
}

PersistentVkFFTPlanRepository* repositoryFromLease(const LensDiffCudaVkFFTPlanLease& lease) {
    return static_cast<PersistentVkFFTPlanRepository*>(lease.repository);
}

}  // namespace

void lensDiffCudaVkFFTClearUnusedPlans() {
    clearUnusedVkFFTPlans();
}

LensDiffCudaVkFFTPlanLease::LensDiffCudaVkFFTPlanLease(LensDiffCudaVkFFTPlanLease&& other) noexcept
    : repository(other.repository),
      entry(other.entry),
      releaseStream(other.releaseStream),
      persistent(other.persistent) {
    other.repository = nullptr;
    other.entry = nullptr;
    other.releaseStream = nullptr;
    other.persistent = false;
}

LensDiffCudaVkFFTPlanLease& LensDiffCudaVkFFTPlanLease::operator=(LensDiffCudaVkFFTPlanLease&& other) noexcept {
    if (this != &other) {
        release();
        repository = other.repository;
        entry = other.entry;
        releaseStream = other.releaseStream;
        persistent = other.persistent;
        other.repository = nullptr;
        other.entry = nullptr;
        other.releaseStream = nullptr;
        other.persistent = false;
    }
    return *this;
}

LensDiffCudaVkFFTPlanLease::~LensDiffCudaVkFFTPlanLease() {
    release();
}

void LensDiffCudaVkFFTPlanLease::release() {
    if (entry == nullptr) {
        repository = nullptr;
        releaseStream = nullptr;
        persistent = false;
        return;
    }

    auto* planEntry = entryFromLease(*this);
    if (persistent) {
        if (planEntry->readyEvent != nullptr && releaseStream != nullptr) {
            cudaEventRecord(planEntry->readyEvent, releaseStream);
        }
        auto* repositoryPtr = repositoryFromLease(*this);
        if (repositoryPtr != nullptr) {
            std::lock_guard<std::mutex> lock(repositoryPtr->mutex);
            planEntry->inUse = false;
        }
    } else {
        delete planEntry;
    }

    repository = nullptr;
    entry = nullptr;
    releaseStream = nullptr;
    persistent = false;
}

std::size_t LensDiffCudaVkFFTPlanLease::workBytes() const {
    const auto* planEntry = entryFromLease(*this);
    return planEntry != nullptr ? planEntry->tempBytes : 0;
}

bool lensDiffCudaVkFFTAcquirePlan(bool persistentRepository,
                                  int repositoryTag,
                                  int width,
                                  int height,
                                  int batchCount,
                                  cudaStream_t stream,
                                  double* outInitMs,
                                  bool* outCacheHit,
                                  LensDiffCudaVkFFTPlanLease* outPlan,
                                  std::string* error,
                                  int performR2C) {
    if (outPlan == nullptr || width <= 0 || height <= 0 || batchCount <= 0) {
        if (error != nullptr) {
            *error = "cuda-vkfft-invalid-plan-request";
        }
        return false;
    }

    outPlan->release();
    if (outCacheHit != nullptr) {
        *outCacheHit = false;
    }
    if (outInitMs != nullptr) {
        *outInitMs = 0.0;
    }

    if (!persistentRepository) {
        std::unique_ptr<PersistentVkFFTPlanRepository::PlanEntry> entry;
        if (!makePlanEntry(width, height, batchCount, performR2C, 0, stream, outInitMs, &entry, error)) {
            return false;
        }
        outPlan->entry = entry.release();
        outPlan->releaseStream = stream;
        outPlan->persistent = false;
        return true;
    }

    int deviceId = 0;
    if (cudaGetDevice(&deviceId) != cudaSuccess) {
        if (error != nullptr) {
            *error = "cuda-vkfft-get-device-failed";
        }
        return false;
    }

    PersistentVkFFTPlanRepository& repository = persistentVkFFTPlanRepository();
    const VkFFTPlanKey key {deviceId, repositoryTag, width, height, batchCount, 1, performR2C, 0};
    {
        std::lock_guard<std::mutex> lock(repository.mutex);
        auto& pool = repository.entries[key];
        for (auto& entryPtr : pool) {
            if (entryPtr != nullptr && !entryPtr->inUse) {
                entryPtr->inUse = true;
                entryPtr->stamp = ++repository.nextStamp;
                entryPtr->stream = stream;
                if (entryPtr->readyEvent != nullptr &&
                    cudaStreamWaitEvent(stream, entryPtr->readyEvent, 0) != cudaSuccess) {
                    entryPtr->inUse = false;
                    if (error != nullptr) {
                        *error = "cuda-vkfft-stream-wait-failed";
                    }
                    return false;
                }
                outPlan->repository = &repository;
                outPlan->entry = entryPtr.get();
                outPlan->releaseStream = stream;
                outPlan->persistent = true;
                if (outCacheHit != nullptr) {
                    *outCacheHit = true;
                }
                return true;
            }
        }
    }

    std::unique_ptr<PersistentVkFFTPlanRepository::PlanEntry> entry;
    if (!makePlanEntry(width, height, batchCount, performR2C, 0, stream, outInitMs, &entry, error)) {
        return false;
    }

    std::lock_guard<std::mutex> lock(repository.mutex);
    auto& pool = repository.entries[key];
    entry->inUse = true;
    entry->stamp = ++repository.nextStamp;
    // LRU eviction keyed by logical buffer footprint (the placeholder
    // itself is released after init; it only acts as a size weight).
    // Keep a soft budget for similar-sized plans so radius/padded-dim
    // sweeps retain a few geometry buckets for instant re-use, but never
    // evict tiny plans (raw PSF, batch=1 driver) to make room for one
    // large batched plan: recompiling those small plans cost >100 ms
    // each edit. The hard cap still bounds the repository overall.
    constexpr std::size_t kMaxVkFFTPlanCacheBytes = 1024U * 1024U * 1024U;
    const std::size_t entryBytes = entry->planBytes + entry->tempBytes;
    auto evictOldest = [&](std::size_t minBytes) -> bool {
        auto oldestIt = repository.entries.end();
        std::size_t oldestIndex = 0;
        std::uint64_t oldestStamp = UINT64_MAX;
        for (auto it = repository.entries.begin(); it != repository.entries.end(); ++it) {
            for (std::size_t i = 0; i < it->second.size(); ++i) {
                if (it->second[i] != nullptr && !it->second[i]->inUse &&
                    it->second[i]->placeholderBytes >= minBytes &&
                    it->second[i]->stamp < oldestStamp) {
                    oldestStamp = it->second[i]->stamp;
                    oldestIt = it;
                    oldestIndex = i;
                }
            }
        }
        if (oldestIt == repository.entries.end()) {
            return false;
        }
        const auto& victim = oldestIt->second[oldestIndex];
        repository.totalBytes -= victim->planBytes + victim->tempBytes;
        oldestIt->second.erase(oldestIt->second.begin() + static_cast<std::ptrdiff_t>(oldestIndex));
        return true;
    };
    while (repository.totalBytes + entryBytes > kMaxVkFFTPlanCacheBytes) {
        const std::size_t sameClassMin = std::max<std::size_t>(1U, entryBytes / 4U);
        if (!evictOldest(sameClassMin)) {
            break;
        }
    }
    // Hard cap regardless of size class, so sweeping padded dimensions
    // can never accumulate an unbounded plan repository.
    constexpr std::size_t kMaxVkFFTHardBytes = 2048U * 1024U * 1024U;
    while (repository.totalBytes + entryBytes > kMaxVkFFTHardBytes) {
        if (!evictOldest(1U)) {
            break;
        }
    }
    repository.totalBytes += entryBytes;
    auto* entryRaw = entry.get();
    pool.push_back(std::move(entry));
    outPlan->repository = &repository;
    outPlan->entry = entryRaw;
    outPlan->releaseStream = stream;
    outPlan->persistent = true;
    return true;
}

bool lensDiffCudaVkFFTAcquireConvolutionPlan(bool persistentRepository,
                                             int repositoryTag,
                                             int width,
                                             int height,
                                             int kernelCount,
                                             cudaStream_t stream,
                                             double* outInitMs,
                                             bool* outCacheHit,
                                             LensDiffCudaVkFFTPlanLease* outPlan,
                                             std::string* error) {
    if (outPlan == nullptr || width <= 0 || height <= 0 || kernelCount <= 0 ||
        (width & 1) != 0) {
        if (error != nullptr) {
            *error = "cuda-vkfft-invalid-convolution-plan-request";
        }
        return false;
    }
    outPlan->release();
    if (outCacheHit != nullptr) {
        *outCacheHit = false;
    }
    if (outInitMs != nullptr) {
        *outInitMs = 0.0;
    }
    if (!persistentRepository) {
        std::unique_ptr<PersistentVkFFTPlanRepository::PlanEntry> entry;
        if (!makePlanEntry(width, height, 1, 1, kernelCount, stream, outInitMs, &entry, error)) {
            return false;
        }
        outPlan->entry = entry.release();
        outPlan->releaseStream = stream;
        outPlan->persistent = false;
        return true;
    }
    int deviceId = 0;
    if (cudaGetDevice(&deviceId) != cudaSuccess) {
        if (error != nullptr) {
            *error = "cuda-vkfft-get-device-failed";
        }
        return false;
    }
    PersistentVkFFTPlanRepository& repository = persistentVkFFTPlanRepository();
    const VkFFTPlanKey key {deviceId, repositoryTag, width, height, 1, 1, 1, kernelCount};
    {
        std::lock_guard<std::mutex> lock(repository.mutex);
        auto& pool = repository.entries[key];
        for (auto& entryPtr : pool) {
            if (entryPtr != nullptr && !entryPtr->inUse) {
                entryPtr->inUse = true;
                entryPtr->stamp = ++repository.nextStamp;
                entryPtr->stream = stream;
                if (entryPtr->readyEvent != nullptr &&
                    cudaStreamWaitEvent(stream, entryPtr->readyEvent, 0) != cudaSuccess) {
                    entryPtr->inUse = false;
                    if (error != nullptr) {
                        *error = "cuda-vkfft-stream-wait-failed";
                    }
                    return false;
                }
                outPlan->repository = &repository;
                outPlan->entry = entryPtr.get();
                outPlan->releaseStream = stream;
                outPlan->persistent = true;
                if (outCacheHit != nullptr) {
                    *outCacheHit = true;
                }
                return true;
            }
        }
    }
    std::unique_ptr<PersistentVkFFTPlanRepository::PlanEntry> entry;
    if (!makePlanEntry(width, height, 1, 1, kernelCount, stream, outInitMs, &entry, error)) {
        return false;
    }
    std::lock_guard<std::mutex> lock(repository.mutex);
    auto& pool = repository.entries[key];
    entry->inUse = true;
    entry->stamp = ++repository.nextStamp;
    constexpr std::size_t kMaxVkFFTPlanCacheBytes = 1024U * 1024U * 1024U;
    const std::size_t entryBytes = entry->planBytes + entry->tempBytes;
    auto evictOldest = [&](std::size_t minBytes) -> bool {
        auto oldestIt = repository.entries.end();
        std::size_t oldestIndex = 0;
        std::uint64_t oldestStamp = UINT64_MAX;
        for (auto it = repository.entries.begin(); it != repository.entries.end(); ++it) {
            for (std::size_t i = 0; i < it->second.size(); ++i) {
                if (it->second[i] != nullptr && !it->second[i]->inUse &&
                    it->second[i]->placeholderBytes >= minBytes &&
                    it->second[i]->stamp < oldestStamp) {
                    oldestStamp = it->second[i]->stamp;
                    oldestIt = it;
                    oldestIndex = i;
                }
            }
        }
        if (oldestIt == repository.entries.end()) {
            return false;
        }
        const auto& victim = oldestIt->second[oldestIndex];
        repository.totalBytes -= victim->planBytes + victim->tempBytes;
        oldestIt->second.erase(oldestIt->second.begin() + static_cast<std::ptrdiff_t>(oldestIndex));
        return true;
    };
    while (repository.totalBytes + entryBytes > kMaxVkFFTPlanCacheBytes) {
        const std::size_t sameClassMin = std::max<std::size_t>(1U, entryBytes / 4U);
        if (!evictOldest(sameClassMin)) {
            break;
        }
    }
    constexpr std::size_t kMaxVkFFTHardBytes = 2048U * 1024U * 1024U;
    while (repository.totalBytes + entryBytes > kMaxVkFFTHardBytes) {
        if (!evictOldest(1U)) {
            break;
        }
    }
    repository.totalBytes += entryBytes;
    auto* entryRaw = entry.get();
    pool.push_back(std::move(entry));
    outPlan->repository = &repository;
    outPlan->entry = entryRaw;
    outPlan->releaseStream = stream;
    outPlan->persistent = true;
    return true;
}

bool lensDiffCudaVkFFTExecC2C(LensDiffCudaVkFFTPlanLease* plan,
                              void* buffer,
                              bool inverse,
                              std::string* error) {
    if (plan == nullptr || plan->entry == nullptr || buffer == nullptr) {
        if (error != nullptr) {
            *error = "cuda-vkfft-invalid-execute";
        }
        return false;
    }

    auto* planEntry = entryFromLease(*plan);
    void* launchBuffer = buffer;
    VkFFTLaunchParams launchParams {};
    launchParams.buffer = &launchBuffer;
    const VkFFTResult result = VkFFTAppend(&planEntry->app, inverse ? 1 : -1, &launchParams);
    if (result != VKFFT_SUCCESS) {
        if (error != nullptr) {
            *error = "cuda-vkfft-append-failed:" + std::string(getVkFFTErrorString(result));
        }
        return false;
    }
    return true;
}

bool lensDiffCudaVkFFTExecConvolution(LensDiffCudaVkFFTPlanLease* plan,
                                      const void* inputReal,
                                      void* kernelSpectra,
                                      void* outputPlanes,
                                      std::string* error) {
    if (plan == nullptr || plan->entry == nullptr || inputReal == nullptr ||
        kernelSpectra == nullptr || outputPlanes == nullptr) {
        if (error != nullptr) {
            *error = "cuda-vkfft-invalid-convolution-execute";
        }
        return false;
    }
    auto* planEntry = entryFromLease(*plan);
    void* launchInput = const_cast<void*>(inputReal);
    void* launchKernel = kernelSpectra;
    void* launchBuffer = outputPlanes;
    VkFFTLaunchParams launchParams {};
    launchParams.buffer = &launchBuffer;
    launchParams.outputBuffer = &launchBuffer;
    launchParams.inputBuffer = &launchInput;
    launchParams.kernel = &launchKernel;
    const VkFFTResult result = VkFFTAppend(&planEntry->app, -1, &launchParams);
    if (result != VKFFT_SUCCESS) {
        if (error != nullptr) {
            *error = "cuda-vkfft-convolution-append-failed:" + std::string(getVkFFTErrorString(result));
        }
        return false;
    }
    return true;
}
