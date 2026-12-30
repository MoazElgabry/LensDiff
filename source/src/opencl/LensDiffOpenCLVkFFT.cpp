#include "LensDiffOpenCLVkFFT.h"

#ifndef VKFFT_BACKEND
#define VKFFT_BACKEND 3
#endif

#include <vkFFT.h>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

// ---------------------------------------------------------------------------
// Plan guard: cross-platform equivalent of Metal's dispatch_semaphore_t(1).
// tryAcquire() is non-blocking; release() is called from the CL event callback.
// ---------------------------------------------------------------------------

struct PlanGuard {
    std::mutex mutex;
    bool inUse = false;

    // Non-blocking: returns true and marks inUse if the plan is free.
    bool tryAcquire() noexcept {
        std::lock_guard<std::mutex> lock(mutex);
        if (inUse) {
            return false;
        }
        inUse = true;
        return true;
    }

    // Called from the GPU completion callback or on error cleanup.
    void release() noexcept {
        {
            std::lock_guard<std::mutex> lock(mutex);
            inUse = false;
        }
    }
};

// ---------------------------------------------------------------------------
// Plan
// ---------------------------------------------------------------------------

struct CachedVkFFTPlan {
    VkFFTApplication app {};
    cl_mem configBuffer = nullptr;
    pfUINT configBufferBytes = 0;
    std::size_t planBytes = 0;
    cl_context context = nullptr; // retained; used in destructor
    // Guards one GPU use at a time. acquirePlan takes this before returning;
    // the GPU completion callback releases it so the pool entry becomes
    // available for the next render.
    PlanGuard guard;

    ~CachedVkFFTPlan() {
        deleteVkFFT(&app);
        if (configBuffer != nullptr) {
            clReleaseMemObject(configBuffer);
            configBuffer = nullptr;
        }
        if (context != nullptr) {
            clReleaseContext(context);
            context = nullptr;
        }
    }
};

struct PlanCallbackState {
    std::shared_ptr<CachedVkFFTPlan> plan;
};

void CL_CALLBACK releasePlanAfterEvent(cl_event, cl_int, void* userData) {
    std::unique_ptr<PlanCallbackState> state(static_cast<PlanCallbackState*>(userData));
    if (state && state->plan) {
        state->plan->guard.release();
    }
}

// ---------------------------------------------------------------------------
// Plan pool
// ---------------------------------------------------------------------------

struct VkFFTPlanKey {
    cl_device_id device = nullptr;
    cl_context context = nullptr;
    int width = 0;
    int height = 0;
    int imageCount = 0;
    int performR2C = 0;

    bool operator==(const VkFFTPlanKey& other) const noexcept {
        return device == other.device &&
               context == other.context &&
               width == other.width &&
               height == other.height &&
               imageCount == other.imageCount &&
               performR2C == other.performR2C;
    }
};

struct VkFFTPlanKeyHasher {
    std::size_t operator()(const VkFFTPlanKey& key) const noexcept {
        auto h = [](std::size_t seed, std::size_t v) noexcept {
            return seed * 2654435761u ^ v;
        };
        std::size_t hash = reinterpret_cast<std::uintptr_t>(key.device);
        hash = h(hash, reinterpret_cast<std::uintptr_t>(key.context));
        hash = h(hash, static_cast<std::size_t>(key.width));
        hash = h(hash, static_cast<std::size_t>(key.height));
        hash = h(hash, static_cast<std::size_t>(key.imageCount));
        hash = h(hash, static_cast<std::size_t>(key.performR2C));
        return hash;
    }
};

std::mutex gVkFFTPlanMutex;
// Pool per key: grows when concurrent renders need the same geometry simultaneously.
std::unordered_map<VkFFTPlanKey,
                   std::vector<std::shared_ptr<CachedVkFFTPlan>>,
                   VkFFTPlanKeyHasher> gVkFFTPlans;
std::size_t gVkFFTPlanTotalBytes = 0;
constexpr std::size_t kVkFFTPlanBudgetBytes = 12ull * 1024ull * 1024ull * 1024ull;

std::string vkfftResultText(VkFFTResult result) {
    return std::string(getVkFFTErrorString(result));
}

std::string clErrorText(cl_int err) {
    switch (err) {
        case CL_SUCCESS:                          return "CL_SUCCESS";
        case CL_INVALID_COMMAND_QUEUE:            return "CL_INVALID_COMMAND_QUEUE";
        case CL_INVALID_CONTEXT:                  return "CL_INVALID_CONTEXT";
        case CL_INVALID_MEM_OBJECT:               return "CL_INVALID_MEM_OBJECT";
        case CL_INVALID_VALUE:                    return "CL_INVALID_VALUE";
        case CL_OUT_OF_RESOURCES:                 return "CL_OUT_OF_RESOURCES";
        case CL_OUT_OF_HOST_MEMORY:               return "CL_OUT_OF_HOST_MEMORY";
        case CL_MEM_OBJECT_ALLOCATION_FAILURE:    return "CL_MEM_OBJECT_ALLOCATION_FAILURE";
        default: {
            char buf[32];
            std::snprintf(buf, sizeof(buf), "CL_ERROR_%d", static_cast<int>(err));
            return buf;
        }
    }
}


// ---------------------------------------------------------------------------
// Compiled-plan disk cache (mirrors the CUDA VkFFT disk cache). VkFFT's
// saveApplicationToString/loadApplicationFromString API works for OpenCL and
// stores the compiled kernel binaries; loading avoids the multi-hundred-ms
// compiler step for new FFT geometries.
// ---------------------------------------------------------------------------

bool vkfftDiskCacheEnabled() {
    const char* value = std::getenv("LENSDIFF_VKFFT_DISK_CACHE");
    if (value == nullptr || *value == '\0') {
        return true;
    }
    const std::string text(value);
    return text != "0" && text != "false" && text != "FALSE" && text != "off" && text != "OFF";
}

std::string clDeviceInfoString(cl_device_id device, cl_device_info param) {
    std::size_t size = 0;
    if (clGetDeviceInfo(device, param, 0, nullptr, &size) != CL_SUCCESS || size == 0) {
        return std::string();
    }
    std::string value(size, '\0');
    if (clGetDeviceInfo(device, param, size, &value[0], nullptr) != CL_SUCCESS) {
        return std::string();
    }
    while (!value.empty() && value.back() == '\0') {
        value.pop_back();
    }
    return value;
}

std::string vkfftDiskCachePath(cl_device_id device,
                               int width,
                               int height,
                               int imageCount,
                               int performR2C) {
    if (!vkfftDiskCacheEnabled()) {
        return std::string();
    }
    std::filesystem::path directory;
#ifdef _WIN32
    const char* base = std::getenv("LOCALAPPDATA");
    if (base == nullptr || *base == '\0') {
        base = std::getenv("APPDATA");
    }
    if (base == nullptr || *base == '\0') {
        return std::string();
    }
    directory = std::filesystem::path(base) / "LensDiff" / "VkFFTCache";
#else
    const char* home = std::getenv("HOME");
    if (home == nullptr || *home == '\0') {
        return std::string();
    }
    directory = std::filesystem::path(home) / ".cache" / "LensDiff" / "VkFFTCache";
#endif
    std::error_code ec;
    std::filesystem::create_directories(directory, ec);
    if (ec) {
        return std::string();
    }
    std::ostringstream key;
    key << "lensdiff-opencl-vkfft-1|"
        << clDeviceInfoString(device, CL_DEVICE_NAME) << "|"
        << clDeviceInfoString(device, CL_DEVICE_VENDOR) << "|"
        << clDeviceInfoString(device, CL_DEVICE_VERSION) << "|"
        << clDeviceInfoString(device, CL_DRIVER_VERSION) << "|"
        << width << "x" << height << "|batch=" << imageCount
        << "|r2c=" << performR2C;
    if (imageCount == 1) {
        key << "|offset-launch=1";
    }
    const std::string keyText = key.str();
    std::uint64_t hash = 1469598103934665603ull;
    for (unsigned char c : keyText) {
        hash ^= static_cast<std::uint64_t>(c);
        hash *= 1099511628211ull;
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
    static std::atomic<unsigned> tempCounter {0};
    const std::string tempPath =
        path + ".tmp" + std::to_string(tempCounter.fetch_add(1, std::memory_order_relaxed));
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

// ---------------------------------------------------------------------------
// Plan creation: runs outside the pool mutex because initializeVkFFT ~100 ms.
// ---------------------------------------------------------------------------

std::shared_ptr<CachedVkFFTPlan> makePlan(cl_device_id device,
                                          cl_context context,
                                          int width,
                                          int height,
                                          int imageCount,
                                          int performR2C,
                                          std::string* error) {
    // R2C plans store only the half-width complex spectrum; C2C plans need
    // the full complex grid. The placeholder is only needed during init.
    const std::size_t rowSamples = performR2C != 0
        ? static_cast<std::size_t>(width / 2 + 1)
        : static_cast<std::size_t>(width);
    const std::size_t bufferBytes =
        rowSamples *
        static_cast<std::size_t>(height) *
        static_cast<std::size_t>(imageCount) *
        sizeof(float) * 2u;

    auto plan = std::make_shared<CachedVkFFTPlan>();

    // Retain context so the plan destructor can safely release it.
    clRetainContext(context);
    plan->context = context;

    cl_int clErr = CL_SUCCESS;
    plan->configBuffer = clCreateBuffer(context,
                                        CL_MEM_READ_WRITE,
                                        bufferBytes,
                                        nullptr,
                                        &clErr);
    if (clErr != CL_SUCCESS || plan->configBuffer == nullptr) {
        if (error != nullptr) {
            *error = "opencl-vkfft-placeholder-buffer-allocation-failed:" + clErrorText(clErr);
        }
        return nullptr;
    }
    plan->configBufferBytes = static_cast<pfUINT>(bufferBytes);

    VkFFTConfiguration configuration {};
    configuration.FFTdim = 2;
    configuration.size[0] = static_cast<pfUINT>(width);
    configuration.size[1] = static_cast<pfUINT>(height);
    configuration.numberBatches = static_cast<pfUINT>(imageCount);
    configuration.normalize = 0;
    configuration.device = &device;
    configuration.context = &context;
    configuration.buffer = &plan->configBuffer;
    configuration.bufferSize = &plan->configBufferBytes;
    configuration.useLUT = 1;
    configuration.performR2C = performR2C != 0 ? 1 : 0;
    configuration.makeForwardPlanOnly = 0;
    configuration.makeInversePlanOnly = 0;
    // Batch=1 plans are also used for per-slice execution, where the slice
    // base is selected via VkFFTLaunchParams::bufferOffset.
    configuration.specifyOffsetsAtLaunch = imageCount == 1 ? 1 : 0;

    const std::string diskCachePath =
        vkfftDiskCachePath(device, width, height, imageCount, performR2C);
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

    VkFFTResult result = initializeVkFFT(&plan->app, configuration);
    if (result != VKFFT_SUCCESS && triedLoad) {
        deleteVkFFT(&plan->app);
        plan->app = {};
        configuration.loadApplicationFromString = 0;
        configuration.loadApplicationString = nullptr;
        configuration.saveApplicationToString = diskCachePath.empty() ? 0 : 1;
        triedLoad = false;
        result = initializeVkFFT(&plan->app, configuration);
    }
    if (result != VKFFT_SUCCESS) {
        if (error != nullptr) {
            *error = "opencl-vkfft-init-failed:" + vkfftResultText(result);
        }
        return nullptr;
    }
    if (!triedLoad && !diskCachePath.empty() &&
        plan->app.saveApplicationString != nullptr &&
        plan->app.applicationStringSize > 16U) {
        writeVkFFTBinary(diskCachePath,
                         plan->app.saveApplicationString,
                         static_cast<std::size_t>(plan->app.applicationStringSize));
    }
    plan->planBytes = bufferBytes;
    // Every append supplies its own spectrum buffer, so the init-only
    // placeholder (up to hundreds of MiB for batched field plans) can be
    // returned to the driver immediately.
    clReleaseMemObject(plan->configBuffer);
    plan->configBuffer = nullptr;
    return plan;
}

// ---------------------------------------------------------------------------
// Pool acquisition: returns with plan->guard already acquired.
// ---------------------------------------------------------------------------

bool acquirePlan(cl_command_queue commandQueue,
                 int width,
                 int height,
                 int imageCount,
                 int performR2C,
                 std::shared_ptr<CachedVkFFTPlan>* outPlan,
                 std::string* error) {
    if (commandQueue == nullptr || outPlan == nullptr || width <= 0 || height <= 0 || imageCount <= 0) {
        if (error != nullptr) {
            *error = "opencl-vkfft-invalid-init";
        }
        return false;
    }

    cl_device_id device = nullptr;
    cl_context context = nullptr;
    cl_int clErr = clGetCommandQueueInfo(commandQueue,
                                         CL_QUEUE_DEVICE,
                                         sizeof(device),
                                         &device,
                                         nullptr);
    if (clErr != CL_SUCCESS || device == nullptr) {
        if (error != nullptr) {
            *error = "opencl-vkfft-get-device-failed:" + clErrorText(clErr);
        }
        return false;
    }
    clErr = clGetCommandQueueInfo(commandQueue,
                                   CL_QUEUE_CONTEXT,
                                   sizeof(context),
                                   &context,
                                   nullptr);
    if (clErr != CL_SUCCESS || context == nullptr) {
        if (error != nullptr) {
            *error = "opencl-vkfft-get-context-failed:" + clErrorText(clErr);
        }
        return false;
    }

    const VkFFTPlanKey key { device, context, width, height, imageCount, performR2C };

    // Scan the pool for a free entry using a non-blocking tryAcquire.
    {
        std::lock_guard<std::mutex> lock(gVkFFTPlanMutex);
        auto it = gVkFFTPlans.find(key);
        if (it != gVkFFTPlans.end()) {
            for (const auto& candidate : it->second) {
                if (candidate->guard.tryAcquire()) {
                    *outPlan = candidate;
                    return true;
                }
            }
        }
    }

    // Every existing plan for this geometry is in flight. Build a new one.
    // makePlan runs outside the mutex to avoid stalling other threads during init.
    std::shared_ptr<CachedVkFFTPlan> plan = makePlan(device, context, width, height, imageCount, performR2C, error);
    if (!plan) {
        return false;
    }

    // Acquire before publishing so no other thread can claim this plan between
    // insertion and our return. tryAcquire always succeeds here because no
    // other thread knows about the plan yet.
    const bool acquired = plan->guard.tryAcquire();
    (void)acquired; // always true for a brand-new plan

    {
        std::lock_guard<std::mutex> lock(gVkFFTPlanMutex);
        gVkFFTPlans[key].push_back(plan);
        gVkFFTPlanTotalBytes += plan->planBytes;
        while (gVkFFTPlanTotalBytes > kVkFFTPlanBudgetBytes) {
            bool removed = false;
            for (auto mapIt = gVkFFTPlans.begin(); mapIt != gVkFFTPlans.end() && !removed;) {
                auto& entries = mapIt->second;
                for (auto entryIt = entries.begin(); entryIt != entries.end(); ++entryIt) {
                    if (entryIt->get() == plan.get()) {
                        continue;
                    }
                    auto& candidate = *entryIt;
                    if (candidate->guard.tryAcquire()) {
                        candidate->guard.release();
                        gVkFFTPlanTotalBytes -= candidate->planBytes;
                        entries.erase(entryIt);
                        removed = true;
                        break;
                    }
                }
                if (entries.empty()) {
                    mapIt = gVkFFTPlans.erase(mapIt);
                } else if (!removed) {
                    ++mapIt;
                }
            }
            if (!removed) {
                break;
            }
        }
    }
    *outPlan = plan;
    return true;
}

bool finishPlanEncode(cl_command_queue commandQueue,
                      std::shared_ptr<CachedVkFFTPlan> plan,
                      std::string* error) {
    cl_command_queue_properties queueProperties = 0;
    const cl_int propsErr = clGetCommandQueueInfo(commandQueue,
                                                  CL_QUEUE_PROPERTIES,
                                                  sizeof(queueProperties),
                                                  &queueProperties,
                                                  nullptr);
    if (propsErr == CL_SUCCESS && (queueProperties & CL_QUEUE_OUT_OF_ORDER_EXEC_MODE_ENABLE) == 0) {
        cl_event marker = nullptr;
        const cl_int markerErr = clEnqueueMarkerWithWaitList(commandQueue, 0, nullptr, &marker);
        if (markerErr != CL_SUCCESS || marker == nullptr) {
            plan->guard.release();
            if (error != nullptr) {
                *error = "opencl-vkfft-marker-failed:" + clErrorText(markerErr);
            }
            return false;
        }
        auto* callbackState = new (std::nothrow) PlanCallbackState { plan };
        if (callbackState == nullptr) {
            clReleaseEvent(marker);
            const cl_int finishErr = clFinish(commandQueue);
            plan->guard.release();
            if (finishErr != CL_SUCCESS) {
                if (error != nullptr) {
                    *error = "opencl-vkfft-finish-after-callback-alloc-failed:" + clErrorText(finishErr);
                }
                return false;
            }
            if (error != nullptr) {
                *error = "opencl-vkfft-callback-state-allocation-failed";
            }
            return false;
        }
        const cl_int callbackErr = clSetEventCallback(marker, CL_COMPLETE, releasePlanAfterEvent, callbackState);
        clReleaseEvent(marker);
        if (callbackErr != CL_SUCCESS) {
            delete callbackState;
            const cl_int finishErr = clFinish(commandQueue);
            plan->guard.release();
            if (finishErr != CL_SUCCESS) {
                if (error != nullptr) {
                    *error = "opencl-vkfft-finish-after-callback-failed:" + clErrorText(finishErr);
                }
                return false;
            }
            if (error != nullptr) {
                *error = "opencl-vkfft-callback-failed:" + clErrorText(callbackErr);
            }
            return false;
        }
        return true;
    }

    const cl_int finishErr = clFinish(commandQueue);
    plan->guard.release();
    if (finishErr != CL_SUCCESS) {
        if (error != nullptr) {
            *error = "opencl-vkfft-finish-failed:" + clErrorText(finishErr);
        }
        return false;
    }
    return true;
}

} // namespace

// ---------------------------------------------------------------------------
// Public entry point
// ---------------------------------------------------------------------------

struct LensDiffOpenCLVkFFTLease {
    std::shared_ptr<CachedVkFFTPlan> plan;
    int width = 0;
    int height = 0;
    int imageCount = 0;
    bool performR2C = false;
};

LensDiffOpenCLVkFFTLease* lensDiffOpenCLVkFFTAcquireLease(cl_command_queue commandQueue,
                                                          int width,
                                                          int height,
                                                          int imageCount,
                                                          bool performR2C,
                                                          std::string* error) {
    std::shared_ptr<CachedVkFFTPlan> plan;
    if (!acquirePlan(commandQueue, width, height, imageCount, performR2C ? 1 : 0, &plan, error)) {
        return nullptr;
    }
    auto* lease = new (std::nothrow) LensDiffOpenCLVkFFTLease();
    if (lease == nullptr) {
        plan->guard.release();
        if (error != nullptr) {
            *error = "opencl-vkfft-lease-alloc-failed";
        }
        return nullptr;
    }
    lease->plan = std::move(plan);
    lease->width = width;
    lease->height = height;
    lease->imageCount = imageCount;
    lease->performR2C = performR2C;
    return lease;
}

bool lensDiffOpenCLVkFFTEncodeLease(LensDiffOpenCLVkFFTLease* lease,
                                    cl_command_queue commandQueue,
                                    cl_mem buffer,
                                    int sliceCount,
                                    std::size_t sliceStrideBytes,
                                    bool inverse,
                                    bool perSlice,
                                    std::string* error) {
    if (lease == nullptr || lease->plan == nullptr || commandQueue == nullptr ||
        buffer == nullptr || sliceCount <= 0) {
        if (error != nullptr) {
            *error = "opencl-vkfft-invalid-lease-execute";
        }
        return false;
    }
    const int direction = inverse ? 1 : -1;
    cl_mem launchBuffer = buffer;
    if (perSlice) {
        for (int slice = 0; slice < sliceCount; ++slice) {
            VkFFTLaunchParams launchParams {};
            launchParams.commandQueue = &commandQueue;
            launchParams.buffer = &launchBuffer;
            launchParams.bufferOffset =
                static_cast<pfUINT>(static_cast<std::uint64_t>(slice) *
                                    static_cast<std::uint64_t>(sliceStrideBytes));
            const VkFFTResult result = VkFFTAppend(&lease->plan->app, direction, &launchParams);
            if (result != VKFFT_SUCCESS) {
                if (error != nullptr) {
                    *error = "opencl-vkfft-append-failed:" + vkfftResultText(result);
                }
                return false;
            }
        }
        return true;
    }
    if (sliceCount != lease->imageCount) {
        if (error != nullptr) {
            *error = "opencl-vkfft-lease-slice-count-mismatch";
        }
        return false;
    }
    VkFFTLaunchParams launchParams {};
    launchParams.commandQueue = &commandQueue;
    launchParams.buffer = &launchBuffer;
    const VkFFTResult result = VkFFTAppend(&lease->plan->app, direction, &launchParams);
    if (result != VKFFT_SUCCESS) {
        if (error != nullptr) {
            *error = "opencl-vkfft-append-failed:" + vkfftResultText(result);
        }
        return false;
    }
    return true;
}

bool lensDiffOpenCLVkFFTReleaseLease(LensDiffOpenCLVkFFTLease* lease,
                                     cl_command_queue commandQueue,
                                     std::string* error) {
    if (lease == nullptr) {
        return true;
    }
    const bool ok = finishPlanEncode(commandQueue, std::move(lease->plan), error);
    delete lease;
    return ok;
}

bool lensDiffOpenCLVkFFTEncodeRect(cl_command_queue commandQueue,
                                   cl_mem spectrum,
                                   int width,
                                   int height,
                                   int imageCount,
                                   bool inverse,
                                   bool performR2C,
                                   std::string* error) {
    if (commandQueue == nullptr || spectrum == nullptr || width <= 0 || height <= 0 || imageCount <= 0) {
        if (error != nullptr) {
            *error = "opencl-vkfft-invalid-execute";
        }
        return false;
    }

    // acquirePlan returns with plan->guard already acquired.
    std::shared_ptr<CachedVkFFTPlan> plan;
    if (!acquirePlan(commandQueue, width, height, imageCount, performR2C ? 1 : 0, &plan, error)) {
        return false;
    }

    VkFFTLaunchParams launchParams {};
    launchParams.commandQueue = &commandQueue;
    launchParams.buffer = &spectrum;

    // plan->guard is already held; no additional acquire needed.
    const int direction = inverse ? 1 : -1;
    const VkFFTResult result = VkFFTAppend(&plan->app, direction, &launchParams);
    if (result != VKFFT_SUCCESS) {
        plan->guard.release();
        if (error != nullptr) {
            *error = "opencl-vkfft-append-failed:" + vkfftResultText(result);
        }
        return false;
    }

    return finishPlanEncode(commandQueue, plan, error);
}

bool lensDiffOpenCLVkFFTEncodeRectPerSlice(cl_command_queue commandQueue,
                                           cl_mem spectrum,
                                           int width,
                                           int height,
                                           int sliceCount,
                                           std::size_t sliceStrideBytes,
                                           bool inverse,
                                           bool performR2C,
                                           std::string* error) {
    if (commandQueue == nullptr || spectrum == nullptr || width <= 0 || height <= 0 ||
        sliceCount <= 0 || sliceStrideBytes == 0) {
        if (error != nullptr) {
            *error = "opencl-vkfft-invalid-execute";
        }
        return false;
    }
    if (sliceCount > 1) {
        const std::uint64_t maxOffset =
            static_cast<std::uint64_t>(sliceCount - 1) * static_cast<std::uint64_t>(sliceStrideBytes);
        if (maxOffset > static_cast<std::uint64_t>(std::numeric_limits<pfUINT>::max())) {
            if (error != nullptr) {
                *error = "opencl-vkfft-slice-offset-overflow";
            }
            return false;
        }
    }

    std::shared_ptr<CachedVkFFTPlan> plan;
    if (!acquirePlan(commandQueue, width, height, 1, performR2C ? 1 : 0, &plan, error)) {
        return false;
    }

    cl_mem launchBuffer = spectrum;
    const int direction = inverse ? 1 : -1;
    for (int slice = 0; slice < sliceCount; ++slice) {
        VkFFTLaunchParams launchParams {};
        launchParams.commandQueue = &commandQueue;
        launchParams.buffer = &launchBuffer;
        launchParams.bufferOffset =
            static_cast<pfUINT>(static_cast<std::uint64_t>(slice) *
                                static_cast<std::uint64_t>(sliceStrideBytes));
        const VkFFTResult result = VkFFTAppend(&plan->app, direction, &launchParams);
        if (result != VKFFT_SUCCESS) {
            if (error != nullptr) {
                *error = "opencl-vkfft-append-failed:" + vkfftResultText(result);
            }
            // Earlier slices may still be executing on the GPU; wait before
            // returning this plan to the shared pool.
            clFinish(commandQueue);
            plan->guard.release();
            return false;
        }
    }
    return finishPlanEncode(commandQueue, plan, error);
}

bool lensDiffOpenCLVkFFTEncodeSquare(cl_command_queue commandQueue,
                                     cl_mem spectrum,
                                     int size,
                                     int imageCount,
                                     bool inverse,
                                     std::string* error) {
    return lensDiffOpenCLVkFFTEncodeRect(commandQueue, spectrum, size, size, imageCount, inverse, false, error);
}
