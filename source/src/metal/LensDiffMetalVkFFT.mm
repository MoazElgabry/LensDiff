#if defined(__APPLE__)

#include "LensDiffMetalVkFFT.h"
#include "../core/LensDiffDiagnostics.h"

#ifndef VKFFT_BACKEND
#define VKFFT_BACKEND 5
#endif

#include "../../external/VkFFT/vkFFT/vkFFT.h"

#include <dispatch/dispatch.h>

#include <chrono>
#include <cstdio>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

struct VkFFTPlanKey {
    std::uintptr_t device = 0;
    std::uintptr_t queue = 0;
    int width = 0;
    int height = 0;
    int imageCount = 0;
    int performR2C = 0;

    bool operator==(const VkFFTPlanKey& other) const {
        return device == other.device &&
               queue == other.queue &&
               width == other.width &&
               height == other.height &&
               imageCount == other.imageCount &&
               performR2C == other.performR2C;
    }
};

struct VkFFTPlanKeyHasher {
    std::size_t operator()(const VkFFTPlanKey& key) const noexcept {
        std::size_t hash = key.device;
        hash = hash * 2654435761u + key.queue;
        hash = hash * 2654435761u + static_cast<std::size_t>(key.width);
        hash = hash * 2246822519u + static_cast<std::size_t>(key.height);
        hash = hash * 668265263u + static_cast<std::size_t>(key.performR2C);
        hash = hash * 2246822519u + static_cast<std::size_t>(key.imageCount);
        return hash;
    }
};

struct CachedVkFFTPlan {
    VkFFTApplication app {};
    MTL::Buffer* configBuffer = nullptr;
    pfUINT configBufferSize = 0;
    std::size_t planBytes = 0;
    // Guards one GPU use at a time. acquirePlan takes this before returning;
    // the caller releases it in the GPU completion handler. The pool grows on
    // demand so concurrent renders with the same geometry each get their own
    // entry and never have to wait on each other.
    dispatch_semaphore_t gpuSemaphore = dispatch_semaphore_create(1);

    ~CachedVkFFTPlan() {
        std::fprintf(stderr, "[vkfft-plan-dtor] enter plan=%p\n", static_cast<void*>(this));
        std::fflush(stderr);
        deleteVkFFT(&app);
        std::fprintf(stderr, "[vkfft-plan-dtor] deleteVkFFT done\n");
        std::fflush(stderr);
        if (configBuffer != nullptr) {
            configBuffer->release();
            configBuffer = nullptr;
        }
        std::fprintf(stderr, "[vkfft-plan-dtor] exit\n");
        std::fflush(stderr);
    }
};

std::mutex gVkFFTPlanMutex;
// Pool per key: grows when concurrent renders need the same geometry simultaneously.
std::unordered_map<VkFFTPlanKey,
                   std::vector<std::shared_ptr<CachedVkFFTPlan>>,
                   VkFFTPlanKeyHasher> gVkFFTPlans;
std::size_t gVkFFTPlanTotalBytes = 0;
constexpr std::size_t kVkFFTPlanBudgetBytes = 3ull * 1024ull * 1024ull * 1024ull;

// Tracks plans acquired by an uncommitted command buffer so abandoning it
// (without commit) releases the semaphore slots instead of leaking them.
struct PendingMetalCommandBufferPlans {
    std::mutex mutex;
    std::vector<std::shared_ptr<CachedVkFFTPlan>> plans;
    bool finished = false;
};

std::mutex gPendingMetalCommandBuffersMutex;
std::unordered_map<std::uintptr_t, std::shared_ptr<PendingMetalCommandBufferPlans>>
    gPendingMetalCommandBuffers;

void releasePendingMetalPlans(const std::shared_ptr<PendingMetalCommandBufferPlans>& state) {
    if (!state) {
        return;
    }
    std::lock_guard<std::mutex> lock(state->mutex);
    if (state->finished) {
        return;
    }
    state->finished = true;
    for (const auto& plan : state->plans) {
        if (plan) {
            dispatch_semaphore_signal(plan->gpuSemaphore);
        }
    }
    state->plans.clear();
}

void registerPendingMetalPlan(id<MTLCommandBuffer> objcBuffer,
                              MTL::CommandBuffer* cppBuffer,
                              const std::shared_ptr<CachedVkFFTPlan>& plan) {
    if (objcBuffer == nil || cppBuffer == nullptr || !plan) {
        if (plan) {
            dispatch_semaphore_signal(plan->gpuSemaphore);
        }
        return;
    }
    const std::uintptr_t key =
        reinterpret_cast<std::uintptr_t>((__bridge void*)objcBuffer);
    std::shared_ptr<PendingMetalCommandBufferPlans> state;
    bool addHandler = false;
    {
        std::lock_guard<std::mutex> lock(gPendingMetalCommandBuffersMutex);
        auto it = gPendingMetalCommandBuffers.find(key);
        if (it == gPendingMetalCommandBuffers.end()) {
            state = std::make_shared<PendingMetalCommandBufferPlans>();
            gPendingMetalCommandBuffers.emplace(key, state);
            addHandler = true;
        } else {
            state = it->second;
        }
    }
    {
        std::lock_guard<std::mutex> lock(state->mutex);
        if (state->finished) {
            dispatch_semaphore_signal(plan->gpuSemaphore);
            return;
        }
        state->plans.push_back(plan);
    }
    if (addHandler) {
        cppBuffer->addCompletedHandler(^(MTL::CommandBuffer*) {
            std::shared_ptr<PendingMetalCommandBufferPlans> completed;
            {
                std::lock_guard<std::mutex> lock(gPendingMetalCommandBuffersMutex);
                auto it = gPendingMetalCommandBuffers.find(key);
                if (it != gPendingMetalCommandBuffers.end()) {
                    completed = it->second;
                    gPendingMetalCommandBuffers.erase(it);
                }
            }
            releasePendingMetalPlans(completed);
        });
    }
}

std::string vkfftResultText(VkFFTResult result) {
    return std::string(getVkFFTErrorString(result));
}

// Creates and initializes a new VkFFT plan. Called outside the global mutex
// because initializeVkFFT can take ~100 ms and must not stall other threads.
std::shared_ptr<CachedVkFFTPlan> makePlan(MTL::Device* deviceCpp,
                                          MTL::CommandQueue* queueCpp,
                                          int width,
                                          int height,
                                          int imageCount,
                                          int performR2C,
                                          std::string* error) {
    // R2C plans store only the half-width complex spectrum; C2C plans need
    // the full complex grid. The placeholder is only needed during init.
    const NSUInteger rowSamples = performR2C != 0
        ? static_cast<NSUInteger>(width / 2 + 1)
        : static_cast<NSUInteger>(width);
    const NSUInteger bufferBytes = rowSamples *
                                   static_cast<NSUInteger>(height) *
                                   static_cast<NSUInteger>(imageCount) *
                                   sizeof(float) * 2u;

    std::shared_ptr<CachedVkFFTPlan> plan = std::make_shared<CachedVkFFTPlan>();
    plan->configBuffer = deviceCpp->newBuffer(bufferBytes, MTL::ResourceStorageModeShared);
    if (plan->configBuffer == nullptr) {
        if (error != nullptr) {
            *error = "metal-vkfft-placeholder-buffer-allocation-failed";
        }
        return nullptr;
    }
    plan->configBufferSize = static_cast<pfUINT>(bufferBytes);

    VkFFTConfiguration configuration {};
    configuration.FFTdim = 2;
    configuration.size[0] = static_cast<pfUINT>(width);
    configuration.size[1] = static_cast<pfUINT>(height);
    configuration.numberBatches = static_cast<pfUINT>(imageCount);
    configuration.normalize = 0;
    configuration.device = deviceCpp;
    configuration.queue = queueCpp;
    configuration.buffer = &plan->configBuffer;
    configuration.bufferSize = &plan->configBufferSize;
    configuration.useLUT = 1;
    configuration.performR2C = performR2C != 0 ? 1 : 0;
    configuration.makeForwardPlanOnly = 0;
    configuration.makeInversePlanOnly = 0;
    // Batch=1 plans are also used for per-slice execution, where the slice
    // base is selected via VkFFTLaunchParams::bufferOffset.
    configuration.specifyOffsetsAtLaunch = imageCount == 1 ? 1 : 0;

    std::ostringstream planNote;
    planNote << "width=" << width
             << ",height=" << height
             << ",images=" << imageCount
             << ",r2c=" << (performR2C != 0 ? 1 : 0)
             << ",planBytes=" << bufferBytes;
    const auto initStart = std::chrono::steady_clock::now();
    const VkFFTResult result = initializeVkFFT(&plan->app, configuration);
    const double initMs = std::chrono::duration_cast<std::chrono::duration<double, std::milli>>(
                              std::chrono::steady_clock::now() - initStart)
                              .count();
    LogLensDiffTimingStage("metal-vkfft-plan-init", initMs, planNote.str());
    if (result != VKFFT_SUCCESS) {
        LogLensDiffDiagnosticEvent("metal-vkfft-plan-init-failed",
                                   planNote.str() + ",result=" + vkfftResultText(result));
        if (error != nullptr) {
            *error = "metal-vkfft-init-failed:" + vkfftResultText(result);
        }
        return nullptr;
    }
    LogLensDiffDiagnosticEvent("metal-vkfft-plan-created", planNote.str());
    plan->planBytes = static_cast<std::size_t>(bufferBytes);
    // Every encode supplies its own spectrum buffer, so the init-only
    // placeholder (up to hundreds of MiB for batched field plans) can be
    // released immediately.
    plan->configBuffer->release();
    plan->configBuffer = nullptr;
    return plan;
}

// Returns a plan for the given geometry with gpuSemaphore already acquired.
// Scans the pool for a free entry first; if all entries are in flight, creates
// a new one so the caller never blocks waiting for a concurrent render to finish.
bool acquirePlan(id<MTLCommandBuffer> commandBuffer,
                 int width,
                 int height,
                 int imageCount,
                 int performR2C,
                 std::shared_ptr<CachedVkFFTPlan>* outPlan,
                 std::string* error) {
    if (commandBuffer == nil || outPlan == nullptr || width <= 0 || height <= 0 || imageCount <= 0) {
        if (error != nullptr) {
            *error = "metal-vkfft-invalid-init";
        }
        return false;
    }

    MTL::CommandBuffer* commandBufferCpp = (__bridge MTL::CommandBuffer*)commandBuffer;
    MTL::CommandQueue* queueCpp = commandBufferCpp != nullptr ? commandBufferCpp->commandQueue() : nullptr;
    MTL::Device* deviceCpp = commandBufferCpp != nullptr ? commandBufferCpp->device() : nullptr;
    if (queueCpp == nullptr || deviceCpp == nullptr) {
        if (error != nullptr) {
            *error = "metal-vkfft-missing-device-or-queue";
        }
        return false;
    }

    const VkFFTPlanKey key {
        reinterpret_cast<std::uintptr_t>(deviceCpp),
        reinterpret_cast<std::uintptr_t>(queueCpp),
        width,
        height,
        imageCount,
        performR2C
    };

    // Scan the pool for a free entry using a non-blocking semaphore try.
    // The pool mutex protects the vector; the semaphore itself atomically
    // prevents double-acquisition between threads.
    {
        std::lock_guard<std::mutex> lock(gVkFFTPlanMutex);
        auto it = gVkFFTPlans.find(key);
        if (it != gVkFFTPlans.end()) {
            for (const auto& candidate : it->second) {
                if (dispatch_semaphore_wait(candidate->gpuSemaphore, DISPATCH_TIME_NOW) == 0) {
                    *outPlan = candidate;
                    return true;
                }
            }
        }
    }

    // Every existing plan for this geometry is in flight. Build a new one.
    // makePlan runs outside the mutex to avoid stalling other threads during init.
    std::shared_ptr<CachedVkFFTPlan> plan = makePlan(deviceCpp, queueCpp, width, height, imageCount, performR2C, error);
    if (!plan) {
        return false;
    }

    // Acquire the semaphore before publishing so no other thread can claim
    // this plan between insertion and our return. Succeeds immediately because
    // the semaphore is initialized to 1 and no other thread knows about the
    // plan yet.
    dispatch_semaphore_wait(plan->gpuSemaphore, DISPATCH_TIME_FOREVER);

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
                    if (dispatch_semaphore_wait(candidate->gpuSemaphore, DISPATCH_TIME_NOW) == 0) {
                        dispatch_semaphore_signal(candidate->gpuSemaphore);
                        gVkFFTPlanTotalBytes -= candidate->planBytes;
                        LogLensDiffDiagnosticEvent(
                            "metal-vkfft-plan-evicted",
                            "planBytes=" + std::to_string(candidate->planBytes) +
                                ",totalBytes=" + std::to_string(gVkFFTPlanTotalBytes));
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

}  // namespace

void lensDiffMetalVkFFTClearUnusedPlans() {
    std::vector<std::shared_ptr<CachedVkFFTPlan>> retired;
    {
        std::lock_guard<std::mutex> lock(gVkFFTPlanMutex);
        for (auto mapIt = gVkFFTPlans.begin(); mapIt != gVkFFTPlans.end();) {
            auto& entries = mapIt->second;
            for (auto entryIt = entries.begin(); entryIt != entries.end();) {
                auto& candidate = *entryIt;
                if (candidate &&
                    dispatch_semaphore_wait(candidate->gpuSemaphore, DISPATCH_TIME_NOW) == 0) {
                    dispatch_semaphore_signal(candidate->gpuSemaphore);
                    gVkFFTPlanTotalBytes -= candidate->planBytes;
                    retired.push_back(candidate);
                    entryIt = entries.erase(entryIt);
                } else {
                    ++entryIt;
                }
            }
            if (entries.empty()) {
                mapIt = gVkFFTPlans.erase(mapIt);
            } else {
                ++mapIt;
            }
        }
    }
    // Retired plans release their VkFFT/Metal resources here, outside the lock.
    retired.clear();
}

void lensDiffMetalVkFFTShutdown() {
    std::fprintf(stderr, "[vkfft-shutdown] begin pending=%zu plans=%zu\n",
                 gPendingMetalCommandBuffers.size(), gVkFFTPlans.size());
    std::fflush(stderr);
    std::vector<std::shared_ptr<PendingMetalCommandBufferPlans>> pending;
    {
        std::lock_guard<std::mutex> lock(gPendingMetalCommandBuffersMutex);
        pending.reserve(gPendingMetalCommandBuffers.size());
        for (auto& entry : gPendingMetalCommandBuffers) {
            pending.push_back(entry.second);
        }
        gPendingMetalCommandBuffers.clear();
    }
    for (const auto& state : pending) {
        releasePendingMetalPlans(state);
    }
    std::unordered_map<VkFFTPlanKey,
                       std::vector<std::shared_ptr<CachedVkFFTPlan>>,
                       VkFFTPlanKeyHasher> retired;
    {
        std::lock_guard<std::mutex> lock(gVkFFTPlanMutex);
        retired.swap(gVkFFTPlans);
        gVkFFTPlanTotalBytes = 0;
    }
    std::fprintf(stderr, "[vkfft-shutdown] releasing plans=%zu\n", retired.size());
    std::fflush(stderr);
    retired.clear();
    std::fprintf(stderr, "[vkfft-shutdown] done\n");
    std::fflush(stderr);
}

void lensDiffMetalVkFFTAbandonCommandBuffer(id<MTLCommandBuffer> commandBuffer) {
    if (commandBuffer == nil) {
        return;
    }
    const std::uintptr_t key =
        reinterpret_cast<std::uintptr_t>((__bridge void*)commandBuffer);
    std::shared_ptr<PendingMetalCommandBufferPlans> state;
    {
        std::lock_guard<std::mutex> lock(gPendingMetalCommandBuffersMutex);
        auto it = gPendingMetalCommandBuffers.find(key);
        if (it != gPendingMetalCommandBuffers.end()) {
            state = it->second;
            gPendingMetalCommandBuffers.erase(it);
        }
    }
    if (state) {
        LogLensDiffDiagnosticEvent("metal-vkfft-abandon", "uncommitted-command-buffer");
    }
    releasePendingMetalPlans(state);
}

bool lensDiffMetalVkFFTEncodeRect(id<MTLCommandBuffer> commandBuffer,
                                  id<MTLComputeCommandEncoder> encoder,
                                  id<MTLBuffer> spectrum,
                                  int width,
                                  int height,
                                  int imageCount,
                                  bool inverse,
                                  std::string* error,
                                  int performR2C) {
    if (commandBuffer == nil || encoder == nil || spectrum == nil || width <= 0 || height <= 0 || imageCount <= 0) {
        if (error != nullptr) {
            *error = "metal-vkfft-invalid-execute";
        }
        return false;
    }

    // acquirePlan returns with gpuSemaphore already held.
    std::shared_ptr<CachedVkFFTPlan> plan;
    if (!acquirePlan(commandBuffer, width, height, imageCount, performR2C, &plan, error)) {
        return false;
    }

    MTL::CommandBuffer* commandBufferCpp = (__bridge MTL::CommandBuffer*)commandBuffer;
    MTL::ComputeCommandEncoder* encoderCpp = (__bridge MTL::ComputeCommandEncoder*)encoder;
    MTL::Buffer* spectrumBuffer = (__bridge MTL::Buffer*)spectrum;
    if (commandBufferCpp == nullptr || encoderCpp == nullptr || spectrumBuffer == nullptr) {
        dispatch_semaphore_signal(plan->gpuSemaphore);
        if (error != nullptr) {
            *error = "metal-vkfft-invalid-metal-cpp-bridge";
        }
        return false;
    }

    VkFFTLaunchParams launchParams {};
    launchParams.commandBuffer = commandBufferCpp;
    launchParams.commandEncoder = encoderCpp;
    launchParams.buffer = &spectrumBuffer;

    // gpuSemaphore is already held by acquirePlan — no additional wait here.
    const int direction = inverse ? 1 : -1;
    const VkFFTResult result = VkFFTAppend(&plan->app, direction, &launchParams);
    if (result != VKFFT_SUCCESS) {
        dispatch_semaphore_signal(plan->gpuSemaphore);
        if (error != nullptr) {
            *error = "metal-vkfft-append-failed:" + vkfftResultText(result);
        }
        return false;
    }

    // Release the GPU slot when this command buffer finishes on the GPU, or
    // explicitly when the caller abandons the buffer before committing it.
    registerPendingMetalPlan(commandBuffer, commandBufferCpp, plan);
    return true;
}

bool lensDiffMetalVkFFTEncodeRectPerSlice(id<MTLCommandBuffer> commandBuffer,
                                          id<MTLComputeCommandEncoder> encoder,
                                          id<MTLBuffer> spectrum,
                                          int width,
                                          int height,
                                          int sliceCount,
                                          std::size_t sliceStrideBytes,
                                          bool inverse,
                                          std::string* error,
                                          int performR2C) {
    if (commandBuffer == nil || encoder == nil || spectrum == nil ||
        width <= 0 || height <= 0 || sliceCount <= 0 || sliceStrideBytes == 0) {
        if (error != nullptr) {
            *error = "metal-vkfft-invalid-execute";
        }
        return false;
    }
    if (sliceCount > 1) {
        const std::uint64_t maxOffset =
            static_cast<std::uint64_t>(sliceCount - 1) * static_cast<std::uint64_t>(sliceStrideBytes);
        if (maxOffset > static_cast<std::uint64_t>(std::numeric_limits<pfUINT>::max())) {
            if (error != nullptr) {
                *error = "metal-vkfft-slice-offset-overflow";
            }
            return false;
        }
    }

    // acquirePlan returns with gpuSemaphore already held.
    std::shared_ptr<CachedVkFFTPlan> plan;
    if (!acquirePlan(commandBuffer, width, height, 1, performR2C, &plan, error)) {
        return false;
    }

    MTL::CommandBuffer* commandBufferCpp = (__bridge MTL::CommandBuffer*)commandBuffer;
    MTL::ComputeCommandEncoder* encoderCpp = (__bridge MTL::ComputeCommandEncoder*)encoder;
    MTL::Buffer* spectrumBuffer = (__bridge MTL::Buffer*)spectrum;
    if (commandBufferCpp == nullptr || encoderCpp == nullptr || spectrumBuffer == nullptr) {
        dispatch_semaphore_signal(plan->gpuSemaphore);
        if (error != nullptr) {
            *error = "metal-vkfft-invalid-metal-cpp-bridge";
        }
        return false;
    }

    const int direction = inverse ? 1 : -1;
    for (int slice = 0; slice < sliceCount; ++slice) {
        VkFFTLaunchParams launchParams {};
        launchParams.commandBuffer = commandBufferCpp;
        launchParams.commandEncoder = encoderCpp;
        launchParams.buffer = &spectrumBuffer;
        launchParams.bufferOffset =
            static_cast<pfUINT>(static_cast<std::uint64_t>(slice) *
                                static_cast<std::uint64_t>(sliceStrideBytes));
        const VkFFTResult result = VkFFTAppend(&plan->app, direction, &launchParams);
        if (result != VKFFT_SUCCESS) {
            dispatch_semaphore_signal(plan->gpuSemaphore);
            if (error != nullptr) {
                *error = "metal-vkfft-append-failed:" + vkfftResultText(result);
            }
            return false;
        }
    }

    registerPendingMetalPlan(commandBuffer, commandBufferCpp, plan);
    return true;
}

#endif
