#if defined(__APPLE__)

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "core/LensDiffCpuReference.h"
#include "core/LensDiffDiagnostics.h"
#include "core/LensDiffTypes.h"
#include "metal/LensDiffMetal.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

namespace {

constexpr float kParityReportTolerance = 1.0e-3f;
constexpr float kParityFailTolerance = 5.0e-3f;
constexpr float kRepeatFailTolerance = 1.0e-4f;

struct ParityStats {
    double maxAbs = 0.0;
    double meanAbs = 0.0;
    std::size_t reportOver = 0;
    std::size_t failOver = 0;
    std::size_t nonFinite = 0;
};

std::string envValueOrUnset(const char* name) {
    const char* value = std::getenv(name);
    if (value == nullptr || *value == '\0') {
        return "unset";
    }
    return std::string(value);
}

double elapsedMsSince(const std::chrono::steady_clock::time_point& start) {
    return std::chrono::duration_cast<std::chrono::duration<double, std::milli>>(
               std::chrono::steady_clock::now() - start)
        .count();
}

std::vector<float> makeSyntheticSource(int width, int height) {
    std::vector<float> pixels(static_cast<std::size_t>(width) * static_cast<std::size_t>(height) * 4U, 1.0f);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const float u = width > 1 ? static_cast<float>(x) / static_cast<float>(width - 1) : 0.0f;
            const float v = height > 1 ? static_cast<float>(y) / static_cast<float>(height - 1) : 0.0f;
            const float dx0 = u - 0.32f;
            const float dy0 = v - 0.35f;
            const float dx1 = u - 0.72f;
            const float dy1 = v - 0.68f;
            const float spot0 = std::exp(-(dx0 * dx0 + dy0 * dy0) / 0.0025f);
            const float spot1 = std::exp(-(dx1 * dx1 + dy1 * dy1) / 0.0012f);
            const float bars = (u > 0.58f && u < 0.64f) ? 1.0f : 0.0f;
            const float r = 0.05f + 0.35f * u + 0.65f * spot0 + 0.20f * spot1 + 0.30f * bars;
            const float g = 0.04f + 0.30f * v + 0.45f * spot0 + 0.40f * spot1 + 0.20f * bars;
            const float b = 0.04f + 0.25f * (1.0f - u) + 0.25f * spot0 + 0.55f * spot1 + 0.15f * bars;
            const std::size_t index = (static_cast<std::size_t>(y) * static_cast<std::size_t>(width) +
                                       static_cast<std::size_t>(x)) *
                                      4U;
            pixels[index + 0U] = std::max(0.0f, r);
            pixels[index + 1U] = std::max(0.0f, g);
            pixels[index + 2U] = std::max(0.0f, b);
            pixels[index + 3U] = 1.0f;
        }
    }
    return pixels;
}

void mutateSource(std::vector<float>* hostPixels, id<MTLBuffer> buffer, int width, int height) {
    const int x0 = std::max(0, width / 4);
    const int x1 = std::min(width, width / 2);
    const int y0 = std::max(0, height / 3);
    const int y1 = std::min(height, (height * 2) / 3);
    float* devicePixels = static_cast<float*>(buffer.contents);
    if (devicePixels == nullptr) {
        return;
    }
    for (int y = y0; y < y1; ++y) {
        for (int x = x0; x < x1; ++x) {
            const std::size_t index = (static_cast<std::size_t>(y) * static_cast<std::size_t>(width) +
                                       static_cast<std::size_t>(x)) *
                                      4U;
            const float delta = ((x + y) & 1) == 0 ? 0.35f : -0.10f;
            for (int c = 0; c < 3; ++c) {
                const float value = std::max(0.0f, (*hostPixels)[index + static_cast<std::size_t>(c)] + delta);
                (*hostPixels)[index + static_cast<std::size_t>(c)] = value;
                devicePixels[index + static_cast<std::size_t>(c)] = value;
            }
        }
    }
}

ParityStats compareOutputs(const std::vector<float>& actual,
                           const std::vector<float>& expected) {
    ParityStats stats {};
    if (actual.size() != expected.size()) {
        stats.nonFinite = std::numeric_limits<std::size_t>::max();
        return stats;
    }
    if (actual.empty()) {
        return stats;
    }
    double sumAbs = 0.0;
    for (std::size_t i = 0; i < actual.size(); ++i) {
        const float a = actual[i];
        const float e = expected[i];
        if (!std::isfinite(a) || !std::isfinite(e)) {
            ++stats.nonFinite;
            continue;
        }
        const double diff = std::fabs(static_cast<double>(a) - static_cast<double>(e));
        stats.maxAbs = std::max(stats.maxAbs, diff);
        sumAbs += diff;
        if (diff > static_cast<double>(kParityReportTolerance)) {
            ++stats.reportOver;
        }
        if (diff > static_cast<double>(kParityFailTolerance)) {
            ++stats.failOver;
        }
    }
    stats.meanAbs = sumAbs / static_cast<double>(actual.size());
    return stats;
}

void logChannelParity(const char* name,
                      const char* stage,
                      const std::vector<float>& actual,
                      const std::vector<float>& expected) {
    if (actual.size() != expected.size() || (actual.size() % 4U) != 0U) {
        std::printf("[metal-harness-probe] name=%s stage=%s channel-layout-mismatch\n", name, stage);
        std::fflush(stdout);
        return;
    }
    for (int channel = 0; channel < 4; ++channel) {
        double maxAbs = 0.0;
        double sumAbs = 0.0;
        std::size_t count = 0;
        for (std::size_t i = static_cast<std::size_t>(channel); i < actual.size(); i += 4U) {
            const float a = actual[i];
            const float e = expected[i];
            if (!std::isfinite(a) || !std::isfinite(e)) {
                continue;
            }
            const double diff = std::fabs(static_cast<double>(a) - static_cast<double>(e));
            maxAbs = std::max(maxAbs, diff);
            sumAbs += diff;
            ++count;
        }
        std::printf("[metal-harness-probe] name=%s stage=%s channel=%d maxAbs=%.9g meanAbs=%.9g\n",
                    name, stage, channel, maxAbs, count > 0 ? sumAbs / static_cast<double>(count) : 0.0);
    }
    std::fflush(stdout);
}

void logTopDiffs(const char* name,
                 const char* stage,
                 const std::vector<float>& actual,
                 const std::vector<float>& expected,
                 int width,
                 int limit = 6) {
    if (actual.size() != expected.size()) {
        return;
    }
    struct Entry {
        double diff = 0.0;
        std::size_t index = 0;
        float actual = 0.0f;
        float expected = 0.0f;
    };
    std::vector<Entry> top;
    top.reserve(static_cast<std::size_t>(limit));
    for (std::size_t i = 0; i < actual.size(); ++i) {
        if (!std::isfinite(actual[i]) || !std::isfinite(expected[i])) {
            continue;
        }
        const double diff = std::fabs(static_cast<double>(actual[i]) - static_cast<double>(expected[i]));
        if (top.size() < static_cast<std::size_t>(limit)) {
            top.push_back({diff, i, actual[i], expected[i]});
        } else {
            std::size_t worst = 0;
            for (std::size_t j = 1; j < top.size(); ++j) {
                if (top[j].diff < top[worst].diff) {
                    worst = j;
                }
            }
            if (diff > top[worst].diff) {
                top[worst] = {diff, i, actual[i], expected[i]};
            }
        }
    }
    std::sort(top.begin(), top.end(), [](const Entry& a, const Entry& b) { return a.diff > b.diff; });
    for (const Entry& entry : top) {
        const std::size_t pixel = entry.index / 4U;
        const int channel = static_cast<int>(entry.index % 4U);
        const int x = width > 0 ? static_cast<int>(pixel % static_cast<std::size_t>(width)) : -1;
        const int y = width > 0 ? static_cast<int>(pixel / static_cast<std::size_t>(width)) : -1;
        std::printf("[metal-harness-probe] name=%s stage=%s top ch=%d x=%d y=%d metal=%.9g cpu=%.9g diff=%.9g\n",
                    name, stage, channel, x, y,
                    static_cast<double>(entry.actual), static_cast<double>(entry.expected), entry.diff);
    }
    std::fflush(stdout);
}

void logScalarArrayParity(const char* label,
                          const std::vector<float>& a,
                          const std::vector<float>& b) {
    if (a.size() != b.size()) {
        std::printf("[metal-harness-probe] %s size-mismatch cpu=%zu metal=%zu\n",
                    label, a.size(), b.size());
        std::fflush(stdout);
        return;
    }
    double maxAbs = 0.0;
    double sumAbs = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
            maxAbs = std::numeric_limits<double>::quiet_NaN();
            continue;
        }
        const double diff = std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i]));
        maxAbs = std::max(maxAbs, diff);
        sumAbs += diff;
    }
    std::printf("[metal-harness-probe] %s count=%zu maxAbs=%.9g meanAbs=%.9g\n",
                label, a.size(), maxAbs,
                a.empty() ? 0.0 : sumAbs / static_cast<double>(a.size()));
    std::fflush(stdout);
}

void logKernelParity(const char* label,
                     const LensDiffKernel& cpuKernel,
                     const LensDiffKernel& metalKernel) {
    if (cpuKernel.size != metalKernel.size || cpuKernel.values.size() != metalKernel.values.size()) {
        std::printf("[metal-harness-probe] %s size-mismatch cpu=%d/%zu metal=%d/%zu\n",
                    label,
                    cpuKernel.size, cpuKernel.values.size(),
                    metalKernel.size, metalKernel.values.size());
        std::fflush(stdout);
        return;
    }
    logScalarArrayParity(label, cpuKernel.values, metalKernel.values);
}

void logCacheParity(const char* prefix,
                    const LensDiffPsfBankCache& cpuCache,
                    const LensDiffPsfBankCache& metalCache) {
    std::printf("[metal-harness-probe] %s valid cpu=%d metal=%d supportRadius cpu=%d metal=%d bins cpu=%zu metal=%zu fieldZones cpu=%zu metal=%zu trimmed cpu=%d metal=%d\n",
                prefix,
                cpuCache.valid ? 1 : 0,
                metalCache.valid ? 1 : 0,
                cpuCache.supportRadiusPx,
                metalCache.supportRadiusPx,
                cpuCache.bins.size(),
                metalCache.bins.size(),
                cpuCache.fieldZones.size(),
                metalCache.fieldZones.size(),
                cpuCache.trimmedCoreStructure ? 1 : 0,
                metalCache.trimmedCoreStructure ? 1 : 0);
    std::fflush(stdout);
    {
        std::string label = std::string(prefix) + " pupil";
        logScalarArrayParity(label.c_str(), cpuCache.pupilDisplay, metalCache.pupilDisplay);
        label = std::string(prefix) + " phase";
        logScalarArrayParity(label.c_str(), cpuCache.phaseDisplay, metalCache.phaseDisplay);
    }
    const std::size_t binCount = std::min(cpuCache.bins.size(), metalCache.bins.size());
    for (std::size_t i = 0; i < binCount; ++i) {
        const LensDiffPsfBin& cpuBin = cpuCache.bins[i];
        const LensDiffPsfBin& metalBin = metalCache.bins[i];
        std::string label = std::string(prefix) + " bin" + std::to_string(i) + " wavelength";
        std::printf("[metal-harness-probe] %s cpu=%.9g metal=%.9g\n",
                    label.c_str(), static_cast<double>(cpuBin.wavelengthNm),
                    static_cast<double>(metalBin.wavelengthNm));
        label = std::string(prefix) + " bin" + std::to_string(i) + " full";
        logKernelParity(label.c_str(), cpuBin.full, metalBin.full);
        label = std::string(prefix) + " bin" + std::to_string(i) + " core";
        logKernelParity(label.c_str(), cpuBin.core, metalBin.core);
        label = std::string(prefix) + " bin" + std::to_string(i) + " structure";
        logKernelParity(label.c_str(), cpuBin.structure, metalBin.structure);
    }
    const std::size_t zoneCount = std::min(cpuCache.fieldZones.size(), metalCache.fieldZones.size());
    for (std::size_t z = 0; z < zoneCount; ++z) {
        const LensDiffFieldZoneCache& cpuZone = cpuCache.fieldZones[z];
        const LensDiffFieldZoneCache& metalZone = metalCache.fieldZones[z];
        std::printf("[metal-harness-probe] %s zone%zu zoneX cpu=%d metal=%d zoneY cpu=%d metal=%d defocus cpu=%.9g metal=%.9g bins cpu=%zu metal=%zu\n",
                    prefix, z,
                    cpuZone.zoneX, metalZone.zoneX,
                    cpuZone.zoneY, metalZone.zoneY,
                    cpuZone.resolvedParams.phaseDefocus,
                    metalZone.resolvedParams.phaseDefocus,
                    cpuZone.bins.size(), metalZone.bins.size());
        const std::size_t zoneBins = std::min(cpuZone.bins.size(), metalZone.bins.size());
        for (std::size_t i = 0; i < zoneBins; ++i) {
            std::string label = std::string(prefix) + " zone" + std::to_string(z) + " bin" + std::to_string(i) + " full";
            logKernelParity(label.c_str(), cpuZone.bins[i].full, metalZone.bins[i].full);
            label = std::string(prefix) + " zone" + std::to_string(z) + " bin" + std::to_string(i) + " core";
            logKernelParity(label.c_str(), cpuZone.bins[i].core, metalZone.bins[i].core);
            label = std::string(prefix) + " zone" + std::to_string(z) + " bin" + std::to_string(i) + " structure";
            logKernelParity(label.c_str(), cpuZone.bins[i].structure, metalZone.bins[i].structure);
        }
    }
    std::fflush(stdout);
}

void fillRequest(LensDiffRenderRequest* request,
                 int width,
                 int height,
                 void* srcData,
                 void* dstData,
                 LensDiffBackendType backend,
                 id<MTLCommandQueue> queue,
                 const LensDiffParams& params) {
    *request = {};
    request->renderWindow.x1 = 0;
    request->renderWindow.y1 = 0;
    request->renderWindow.x2 = width;
    request->renderWindow.y2 = height;
    request->frameBounds = request->renderWindow;
    request->src.data = srcData;
    request->src.rowBytes = static_cast<std::ptrdiff_t>(width) * 4 * static_cast<std::ptrdiff_t>(sizeof(float));
    request->src.bounds = request->renderWindow;
    request->src.originX = 0;
    request->src.originY = 0;
    request->src.components = 4;
    request->src.bytesPerComponent = static_cast<int>(sizeof(float));
    request->dst = request->src;
    request->dst.data = dstData;
    request->requestedBackend = backend;
    request->selectedBackend = backend;
    request->frameShortSidePx = height;
    request->estimatedSupportRadiusPx = ResolveLensDiffMaxKernelRadiusPx(params);
    request->hostEnabledMetalRender = backend == LensDiffBackendType::Metal;
    request->metalCommandQueue = backend == LensDiffBackendType::Metal ? (__bridge void*)queue : nullptr;
}

void logScenarioSummary(const char* name,
                        const char* stage,
                        const ParityStats& stats,
                        float tolerance,
                        bool passed) {
    std::ostringstream note;
    note << "scenario=" << name
         << " stage=" << stage
         << " maxAbs=" << stats.maxAbs
         << " meanAbs=" << stats.meanAbs
         << " over1e-3=" << stats.reportOver
         << " overFail=" << stats.failOver
         << " nonFinite=" << stats.nonFinite
         << " tolerance=" << tolerance
         << " passed=" << (passed ? "true" : "false");
    LogLensDiffDiagnosticEvent("harness-parity", note.str());
    std::printf("[metal-harness] %s\n", note.str().c_str());
    std::fflush(stdout);
}

bool runScenario(id<MTLDevice> device,
                 id<MTLCommandQueue> queue,
                 const char* name,
                 int width,
                 int height,
                 const LensDiffParams& params,
                 bool mutateSourceAfterRepeat) {
    LogLensDiffDiagnosticEvent("harness-scenario-enter",
                               std::string("scenario=") + name +
                                   " size=" + std::to_string(width) + "x" + std::to_string(height));

    const std::size_t pixelCount = static_cast<std::size_t>(width) * static_cast<std::size_t>(height);
    const std::size_t floatCount = pixelCount * 4U;
    const NSUInteger byteCount = static_cast<NSUInteger>(floatCount * sizeof(float));
    std::vector<float> source = makeSyntheticSource(width, height);
    std::vector<float> dstZero(floatCount, 0.0f);

    id<MTLBuffer> srcBuffer = [device newBufferWithBytes:source.data()
                                                  length:byteCount
                                                 options:MTLResourceStorageModeShared];
    id<MTLBuffer> dstBuffer = [device newBufferWithBytes:dstZero.data()
                                                  length:byteCount
                                                 options:MTLResourceStorageModeShared];
    if (srcBuffer == nil || dstBuffer == nil) {
        std::printf("[metal-harness] error=metal-buffer-allocation-failed scenario=%s\n", name);
        LogLensDiffDiagnosticEvent("harness-error",
                                   std::string("scenario=") + name + " error=metal-buffer-allocation-failed");
        return false;
    }

    LensDiffPsfBankCache cpuCache;
    LensDiffPsfBankCache metalCache;

    // CPU reference render (also the authoritative output for parity checks).
    std::vector<float> cpuOutput(floatCount, 0.0f);
    {
        LensDiffRenderRequest request {};
        fillRequest(&request, width, height, source.data(), cpuOutput.data(),
                    LensDiffBackendType::CpuReference, queue, params);
        std::string error;
        const auto start = std::chrono::steady_clock::now();
        const bool ok = RunLensDiffCpuReference(request, params, cpuCache, &error);
        const double elapsed = elapsedMsSince(start);
        LogLensDiffTimingStage("harness-cpu-render", elapsed,
                               std::string("scenario=") + name);
        if (!ok) {
            std::printf("[metal-harness] error=cpu-reference-failed scenario=%s detail=%s\n",
                        name, error.c_str());
            LogLensDiffDiagnosticEvent("harness-error",
                                       std::string("scenario=") + name + " stage=cpu error=" + error);
            return false;
        }
    }

    auto renderMetal = [&](std::vector<float>* out, const char* stage, double* elapsedOut) -> bool {
        std::memset(dstBuffer.contents, 0, byteCount);
        LensDiffRenderRequest request {};
        fillRequest(&request, width, height, (__bridge void*)srcBuffer, (__bridge void*)dstBuffer,
                    LensDiffBackendType::Metal, queue, params);
        std::string error;
        const auto start = std::chrono::steady_clock::now();
        const bool ok = RunLensDiffMetal(request, params, metalCache, &error);
        const double elapsed = elapsedMsSince(start);
        LogLensDiffTimingStage("harness-metal-render", elapsed,
                               std::string("scenario=") + name + " stage=" + stage);
        if (elapsedOut != nullptr) {
            *elapsedOut = elapsed;
        }
        if (!ok) {
            std::printf("[metal-harness] error=metal-render-failed scenario=%s stage=%s detail=%s\n",
                        name, stage, error.c_str());
            LogLensDiffDiagnosticEvent(
                "harness-error",
                std::string("scenario=") + name + " stage=" + stage + " error=" + error);
            return false;
        }
        out->resize(floatCount);
        std::memcpy(out->data(), dstBuffer.contents, floatCount * sizeof(float));
        return true;
    };

    std::vector<float> metalFirst;
    double metalFirstMs = 0.0;
    if (!renderMetal(&metalFirst, "first", &metalFirstMs)) {
        return false;
    }
    ParityStats parity = compareOutputs(metalFirst, cpuOutput);
    const bool parityPassed =
        parity.nonFinite == 0 && parity.failOver == 0 && parity.maxAbs <= kParityFailTolerance;
    logScenarioSummary(name, "metal-vs-cpu", parity, kParityFailTolerance, parityPassed);
    if (!parityPassed) {
        logChannelParity(name, "metal-vs-cpu", metalFirst, cpuOutput);
        logTopDiffs(name, "metal-vs-cpu", metalFirst, cpuOutput, width);
        logCacheParity(name, cpuCache, metalCache);

        std::string savedR2C;
        bool hadR2C = false;
        if (const char* value = std::getenv("LENSDIFF_METAL_VKFFT_R2C")) {
            savedR2C = value;
            hadR2C = true;
        }
        auto restoreR2CEnv = [&]() {
            if (hadR2C) {
                setenv("LENSDIFF_METAL_VKFFT_R2C", savedR2C.c_str(), 1);
            } else {
                unsetenv("LENSDIFF_METAL_VKFFT_R2C");
            }
        };
        auto runProbe = [&](const char* probeName,
                            const LensDiffParams& probeParams,
                            bool disableR2C) -> bool {
            std::vector<float> probeCpu(floatCount, 0.0f);
            {
                LensDiffRenderRequest cpuRequest {};
                fillRequest(&cpuRequest, width, height, source.data(), probeCpu.data(),
                            LensDiffBackendType::CpuReference, queue, probeParams);
                std::string probeError;
                if (!RunLensDiffCpuReference(cpuRequest, probeParams, cpuCache, &probeError)) {
                    std::printf("[metal-harness-probe] name=%s cpu-failed detail=%s\n",
                                probeName, probeError.c_str());
                    std::fflush(stdout);
                    return false;
                }
            }
            std::memset(dstBuffer.contents, 0, byteCount);
            {
                LensDiffRenderRequest metalRequest {};
                fillRequest(&metalRequest, width, height, (__bridge void*)srcBuffer,
                            (__bridge void*)dstBuffer, LensDiffBackendType::Metal, queue, probeParams);
                std::string probeError;
                if (disableR2C) {
                    setenv("LENSDIFF_METAL_VKFFT_R2C", "0", 1);
                } else {
                    restoreR2CEnv();
                }
                const bool ok = RunLensDiffMetal(metalRequest, probeParams, metalCache, &probeError);
                restoreR2CEnv();
                if (!ok) {
                    std::printf("[metal-harness-probe] name=%s metal-failed detail=%s\n",
                                probeName, probeError.c_str());
                    std::fflush(stdout);
                    return false;
                }
            }
            std::vector<float> probeMetal(floatCount, 0.0f);
            std::memcpy(probeMetal.data(), dstBuffer.contents, floatCount * sizeof(float));
            ParityStats probeStats = compareOutputs(probeMetal, probeCpu);
            logScenarioSummary(probeName, "metal-vs-cpu", probeStats, kParityFailTolerance,
                               probeStats.nonFinite == 0 && probeStats.failOver == 0 &&
                                   probeStats.maxAbs <= kParityFailTolerance);
            logChannelParity(probeName, "metal-vs-cpu", probeMetal, probeCpu);
            logTopDiffs(probeName, "metal-vs-cpu", probeMetal, probeCpu, width, 3);
            return true;
        };

        LensDiffParams probeParams = params;
        probeParams.debugView = LensDiffDebugView::Effect;
        probeParams.energyMode = LensDiffEnergyMode::Augment;
        probeParams.effectGain = 1.0;
        probeParams.coreCompensation = 0.0;
        runProbe("probe-effect-augment-r2c", probeParams, false);
        probeParams.energyMode = LensDiffEnergyMode::Preserve;
        runProbe("probe-effect-preserve-r2c", probeParams, false);
        if (params.lookMode == LensDiffLookMode::Split) {
            probeParams.debugView = LensDiffDebugView::Core;
            probeParams.energyMode = LensDiffEnergyMode::Augment;
            runProbe("probe-core-augment-r2c", probeParams, false);
            probeParams.debugView = LensDiffDebugView::Structure;
            runProbe("probe-structure-augment-r2c", probeParams, false);
        }
        LensDiffParams c2cParams = params;
        c2cParams.energyMode = LensDiffEnergyMode::Augment;
        c2cParams.effectGain = 1.0;
        c2cParams.coreCompensation = 0.0;
        c2cParams.debugView = LensDiffDebugView::Effect;
        runProbe("probe-effect-augment-c2c", c2cParams, true);
        runProbe("probe-final-c2c", params, true);
        logCacheParity((std::string(name) + "-after-probes").c_str(), cpuCache, metalCache);
        return false;
    }

    std::vector<float> metalRepeat;
    if (!renderMetal(&metalRepeat, "repeat", nullptr)) {
        return false;
    }
    ParityStats repeatStats = compareOutputs(metalRepeat, metalFirst);
    const bool repeatPassed =
        repeatStats.nonFinite == 0 && repeatStats.maxAbs <= kRepeatFailTolerance;
    logScenarioSummary(name, "repeat-vs-first", repeatStats, kRepeatFailTolerance, repeatPassed);
    if (!repeatPassed) {
        return false;
    }

    if (mutateSourceAfterRepeat) {
        mutateSource(&source, srcBuffer, width, height);
        std::vector<float> cpuMutated(floatCount, 0.0f);
        LensDiffRenderRequest cpuRequest {};
        fillRequest(&cpuRequest, width, height, source.data(), cpuMutated.data(),
                    LensDiffBackendType::CpuReference, queue, params);
        std::string cpuError;
        if (!RunLensDiffCpuReference(cpuRequest, params, cpuCache, &cpuError)) {
            std::printf("[metal-harness] error=cpu-reference-mutated-failed scenario=%s detail=%s\n",
                        name, cpuError.c_str());
            LogLensDiffDiagnosticEvent(
                "harness-error",
                std::string("scenario=") + name + " stage=cpu-mutated error=" + cpuError);
            return false;
        }
        std::vector<float> metalMutated;
        if (!renderMetal(&metalMutated, "mutated-source", nullptr)) {
            return false;
        }
        ParityStats mutatedStats = compareOutputs(metalMutated, cpuMutated);
        const bool mutatedPassed =
            mutatedStats.nonFinite == 0 && mutatedStats.failOver == 0 &&
            mutatedStats.maxAbs <= kParityFailTolerance;
        logScenarioSummary(name, "mutated-source-vs-cpu", mutatedStats,
                           kParityFailTolerance, mutatedPassed);
        if (!mutatedPassed) {
            return false;
        }
        ParityStats changeStats = compareOutputs(metalMutated, metalFirst);
        const bool changeObserved = changeStats.maxAbs > kRepeatFailTolerance;
        logScenarioSummary(name, "mutated-source-vs-first", changeStats, kRepeatFailTolerance,
                           changeObserved);
        if (!changeObserved) {
            std::printf("[metal-harness] error=source-change-not-observed scenario=%s\n", name);
            LogLensDiffDiagnosticEvent(
                "harness-error",
                std::string("scenario=") + name + " error=source-change-not-observed");
            return false;
        }
    }

    return true;
}

LensDiffParams makeBaseParams(int height) {
    LensDiffParams params;
    params.extractionMode = LensDiffExtractionMode::MaxRgb;
    params.apertureMode = LensDiffApertureMode::Circle;
    params.apodizationMode = LensDiffApodizationMode::Flat;
    params.lookMode = LensDiffLookMode::Physical;
    params.spectralMode = LensDiffSpectralMode::Mono;
    params.spectrumStyle = LensDiffSpectrumStyle::Natural;
    params.energyMode = LensDiffEnergyMode::Preserve;
    params.debugView = LensDiffDebugView::Final;
    params.inputTransfer = LensDiffInputTransfer::Linear;
    params.resolutionAware = false;
    params.threshold = 1.0;
    params.softnessStops = 1.0;
    params.pointEmphasis = 0.25;
    params.corePreserve = 0.1;
    params.diffractionScalePx = 4.0;
    params.maxKernelRadiusPx = 6.0;
    params.pupilResolution = 128;
    params.frameShortSidePx = height;
    return params;
}

}  // namespace

int main(int argc, char** argv) {
    @autoreleasepool {
        const std::string mode = argc > 1 ? std::string(argv[1]) : std::string("all");
        if (mode != "all" && mode != "physical" && mode != "split-field") {
            std::printf("usage: %s [all|physical|split-field]\n", argv[0] ? argv[0] : "LensDiffMetalHarness");
            return 2;
        }

        std::printf("[metal-harness] mode=%s\n", mode.c_str());
        std::printf("[metal-harness] env LOG=%s TIMING=%s LOG_FILE=%s MTL_DEBUG_LAYER=%s "
                    "VKFFT_R2C=%s VKFFT_R2C_PER_SLICE=%s SPLIT_FUSED=%s SCATTER_SPATIAL=%s\n",
                    envValueOrUnset("LENSDIFF_LOG").c_str(),
                    envValueOrUnset("LENSDIFF_TIMING").c_str(),
                    envValueOrUnset("LENSDIFF_LOG_FILE").c_str(),
                    envValueOrUnset("MTL_DEBUG_LAYER").c_str(),
                    envValueOrUnset("LENSDIFF_METAL_VKFFT_R2C").c_str(),
                    envValueOrUnset("LENSDIFF_METAL_VKFFT_R2C_PER_SLICE").c_str(),
                    envValueOrUnset("LENSDIFF_METAL_SPLIT_FUSED").c_str(),
                    envValueOrUnset("LENSDIFF_METAL_SCATTER_SPATIAL").c_str());
        std::fflush(stdout);

        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (device == nil) {
            std::printf("[metal-harness] error=no-metal-device\n");
            LogLensDiffDiagnosticEvent("harness-error", "error=no-metal-device");
            return 3;
        }
        NSString* deviceName = [device name];
        const std::string deviceNameText =
            deviceName != nil && deviceName.UTF8String != nullptr ? deviceName.UTF8String : "unknown";
        std::ostringstream deviceNote;
        deviceNote << "name=" << deviceNameText
                   << ",recommendedWorkingSetBytes="
                   << static_cast<unsigned long long>([device recommendedMaxWorkingSetSize])
                   << ",hasUnifiedMemory=" << ([device hasUnifiedMemory] ? "true" : "false");
        std::printf("[metal-harness] device %s\n", deviceNote.str().c_str());
        LogLensDiffDiagnosticEvent("harness-device", deviceNote.str());
        std::fflush(stdout);

        id<MTLCommandQueue> queue = [device newCommandQueue];
        if (queue == nil) {
            std::printf("[metal-harness] error=no-metal-command-queue\n");
            LogLensDiffDiagnosticEvent("harness-error", "error=no-metal-command-queue");
            return 3;
        }

        bool allOk = true;
        if (mode == "all" || mode == "physical") {
            LensDiffParams physical = makeBaseParams(180);
            allOk = runScenario(device, queue, "physical-mono-320x180", 320, 180, physical, true) && allOk;
        }
        if (mode == "all" || mode == "split-field") {
            LensDiffParams split = makeBaseParams(90);
            split.lookMode = LensDiffLookMode::Split;
            split.spectralMode = LensDiffSpectralMode::Spectral5;
            split.diffractionScalePx = 4.0;
            split.maxKernelRadiusPx = 8.0;
            split.coreShoulder = 0.25;
            split.structureShoulder = 0.15;
            split.coreGain = 1.1;
            split.structureGain = 0.9;
            split.spectrumForce = 0.3;
            split.spectrumSaturation = 1.0;
            split.phaseMode = LensDiffPhaseMode::Enabled;
            split.phaseDefocus = 0.2;
            split.phaseFieldStrength = 1.0;
            split.phaseFieldDefocus = 0.5;
            allOk = runScenario(device, queue, "split-field-spectral5-160x90", 160, 90, split, false) && allOk;
        }

        LogLensDiffDiagnosticEvent("harness-finished", std::string("mode=") + mode +
                                                        " ok=" + (allOk ? "true" : "false"));
        std::printf("[metal-harness] finished ok=%s\n", allOk ? "true" : "false");
        std::fflush(stdout);
        ShutdownLensDiffMetal();
        return allOk ? 0 : 1;
    }
}

#else

int main() {
    return 0;
}

#endif
