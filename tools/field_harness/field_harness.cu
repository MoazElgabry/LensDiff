// Standalone harness for the CUDA field-zone paths: renders the same
// synthetic highlight plate through RunLensDiffCuda twice (legacy, then
// stacked, sharing the PSF cache) and reports wall time + per-pixel
// difference. Build with build_field_harness.bat.
#include "../../source/src/cuda/LensDiffCuda.h"
#include "../../source/src/core/LensDiffPhase.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

namespace {

LensDiffParams makeParams(int width, int height, const std::string& mode) {
    LensDiffParams params {};
    params.resolutionAware = true;
    params.frameShortSidePx = std::min(width, height);
    params.inputTransfer = LensDiffInputTransfer::Linear;
    params.debugView = LensDiffDebugView::Final;
    params.energyMode = LensDiffEnergyMode::Preserve;
    params.apertureMode = LensDiffApertureMode::Polygon;
    params.bladeCount = 5;
    params.roundness = 0.5;
    params.centralObstruction = 0.6;
    params.vaneCount = 4;
    params.vaneThickness = 0.055;
    params.apodizationMode = LensDiffApodizationMode::Flat;
    params.diffractionScalePx = 6.94444444444444;
    params.pupilResolution = 600;
    params.maxKernelRadiusPx = 17.1296296296296;
    params.threshold = 4.0;
    params.softnessStops = 3.0;
    params.corePreserve = 0.8;
    // Field-varying phase: center is clean, corners get defocus/astig/coma.
    params.phaseMode = LensDiffPhaseMode::Enabled;
    params.phaseFieldStrength = 1.0;
    params.phaseFieldEdgeBias = 0.2;
    params.phaseFieldDefocus = 0.8;
    params.phaseFieldAstigRadial = 0.5;
    params.phaseFieldAstigTangential = 0.3;
    params.phaseFieldComaRadial = 0.4;
    params.phaseFieldComaTangential = 0.2;
    params.phaseFieldSpherical = 0.4;
    params.phaseFieldTrefoilRadial = 0.3;
    if (mode == "split") {
        params.spectralMode = LensDiffSpectralMode::Mono;
        params.lookMode = LensDiffLookMode::Split;
    } else if (mode == "spectral5") {
        params.spectralMode = LensDiffSpectralMode::Spectral5;
        params.lookMode = LensDiffLookMode::Physical;
    } else if (mode == "spectral9") {
        params.spectralMode = LensDiffSpectralMode::Spectral9;
        params.lookMode = LensDiffLookMode::Physical;
    } else if (mode == "iris" || mode == "star") {
        // Global (non-field) presets matching the shipped Iris / Star Diff
        // look settings, for 4K playback timing.
        params.phaseFieldStrength = 0.0;
        params.spectralMode = LensDiffSpectralMode::Spectral5;
        params.diffractionScalePx = 11.8518518518519;
        params.maxKernelRadiusPx = 16.6666666666667;
        params.vaneThickness = 0.0945736467838287;
        if (mode == "iris") {
            params.lookMode = LensDiffLookMode::Split;
            params.pupilResolution = 592;
            params.bladeCount = 7;
            params.roundness = 0.22480620443821;
            params.centralObstruction = 0.0810077488422394;
            params.vaneCount = 4;
        } else {
            params.lookMode = LensDiffLookMode::Physical;
            params.pupilResolution = 674;
            params.bladeCount = 16;
            params.roundness = 0.0;
            params.centralObstruction = 0.0;
            params.vaneCount = 2;
        }
    } else if (mode == "imperfection-noscatter" || mode == "imperfection-nofringe") {
        // Ablation variants: same as imperfection with one stage disabled.
        LensDiffParams ablated = makeParams(width, height, "imperfection");
        if (mode == "imperfection-noscatter") {
            ablated.scatterAmount = 0.0;
        } else {
            ablated.creativeFringe = 0.0;
        }
        return ablated;
    } else if (mode == "arrow") {
        // Global preset matching the shipped Arrow Head look settings.
        params.phaseFieldStrength = 0.0;
        params.threshold = 5.0;
        params.softnessStops = 6.0;
        params.pointEmphasis = 1.0;
        params.corePreserve = 0.550387620925903;
        params.apertureMode = LensDiffApertureMode::Polygon;
        params.bladeCount = 6;
        params.roundness = 0.581395328044891;
        params.rotationDeg = 12.5581398010254;
        params.centralObstruction = 0.405038744211197;
        params.vaneCount = 2;
        params.vaneThickness = 0.0193798448890448;
        params.apodizationMode = LensDiffApodizationMode::Cosine;
        params.diffractionScalePx = 3.28452498824508;
        params.pupilResolution = 592;
        params.maxKernelRadiusPx = 19.1666666666667;
        params.phaseMode = LensDiffPhaseMode::Enabled;
        params.phaseDefocus = -0.387596905231476 / 1.7320508075688772;
        params.phaseAstigmatism0 = -2.0 / 2.4494897427831781;
        params.phaseAstigmatism45 = 2.0 / 2.4494897427831781;
        params.phaseComaX = 1.00775194168091 / 2.8284271247461901;
        params.phaseComaY = -0.69767439365387 / 2.8284271247461901;
        params.phaseSpherical = 0.976744174957275 / 2.2360679774997898;
        params.spectralMode = LensDiffSpectralMode::Spectral5;
        params.spectrumStyle = LensDiffSpectrumStyle::WarmCool;
        params.spectrumForce = 0.844961225986481;
        params.spectrumSaturation = 0.775193810462952;
        params.chromaticAffectsLuma = true;
        params.lookMode = LensDiffLookMode::Physical;
        params.energyMode = LensDiffEnergyMode::Preserve;
        params.effectGain = 1.0;
        params.coreCompensation = 0.0;
        params.anisotropyEmphasis = 0.0;
    } else if (mode == "fogy") {
        // Global preset matching the shipped Fogy look settings.
        params.phaseFieldStrength = 0.0;
        params.threshold = 6.00356578826904;
        params.softnessStops = 3.5;
        params.pointEmphasis = 0.0;
        params.corePreserve = 0.79990541934967;
        params.apertureMode = LensDiffApertureMode::Spiral;
        params.bladeCount = 3;
        params.roundness = 0.5;
        params.rotationDeg = 60.0;
        params.centralObstruction = 0.600340306758881;
        params.vaneCount = 4;
        params.vaneThickness = 0.0545635670423508;
        params.apodizationMode = LensDiffApodizationMode::Flat;
        params.diffractionScalePx = 23.7037037037037;
        params.pupilResolution = 845;
        params.maxKernelRadiusPx = 47.4074074074074;
        params.phaseMode = LensDiffPhaseMode::Enabled;
        params.phaseDefocus = 0.170542642474174;
        params.spectralMode = LensDiffSpectralMode::Mono;
        params.spectrumStyle = LensDiffSpectrumStyle::CyanMagenta;
        params.spectrumForce = 0.69981861114502;
        params.spectrumSaturation = 1.0;
        params.chromaticAffectsLuma = true;
        params.creativeFringe = 0.0;
        params.scatterAmount = 0.806201577186584;
        params.scatterRadius = 8.81998274061417;
        params.lookMode = LensDiffLookMode::Physical;
        params.energyMode = LensDiffEnergyMode::Preserve;
        params.effectGain = 1.0;
        params.coreCompensation = 1.0;
        params.anisotropyEmphasis = 0.0;
    } else if (mode == "prismy") {
        // User preset "Prismy": 9-zone field phase with 16 global phase
        // terms, Spectral5 with chromatic focus/spread, large-ish kernel.
        // The preset uses DaVinci Intermediate input, but the synthetic
        // harness source is linear HDR up to 20.0; decoding that as
        // DaVinci Intermediate overflows exp2f to inf/NaN and zeroes the
        // effect. Treat the harness source as already linear.
        params.inputTransfer = LensDiffInputTransfer::Linear;
        params.threshold = 5.0;
        params.softnessStops = 2.99975824356079;
        params.pointEmphasis = 0.0;
        params.corePreserve = 0.604651153087616;
        params.apertureMode = LensDiffApertureMode::Polygon;
        params.bladeCount = 16;
        params.roundness = 0.0;
        params.rotationDeg = 60.0;
        params.centralObstruction = 0.0;
        params.vaneCount = 2;
        params.vaneThickness = 0.0945736467838287;
        params.apodizationMode = LensDiffApodizationMode::Flat;
        params.diffractionScalePx = 11.8518518518519;
        params.pupilResolution = 674;
        params.maxKernelRadiusPx = 16.6666666666667;
        params.phaseMode = LensDiffPhaseMode::Enabled;
        params.phaseDefocus = 0.829694330692291;
        params.phaseAstigmatism0 = -0.532751083374023;
        params.phaseAstigmatism45 = 0.60262006521225;
        params.phaseComaX = 0.0262008737772703;
        params.phaseComaY = 0.742358088493347;
        params.phaseSpherical = 0.951965093612671;
        params.phaseTrefoilX = -0.00873362459242344;
        params.phaseTrefoilY = -0.323144108057022;
        params.phaseSecondaryAstigmatism0 = -0.270742356777191;
        params.phaseSecondaryAstigmatism45 = 0.689956307411194;
        params.phaseQuadrafoil0 = 0.0;
        params.phaseQuadrafoil45 = -0.096069872379303;
        params.phaseSecondaryComaX = -0.096069872379303;
        params.phaseSecondaryComaY = -0.043668121099472;
        params.pupilDecenterX = 0.373362451791763;
        params.pupilDecenterY = 0.150655016303062;
        params.phaseFieldStrength = 0.724890828132629;
        params.phaseFieldEdgeBias = 0.589519679546356;
        params.phaseFieldDefocus = 0.410480350255966;
        params.phaseFieldAstigRadial = 1.30131006240845;
        params.phaseFieldAstigTangential = 1.00436675548553;
        params.phaseFieldComaRadial = -0.358078598976135;
        params.phaseFieldComaTangential = 0.445414841175079;
        params.phaseFieldSpherical = -0.934497833251953;
        params.phaseFieldTrefoilRadial = -0.585152864456177;
        params.phaseFieldTrefoilTangential = -0.21834060549736;
        params.phaseFieldSecondaryAstigRadial = 0.11353711783886;
        params.phaseFieldSecondaryAstigTangential = -0.21834060549736;
        params.phaseFieldQuadrafoilRadial = -0.34061136841774;
        params.phaseFieldQuadrafoilTangential = -0.358078598976135;
        params.phaseFieldSecondaryComaRadial = -0.131004363298416;
        params.phaseFieldSecondaryComaTangential = -0.0786026194691658;
        params.spectralMode = LensDiffSpectralMode::Spectral5;
        params.spectrumStyle = LensDiffSpectrumStyle::CyanMagenta;
        params.spectrumForce = 0.847161591053009;
        params.spectrumSaturation = 0.873362421989441;
        params.chromaticAffectsLuma = true;
        params.chromaticFocus = 0.794759809970856;
        params.chromaticSpread = 0.519650638103485;
        params.creativeFringe = 0.0;
        params.scatterAmount = 0.0;
        params.scatterRadius = 7.8667311668396;
        params.lookMode = LensDiffLookMode::Physical;
        params.energyMode = LensDiffEnergyMode::Preserve;
        params.effectGain = 1.0;
        params.coreCompensation = 1.0;
        params.anisotropyEmphasis = 0.0;
    } else if (mode == "imperfection-stats" || mode == "arrow-stats" || mode == "fogy-stats" ||
               mode == "fogy-check" || mode == "fogy-scattercheck") {
        // Reuse the matching preset params, caller handles stats/checks.
    } else if (mode == "imperfection") {
        // Global preset matching the shipped Imperfection look settings.
        // phaseFieldStrength == 0, so this is a global (non-field) render
        // with full phase aberrations, Spectral9 and a large kernel.
        params.phaseFieldStrength = 0.0;
        params.phaseFieldEdgeBias = 0.379844963550568;
        params.phaseFieldDefocus = 0.0;
        params.phaseFieldAstigRadial = 0.0;
        params.phaseFieldAstigTangential = 0.0;
        params.phaseFieldComaRadial = 0.0;
        params.phaseFieldComaTangential = 0.0;
        params.phaseFieldSpherical = 0.0;
        params.phaseFieldTrefoilRadial = 0.0;
        params.phaseFieldTrefoilTangential = 0.0;
        params.phaseFieldSecondaryAstigRadial = 0.0;
        params.phaseFieldSecondaryAstigTangential = 0.0;
        params.phaseFieldQuadrafoilRadial = 0.0;
        params.phaseFieldQuadrafoilTangential = 0.0;
        params.phaseFieldSecondaryComaRadial = 0.0;
        params.phaseFieldSecondaryComaTangential = 0.0;
        params.threshold = 4.0;
        params.softnessStops = 2.99975824356079;
        params.pointEmphasis = 1.0;
        params.corePreserve = 0.860465109348297;
        params.apertureMode = LensDiffApertureMode::SquareGrid;
        params.bladeCount = 9;
        params.roundness = 0.527131795883179;
        params.rotationDeg = 60.0;
        params.centralObstruction = 0.449224799871445;
        params.vaneCount = 4;
        params.vaneThickness = 0.0519379861652851;
        params.apodizationMode = LensDiffApodizationMode::Flat;
        params.diffractionScalePx = 0.852031266247782;
        params.pupilResolution = 741;
        params.maxKernelRadiusPx = 22.5925925925926;
        params.phaseMode = LensDiffPhaseMode::Enabled;
        params.phaseDefocus = 0.0;
        params.phaseAstigmatism0 = -0.356589138507843;
        params.phaseAstigmatism45 = -0.573643386363983;
        params.phaseComaX = 0.2945736348629;
        params.phaseComaY = 0.387596905231476;
        params.phaseSpherical = 0.0;
        params.phaseTrefoilX = -0.542635679244995;
        params.phaseTrefoilY = 0.573643386363983;
        params.phaseSecondaryAstigmatism0 = 0.821705400943756;
        params.phaseSecondaryAstigmatism45 = 0.0;
        params.phaseQuadrafoil0 = -1.65891468524933;
        params.phaseQuadrafoil45 = -1.56589150428772;
        params.phaseSecondaryComaX = 0.387596905231476;
        params.phaseSecondaryComaY = 0.883720934391022;
        params.pupilDecenterX = -0.0193798448890448;
        params.pupilDecenterY = -0.0348837226629257;
        params.spectralMode = LensDiffSpectralMode::Spectral9;
        params.spectrumStyle = LensDiffSpectrumStyle::CyanMagenta;
        params.spectrumForce = 0.69981861114502;
        params.spectrumSaturation = 0.325581401586533;
        params.chromaticAffectsLuma = true;
        params.chromaticFocus = 0.0;
        params.chromaticSpread = 0.0;
        params.creativeFringe = 0.054550673122759;
        params.scatterAmount = 0.325581401586533;
        params.scatterRadius = 3.30749370433666;
        params.lookMode = LensDiffLookMode::Physical;
        params.energyMode = LensDiffEnergyMode::Preserve;
        params.effectGain = 1.0;
        params.coreCompensation = 1.0;
        params.anisotropyEmphasis = 0.209302321076393;
        params.coreGain = 1.0;
        params.structureGain = 1.0;
        params.coreShoulder = 0.0;
        params.structureShoulder = 0.0;
    } else {
        params.spectralMode = LensDiffSpectralMode::Mono;
        params.lookMode = LensDiffLookMode::Physical;
    }
    return params;
}

// Deterministic plate: dark gradient + a grid of bright point sources
// (including near corners/edges, where field PSFs differ most) + a
// bright horizontal bar to expose chromatic/weighting seams.
std::vector<float> makeSource(int width, int height) {
    std::vector<float> src(static_cast<std::size_t>(width) * height * 4U, 0.0f);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            std::size_t idx = (static_cast<std::size_t>(y) * width + x) * 4U;
            float base = 0.02f + 0.01f * static_cast<float>(x % 251) / 251.0f;
            src[idx + 0] = base;
            src[idx + 1] = base * 0.9f;
            src[idx + 2] = base * 0.8f;
            src[idx + 3] = 1.0f;
        }
    }
    auto addPoint = [&](int cx, int cy, float intensity) {
        for (int dy = -2; dy <= 2; ++dy) {
            for (int dx = -2; dx <= 2; ++dx) {
                int x = cx + dx, y = cy + dy;
                if (x < 0 || y < 0 || x >= width || y >= height) continue;
                std::size_t idx = (static_cast<std::size_t>(y) * width + x) * 4U;
                float falloff = 1.0f / (1.0f + static_cast<float>(dx * dx + dy * dy));
                src[idx + 0] = std::max(src[idx + 0], intensity * falloff);
                src[idx + 1] = std::max(src[idx + 1], intensity * 0.85f * falloff);
                src[idx + 2] = std::max(src[idx + 2], intensity * 0.7f * falloff);
            }
        }
    };
    const int gridX[5] = {0, 1, 3, 4, 5};  // fractions in 6ths, incl. edges
    const int gridY[4] = {0, 2, 4, 5};
    for (int gx : gridX) {
        for (int gy : gridY) {
            addPoint(gx * width / 6, gy * height / 6, 20.0f);
            addPoint(gx * width / 6 + 37, gy * height / 6 + 29, 8.0f);
        }
    }
    // Bright bar across the middle third.
    for (int y = height / 3; y < height / 3 + 6 && y < height; ++y) {
        for (int x = width / 4; x < width * 3 / 4 && x < width; ++x) {
            std::size_t idx = (static_cast<std::size_t>(y) * width + x) * 4U;
            src[idx + 0] = std::max(src[idx + 0], 12.0f);
            src[idx + 1] = std::max(src[idx + 1], 10.0f);
            src[idx + 2] = std::max(src[idx + 2], 8.0f);
        }
    }
    return src;
}

// Print timing stages appended to the harness log since the last call,
// keeping only the coarse stage lines (skipping per-wavelength detail).
void dumpNewTimingStages(std::streamoff& offset) {
    std::ifstream log("field_harness.log", std::ios::binary);
    if (!log) {
        return;
    }
    log.seekg(offset);
    std::string line;
    while (std::getline(log, line)) {
        if (line.find("stage=cuda-stage-") == std::string::npos &&
            line.find("stage=cuda-psf-bank-global") == std::string::npos &&
            line.find("stage=cuda-field-zones") == std::string::npos) {
            continue;
        }
        const auto stagePos = line.find("stage=");
        const auto msPos = line.find("elapsedMs=");
        if (stagePos == std::string::npos || msPos == std::string::npos) {
            continue;
        }
        std::string stage = line.substr(stagePos + 6);
        const auto spacePos = stage.find_first_of(" \r");
        if (spacePos != std::string::npos) {
            stage.resize(spacePos);
        }
        std::string elapsed = line.substr(msPos + 10);
        const auto endPos = elapsed.find_first_of(" \r");
        if (endPos != std::string::npos) {
            elapsed.resize(endPos);
        }
        std::printf("    %s=%s", stage.c_str(), elapsed.c_str());
        const auto notePos = line.find("note=");
        if (notePos != std::string::npos && line.find("stage=cuda-stage-psf-bank ") != std::string::npos) {
            std::string note = line.substr(notePos + 5);
            // Keep only concise fields: plan hits/misses/init, kernel cache.
            for (const char* field : {"vkfftPlanHits", "vkfftPlanMisses", "vkfftInitMs",
                                      "hits=", "misses=", "rgbHits", "rgbMisses"}) {
                const auto p = note.find(field);
                if (p != std::string::npos) {
                    std::string tok = note.substr(p);
                    const auto comma = tok.find(',');
                    if (comma != std::string::npos) tok.resize(comma);
                    std::printf(" [%s]", tok.c_str());
                }
            }
        }
        std::printf("\n");
    }
    std::error_code ec;
    const auto size = std::filesystem::file_size("field_harness.log", ec);
    if (!ec) {
        offset = static_cast<std::streamoff>(size);
    }
}

bool renderOnce(const std::vector<float>& src, int width, int height,
                const LensDiffParams& params, LensDiffPsfBankCache& cache,
                std::vector<float>& dstOut, double* outMs) {
    // The plugin reads/writes device-resident buffers (as in Resolve).
    float* deviceSrc = nullptr;
    float* deviceDst = nullptr;
    const std::size_t bytes = static_cast<std::size_t>(width) * height * 4U * sizeof(float);
    if (cudaMalloc(&deviceSrc, bytes) != cudaSuccess ||
        cudaMalloc(&deviceDst, bytes) != cudaSuccess ||
        cudaMemcpy(deviceSrc, src.data(), bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
        std::printf("device setup failed\n");
        return false;
    }
    std::vector<float> dst(static_cast<std::size_t>(width) * height * 4U, 0.0f);
    LensDiffRenderRequest request {};
    request.renderWindow = {0, 0, width, height};
    request.frameBounds = {0, 0, width, height};
    request.src.data = deviceSrc;
    request.src.rowBytes = static_cast<std::ptrdiff_t>(width) * 4 * 4;
    request.src.bounds = {0, 0, width, height};
    request.dst.data = deviceDst;
    request.dst.rowBytes = static_cast<std::ptrdiff_t>(width) * 4 * 4;
    request.dst.bounds = {0, 0, width, height};
    request.hostEnabledCudaRender = true;
    request.cudaStream = reinterpret_cast<void*>(cudaStreamLegacy);
    request.frameShortSidePx = std::min(width, height);
    request.requestedBackend = LensDiffBackendType::Cuda;
    request.selectedBackend = LensDiffBackendType::Cuda;
    std::string error;
    const auto start = std::chrono::steady_clock::now();
    const bool ok = RunLensDiffCuda(request, params, cache, &error);
    cudaDeviceSynchronize();
    *outMs = std::chrono::duration_cast<std::chrono::duration<double, std::milli>>(
                 std::chrono::steady_clock::now() - start).count();
    if (!ok) {
        std::printf("render failed: %s\n", error.c_str());
        cudaFree(deviceSrc);
        cudaFree(deviceDst);
        return false;
    }
    cudaMemcpy(dst.data(), deviceDst, bytes, cudaMemcpyDeviceToHost);
    cudaFree(deviceSrc);
    cudaFree(deviceDst);
    dstOut = std::move(dst);
    return true;
}

void printEffectStats(const std::vector<float>& src, const std::vector<float>& dst, const char* label) {
    double sumAbs = 0.0, maxAbs = 0.0, sumSrc = 0.0, sumDst = 0.0;
    std::size_t over1e3 = 0, over1e2 = 0;
    const std::size_t pixels = std::min(src.size(), dst.size()) / 4U;
    for (std::size_t p = 0; p < pixels; ++p) {
        for (int c = 0; c < 3; ++c) {
            const double s = src[p * 4U + static_cast<std::size_t>(c)];
            const double d = dst[p * 4U + static_cast<std::size_t>(c)];
            const double diff = std::abs(s - d);
            sumAbs += diff;
            maxAbs = std::max(maxAbs, diff);
            sumSrc += s;
            sumDst += d;
            if (diff > 1e-3) ++over1e3;
            if (diff > 1e-2) ++over1e2;
        }
    }
    const double samples = static_cast<double>(pixels * 3U);
    std::printf("%s: meanAbsDiff=%.6g maxAbsDiff=%.6g meanSrc=%.6g meanDst=%.6g >1e-3: %.2f%% >1e-2: %.2f%%\n",
                label, samples > 0.0 ? sumAbs / samples : 0.0, maxAbs,
                samples > 0.0 ? sumSrc / samples : 0.0, samples > 0.0 ? sumDst / samples : 0.0,
                100.0 * static_cast<double>(over1e3) / samples, 100.0 * static_cast<double>(over1e2) / samples);
}

void compare(const std::vector<float>& a, const std::vector<float>& b, const char* label) {
    double maxAbs = 0.0, sumAbs = 0.0;
    std::size_t over1e3 = 0, over1e2 = 0;
    const std::size_t count = std::min(a.size(), b.size());
    for (std::size_t i = 0; i < count; ++i) {
        const double d = std::abs(static_cast<double>(a[i]) - static_cast<double>(b[i]));
        maxAbs = std::max(maxAbs, d);
        sumAbs += d;
        if (d > 1e-3) ++over1e3;
        if (d > 1e-2) ++over1e2;
    }
    std::printf("%s: maxAbs=%.6g meanAbs=%.6g pixels>1e-3: %zu (%.2f%%) >1e-2: %zu (%.2f%%)\n",
                label, maxAbs, count ? sumAbs / static_cast<double>(count) : 0.0,
                over1e3, 100.0 * static_cast<double>(over1e3) / static_cast<double>(count),
                over1e2, 100.0 * static_cast<double>(over1e2) / static_cast<double>(count));
}

}  // namespace

std::uint64_t outputHash(const std::vector<float>& out) {
    std::uint64_t h = 1469598103934665603ull;
    for (float v : out) {
        std::uint32_t bits = 0U;
        std::memcpy(&bits, &v, sizeof(bits));
        h ^= bits;
        h *= 1099511628211ull;
    }
    return h;
}

int main(int argc, char** argv) {
    int width = argc > 1 ? std::atoi(argv[1]) : 1920;
    int height = argc > 2 ? std::atoi(argv[2]) : 1080;
    const std::string mode = argc > 3 ? argv[3] : "mono";
    _putenv_s("LENSDIFF_TIMING", "1");
    _putenv_s("LENSDIFF_LOG_FILE", "field_harness.log");
    std::printf("field harness: %dx%d mode=%s\n", width, height, mode.c_str());

    const std::vector<float> src = makeSource(width, height);
    std::string paramsMode = mode;
    if (mode == "prismy-check" || mode == "prismy-stats" || mode == "psf-accum-check" ||
        mode == "zone-accum-check" || mode == "psf-trim-check" || mode == "ref-psf-check" ||
        mode == "psf-finalize-check" || mode == "fused-conv-check" ||
        mode == "lazy-bins-check" || mode == "per-slice-check" || mode == "prismy-bench" ||
        mode == "edit-profile" || mode == "dump-prismy" || mode == "split-bench" ||
        mode == "split-repeat" || mode == "split-fused-check" ||
        mode == "stability-stress" || mode == "cuda-concurrent") {
        paramsMode = "prismy";
    }
    if (mode == "imperfection-stats" || mode == "imperfection-effect" || mode == "imperfection-effect-aug" ||
        mode == "imperfection-mask" || mode == "arrow-stats" ||
        mode == "fogy-stats" || mode == "fogy-check" || mode == "fogy-scattercheck" ||
        mode == "defocus-sweep" || mode == "fogy-defocus-sweep") {
        paramsMode = (mode == "arrow-stats") ? "arrow" :
            ((mode == "fogy-stats" || mode == "fogy-check" || mode == "fogy-scattercheck" ||
              mode == "fogy-defocus-sweep") ? "fogy" : "imperfection");
    }
    LensDiffParams params = makeParams(width, height, paramsMode);
    if (mode == "imperfection-effect") params.debugView = LensDiffDebugView::Effect;
    else if (mode == "imperfection-effect-aug") {
        params.debugView = LensDiffDebugView::Effect;
        params.energyMode = LensDiffEnergyMode::Augment;
    } else if (mode == "imperfection-mask") params.debugView = LensDiffDebugView::Selection;

    if (mode == "cuda-concurrent") {
        _putenv_s("LENSDIFF_TIMING", "0");
        std::vector<float> basePhysical;
        std::vector<float> baseSplit;
        double baseMs = 0.0;
        {
            LensDiffPsfBankCache baseCache {};
            LensDiffParams p = makeParams(width, height, "prismy");
            if (!renderOnce(src, width, height, p, baseCache, basePhysical, &baseMs)) return 1;
            LensDiffParams sp = p;
            sp.lookMode = LensDiffLookMode::Split;
            sp.coreGain = 1.0;
            sp.structureGain = 1.0;
            if (!renderOnce(src, width, height, sp, baseCache, baseSplit, &baseMs)) return 1;
        }
        std::atomic<int> failures {0};
        std::atomic<int> ready {0};
        std::vector<float> outputs[2];
        std::vector<std::thread> workers;
        for (int t = 0; t < 2; ++t) {
            workers.emplace_back([&, t]() {
                LensDiffPsfBankCache cache {};
                LensDiffParams p = makeParams(width, height, "prismy");
                if (t == 1) {
                    p.lookMode = LensDiffLookMode::Split;
                    p.coreGain = 1.0;
                    p.structureGain = 1.0;
                }
                std::vector<float> out;
                double ms = 0.0;
                ready.fetch_add(1);
                while (ready.load() < 2) {
                    std::this_thread::yield();
                }
                for (int i = 0; i < 12; ++i) {
                    if (!renderOnce(src, width, height, p, cache, out, &ms)) {
                        failures.fetch_add(1);
                        return;
                    }
                    if (!(i & 1) && t == 1) {
                        p.coreGain = (p.coreGain > 1.0) ? 1.0 : 1.15;
                    }
                }
                outputs[t] = std::move(out);
            });
        }
        for (auto& worker : workers) {
            worker.join();
        }
        auto verify = [&](const std::vector<float>& a, const std::vector<float>& b,
                          const char* label) {
            if (a.size() != b.size()) {
                std::printf("cuda concurrent %s: size mismatch\n", label);
                failures.fetch_add(1);
                return;
            }
            double maxAbs = 0.0;
            for (std::size_t i = 0; i < a.size(); ++i) {
                maxAbs = std::max(maxAbs, std::abs(static_cast<double>(a[i]) - static_cast<double>(b[i])));
            }
            std::printf("cuda concurrent %s: maxAbs=%.9g\n", label, maxAbs);
            if (maxAbs > 1e-5) {
                failures.fetch_add(1);
            }
        };
        verify(outputs[0], basePhysical, "physical");
        verify(outputs[1], baseSplit, "split");
        std::printf("cuda concurrent stress: failures=%d\n", failures.load());
        return failures.load() == 0 ? 0 : 1;
    }

    if (mode == "imperfection-pathcheck") {
        // Same preset, old per-bin C2C global path vs batched stable path.
        LensDiffPsfBankCache cache {};
        std::vector<float> oldOut, newOut;
        double oldMs = 0.0, newMs = 0.0;
        _putenv_s("LENSDIFF_CUDA_OLD_GLOBAL_PATH", "1");
        if (!renderOnce(src, width, height, makeParams(width, height, "imperfection"), cache, oldOut, &oldMs)) return 1;
        if (!renderOnce(src, width, height, makeParams(width, height, "imperfection"), cache, oldOut, &oldMs)) return 1;
        _putenv_s("LENSDIFF_CUDA_OLD_GLOBAL_PATH", "0");
        if (!renderOnce(src, width, height, makeParams(width, height, "imperfection"), cache, newOut, &newMs)) return 1;
        if (!renderOnce(src, width, height, makeParams(width, height, "imperfection"), cache, newOut, &newMs)) return 1;
        compare(oldOut, newOut, "old-global vs batched-global");
        std::printf("old global (warm): %.2f ms -> %.1f fps\n", oldMs, 1000.0 / oldMs);
        std::printf("batched global (warm): %.2f ms -> %.1f fps\n", newMs, 1000.0 / newMs);
        return 0;
    }
    if (mode == "imperfection-r2ccheck") {
        // Same preset, VkFFT R2C vs C2C spectral paths.
        LensDiffPsfBankCache cache {};
        std::vector<float> r2cOut, c2cOut;
        double ms = 0.0;
        _putenv_s("LENSDIFF_CUDA_VKFFT_R2C", "1");
        if (!renderOnce(src, width, height, makeParams(width, height, "imperfection"), cache, r2cOut, &ms)) return 1;
        _putenv_s("LENSDIFF_CUDA_VKFFT_R2C", "0");
        if (!renderOnce(src, width, height, makeParams(width, height, "imperfection"), cache, c2cOut, &ms)) return 1;
        compare(r2cOut, c2cOut, "vkfft-r2c vs c2c");
        return 0;
    }
    if (mode == "imperfection-fftcheck") {
        // Same preset, VkFFT R2C vs cuFFT R2C spectral paths. Warm the GPU
        // clocks first so both backends are measured in the same state.
        LensDiffPsfBankCache cache {};
        std::vector<float> vkOut, cuOut;
        double ms = 0.0;
        _putenv_s("LENSDIFF_CUDA_FFT_BACKEND", "vkfft");
        for (int i = 0; i < 5; ++i) {
            if (!renderOnce(src, width, height, makeParams(width, height, "imperfection"), cache, vkOut, &ms)) return 1;
        }
        double vkBest = 1e9;
        for (int i = 0; i < 3; ++i) {
            if (!renderOnce(src, width, height, makeParams(width, height, "imperfection"), cache, vkOut, &ms)) return 1;
            vkBest = std::min(vkBest, ms);
        }
        _putenv_s("LENSDIFF_CUDA_FFT_BACKEND", "cufft");
        for (int i = 0; i < 3; ++i) {
            if (!renderOnce(src, width, height, makeParams(width, height, "imperfection"), cache, cuOut, &ms)) return 1;
        }
        double cuBest = 1e9;
        for (int i = 0; i < 3; ++i) {
            if (!renderOnce(src, width, height, makeParams(width, height, "imperfection"), cache, cuOut, &ms)) return 1;
            cuBest = std::min(cuBest, ms);
        }
        std::printf("vkfft r2c (warm): %.2f ms -> %.1f fps\n", vkBest, 1000.0 / vkBest);
        std::printf("cufft r2c (warm): %.2f ms -> %.1f fps\n", cuBest, 1000.0 / cuBest);
        compare(cuOut, vkOut, "cufft-r2c vs vkfft-r2c");
        return 0;
    }
    if (mode == "imperfection-scattercheck") {
        // Same preset, scatter via spatial blur vs FFT convolution.
        LensDiffPsfBankCache cache {};
        std::vector<float> spatialOut, fftOut;
        double ms = 0.0;
        _putenv_s("LENSDIFF_CUDA_SCATTER_SPATIAL", "1");
        if (!renderOnce(src, width, height, makeParams(width, height, "imperfection"), cache, spatialOut, &ms)) return 1;
        _putenv_s("LENSDIFF_CUDA_SCATTER_SPATIAL", "0");
        if (!renderOnce(src, width, height, makeParams(width, height, "imperfection"), cache, fftOut, &ms)) return 1;
        compare(spatialOut, fftOut, "spatial-scatter vs fft-scatter");
        return 0;
    }
    if (mode == "defocus-sweep" || mode == "fogy-defocus-sweep") {
        LensDiffPsfBankCache cache {};
        std::vector<float> out;
        double ms = 0.0;
        const std::string preset = mode == "fogy-defocus-sweep" ? "fogy" : "imperfection";
        const float values[9] = {0.00f, 0.10f, 0.20f, 0.30f, 0.40f, 0.30f, 0.20f, 0.10f, 0.00f};
        std::vector<std::uint64_t> hashes(9, 0);
        std::vector<double> diffs(9, 0.0);
        std::vector<double> areas(9, 0.0);
        for (int i = 0; i < 9; ++i) {
            LensDiffParams params = makeParams(width, height, preset);
            params.phaseDefocus = values[i];
            if (!renderOnce(src, width, height, params, cache, out, &ms)) return 1;
            std::uint64_t h = 1469598103934665603ull;
            double sum = 0.0;
            std::size_t affected = 0;
            const std::size_t pixels = out.size() / 4U;
            for (std::size_t p = 0; p < pixels; ++p) {
                bool hit = false;
                for (int c = 0; c < 3; ++c) {
                    const std::size_t j = p * 4U + static_cast<std::size_t>(c);
                    const double d = std::abs(static_cast<double>(out[j]) - static_cast<double>(src[j]));
                    sum += d;
                    if (d > 1e-3) hit = true;
                    if ((p * 3U + static_cast<std::size_t>(c)) % 127U == 0) {
                        std::uint32_t bits = 0U;
                        std::memcpy(&bits, &out[j], sizeof(bits));
                        h ^= bits;
                        h *= 1099511628211ull;
                    }
                }
                if (hit) ++affected;
            }
            hashes[static_cast<std::size_t>(i)] = h;
            diffs[static_cast<std::size_t>(i)] = sum / static_cast<double>(pixels * 3U);
            areas[static_cast<std::size_t>(i)] = 100.0 * static_cast<double>(affected) / static_cast<double>(pixels);
            std::printf("defocus %.2f: ms=%.2f meanAbs=%.6f area=%.2f%% hash=%016llx\n",
                        values[i], ms, diffs[static_cast<std::size_t>(i)],
                        areas[static_cast<std::size_t>(i)],
                        static_cast<unsigned long long>(h));
        }
        for (int i = 0; i < 4; ++i) {
            const int mirror = 8 - i;
            std::printf("mirror %d->%d: match=%s diff=%.6f areaDiff=%.3f%%\n",
                        i, mirror, hashes[static_cast<std::size_t>(i)] == hashes[static_cast<std::size_t>(mirror)] ? "yes" : "NO",
                        std::abs(diffs[static_cast<std::size_t>(i)] - diffs[static_cast<std::size_t>(mirror)]),
                        std::abs(areas[static_cast<std::size_t>(i)] - areas[static_cast<std::size_t>(mirror)]));
        }
        return 0;
    }
    if (mode == "fogy-scattercheck") {
        LensDiffPsfBankCache cache {};
        std::vector<float> spatialOut, fftOut;
        double ms = 0.0;
        _putenv_s("LENSDIFF_CUDA_SCATTER_SPATIAL", "1");
        for (int i = 0; i < 2; ++i) {
            if (!renderOnce(src, width, height, makeParams(width, height, "fogy"), cache, spatialOut, &ms)) return 1;
        }
        _putenv_s("LENSDIFF_CUDA_SCATTER_SPATIAL", "0");
        for (int i = 0; i < 2; ++i) {
            if (!renderOnce(src, width, height, makeParams(width, height, "fogy"), cache, fftOut, &ms)) return 1;
        }
        compare(spatialOut, fftOut, "fogy spatial-scatter vs fft-scatter");
        return 0;
    }
    if (mode == "fogy-check") {
        LensDiffPsfBankCache cache {};
        std::vector<float> r2cOut, oldOut;
        double r2cMs = 0.0, oldMs = 0.0;
        _putenv_s("LENSDIFF_CUDA_VKFFT_R2C", "1");
        for (int i = 0; i < 2; ++i) {
            if (!renderOnce(src, width, height, makeParams(width, height, "fogy"), cache, r2cOut, &r2cMs)) return 1;
        }
        _putenv_s("LENSDIFF_CUDA_VKFFT_R2C", "0");
        for (int i = 0; i < 2; ++i) {
            if (!renderOnce(src, width, height, makeParams(width, height, "fogy"), cache, oldOut, &oldMs)) return 1;
        }
        compare(r2cOut, oldOut, "mono-r2c vs mono-c2c");
        std::printf("mono-r2c warm: %.2f ms -> %.1f fps\n", r2cMs, 1000.0 / r2cMs);
        std::printf("mono-c2c warm: %.2f ms -> %.1f fps\n", oldMs, 1000.0 / oldMs);
        return 0;
    }
    if (mode == "imperfection-stats" || mode == "arrow-stats" || mode == "fogy-stats" ||
        mode == "prismy-stats" ||
        mode == "imperfection-effect" || mode == "imperfection-effect-aug" || mode == "imperfection-mask") {
        LensDiffPsfBankCache cache {};
        std::vector<float> out;
        double ms = 0.0;
        for (int i = 0; i < 3; ++i) {
            if (!renderOnce(src, width, height, params, cache, out, &ms)) return 1;
        }
        printEffectStats(src, out, mode.c_str());
        std::printf("%s (warm): %.2f ms -> %.1f fps hash=%016llx\n", mode.c_str(), ms, 1000.0 / ms,
                    static_cast<unsigned long long>(outputHash(out)));
        return 0;
    }
    if (mode == "psf-accum-check") {
        LensDiffPsfBankCache oldCache {};
        LensDiffPsfBankCache newCache {};
        std::vector<float> oldOut, newOut;
        double oldMs = 0.0, newMs = 0.0;
        _putenv_s("LENSDIFF_PSF_LEGACY_ACCUM", "1");
        for (int i = 0; i < 3; ++i) {
            if (!renderOnce(src, width, height, params, oldCache, oldOut, &oldMs)) return 1;
        }
        _putenv_s("LENSDIFF_PSF_LEGACY_ACCUM", "0");
        for (int i = 0; i < 3; ++i) {
            if (!renderOnce(src, width, height, params, newCache, newOut, &newMs)) return 1;
        }
        compare(oldOut, newOut, "legacy accumulators vs shared accumulators");
        std::printf("old=%.2f ms new=%.2f ms\n", oldMs, newMs);
        return 0;
    }
    if (mode == "zone-accum-check") {
        LensDiffPsfBankCache cache {};
        std::vector<float> oldOut, newOut;
        double oldMs = 0.0, newMs = 0.0;
        _putenv_s("LENSDIFF_CUDA_LEGACY_ZONE_ACCUM", "1");
        for (int i = 0; i < 2; ++i) {
            if (!renderOnce(src, width, height, params, cache, oldOut, &oldMs)) return 1;
        }
        double oldBest = oldMs;
        for (int i = 0; i < 3; ++i) {
            if (!renderOnce(src, width, height, params, cache, oldOut, &oldMs)) return 1;
            oldBest = std::min(oldBest, oldMs);
        }
        _putenv_s("LENSDIFF_CUDA_LEGACY_ZONE_ACCUM", "0");
        double newBest = 1e9;
        for (int i = 0; i < 5; ++i) {
            if (!renderOnce(src, width, height, params, cache, newOut, &newMs)) return 1;
            if (i >= 1) newBest = std::min(newBest, newMs);
        }
        compare(oldOut, newOut, "legacy zone accumulate vs fused");
        std::printf("old best=%.2f ms new best=%.2f ms\n", oldBest, newBest);
        return 0;
    }
    if (mode == "psf-trim-check") {
        LensDiffPsfBankCache fullCache {};
        LensDiffPsfBankCache trimCache {};
        std::vector<float> fullOut, trimOut;
        double ms = 0.0;
        _putenv_s("LENSDIFF_PSF_FULL_BINS", "1");
        for (int i = 0; i < 3; ++i) {
            if (!renderOnce(src, width, height, params, fullCache, fullOut, &ms)) return 1;
        }
        _putenv_s("LENSDIFF_PSF_FULL_BINS", "0");
        for (int i = 0; i < 3; ++i) {
            if (!renderOnce(src, width, height, params, trimCache, trimOut, &ms)) return 1;
        }
        compare(fullOut, trimOut, "full bins vs trimmed bins");
        if (!MaterializeLensDiffCudaPsfBanks(fullCache) || !MaterializeLensDiffCudaPsfBanks(trimCache)) return 1;
        std::printf("full bins=%zu/%zu/%zu trimmed=%zu/%zu/%zu\n",
                    fullCache.bins.front().core.values.size(),
                    fullCache.bins.front().full.values.size(),
                    fullCache.bins.front().structure.values.size(),
                    trimCache.bins.front().core.values.size(),
                    trimCache.bins.front().full.values.size(),
                    trimCache.bins.front().structure.values.size());
        return 0;
    }
    if (mode == "psf-finalize-check") {
        LensDiffPsfBankCache batchedCache {};
        LensDiffPsfBankCache legacyCache {};
        std::vector<float> batchedOut, legacyOut;
        double batchedMs = 0.0, legacyMs = 0.0;
        _putenv_s("LENSDIFF_CUDA_LEGACY_PSF_FINALIZE", "0");
        for (int i = 0; i < 3; ++i) {
            if (!renderOnce(src, width, height, params, batchedCache, batchedOut, &batchedMs)) return 1;
        }
        _putenv_s("LENSDIFF_CUDA_LEGACY_PSF_FINALIZE", "1");
        for (int i = 0; i < 3; ++i) {
            if (!renderOnce(src, width, height, params, legacyCache, legacyOut, &legacyMs)) return 1;
        }
        _putenv_s("LENSDIFF_CUDA_LEGACY_PSF_FINALIZE", "0");
        compare(legacyOut, batchedOut, "legacy finalize vs batched finalize");
        std::printf("batched=%.2f ms legacy=%.2f ms\n", batchedMs, legacyMs);
        return 0;
    }
    if (mode == "dump-prismy") {
        LensDiffPsfBankCache cache {};
        std::vector<float> out;
        double ms = 0.0;
        for (int i = 0; i < 3; ++i) {
            if (!renderOnce(src, width, height, params, cache, out, &ms)) return 1;
        }
        const char* path = argc > 4 ? argv[4] : "prismy_out.f32";
        std::ofstream file(path, std::ios::binary | std::ios::trunc);
        if (!file) { std::printf("cannot write %s\n", path); return 1; }
        file.write(reinterpret_cast<const char*>(out.data()),
                   static_cast<std::streamsize>(out.size() * sizeof(float)));
        std::printf("dump-prismy: %.2f ms -> %s\n", ms, path);
        return 0;
    }
    if (mode == "edit-profile") {
        LensDiffPsfBankCache cache {};
        std::vector<float> out;
        double ms = 0.0;
        for (int i = 0; i < 3; ++i) {
            if (!renderOnce(src, width, height, params, cache, out, &ms)) return 1;
        }
        LensDiffParams edited = params;
        edited.phaseDefocus += 0.05;
        if (!renderOnce(src, width, height, edited, cache, out, &ms)) return 1;
        std::printf("edit-profile: %.2f ms\n", ms);
        return 0;
    }
    if (mode == "prismy-bench") {
        LensDiffPsfBankCache cache {};
        std::vector<float> out;
        double ms = 0.0;
        for (int i = 0; i < 5; ++i) {
            if (!renderOnce(src, width, height, params, cache, out, &ms)) return 1;
        }
        std::vector<double> times;
        times.reserve(20);
        for (int i = 0; i < 20; ++i) {
            if (!renderOnce(src, width, height, params, cache, out, &ms)) return 1;
            times.push_back(ms);
        }
        std::vector<double> sorted = times;
        std::sort(sorted.begin(), sorted.end());
        double last10 = 0.0;
        for (int i = 10; i < 20; ++i) last10 += times[static_cast<std::size_t>(i)];
        last10 /= 10.0;
        std::printf("prismy-bench: min=%.2f med=%.2f p90=%.2f last10avg=%.2f ms\n",
                    sorted.front(), sorted[10], sorted[18], last10);
        for (std::size_t i = 0; i < times.size(); ++i) {
            std::printf(" %5.2f", times[i]);
            if ((i + 1) % 10 == 0) std::printf("\n");
        }
        return 0;
    }
    if (mode == "lazy-bins-check") {
        LensDiffPsfBankCache lazyCache {};
        LensDiffPsfBankCache eagerCache {};
        std::vector<float> lazyOut, eagerOut;
        double lazyMs = 0.0, eagerMs = 0.0;
        _putenv_s("LENSDIFF_CUDA_LAZY_HOST_BINS", "1");
        for (int i = 0; i < 3; ++i) {
            if (!renderOnce(src, width, height, params, lazyCache, lazyOut, &lazyMs)) return 1;
        }
        const bool deferredBeforeMaterialize = lazyCache.hostBinsDeferred;
        _putenv_s("LENSDIFF_CUDA_LAZY_HOST_BINS", "0");
        for (int i = 0; i < 3; ++i) {
            if (!renderOnce(src, width, height, params, eagerCache, eagerOut, &eagerMs)) return 1;
        }
        _putenv_s("LENSDIFF_CUDA_LAZY_HOST_BINS", "");
        compare(eagerOut, lazyOut, "eager host bins vs lazy device bins");
        if (!MaterializeLensDiffCudaPsfBanks(lazyCache) ||
            !MaterializeLensDiffCudaPsfBanks(eagerCache)) return 1;
        float maxKernelDiff = 0.0f;
        for (std::size_t z = 0; z < lazyCache.fieldZones.size() && z < eagerCache.fieldZones.size(); ++z) {
            const auto& lb = lazyCache.fieldZones[z].bins;
            const auto& eb = eagerCache.fieldZones[z].bins;
            for (std::size_t b = 0; b < lb.size() && b < eb.size(); ++b) {
                const auto& lv = lb[b].full.values;
                const auto& ev = eb[b].full.values;
                if (lv.size() != ev.size()) { std::printf("kernel size mismatch\n"); return 1; }
                for (std::size_t i = 0; i < lv.size(); ++i) {
                    maxKernelDiff = std::max(maxKernelDiff, std::abs(lv[i] - ev[i]));
                }
            }
        }
        std::printf("lazy check: deferredBefore=%d deferredAfter=%d eagerDeferred=%d kernelMaxAbs=%.9g\n",
                    deferredBeforeMaterialize ? 1 : 0,
                    lazyCache.hostBinsDeferred ? 1 : 0,
                    eagerCache.hostBinsDeferred ? 1 : 0,
                    static_cast<double>(maxKernelDiff));
        std::printf("eager=%.2f ms lazy=%.2f ms\n", eagerMs, lazyMs);
        return 0;
    }
    if (mode == "fused-conv-check") {
        LensDiffPsfBankCache baseCache {};
        LensDiffPsfBankCache fusedCache {};
        std::vector<float> baseOut, fusedOut;
        double baseMs = 0.0, fusedMs = 0.0;
        _putenv_s("LENSDIFF_CUDA_VKFFT_FUSED_CONV", "0");
        for (int i = 0; i < 3; ++i) {
            if (!renderOnce(src, width, height, params, baseCache, baseOut, &baseMs)) return 1;
        }
        _putenv_s("LENSDIFF_CUDA_VKFFT_FUSED_CONV", "1");
        for (int i = 0; i < 3; ++i) {
            if (!renderOnce(src, width, height, params, fusedCache, fusedOut, &fusedMs)) return 1;
        }
        _putenv_s("LENSDIFF_CUDA_VKFFT_FUSED_CONV", "0");
        compare(baseOut, fusedOut, "fused vkfft convolution vs separate multiply+inverse");
        std::printf("base=%.2f ms fused=%.2f ms\n", baseMs, fusedMs);
        return 0;
    }
    if (mode == "stability-stress") {
        auto printMem = [&](const char* label) -> std::size_t {
            std::size_t freeBytes = 0;
            std::size_t totalBytes = 0;
            if (cudaMemGetInfo(&freeBytes, &totalBytes) != cudaSuccess) {
                std::printf("[gpu-mem] %-28s query failed\n", label);
                return 0;
            }
            std::printf("[gpu-mem] %-28s used=%.1f MiB free=%.1f MiB total=%.1f MiB\n",
                        label, (totalBytes - freeBytes) / 1048576.0,
                        freeBytes / 1048576.0, totalBytes / 1048576.0);
            return freeBytes;
        };
        LensDiffPsfBankCache cache {};
        std::vector<float> out, basePhysical, baseSplit;
        double ms = 0.0;
        for (int i = 0; i < 3; ++i) {
            if (!renderOnce(src, width, height, params, cache, out, &ms)) return 1;
        }
        if (!renderOnce(src, width, height, params, cache, basePhysical, &ms)) return 1;
        const std::size_t physicalWarmFree = printMem("physical warm");
        for (int i = 0; i < 30; ++i) {
            if (!renderOnce(src, width, height, params, cache, out, &ms)) return 1;
        }
        const std::size_t physicalStressFree = printMem("physical x30");
        if (!renderOnce(src, width, height, params, cache, out, &ms)) return 1;
        compare(basePhysical, out, "physical repeat");

        LensDiffParams split = params;
        split.lookMode = LensDiffLookMode::Split;
        split.coreGain = 1.0;
        split.structureGain = 1.0;
        split.coreShoulder = 0.0;
        split.structureShoulder = 0.0;
        if (!renderOnce(src, width, height, split, cache, out, &ms)) return 1;
        for (int i = 0; i < 3; ++i) {
            if (!renderOnce(src, width, height, split, cache, out, &ms)) return 1;
        }
        if (!renderOnce(src, width, height, split, cache, baseSplit, &ms)) return 1;
        const std::size_t splitWarmFree = printMem("split warm");
        for (int i = 0; i < 30; ++i) {
            if (!renderOnce(src, width, height, split, cache, out, &ms)) return 1;
        }
        const std::size_t splitStressFree = printMem("split x30");
        if (!renderOnce(src, width, height, split, cache, out, &ms)) return 1;
        compare(baseSplit, out, "split repeat");

        // Split parameter edits (should not rebuild PSF or grow caches).
        for (int i = 0; i < 15; ++i) {
            LensDiffParams edited = split;
            edited.coreGain = (i % 2 == 0) ? 1.25 : 0.85;
            edited.structureGain = (i % 2 == 0) ? 0.75 : 1.1;
            edited.coreShoulder = (i % 3 == 0) ? 0.5 : 0.0;
            edited.structureShoulder = (i % 4 == 0) ? 0.25 : 0.0;
            if (!renderOnce(src, width, height, edited, cache, out, &ms)) return 1;
        }
        if (!renderOnce(src, width, height, split, cache, out, &ms)) return 1;
        compare(baseSplit, out, "split repeat after edits");
        const std::size_t afterEditsFree = printMem("split after 15 edits");

        // Toggle fused/rollback paths with same cache.
        for (int i = 0; i < 12; ++i) {
            _putenv_s("LENSDIFF_CUDA_SPLIT_FUSED", "0");
            if (!renderOnce(src, width, height, split, cache, out, &ms)) return 1;
            _putenv_s("LENSDIFF_CUDA_SPLIT_FUSED", "1");
            if (!renderOnce(src, width, height, split, cache, out, &ms)) return 1;
            if (i == 3) printMem("split after 4 toggle cycles");
            if (i == 7) printMem("split after 8 toggle cycles");
        }
        _putenv_s("LENSDIFF_CUDA_SPLIT_FUSED", "");
        compare(baseSplit, out, "split repeat after fused toggle");
        const std::size_t afterToggleFree = printMem("split after 12 toggle cycles");

        // Unique optics sweeps (PSF rebuilds) and restore.
        for (int i = 0; i < 24; ++i) {
            LensDiffParams edited = split;
            edited.phaseDefocus += 0.015f * static_cast<float>(i + 1);
            edited.diffractionScalePx += 0.12f * static_cast<float>((i % 7) + 1);
            if (!renderOnce(src, width, height, edited, cache, out, &ms)) return 1;
            if (i == 7) printMem("split after 8 unique optics");
            if (i == 15) printMem("split after 16 unique optics");
        }
        if (!renderOnce(src, width, height, split, cache, out, &ms)) return 1;
        compare(baseSplit, out, "split repeat after optics sweep");
        const std::size_t afterSweepFree = printMem("split after 24 unique optics");

        // Constrained complex budget then restore default.
        _putenv_s("LENSDIFF_CUDA_COMPLEX_SCRATCH_MB", "2048");
        for (int i = 0; i < 3; ++i) {
            if (!renderOnce(src, width, height, split, cache, out, &ms)) return 1;
        }
        printMem("split complex budget 2048");
        _putenv_s("LENSDIFF_CUDA_COMPLEX_SCRATCH_MB", "5120");
        for (int i = 0; i < 3; ++i) {
            if (!renderOnce(src, width, height, split, cache, out, &ms)) return 1;
        }
        compare(baseSplit, out, "split repeat after budget restore");
        const std::size_t finalFree = printMem("split budget restored 5120");
        std::printf("memory deltas MiB: physical=%.1f split=%.1f edits=%.1f toggles=%.1f sweep=%.1f final=%.1f\n",
                    (static_cast<double>(physicalWarmFree) - static_cast<double>(physicalStressFree)) / 1048576.0,
                    (static_cast<double>(splitWarmFree) - static_cast<double>(splitStressFree)) / 1048576.0,
                    (static_cast<double>(splitWarmFree) - static_cast<double>(afterEditsFree)) / 1048576.0,
                    (static_cast<double>(splitWarmFree) - static_cast<double>(afterToggleFree)) / 1048576.0,
                    (static_cast<double>(splitWarmFree) - static_cast<double>(afterSweepFree)) / 1048576.0,
                    (static_cast<double>(splitWarmFree) - static_cast<double>(finalFree)) / 1048576.0);
        return 0;
    }
    if (mode == "split-fused-check") {
        LensDiffPsfBankCache cache {};
        std::vector<float> oldOut, fusedOut;
        double oldMs = 0.0, fusedMs = 0.0;
        auto checkPair = [&](const LensDiffParams& splitParams, const char* label) {
            _putenv_s("LENSDIFF_CUDA_SPLIT_FUSED", "0");
            for (int i = 0; i < 2; ++i) {
                if (!renderOnce(src, width, height, splitParams, cache, oldOut, &oldMs)) return false;
            }
            _putenv_s("LENSDIFF_CUDA_SPLIT_FUSED", "1");
            for (int i = 0; i < 2; ++i) {
                if (!renderOnce(src, width, height, splitParams, cache, fusedOut, &fusedMs)) return false;
            }
            compare(oldOut, fusedOut, label);
            std::printf("%s old=%.2f ms fused=%.2f ms\n", label, oldMs, fusedMs);
            return true;
        };
        LensDiffParams split = params;
        split.lookMode = LensDiffLookMode::Split;
        split.coreGain = 1.0;
        split.structureGain = 1.0;
        split.coreShoulder = 0.0;
        split.structureShoulder = 0.0;
        if (!checkPair(split, "split fused vs old (defaults)")) return 1;
        split.coreGain = 1.25;
        split.structureGain = 0.75;
        split.coreShoulder = 0.5;
        split.structureShoulder = 0.25;
        if (!checkPair(split, "split fused vs old (gains+shoulders)")) return 1;
        _putenv_s("LENSDIFF_CUDA_SPLIT_FUSED", "");
        return 0;
    }
    if (mode == "split-repeat") {
        LensDiffPsfBankCache cache {};
        std::vector<float> outA, outB;
        double ms = 0.0;
        LensDiffParams split = params;
        split.lookMode = LensDiffLookMode::Split;
        split.coreGain = 1.0;
        split.structureGain = 1.0;
        split.coreShoulder = 0.0;
        split.structureShoulder = 0.0;
        for (int i = 0; i < 3; ++i) {
            if (!renderOnce(src, width, height, split, cache, outA, &ms)) return 1;
        }
        for (int i = 0; i < 30; ++i) {
            if (!renderOnce(src, width, height, split, cache, outA, &ms)) return 1;
            std::printf("split frame %2d: %.2f ms hash=%016llx\n", i, ms,
                        static_cast<unsigned long long>(outputHash(outA)));
        }
        if (!renderOnce(src, width, height, split, cache, outB, &ms)) return 1;
        compare(outA, outB, "split repeat");
        return 0;
    }
    if (mode == "split-bench") {
        LensDiffPsfBankCache cache {};
        std::vector<float> out;
        double ms = 0.0;
        auto bench = [&](const LensDiffParams& p, const char* label, int frames) {
            for (int i = 0; i < 5; ++i) {
                if (!renderOnce(src, width, height, p, cache, out, &ms)) return false;
            }
            std::vector<double> times;
            times.reserve(static_cast<std::size_t>(frames));
            for (int i = 0; i < frames; ++i) {
                if (!renderOnce(src, width, height, p, cache, out, &ms)) return false;
                times.push_back(ms);
            }
            std::sort(times.begin(), times.end());
            std::printf("%s: min=%.2f med=%.2f p90=%.2f ms\n", label, times.front(),
                        times[times.size() / 2], times[times.size() * 9 / 10]);
            return true;
        };
        if (!bench(params, "physical", 15)) return 1;

        LensDiffParams split = params;
        split.lookMode = LensDiffLookMode::Split;
        split.coreGain = 1.0;
        split.structureGain = 1.0;
        split.coreShoulder = 0.0;
        split.structureShoulder = 0.0;
        double switchMs = 0.0;
        if (!renderOnce(src, width, height, split, cache, out, &switchMs)) return 1;
        std::printf("split first switch (includes PSF cache rebuild): %.2f ms hash=%016llx\n",
                    switchMs, static_cast<unsigned long long>(outputHash(out)));
        if (!bench(split, "split steady", 15)) return 1;

        auto edit = [&](const char* label, const LensDiffParams& edited) {
            double editMs = 0.0;
            if (!renderOnce(src, width, height, edited, cache, out, &editMs)) return false;
            std::printf("[split-edit] %-26s %8.2f ms hash=%016llx\n", label, editMs,
                        static_cast<unsigned long long>(outputHash(out)));
            return true;
        };
        auto restore = [&](const char* label) {
            return edit(label, split);
        };
        LensDiffParams edited = split;
        edited.coreGain = 1.25;
        if (!edit("coreGain 1.00->1.25", edited)) return 1;
        if (!restore("coreGain back")) return 1;
        edited = split;
        edited.structureGain = 1.25;
        if (!edit("structureGain 1.00->1.25", edited)) return 1;
        if (!restore("structureGain back")) return 1;
        edited = split;
        edited.coreShoulder = 0.5;
        if (!edit("coreShoulder 0->0.5", edited)) return 1;
        if (!restore("coreShoulder back")) return 1;
        edited = split;
        edited.structureShoulder = 0.5;
        if (!edit("structureShoulder 0->0.5", edited)) return 1;
        if (!restore("structureShoulder back")) return 1;
        LensDiffParams bothShoulders = split;
        bothShoulders.coreShoulder = 0.5;
        bothShoulders.structureShoulder = 0.5;
        if (!bench(bothShoulders, "split steady shoulders=0.5", 10)) return 1;

        double physicalBackMs = 0.0;
        if (!renderOnce(src, width, height, params, cache, out, &physicalBackMs)) return 1;
        std::printf("physical back from split: %.2f ms\n", physicalBackMs);
        return 0;
    }
    if (mode == "per-slice-check" || mode == "per-slice-mono-check") {
        const bool mono = mode == "per-slice-mono-check";
        const LensDiffParams checkParams = mono ? makeParams(width, height, "fogy") : params;
        LensDiffPsfBankCache sharedCache {};
        std::vector<float> batchOut, perOut;
        double batchMs = 0.0, perMs = 0.0;
        _putenv_s("LENSDIFF_CUDA_VKFFT_R2C_PER_SLICE", "0");
        for (int i = 0; i < 3; ++i) {
            if (!renderOnce(src, width, height, checkParams, sharedCache, batchOut, &batchMs)) return 1;
        }
        _putenv_s("LENSDIFF_CUDA_VKFFT_R2C_PER_SLICE", "1");
        for (int i = 0; i < 3; ++i) {
            if (!renderOnce(src, width, height, checkParams, sharedCache, perOut, &perMs)) return 1;
        }
        _putenv_s("LENSDIFF_CUDA_VKFFT_R2C_PER_SLICE", "");
        compare(batchOut, perOut, mono ? "batched vs per-slice R2C (mono)" : "batched vs per-slice R2C");
        std::printf("batched=%.2f ms perSlice=%.2f ms\n", batchMs, perMs);
        return 0;
    }
    if (mode == "radius-fps") {
        LensDiffParams tuned = makeParams(width, height, "prismy");
        tuned.maxKernelRadiusPx = argc > 4 ? std::atof(argv[4]) : 17.7777777777778;
        if (argc > 5) {
            tuned.pupilResolution = std::atoi(argv[5]);
        }
        std::printf("radius=%g pupil=%d\n", tuned.maxKernelRadiusPx, tuned.pupilResolution);
        LensDiffPsfBankCache cache {};
        std::vector<float> out;
        double ms = 0.0;
        for (int i = 0; i < 2; ++i) {
            if (!renderOnce(src, width, height, tuned, cache, out, &ms)) return 1;
        }
        std::printf("warm0 %.2f ms\n", ms);
        for (int i = 0; i < 10; ++i) {
            if (!renderOnce(src, width, height, tuned, cache, out, &ms)) return 1;
            std::printf("warm%d %.2f ms\n", i + 1, ms);
        }
        return 0;
    }
    if (mode == "ref-psf-check") {
        LensDiffPsfBankCache cpuCache {};
        LensDiffPsfBankCache gpuCache {};
        std::vector<float> cpuOut, gpuOut;
        double cpuMs = 0.0, gpuMs = 0.0;
        _putenv_s("LENSDIFF_CUDA_CPU_REF_PSF", "1");
        for (int i = 0; i < 3; ++i) {
            if (!renderOnce(src, width, height, params, cpuCache, cpuOut, &cpuMs)) return 1;
        }
        _putenv_s("LENSDIFF_CUDA_CPU_REF_PSF", "");
        for (int i = 0; i < 3; ++i) {
            if (!renderOnce(src, width, height, params, gpuCache, gpuOut, &gpuMs)) return 1;
        }
        compare(cpuOut, gpuOut, "cpu reference PSF vs gpu reference PSF");
        std::printf("cpuRef=%.2f ms gpuRef=%.2f ms\n", cpuMs, gpuMs);
        return 0;
    }
    if (mode == "optics-sweep") {
        LensDiffPsfBankCache cache {};
        std::vector<float> out;
        double ms = 0.0;
        std::streamoff logOffset = 0;
        {
            std::error_code ec;
            const auto size = std::filesystem::file_size("field_harness.log", ec);
            if (!ec) {
                logOffset = static_cast<std::streamoff>(size);
            }
        }
        const LensDiffParams base = makeParams(width, height, "prismy");
        auto runStep = [&](const char* label, const LensDiffParams& stepParams, bool dumpLog) {
            const bool ok = renderOnce(src, width, height, stepParams, cache, out, &ms);
            std::printf("[optics] %-28s %8.2f ms hash=%016llx%s\n", label, ms,
                        static_cast<unsigned long long>(outputHash(out)), ok ? "" : " FAILED");
            std::fflush(stdout);
            if (dumpLog) {
                dumpNewTimingStages(logOffset);
                std::fflush(stdout);
            }
            return ok;
        };
        if (!runStep("warm1", base, false)) return 1;
        if (!runStep("warm2", base, false)) return 1;
        if (!runStep("warm3", base, true)) return 1;
        LensDiffParams edited = base;
        edited.maxKernelRadiusPx = 17.7777777777778;
        if (!runStep("radius 16.67->17.78", edited, true)) return 1;
        if (!runStep("radius back->16.67", base, true)) return 1;
        edited = base;
        edited.maxKernelRadiusPx = 14.4444444444444;
        if (!runStep("radius 16.67->14.44", edited, true)) return 1;
        if (!runStep("radius back->16.67", base, true)) return 1;
        edited = base;
        edited.pupilResolution = 720;
        if (!runStep("pupil 674->720", edited, true)) return 1;
        if (!runStep("pupil back->674", base, true)) return 1;
        edited = base;
        edited.diffractionScalePx = 12.5;
        if (!runStep("diffscale 11.85->12.5", edited, true)) return 1;
        if (!runStep("diffscale back->11.85", base, true)) return 1;
        edited = base;
        edited.phaseDefocus += 0.05;
        if (!runStep("defocus 0.83->0.88", edited, true)) return 1;
        if (!runStep("defocus back->0.83", base, true)) return 1;
        edited = base;
        edited.phaseFieldStrength = 0.6;
        if (!runStep("fieldStrength 0.72->0.60", edited, true)) return 1;
        if (!runStep("fieldStrength back->0.72", base, true)) return 1;
        return 0;
    }
    if (mode == "iris" || mode == "star" || mode == "arrow" || mode == "fogy" || mode == "imperfection" ||
        mode == "prismy" || mode == "imperfection-noscatter" || mode == "imperfection-nofringe") {
        // Global preset timing only: warm up, then report steady state.
        LensDiffPsfBankCache cache {};
        std::vector<float> out;
        double ms = 0.0;
        for (int i = 0; i < 4; ++i) {
            if (!renderOnce(src, width, height, params, cache, out, &ms)) return 1;
            std::printf("%s render %d: %.2f ms\n", mode.c_str(), i, ms);
        }
        std::printf("%s (warm): %.2f ms -> %.1f fps\n", mode.c_str(), ms, 1000.0 / ms);
        if (mode == "prismy") {
            if (!MaterializeLensDiffCudaPsfBanks(cache)) return 1;
            std::printf("zones=%zu grid=%d fieldKeyStrength=%.6f\n", cache.fieldZones.size(), cache.fieldGridSize,
                        cache.fieldKey.phaseFieldStrength);
            for (const auto& z : cache.fieldZones) {
                std::uint64_t h = 1469598103934665603ull;
                const auto& vals = z.bins.front().full.values;
                for (std::size_t i = 0; i < vals.size(); i += 37) {
                    std::uint32_t bits = 0; std::memcpy(&bits, &vals[i], 4);
                    h ^= bits; h *= 1099511628211ull;
                }
                std::printf("zone(%d,%d) r=%d size=%d bins=%zu hash=%016llx defocus=%.6f resField=%.6f\n",
                            z.zoneX, z.zoneY, z.supportRadiusPx, z.bins.front().full.size, z.bins.size(),
                            (unsigned long long)h, z.resolvedParams.phaseDefocus, z.resolvedParams.phaseFieldStrength);
            }
        }
        return 0;
    }

    // Legacy first (builds the shared PSF cache), then stacked.
    LensDiffPsfBankCache cache {};
    std::vector<float> legacyOut, stackedOut;
    double legacyMs = 0.0, stackedMs = 0.0;
    _putenv_s("LENSDIFF_CUDA_FIELD_STACKED", "0");
    if (!renderOnce(src, width, height, params, cache, legacyOut, &legacyMs)) return 1;
    // Warm renders (cache hot), keep the last of each.
    for (int i = 0; i < 2; ++i) {
        if (!renderOnce(src, width, height, params, cache, legacyOut, &legacyMs)) return 1;
    }
    std::printf("legacy (warm): %.2f ms\n", legacyMs);
    _putenv_s("LENSDIFF_CUDA_FIELD_STACKED", "1");
    if (!renderOnce(src, width, height, params, cache, stackedOut, &stackedMs)) return 1;
    for (int i = 0; i < 2; ++i) {
        if (!renderOnce(src, width, height, params, cache, stackedOut, &stackedMs)) return 1;
    }
    std::printf("stacked (warm): %.2f ms\n", stackedMs);
    if (stackedMs > 0.0) {
        std::printf("speedup: %.2fx\n", legacyMs / stackedMs);
    }
    compare(legacyOut, stackedOut, "legacy vs stacked");
    {
        std::uint64_t lh = 1469598103934665603ull, sh = 1469598103934665603ull;
        for (std::size_t i = 0; i < legacyOut.size(); ++i) {
            std::uint32_t lb = 0, sb = 0;
            std::memcpy(&lb, &legacyOut[i], 4);
            std::memcpy(&sb, &stackedOut[i], 4);
            lh = (lh ^ lb) * 1099511628211ull;
            sh = (sh ^ sb) * 1099511628211ull;
        }
        std::printf("out hashes legacy=%016llx stacked=%016llx\n",
                    (unsigned long long)lh, (unsigned long long)sh);
    }
    return 0;
}
