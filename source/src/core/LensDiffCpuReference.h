#pragma once

#include "LensDiffTypes.h"

#include <memory>
#include <vector>
#include <string>

int GetLensDiffEffectivePupilResolution(int requested);

// Decoupled raw PSF grid: sized only from the pupil rasterization quality
// and snapped to an even 5-smooth FFT length. Legacy calibration keeps the
// old max(2*pupil, 512, 4*referenceKernelRadius) grid for look parity.
int ChooseLensDiffRawPsfSize(const LensDiffParams& params);
int ChooseLensDiffLegacyRawPsfSize(int pupilSize, int maxKernelRadiusPx);

LensDiffPsfBankKey MakeLensDiffPsfBankKey(const LensDiffParams& params);
LensDiffFieldKey MakeLensDiffFieldKey(const LensDiffParams& params);

std::vector<float> BuildLensDiffPupilAmplitudeForPsf(const LensDiffParams& params);

std::vector<float> BuildLensDiffPupilPhaseForPsf(const LensDiffParams& params);

std::vector<float> BuildLensDiffStaticDebugRgba(const LensDiffParams& params,
                                                const LensDiffPsfBankCache& cache,
                                                int outWidth,
                                                int outHeight);
const std::vector<float>& GetLensDiffStaticDebugRgbaCached(const LensDiffParams& params,
                                                           LensDiffPsfBankCache* cache,
                                                           int outWidth,
                                                           int outHeight);

std::vector<float> BuildLensDiffShiftedRawPsf(const std::vector<float>& pupil,
                                              const std::vector<float>& phaseWaves,
                                              int pupilSize,
                                              int rawPsfSize);

std::vector<float> BuildLensDiffShiftedRawPsf(const std::vector<float>& pupil,
                                              int pupilSize,
                                              int rawPsfSize);

float EstimateLensDiffFirstMinimumRadius(const std::vector<float>& shiftedRawPsf,
                                         int size);

std::vector<float> GetLensDiffSpectralWavelengths(LensDiffSpectralMode mode);
std::shared_ptr<const std::vector<float>> GetLensDiffReferenceRawPsfCached(int pupilSize,
                                                                           int rawPsfSize);
// Analytic Airy first-zero radius in raw PSF pixels for a clear circular
// reference pupil rasterized at pupilSize into a rawPsfSize grid.
float GetLensDiffReferenceFirstZeroRadius(int pupilSize, int rawPsfSize);
// Legacy measured first-minimum estimator on the old raw PSF grid. Kept
// only for the legacy calibration compatibility mode and preset migration.
float GetLensDiffLegacyReferenceFirstZeroRadiusCached(int pupilSize, int rawPsfSize);
float ResolveLensDiffReferenceFirstZeroRadius(const LensDiffParams& params,
                                              int pupilSize,
                                              int rawPsfSize);

void FinalizeLensDiffPsfBankFromRawPsf(const LensDiffParams& params,
                                       const LensDiffPsfBankKey& key,
                                       const std::vector<float>& pupil,
                                       int pupilSize,
                                       const std::vector<float>& rawPsf,
                                       int rawPsfSize,
                                       const std::vector<float>& referenceRawPsf,
                                       LensDiffPsfBankCache& cache);
void FinalizeLensDiffPsfBankFromBaseKernels(const LensDiffParams& params,
                                            const LensDiffPsfBankKey& key,
                                            const std::vector<float>& pupil,
                                            int pupilSize,
                                            const std::vector<float>& wavelengths,
                                            std::vector<LensDiffKernel> baseKernels,
                                            LensDiffPsfBankCache& cache,
                                            bool keepCoreStructure = true);

struct LensDiffPsfBankFinalizeInput {
    const LensDiffParams* params = nullptr;
    const LensDiffPsfBankKey* key = nullptr;
    const std::vector<float>* wavelengths = nullptr;
    const std::vector<LensDiffKernel>* baseKernels = nullptr;
    LensDiffPsfBankCache* cache = nullptr;
};

void FinalizeLensDiffPsfBanksFromBaseKernels(const std::vector<LensDiffPsfBankFinalizeInput>& banks,
                                             bool keepCoreStructure);

void EnsureLensDiffPsfBank(const LensDiffParams& params,
                           LensDiffPsfBankCache& cache);

bool RunLensDiffCpuReference(const LensDiffRenderRequest& request,
                             const LensDiffParams& params,
                             LensDiffPsfBankCache& cache,
                             std::string* error);
