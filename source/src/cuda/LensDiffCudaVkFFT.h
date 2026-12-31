#pragma once

#include <cstddef>
#include <string>

#include <cuda_runtime.h>

struct LensDiffCudaVkFFTPlanLease {
    void* repository = nullptr;
    void* entry = nullptr;
    cudaStream_t releaseStream = nullptr;
    bool persistent = false;

    LensDiffCudaVkFFTPlanLease() = default;
    LensDiffCudaVkFFTPlanLease(const LensDiffCudaVkFFTPlanLease&) = delete;
    LensDiffCudaVkFFTPlanLease& operator=(const LensDiffCudaVkFFTPlanLease&) = delete;
    LensDiffCudaVkFFTPlanLease(LensDiffCudaVkFFTPlanLease&& other) noexcept;
    LensDiffCudaVkFFTPlanLease& operator=(LensDiffCudaVkFFTPlanLease&& other) noexcept;
    ~LensDiffCudaVkFFTPlanLease();

    void release();
    std::size_t workBytes() const;
};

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
                                  int performR2C = 0);

bool lensDiffCudaVkFFTExecC2C(LensDiffCudaVkFFTPlanLease* plan,
                              void* buffer,
                              bool inverse,
                              std::string* error);

// VkFFT fused convolution plan: one forward R2C of the real input followed by
// multiply+inverse per kernel slice (numberKernels = kernelCount) in a single
// VkFFTAppend. Kernel spectra use the R2C half-width work layout per slice;
// output planes are written to outputPlanes in the same padded layout.
bool lensDiffCudaVkFFTAcquireConvolutionPlan(bool persistentRepository,
                                             int repositoryTag,
                                             int width,
                                             int height,
                                             int kernelCount,
                                             cudaStream_t stream,
                                             double* outInitMs,
                                             bool* outCacheHit,
                                             LensDiffCudaVkFFTPlanLease* outPlan,
                                             std::string* error);

bool lensDiffCudaVkFFTExecConvolution(LensDiffCudaVkFFTPlanLease* plan,
                                      const void* inputReal,
                                      void* kernelSpectra,
                                      void* outputPlanes,
                                      std::string* error);

// Drops every cached VkFFT plan that is not currently leased. Called when
// the optical shape changes so old padded geometries stop occupying VRAM.
void lensDiffCudaVkFFTClearUnusedPlans();
