#pragma once

#ifdef __APPLE__
#include <OpenCL/opencl.h>
#else
#include <CL/cl.h>
#endif

#include <cstddef>
#include <string>

// Encodes a 2-D FFT (forward or inverse) into commandQueue using a
// pooled VkFFT plan. Mirrors lensDiffMetalVkFFTEncodeRect and the CUDA
// VkFFT helpers in contract:
//
//  - Unnormalized (normalize=0). The caller applies the 1/paddedArea
//    scale as part of the convolution math.
//  - Rectangular grids are supported (5-smooth sizes).
//  - performR2C selects the real-to-complex / complex-to-real pair.
//  - Plans are cached per (device, context, width, height, imageCount,
//    performR2C) and pooled so concurrent renders each get their own entry.
//
// buffer         - device buffer holding imageCount slices.
// width, height  - FFT grid dimensions.
// imageCount     - number of planes batched in buffer.
// inverse        - false = forward (-1 direction), true = inverse (+1 direction).
// performR2C     - non-zero selects the R2C/C2R plan.
bool lensDiffOpenCLVkFFTEncodeRect(cl_command_queue commandQueue,
                                   cl_mem buffer,
                                   int width,
                                   int height,
                                   int imageCount,
                                   bool inverse,
                                   bool performR2C,
                                   std::string* error);

// Encodes `sliceCount` independent 2-D transforms of the same geometry into
// `buffer`, one per slice stride, using a single batch=1 plan and launch
// buffer offsets. On OpenCL VkFFT's batch>1 plan is significantly slower per
// slice on large grids than repeated batch=1 dispatches, so callers with
// large padded dimensions use this path while small grids keep the batched plan.
bool lensDiffOpenCLVkFFTEncodeRectPerSlice(cl_command_queue commandQueue,
                                           cl_mem buffer,
                                           int width,
                                           int height,
                                           int sliceCount,
                                           std::size_t sliceStrideBytes,
                                           bool inverse,
                                           bool performR2C,
                                           std::string* error);

// Lease a single VkFFT plan across several sequential encode calls (for
// example, a zone loop that reuses one work buffer). The plan guard stays
// acquired until lensDiffOpenCLVkFFTReleaseLease schedules its completion
// marker, avoiding extra plan allocations and callback churn inside a frame.
struct LensDiffOpenCLVkFFTLease;

LensDiffOpenCLVkFFTLease* lensDiffOpenCLVkFFTAcquireLease(cl_command_queue commandQueue,
                                                          int width,
                                                          int height,
                                                          int imageCount,
                                                          bool performR2C,
                                                          std::string* error);

bool lensDiffOpenCLVkFFTEncodeLease(LensDiffOpenCLVkFFTLease* lease,
                                    cl_command_queue commandQueue,
                                    cl_mem buffer,
                                    int sliceCount,
                                    std::size_t sliceStrideBytes,
                                    bool inverse,
                                    bool perSlice,
                                    std::string* error);

bool lensDiffOpenCLVkFFTReleaseLease(LensDiffOpenCLVkFFTLease* lease,
                                     cl_command_queue commandQueue,
                                     std::string* error);

// Backwards-compatible square C2C wrapper.
bool lensDiffOpenCLVkFFTEncodeSquare(cl_command_queue commandQueue,
                                     cl_mem spectrum,
                                     int size,
                                     int imageCount,
                                     bool inverse,
                                     std::string* error);
