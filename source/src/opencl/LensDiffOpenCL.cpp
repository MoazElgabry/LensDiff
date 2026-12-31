#include "LensDiffOpenCL.h"
#include "LensDiffOpenCLVkFFT.h"

#include "../core/LensDiffCpuReference.h"
#include "../core/LensDiffDiagnostics.h"
#include "../core/LensDiffPhase.h"
#include "../core/LensDiffSpectrum.h"
#include "../core/LensDiffTransfer.h"

#ifdef __APPLE__
#include <OpenCL/opencl.h>
#else
#include <CL/cl.h>
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace {

constexpr int kOpenCLWorkgroup1D = 256;
constexpr int kLensDiffDebugFinal = 0;
constexpr int kLensDiffDebugSelection = 1;
constexpr int kLensDiffDebugPupil = 2;
constexpr int kLensDiffDebugPsf = 3;
constexpr int kLensDiffDebugOtf = 4;
constexpr int kLensDiffDebugCore = 5;
constexpr int kLensDiffDebugStructure = 6;
constexpr int kLensDiffDebugEffect = 7;
constexpr int kLensDiffDebugPhase = 8;
constexpr int kLensDiffDebugPhaseEdge = 9;
constexpr int kLensDiffDebugFieldPsf = 10;
constexpr int kLensDiffDebugChromaticSplit = 11;
constexpr int kLensDiffDebugCreativeFringe = 12;
constexpr int kLensDiffDebugScatter = 13;

constexpr std::size_t kLensDiffOpenCLSourcePartCount = 8;
const char* const kLensDiffOpenCLSourceParts[kLensDiffOpenCLSourcePartCount] = {R"CLC(
inline float saturateSafe(float v) { return fmin(fmax(v, 0.0f), 1.0f); }
inline float safeLuma3(float3 rgb) { return 0.2126f * rgb.x + 0.7152f * rgb.y + 0.0722f * rgb.z; }
inline float softShoulderValue(float v, float shoulder) {
    if (shoulder <= 0.0f) return fmax(v, 0.0f);
    const float x = fmax(v, 0.0f);
    return shoulder * (1.0f - exp(-x / shoulder));
}
inline float decodeDavinciIntermediate(float x) {
    const float kA = 0.0075f;
    const float kB = 7.0f;
    const float kC = 0.07329248f;
    const float kM = 10.44426855f;
    const float kLogCut = 0.02740668f;
    return x <= kLogCut ? (x / kM) : (pow(2.0f, x / kC - kB) - kA);
}
inline float encodeDavinciIntermediate(float x) {
    const float kA = 0.0075f;
    const float kB = 7.0f;
    const float kC = 0.07329248f;
    const float kM = 10.44426855f;
    const float kLinCut = 0.00262409f;
    return x <= kLinCut ? (x * kM) : ((log2(fmax(x, 0.0f) + kA) + kB) * kC);
}
inline float4 decodeTransfer(float4 rgba, int transfer) {
    if (transfer == 1) {
        rgba.x = decodeDavinciIntermediate(rgba.x);
        rgba.y = decodeDavinciIntermediate(rgba.y);
        rgba.z = decodeDavinciIntermediate(rgba.z);
    }
    return rgba;
}
inline float4 encodeTransfer(float4 rgba, int transfer) {
    if (transfer == 1) {
        rgba.x = encodeDavinciIntermediate(rgba.x);
        rgba.y = encodeDavinciIntermediate(rgba.y);
        rgba.z = encodeDavinciIntermediate(rgba.z);
    }
    return rgba;
}
inline float4 sampleRgbaLinear(__global const float4* image, int width, int height, float fx, float fy) {
    const float x = clamp(fx, 0.0f, (float)max(0, width - 1));
    const float y = clamp(fy, 0.0f, (float)max(0, height - 1));
    const int x0 = (int)floor(x);
    const int y0 = (int)floor(y);
    const int x1 = min(x0 + 1, width - 1);
    const int y1 = min(y0 + 1, height - 1);
    const float tx = x - (float)x0;
    const float ty = y - (float)y0;
    const float4 p00 = image[y0 * width + x0];
    const float4 p10 = image[y0 * width + x1];
    const float4 p01 = image[y1 * width + x0];
    const float4 p11 = image[y1 * width + x1];
    return mix(mix(p00, p10, tx), mix(p01, p11, tx), ty);
}

__kernel void lensDiffDecodeBuffer(__global const uchar* src,
                                   __global float4* dst,
                                   int width,
                                   int height,
                                   long rowBytes,
                                   int transfer) {
    const int x = (int)get_global_id(0);
    const int y = (int)get_global_id(1);
    if (x >= width || y >= height) return;
    __global const float* pixel = (__global const float*)(src + (long)y * rowBytes + (long)x * 16L);
    dst[y * width + x] = decodeTransfer((float4)(pixel[0], pixel[1], pixel[2], pixel[3]), transfer);
}

__kernel void lensDiffDecodeImage(read_only image2d_t src,
                                  __global float4* dst,
                                  int width,
                                  int height,
                                  int transfer) {
    const int x = (int)get_global_id(0);
    const int y = (int)get_global_id(1);
    if (x >= width || y >= height) return;
    const sampler_t s = CLK_NORMALIZED_COORDS_FALSE | CLK_ADDRESS_CLAMP | CLK_FILTER_NEAREST;
    dst[y * width + x] = decodeTransfer(read_imagef(src, s, (int2)(x, y)), transfer);
}

__kernel void lensDiffPrepare(__global const float4* nativeSrc,
                              __global float4* workingSrc,
                              __global float* mask,
                              __global float4* redistributed,
                              __global float* driver,
                              int nativeWidth,
                              int nativeHeight,
                              int width,
                              int height,
                              int extractionMode,
                              float thresholdStops,
                              float softnessStops,
                              float pointEmphasis,
                              float redistributionScale) {
    const int x = (int)get_global_id(0);
    const int y = (int)get_global_id(1);
    if (x >= width || y >= height) return;
    const float sx = width == nativeWidth ? (float)x : ((float)x + 0.5f) * (float)nativeWidth / (float)width - 0.5f;
    const float sy = height == nativeHeight ? (float)y : ((float)y + 0.5f) * (float)nativeHeight / (float)height - 0.5f;
    const float4 src = sampleRgbaLinear(nativeSrc, nativeWidth, nativeHeight, sx, sy);
    const float maxRgb = fmax(src.x, fmax(src.y, src.z));
    const float signal = extractionMode == 1 ? safeLuma3(src.xyz) : maxRgb;
    const float softness = fmax(0.01f, softnessStops);
    float gate = 0.0f;
    if (signal > 0.0f) {
        const float stops = log2(fmax(signal, 1.0e-6f) / 0.18f);
        const float edge0 = thresholdStops - softness * 0.5f;
        const float edge1 = thresholdStops + softness * 0.5f;
        const float t = saturateSafe((stops - edge0) / fmax(edge1 - edge0, 1.0e-4f));
        gate = t * t * (3.0f - 2.0f * t);
    }
    const float thresholdLinear = 0.18f * exp2(thresholdStops);
    const float pointBoost = 1.0f + pointEmphasis * fmax(0.0f, maxRgb / fmax(thresholdLinear, 1.0e-4f) - 1.0f);
    const float m = saturateSafe(gate * pointBoost);
    const int index = y * width + x;
    workingSrc[index] = src;
    mask[index] = m;
    redistributed[index] = (float4)(src.x * m * redistributionScale,
                                    src.y * m * redistributionScale,
                                    src.z * m * redistributionScale,
                                    src.w);
    driver[index] = signal * m * redistributionScale;
}

__kernel void lensDiffClearRgba(__global float4* dst, int count) {
    const int i = (int)get_global_id(0);
    if (i < count) dst[i] = (float4)(0.0f, 0.0f, 0.0f, 0.0f);
}

__kernel void lensDiffConvolveRgba(__global const float4* src,
                                   __global const float* kernelValues,
                                   __global float4* dst,
                                   int width,
                                   int height,
                                   int kernelSize,
                                   float shoulder) {
    const int x = (int)get_global_id(0);
    const int y = (int)get_global_id(1);
    if (x >= width || y >= height) return;
    const int center = kernelSize / 2;
    float3 sum = (float3)(0.0f, 0.0f, 0.0f);
    for (int ky = 0; ky < kernelSize; ++ky) {
        const int sy = y + center - ky;
        if (sy < 0 || sy >= height) continue;
        for (int kx = 0; kx < kernelSize; ++kx) {
            const int sx = x + center - kx;
            if (sx < 0 || sx >= width) continue;
            const float k = kernelValues[ky * kernelSize + kx];
            sum += src[sy * width + sx].xyz * k;
        }
    }
    if (shoulder > 0.0f) {
        sum.x = softShoulderValue(sum.x, shoulder);
        sum.y = softShoulderValue(sum.y, shoulder);
        sum.z = softShoulderValue(sum.z, shoulder);
    } else {
        sum = fmax(sum, (float3)(0.0f));
    }
    dst[y * width + x] = (float4)(sum.x, sum.y, sum.z, src[y * width + x].w);
}

__kernel void lensDiffConvolveScalarPlane(__global const float* src,
                                          __global const float* kernelValues,
                                          __global float* planes,
                                          int width,
                                          int height,
                                          int kernelSize,
                                          int planeIndex,
                                          int planeStride) {
    const int x = (int)get_global_id(0);
    const int y = (int)get_global_id(1);
    if (x >= width || y >= height) return;
    const int center = kernelSize / 2;
    float sum = 0.0f;
    for (int ky = 0; ky < kernelSize; ++ky) {
        const int sy = y + center - ky;
        if (sy < 0 || sy >= height) continue;
        for (int kx = 0; kx < kernelSize; ++kx) {
            const int sx = x + center - kx;
            if (sx < 0 || sx >= width) continue;
            sum += src[sy * width + sx] * kernelValues[ky * kernelSize + kx];
        }
    }
    planes[planeIndex * planeStride + y * width + x] = fmax(sum, 0.0f);
}

)CLC",
R"CLC(
__kernel void lensDiffPadRgbaToComplexStack(__global const float4* src,
                                            __global float2* spectrum,
                                            int width,
                                            int height,
                                            int paddedWidth,
                                            int paddedHeight) {
    const int x = (int)get_global_id(0);
    const int gy = (int)get_global_id(1);
    const int channel = gy / paddedHeight;
    const int y = gy - channel * paddedHeight;
    if (x >= paddedWidth || y >= paddedHeight || channel >= 3) return;
    float value = 0.0f;
    if (x < width && y < height) {
        const float4 rgba = src[y * width + x];
        value = channel == 0 ? rgba.x : (channel == 1 ? rgba.y : rgba.z);
    }
    const int slice = paddedWidth * paddedHeight;
    spectrum[channel * slice + y * paddedWidth + x] = (float2)(value, 0.0f);
}

__kernel void lensDiffPadScalarToComplex(__global const float* src,
                                         __global float2* spectrum,
                                         int width,
                                         int height,
                                         int paddedWidth,
                                         int paddedHeight) {
    const int x = (int)get_global_id(0);
    const int y = (int)get_global_id(1);
    if (x >= paddedWidth || y >= paddedHeight) return;
    const float value = (x < width && y < height) ? src[y * width + x] : 0.0f;
    spectrum[y * paddedWidth + x] = (float2)(value, 0.0f);
}

__kernel void lensDiffScatterKernelToComplex(__global const float* kernelValues,
                                             __global float2* spectrum,
                                             int kernelSize,
                                             int paddedWidth,
                                             int paddedHeight) {
    const int x = (int)get_global_id(0);
    const int y = (int)get_global_id(1);
    if (x >= kernelSize || y >= kernelSize) return;
    const int center = kernelSize / 2;
    const int px = (x - center + paddedWidth) % paddedWidth;
    const int py = (y - center + paddedHeight) % paddedHeight;
    spectrum[py * paddedWidth + px] = (float2)(kernelValues[y * kernelSize + x], 0.0f);
}

// VkFFT R2C work-stack layout: real rows have float pitch paddedWidth + 2
// (2 * halfWidth). These kernels pad RGB / scatter a kernel into that
// layout and extract the clamped RGB frame from an inverse stack.
__kernel void lensDiffPadRgbToRealStrideStack(__global const float4* src,
                                              __global float* dst,
                                              int width,
                                              int height,
                                              int paddedWidth,
                                              int paddedHeight,
                                              int rowStrideFloats,
                                              int sliceStrideFloats) {
    const int x = (int)get_global_id(0);
    const int gy = (int)get_global_id(1);
    const int slice = gy / paddedHeight;
    const int y = gy - slice * paddedHeight;
    if (x >= rowStrideFloats || slice >= 3) return;
    float value = 0.0f;
    if (x < paddedWidth && x < width && y < height) {
        const float4 rgba = src[y * width + x];
        value = slice == 0 ? rgba.x : (slice == 1 ? rgba.y : rgba.z);
    }
    dst[slice * sliceStrideFloats + y * rowStrideFloats + x] = value;
}

__kernel void lensDiffScatterKernelToRealStride(__global const float* kernelValues,
                                                __global float* dst,
                                                int kernelSize,
                                                int paddedWidth,
                                                int paddedHeight,
                                                int rowStrideFloats) {
    const int x = (int)get_global_id(0);
    const int y = (int)get_global_id(1);
    if (x >= kernelSize || y >= kernelSize) return;
    const int center = kernelSize / 2;
    const int px = (x - center + paddedWidth) % paddedWidth;
    const int py = (y - center + paddedHeight) % paddedHeight;
    dst[py * rowStrideFloats + px] = kernelValues[y * kernelSize + x];
}

__kernel void lensDiffMultiplySharedKernelOverStack(__global const float2* kernelSpectrum,
                                                    __global float2* data,
                                                    int countPerSlice,
                                                    int batchCount) {
    const int x = (int)get_global_id(0);
    if (x >= countPerSlice) return;
    const float2 k = kernelSpectrum[x];
    for (int s = 0; s < batchCount; ++s) {
        const int offset = s * countPerSlice + x;
        const float2 d = data[offset];
        data[offset] = (float2)(k.x * d.x - k.y * d.y, k.x * d.y + k.y * d.x);
    }
}

__kernel void lensDiffExtractClampRgbR2CStack(__global const float* workStack,
                                              __global const float4* alphaSource,
                                              __global float4* dst,
                                              int width,
                                              int height,
                                              int rowStrideFloats,
                                              int sliceStrideFloats,
                                              float scale,
                                              float shoulder) {
    const int x = (int)get_global_id(0);
    const int y = (int)get_global_id(1);
    if (x >= width || y >= height) return;
    const int index = y * width + x;
    const int base = y * rowStrideFloats + x;
    float3 rgb = (float3)(fmax(0.0f, workStack[base] * scale),
                          fmax(0.0f, workStack[base + sliceStrideFloats] * scale),
                          fmax(0.0f, workStack[base + 2 * sliceStrideFloats] * scale));
    if (shoulder > 0.0f) {
        rgb.x = softShoulderValue(rgb.x, shoulder);
        rgb.y = softShoulderValue(rgb.y, shoulder);
        rgb.z = softShoulderValue(rgb.z, shoulder);
    }
    dst[index] = (float4)(rgb.x, rgb.y, rgb.z, alphaSource[index].w);
}

__kernel void lensDiffMultiplyComplexBroadcast(__global const float2* imageSpectrum,
                                               __global const float2* kernelSpectrum,
                                               __global float2* dst,
                                               int paddedCount,
                                               int batchCount) {
    const int x = (int)get_global_id(0);
    const int batch = (int)get_global_id(1);
    if (x >= paddedCount || batch >= batchCount) return;
    const float2 a = imageSpectrum[batch * paddedCount + x];
    const float2 b = kernelSpectrum[x];
    dst[batch * paddedCount + x] = (float2)(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

__kernel void lensDiffMultiplyComplex(__global const float2* imageSpectrum,
                                      __global const float2* kernelSpectrum,
                                      __global float2* dst,
                                      int paddedCount) {
    const int x = (int)get_global_id(0);
    if (x >= paddedCount) return;
    const float2 a = imageSpectrum[x];
    const float2 b = kernelSpectrum[x];
    dst[x] = (float2)(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

__kernel void lensDiffExtractRgbaStack(__global const float2* spectrum,
                                       __global const float4* alphaSource,
                                       __global float4* dst,
                                       int width,
                                       int height,
                                       int paddedWidth,
                                       int paddedHeight,
                                       float scale,
                                       float shoulder) {
    const int x = (int)get_global_id(0);
    const int y = (int)get_global_id(1);
    if (x >= width || y >= height) return;
    const int slice = paddedWidth * paddedHeight;
    const int srcIndex = y * paddedWidth + x;
    float3 rgb = (float3)(fmax(0.0f, spectrum[srcIndex].x * scale),
                          fmax(0.0f, spectrum[slice + srcIndex].x * scale),
                          fmax(0.0f, spectrum[slice * 2 + srcIndex].x * scale));
    if (shoulder > 0.0f) {
        rgb.x = softShoulderValue(rgb.x, shoulder);
        rgb.y = softShoulderValue(rgb.y, shoulder);
        rgb.z = softShoulderValue(rgb.z, shoulder);
    }
    dst[y * width + x] = (float4)(rgb.x, rgb.y, rgb.z, alphaSource[y * width + x].w);
}

__kernel void lensDiffExtractScalarPlane(__global const float2* spectrum,
                                         __global float* planes,
                                         int width,
                                         int height,
                                         int paddedWidth,
                                         int paddedHeight,
                                         int planeIndex,
                                         int planeStride,
                                         float scale) {
    const int x = (int)get_global_id(0);
    const int y = (int)get_global_id(1);
    if (x >= width || y >= height) return;
    (void)paddedHeight;
    planes[planeIndex * planeStride + y * width + x] =
        fmax(0.0f, spectrum[y * paddedWidth + x].x * scale);
}

__kernel void lensDiffMapSpectral(__global const float* planes,
                                  __global float4* dst,
                                  __global const float* naturalMatrix,
                                  __global const float* styleMatrix,
                                  int width,
                                  int height,
                                  int planeStride,
                                  int binCount,
                                  float spectrumForce,
                                  float spectrumSaturation,
                                  int chromaticAffectsLuma) {
    const int x = (int)get_global_id(0);
    const int y = (int)get_global_id(1);
    if (x >= width || y >= height) return;
    const int idx = y * width + x;
    float3 natural = (float3)(0.0f);
    float3 styled = (float3)(0.0f);
    for (int i = 0; i < binCount && i < 9; ++i) {
        const float v = planes[i * planeStride + idx];
        natural.x += naturalMatrix[i] * v;
        natural.y += naturalMatrix[9 + i] * v;
        natural.z += naturalMatrix[18 + i] * v;
        styled.x += styleMatrix[i] * v;
        styled.y += styleMatrix[9 + i] * v;
        styled.z += styleMatrix[18 + i] * v;
    }
    float3 rgb = mix(natural, styled, saturateSafe(spectrumForce));
    rgb = fmax(rgb, (float3)(0.0f));
    const float gray = safeLuma3(rgb);
    rgb = (float3)(gray) + (rgb - (float3)(gray)) * fmax(0.0f, spectrumSaturation);
    if (!chromaticAffectsLuma) {
        const float target = safeLuma3(natural);
        const float current = safeLuma3(rgb);
        if (current > 1.0e-6f) rgb *= target / current;
    }
    dst[idx] = (float4)(rgb.x, rgb.y, rgb.z, 1.0f);
}

__kernel void lensDiffCombineSplit(__global const float4* core,
                                   __global const float4* structure,
                                   __global float4* dst,
                                   int count,
                                   float coreGain,
                                   float structureGain) {
    const int i = (int)get_global_id(0);
    if (i >= count) return;
    const float3 rgb = core[i].xyz * fmax(coreGain, 0.0f) + structure[i].xyz * fmax(structureGain, 0.0f);
    dst[i] = (float4)(rgb.x, rgb.y, rgb.z, core[i].w);
}

__kernel void lensDiffApplyShoulder(__global float4* image,
                                    int count,
                                    float shoulder) {
    const int i = (int)get_global_id(0);
    if (i >= count || shoulder <= 0.0f) return;
    float4 rgba = image[i];
    rgba.x = softShoulderValue(rgba.x, shoulder);
    rgba.y = softShoulderValue(rgba.y, shoulder);
    rgba.z = softShoulderValue(rgba.z, shoulder);
    image[i] = rgba;
}

__kernel void lensDiffAccumulateWeighted(__global const float4* src,
                                         __global float4* dst,
                                         int width,
                                         int height,
                                         int zoneX,
                                         int zoneY) {
    const int x = (int)get_global_id(0);
    const int y = (int)get_global_id(1);
    if (x >= width || y >= height) return;
    const float denomX = (float)max(1, width - 1);
    const float denomY = (float)max(1, height - 1);
    const float px = ((float)x / denomX) * 2.0f;
    const float py = ((float)y / denomY) * 2.0f;
    const float wx = fmax(0.0f, 1.0f - fabs(px - (float)zoneX));
    const float wy = fmax(0.0f, 1.0f - fabs(py - (float)zoneY));
    const float w = wx * wy;
    if (w <= 0.0f) return;
    const int idx = y * width + x;
    const float4 s = src[idx];
    const float4 d = dst[idx];
    dst[idx] = (float4)(d.x + s.x * w, d.y + s.y * w, d.z + s.z * w, s.w);
}

)CLC",
R"CLC(
__kernel void lensDiffReduceLuma(__global const float4* src,
                                 __global float* partial,
                                 int count) {
    __local float localSum[256];
    const int gid = (int)get_global_id(0);
    const int lid = (int)get_local_id(0);
    const int group = (int)get_group_id(0);
    float v = 0.0f;
    if (gid < count) v = safeLuma3(src[gid].xyz);
    localSum[lid] = v;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (lid < stride) localSum[lid] += localSum[lid + stride];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0) partial[group] = localSum[0];
}

__kernel void lensDiffReduceFloat(__global const float* src,
                                  __global float* partial,
                                  int count) {
    __local float localSum[256];
    const int gid = (int)get_global_id(0);
    const int lid = (int)get_local_id(0);
    const int group = (int)get_group_id(0);
    localSum[lid] = gid < count ? src[gid] : 0.0f;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (lid < stride) localSum[lid] += localSum[lid + stride];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0) partial[group] = localSum[0];
}

__kernel void lensDiffScaleRgba(__global float4* image, int count, float scale) {
    const int i = (int)get_global_id(0);
    if (i >= count) return;
    image[i].xyz *= scale;
}

__kernel void lensDiffAddImages(__global const float4* a,
                                __global const float4* b,
                                __global float4* dst,
                                int count,
                                float aGain,
                                float bGain) {
    const int i = (int)get_global_id(0);
    if (i >= count) return;
    const float3 rgb = a[i].xyz * aGain + b[i].xyz * bGain;
    dst[i] = (float4)(rgb.x, rgb.y, rgb.z, a[i].w);
}

__kernel void lensDiffCreativeFringe(__global const float4* src,
                                     __global float4* dst,
                                     __global float4* preview,
                                     int width,
                                     int height,
                                     float amount) {
    const int x = (int)get_global_id(0);
    const int y = (int)get_global_id(1);
    if (x >= width || y >= height) return;
    const int idx = y * width + x;
    if (amount <= 1.0e-6f) {
        dst[idx] = src[idx];
        preview[idx] = (float4)(0.0f, 0.0f, 0.0f, 1.0f);
        return;
    }
    const float cx = (float)max(0, width - 1) * 0.5f;
    const float cy = (float)max(0, height - 1) * 0.5f;
    const float dx = (float)x - cx;
    const float dy = (float)y - cy;
    const float len = hypot(dx, dy);
    const float invLen = len > 1.0e-6f ? 1.0f / len : 0.0f;
    const float sx = dx * invLen * amount;
    const float sy = dy * invLen * amount;
    const float4 red = sampleRgbaLinear(src, width, height, (float)x + sx, (float)y + sy);
    const float4 green = src[idx];
    const float4 blue = sampleRgbaLinear(src, width, height, (float)x - sx, (float)y - sy);
    const float4 out = (float4)(red.x, green.y, blue.z, green.w);
    dst[idx] = out;
    preview[idx] = (float4)(fabs(out.x - green.x), fabs(out.y - green.y), fabs(out.z - green.z), 1.0f);
}

__kernel void lensDiffComposite(__global const float4* linearSrcNative,
                                __global const float4* redistributed,
                                __global const float4* effect,
                                __global float4* finalImage,
                                int nativeWidth,
                                int nativeHeight,
                                int width,
                                int height,
                                float effectGain,
                                float coreCompensation,
                                float maxRedistributedSubtractScale) {
    const int x = (int)get_global_id(0);
    const int y = (int)get_global_id(1);
    if (x >= nativeWidth || y >= nativeHeight) return;
    const float sx = width == nativeWidth ? (float)x : ((float)x + 0.5f) * (float)width / (float)nativeWidth - 0.5f;
    const float sy = height == nativeHeight ? (float)y : ((float)y + 0.5f) * (float)height / (float)nativeHeight - 0.5f;
    const float4 src = linearSrcNative[y * nativeWidth + x];
    const float4 redist = sampleRgbaLinear(redistributed, width, height, sx, sy);
    const float4 eff = sampleRgbaLinear(effect, width, height, sx, sy);
    const float3 raw = fmax((float3)(0.0f), src.xyz - coreCompensation * redist.xyz + effectGain * eff.xyz);
    const float3 floorRgb = fmax((float3)(0.0f), src.xyz - redist.xyz * maxRedistributedSubtractScale);
    const float3 out = fmax(raw, floorRgb);
    finalImage[y * nativeWidth + x] = (float4)(out.x, out.y, out.z, src.w);
}

__kernel void lensDiffPackBuffer(__global const float4* image,
                                 __global const float4* linearSrcNative,
                                 __global uchar* dst,
                                 int nativeWidth,
                                 int nativeHeight,
                                 long rowBytes,
                                 int renderX1,
                                 int renderY1,
                                 int renderWidth,
                                 int renderHeight,
                                 int srcBoundsX1,
                                 int srcBoundsY1,
                                 int dstBoundsX1,
                                 int dstBoundsY1,
                                 int transfer,
                                 int encodeFinal,
                                 int preserveSourceAlpha) {
    const int gx = (int)get_global_id(0);
    const int gy = (int)get_global_id(1);
    if (gx >= renderWidth || gy >= renderHeight) return;
    const int hostX = renderX1 + gx;
    const int hostY = renderY1 + gy;
    const int sx = hostX - srcBoundsX1;
    const int sy = hostY - srcBoundsY1;
    if (sx < 0 || sy < 0 || sx >= nativeWidth || sy >= nativeHeight) return;
    float4 rgba = image[sy * nativeWidth + sx];
    if (encodeFinal) rgba = encodeTransfer(rgba, transfer);
    if (preserveSourceAlpha) rgba.w = linearSrcNative[sy * nativeWidth + sx].w;
    __global float* out = (__global float*)(dst + (long)(hostY - dstBoundsY1) * rowBytes + (long)(hostX - dstBoundsX1) * 16L);
    out[0] = rgba.x; out[1] = rgba.y; out[2] = rgba.z; out[3] = rgba.w;
}

__kernel void lensDiffPackImage(__global const float4* image,
                                __global const float4* linearSrcNative,
                                write_only image2d_t dst,
                                int nativeWidth,
                                int nativeHeight,
                                int renderX1,
                                int renderY1,
                                int renderWidth,
                                int renderHeight,
                                int srcBoundsX1,
                                int srcBoundsY1,
                                int dstBoundsX1,
                                int dstBoundsY1,
                                int transfer,
                                int encodeFinal,
                                int preserveSourceAlpha) {
    const int gx = (int)get_global_id(0);
    const int gy = (int)get_global_id(1);
    if (gx >= renderWidth || gy >= renderHeight) return;
    const int hostX = renderX1 + gx;
    const int hostY = renderY1 + gy;
    const int sx = hostX - srcBoundsX1;
    const int sy = hostY - srcBoundsY1;
    if (sx < 0 || sy < 0 || sx >= nativeWidth || sy >= nativeHeight) return;
    float4 rgba = image[sy * nativeWidth + sx];
    if (encodeFinal) rgba = encodeTransfer(rgba, transfer);
    if (preserveSourceAlpha) rgba.w = linearSrcNative[sy * nativeWidth + sx].w;
    write_imagef(dst, (int2)(hostX - dstBoundsX1, hostY - dstBoundsY1), rgba);
}

__kernel void lensDiffGrayToRgba(__global const float* gray,
                                 __global float4* rgba,
                                 int width,
                                 int height) {
    const int x = (int)get_global_id(0);
    const int y = (int)get_global_id(1);
    if (x >= width || y >= height) return;
    const float v = saturateSafe(gray[y * width + x]);
    rgba[y * width + x] = (float4)(v, v, v, 1.0f);
}

inline float sampleGrayLinear(__global const float* gray, int width, int height, float fx, float fy) {
    const float x = clamp(fx, 0.0f, (float)max(0, width - 1));
    const float y = clamp(fy, 0.0f, (float)max(0, height - 1));
    const int x0 = (int)floor(x);
    const int y0 = (int)floor(y);
    const int x1 = min(x0 + 1, width - 1);
    const int y1 = min(y0 + 1, height - 1);
    const float tx = x - (float)x0;
    const float ty = y - (float)y0;
    const float p00 = gray[y0 * width + x0];
    const float p10 = gray[y0 * width + x1];
    const float p01 = gray[y1 * width + x0];
    const float p11 = gray[y1 * width + x1];
    return mix(mix(p00, p10, tx), mix(p01, p11, tx), ty);
}

)CLC",
R"CLC(
// Separable Gaussian scatter (radius <= 256). Horizontal: 512-wide row
// tile, 128 threads, 4 outputs/thread, swizzled local tile. Vertical: 8x16
// tile, 8x8 threads, 2 outputs/thread (fits 32 KB local memory). When
// useBase is set the vertical pass writes base + blendGain * blur.
__kernel void lensDiffScatterHorizontal(__global const float4* src,
                                        __global float4* dst,
                                        __global const float* kernel1d,
                                        int width,
                                        int height,
                                        int radius) {
    __local float tileR[1056];
    __local float tileG[1056];
    __local float tileB[1056];
    __local float wpad[520];
    const int tid = (int)get_local_id(0);
    const int row = (int)get_group_id(1);
    if (row >= height) return;
    const int outputs = 4;
    const int pad = 3;
    const int loadWidth = 512 + 2 * radius;
    const int wpadLen = 2 * radius + 1 + 2 * pad;
    const int baseX = (int)get_group_id(0) * 512 - radius;
    for (int index = tid; index < loadWidth; index += 128) {
        const int x = baseX + index;
        const int swz = index + (index >> 5);
        if (x >= 0 && x < width) {
            const float4 pixel = src[row * width + x];
            tileR[swz] = pixel.x;
            tileG[swz] = pixel.y;
            tileB[swz] = pixel.z;
        } else {
            tileR[swz] = 0.0f;
            tileG[swz] = 0.0f;
            tileB[swz] = 0.0f;
        }
    }
    for (int index = tid; index < wpadLen; index += 128) {
        const int sourceIndex = index - pad;
        wpad[index] = (sourceIndex >= 0 && sourceIndex <= 2 * radius) ? kernel1d[sourceIndex] : 0.0f;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const int outBase = (int)get_group_id(0) * 512 + tid * outputs;
    if (outBase >= width) return;
    float outR[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float outG[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float outB[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float weights[4];
    for (int k = 0; k < outputs; ++k) {
        weights[k] = wpad[pad - k];
    }
    const int windowQMax = 2 * radius + pad;
    int tileIndex = tid * outputs;
    for (int q = 0; q <= windowQMax; ++q, ++tileIndex) {
        const int swz = tileIndex + (tileIndex >> 5);
        const float vR = tileR[swz];
        const float vG = tileG[swz];
        const float vB = tileB[swz];
        for (int k = 0; k < outputs; ++k) {
            const float w = weights[k];
            outR[k] += w * vR;
            outG[k] += w * vG;
            outB[k] += w * vB;
        }
        if (q < windowQMax) {
            for (int k = outputs - 1; k >= 1; --k) {
                weights[k] = weights[k - 1];
            }
            weights[0] = wpad[pad + q + 1];
        }
    }
    const int rowOffset = row * width;
    for (int k = 0; k < outputs; ++k) {
        const int x = outBase + k;
        if (x < width) {
            dst[rowOffset + x] = (float4)(outR[k], outG[k], outB[k], 1.0f);
        }
    }
}

__kernel void lensDiffScatterVertical(__global const float4* src,
                                      __global float4* dst,
                                      __global const float4* base,
                                      __global const float* kernel1d,
                                      int width,
                                      int height,
                                      int radius,
                                      int useBase,
                                      float blendGain) {
    __local float tile[4752];
    __local float wpad[516];
    const int tx = (int)get_local_id(0);
    const int ty = (int)get_local_id(1);
    const int tid = ty * 8 + tx;
    const int outputs = 2;
    const int pad = 1;
    const int rowStride = 9;
    const int loadRows = 16 + 2 * radius;
    const int wpadLen = 2 * radius + 1 + 2 * pad;
    for (int index = tid; index < wpadLen; index += 64) {
        const int sourceIndex = index - pad;
        wpad[index] = (sourceIndex >= 0 && sourceIndex <= 2 * radius) ? kernel1d[sourceIndex] : 0.0f;
    }
    const int baseX = (int)get_group_id(0) * 8;
    const int tileBaseY = (int)get_group_id(1) * 16 - radius;
    const int outY0 = (int)get_group_id(1) * 16 + ty * outputs;
    const int x = baseX + tx;
    const int windowQMax = 2 * radius + pad;
    float outR[2] = {0.0f, 0.0f};
    float outG[2] = {0.0f, 0.0f};
    float outB[2] = {0.0f, 0.0f};
    const int loadCount = loadRows * 8;
    for (int channel = 0; channel < 3; ++channel) {
        for (int index = tid; index < loadCount; index += 64) {
            const int loadRow = index / 8;
            const int loadCol = index - loadRow * 8;
            const int gx = baseX + loadCol;
            const int gy = tileBaseY + loadRow;
            float value = 0.0f;
            if (gx >= 0 && gx < width && gy >= 0 && gy < height) {
                const float4 pixel = src[gy * width + gx];
                value = channel == 0 ? pixel.x : (channel == 1 ? pixel.y : pixel.z);
            }
            tile[loadRow * rowStride + loadCol] = value;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        float out[2] = {0.0f, 0.0f};
        float weights[2];
        for (int k = 0; k < outputs; ++k) {
            weights[k] = wpad[pad - k];
        }
        const int tileColumnBase = (ty * outputs) * rowStride + tx;
        for (int q = 0; q <= windowQMax; ++q) {
            const float v = tile[tileColumnBase + q * rowStride];
            for (int k = 0; k < outputs; ++k) {
                out[k] += weights[k] * v;
            }
            if (q < windowQMax) {
                for (int k = outputs - 1; k >= 1; --k) {
                    weights[k] = weights[k - 1];
                }
                weights[0] = wpad[pad + q + 1];
            }
        }
        if (channel == 0) {
            for (int k = 0; k < outputs; ++k) outR[k] = out[k];
        } else if (channel == 1) {
            for (int k = 0; k < outputs; ++k) outG[k] = out[k];
        } else {
            for (int k = 0; k < outputs; ++k) outB[k] = out[k];
        }
        if (channel < 2) {
            barrier(CLK_LOCAL_MEM_FENCE);
        }
    }
    if (x < width) {
        for (int k = 0; k < outputs; ++k) {
            const int y = outY0 + k;
            if (y < height) {
                const int dstIndex = y * width + x;
                if (useBase != 0) {
                    const float4 basePixel = base[dstIndex];
                    dst[dstIndex] = (float4)(basePixel.x + blendGain * outR[k],
                                             basePixel.y + blendGain * outG[k],
                                             basePixel.z + blendGain * outB[k],
                                             1.0f);
                } else {
                    dst[dstIndex] = (float4)(outR[k], outG[k], outB[k], 1.0f);
                }
            }
        }
    }
}

// Higher-throughput vertical scatter for radii <= 192 (covers Fogy's
// ~190 px radius): 16x32 tile, 16x8 threads, 4 outputs/thread, ~31 KB
// local memory.
__kernel void lensDiffScatterVertical16(__global const float4* src,
                                        __global float4* dst,
                                        __global const float4* base,
                                        __global const float* kernel1d,
                                        int width,
                                        int height,
                                        int radius,
                                        int useBase,
                                        float blendGain) {
    __local float tile[7488];
    __local float wpad[392];
    const int tx = (int)get_local_id(0);
    const int ty = (int)get_local_id(1);
    const int tid = ty * 16 + tx;
    const int outputs = 4;
    const int pad = 3;
    const int rowStride = 18;
    const int loadRows = 32 + 2 * radius;
    const int wpadLen = 2 * radius + 1 + 2 * pad;
    for (int index = tid; index < wpadLen; index += 128) {
        const int sourceIndex = index - pad;
        wpad[index] = (sourceIndex >= 0 && sourceIndex <= 2 * radius) ? kernel1d[sourceIndex] : 0.0f;
    }
    const int baseX = (int)get_group_id(0) * 16;
    const int tileBaseY = (int)get_group_id(1) * 32 - radius;
    const int outY0 = (int)get_group_id(1) * 32 + ty * outputs;
    const int x = baseX + tx;
    const int windowQMax = 2 * radius + pad;
    float outR[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float outG[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float outB[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int loadCount = loadRows * 16;
    for (int channel = 0; channel < 3; ++channel) {
        for (int index = tid; index < loadCount; index += 128) {
            const int loadRow = index / 16;
            const int loadCol = index - loadRow * 16;
            const int gx = baseX + loadCol;
            const int gy = tileBaseY + loadRow;
            float value = 0.0f;
            if (gx >= 0 && gx < width && gy >= 0 && gy < height) {
                const float4 pixel = src[gy * width + gx];
                value = channel == 0 ? pixel.x : (channel == 1 ? pixel.y : pixel.z);
            }
            tile[loadRow * rowStride + loadCol] = value;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        float out[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float weights[4];
        for (int k = 0; k < outputs; ++k) {
            weights[k] = wpad[pad - k];
        }
        const int tileColumnBase = (ty * outputs) * rowStride + tx;
        for (int q = 0; q <= windowQMax; ++q) {
            const float v = tile[tileColumnBase + q * rowStride];
            for (int k = 0; k < outputs; ++k) {
                out[k] += weights[k] * v;
            }
            if (q < windowQMax) {
                for (int k = outputs - 1; k >= 1; --k) {
                    weights[k] = weights[k - 1];
                }
                weights[0] = wpad[pad + q + 1];
            }
        }
        if (channel == 0) {
            for (int k = 0; k < outputs; ++k) outR[k] = out[k];
        } else if (channel == 1) {
            for (int k = 0; k < outputs; ++k) outG[k] = out[k];
        } else {
            for (int k = 0; k < outputs; ++k) outB[k] = out[k];
        }
        if (channel < 2) {
            barrier(CLK_LOCAL_MEM_FENCE);
        }
    }
    if (x < width) {
        for (int k = 0; k < outputs; ++k) {
            const int y = outY0 + k;
            if (y < height) {
                const int dstIndex = y * width + x;
                if (useBase != 0) {
                    const float4 basePixel = base[dstIndex];
                    dst[dstIndex] = (float4)(basePixel.x + blendGain * outR[k],
                                             basePixel.y + blendGain * outG[k],
                                             basePixel.z + blendGain * outB[k],
                                             1.0f);
                } else {
                    dst[dstIndex] = (float4)(outR[k], outG[k], outB[k], 1.0f);
                }
            }
        }
    }
}

__kernel void lensDiffGrayToRgbaResample(__global const float* gray,
                                         __global float4* rgba,
                                         int srcWidth,
                                         int srcHeight,
                                         int dstWidth,
                                         int dstHeight) {
    const int x = (int)get_global_id(0);
    const int y = (int)get_global_id(1);
    if (x >= dstWidth || y >= dstHeight) return;
    const float sx = srcWidth == dstWidth ? (float)x : ((float)x + 0.5f) * (float)srcWidth / (float)dstWidth - 0.5f;
    const float sy = srcHeight == dstHeight ? (float)y : ((float)y + 0.5f) * (float)srcHeight / (float)dstHeight - 0.5f;
    const float v = saturateSafe(sampleGrayLinear(gray, srcWidth, srcHeight, sx, sy));
    rgba[y * dstWidth + x] = (float4)(v, v, v, 1.0f);
}
)CLC",
R"CLC(
__kernel void lensDiffPadScalarToRealStride(__global const float* src,
                                            __global float* dst,
                                            int width,
                                            int height,
                                            int paddedWidth,
                                            int paddedHeight,
                                            int rowStrideFloats) {
    const int x = (int)get_global_id(0);
    const int y = (int)get_global_id(1);
    if (x >= rowStrideFloats || y >= paddedHeight) return;
    float value = 0.0f;
    if (x < paddedWidth && x < width && y < height) {
        value = src[y * width + x];
    }
    dst[y * rowStrideFloats + x] = value;
}

__kernel void lensDiffMultiplySharedDriverStack(__global const float2* restrict driver,
                                                __global const float2* restrict kernelStack,
                                                __global float2* restrict out,
                                                int countPerSlice,
                                                int batchCount,
                                                int batchStride,
                                                int sliceOffset,
                                                int kernelSliceOffset) {
    const int x = (int)get_global_id(0);
    if (x >= countPerSlice) return;
    const float2 a = driver[x];
    const int kernelBase = kernelSliceOffset * batchStride;
    const int outBase = sliceOffset * batchStride;
    for (int s = 0; s < batchCount; ++s) {
        const int offset = s * batchStride + x;
        const float2 b = kernelStack[kernelBase + offset];
        out[outBase + offset] =
            (float2)(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
    }
}

__kernel void lensDiffMultiplySharedDriverStack2x(__global const float2* restrict driver,
                                                  __global const float2* restrict kernelStack,
                                                  __global float2* restrict out,
                                                  int pairCount,
                                                  int batchCount,
                                                  int pairStride,
                                                  int pairOffset,
                                                  int kernelPairOffset) {
    const int x = (int)get_global_id(0);
    if (x >= pairCount) return;
    const int i0 = x * 2;
    const int i1 = i0 + 1;
    const float2 a0 = driver[i0];
    const float2 a1 = driver[i1];
    const int kernelBase = kernelPairOffset * 2;
    const int outBase = pairOffset * 2;
    for (int s = 0; s < batchCount; ++s) {
        const int base = s * pairStride * 2 + i0;
        const float2 b0 = kernelStack[kernelBase + base];
        const float2 b1 = kernelStack[kernelBase + base + 1];
        const int o = outBase + base;
        out[o] = (float2)(a0.x * b0.x - a0.y * b0.y, a0.x * b0.y + a0.y * b0.x);
        out[o + 1] = (float2)(a1.x * b1.x - a1.y * b1.y, a1.x * b1.y + a1.y * b1.x);
    }
}

__kernel void lensDiffMapSpectralR2CStack(__global const float* workStack,
                                          __global float4* dst,
                                          __global const float* naturalMatrix,
                                          __global const float* styleMatrix,
                                          int width,
                                          int height,
                                          int binCount,
                                          int rowStrideFloats,
                                          int sliceStrideFloats,
                                          float scale,
                                          float spectrumForce,
                                          float spectrumSaturation,
                                          int chromaticAffectsLuma,
                                          int sliceOffset) {
    const int x = (int)get_global_id(0);
    const int y = (int)get_global_id(1);
    if (x >= width || y >= height) return;
    const int idx = y * width + x;
    const int base = sliceOffset + y * rowStrideFloats + x;
    float3 natural = (float3)(0.0f);
    float3 styled = (float3)(0.0f);
    for (int i = 0; i < binCount && i < 9; ++i) {
        const float v = fmax(0.0f, workStack[base + i * sliceStrideFloats] * scale);
        natural.x += naturalMatrix[i] * v;
        natural.y += naturalMatrix[9 + i] * v;
        natural.z += naturalMatrix[18 + i] * v;
        styled.x += styleMatrix[i] * v;
        styled.y += styleMatrix[9 + i] * v;
        styled.z += styleMatrix[18 + i] * v;
    }
    float3 rgb = mix(natural, styled, saturateSafe(spectrumForce));
    rgb = fmax(rgb, (float3)(0.0f));
    const float gray = safeLuma3(rgb);
    rgb = (float3)(gray) + (rgb - (float3)(gray)) * fmax(0.0f, spectrumSaturation);
    if (!chromaticAffectsLuma) {
        const float target = safeLuma3(natural);
        const float current = safeLuma3(rgb);
        if (current > 1.0e-6f) rgb *= target / current;
    }
    dst[idx] = (float4)(rgb.x, rgb.y, rgb.z, 1.0f);
}

__kernel void lensDiffMapSpectralR2CAccumulate(__global const float* workStack,
                                               __global float4* dst,
                                               __global const float* naturalMatrix,
                                               __global const float* styleMatrix,
                                               int width,
                                               int height,
                                               int binCount,
                                               int rowStrideFloats,
                                               int sliceStrideFloats,
                                               float scale,
                                               float spectrumForce,
                                               float spectrumSaturation,
                                               int chromaticAffectsLuma,
                                               int sliceOffset,
                                               int zoneX,
                                               int zoneY,
                                               int xOffset,
                                               int yOffset,
                                               int regionWidth,
                                               int regionHeight) {
    const int gx = (int)get_global_id(0);
    const int gy = (int)get_global_id(1);
    if (gx >= regionWidth || gy >= regionHeight) return;
    const int x = gx + xOffset;
    const int y = gy + yOffset;
    const float denomX = (float)max(1, width - 1);
    const float denomY = (float)max(1, height - 1);
    const float px = ((float)x / denomX) * 2.0f;
    const float py = ((float)y / denomY) * 2.0f;
    const float wx = fmax(0.0f, 1.0f - fabs(px - (float)zoneX));
    const float wy = fmax(0.0f, 1.0f - fabs(py - (float)zoneY));
    const float w = wx * wy;
    if (w <= 0.0f) return;
    const int idx = y * width + x;
    const int base = sliceOffset + y * rowStrideFloats + x;
    float3 natural = (float3)(0.0f);
    float3 styled = (float3)(0.0f);
    for (int i = 0; i < binCount && i < 9; ++i) {
        const float v = fmax(0.0f, workStack[base + i * sliceStrideFloats] * scale);
        natural.x += naturalMatrix[i] * v;
        natural.y += naturalMatrix[9 + i] * v;
        natural.z += naturalMatrix[18 + i] * v;
        styled.x += styleMatrix[i] * v;
        styled.y += styleMatrix[9 + i] * v;
        styled.z += styleMatrix[18 + i] * v;
    }
    float3 rgb = mix(natural, styled, saturateSafe(spectrumForce));
    rgb = fmax(rgb, (float3)(0.0f));
    const float gray = safeLuma3(rgb);
    rgb = (float3)(gray) + (rgb - (float3)(gray)) * fmax(0.0f, spectrumSaturation);
    if (!chromaticAffectsLuma) {
        const float target = safeLuma3(natural);
        const float current = safeLuma3(rgb);
        if (current > 1.0e-6f) rgb *= target / current;
    }
    const float4 d = dst[idx];
    dst[idx] = (float4)(d.x + rgb.x * w, d.y + rgb.y * w, d.z + rgb.z * w, 1.0f);
}

)CLC",
R"CLC(
inline float3 lensDiffFinishSpectralR2CMap(float3 natural,
                                           float3 styled,
                                           float spectrumForce,
                                           float spectrumSaturation,
                                           int chromaticAffectsLuma) {
    float3 rgb = mix(natural, styled, saturateSafe(spectrumForce));
    rgb = fmax(rgb, (float3)(0.0f));
    const float gray = safeLuma3(rgb);
    rgb = (float3)(gray) + (rgb - (float3)(gray)) * fmax(0.0f, spectrumSaturation);
    if (!chromaticAffectsLuma) {
        const float target = safeLuma3(natural);
        const float current = safeLuma3(rgb);
        if (current > 1.0e-6f) rgb *= target / current;
    }
    return rgb;
}

__kernel void lensDiffMapSpectralR2CSplitAccumulate(
        __global const float* workStack,
        __global float4* dstEffect,
        __global float4* dstCore,
        __global float4* dstStructure,
        __global const float* naturalMatrix,
        __global const float* styleMatrix,
        int width,
        int height,
        int binCount,
        int rowStrideFloats,
        int sliceStrideFloats,
        float scale,
        float spectrumForce,
        float spectrumSaturation,
        int chromaticAffectsLuma,
        int sliceOffset,
        int zoneX,
        int zoneY,
        int xOffset,
        int yOffset,
        int regionWidth,
        int regionHeight,
        float coreShoulder,
        float structureShoulder,
        float coreGain,
        float structureGain,
        int writeCore,
        int writeStructure) {
    const int gx = (int)get_global_id(0);
    const int gy = (int)get_global_id(1);
    if (gx >= regionWidth || gy >= regionHeight) return;
    const int x = gx + xOffset;
    const int y = gy + yOffset;
    if (x < 0 || y < 0 || x >= width || y >= height) return;
    const float denomX = (float)max(1, width - 1);
    const float denomY = (float)max(1, height - 1);
    const float px = ((float)x / denomX) * 2.0f;
    const float py = ((float)y / denomY) * 2.0f;
    const float wx = fmax(0.0f, 1.0f - fabs(px - (float)zoneX));
    const float wy = fmax(0.0f, 1.0f - fabs(py - (float)zoneY));
    const float w = wx * wy;
    if (w <= 0.0f) return;

    const int base = sliceOffset + y * rowStrideFloats + x;
    const int localBinCount = min(binCount, 9);
    float3 coreNatural = (float3)(0.0f);
    float3 coreStyled = (float3)(0.0f);
    float3 structureNatural = (float3)(0.0f);
    float3 structureStyled = (float3)(0.0f);
    for (int i = 0; i < localBinCount; ++i) {
        const float vCore = fmax(0.0f, workStack[base + i * sliceStrideFloats] * scale);
        const float vStructure =
            fmax(0.0f, workStack[base + (localBinCount + i) * sliceStrideFloats] * scale);
        coreNatural.x += naturalMatrix[i] * vCore;
        coreNatural.y += naturalMatrix[9 + i] * vCore;
        coreNatural.z += naturalMatrix[18 + i] * vCore;
        coreStyled.x += styleMatrix[i] * vCore;
        coreStyled.y += styleMatrix[9 + i] * vCore;
        coreStyled.z += styleMatrix[18 + i] * vCore;
        structureNatural.x += naturalMatrix[i] * vStructure;
        structureNatural.y += naturalMatrix[9 + i] * vStructure;
        structureNatural.z += naturalMatrix[18 + i] * vStructure;
        structureStyled.x += styleMatrix[i] * vStructure;
        structureStyled.y += styleMatrix[9 + i] * vStructure;
        structureStyled.z += styleMatrix[18 + i] * vStructure;
    }
    float3 coreRgb = lensDiffFinishSpectralR2CMap(coreNatural, coreStyled,
                                                  spectrumForce, spectrumSaturation,
                                                  chromaticAffectsLuma);
    float3 structureRgb = lensDiffFinishSpectralR2CMap(structureNatural, structureStyled,
                                                       spectrumForce, spectrumSaturation,
                                                       chromaticAffectsLuma);
    if (coreShoulder > 0.0f) {
        coreRgb.x = softShoulderValue(coreRgb.x, coreShoulder);
        coreRgb.y = softShoulderValue(coreRgb.y, coreShoulder);
        coreRgb.z = softShoulderValue(coreRgb.z, coreShoulder);
    }
    if (structureShoulder > 0.0f) {
        structureRgb.x = softShoulderValue(structureRgb.x, structureShoulder);
        structureRgb.y = softShoulderValue(structureRgb.y, structureShoulder);
        structureRgb.z = softShoulderValue(structureRgb.z, structureShoulder);
    }
    const float3 effectRgb = coreRgb * fmax(coreGain, 0.0f) +
                             structureRgb * fmax(structureGain, 0.0f);
    const int idx = y * width + x;
    const float4 de = dstEffect[idx];
    dstEffect[idx] = (float4)(de.x + effectRgb.x * w,
                              de.y + effectRgb.y * w,
                              de.z + effectRgb.z * w,
                              1.0f);
    if (writeCore) {
        const float4 dc = dstCore[idx];
        dstCore[idx] = (float4)(dc.x + coreRgb.x * w,
                                dc.y + coreRgb.y * w,
                                dc.z + coreRgb.z * w,
                                1.0f);
    }
    if (writeStructure) {
        const float4 ds = dstStructure[idx];
        dstStructure[idx] = (float4)(ds.x + structureRgb.x * w,
                                     ds.y + structureRgb.y * w,
                                     ds.z + structureRgb.z * w,
                                     1.0f);
    }
}

__kernel void lensDiffCompositePackBuffer(__global const float4* linearSrcNative,
                                          __global const float4* redistributed,
                                          __global const float4* effect,
                                          __global uchar* dst,
                                          int nativeWidth,
                                          int nativeHeight,
                                          int width,
                                          int height,
                                          float effectGain,
                                          float coreCompensation,
                                          float maxRedistributedSubtractScale,
                                          long rowBytes,
                                          int renderX1,
                                          int renderY1,
                                          int renderWidth,
                                          int renderHeight,
                                          int srcBoundsX1,
                                          int srcBoundsY1,
                                          int dstBoundsX1,
                                          int dstBoundsY1,
                                          int transfer,
                                          int encodeFinal,
                                          int preserveSourceAlpha) {
    const int gx = (int)get_global_id(0);
    const int gy = (int)get_global_id(1);
    if (gx >= renderWidth || gy >= renderHeight) return;
    const int hostX = renderX1 + gx;
    const int hostY = renderY1 + gy;
    const int nX = hostX - srcBoundsX1;
    const int nY = hostY - srcBoundsY1;
    if (nX < 0 || nY < 0 || nX >= nativeWidth || nY >= nativeHeight) return;
    const float sx = width == nativeWidth ? (float)nX : ((float)nX + 0.5f) * (float)width / (float)nativeWidth - 0.5f;
    const float sy = height == nativeHeight ? (float)nY : ((float)nY + 0.5f) * (float)height / (float)nativeHeight - 0.5f;
    const float4 src = linearSrcNative[nY * nativeWidth + nX];
    const float4 redist = sampleRgbaLinear(redistributed, width, height, sx, sy);
    const float4 eff = sampleRgbaLinear(effect, width, height, sx, sy);
    const float3 raw = fmax((float3)(0.0f), src.xyz - coreCompensation * redist.xyz + effectGain * eff.xyz);
    const float3 floorRgb = fmax((float3)(0.0f), src.xyz - redist.xyz * maxRedistributedSubtractScale);
    const float3 out = fmax(raw, floorRgb);
    float4 rgba = (float4)(out.x, out.y, out.z, src.w);
    if (encodeFinal) rgba = encodeTransfer(rgba, transfer);
    if (preserveSourceAlpha) rgba.w = src.w;
    __global float* outP = (__global float*)(dst + (long)(hostY - dstBoundsY1) * rowBytes + (long)(hostX - dstBoundsX1) * 16L);
    outP[0] = rgba.x;
    outP[1] = rgba.y;
    outP[2] = rgba.z;
    outP[3] = rgba.w;
}

__kernel void lensDiffCompositePackImage(__global const float4* linearSrcNative,
                                         __global const float4* redistributed,
                                         __global const float4* effect,
                                         write_only image2d_t dst,
                                         int nativeWidth,
                                         int nativeHeight,
                                         int width,
                                         int height,
                                         float effectGain,
                                         float coreCompensation,
                                         float maxRedistributedSubtractScale,
                                         int renderX1,
                                         int renderY1,
                                         int renderWidth,
                                         int renderHeight,
                                         int srcBoundsX1,
                                         int srcBoundsY1,
                                         int dstBoundsX1,
                                         int dstBoundsY1,
                                         int transfer,
                                         int encodeFinal,
                                         int preserveSourceAlpha) {
    const int gx = (int)get_global_id(0);
    const int gy = (int)get_global_id(1);
    if (gx >= renderWidth || gy >= renderHeight) return;
    const int hostX = renderX1 + gx;
    const int hostY = renderY1 + gy;
    const int nX = hostX - srcBoundsX1;
    const int nY = hostY - srcBoundsY1;
    if (nX < 0 || nY < 0 || nX >= nativeWidth || nY >= nativeHeight) return;
    const float sx = width == nativeWidth ? (float)nX : ((float)nX + 0.5f) * (float)width / (float)nativeWidth - 0.5f;
    const float sy = height == nativeHeight ? (float)nY : ((float)nY + 0.5f) * (float)height / (float)nativeHeight - 0.5f;
    const float4 src = linearSrcNative[nY * nativeWidth + nX];
    const float4 redist = sampleRgbaLinear(redistributed, width, height, sx, sy);
    const float4 eff = sampleRgbaLinear(effect, width, height, sx, sy);
    const float3 raw = fmax((float3)(0.0f), src.xyz - coreCompensation * redist.xyz + effectGain * eff.xyz);
    const float3 floorRgb = fmax((float3)(0.0f), src.xyz - redist.xyz * maxRedistributedSubtractScale);
    const float3 out = fmax(raw, floorRgb);
    float4 rgba = (float4)(out.x, out.y, out.z, src.w);
    if (encodeFinal) rgba = encodeTransfer(rgba, transfer);
    if (preserveSourceAlpha) rgba.w = src.w;
    write_imagef(dst, (int2)(hostX - dstBoundsX1, hostY - dstBoundsY1), rgba);
}
)CLC",
R"CLC(
// ---------------------------------------------------------------------------
// GPU PSF raw synthesis: embed complex pupil into raw FFT grid and resample
// the shifted raw PSF into unnormalized base kernels. Final shaping/finalize
// stays on the shared CPU reference implementation so the PSF look is
// bit-identical apart from FFT rounding.
// ---------------------------------------------------------------------------

typedef struct {
    int size;
    int hasPhase;
    float rotationRad;
    float outerRadius;
    float pupilDecenterX;
    float pupilDecenterY;
    float phaseDefocus;
    float phaseAstigmatism0;
    float phaseAstigmatism45;
    float phaseComaX;
    float phaseComaY;
    float phaseSpherical;
    float phaseTrefoilX;
    float phaseTrefoilY;
    float phaseSecondaryAstigmatism0;
    float phaseSecondaryAstigmatism45;
    float phaseQuadrafoil0;
    float phaseQuadrafoil45;
    float phaseSecondaryComaX;
    float phaseSecondaryComaY;
} LensDiffPhaseRasterParams;

inline float lensDiffPhaseWavesEval(const LensDiffPhaseRasterParams* p, float px, float py) {
    const float sx = px - p->pupilDecenterX;
    const float sy = py - p->pupilDecenterY;
    const float r2 = sx * sx + sy * sy;
    if (r2 > 1.0f) {
        return 0.0f;
    }
    const float defocus = 1.7320508075688772f * (2.0f * r2 - 1.0f);
    const float astig0 = 2.4494897427831781f * (sx * sx - sy * sy);
    const float astig45 = 2.4494897427831781f * (2.0f * sx * sy);
    const float comaX = 2.8284271247461901f * ((3.0f * r2 - 2.0f) * sx);
    const float comaY = 2.8284271247461901f * ((3.0f * r2 - 2.0f) * sy);
    const float spherical = 2.2360679774997898f * (6.0f * r2 * r2 - 6.0f * r2 + 1.0f);
    const float trefoilX = 2.8284271247461901f * (sx * sx * sx - 3.0f * sx * sy * sy);
    const float trefoilY = 2.8284271247461901f * (3.0f * sx * sx * sy - sy * sy * sy);
    const float secondaryAstigRadial = (4.0f * r2 - 3.0f);
    const float secondaryAstig0 = 3.1622776601683795f * secondaryAstigRadial * (sx * sx - sy * sy);
    const float secondaryAstig45 = 3.1622776601683795f * secondaryAstigRadial * (2.0f * sx * sy);
    const float quadrafoil0 = 3.1622776601683795f * (sx * sx * sx * sx - 6.0f * sx * sx * sy * sy + sy * sy * sy * sy);
    const float quadrafoil45 = 3.1622776601683795f * (4.0f * sx * sy * (sx * sx - sy * sy));
    const float secondaryComaRadial = (10.0f * r2 * r2 - 12.0f * r2 + 3.0f);
    const float secondaryComaX = 3.4641016151377544f * secondaryComaRadial * sx;
    const float secondaryComaY = 3.4641016151377544f * secondaryComaRadial * sy;
    return p->phaseDefocus * defocus +
           p->phaseAstigmatism0 * astig0 +
           p->phaseAstigmatism45 * astig45 +
           p->phaseComaX * comaX +
           p->phaseComaY * comaY +
           p->phaseSpherical * spherical +
           p->phaseTrefoilX * trefoilX +
           p->phaseTrefoilY * trefoilY +
           p->phaseSecondaryAstigmatism0 * secondaryAstig0 +
           p->phaseSecondaryAstigmatism45 * secondaryAstig45 +
           p->phaseQuadrafoil0 * quadrafoil0 +
           p->phaseQuadrafoil45 * quadrafoil45 +
           p->phaseSecondaryComaX * secondaryComaX +
           p->phaseSecondaryComaY * secondaryComaY;
}

__kernel void lensDiffEmbedPupilSpectrum(__global const float* pupilStack,
                                         __global const LensDiffPhaseRasterParams* phaseParams,
                                         int pupilSize,
                                         int rawSize,
                                         int offset,
                                         int pupilBankStride,
                                         int binsPerBank,
                                         int totalBins,
                                         __global float2* spectrum) {
    const int x = (int)get_global_id(0);
    const int gy = (int)get_global_id(1);
    const int bin = gy / pupilSize;
    const int y = gy - bin * pupilSize;
    if (x >= pupilSize || y >= pupilSize || bin >= totalBins) return;
    const int bank = bin / binsPerBank;
    const float amplitude = pupilStack[(long)bank * (long)pupilBankStride + (long)y * pupilSize + x];
    float phase = 0.0f;
    const LensDiffPhaseRasterParams p = phaseParams[bin];
    if (p.hasPhase != 0 && amplitude > 0.0f) {
        const float nx = (((float)x + 0.5f) / (float)pupilSize - 0.5f) * 2.0f;
        const float ny = (((float)y + 0.5f) / (float)pupilSize - 0.5f) * 2.0f;
        const float radius = sqrt(nx * nx + ny * ny);
        if (radius <= p.outerRadius) {
            const float cs = cos(-p.rotationRad);
            const float sn = sin(-p.rotationRad);
            const float rx = nx * cs - ny * sn;
            const float ry = nx * sn + ny * cs;
            const float px = rx / p.outerRadius;
            const float py = ry / p.outerRadius;
            phase = lensDiffPhaseWavesEval(&p, px, py);
        }
    }
    const float phaseRadians = phase * (2.0f * 3.14159265358979323846f);
    const float cr = cos(phaseRadians);
    const float sr = sin(phaseRadians);
    const long slice = (long)rawSize * rawSize;
    const long index = (long)bin * slice + (long)(y + offset) * rawSize + (x + offset);
    spectrum[index] = (float2)(amplitude * cr, amplitude * sr);
}

inline float lensDiffShiftedNorm(__global const float2* slice, int rawSize, int x, int y) {
    const int halfSize = rawSize / 2;
    const int sx = (x + halfSize) % rawSize;
    const int sy = (y + halfSize) % rawSize;
    const float2 v = slice[(long)sy * rawSize + sx];
    return v.x * v.x + v.y * v.y;
}

inline float lensDiffSampleRawBilinear(__global const float2* slice, int rawSize, float x, float y) {
    if (x < 0.0f || y < 0.0f || x > (float)(rawSize - 1) || y > (float)(rawSize - 1)) {
        return 0.0f;
    }
    const int x0 = (int)floor(x);
    const int y0 = (int)floor(y);
    const int x1 = min(x0 + 1, rawSize - 1);
    const int y1 = min(y0 + 1, rawSize - 1);
    const float tx = x - (float)x0;
    const float ty = y - (float)y0;
    const float v00 = lensDiffShiftedNorm(slice, rawSize, x0, y0);
    const float v10 = lensDiffShiftedNorm(slice, rawSize, x1, y0);
    const float v01 = lensDiffShiftedNorm(slice, rawSize, x0, y1);
    const float v11 = lensDiffShiftedNorm(slice, rawSize, x1, y1);
    const float vx0 = v00 + (v10 - v00) * tx;
    const float vx1 = v01 + (v11 - v01) * tx;
    return vx0 + (vx1 - vx0) * ty;
}

inline float lensDiffSampleRawFiltered(__global const float2* slice,
                                       int rawSize,
                                       float x,
                                       float y,
                                       float footprint) {
    if (footprint <= 1.0f) {
        return lensDiffSampleRawBilinear(slice, rawSize, x, y);
    }
    int taps = (int)ceil(footprint);
    taps = max(2, min(6, taps));
    const float step = footprint / (float)taps;
    float sum = 0.0f;
    for (int ty = 0; ty < taps; ++ty) {
        const float oy = ((float)ty + 0.5f) * step - footprint * 0.5f;
        for (int tx = 0; tx < taps; ++tx) {
            const float ox = ((float)tx + 0.5f) * step - footprint * 0.5f;
            sum += lensDiffSampleRawBilinear(slice, rawSize, x + ox, y + oy);
        }
    }
    return sum / (float)(taps * taps);
}

__kernel void lensDiffResampleBaseKernels(__global const float2* spectra,
                                          __global const float* invScales,
                                          int rawSize,
                                          int supportRadius,
                                          int kernelSize,
                                          int totalBins,
                                          __global float* outKernels) {
    const int gx = (int)get_global_id(0);
    const int gy = (int)get_global_id(1);
    const int bin = gy / kernelSize;
    const int ky = gy - bin * kernelSize;
    if (gx >= kernelSize || bin >= totalBins) return;
    const float inv = invScales[bin];
    const float rawCenter = ((rawSize & 1) == 0) ? ((float)rawSize * 0.5f)
                                                 : ((float)(rawSize - 1) * 0.5f);
    const float kernelCenter = (float)(kernelSize - 1) * 0.5f;
    const float dx = (float)gx - kernelCenter;
    const float dy = (float)ky - kernelCenter;
    const float sx = rawCenter + dx * inv;
    const float sy = rawCenter + dy * inv;
    const long spectrumSlice = (long)rawSize * rawSize;
    __global const float2* slice = spectra + (long)bin * spectrumSlice;
    const long kernelCount = (long)kernelSize * kernelSize;
    outKernels[(long)bin * kernelCount + (long)ky * kernelSize + gx] =
        lensDiffSampleRawFiltered(slice, rawSize, sx, sy, inv);
}

__kernel void lensDiffScatterKernelToRealStrideSlice(__global const float* kernelValues,
                                                     __global float* dst,
                                                     int kernelSize,
                                                     int paddedWidth,
                                                     int paddedHeight,
                                                     int rowStrideFloats,
                                                     int sliceStrideFloats,
                                                     int sliceIndex,
                                                     int valueOffset) {
    const int x = (int)get_global_id(0);
    const int y = (int)get_global_id(1);
    if (x >= kernelSize || y >= kernelSize) return;
    const int center = kernelSize / 2;
    const int px = (x - center + paddedWidth) % paddedWidth;
    const int py = (y - center + paddedHeight) % paddedHeight;
    dst[(long)sliceIndex * sliceStrideFloats + (long)py * rowStrideFloats + px] =
        kernelValues[(long)valueOffset + (long)y * kernelSize + x];
}

)CLC",
R"CLC(
// GPU PSF finalize kernels (normalize, radial mean, anisotropy shape,
// structure residual, ring statistics, crop/taper/normalize).
__kernel void lensDiffStackReducePartials(__global const float* values,
                                          __global float* partials,
                                          int countPerSlice,
                                          int blocksPerSlice) {
    const int group = (int)get_group_id(0);
    const int slice = group / blocksPerSlice;
    const int block = group - slice * blocksPerSlice;
    const int lid = (int)get_local_id(0);
    const long base = (long)slice * countPerSlice;
    const long stride = (long)blocksPerSlice * 256L;
    float sum = 0.0f;
    for (long index = (long)block * 256L + lid; index < countPerSlice; index += stride) {
        sum += values[base + index];
    }
    __local float scratch[256];
    scratch[lid] = sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int offset = 128; offset > 0; offset >>= 1) {
        if (lid < offset) scratch[lid] += scratch[lid + offset];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0) partials[group] = scratch[0];
}

__kernel void lensDiffStackReduceSums(__global const float* partials,
                                      __global float* sums,
                                      int blocksPerSlice,
                                      int sliceCount) {
    const int gid = (int)get_global_id(0);
    if (gid >= sliceCount) return;
    float total = 0.0f;
    const int base = gid * blocksPerSlice;
    for (int i = 0; i < blocksPerSlice; ++i) {
        total += partials[base + i];
    }
    sums[gid] = total;
}

__kernel void lensDiffScaleSlices(__global float* values,
                                  __global const float* sums,
                                  int countPerSlice,
                                  int sliceCount,
                                  float epsilon) {
    const long index = (long)get_global_id(0);
    if (index >= (long)countPerSlice * sliceCount) return;
    const int slice = (int)(index / countPerSlice);
    const float total = sums[slice];
    const float scale = total > epsilon ? (1.0f / total) : 1.0f;
    values[index] *= scale;
}

__kernel void lensDiffExpandMeanRings(__global const float* ringSums,
                                      __global const int* ringOffsets,
                                      __global float* meanKernels,
                                      int kernelSize,
                                      int radiusMax,
                                      int sliceCount) {
    const int gx = (int)get_global_id(0);
    const int gy = (int)get_global_id(1);
    const int slice = gy / kernelSize;
    const int y = gy - slice * kernelSize;
    if (gx >= kernelSize || slice >= sliceCount) return;
    const float center = (float)(kernelSize - 1) * 0.5f;
    const float dx = (float)gx - center;
    const float dy = (float)y - center;
    const int r = min(radiusMax, (int)round(sqrt(dx * dx + dy * dy)));
    int count = ringOffsets[r + 1] - ringOffsets[r];
    if (count < 1) count = 1;
    const int bins = radiusMax + 1;
    meanKernels[(long)slice * kernelSize * kernelSize + (long)y * kernelSize + gx] =
        ringSums[(long)slice * bins + r] / (float)count;
}

__kernel void lensDiffReshapeBatched(__global const float* base,
                                     __global const float* mean,
                                     __global float* shaped,
                                     float gain,
                                     int countPerSlice,
                                     int sliceCount) {
    const long index = (long)get_global_id(0);
    if (index >= (long)countPerSlice * sliceCount) return;
    const float meanValue = mean[index];
    const float residual = base[index] - meanValue;
    shaped[index] = fmax(0.0f, meanValue + residual * gain);
}

__kernel void lensDiffPositiveResidualBatched(__global const float* shaped,
                                              __global const float* mean,
                                              __global float* structure,
                                              int countPerSlice,
                                              int sliceCount) {
    const long index = (long)get_global_id(0);
    if (index >= (long)countPerSlice * sliceCount) return;
    structure[index] = fmax(0.0f, shaped[index] - mean[index]);
}

__kernel void lensDiffRingSumKernel(__global const float* values,
                                    __global const int* offsets,
                                    __global const int* pixels,
                                    int countPerSlice,
                                    int ringCount,
                                    int sliceCount,
                                    __global float* ringSums) {
    const int gid = (int)get_global_id(0);
    if (gid >= sliceCount * ringCount) return;
    const int slice = gid / ringCount;
    const int ring = gid - slice * ringCount;
    const int start = offsets[ring];
    const int end = offsets[ring + 1];
    const long base = (long)slice * countPerSlice;
    float sum = 0.0f;
    for (int i = start; i < end; ++i) {
        sum += values[base + pixels[i]];
    }
    ringSums[gid] = sum;
}

__kernel void lensDiffRingEnergyPeakKernel(__global const float* values,
                                           __global const int* offsets,
                                           __global const int* pixels,
                                           int countPerSlice,
                                           int ringCount,
                                           int sliceCount,
                                           __global float* ringEnergy,
                                           __global float* ringPeak) {
    const int gid = (int)get_global_id(0);
    if (gid >= sliceCount * ringCount) return;
    const int slice = gid / ringCount;
    const int ring = gid - slice * ringCount;
    const int start = offsets[ring];
    const int end = offsets[ring + 1];
    const long base = (long)slice * countPerSlice;
    float energy = 0.0f;
    float peak = 0.0f;
    for (int i = start; i < end; ++i) {
        const float value = values[base + pixels[i]];
        energy += value;
        peak = fmax(peak, value);
    }
    ringEnergy[gid] = energy;
    ringPeak[gid] = peak;
}

__kernel void lensDiffCropKernelBatched(__global const float* src,
                                        __global float* dst,
                                        int srcSize,
                                        int radius,
                                        int dstSize,
                                        int sliceCount) {
    const int gx = (int)get_global_id(0);
    const int gy = (int)get_global_id(1);
    const int slice = gy / dstSize;
    const int y = gy - slice * dstSize;
    if (gx >= dstSize || slice >= sliceCount) return;
    const int srcCenter = srcSize / 2;
    const int sx = srcCenter - radius + gx;
    const int sy = srcCenter - radius + y;
    const long srcCount = (long)srcSize * srcSize;
    const long dstCount = (long)dstSize * dstSize;
    dst[(long)slice * dstCount + (long)y * dstSize + gx] =
        src[(long)slice * srcCount + (long)sy * srcSize + sx];
}

__kernel void lensDiffTaperKernelBatched(__global float* kernels,
                                         int size,
                                         int supportRadius,
                                         int sliceCount) {
    const int gx = (int)get_global_id(0);
    const int gy = (int)get_global_id(1);
    const int slice = gy / size;
    const int y = gy - slice * size;
    if (gx >= size || slice >= sliceCount) return;
    const float center = (float)(size - 1) * 0.5f;
    const float extent = fmax(1.0f, (float)supportRadius);
    const float fadeWidth = fmax(6.0f, fmin(24.0f, extent * 0.04f));
    const float fadeStart = fmax(0.0f, extent - fadeWidth);
    const float dx = (float)gx - center;
    const float dy = (float)y - center;
    const float radius = sqrt(dx * dx + dy * dy);
    float weight = 0.0f;
    if (radius < extent) {
        const float t = fmin(fmax((radius - fadeStart) / fmax(fadeWidth, 1.0e-6f), 0.0f), 1.0f);
        const float s = t * t * (3.0f - 2.0f * t);
        weight = fmax(0.0f, cos(s * 3.14159265358979323846f * 0.5f));
    }
    const long index = (long)slice * size * size + (long)y * size + gx;
    kernels[index] *= weight;
}
)CLC"};

struct ClMemDeleter {
    void operator()(cl_mem value) const noexcept {
        if (value != nullptr) {
            clReleaseMemObject(value);
        }
    }
};

struct ClKernelDeleter {
    void operator()(cl_kernel value) const noexcept {
        if (value != nullptr) {
            clReleaseKernel(value);
        }
    }
};

using UniqueMem = std::unique_ptr<std::remove_pointer<cl_mem>::type, ClMemDeleter>;

// cl_kernel objects carry per-launch argument state, so a cached handle
// must never be shared across threads (two render threads would race on
// clSetKernelArg). makeKernel() therefore hands out non-owning borrowed
// handles from a per-thread cache; the cache owns the lifetimes and
// releases them when the thread exits.
struct UniqueKernel {
    cl_kernel handle = nullptr;

    UniqueKernel() = default;
    explicit UniqueKernel(cl_kernel value) noexcept
        : handle(value) {}
    cl_kernel get() const noexcept { return handle; }
    explicit operator bool() const noexcept { return handle != nullptr; }
};

struct OwningClKernel {
    cl_kernel kernel = nullptr;

    OwningClKernel() = default;
    explicit OwningClKernel(cl_kernel value) noexcept
        : kernel(value) {}
    OwningClKernel(OwningClKernel&& other) noexcept
        : kernel(other.kernel) {
        other.kernel = nullptr;
    }
    OwningClKernel& operator=(OwningClKernel&& other) noexcept {
        if (this != &other) {
            if (kernel != nullptr) {
                clReleaseKernel(kernel);
            }
            kernel = other.kernel;
            other.kernel = nullptr;
        }
        return *this;
    }
    OwningClKernel(const OwningClKernel&) = delete;
    OwningClKernel& operator=(const OwningClKernel&) = delete;
    ~OwningClKernel() {
        if (kernel != nullptr) {
            clReleaseKernel(kernel);
            kernel = nullptr;
        }
    }
};

std::string clErrorText(cl_int err) {
    switch (err) {
        case CL_SUCCESS: return "CL_SUCCESS";
        case CL_DEVICE_NOT_FOUND: return "CL_DEVICE_NOT_FOUND";
        case CL_DEVICE_NOT_AVAILABLE: return "CL_DEVICE_NOT_AVAILABLE";
        case CL_COMPILER_NOT_AVAILABLE: return "CL_COMPILER_NOT_AVAILABLE";
        case CL_MEM_OBJECT_ALLOCATION_FAILURE: return "CL_MEM_OBJECT_ALLOCATION_FAILURE";
        case CL_OUT_OF_RESOURCES: return "CL_OUT_OF_RESOURCES";
        case CL_OUT_OF_HOST_MEMORY: return "CL_OUT_OF_HOST_MEMORY";
        case CL_PROFILING_INFO_NOT_AVAILABLE: return "CL_PROFILING_INFO_NOT_AVAILABLE";
        case CL_MEM_COPY_OVERLAP: return "CL_MEM_COPY_OVERLAP";
        case CL_IMAGE_FORMAT_MISMATCH: return "CL_IMAGE_FORMAT_MISMATCH";
        case CL_IMAGE_FORMAT_NOT_SUPPORTED: return "CL_IMAGE_FORMAT_NOT_SUPPORTED";
        case CL_BUILD_PROGRAM_FAILURE: return "CL_BUILD_PROGRAM_FAILURE";
        case CL_INVALID_VALUE: return "CL_INVALID_VALUE";
        case CL_INVALID_DEVICE_TYPE: return "CL_INVALID_DEVICE_TYPE";
        case CL_INVALID_PLATFORM: return "CL_INVALID_PLATFORM";
        case CL_INVALID_DEVICE: return "CL_INVALID_DEVICE";
        case CL_INVALID_CONTEXT: return "CL_INVALID_CONTEXT";
        case CL_INVALID_QUEUE_PROPERTIES: return "CL_INVALID_QUEUE_PROPERTIES";
        case CL_INVALID_COMMAND_QUEUE: return "CL_INVALID_COMMAND_QUEUE";
        case CL_INVALID_HOST_PTR: return "CL_INVALID_HOST_PTR";
        case CL_INVALID_MEM_OBJECT: return "CL_INVALID_MEM_OBJECT";
        case CL_INVALID_IMAGE_FORMAT_DESCRIPTOR: return "CL_INVALID_IMAGE_FORMAT_DESCRIPTOR";
        case CL_INVALID_IMAGE_SIZE: return "CL_INVALID_IMAGE_SIZE";
        case CL_INVALID_SAMPLER: return "CL_INVALID_SAMPLER";
        case CL_INVALID_BINARY: return "CL_INVALID_BINARY";
        case CL_INVALID_BUILD_OPTIONS: return "CL_INVALID_BUILD_OPTIONS";
        case CL_INVALID_PROGRAM: return "CL_INVALID_PROGRAM";
        case CL_INVALID_PROGRAM_EXECUTABLE: return "CL_INVALID_PROGRAM_EXECUTABLE";
        case CL_INVALID_KERNEL_NAME: return "CL_INVALID_KERNEL_NAME";
        case CL_INVALID_KERNEL_DEFINITION: return "CL_INVALID_KERNEL_DEFINITION";
        case CL_INVALID_KERNEL: return "CL_INVALID_KERNEL";
        case CL_INVALID_ARG_INDEX: return "CL_INVALID_ARG_INDEX";
        case CL_INVALID_ARG_VALUE: return "CL_INVALID_ARG_VALUE";
        case CL_INVALID_ARG_SIZE: return "CL_INVALID_ARG_SIZE";
        case CL_INVALID_KERNEL_ARGS: return "CL_INVALID_KERNEL_ARGS";
        case CL_INVALID_WORK_DIMENSION: return "CL_INVALID_WORK_DIMENSION";
        case CL_INVALID_WORK_GROUP_SIZE: return "CL_INVALID_WORK_GROUP_SIZE";
        case CL_INVALID_WORK_ITEM_SIZE: return "CL_INVALID_WORK_ITEM_SIZE";
        case CL_INVALID_GLOBAL_OFFSET: return "CL_INVALID_GLOBAL_OFFSET";
        case CL_INVALID_EVENT_WAIT_LIST: return "CL_INVALID_EVENT_WAIT_LIST";
        case CL_INVALID_EVENT: return "CL_INVALID_EVENT";
        case CL_INVALID_OPERATION: return "CL_INVALID_OPERATION";
        case CL_INVALID_GL_OBJECT: return "CL_INVALID_GL_OBJECT";
        case CL_INVALID_BUFFER_SIZE: return "CL_INVALID_BUFFER_SIZE";
        case CL_INVALID_MIP_LEVEL: return "CL_INVALID_MIP_LEVEL";
        default: break;
    }
    std::ostringstream os;
    os << "CL_ERROR_" << static_cast<int>(err);
    return os.str();
}

bool setError(std::string* error, const std::string& text) {
    if (error != nullptr) {
        *error = text;
    }
    return false;
}

bool checkCl(cl_int err, const char* what, std::string* error) {
    if (err == CL_SUCCESS) {
        return true;
    }
    return setError(error, std::string(what) + ":" + clErrorText(err));
}

std::size_t roundUp(std::size_t value, std::size_t group) {
    return ((value + group - 1U) / group) * group;
}

int nextPowerOfTwo(int v) {
    int out = 1;
    while (out < v) {
        out <<= 1;
    }
    return out;
}

// Smallest 5-smooth size >= value (prime factors 2, 3 and 5 only), matching
// the CUDA and Metal padding policy so large kernels do not waste up to 2x
// per dimension on power-of-two padding.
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
    // Multiple of 4 keeps VkFFT R2C row pitch (paddedWidth + 2) valid for
    // every padded width and slice offsets 16-byte aligned.
    for (int n = value;; ++n) {
        if ((n % 4) == 0 && isFiveSmooth(n)) {
            return n;
        }
    }
}

std::uint64_t hashKernelValues(const LensDiffKernel& kernel) {
    // Hash up to 16K values spread across the whole kernel: full hashing
    // of 2049x2049 kernels every frame is slow, and head/tail-only
    // sampling collides because tapered PSF borders are zero.
    const std::uint64_t prime = 1099511628211ull;
    std::uint64_t hash = 1469598103934665603ull;
    const auto mix = [&hash, prime](std::uint64_t value) {
        hash ^= value;
        hash *= prime;
    };
    const std::size_t count = kernel.values.size();
    mix(static_cast<std::uint64_t>(count));
    mix(static_cast<std::uint64_t>(static_cast<std::uint32_t>(kernel.size)));
    if (count == 0) {
        return hash;
    }
    constexpr std::size_t kMaxSamples = 16384U;
    const std::size_t stride = std::max<std::size_t>(1U, count / kMaxSamples);
    for (std::size_t i = 0; i < count; i += stride) {
        std::uint32_t bits = 0u;
        const float value = kernel.values[i];
        std::memcpy(&bits, &value, sizeof(bits));
        mix(static_cast<std::uint64_t>(bits));
    }
    std::uint32_t tailBits = 0u;
    const float tail = kernel.values[count - 1U];
    std::memcpy(&tailBits, &tail, sizeof(tailBits));
    mix(static_cast<std::uint64_t>(tailBits));
    return hash;
}

std::string sourceSpectrumCacheKey(cl_mem source, int paddedWidth, int paddedHeight) {
    return std::to_string(reinterpret_cast<std::uintptr_t>(source)) + ":" +
           std::to_string(paddedWidth) + "x" + std::to_string(paddedHeight);
}

std::string kernelSpectrumCacheKey(const LensDiffKernel& kernel, int paddedWidth, int paddedHeight) {
    return std::to_string(paddedWidth) + "x" + std::to_string(paddedHeight) + ":" +
           std::to_string(kernel.size) + ":" + std::to_string(hashKernelValues(kernel));
}

struct ProgramKey {
    cl_context context = nullptr;
    cl_device_id device = nullptr;

    bool operator==(const ProgramKey& other) const noexcept {
        return context == other.context && device == other.device;
    }
};

struct ProgramKeyHasher {
    std::size_t operator()(const ProgramKey& key) const noexcept {
        return reinterpret_cast<std::uintptr_t>(key.context) ^
               (reinterpret_cast<std::uintptr_t>(key.device) >> 4U);
    }
};

struct ProgramEntry {
    cl_program program = nullptr;

    ~ProgramEntry() {
        if (program != nullptr) {
            clReleaseProgram(program);
            program = nullptr;
        }
    }
};

std::mutex gProgramMutex;
std::unordered_map<ProgramKey, std::shared_ptr<ProgramEntry>, ProgramKeyHasher> gPrograms;

std::size_t openClDeviceTotalMemoryBytes(cl_device_id device) {
    if (device == nullptr) {
        return 0;
    }
    static std::mutex deviceMemoryMutex;
    static std::unordered_map<cl_device_id, std::size_t> deviceMemoryCache;
    {
        std::lock_guard<std::mutex> lock(deviceMemoryMutex);
        const auto found = deviceMemoryCache.find(device);
        if (found != deviceMemoryCache.end()) {
            return found->second;
        }
    }
    cl_ulong totalBytes = 0;
    const cl_int err = clGetDeviceInfo(device, CL_DEVICE_GLOBAL_MEM_SIZE,
                                       sizeof(totalBytes), &totalBytes, nullptr);
    const std::size_t bytes =
        (err == CL_SUCCESS && totalBytes > 0) ? static_cast<std::size_t>(totalBytes) : 0U;
    std::lock_guard<std::mutex> lock(deviceMemoryMutex);
    deviceMemoryCache.emplace(device, bytes);
    return bytes;
}

struct OpenClBudgetSetting {
    std::size_t bytes = 0;
    bool explicitValue = false;
};

OpenClBudgetSetting parseOpenClBudgetSetting(const char* envName, std::size_t defaultBytes) {
    if (const char* env = std::getenv(envName); env != nullptr && *env != '\0') {
        const long long parsed = std::atoll(env);
        if (parsed > 0) {
            return {static_cast<std::size_t>(parsed) * 1024ull * 1024ull, true};
        }
    }
    return {defaultBytes, false};
}

std::size_t openClAutoCapBudget(std::size_t configured, cl_device_id device, std::size_t floorBytes) {
    const std::size_t totalBytes = openClDeviceTotalMemoryBytes(device);
    if (totalBytes == 0) {
        return configured;
    }
    // Mirror CUDA's constrained-VRAM behavior: keep large FFT scratch and
    // persistent spectrum retention near one third of device memory when no
    // explicit override is requested.
    const std::size_t cap = std::max(floorBytes, totalBytes / 3U);
    return std::min(configured, cap);
}

struct PersistentKernelSpectrum {
    UniqueMem spectrum;
    std::size_t bytes = 0;
    std::uint64_t lastUsedStamp = 0;
};

std::atomic<bool> gOpenClCacheTrimRequested {false};
std::mutex gPersistentKernelSpectrumMutex;
std::unordered_map<std::string, std::shared_ptr<PersistentKernelSpectrum>> gPersistentKernelSpectra;
std::size_t gPersistentKernelSpectrumBytes = 0;
std::uint64_t gPersistentKernelSpectrumNextStamp = 1;
// A 9-zone x 5-bin field render needs ~2.25 GiB of half-width kernel
// spectra at 4K; keep enough room for the full set so steady frames hit
// the cache instead of recomputing kernel FFTs, while remaining bounded.
constexpr std::size_t kPersistentKernelSpectrumBudgetBytes = 3ull * 1024ull * 1024ull * 1024ull;

std::size_t openClPersistentKernelSpectrumBudgetBytes(cl_device_id device) {
    static const OpenClBudgetSetting setting = parseOpenClBudgetSetting(
        "LENSDIFF_OPENCL_KERNEL_SPECTRUM_CACHE_MB",
        kPersistentKernelSpectrumBudgetBytes);
    if (setting.explicitValue) {
        return setting.bytes;
    }
    return openClAutoCapBudget(setting.bytes, device, 512ull * 1024ull * 1024ull);
}

// ---------------------------------------------------------------------------
// Persistent scratch buffer pool.
//
// Steady-state frames previously allocated every working buffer per frame
// (roughly 7 GiB of clCreateBuffer/clReleaseMemObject churn per 4K field
// frame), which dominated render time. Buffers are instead borrowed from
// this pool: keys include context + queue + purpose + size, entries carry
// LRU stamps, and the pool evicts least-recently-used entries to stay
// within a byte budget. Borrowed handles are raw cl_mem; the pool owns
// every lifetime. The queue pointer participates in the key so concurrent
// instances on distinct queues never alias the same backing storage;
// renders on one queue stay ordered by the queue itself.
// ---------------------------------------------------------------------------
struct OpenClScratchEntry {
    UniqueMem mem;
    std::size_t bytes = 0;
    std::uint64_t lastUsedStamp = 0;
    std::uint64_t generation = 0;
};

std::mutex gOpenClScratchMutex;
std::unordered_map<std::string, OpenClScratchEntry> gOpenClScratchEntries;
std::unordered_set<std::uint64_t> gOpenClScratchActiveGenerations;
std::size_t gOpenClScratchBytes = 0;
std::uint64_t gOpenClScratchNextStamp = 1;
std::uint64_t gOpenClScratchGeneration = 0;
thread_local std::uint64_t tOpenClScratchRenderGeneration = 0;
std::mutex gOpenClSplitSlotContentMutex;
std::unordered_map<std::string, std::string> gOpenClSplitSlotContent;

struct OpenClScratchRenderScope {
    std::uint64_t previousGeneration = 0;
    OpenClScratchRenderScope() {
        previousGeneration = tOpenClScratchRenderGeneration;
        std::lock_guard<std::mutex> lock(gOpenClScratchMutex);
        ++gOpenClScratchGeneration;
        if (gOpenClScratchGeneration == 0) {
            ++gOpenClScratchGeneration;
        }
        tOpenClScratchRenderGeneration = gOpenClScratchGeneration;
        gOpenClScratchActiveGenerations.insert(tOpenClScratchRenderGeneration);
    }
    ~OpenClScratchRenderScope() {
        {
            std::lock_guard<std::mutex> lock(gOpenClScratchMutex);
            gOpenClScratchActiveGenerations.erase(tOpenClScratchRenderGeneration);
        }
        tOpenClScratchRenderGeneration = previousGeneration;
    }
};

bool openClScratchGenerationActive(std::uint64_t generation) {
    return generation != 0 &&
           gOpenClScratchActiveGenerations.find(generation) !=
               gOpenClScratchActiveGenerations.end();
}

std::size_t openClScratchBudgetBytes(cl_device_id device) {
    static const OpenClBudgetSetting setting = parseOpenClBudgetSetting(
        "LENSDIFF_OPENCL_SCRATCH_CACHE_MB", 6144ull * 1024ull * 1024ull);
    if (setting.explicitValue) {
        return setting.bytes;
    }
    return openClAutoCapBudget(setting.bytes, device, 512ull * 1024ull * 1024ull);
}

std::string openClScratchKey(cl_context context,
                             cl_command_queue queue,
                             const std::string& key) {
    return std::to_string(reinterpret_cast<std::uintptr_t>(context)) + ":" +
           std::to_string(reinterpret_cast<std::uintptr_t>(queue)) + ":" + key;
}

cl_device_id openClQueueDeviceCached(cl_context context, cl_command_queue queue) {
    thread_local cl_context lastContext = nullptr;
    thread_local cl_command_queue lastQueue = nullptr;
    thread_local cl_device_id lastDevice = nullptr;
    if (lastDevice != nullptr && lastContext == context && lastQueue == queue) {
        return lastDevice;
    }
    cl_device_id device = nullptr;
    clGetCommandQueueInfo(queue, CL_QUEUE_DEVICE, sizeof(device), &device, nullptr);
    lastContext = context;
    lastQueue = queue;
    lastDevice = device;
    return device;
}

// Returns a borrowed cl_mem owned by the pool; *outFresh is true when the
// buffer was (re)created and its contents must be rebuilt this frame.
cl_mem getOpenClScratchMem(cl_context context,
                           cl_command_queue queue,
                           const std::string& key,
                           std::size_t bytes,
                           bool* outFresh,
                           std::string* error) {
    if (outFresh != nullptr) {
        *outFresh = false;
    }
    if (bytes == 0U) {
        bytes = 1U;
    }
    const cl_device_id device = openClQueueDeviceCached(context, queue);
    const std::size_t budget = openClScratchBudgetBytes(device);
    const std::string fullKey = openClScratchKey(context, queue, key);
    bool evicted = false;
    {
        std::lock_guard<std::mutex> lock(gOpenClScratchMutex);
        const auto found = gOpenClScratchEntries.find(fullKey);
        if (found != gOpenClScratchEntries.end() && found->second.mem &&
            found->second.bytes == bytes) {
            found->second.lastUsedStamp = gOpenClScratchNextStamp++;
            found->second.generation = tOpenClScratchRenderGeneration;
            while (gOpenClScratchBytes > budget) {
                auto oldest = gOpenClScratchEntries.end();
                for (auto it = gOpenClScratchEntries.begin(); it != gOpenClScratchEntries.end(); ++it) {
                    if (it->first == fullKey || openClScratchGenerationActive(it->second.generation)) {
                        continue;
                    }
                    if (oldest == gOpenClScratchEntries.end() ||
                        it->second.lastUsedStamp < oldest->second.lastUsedStamp) {
                        oldest = it;
                    }
                }
                if (oldest == gOpenClScratchEntries.end()) {
                    break;
                }
                gOpenClScratchBytes -= oldest->second.bytes;
                gOpenClScratchEntries.erase(oldest);
                evicted = true;
            }
            return found->second.mem.get();
        }
        // Release a stale same-key entry and evict inactive entries before
        // calling clCreateBuffer so a miss never transiently over-commits the
        // budget by one full allocation.
        if (found != gOpenClScratchEntries.end() &&
            !openClScratchGenerationActive(found->second.generation)) {
            gOpenClScratchBytes -= found->second.bytes;
            gOpenClScratchEntries.erase(found);
            evicted = true;
        }
        while (gOpenClScratchBytes + bytes > budget && !gOpenClScratchEntries.empty()) {
            auto oldest = gOpenClScratchEntries.end();
            for (auto it = gOpenClScratchEntries.begin(); it != gOpenClScratchEntries.end(); ++it) {
                // Entries touched by any active render can still be referenced
                // by queued kernels/raw cl_mem handles; never evict them mid-frame.
                if (it->first == fullKey || openClScratchGenerationActive(it->second.generation)) {
                    continue;
                }
                if (oldest == gOpenClScratchEntries.end() ||
                    it->second.lastUsedStamp < oldest->second.lastUsedStamp) {
                    oldest = it;
                }
            }
            if (oldest == gOpenClScratchEntries.end()) {
                break;
            }
            gOpenClScratchBytes -= oldest->second.bytes;
            gOpenClScratchEntries.erase(oldest);
            evicted = true;
        }
    }
    (void)evicted;

    cl_int err = CL_SUCCESS;
    cl_mem mem = clCreateBuffer(context, CL_MEM_READ_WRITE, bytes, nullptr, &err);
    if (err != CL_SUCCESS || mem == nullptr) {
        setError(error, "opencl-scratch-create:" + clErrorText(err));
        return nullptr;
    }

    std::lock_guard<std::mutex> lock(gOpenClScratchMutex);
    const auto found = gOpenClScratchEntries.find(fullKey);
    if (found != gOpenClScratchEntries.end() && found->second.mem &&
        found->second.bytes == bytes) {
        // Another thread created the same entry concurrently; keep theirs.
        found->second.lastUsedStamp = gOpenClScratchNextStamp++;
        found->second.generation = tOpenClScratchRenderGeneration;
        clReleaseMemObject(mem);
        return found->second.mem.get();
    }
    if (found != gOpenClScratchEntries.end()) {
        if (openClScratchGenerationActive(found->second.generation)) {
            // Same key but a different size is still referenced by another
            // active render; do not corrupt its handle.
            clReleaseMemObject(mem);
            setError(error, "opencl-scratch-active-size-conflict");
            return nullptr;
        }
        gOpenClScratchBytes -= found->second.bytes;
        gOpenClScratchEntries.erase(found);
    }
    while (gOpenClScratchBytes + bytes > budget && !gOpenClScratchEntries.empty()) {
        auto oldest = gOpenClScratchEntries.end();
        for (auto it = gOpenClScratchEntries.begin(); it != gOpenClScratchEntries.end(); ++it) {
            if (openClScratchGenerationActive(it->second.generation)) {
                continue;
            }
            if (oldest == gOpenClScratchEntries.end() ||
                it->second.lastUsedStamp < oldest->second.lastUsedStamp) {
                oldest = it;
            }
        }
        if (oldest == gOpenClScratchEntries.end()) {
            break;
        }
        gOpenClScratchBytes -= oldest->second.bytes;
        gOpenClScratchEntries.erase(oldest);
    }
    OpenClScratchEntry entry;
    entry.mem = UniqueMem(mem);
    entry.bytes = bytes;
    entry.lastUsedStamp = gOpenClScratchNextStamp++;
    entry.generation = tOpenClScratchRenderGeneration;
    const cl_mem raw = entry.mem.get();
    gOpenClScratchBytes += bytes;
    gOpenClScratchEntries.emplace(fullKey, std::move(entry));
    if (outFresh != nullptr) {
        *outFresh = true;
    }
    return raw;
}

std::string persistentKernelSpectrumCacheKey(cl_context context,
                                             cl_device_id device,
                                             const LensDiffKernel& kernel,
                                             int paddedWidth,
                                             int paddedHeight) {
    return std::to_string(reinterpret_cast<std::uintptr_t>(context)) + ":" +
           std::to_string(reinterpret_cast<std::uintptr_t>(device)) + ":" +
           kernelSpectrumCacheKey(kernel, paddedWidth, paddedHeight);
}

std::shared_ptr<ProgramEntry> getProgram(cl_context context,
                                         cl_device_id device,
                                         std::string* error) {
    const ProgramKey key {context, device};
    {
        std::lock_guard<std::mutex> lock(gProgramMutex);
        const auto found = gPrograms.find(key);
        if (found != gPrograms.end()) {
            return found->second;
        }
    }

    cl_int err = CL_SUCCESS;
    std::array<std::size_t, kLensDiffOpenCLSourcePartCount> lengths {};
    std::array<const char*, kLensDiffOpenCLSourcePartCount> sources {};
    for (std::size_t i = 0; i < lengths.size(); ++i) {
        sources[i] = kLensDiffOpenCLSourceParts[i];
        lengths[i] = std::strlen(kLensDiffOpenCLSourceParts[i]);
    }
    cl_program program = clCreateProgramWithSource(context,
                                                   static_cast<cl_uint>(lengths.size()),
                                                   sources.data(),
                                                   lengths.data(),
                                                   &err);
    if (err != CL_SUCCESS || program == nullptr) {
        setError(error, "opencl-create-program:" + clErrorText(err));
        return nullptr;
    }

    err = clBuildProgram(program, 1, &device, "-cl-std=CL1.2", nullptr, nullptr);
    if (err != CL_SUCCESS) {
        std::string log;
        std::size_t logSize = 0;
        clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, 0, nullptr, &logSize);
        if (logSize > 1U) {
            log.resize(logSize);
            clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, logSize, &log[0], nullptr);
        }
        clReleaseProgram(program);
        setError(error, "opencl-build-program:" + clErrorText(err) + ":" + log);
        return nullptr;
    }

    auto entry = std::make_shared<ProgramEntry>();
    entry->program = program;
    {
        std::lock_guard<std::mutex> lock(gProgramMutex);
        gPrograms.emplace(key, entry);
    }
    return entry;
}

UniqueKernel makeKernel(const std::shared_ptr<ProgramEntry>& program,
                        const char* name,
                        std::string* error) {
    // Kernel handles are expensive to create per launch and carry argument
    // state, so cache one handle per (program, name) per render thread.
    static thread_local std::unordered_map<std::string, OwningClKernel> threadKernelCache;
    const std::string key = std::to_string(reinterpret_cast<std::uintptr_t>(program->program)) + ":" + name;
    const auto found = threadKernelCache.find(key);
    if (found != threadKernelCache.end() && found->second.kernel != nullptr) {
        return UniqueKernel(found->second.kernel);
    }
    cl_int err = CL_SUCCESS;
    cl_kernel kernel = clCreateKernel(program->program, name, &err);
    if (err != CL_SUCCESS || kernel == nullptr) {
        setError(error, std::string("opencl-create-kernel:") + name + ":" + clErrorText(err));
        return UniqueKernel(nullptr);
    }
    threadKernelCache.emplace(key, OwningClKernel(kernel));
    return UniqueKernel(kernel);
}

template <typename T>
bool setKernelArg(cl_kernel kernel, cl_uint index, const T& value, const char* name, std::string* error) {
    return checkCl(clSetKernelArg(kernel, index, sizeof(T), &value), name, error);
}

bool enqueue2D(cl_command_queue queue,
               cl_kernel kernel,
               std::size_t width,
               std::size_t height,
               const char* name,
               std::string* error) {
    if (width == 0U || height == 0U) {
        return true;
    }
    const std::size_t local[2] = {16U, 16U};
    const std::size_t global[2] = {roundUp(width, local[0]), roundUp(height, local[1])};
    return checkCl(clEnqueueNDRangeKernel(queue, kernel, 2, nullptr, global, local, 0, nullptr, nullptr), name, error);
}

bool enqueue2DWithLocal(cl_command_queue queue,
                        cl_kernel kernel,
                        std::size_t globalWidth,
                        std::size_t globalHeight,
                        std::size_t localWidth,
                        std::size_t localHeight,
                        const char* name,
                        std::string* error) {
    if (globalWidth == 0U || globalHeight == 0U) {
        return true;
    }
    const std::size_t local[2] = {localWidth, localHeight};
    const std::size_t global[2] = {
        roundUp(globalWidth, localWidth),
        roundUp(globalHeight, localHeight)};
    return checkCl(clEnqueueNDRangeKernel(queue, kernel, 2, nullptr, global, local, 0, nullptr, nullptr), name, error);
}

bool enqueue1D(cl_command_queue queue,
               cl_kernel kernel,
               std::size_t count,
               const char* name,
               std::string* error) {
    if (count == 0U) {
        return true;
    }
    const std::size_t local = static_cast<std::size_t>(kOpenCLWorkgroup1D);
    const std::size_t global = roundUp(count, local);
    return checkCl(clEnqueueNDRangeKernel(queue, kernel, 1, nullptr, &global, &local, 0, nullptr, nullptr), name, error);
}

UniqueMem makeBuffer(cl_context context,
                     cl_mem_flags flags,
                     std::size_t bytes,
                     void* hostPtr,
                     const char* name,
                     std::string* error) {
    cl_int err = CL_SUCCESS;
    cl_mem mem = clCreateBuffer(context, flags, std::max<std::size_t>(bytes, 1U), hostPtr, &err);
    if (err != CL_SUCCESS || mem == nullptr) {
        setError(error, std::string("opencl-create-buffer:") + name + ":" + clErrorText(err));
        return UniqueMem(nullptr);
    }
    return UniqueMem(mem);
}

UniqueMem makeFloatBuffer(cl_context context, std::size_t count, const char* name, std::string* error) {
    return makeBuffer(context, CL_MEM_READ_WRITE, count * sizeof(float), nullptr, name, error);
}

UniqueMem makeRgbaBuffer(cl_context context, std::size_t pixelCount, const char* name, std::string* error) {
    return makeBuffer(context, CL_MEM_READ_WRITE, pixelCount * sizeof(float) * 4U, nullptr, name, error);
}

// Non-owning handle into the persistent main-buffer cache below. Mirrors the
// UniqueMem interface used by the render path without owning the cl_mem.
struct BorrowedMem {
    cl_mem handle = nullptr;

    BorrowedMem() = default;
    BorrowedMem(cl_mem value) noexcept : handle(value) {}
    cl_mem get() const noexcept { return handle; }
    explicit operator bool() const noexcept { return handle != nullptr; }
};

// Persistent main working buffers.
//
// The frame-scoped buffers (decode/prepare/mask/redistributed/effect/final)
// are fully rewritten each frame. Allocating and releasing them per frame
// cost several milliseconds of clCreateBuffer/clReleaseMemObject wall time
// on a 4K frame, so they are cached by (context, queue, role) and reused
// while the geometry is unchanged. Roles are replaced in place when the
// byte size changes, and only the most recent few (context, queue) sets are
// retained so transient queues cannot accumulate GPU memory. The pointers
// returned are borrowed; the cache owns every lifetime.
struct OpenClMainBufferEntry {
    UniqueMem mem;
    std::size_t bytes = 0;
    cl_mem_flags flags = 0;
};

struct OpenClMainBufferSet {
    std::unordered_map<std::string, OpenClMainBufferEntry> roles;
    std::uint64_t lastUsedStamp = 0;
    std::uint64_t generation = 0;
};

std::mutex gOpenClMainBufferMutex;
std::unordered_map<std::string, OpenClMainBufferSet> gOpenClMainBufferSets;
std::uint64_t gOpenClMainBufferNextStamp = 1;
constexpr std::size_t kMaxOpenClMainBufferSets = 2U;

BorrowedMem getOpenClMainBuffer(cl_context context,
                                cl_command_queue queue,
                                const char* role,
                                cl_mem_flags flags,
                                std::size_t bytes,
                                std::string* error) {
    if (bytes == 0U) {
        bytes = 1U;
    }
    const std::string setKey =
        std::to_string(reinterpret_cast<std::uintptr_t>(context)) + ":" +
        std::to_string(reinterpret_cast<std::uintptr_t>(queue));
    std::lock_guard<std::mutex> lock(gOpenClMainBufferMutex);
    auto setIt = gOpenClMainBufferSets.find(setKey);
    if (setIt == gOpenClMainBufferSets.end()) {
        if (gOpenClMainBufferSets.size() >= kMaxOpenClMainBufferSets) {
            auto oldest = gOpenClMainBufferSets.begin();
            for (auto it = gOpenClMainBufferSets.begin(); it != gOpenClMainBufferSets.end(); ++it) {
                if (it->second.lastUsedStamp < oldest->second.lastUsedStamp) {
                    oldest = it;
                }
            }
            gOpenClMainBufferSets.erase(oldest);
        }
        setIt = gOpenClMainBufferSets.emplace(setKey, OpenClMainBufferSet{}).first;
    }
    setIt->second.lastUsedStamp = gOpenClMainBufferNextStamp++;
    setIt->second.generation = tOpenClScratchRenderGeneration;
    auto& entry = setIt->second.roles[role];
    if (entry.mem && entry.bytes == bytes && entry.flags == flags) {
        return BorrowedMem(entry.mem.get());
    }
    cl_int err = CL_SUCCESS;
    cl_mem mem = clCreateBuffer(context, flags, bytes, nullptr, &err);
    if (err != CL_SUCCESS || mem == nullptr) {
        setError(error, std::string("opencl-main-buffer-create:") + role + ":" + clErrorText(err));
        return BorrowedMem();
    }
    entry.mem.reset(mem);
    entry.bytes = bytes;
    entry.flags = flags;
    return BorrowedMem(mem);
}

void trimOpenClCachesForRender() {
    {
        std::lock_guard<std::mutex> lock(gPersistentKernelSpectrumMutex);
        gPersistentKernelSpectra.clear();
        gPersistentKernelSpectrumBytes = 0;
    }
    {
        std::lock_guard<std::mutex> lock(gOpenClScratchMutex);
        for (auto it = gOpenClScratchEntries.begin(); it != gOpenClScratchEntries.end();) {
            if (openClScratchGenerationActive(it->second.generation)) {
                ++it;
                continue;
            }
            gOpenClScratchBytes = gOpenClScratchBytes >= it->second.bytes
                ? gOpenClScratchBytes - it->second.bytes
                : 0;
            it = gOpenClScratchEntries.erase(it);
        }
    }
    {
        std::unordered_set<std::uint64_t> activeGenerations;
        {
            std::lock_guard<std::mutex> lock(gOpenClScratchMutex);
            activeGenerations = gOpenClScratchActiveGenerations;
        }
        std::lock_guard<std::mutex> lock(gOpenClMainBufferMutex);
        for (auto it = gOpenClMainBufferSets.begin(); it != gOpenClMainBufferSets.end();) {
            const bool active = it->second.generation != 0 &&
                activeGenerations.find(it->second.generation) != activeGenerations.end();
            if (active) {
                ++it;
                continue;
            }
            it = gOpenClMainBufferSets.erase(it);
        }
    }
    {
        std::lock_guard<std::mutex> lock(gOpenClSplitSlotContentMutex);
        gOpenClSplitSlotContent.clear();
    }
}

LensDiffImageRect intersectRect(const LensDiffImageRect& a, const LensDiffImageRect& b) {
    LensDiffImageRect out {};
    out.x1 = std::max(a.x1, b.x1);
    out.y1 = std::max(a.y1, b.y1);
    out.x2 = std::min(a.x2, b.x2);
    out.y2 = std::min(a.y2, b.y2);
    if (out.x2 < out.x1) out.x2 = out.x1;
    if (out.y2 < out.y1) out.y2 = out.y1;
    return out;
}

std::vector<float> buildGaussianKernel(float radiusPx) {
    const int radius = std::max(1, static_cast<int>(std::ceil(std::max(0.5f, radiusPx))));
    const int size = radius * 2 + 1;
    std::vector<float> values(static_cast<std::size_t>(size) * size, 0.0f);
    const float sigma = std::max(0.5f, radiusPx * 0.5f);
    const float invTwoSigma2 = 1.0f / (2.0f * sigma * sigma);
    float sum = 0.0f;
    for (int y = -radius; y <= radius; ++y) {
        for (int x = -radius; x <= radius; ++x) {
            const float v = std::exp(-(static_cast<float>(x * x + y * y)) * invTwoSigma2);
            values[static_cast<std::size_t>(y + radius) * size + (x + radius)] = v;
            sum += v;
        }
    }
    if (sum > 0.0f) {
        for (float& v : values) {
            v /= sum;
        }
    }
    return values;
}

std::vector<float> buildGaussian1D(float radiusPx) {
    const int radius = std::max(1, static_cast<int>(std::ceil(std::max(0.5f, radiusPx))));
    std::vector<float> kernel(static_cast<std::size_t>(radius) * 2U + 1U, 0.0f);
    const float sigma = std::max(0.5f, radiusPx * 0.5f);
    const float invTwoSigma2 = 1.0f / (2.0f * sigma * sigma);
    float sum = 0.0f;
    for (int offset = -radius; offset <= radius; ++offset) {
        const float v = std::exp(-(static_cast<float>(offset * offset)) * invTwoSigma2);
        kernel[static_cast<std::size_t>(offset + radius)] = v;
        sum += v;
    }
    if (sum > 0.0f) {
        for (float& v : kernel) {
            v /= sum;
        }
    }
    return kernel;
}

bool uploadKernel(cl_context context,
                  const LensDiffKernel& kernel,
                  UniqueMem* out,
                  std::string* error) {
    if (kernel.size <= 0 || kernel.values.empty()) {
        return setError(error, "opencl-empty-kernel");
    }
    *out = makeBuffer(context,
                      CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                      kernel.values.size() * sizeof(float),
                      const_cast<float*>(kernel.values.data()),
                      "kernel",
                      error);
    return static_cast<bool>(*out);
}

bool runClear(cl_command_queue queue,
              const std::shared_ptr<ProgramEntry>& program,
              cl_mem dst,
              int count,
              std::string* error) {
    UniqueKernel kernel = makeKernel(program, "lensDiffClearRgba", error);
    if (!kernel) return false;
    cl_uint arg = 0;
    return setKernelArg(kernel.get(), arg++, dst, "opencl-clear-arg-dst", error) &&
           setKernelArg(kernel.get(), arg++, count, "opencl-clear-arg-count", error) &&
           enqueue1D(queue, kernel.get(), static_cast<std::size_t>(count), "opencl-clear", error);
}

bool getKernelSpectrum(cl_command_queue queue,
                       cl_context context,
                       const std::shared_ptr<ProgramEntry>& program,
                       std::unordered_map<std::string, std::shared_ptr<PersistentKernelSpectrum>>& kernelSpectrumCache,
                       const LensDiffKernel& lensKernel,
                       int paddedWidth,
                       int paddedHeight,
                       bool r2c,
                       cl_mem* outSpectrum,
                       std::string* error) {
    if (outSpectrum == nullptr) {
        return setError(error, "opencl-null-kernel-spectrum-output");
    }
    const std::string kind = r2c ? ":r2c" : ":c2c";
    const std::string key = kernelSpectrumCacheKey(lensKernel, paddedWidth, paddedHeight) + kind;
    auto cached = kernelSpectrumCache.find(key);
    if (cached != kernelSpectrumCache.end() && cached->second && cached->second->spectrum) {
        *outSpectrum = cached->second->spectrum.get();
        return true;
    }
    cl_device_id device = nullptr;
    const cl_int queueErr = clGetCommandQueueInfo(queue, CL_QUEUE_DEVICE, sizeof(device), &device, nullptr);
    if (!checkCl(queueErr, "opencl-kernel-spectrum-get-device", error)) return false;
    const std::string persistentKey =
        persistentKernelSpectrumCacheKey(context, device, lensKernel, paddedWidth, paddedHeight) + kind;
    {
        std::lock_guard<std::mutex> lock(gPersistentKernelSpectrumMutex);
        auto persistent = gPersistentKernelSpectra.find(persistentKey);
        if (persistent != gPersistentKernelSpectra.end() && persistent->second && persistent->second->spectrum) {
            persistent->second->lastUsedStamp = gPersistentKernelSpectrumNextStamp++;
            kernelSpectrumCache.emplace(key, persistent->second);
            *outSpectrum = persistent->second->spectrum.get();
            return true;
        }
    }
    UniqueMem kernelBuffer;
    if (!uploadKernel(context, lensKernel, &kernelBuffer, error)) return false;
    const int kernelSize = lensKernel.size;
    const int paddedCount = paddedWidth * paddedHeight;
    UniqueMem kernelSpectrum;
    std::size_t spectrumBytes = 0;
    if (r2c) {
        const int rowStrideFloats = paddedWidth + 2;
        spectrumBytes = static_cast<std::size_t>(rowStrideFloats) * paddedHeight * sizeof(float);
        kernelSpectrum = makeBuffer(context, CL_MEM_READ_WRITE, spectrumBytes, nullptr, "kernel-spectrum-r2c", error);
        if (!kernelSpectrum) return false;
        const float zeroPattern = 0.0f;
        if (!checkCl(clEnqueueFillBuffer(queue, kernelSpectrum.get(), &zeroPattern, sizeof(zeroPattern), 0,
                                         spectrumBytes, 0, nullptr, nullptr),
                     "opencl-clear-kernel-spectrum-r2c", error)) {
            return false;
        }
        UniqueKernel scatter = makeKernel(program, "lensDiffScatterKernelToRealStride", error);
        if (!scatter) return false;
        cl_uint arg = 0;
        if (!setKernelArg(scatter.get(), arg++, kernelBuffer.get(), "opencl-scatter-real-arg-kernel", error) ||
            !setKernelArg(scatter.get(), arg++, kernelSpectrum.get(), "opencl-scatter-real-arg-spectrum", error) ||
            !setKernelArg(scatter.get(), arg++, kernelSize, "opencl-scatter-real-arg-ksize", error) ||
            !setKernelArg(scatter.get(), arg++, paddedWidth, "opencl-scatter-real-arg-pw", error) ||
            !setKernelArg(scatter.get(), arg++, paddedHeight, "opencl-scatter-real-arg-ph", error) ||
            !setKernelArg(scatter.get(), arg++, rowStrideFloats, "opencl-scatter-real-arg-stride", error)) {
            return false;
        }
        if (!enqueue2D(queue, scatter.get(), static_cast<std::size_t>(kernelSize), static_cast<std::size_t>(kernelSize),
                       "opencl-scatter-kernel-spectrum-r2c", error) ||
            !lensDiffOpenCLVkFFTEncodeRect(queue, kernelSpectrum.get(), paddedWidth, paddedHeight, 1, false, true, error)) {
            return false;
        }
    } else {
        spectrumBytes = static_cast<std::size_t>(paddedCount) * sizeof(float) * 2U;
        kernelSpectrum = makeBuffer(context, CL_MEM_READ_WRITE, spectrumBytes, nullptr, "kernel-spectrum", error);
        if (!kernelSpectrum) return false;
        UniqueKernel scatter = makeKernel(program, "lensDiffScatterKernelToComplex", error);
        if (!scatter) return false;
        const float zeroPattern[2] = {0.0f, 0.0f};
        if (!checkCl(clEnqueueFillBuffer(queue, kernelSpectrum.get(), zeroPattern, sizeof(zeroPattern), 0,
                                         spectrumBytes, 0, nullptr, nullptr),
                     "opencl-clear-kernel-spectrum", error)) {
            return false;
        }
        cl_uint arg = 0;
        if (!setKernelArg(scatter.get(), arg++, kernelBuffer.get(), "opencl-scatter-kernel-arg-kernel", error) ||
            !setKernelArg(scatter.get(), arg++, kernelSpectrum.get(), "opencl-scatter-kernel-arg-spectrum", error) ||
            !setKernelArg(scatter.get(), arg++, kernelSize, "opencl-scatter-kernel-arg-ksize", error) ||
            !setKernelArg(scatter.get(), arg++, paddedWidth, "opencl-scatter-kernel-arg-pw", error) ||
            !setKernelArg(scatter.get(), arg++, paddedHeight, "opencl-scatter-kernel-arg-ph", error) ||
            !enqueue2D(queue, scatter.get(), static_cast<std::size_t>(kernelSize), static_cast<std::size_t>(kernelSize),
                       "opencl-scatter-kernel-spectrum", error) ||
            !lensDiffOpenCLVkFFTEncodeRect(queue, kernelSpectrum.get(), paddedWidth, paddedHeight, 1, false, false, error)) {
            return false;
        }
    }
    if (!checkCl(clFinish(queue), "opencl-finish-kernel-spectrum-cache-fill", error)) {
        return false;
    }
    auto entry = std::make_shared<PersistentKernelSpectrum>();
    entry->spectrum = std::move(kernelSpectrum);
    entry->bytes = spectrumBytes;
    {
        std::lock_guard<std::mutex> lock(gPersistentKernelSpectrumMutex);
        auto existing = gPersistentKernelSpectra.find(persistentKey);
        if (existing != gPersistentKernelSpectra.end() && existing->second && existing->second->spectrum) {
            existing->second->lastUsedStamp = gPersistentKernelSpectrumNextStamp++;
            entry = existing->second;
        } else {
            // Evict least-recently-used spectra so stale entries (e.g. after
            // preset changes) release instead of pinning the budget.
            const std::size_t persistentBudget = openClPersistentKernelSpectrumBudgetBytes(device);
            while (gPersistentKernelSpectrumBytes + spectrumBytes > persistentBudget &&
                   !gPersistentKernelSpectra.empty()) {
                auto oldest = gPersistentKernelSpectra.begin();
                for (auto it = gPersistentKernelSpectra.begin(); it != gPersistentKernelSpectra.end(); ++it) {
                    if (it->second->lastUsedStamp < oldest->second->lastUsedStamp) {
                        oldest = it;
                    }
                }
                gPersistentKernelSpectrumBytes -= oldest->second->bytes;
                gPersistentKernelSpectra.erase(oldest);
            }
            if (gPersistentKernelSpectrumBytes + spectrumBytes <= persistentBudget) {
                entry->lastUsedStamp = gPersistentKernelSpectrumNextStamp++;
                gPersistentKernelSpectrumBytes += spectrumBytes;
                gPersistentKernelSpectra.emplace(persistentKey, entry);
            }
        }
    }
    kernelSpectrumCache.emplace(key, entry);
    *outSpectrum = entry->spectrum.get();
    return true;
}

cl_mem makeRgbaSourceSpectrum(cl_command_queue queue,
                              cl_context context,
                              const std::shared_ptr<ProgramEntry>& program,
                              cl_mem src,
                              int width,
                              int height,
                              int paddedWidth,
                              int paddedHeight,
                              std::string* error) {
    const int paddedCount = paddedWidth * paddedHeight;
    const std::size_t spectrumBytes =
        static_cast<std::size_t>(paddedCount) * 3U * sizeof(float) * 2U;
    cl_mem spectrum = getOpenClScratchMem(
        context, queue,
        "c2c-rgba-source-spectrum:" + std::to_string(paddedWidth) + "x" + std::to_string(paddedHeight),
        spectrumBytes, nullptr, error);
    if (spectrum == nullptr) return nullptr;
    UniqueKernel pad = makeKernel(program, "lensDiffPadRgbaToComplexStack", error);
    if (!pad) return nullptr;
    cl_uint arg = 0;
    if (!setKernelArg(pad.get(), arg++, src, "opencl-pad-source-rgba-arg-src", error) ||
        !setKernelArg(pad.get(), arg++, spectrum, "opencl-pad-source-rgba-arg-spectrum", error) ||
        !setKernelArg(pad.get(), arg++, width, "opencl-pad-source-rgba-arg-width", error) ||
        !setKernelArg(pad.get(), arg++, height, "opencl-pad-source-rgba-arg-height", error) ||
        !setKernelArg(pad.get(), arg++, paddedWidth, "opencl-pad-source-rgba-arg-pw", error) ||
        !setKernelArg(pad.get(), arg++, paddedHeight, "opencl-pad-source-rgba-arg-ph", error) ||
        !enqueue2D(queue, pad.get(), static_cast<std::size_t>(paddedWidth), static_cast<std::size_t>(paddedHeight * 3),
                   "opencl-pad-source-rgba-spectrum", error) ||
        !lensDiffOpenCLVkFFTEncodeRect(queue, spectrum, paddedWidth, paddedHeight, 3, false, false, error)) {
        return nullptr;
    }
    return spectrum;
}

bool getRgbaSourceSpectrum(cl_command_queue queue,
                           cl_context context,
                           const std::shared_ptr<ProgramEntry>& program,
                           std::unordered_map<std::string, cl_mem>& sourceSpectrumCache,
                           cl_mem src,
                           int width,
                           int height,
                           int paddedWidth,
                           int paddedHeight,
                           cl_mem* outSpectrum,
                           std::string* error) {
    if (outSpectrum == nullptr) {
        return setError(error, "opencl-null-rgba-source-spectrum-output");
    }
    const std::string key = sourceSpectrumCacheKey(src, paddedWidth, paddedHeight);
    auto cached = sourceSpectrumCache.find(key);
    if (cached != sourceSpectrumCache.end()) {
        *outSpectrum = cached->second;
        return true;
    }
    cl_mem spectrum = makeRgbaSourceSpectrum(queue, context, program, src, width, height, paddedWidth, paddedHeight, error);
    if (spectrum == nullptr) return false;
    sourceSpectrumCache.emplace(key, spectrum);
    *outSpectrum = spectrum;
    return true;
}

bool runConvolveRgbaFromSpectra(cl_command_queue queue,
                                cl_context context,
                                const std::shared_ptr<ProgramEntry>& program,
                                cl_mem imageSpectrum,
                                cl_mem kernelSpectrum,
                                cl_mem alphaSource,
                                cl_mem dst,
                                int width,
                                int height,
                                int paddedWidth,
                                int paddedHeight,
                                float shoulder,
                                std::string* error) {
    const int paddedCount = paddedWidth * paddedHeight;
    const float scale = 1.0f / static_cast<float>(paddedCount);
    cl_mem tempSpectrum = getOpenClScratchMem(
        context, queue,
        "c2c-rgba-temp-spectrum:" + std::to_string(paddedWidth) + "x" + std::to_string(paddedHeight),
        static_cast<std::size_t>(paddedCount) * 3U * sizeof(float) * 2U, nullptr, error);
    if (tempSpectrum == nullptr) return false;

    UniqueKernel multiply = makeKernel(program, "lensDiffMultiplyComplexBroadcast", error);
    UniqueKernel extract = makeKernel(program, "lensDiffExtractRgbaStack", error);
    if (!multiply || !extract) return false;

    cl_uint arg = 0;
    const int batchCount = 3;
    if (!setKernelArg(multiply.get(), arg++, imageSpectrum, "opencl-mul-rgba-arg-image", error) ||
        !setKernelArg(multiply.get(), arg++, kernelSpectrum, "opencl-mul-rgba-arg-kernel", error) ||
        !setKernelArg(multiply.get(), arg++, tempSpectrum, "opencl-mul-rgba-arg-dst", error) ||
        !setKernelArg(multiply.get(), arg++, paddedCount, "opencl-mul-rgba-arg-count", error) ||
        !setKernelArg(multiply.get(), arg++, batchCount, "opencl-mul-rgba-arg-batch", error) ||
        !enqueue2D(queue, multiply.get(), static_cast<std::size_t>(paddedCount), 3U, "opencl-multiply-rgba-spectrum", error)) {
        return false;
    }
    if (!lensDiffOpenCLVkFFTEncodeRect(queue, tempSpectrum, paddedWidth, paddedHeight, 3, true, false, error)) {
        return false;
    }
    arg = 0;
    return setKernelArg(extract.get(), arg++, tempSpectrum, "opencl-extract-rgba-arg-spectrum", error) &&
           setKernelArg(extract.get(), arg++, alphaSource, "opencl-extract-rgba-arg-alpha", error) &&
           setKernelArg(extract.get(), arg++, dst, "opencl-extract-rgba-arg-dst", error) &&
           setKernelArg(extract.get(), arg++, width, "opencl-extract-rgba-arg-width", error) &&
           setKernelArg(extract.get(), arg++, height, "opencl-extract-rgba-arg-height", error) &&
           setKernelArg(extract.get(), arg++, paddedWidth, "opencl-extract-rgba-arg-pw", error) &&
           setKernelArg(extract.get(), arg++, paddedHeight, "opencl-extract-rgba-arg-ph", error) &&
           setKernelArg(extract.get(), arg++, scale, "opencl-extract-rgba-arg-scale", error) &&
           setKernelArg(extract.get(), arg++, shoulder, "opencl-extract-rgba-arg-shoulder", error) &&
           enqueue2D(queue, extract.get(), static_cast<std::size_t>(width), static_cast<std::size_t>(height),
                     "opencl-extract-rgba", error);
}

bool runConvolveScalarPlane(cl_command_queue queue,
                            cl_context context,
                            const std::shared_ptr<ProgramEntry>& program,
                            std::unordered_map<std::string, std::shared_ptr<PersistentKernelSpectrum>>& kernelSpectrumCache,
                            cl_mem imageSpectrum,
                            const LensDiffKernel& lensKernel,
                            cl_mem planes,
                            int width,
                            int height,
                            int paddedWidth,
                            int paddedHeight,
                            int planeIndex,
                            int planeStride,
                            std::string* error) {
    const int paddedCount = paddedWidth * paddedHeight;
    const float scale = 1.0f / static_cast<float>(paddedCount);
    cl_mem kernelSpectrum = nullptr;
    if (!getKernelSpectrum(queue, context, program, kernelSpectrumCache, lensKernel,
                           paddedWidth, paddedHeight, false, &kernelSpectrum, error)) {
        return false;
    }
    cl_mem tempSpectrum = getOpenClScratchMem(
        context, queue,
        "c2c-scalar-temp-spectrum:" + std::to_string(paddedWidth) + "x" + std::to_string(paddedHeight),
        static_cast<std::size_t>(paddedCount) * sizeof(float) * 2U, nullptr, error);
    if (tempSpectrum == nullptr) return false;
    UniqueKernel multiply = makeKernel(program, "lensDiffMultiplyComplex", error);
    UniqueKernel extract = makeKernel(program, "lensDiffExtractScalarPlane", error);
    if (!multiply || !extract) return false;
    cl_uint arg = 0;
    if (!setKernelArg(multiply.get(), arg++, imageSpectrum, "opencl-mul-scalar-arg-image", error) ||
        !setKernelArg(multiply.get(), arg++, kernelSpectrum, "opencl-mul-scalar-arg-kernel", error) ||
        !setKernelArg(multiply.get(), arg++, tempSpectrum, "opencl-mul-scalar-arg-dst", error) ||
        !setKernelArg(multiply.get(), arg++, paddedCount, "opencl-mul-scalar-arg-count", error) ||
        !enqueue1D(queue, multiply.get(), static_cast<std::size_t>(paddedCount), "opencl-multiply-scalar-spectrum", error)) {
        return false;
    }
    if (!lensDiffOpenCLVkFFTEncodeRect(queue, tempSpectrum, paddedWidth, paddedHeight, 1, true, false, error)) {
        return false;
    }
    arg = 0;
    return setKernelArg(extract.get(), arg++, tempSpectrum, "opencl-extract-scalar-arg-spectrum", error) &&
           setKernelArg(extract.get(), arg++, planes, "opencl-extract-scalar-arg-planes", error) &&
           setKernelArg(extract.get(), arg++, width, "opencl-extract-scalar-arg-width", error) &&
           setKernelArg(extract.get(), arg++, height, "opencl-extract-scalar-arg-height", error) &&
           setKernelArg(extract.get(), arg++, paddedWidth, "opencl-extract-scalar-arg-pw", error) &&
           setKernelArg(extract.get(), arg++, paddedHeight, "opencl-extract-scalar-arg-ph", error) &&
           setKernelArg(extract.get(), arg++, planeIndex, "opencl-extract-scalar-arg-plane", error) &&
           setKernelArg(extract.get(), arg++, planeStride, "opencl-extract-scalar-arg-stride", error) &&
           setKernelArg(extract.get(), arg++, scale, "opencl-extract-scalar-arg-scale", error) &&
           enqueue2D(queue, extract.get(), static_cast<std::size_t>(width), static_cast<std::size_t>(height),
                     "opencl-extract-scalar", error);
}

cl_mem makeScalarSourceSpectrum(cl_command_queue queue,
                                cl_context context,
                                const std::shared_ptr<ProgramEntry>& program,
                                cl_mem src,
                                int width,
                                int height,
                                int paddedWidth,
                                int paddedHeight,
                                std::string* error) {
    const int paddedCount = paddedWidth * paddedHeight;
    const std::size_t spectrumBytes =
        static_cast<std::size_t>(paddedCount) * sizeof(float) * 2U;
    cl_mem spectrum = getOpenClScratchMem(
        context, queue,
        "c2c-scalar-source-spectrum:" + std::to_string(paddedWidth) + "x" + std::to_string(paddedHeight),
        spectrumBytes, nullptr, error);
    if (spectrum == nullptr) return nullptr;
    UniqueKernel pad = makeKernel(program, "lensDiffPadScalarToComplex", error);
    if (!pad) return nullptr;
    cl_uint arg = 0;
    if (!setKernelArg(pad.get(), arg++, src, "opencl-pad-source-scalar-arg-src", error) ||
        !setKernelArg(pad.get(), arg++, spectrum, "opencl-pad-source-scalar-arg-spectrum", error) ||
        !setKernelArg(pad.get(), arg++, width, "opencl-pad-source-scalar-arg-width", error) ||
        !setKernelArg(pad.get(), arg++, height, "opencl-pad-source-scalar-arg-height", error) ||
        !setKernelArg(pad.get(), arg++, paddedWidth, "opencl-pad-source-scalar-arg-pw", error) ||
        !setKernelArg(pad.get(), arg++, paddedHeight, "opencl-pad-source-scalar-arg-ph", error) ||
        !enqueue2D(queue, pad.get(), static_cast<std::size_t>(paddedWidth), static_cast<std::size_t>(paddedHeight),
                   "opencl-pad-source-scalar-spectrum", error) ||
        !lensDiffOpenCLVkFFTEncodeRect(queue, spectrum, paddedWidth, paddedHeight, 1, false, false, error)) {
        return nullptr;
    }
    return spectrum;
}

bool getScalarSourceSpectrum(cl_command_queue queue,
                             cl_context context,
                             const std::shared_ptr<ProgramEntry>& program,
                             std::unordered_map<std::string, cl_mem>& sourceSpectrumCache,
                             cl_mem src,
                             int width,
                             int height,
                             int paddedWidth,
                             int paddedHeight,
                             cl_mem* outSpectrum,
                             std::string* error) {
    if (outSpectrum == nullptr) {
        return setError(error, "opencl-null-scalar-source-spectrum-output");
    }
    const std::string key = sourceSpectrumCacheKey(src, paddedWidth, paddedHeight);
    auto cached = sourceSpectrumCache.find(key);
    if (cached != sourceSpectrumCache.end()) {
        *outSpectrum = cached->second;
        return true;
    }
    cl_mem spectrum = makeScalarSourceSpectrum(queue, context, program, src, width, height, paddedWidth, paddedHeight, error);
    if (spectrum == nullptr) return false;
    sourceSpectrumCache.emplace(key, spectrum);
    *outSpectrum = spectrum;
    return true;
}

bool openClVkfftR2CPerSliceEnabled(int paddedWidth, int paddedHeight) {
    const char* value = std::getenv("LENSDIFF_OPENCL_VKFFT_R2C_PER_SLICE");
    if (value != nullptr && *value != '\0') {
        const std::string text(value);
        return text != "0" && text != "false" && text != "FALSE" && text != "off" && text != "OFF";
    }
    // Match the CUDA threshold: at 1440p+ a single R2C slice already
    // saturates the GPU and VkFFT's batch>1 plan is slower per slice.
    const std::uint64_t paddedPoints =
        static_cast<std::uint64_t>(std::max(0, paddedWidth)) *
        static_cast<std::uint64_t>(std::max(0, paddedHeight));
    return paddedPoints >= 4000000ULL;
}

bool encodeOpenClVkfftR2CStack(cl_command_queue queue,
                              cl_mem buffer,
                              int paddedWidth,
                              int paddedHeight,
                              int sliceCount,
                              std::size_t sliceStrideFloats,
                              bool inverse,
                              std::string* error) {
    if (sliceCount <= 1 || !openClVkfftR2CPerSliceEnabled(paddedWidth, paddedHeight)) {
        return lensDiffOpenCLVkFFTEncodeRect(queue, buffer, paddedWidth, paddedHeight,
                                             sliceCount, inverse, true, error);
    }
    return lensDiffOpenCLVkFFTEncodeRectPerSlice(queue, buffer, paddedWidth, paddedHeight,
                                                 sliceCount, sliceStrideFloats * sizeof(float),
                                                 inverse, true, error);
}

bool openClSplitFusedEnabled() {
    const char* value = std::getenv("LENSDIFF_OPENCL_SPLIT_FUSED");
    if (value == nullptr || *value == '\0') {
        return true;
    }
    const std::string text(value);
    return text != "0" && text != "false" && text != "FALSE" && text != "off" && text != "OFF";
}

// Mono RGB fast path: half-width VkFFT R2C over the three redistributed
// channels with one cached monochrome kernel spectrum, shared-kernel
// multiply, batched inverse and fused extract to RGBA.
bool runConvolveMonoRgbR2C(cl_command_queue queue,
                           cl_context context,
                           const std::shared_ptr<ProgramEntry>& program,
                           cl_mem rgbSource,
                           cl_mem kernelSpectrumR2C,
                           cl_mem dst,
                           int width,
                           int height,
                           int paddedWidth,
                           int paddedHeight,
                           float shoulder,
                           std::string* error) {
    const int halfWidth = paddedWidth / 2 + 1;
    const int rowStrideFloats = paddedWidth + 2;
    const int sliceStrideFloats = rowStrideFloats * paddedHeight;
    const int halfCount = halfWidth * paddedHeight;
    const std::size_t workBytes =
        static_cast<std::size_t>(sliceStrideFloats) * 3U * sizeof(float);
    cl_mem work = getOpenClScratchMem(
        context, queue,
        "r2c-mono-work:" + std::to_string(paddedWidth) + "x" + std::to_string(paddedHeight),
        workBytes, nullptr, error);
    if (work == nullptr) return false;
    UniqueKernel pad = makeKernel(program, "lensDiffPadRgbToRealStrideStack", error);
    UniqueKernel multiply = makeKernel(program, "lensDiffMultiplySharedKernelOverStack", error);
    UniqueKernel extract = makeKernel(program, "lensDiffExtractClampRgbR2CStack", error);
    if (!pad || !multiply || !extract) return false;
    cl_uint arg = 0;
    if (!setKernelArg(pad.get(), arg++, rgbSource, "opencl-mono-pad-arg-src", error) ||
        !setKernelArg(pad.get(), arg++, work, "opencl-mono-pad-arg-dst", error) ||
        !setKernelArg(pad.get(), arg++, width, "opencl-mono-pad-arg-width", error) ||
        !setKernelArg(pad.get(), arg++, height, "opencl-mono-pad-arg-height", error) ||
        !setKernelArg(pad.get(), arg++, paddedWidth, "opencl-mono-pad-arg-pw", error) ||
        !setKernelArg(pad.get(), arg++, paddedHeight, "opencl-mono-pad-arg-ph", error) ||
        !setKernelArg(pad.get(), arg++, rowStrideFloats, "opencl-mono-pad-arg-stride", error) ||
        !setKernelArg(pad.get(), arg++, sliceStrideFloats, "opencl-mono-pad-arg-slice", error) ||
        !enqueue2D(queue, pad.get(), static_cast<std::size_t>(rowStrideFloats),
                   static_cast<std::size_t>(paddedHeight * 3),
                   "opencl-mono-pad-rgb-r2c", error) ||
        !encodeOpenClVkfftR2CStack(queue, work, paddedWidth, paddedHeight, 3,
                                   static_cast<std::size_t>(sliceStrideFloats), false, error)) {
        return false;
    }
    arg = 0;
    const int batchCount = 3;
    if (!setKernelArg(multiply.get(), arg++, kernelSpectrumR2C, "opencl-mono-mul-arg-kernel", error) ||
        !setKernelArg(multiply.get(), arg++, work, "opencl-mono-mul-arg-data", error) ||
        !setKernelArg(multiply.get(), arg++, halfCount, "opencl-mono-mul-arg-count", error) ||
        !setKernelArg(multiply.get(), arg++, batchCount, "opencl-mono-mul-arg-batch", error) ||
        !enqueue1D(queue, multiply.get(), static_cast<std::size_t>(halfCount), "opencl-mono-mul-rgb-r2c", error) ||
        !encodeOpenClVkfftR2CStack(queue, work, paddedWidth, paddedHeight, 3,
                                   static_cast<std::size_t>(sliceStrideFloats), true, error)) {
        return false;
    }
    const float scale = 1.0f / static_cast<float>(paddedWidth * paddedHeight);
    arg = 0;
    return setKernelArg(extract.get(), arg++, work, "opencl-mono-extract-arg-work", error) &&
           setKernelArg(extract.get(), arg++, rgbSource, "opencl-mono-extract-arg-alpha", error) &&
           setKernelArg(extract.get(), arg++, dst, "opencl-mono-extract-arg-dst", error) &&
           setKernelArg(extract.get(), arg++, width, "opencl-mono-extract-arg-width", error) &&
           setKernelArg(extract.get(), arg++, height, "opencl-mono-extract-arg-height", error) &&
           setKernelArg(extract.get(), arg++, rowStrideFloats, "opencl-mono-extract-arg-stride", error) &&
           setKernelArg(extract.get(), arg++, sliceStrideFloats, "opencl-mono-extract-arg-slice", error) &&
           setKernelArg(extract.get(), arg++, scale, "opencl-mono-extract-arg-scale", error) &&
           setKernelArg(extract.get(), arg++, shoulder, "opencl-mono-extract-arg-shoulder", error) &&
           enqueue2D(queue, extract.get(), static_cast<std::size_t>(width), static_cast<std::size_t>(height),
                     "opencl-mono-extract-rgb-r2c", error);
}

bool runCombineSplit(cl_command_queue queue,
                     const std::shared_ptr<ProgramEntry>& program,
                     cl_mem core,
                     cl_mem structure,
                     cl_mem dst,
                     int count,
                     float coreGain,
                     float structureGain,
                     std::string* error) {
    UniqueKernel kernel = makeKernel(program, "lensDiffCombineSplit", error);
    if (!kernel) return false;
    cl_uint arg = 0;
    return setKernelArg(kernel.get(), arg++, core, "opencl-combine-arg-core", error) &&
           setKernelArg(kernel.get(), arg++, structure, "opencl-combine-arg-structure", error) &&
           setKernelArg(kernel.get(), arg++, dst, "opencl-combine-arg-dst", error) &&
           setKernelArg(kernel.get(), arg++, count, "opencl-combine-arg-count", error) &&
           setKernelArg(kernel.get(), arg++, coreGain, "opencl-combine-arg-core-gain", error) &&
           setKernelArg(kernel.get(), arg++, structureGain, "opencl-combine-arg-structure-gain", error) &&
           enqueue1D(queue, kernel.get(), static_cast<std::size_t>(count), "opencl-combine", error);
}

bool runApplyShoulder(cl_command_queue queue,
                      const std::shared_ptr<ProgramEntry>& program,
                      cl_mem image,
                      int count,
                      float shoulder,
                      std::string* error) {
    if (shoulder <= 0.0f) {
        return true;
    }
    UniqueKernel kernel = makeKernel(program, "lensDiffApplyShoulder", error);
    if (!kernel) return false;
    cl_uint arg = 0;
    return setKernelArg(kernel.get(), arg++, image, "opencl-shoulder-arg-image", error) &&
           setKernelArg(kernel.get(), arg++, count, "opencl-shoulder-arg-count", error) &&
           setKernelArg(kernel.get(), arg++, shoulder, "opencl-shoulder-arg-shoulder", error) &&
           enqueue1D(queue, kernel.get(), static_cast<std::size_t>(count), "opencl-apply-shoulder", error);
}

bool runAddImages(cl_command_queue queue,
                  const std::shared_ptr<ProgramEntry>& program,
                  cl_mem a,
                  cl_mem b,
                  cl_mem dst,
                  int count,
                  float aGain,
                  float bGain,
                  std::string* error) {
    UniqueKernel kernel = makeKernel(program, "lensDiffAddImages", error);
    if (!kernel) return false;
    cl_uint arg = 0;
    return setKernelArg(kernel.get(), arg++, a, "opencl-add-arg-a", error) &&
           setKernelArg(kernel.get(), arg++, b, "opencl-add-arg-b", error) &&
           setKernelArg(kernel.get(), arg++, dst, "opencl-add-arg-dst", error) &&
           setKernelArg(kernel.get(), arg++, count, "opencl-add-arg-count", error) &&
           setKernelArg(kernel.get(), arg++, aGain, "opencl-add-arg-again", error) &&
           setKernelArg(kernel.get(), arg++, bGain, "opencl-add-arg-bgain", error) &&
           enqueue1D(queue, kernel.get(), static_cast<std::size_t>(count), "opencl-add", error);
}

// Small read-only matrix upload (spectral style/natural matrices) kept in
// the scratch pool, keyed by content: identical matrices skip re-upload.
cl_mem getSpectralMatrixBuffer(cl_command_queue queue,
                               cl_context context,
                               const char* purpose,
                               const std::array<float, kLensDiffMaxSpectralBins * 3>& values,
                               std::string* error) {
    std::uint64_t hash = 1469598103934665603ull;
    const char* bytes = reinterpret_cast<const char*>(values.data());
    const std::size_t byteCount = values.size() * sizeof(float);
    for (std::size_t i = 0; i < byteCount; ++i) {
        hash ^= static_cast<unsigned char>(bytes[i]);
        hash *= 1099511628211ull;
    }
    bool fresh = false;
    cl_mem buffer = getOpenClScratchMem(context, queue,
                                        std::string("spectral-matrix:") + purpose + ":" +
                                            std::to_string(hash),
                                        byteCount, &fresh, error);
    if (buffer == nullptr) {
        return nullptr;
    }
    if (fresh &&
        !checkCl(clEnqueueWriteBuffer(queue, buffer, CL_FALSE, 0, byteCount, values.data(),
                                      0, nullptr, nullptr),
                 "opencl-spectral-matrix-upload", error)) {
        return nullptr;
    }
    return buffer;
}

bool runMapSpectral(cl_command_queue queue,
                    cl_context context,
                    const std::shared_ptr<ProgramEntry>& program,
                    cl_mem planes,
                    cl_mem dst,
                    const LensDiffSpectrumConfig& config,
                    const LensDiffParams& params,
                    int width,
                    int height,
                    std::string* error) {
    std::array<float, kLensDiffMaxSpectralBins * 3> natural = config.naturalMatrix;
    std::array<float, kLensDiffMaxSpectralBins * 3> style = config.styleMatrix;
    cl_mem naturalBuffer = getSpectralMatrixBuffer(queue, context, "natural", natural, error);
    if (naturalBuffer == nullptr) return false;
    cl_mem styleBuffer = getSpectralMatrixBuffer(queue, context, "style", style, error);
    if (styleBuffer == nullptr) return false;
    UniqueKernel kernel = makeKernel(program, "lensDiffMapSpectral", error);
    if (!kernel) return false;
    const int planeStride = width * height;
    const int binCount = std::max(1, std::min(config.binCount, kLensDiffMaxSpectralBins));
    const float spectrumForce = static_cast<float>(std::clamp(params.spectrumForce, 0.0, 1.0));
    const float spectrumSaturation = static_cast<float>(std::max(0.0, params.spectrumSaturation));
    const int chromaticAffectsLuma = params.chromaticAffectsLuma ? 1 : 0;
    cl_uint arg = 0;
    return setKernelArg(kernel.get(), arg++, planes, "opencl-map-arg-planes", error) &&
           setKernelArg(kernel.get(), arg++, dst, "opencl-map-arg-dst", error) &&
           setKernelArg(kernel.get(), arg++, naturalBuffer, "opencl-map-arg-natural", error) &&
           setKernelArg(kernel.get(), arg++, styleBuffer, "opencl-map-arg-style", error) &&
           setKernelArg(kernel.get(), arg++, width, "opencl-map-arg-width", error) &&
           setKernelArg(kernel.get(), arg++, height, "opencl-map-arg-height", error) &&
           setKernelArg(kernel.get(), arg++, planeStride, "opencl-map-arg-stride", error) &&
           setKernelArg(kernel.get(), arg++, binCount, "opencl-map-arg-bins", error) &&
           setKernelArg(kernel.get(), arg++, spectrumForce, "opencl-map-arg-force", error) &&
           setKernelArg(kernel.get(), arg++, spectrumSaturation, "opencl-map-arg-saturation", error) &&
           setKernelArg(kernel.get(), arg++, chromaticAffectsLuma, "opencl-map-arg-affects-luma", error) &&
           enqueue2D(queue, kernel.get(), static_cast<std::size_t>(width), static_cast<std::size_t>(height),
                     "opencl-map-spectral", error);
}

// Padded FFT dims and bin count for a spectral bin set, using the same
// kernel selection renderSpectral applies. Shared by the single-zone and
// batched field-zone paths so their geometries always agree.
bool lensDiffSpectralPaddedDims(const std::vector<LensDiffPsfBin>& bins,
                                bool useCore,
                                bool useStructure,
                                int width,
                                int height,
                                int* outPaddedWidth,
                                int* outPaddedHeight,
                                int* outBinCount) {
    const int binCount = std::max(1, std::min<int>(static_cast<int>(bins.size()), kLensDiffMaxSpectralBins));
    int maxKernelSize = 1;
    for (int i = 0; i < binCount; ++i) {
        const auto& bin = bins[static_cast<std::size_t>(i)];
        const LensDiffKernel* kernel = &bin.full;
        if (useCore && !useStructure) {
            kernel = &bin.core;
        } else if (!useCore && useStructure) {
            kernel = &bin.structure;
        }
        maxKernelSize = std::max(maxKernelSize, kernel->size);
    }
    if (outPaddedWidth != nullptr) {
        *outPaddedWidth = nextFastFourierSize(width + maxKernelSize - 1);
    }
    if (outPaddedHeight != nullptr) {
        *outPaddedHeight = nextFastFourierSize(height + maxKernelSize - 1);
    }
    if (outBinCount != nullptr) {
        *outBinCount = binCount;
    }
    return true;
}

// Pads and forward-transforms the driver into a half-width R2C spectrum
// once per frame; every field zone reuses the same driver spectrum.
bool ensureDriverR2CSpectrum(cl_command_queue queue,
                             cl_context context,
                             const std::shared_ptr<ProgramEntry>& program,
                             cl_mem driver,
                             int width,
                             int height,
                             int paddedWidth,
                             int paddedHeight,
                             std::unordered_map<std::string, cl_mem>& scalarSourceSpectrumCache,
                             cl_mem* outSpectrum,
                             std::string* error) {
    const int rowStrideFloats = paddedWidth + 2;
    const int sliceStrideFloats = rowStrideFloats * paddedHeight;
    const std::size_t sliceBytes = static_cast<std::size_t>(sliceStrideFloats) * sizeof(float);
    const std::string driverSpectrumKey =
        "r2c|" + sourceSpectrumCacheKey(driver, paddedWidth, paddedHeight);
    cl_mem driverSpectrum = nullptr;
    const auto cachedDriver = scalarSourceSpectrumCache.find(driverSpectrumKey);
    if (cachedDriver != scalarSourceSpectrumCache.end()) {
        // Re-fetch (stamp bump) so the LRU does not evict the driver
        // spectrum while later zones still need it.
        driverSpectrum = getOpenClScratchMem(
            context, queue,
            "r2c-driver-spectrum:" + std::to_string(paddedWidth) + "x" +
                std::to_string(paddedHeight),
            sliceBytes, nullptr, error);
        if (driverSpectrum == nullptr) return false;
    } else {
        driverSpectrum = getOpenClScratchMem(
            context, queue,
            "r2c-driver-spectrum:" + std::to_string(paddedWidth) + "x" +
                std::to_string(paddedHeight),
            sliceBytes, nullptr, error);
        if (driverSpectrum == nullptr) return false;
        UniqueKernel padDriver = makeKernel(program, "lensDiffPadScalarToRealStride", error);
        if (!padDriver) return false;
        cl_uint arg = 0;
        if (!setKernelArg(padDriver.get(), arg++, driver, "opencl-r2c-pad-arg-src", error) ||
            !setKernelArg(padDriver.get(), arg++, driverSpectrum, "opencl-r2c-pad-arg-dst", error) ||
            !setKernelArg(padDriver.get(), arg++, width, "opencl-r2c-pad-arg-width", error) ||
            !setKernelArg(padDriver.get(), arg++, height, "opencl-r2c-pad-arg-height", error) ||
            !setKernelArg(padDriver.get(), arg++, paddedWidth, "opencl-r2c-pad-arg-pw", error) ||
            !setKernelArg(padDriver.get(), arg++, paddedHeight, "opencl-r2c-pad-arg-ph", error) ||
            !setKernelArg(padDriver.get(), arg++, rowStrideFloats, "opencl-r2c-pad-arg-stride", error) ||
            !enqueue2D(queue, padDriver.get(), static_cast<std::size_t>(rowStrideFloats),
                       static_cast<std::size_t>(paddedHeight), "opencl-r2c-pad-driver", error) ||
            !lensDiffOpenCLVkFFTEncodeRect(queue, driverSpectrum, paddedWidth, paddedHeight, 1,
                                           false, true, error)) {
            return false;
        }
        scalarSourceSpectrumCache.emplace(driverSpectrumKey, driverSpectrum);
    }
    if (outSpectrum != nullptr) {
        *outSpectrum = driverSpectrum;
    }
    return true;
}

// Multiplies the shared driver spectrum into `sliceCount` consecutive work
// slices starting at `sliceOffset`, reading the matching kernel slices from
// the start of `kernelStack`.
bool multiplySpectralStack(cl_command_queue queue,
                           const std::shared_ptr<ProgramEntry>& program,
                           cl_mem driverSpectrum,
                           cl_mem kernelStack,
                           int halfCount,
                           int sliceCount,
                           cl_mem work,
                           int sliceOffset,
                           int kernelSliceOffset,
                           std::string* error) {
    const bool useVec2 = (halfCount % 2) == 0;
    UniqueKernel multiply = makeKernel(program, useVec2 ? "lensDiffMultiplySharedDriverStack2x"
                                                         : "lensDiffMultiplySharedDriverStack",
                                       error);
    if (!multiply) return false;
    cl_uint arg = 0;
    if (useVec2) {
        const int pairCount = halfCount / 2;
        return setKernelArg(multiply.get(), arg++, driverSpectrum, "opencl-r2c-mul-arg-driver", error) &&
               setKernelArg(multiply.get(), arg++, kernelStack, "opencl-r2c-mul-arg-kernels", error) &&
               setKernelArg(multiply.get(), arg++, work, "opencl-r2c-mul-arg-out", error) &&
               setKernelArg(multiply.get(), arg++, pairCount, "opencl-r2c-mul-arg-count", error) &&
               setKernelArg(multiply.get(), arg++, sliceCount, "opencl-r2c-mul-arg-batch", error) &&
               setKernelArg(multiply.get(), arg++, pairCount, "opencl-r2c-mul-arg-stride", error) &&
               setKernelArg(multiply.get(), arg++, sliceOffset * pairCount,
                            "opencl-r2c-mul-arg-offset", error) &&
               setKernelArg(multiply.get(), arg++, kernelSliceOffset * pairCount,
                            "opencl-r2c-mul-arg-kernel-offset", error) &&
               enqueue1D(queue, multiply.get(), static_cast<std::size_t>(pairCount),
                         "opencl-r2c-multiply", error);
    }
    return setKernelArg(multiply.get(), arg++, driverSpectrum, "opencl-r2c-mul-arg-driver", error) &&
           setKernelArg(multiply.get(), arg++, kernelStack, "opencl-r2c-mul-arg-kernels", error) &&
           setKernelArg(multiply.get(), arg++, work, "opencl-r2c-mul-arg-out", error) &&
           setKernelArg(multiply.get(), arg++, halfCount, "opencl-r2c-mul-arg-count", error) &&
           setKernelArg(multiply.get(), arg++, sliceCount, "opencl-r2c-mul-arg-batch", error) &&
           setKernelArg(multiply.get(), arg++, halfCount, "opencl-r2c-mul-arg-stride", error) &&
           setKernelArg(multiply.get(), arg++, sliceOffset * halfCount,
                        "opencl-r2c-mul-arg-offset", error) &&
           setKernelArg(multiply.get(), arg++, kernelSliceOffset * halfCount,
                        "opencl-r2c-mul-arg-kernel-offset", error) &&
           enqueue1D(queue, multiply.get(), static_cast<std::size_t>(halfCount),
                     "opencl-r2c-multiply", error);
}


bool openClPerBinKernelFftForced() {
    const char* value = std::getenv("LENSDIFF_OPENCL_PER_BIN_KERNEL_FFT");
    if (value == nullptr || *value == '\0') {
        return false;
    }
    const std::string text(value);
    return text != "0" && text != "false" && text != "FALSE" && text != "off" && text != "OFF";
}

// Builds a contiguous R2C kernel-spectrum stack: zero the stack once, scatter
// all slice kernels from a single packed upload, then run R2C forward over
// all slices (per-slice batch=1 on large grids, one batched plan on small
// grids). Replaces N blocking clFinish calls + N full-slice copies.
bool buildKernelSpectrumStackR2C(cl_command_queue queue,
                                 cl_context context,
                                 const std::shared_ptr<ProgramEntry>& program,
                                 const std::vector<const LensDiffKernel*>& kernels,
                                 int paddedWidth,
                                 int paddedHeight,
                                 cl_mem kernelStack,
                                 int rowStrideFloats,
                                 int sliceStrideFloats,
                                 std::string* error) {
    const int sliceCount = static_cast<int>(kernels.size());
    if (sliceCount <= 0 || kernelStack == nullptr) {
        return setError(error, "opencl-kernel-stack-invalid");
    }
    const std::size_t sliceBytes =
        static_cast<std::size_t>(sliceStrideFloats) * sizeof(float);
    const float zeroPattern = 0.0f;
    if (!checkCl(clEnqueueFillBuffer(queue,
                                     kernelStack,
                                     &zeroPattern,
                                     sizeof(zeroPattern),
                                     0,
                                     sliceBytes * static_cast<std::size_t>(sliceCount),
                                     0,
                                     nullptr,
                                     nullptr),
                 "opencl-kernel-stack-zero", error)) {
        return false;
    }

    std::vector<int> offsets(static_cast<std::size_t>(sliceCount), 0);
    std::vector<int> sizes(static_cast<std::size_t>(sliceCount), 0);
    std::size_t totalValues = 0;
    for (int slice = 0; slice < sliceCount; ++slice) {
        const LensDiffKernel* kernel = kernels[static_cast<std::size_t>(slice)];
        if (kernel == nullptr || kernel->size <= 0 || kernel->values.empty()) {
            return setError(error, "opencl-kernel-stack-empty-kernel");
        }
        if (totalValues > static_cast<std::size_t>(std::numeric_limits<int>::max()) - kernel->values.size()) {
            return setError(error, "opencl-kernel-stack-offset-overflow");
        }
        offsets[static_cast<std::size_t>(slice)] = static_cast<int>(totalValues);
        sizes[static_cast<std::size_t>(slice)] = kernel->size;
        totalValues += kernel->values.size();
    }
    std::vector<float> packed(totalValues, 0.0f);
    for (int slice = 0; slice < sliceCount; ++slice) {
        const LensDiffKernel* kernel = kernels[static_cast<std::size_t>(slice)];
        std::memcpy(packed.data() + offsets[static_cast<std::size_t>(slice)],
                    kernel->values.data(),
                    kernel->values.size() * sizeof(float));
    }
    UniqueMem packedMem = makeBuffer(context,
                                     CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                                     packed.size() * sizeof(float),
                                     packed.data(),
                                     "kernel-stack-values",
                                     error);
    if (!packedMem) {
        return false;
    }
    UniqueKernel scatter = makeKernel(program, "lensDiffScatterKernelToRealStrideSlice", error);
    if (!scatter) {
        return false;
    }
    for (int slice = 0; slice < sliceCount; ++slice) {
        const int kernelSize = sizes[static_cast<std::size_t>(slice)];
        const int valueOffset = offsets[static_cast<std::size_t>(slice)];
        cl_uint arg = 0;
        if (!setKernelArg(scatter.get(), arg++, packedMem.get(), "opencl-stack-scatter-arg-kernel", error) ||
            !setKernelArg(scatter.get(), arg++, kernelStack, "opencl-stack-scatter-arg-dst", error) ||
            !setKernelArg(scatter.get(), arg++, kernelSize, "opencl-stack-scatter-arg-ksize", error) ||
            !setKernelArg(scatter.get(), arg++, paddedWidth, "opencl-stack-scatter-arg-pw", error) ||
            !setKernelArg(scatter.get(), arg++, paddedHeight, "opencl-stack-scatter-arg-ph", error) ||
            !setKernelArg(scatter.get(), arg++, rowStrideFloats, "opencl-stack-scatter-arg-rowstride", error) ||
            !setKernelArg(scatter.get(), arg++, sliceStrideFloats, "opencl-stack-scatter-arg-slicestride", error) ||
            !setKernelArg(scatter.get(), arg++, slice, "opencl-stack-scatter-arg-slice", error) ||
            !setKernelArg(scatter.get(), arg++, valueOffset, "opencl-stack-scatter-arg-offset", error) ||
            !enqueue2D(queue,
                       scatter.get(),
                       static_cast<std::size_t>(kernelSize),
                       static_cast<std::size_t>(kernelSize),
                       "opencl-stack-scatter", error)) {
            return false;
        }
    }
    return encodeOpenClVkfftR2CStack(queue, kernelStack, paddedWidth, paddedHeight,
                                     sliceCount, static_cast<std::size_t>(sliceStrideFloats),
                                     false, error);
}

// R2C spectral phase 1: ensure the shared driver spectrum and this bin
// set's resident kernel stack, then multiply into `zoneWork` starting at
// `zoneSliceOffset` slices (pre-inverse). The caller owns the inverse.
bool renderSpectralWork(cl_command_queue queue,
                        cl_context context,
                        const std::shared_ptr<ProgramEntry>& program,
                        cl_mem driver,
                        const std::vector<LensDiffPsfBin>& bins,
                        bool useCore,
                        bool useStructure,
                        cl_mem zoneWork,
                        int zoneSliceOffset,
                        int width,
                        int height,
                        std::unordered_map<std::string, cl_mem>& scalarSourceSpectrumCache,
                        std::unordered_map<std::string, std::shared_ptr<PersistentKernelSpectrum>>& kernelSpectrumCache,
                        int* outPaddedWidth,
                        int* outPaddedHeight,
                        int* outBinCount,
                        std::string* error) {
    int paddedWidth = 0;
    int paddedHeight = 0;
    int binCount = 0;
    lensDiffSpectralPaddedDims(bins, useCore, useStructure, width, height,
                               &paddedWidth, &paddedHeight, &binCount);
    const int halfWidth = paddedWidth / 2 + 1;
    const int rowStrideFloats = paddedWidth + 2;
    const int sliceStrideFloats = rowStrideFloats * paddedHeight;
    const int halfCount = halfWidth * paddedHeight;
    const std::size_t sliceBytes = static_cast<std::size_t>(sliceStrideFloats) * sizeof(float);

    cl_mem driverSpectrum = nullptr;
    if (!ensureDriverR2CSpectrum(queue, context, program, driver, width, height,
                                 paddedWidth, paddedHeight, scalarSourceSpectrumCache,
                                 &driverSpectrum, error)) {
        return false;
    }

    // Keep each bin set's kernel stack resident: it is rebuilt from the
    // persistent kernel spectra only when the bin kernels change (fresh),
    // instead of copying ~2.4 GiB of spectra per frame.
    std::string stackSignature;
    for (int i = 0; i < binCount; ++i) {
        const auto& bin = bins[static_cast<std::size_t>(i)];
        const LensDiffKernel* kernel = &bin.full;
        if (useCore && !useStructure) {
            kernel = &bin.core;
        } else if (!useCore && useStructure) {
            kernel = &bin.structure;
        }
        stackSignature += kernelSpectrumCacheKey(*kernel, paddedWidth, paddedHeight);
        stackSignature += '|';
    }
    bool stackFresh = false;
    cl_mem kernelStack = getOpenClScratchMem(
        context, queue,
        std::string("r2c-kernel-stack:") + std::to_string(paddedWidth) + "x" +
            std::to_string(paddedHeight) + ":bins=" + std::to_string(binCount) +
            ":sig=" + std::to_string(std::hash<std::string>{}(stackSignature)) +
            (openClPerBinKernelFftForced() ? ":perbin" : ":batched"),
        sliceBytes * static_cast<std::size_t>(binCount), &stackFresh, error);
    if (kernelStack == nullptr) return false;
    if (stackFresh) {
        if (!openClPerBinKernelFftForced()) {
            std::vector<const LensDiffKernel*> sliceKernels(static_cast<std::size_t>(binCount), nullptr);
            for (int i = 0; i < binCount; ++i) {
                const auto& bin = bins[static_cast<std::size_t>(i)];
                const LensDiffKernel* kernel = &bin.full;
                if (useCore && !useStructure) {
                    kernel = &bin.core;
                } else if (!useCore && useStructure) {
                    kernel = &bin.structure;
                }
                sliceKernels[static_cast<std::size_t>(i)] = kernel;
            }
            if (!buildKernelSpectrumStackR2C(queue, context, program, sliceKernels,
                                             paddedWidth, paddedHeight, kernelStack,
                                             rowStrideFloats, sliceStrideFloats, error)) {
                return false;
            }
        } else {
            for (int i = 0; i < binCount; ++i) {
                const auto& bin = bins[static_cast<std::size_t>(i)];
                const LensDiffKernel* kernel = &bin.full;
                if (useCore && !useStructure) {
                    kernel = &bin.core;
                } else if (!useCore && useStructure) {
                    kernel = &bin.structure;
                }
                cl_mem kernelSpectrum = nullptr;
                if (!getKernelSpectrum(queue, context, program, kernelSpectrumCache, *kernel,
                                       paddedWidth, paddedHeight, true, &kernelSpectrum, error)) {
                    return false;
                }
                if (!checkCl(clEnqueueCopyBuffer(queue, kernelSpectrum, kernelStack, 0,
                                                 sliceBytes * static_cast<std::size_t>(i),
                                                 sliceBytes, 0, nullptr, nullptr),
                             "opencl-r2c-copy-kernel-spectrum", error)) {
                    return false;
                }
            }
        }
    }

    const bool ok = multiplySpectralStack(queue, program, driverSpectrum, kernelStack,
                                          halfCount, binCount, zoneWork, zoneSliceOffset, 0, error);
    if (outPaddedWidth != nullptr) {
        *outPaddedWidth = paddedWidth;
    }
    if (outPaddedHeight != nullptr) {
        *outPaddedHeight = paddedHeight;
    }
    if (outBinCount != nullptr) {
        *outBinCount = binCount;
    }
    return ok;
}

// R2C spectral phase 2: fused spectral map from the (already inverted)
// `zoneWork` slices starting at `zoneSliceOffset`.
bool renderSpectralMap(cl_command_queue queue,
                       cl_context context,
                       const std::shared_ptr<ProgramEntry>& program,
                       cl_mem zoneWork,
                       int zoneSliceOffset,
                       cl_mem dst,
                       const LensDiffSpectrumConfig& spectrumConfig,
                       const LensDiffParams& params,
                       int width,
                       int height,
                       int paddedWidth,
                       int paddedHeight,
                       int binCount,
                       std::string* error) {
    const int rowStrideFloats = paddedWidth + 2;
    const int sliceStrideFloats = rowStrideFloats * paddedHeight;
    std::array<float, kLensDiffMaxSpectralBins * 3> natural = spectrumConfig.naturalMatrix;
    std::array<float, kLensDiffMaxSpectralBins * 3> style = spectrumConfig.styleMatrix;
    cl_mem naturalBuffer = getSpectralMatrixBuffer(queue, context, "natural", natural, error);
    cl_mem styleBuffer = getSpectralMatrixBuffer(queue, context, "style", style, error);
    if (naturalBuffer == nullptr || styleBuffer == nullptr) return false;
    UniqueKernel map = makeKernel(program, "lensDiffMapSpectralR2CStack", error);
    if (!map) return false;
    const float invScale = 1.0f / static_cast<float>(paddedWidth * paddedHeight);
    const float spectrumForce = static_cast<float>(std::clamp(params.spectrumForce, 0.0, 1.0));
    const float spectrumSaturation = static_cast<float>(std::max(0.0, params.spectrumSaturation));
    const int chromaticAffectsLuma = params.chromaticAffectsLuma ? 1 : 0;
    cl_uint arg = 0;
    return setKernelArg(map.get(), arg++, zoneWork, "opencl-r2c-map-arg-work", error) &&
           setKernelArg(map.get(), arg++, dst, "opencl-r2c-map-arg-dst", error) &&
           setKernelArg(map.get(), arg++, naturalBuffer, "opencl-r2c-map-arg-natural", error) &&
           setKernelArg(map.get(), arg++, styleBuffer, "opencl-r2c-map-arg-style", error) &&
           setKernelArg(map.get(), arg++, width, "opencl-r2c-map-arg-width", error) &&
           setKernelArg(map.get(), arg++, height, "opencl-r2c-map-arg-height", error) &&
           setKernelArg(map.get(), arg++, binCount, "opencl-r2c-map-arg-bins", error) &&
           setKernelArg(map.get(), arg++, rowStrideFloats, "opencl-r2c-map-arg-rowstride", error) &&
           setKernelArg(map.get(), arg++, sliceStrideFloats, "opencl-r2c-map-arg-slicestride", error) &&
           setKernelArg(map.get(), arg++, invScale, "opencl-r2c-map-arg-scale", error) &&
           setKernelArg(map.get(), arg++, spectrumForce, "opencl-r2c-map-arg-force", error) &&
           setKernelArg(map.get(), arg++, spectrumSaturation, "opencl-r2c-map-arg-saturation", error) &&
           setKernelArg(map.get(), arg++, chromaticAffectsLuma, "opencl-r2c-map-arg-affects-luma", error) &&
           setKernelArg(map.get(), arg++, zoneSliceOffset * sliceStrideFloats,
                        "opencl-r2c-map-arg-offset", error) &&
           enqueue2D(queue, map.get(), static_cast<std::size_t>(width), static_cast<std::size_t>(height),
                     "opencl-r2c-map", error);
}

// R2C spectral map fused with the weighted zone accumulation: computes the
// zone's spectral effect and adds it into `dst` with the triangular zone
// weight in one pass, avoiding the temporary full-frame zone buffer.
bool runMapSpectralR2CAccumulate(cl_command_queue queue,
                                 cl_context context,
                                 const std::shared_ptr<ProgramEntry>& program,
                                 cl_mem zoneWork,
                                 int zoneSliceOffset,
                                 cl_mem dst,
                                 const LensDiffSpectrumConfig& spectrumConfig,
                                 const LensDiffParams& params,
                                 int width,
                                 int height,
                                 int paddedWidth,
                                 int paddedHeight,
                                 int binCount,
                                 int zoneX,
                                 int zoneY,
                                 std::string* error) {
    const int rowStrideFloats = paddedWidth + 2;
    const int sliceStrideFloats = rowStrideFloats * paddedHeight;
    std::array<float, kLensDiffMaxSpectralBins * 3> natural = spectrumConfig.naturalMatrix;
    std::array<float, kLensDiffMaxSpectralBins * 3> style = spectrumConfig.styleMatrix;
    cl_mem naturalBuffer = getSpectralMatrixBuffer(queue, context, "natural", natural, error);
    cl_mem styleBuffer = getSpectralMatrixBuffer(queue, context, "style", style, error);
    if (naturalBuffer == nullptr || styleBuffer == nullptr) return false;
    UniqueKernel map = makeKernel(program, "lensDiffMapSpectralR2CAccumulate", error);
    if (!map) return false;
    const float invScale = 1.0f / static_cast<float>(paddedWidth * paddedHeight);
    const float spectrumForce = static_cast<float>(std::clamp(params.spectrumForce, 0.0, 1.0));
    const float spectrumSaturation = static_cast<float>(std::max(0.0, params.spectrumSaturation));
    const int chromaticAffectsLuma = params.chromaticAffectsLuma ? 1 : 0;
    // The triangular zone weight is nonzero only on this zone's support
    // rectangle, so launch over that sub-rectangle instead of the full
    // frame (zones on the edges cover only half the frame per axis).
    const double denomX = static_cast<double>(std::max(1, width - 1));
    const double denomY = static_cast<double>(std::max(1, height - 1));
    const double xMinF = (static_cast<double>(zoneX) - 1.0) * 0.5 * denomX;
    const double xMaxF = (static_cast<double>(zoneX) + 1.0) * 0.5 * denomX;
    const double yMinF = (static_cast<double>(zoneY) - 1.0) * 0.5 * denomY;
    const double yMaxF = (static_cast<double>(zoneY) + 1.0) * 0.5 * denomY;
    const int x0 = std::clamp(static_cast<int>(std::floor(xMinF)) - 2, 0, width);
    const int x1 = std::clamp(static_cast<int>(std::ceil(xMaxF)) + 2, 0, width);
    const int y0 = std::clamp(static_cast<int>(std::floor(yMinF)) - 2, 0, height);
    const int y1 = std::clamp(static_cast<int>(std::ceil(yMaxF)) + 2, 0, height);
    if (x1 <= x0 || y1 <= y0) {
        return true;
    }
    const int regionWidth = x1 - x0;
    const int regionHeight = y1 - y0;
    cl_uint arg = 0;
    return setKernelArg(map.get(), arg++, zoneWork, "opencl-r2c-acc-arg-work", error) &&
           setKernelArg(map.get(), arg++, dst, "opencl-r2c-acc-arg-dst", error) &&
           setKernelArg(map.get(), arg++, naturalBuffer, "opencl-r2c-acc-arg-natural", error) &&
           setKernelArg(map.get(), arg++, styleBuffer, "opencl-r2c-acc-arg-style", error) &&
           setKernelArg(map.get(), arg++, width, "opencl-r2c-acc-arg-width", error) &&
           setKernelArg(map.get(), arg++, height, "opencl-r2c-acc-arg-height", error) &&
           setKernelArg(map.get(), arg++, binCount, "opencl-r2c-acc-arg-bins", error) &&
           setKernelArg(map.get(), arg++, rowStrideFloats, "opencl-r2c-acc-arg-rowstride", error) &&
           setKernelArg(map.get(), arg++, sliceStrideFloats, "opencl-r2c-acc-arg-slicestride", error) &&
           setKernelArg(map.get(), arg++, invScale, "opencl-r2c-acc-arg-scale", error) &&
           setKernelArg(map.get(), arg++, spectrumForce, "opencl-r2c-acc-arg-force", error) &&
           setKernelArg(map.get(), arg++, spectrumSaturation, "opencl-r2c-acc-arg-saturation", error) &&
           setKernelArg(map.get(), arg++, chromaticAffectsLuma, "opencl-r2c-acc-arg-affects-luma", error) &&
           setKernelArg(map.get(), arg++, zoneSliceOffset * sliceStrideFloats,
                        "opencl-r2c-acc-arg-offset", error) &&
           setKernelArg(map.get(), arg++, zoneX, "opencl-r2c-acc-arg-zone-x", error) &&
           setKernelArg(map.get(), arg++, zoneY, "opencl-r2c-acc-arg-zone-y", error) &&
           setKernelArg(map.get(), arg++, x0, "opencl-r2c-acc-arg-x0", error) &&
           setKernelArg(map.get(), arg++, y0, "opencl-r2c-acc-arg-y0", error) &&
           setKernelArg(map.get(), arg++, regionWidth, "opencl-r2c-acc-arg-rw", error) &&
           setKernelArg(map.get(), arg++, regionHeight, "opencl-r2c-acc-arg-rh", error) &&
           enqueue2D(queue, map.get(), static_cast<std::size_t>(regionWidth),
                     static_cast<std::size_t>(regionHeight), "opencl-r2c-accumulate", error);
}

bool runMapSpectralR2CSplitAccumulate(cl_command_queue queue,
                                      cl_context context,
                                      const std::shared_ptr<ProgramEntry>& program,
                                      cl_mem zoneWork,
                                      int zoneSliceOffset,
                                      cl_mem dstEffect,
                                      cl_mem dstCore,
                                      cl_mem dstStructure,
                                      const LensDiffSpectrumConfig& spectrumConfig,
                                      const LensDiffParams& params,
                                      int width,
                                      int height,
                                      int paddedWidth,
                                      int paddedHeight,
                                      int binCount,
                                      int zoneX,
                                      int zoneY,
                                      std::string* error) {
    const int rowStrideFloats = paddedWidth + 2;
    const int sliceStrideFloats = rowStrideFloats * paddedHeight;
    std::array<float, kLensDiffMaxSpectralBins * 3> natural = spectrumConfig.naturalMatrix;
    std::array<float, kLensDiffMaxSpectralBins * 3> style = spectrumConfig.styleMatrix;
    cl_mem naturalBuffer = getSpectralMatrixBuffer(queue, context, "natural", natural, error);
    if (naturalBuffer == nullptr) return false;
    cl_mem styleBuffer = getSpectralMatrixBuffer(queue, context, "style", style, error);
    if (styleBuffer == nullptr) return false;
    UniqueKernel map = makeKernel(program, "lensDiffMapSpectralR2CSplitAccumulate", error);
    if (!map) return false;
    const float scale = 1.0f / static_cast<float>(paddedWidth * paddedHeight);
    const float spectrumForce = static_cast<float>(std::clamp(params.spectrumForce, 0.0, 1.0));
    const float spectrumSaturation = static_cast<float>(std::max(0.0, params.spectrumSaturation));
    const int chromaticAffectsLuma = params.chromaticAffectsLuma ? 1 : 0;
    const double denomX = static_cast<double>(std::max(1, width - 1));
    const double denomY = static_cast<double>(std::max(1, height - 1));
    const double xMinF = (static_cast<double>(zoneX) - 1.0) * 0.5 * denomX;
    const double xMaxF = (static_cast<double>(zoneX) + 1.0) * 0.5 * denomX;
    const double yMinF = (static_cast<double>(zoneY) - 1.0) * 0.5 * denomY;
    const double yMaxF = (static_cast<double>(zoneY) + 1.0) * 0.5 * denomY;
    const int x0 = std::clamp(static_cast<int>(std::floor(xMinF)) - 2, 0, width);
    const int x1 = std::clamp(static_cast<int>(std::ceil(xMaxF)) + 2, 0, width);
    const int y0 = std::clamp(static_cast<int>(std::floor(yMinF)) - 2, 0, height);
    const int y1 = std::clamp(static_cast<int>(std::ceil(yMaxF)) + 2, 0, height);
    if (x1 <= x0 || y1 <= y0) {
        return true;
    }
    const int regionWidth = x1 - x0;
    const int regionHeight = y1 - y0;
    const int writeCore = dstCore != nullptr ? 1 : 0;
    const int writeStructure = dstStructure != nullptr ? 1 : 0;
    // OpenCL pointer arguments always receive a valid buffer; the flags
    // suppress writes when the caller does not request the debug outputs.
    cl_mem coreArg = dstCore != nullptr ? dstCore : dstEffect;
    cl_mem structureArg = dstStructure != nullptr ? dstStructure : dstEffect;
    cl_uint arg = 0;
    return setKernelArg(map.get(), arg++, zoneWork, "opencl-r2c-split-arg-work", error) &&
           setKernelArg(map.get(), arg++, dstEffect, "opencl-r2c-split-arg-effect", error) &&
           setKernelArg(map.get(), arg++, coreArg, "opencl-r2c-split-arg-core", error) &&
           setKernelArg(map.get(), arg++, structureArg, "opencl-r2c-split-arg-structure", error) &&
           setKernelArg(map.get(), arg++, naturalBuffer, "opencl-r2c-split-arg-natural", error) &&
           setKernelArg(map.get(), arg++, styleBuffer, "opencl-r2c-split-arg-style", error) &&
           setKernelArg(map.get(), arg++, width, "opencl-r2c-split-arg-width", error) &&
           setKernelArg(map.get(), arg++, height, "opencl-r2c-split-arg-height", error) &&
           setKernelArg(map.get(), arg++, binCount, "opencl-r2c-split-arg-bins", error) &&
           setKernelArg(map.get(), arg++, rowStrideFloats, "opencl-r2c-split-arg-rowstride", error) &&
           setKernelArg(map.get(), arg++, sliceStrideFloats, "opencl-r2c-split-arg-slicestride", error) &&
           setKernelArg(map.get(), arg++, scale, "opencl-r2c-split-arg-scale", error) &&
           setKernelArg(map.get(), arg++, spectrumForce, "opencl-r2c-split-arg-force", error) &&
           setKernelArg(map.get(), arg++, spectrumSaturation, "opencl-r2c-split-arg-saturation", error) &&
           setKernelArg(map.get(), arg++, chromaticAffectsLuma, "opencl-r2c-split-arg-affects-luma", error) &&
           setKernelArg(map.get(), arg++, zoneSliceOffset * sliceStrideFloats,
                        "opencl-r2c-split-arg-offset", error) &&
           setKernelArg(map.get(), arg++, zoneX, "opencl-r2c-split-arg-zone-x", error) &&
           setKernelArg(map.get(), arg++, zoneY, "opencl-r2c-split-arg-zone-y", error) &&
           setKernelArg(map.get(), arg++, x0, "opencl-r2c-split-arg-x0", error) &&
           setKernelArg(map.get(), arg++, y0, "opencl-r2c-split-arg-y0", error) &&
           setKernelArg(map.get(), arg++, regionWidth, "opencl-r2c-split-arg-rw", error) &&
           setKernelArg(map.get(), arg++, regionHeight, "opencl-r2c-split-arg-rh", error) &&
           setKernelArg(map.get(), arg++, static_cast<float>(params.coreShoulder),
                        "opencl-r2c-split-arg-core-shoulder", error) &&
           setKernelArg(map.get(), arg++, static_cast<float>(params.structureShoulder),
                        "opencl-r2c-split-arg-structure-shoulder", error) &&
           setKernelArg(map.get(), arg++, static_cast<float>(std::max(0.0, params.coreGain)),
                        "opencl-r2c-split-arg-core-gain", error) &&
           setKernelArg(map.get(), arg++, static_cast<float>(std::max(0.0, params.structureGain)),
                        "opencl-r2c-split-arg-structure-gain", error) &&
           setKernelArg(map.get(), arg++, writeCore,
                        "opencl-r2c-split-arg-write-core", error) &&
           setKernelArg(map.get(), arg++, writeStructure,
                        "opencl-r2c-split-arg-write-structure", error) &&
           enqueue2D(queue, map.get(), static_cast<std::size_t>(regionWidth),
                     static_cast<std::size_t>(regionHeight), "opencl-r2c-split-accumulate", error);
}

bool renderSpectral(cl_command_queue queue,
                    cl_context context,
                    const std::shared_ptr<ProgramEntry>& program,
                    cl_mem driver,
                    const std::vector<LensDiffPsfBin>& bins,
                    const LensDiffSpectrumConfig& spectrumConfig,
                    const LensDiffParams& params,
                    bool useCore,
                    bool useStructure,
                    cl_mem dst,
                    int width,
                    int height,
                    std::unordered_map<std::string, cl_mem>& scalarSourceSpectrumCache,
                    std::unordered_map<std::string, std::shared_ptr<PersistentKernelSpectrum>>& kernelSpectrumCache,
                    std::string* error) {
    const int planeStride = width * height;
    const int binCount = std::max(1, std::min<int>(static_cast<int>(bins.size()), kLensDiffMaxSpectralBins));
    int maxKernelSize = 1;
    for (int i = 0; i < binCount; ++i) {
        const auto& bin = bins[static_cast<std::size_t>(i)];
        const LensDiffKernel* kernel = &bin.full;
        if (useCore && !useStructure) {
            kernel = &bin.core;
        } else if (!useCore && useStructure) {
            kernel = &bin.structure;
        }
        maxKernelSize = std::max(maxKernelSize, kernel->size);
    }
    const int paddedWidth = nextFastFourierSize(width + maxKernelSize - 1);
    const int paddedHeight = nextFastFourierSize(height + maxKernelSize - 1);
    const char* r2cEnv = std::getenv("LENSDIFF_OPENCL_VKFFT_R2C");
    const bool useR2C = r2cEnv == nullptr || std::strcmp(r2cEnv, "0") != 0;
    if (useR2C) {
        // Single-zone path: work into a shared temp work stack, inverse,
        // map. The field-zone loop uses renderSpectralWork/Map directly
        // to batch the inverse across all zones instead.
        const int rowStrideFloats = paddedWidth + 2;
        const int sliceStrideFloats = rowStrideFloats * paddedHeight;
        const std::size_t sliceBytes = static_cast<std::size_t>(sliceStrideFloats) * sizeof(float);
        cl_mem workStack = getOpenClScratchMem(
            context, queue,
            "r2c-work-stack:" + std::to_string(paddedWidth) + "x" +
                std::to_string(paddedHeight) + ":bins=" + std::to_string(binCount),
            sliceBytes * static_cast<std::size_t>(binCount), nullptr, error);
        if (workStack == nullptr) return false;
        int workPaddedWidth = 0;
        int workPaddedHeight = 0;
        int workBinCount = 0;
        if (!renderSpectralWork(queue, context, program, driver, bins, useCore, useStructure,
                                workStack, 0, width, height, scalarSourceSpectrumCache,
                                kernelSpectrumCache, &workPaddedWidth, &workPaddedHeight,
                                &workBinCount, error)) {
            return false;
        }
        if (!encodeOpenClVkfftR2CStack(queue, workStack, workPaddedWidth, workPaddedHeight,
                                       workBinCount,
                                       static_cast<std::size_t>(workPaddedWidth + 2) *
                                           static_cast<std::size_t>(workPaddedHeight),
                                       true, error)) {
            return false;
        }
        return renderSpectralMap(queue, context, program, workStack, 0, dst, spectrumConfig,
                                 params, width, height, workPaddedWidth, workPaddedHeight,
                                 workBinCount, error);
    }
    cl_mem planes = getOpenClScratchMem(
        context, queue,
        "c2c-planes:" + std::to_string(paddedWidth) + "x" + std::to_string(paddedHeight) +
            ":bins=" + std::to_string(binCount),
        static_cast<std::size_t>(planeStride) * binCount * sizeof(float), nullptr, error);
    if (planes == nullptr) return false;
    cl_mem sourceSpectrum = nullptr;
    if (!getScalarSourceSpectrum(queue, context, program, scalarSourceSpectrumCache, driver,
                                 width, height, paddedWidth, paddedHeight, &sourceSpectrum, error)) {
        return false;
    }
    for (int i = 0; i < binCount; ++i) {
        const auto& bin = bins[static_cast<std::size_t>(i)];
        const LensDiffKernel* kernel = &bin.full;
        if (useCore && !useStructure) {
            kernel = &bin.core;
        } else if (!useCore && useStructure) {
            kernel = &bin.structure;
        }
        if (!runConvolveScalarPlane(queue, context, program, kernelSpectrumCache, sourceSpectrum, *kernel, planes,
                                    width, height, paddedWidth, paddedHeight, i, planeStride, error)) {
            return false;
        }
    }
    return runMapSpectral(queue, context, program, planes, dst, spectrumConfig, params, width, height, error);
}

bool renderBins(cl_command_queue queue,
                cl_context context,
                const std::shared_ptr<ProgramEntry>& program,
                cl_mem redistributed,
                cl_mem driver,
                const std::vector<LensDiffPsfBin>& bins,
                const LensDiffParams& params,
                cl_mem outCore,
                cl_mem outStructure,
                cl_mem outEffect,
                int width,
                int height,
                std::unordered_map<std::string, cl_mem>& rgbSourceSpectrumCache,
                std::unordered_map<std::string, cl_mem>& scalarSourceSpectrumCache,
                std::unordered_map<std::string, std::shared_ptr<PersistentKernelSpectrum>>& kernelSpectrumCache,
                std::string* error) {
    if (bins.empty()) {
        return setError(error, "opencl-empty-psf-bins");
    }
    const int count = width * height;
    if (params.spectralMode == LensDiffSpectralMode::Mono) {
        int monoMaxKernelSize = bins.front().full.size;
        if (params.lookMode == LensDiffLookMode::Split || outCore != nullptr) {
            monoMaxKernelSize = std::max(monoMaxKernelSize, bins.front().core.size);
        }
        if (params.lookMode == LensDiffLookMode::Split || outStructure != nullptr) {
            monoMaxKernelSize = std::max(monoMaxKernelSize, bins.front().structure.size);
        }
        const int paddedWidth = nextFastFourierSize(width + monoMaxKernelSize - 1);
        const int paddedHeight = nextFastFourierSize(height + monoMaxKernelSize - 1);
        if (params.lookMode != LensDiffLookMode::Split && outCore == nullptr && outStructure == nullptr) {
            cl_mem kernelSpectrumR2C = nullptr;
            if (!getKernelSpectrum(queue, context, program, kernelSpectrumCache, bins.front().full,
                                   paddedWidth, paddedHeight, true, &kernelSpectrumR2C, error)) {
                return false;
            }
            return runConvolveMonoRgbR2C(queue, context, program, redistributed, kernelSpectrumR2C,
                                         outEffect, width, height, paddedWidth, paddedHeight, 0.0f, error);
        }
        cl_mem sourceSpectrum = nullptr;
        if (!getRgbaSourceSpectrum(queue, context, program, rgbSourceSpectrumCache, redistributed,
                                   width, height, paddedWidth, paddedHeight, &sourceSpectrum, error)) {
            return false;
        }
        auto convolveRedistributed = [&](const LensDiffKernel& kernel, cl_mem dst, float shoulder) {
            cl_mem kernelSpectrum = nullptr;
            return getKernelSpectrum(queue, context, program, kernelSpectrumCache, kernel,
                                     paddedWidth, paddedHeight, false, &kernelSpectrum, error) &&
                   runConvolveRgbaFromSpectra(queue, context, program, sourceSpectrum, kernelSpectrum, redistributed, dst,
                                              width, height, paddedWidth, paddedHeight, shoulder, error);
        };
        if (params.lookMode == LensDiffLookMode::Split) {
            if (outCore == nullptr || outStructure == nullptr) {
                return setError(error, "opencl-split-missing-core-or-structure-output");
            }
            if (!convolveRedistributed(bins.front().core, outCore, static_cast<float>(params.coreShoulder)) ||
                !convolveRedistributed(bins.front().structure, outStructure, static_cast<float>(params.structureShoulder))) {
                return false;
            }
            return runCombineSplit(queue, program, outCore, outStructure, outEffect, count,
                                   static_cast<float>(std::max(0.0, params.coreGain)),
                                   static_cast<float>(std::max(0.0, params.structureGain)),
                                   error);
        }
        if (!convolveRedistributed(bins.front().full, outEffect, 0.0f)) {
            return false;
        }
        if (outCore != nullptr && !convolveRedistributed(bins.front().core, outCore, 0.0f)) {
            return false;
        }
        if (outStructure != nullptr && !convolveRedistributed(bins.front().structure, outStructure, 0.0f)) {
            return false;
        }
        return true;
    }

    const LensDiffSpectrumConfig zoneConfig = BuildLensDiffSpectrumConfig(params, bins);
    if (params.lookMode == LensDiffLookMode::Split) {
        if (outCore == nullptr || outStructure == nullptr) {
            return setError(error, "opencl-split-missing-spectral-core-or-structure-output");
        }
        if (!renderSpectral(queue, context, program, driver, bins, zoneConfig, params, true, false, outCore, width, height,
                            scalarSourceSpectrumCache, kernelSpectrumCache, error) ||
            !renderSpectral(queue, context, program, driver, bins, zoneConfig, params, false, true, outStructure, width, height,
                            scalarSourceSpectrumCache, kernelSpectrumCache, error)) {
            return false;
        }
        if (!runApplyShoulder(queue, program, outCore, count, static_cast<float>(params.coreShoulder), error) ||
            !runApplyShoulder(queue, program, outStructure, count, static_cast<float>(params.structureShoulder), error)) {
            return false;
        }
        return runCombineSplit(queue, program, outCore, outStructure, outEffect, count,
                               static_cast<float>(std::max(0.0, params.coreGain)),
                               static_cast<float>(std::max(0.0, params.structureGain)),
                               error);
    }
    if (!renderSpectral(queue, context, program, driver, bins, zoneConfig, params, true, true, outEffect, width, height,
                        scalarSourceSpectrumCache, kernelSpectrumCache, error)) {
        return false;
    }
    if (outCore != nullptr &&
        !renderSpectral(queue, context, program, driver, bins, zoneConfig, params, true, false, outCore, width, height,
                        scalarSourceSpectrumCache, kernelSpectrumCache, error)) {
        return false;
    }
    if (outStructure != nullptr &&
        !renderSpectral(queue, context, program, driver, bins, zoneConfig, params, false, true, outStructure, width, height,
                        scalarSourceSpectrumCache, kernelSpectrumCache, error)) {
        return false;
    }
    return true;
}

bool runAccumulate(cl_command_queue queue,
                   const std::shared_ptr<ProgramEntry>& program,
                   cl_mem src,
                   cl_mem dst,
                   int width,
                   int height,
                   int zoneX,
                   int zoneY,
                   std::string* error) {
    UniqueKernel kernel = makeKernel(program, "lensDiffAccumulateWeighted", error);
    if (!kernel) return false;
    cl_uint arg = 0;
    return setKernelArg(kernel.get(), arg++, src, "opencl-accumulate-arg-src", error) &&
           setKernelArg(kernel.get(), arg++, dst, "opencl-accumulate-arg-dst", error) &&
           setKernelArg(kernel.get(), arg++, width, "opencl-accumulate-arg-width", error) &&
           setKernelArg(kernel.get(), arg++, height, "opencl-accumulate-arg-height", error) &&
           setKernelArg(kernel.get(), arg++, zoneX, "opencl-accumulate-arg-zonex", error) &&
           setKernelArg(kernel.get(), arg++, zoneY, "opencl-accumulate-arg-zoney", error) &&
           enqueue2D(queue, kernel.get(), static_cast<std::size_t>(width), static_cast<std::size_t>(height),
                     "opencl-accumulate", error);
}

bool reduceLuma(cl_command_queue queue,
                cl_context context,
                const std::shared_ptr<ProgramEntry>& program,
                cl_mem image,
                int count,
                float* out,
                std::string* error) {
    if (count <= 0) {
        *out = 0.0f;
        return true;
    }
    UniqueKernel reduceImage = makeKernel(program, "lensDiffReduceLuma", error);
    UniqueKernel reduceFloat = makeKernel(program, "lensDiffReduceFloat", error);
    if (!reduceImage || !reduceFloat) return false;
    int currentCount = count;
    UniqueMem a = makeFloatBuffer(context, static_cast<std::size_t>((currentCount + 255) / 256), "reduce-a", error);
    if (!a) return false;
    {
        cl_uint arg = 0;
        if (!setKernelArg(reduceImage.get(), arg++, image, "opencl-reduce-luma-arg-image", error) ||
            !setKernelArg(reduceImage.get(), arg++, a.get(), "opencl-reduce-luma-arg-partial", error) ||
            !setKernelArg(reduceImage.get(), arg++, currentCount, "opencl-reduce-luma-arg-count", error) ||
            !enqueue1D(queue, reduceImage.get(), static_cast<std::size_t>(currentCount), "opencl-reduce-luma", error)) {
            return false;
        }
    }
    currentCount = (currentCount + 255) / 256;
    UniqueMem current = std::move(a);
    while (currentCount > 1) {
        const int nextCount = (currentCount + 255) / 256;
        UniqueMem next = makeFloatBuffer(context, static_cast<std::size_t>(nextCount), "reduce-next", error);
        if (!next) return false;
        cl_mem src = current.get();
        cl_mem dst = next.get();
        cl_uint arg = 0;
        if (!setKernelArg(reduceFloat.get(), arg++, src, "opencl-reduce-float-arg-src", error) ||
            !setKernelArg(reduceFloat.get(), arg++, dst, "opencl-reduce-float-arg-dst", error) ||
            !setKernelArg(reduceFloat.get(), arg++, currentCount, "opencl-reduce-float-arg-count", error) ||
            !enqueue1D(queue, reduceFloat.get(), static_cast<std::size_t>(currentCount), "opencl-reduce-float", error)) {
            return false;
        }
        currentCount = nextCount;
        current = std::move(next);
    }
    return checkCl(clEnqueueReadBuffer(queue, current.get(), CL_TRUE, 0, sizeof(float), out, 0, nullptr, nullptr),
                   "opencl-reduce-readback", error);
}

bool runScaleRgba(cl_command_queue queue,
                  const std::shared_ptr<ProgramEntry>& program,
                  cl_mem image,
                  int count,
                  float scale,
                  std::string* error) {
    UniqueKernel kernel = makeKernel(program, "lensDiffScaleRgba", error);
    if (!kernel) return false;
    cl_uint arg = 0;
    return setKernelArg(kernel.get(), arg++, image, "opencl-scale-arg-image", error) &&
           setKernelArg(kernel.get(), arg++, count, "opencl-scale-arg-count", error) &&
           setKernelArg(kernel.get(), arg++, scale, "opencl-scale-arg-scale", error) &&
           enqueue1D(queue, kernel.get(), static_cast<std::size_t>(count), "opencl-scale-rgba", error);
}

bool runCreativeFringe(cl_command_queue queue,
                       const std::shared_ptr<ProgramEntry>& program,
                       cl_mem src,
                       cl_mem dst,
                       cl_mem preview,
                       int width,
                       int height,
                       float amount,
                       std::string* error) {
    UniqueKernel kernel = makeKernel(program, "lensDiffCreativeFringe", error);
    if (!kernel) return false;
    cl_uint arg = 0;
    return setKernelArg(kernel.get(), arg++, src, "opencl-fringe-arg-src", error) &&
           setKernelArg(kernel.get(), arg++, dst, "opencl-fringe-arg-dst", error) &&
           setKernelArg(kernel.get(), arg++, preview, "opencl-fringe-arg-preview", error) &&
           setKernelArg(kernel.get(), arg++, width, "opencl-fringe-arg-width", error) &&
           setKernelArg(kernel.get(), arg++, height, "opencl-fringe-arg-height", error) &&
           setKernelArg(kernel.get(), arg++, amount, "opencl-fringe-arg-amount", error) &&
           enqueue2D(queue, kernel.get(), static_cast<std::size_t>(width), static_cast<std::size_t>(height),
                     "opencl-creative-fringe", error);
}

bool runComposite(cl_command_queue queue,
                  const std::shared_ptr<ProgramEntry>& program,
                  cl_mem linearSrcNative,
                  cl_mem redistributed,
                  cl_mem effect,
                  cl_mem finalImage,
                  int nativeWidth,
                  int nativeHeight,
                  int width,
                  int height,
                  const LensDiffParams& params,
                  std::string* error) {
    const float redistributionScale = 1.0f - static_cast<float>(std::clamp(params.corePreserve, 0.0, 1.0));
    const float protectedCoreFraction = std::max(0.2f, static_cast<float>(std::clamp(params.corePreserve, 0.0, 1.0)));
    const float maxRedistributedSubtractScale = redistributionScale > 1.0e-6f
        ? (1.0f - protectedCoreFraction) / redistributionScale
        : 0.0f;
    const float effectGain = params.energyMode == LensDiffEnergyMode::Preserve
        ? static_cast<float>(std::clamp(params.effectGain, 0.0, 1.0))
        : static_cast<float>(std::max(0.0, params.effectGain));
    const float coreCompensation = params.energyMode == LensDiffEnergyMode::Preserve
        ? effectGain
        : static_cast<float>(std::max(0.0, params.coreCompensation));
    UniqueKernel kernel = makeKernel(program, "lensDiffComposite", error);
    if (!kernel) return false;
    cl_uint arg = 0;
    return setKernelArg(kernel.get(), arg++, linearSrcNative, "opencl-composite-arg-src", error) &&
           setKernelArg(kernel.get(), arg++, redistributed, "opencl-composite-arg-redistributed", error) &&
           setKernelArg(kernel.get(), arg++, effect, "opencl-composite-arg-effect", error) &&
           setKernelArg(kernel.get(), arg++, finalImage, "opencl-composite-arg-final", error) &&
           setKernelArg(kernel.get(), arg++, nativeWidth, "opencl-composite-arg-native-width", error) &&
           setKernelArg(kernel.get(), arg++, nativeHeight, "opencl-composite-arg-native-height", error) &&
           setKernelArg(kernel.get(), arg++, width, "opencl-composite-arg-width", error) &&
           setKernelArg(kernel.get(), arg++, height, "opencl-composite-arg-height", error) &&
           setKernelArg(kernel.get(), arg++, effectGain, "opencl-composite-arg-effect-gain", error) &&
           setKernelArg(kernel.get(), arg++, coreCompensation, "opencl-composite-arg-core-comp", error) &&
           setKernelArg(kernel.get(), arg++, maxRedistributedSubtractScale, "opencl-composite-arg-floor", error) &&
           enqueue2D(queue, kernel.get(), static_cast<std::size_t>(nativeWidth), static_cast<std::size_t>(nativeHeight),
                     "opencl-composite", error);
}

bool runGrayToRgba(cl_command_queue queue,
                   const std::shared_ptr<ProgramEntry>& program,
                   cl_mem gray,
                   cl_mem rgba,
                   int width,
                   int height,
                   std::string* error) {
    UniqueKernel kernel = makeKernel(program, "lensDiffGrayToRgba", error);
    if (!kernel) return false;
    cl_uint arg = 0;
    return setKernelArg(kernel.get(), arg++, gray, "opencl-gray-rgba-arg-gray", error) &&
           setKernelArg(kernel.get(), arg++, rgba, "opencl-gray-rgba-arg-rgba", error) &&
           setKernelArg(kernel.get(), arg++, width, "opencl-gray-rgba-arg-width", error) &&
           setKernelArg(kernel.get(), arg++, height, "opencl-gray-rgba-arg-height", error) &&
           enqueue2D(queue, kernel.get(), static_cast<std::size_t>(width), static_cast<std::size_t>(height),
                     "opencl-gray-to-rgba", error);
}

bool runGrayToRgbaResample(cl_command_queue queue,
                           const std::shared_ptr<ProgramEntry>& program,
                           cl_mem gray,
                           cl_mem rgba,
                           int srcWidth,
                           int srcHeight,
                           int dstWidth,
                           int dstHeight,
                           std::string* error) {
    UniqueKernel kernel = makeKernel(program, "lensDiffGrayToRgbaResample", error);
    if (!kernel) return false;
    cl_uint arg = 0;
    return setKernelArg(kernel.get(), arg++, gray, "opencl-gray-rgba-resample-arg-gray", error) &&
           setKernelArg(kernel.get(), arg++, rgba, "opencl-gray-rgba-resample-arg-rgba", error) &&
           setKernelArg(kernel.get(), arg++, srcWidth, "opencl-gray-rgba-resample-arg-src-width", error) &&
           setKernelArg(kernel.get(), arg++, srcHeight, "opencl-gray-rgba-resample-arg-src-height", error) &&
           setKernelArg(kernel.get(), arg++, dstWidth, "opencl-gray-rgba-resample-arg-dst-width", error) &&
           setKernelArg(kernel.get(), arg++, dstHeight, "opencl-gray-rgba-resample-arg-dst-height", error) &&
           enqueue2D(queue, kernel.get(), static_cast<std::size_t>(dstWidth), static_cast<std::size_t>(dstHeight),
                     "opencl-gray-to-rgba-resample", error);
}

bool packOutput(cl_command_queue queue,
                cl_context context,
                const std::shared_ptr<ProgramEntry>& program,
                const LensDiffRenderRequest& request,
                const LensDiffParams& params,
                cl_mem output,
                cl_mem linearSrcNative,
                bool openCLImageMode,
                bool encodeFinal,
                bool preserveSourceAlpha,
                int nativeWidth,
                int nativeHeight,
                std::string* error) {
    const LensDiffImageRect outputRect = intersectRect(request.renderWindow, request.dst.bounds);
    const int renderWidth = outputRect.width();
    const int renderHeight = outputRect.height();
    if (renderWidth <= 0 || renderHeight <= 0) {
        return true;
    }
    const int transfer = params.inputTransfer == LensDiffInputTransfer::DavinciIntermediate ? 1 : 0;
    if (openCLImageMode) {
        cl_mem dstImage = static_cast<cl_mem>(request.dst.openCLImage);
        if (dstImage == nullptr) {
            return setError(error, "opencl-missing-destination-image");
        }
        UniqueKernel kernel = makeKernel(program, "lensDiffPackImage", error);
        if (!kernel) return false;
        cl_uint arg = 0;
        return setKernelArg(kernel.get(), arg++, output, "opencl-pack-image-arg-output", error) &&
               setKernelArg(kernel.get(), arg++, linearSrcNative, "opencl-pack-image-arg-src", error) &&
               setKernelArg(kernel.get(), arg++, dstImage, "opencl-pack-image-arg-dst", error) &&
               setKernelArg(kernel.get(), arg++, nativeWidth, "opencl-pack-image-arg-native-width", error) &&
               setKernelArg(kernel.get(), arg++, nativeHeight, "opencl-pack-image-arg-native-height", error) &&
               setKernelArg(kernel.get(), arg++, outputRect.x1, "opencl-pack-image-arg-render-x", error) &&
               setKernelArg(kernel.get(), arg++, outputRect.y1, "opencl-pack-image-arg-render-y", error) &&
               setKernelArg(kernel.get(), arg++, renderWidth, "opencl-pack-image-arg-render-width", error) &&
               setKernelArg(kernel.get(), arg++, renderHeight, "opencl-pack-image-arg-render-height", error) &&
               setKernelArg(kernel.get(), arg++, request.src.bounds.x1, "opencl-pack-image-arg-src-x1", error) &&
               setKernelArg(kernel.get(), arg++, request.src.bounds.y1, "opencl-pack-image-arg-src-y1", error) &&
               setKernelArg(kernel.get(), arg++, request.dst.bounds.x1, "opencl-pack-image-arg-dst-x1", error) &&
               setKernelArg(kernel.get(), arg++, request.dst.bounds.y1, "opencl-pack-image-arg-dst-y1", error) &&
               setKernelArg(kernel.get(), arg++, transfer, "opencl-pack-image-arg-transfer", error) &&
               setKernelArg(kernel.get(), arg++, static_cast<int>(encodeFinal ? 1 : 0), "opencl-pack-image-arg-encode", error) &&
               setKernelArg(kernel.get(), arg++, static_cast<int>(preserveSourceAlpha ? 1 : 0), "opencl-pack-image-arg-alpha", error) &&
               enqueue2D(queue, kernel.get(), static_cast<std::size_t>(renderWidth), static_cast<std::size_t>(renderHeight),
                         "opencl-pack-image", error);
    }

    cl_mem dstBuffer = static_cast<cl_mem>(request.dst.data);
    if (dstBuffer == nullptr) {
        return setError(error, "opencl-missing-destination-buffer");
    }
    const cl_long rowBytes = static_cast<cl_long>(request.dst.rowBytes);
    UniqueKernel kernel = makeKernel(program, "lensDiffPackBuffer", error);
    if (!kernel) return false;
    cl_uint arg = 0;
    return setKernelArg(kernel.get(), arg++, output, "opencl-pack-buffer-arg-output", error) &&
           setKernelArg(kernel.get(), arg++, linearSrcNative, "opencl-pack-buffer-arg-src", error) &&
           setKernelArg(kernel.get(), arg++, dstBuffer, "opencl-pack-buffer-arg-dst", error) &&
           setKernelArg(kernel.get(), arg++, nativeWidth, "opencl-pack-buffer-arg-native-width", error) &&
           setKernelArg(kernel.get(), arg++, nativeHeight, "opencl-pack-buffer-arg-native-height", error) &&
           setKernelArg(kernel.get(), arg++, rowBytes, "opencl-pack-buffer-arg-rowbytes", error) &&
           setKernelArg(kernel.get(), arg++, outputRect.x1, "opencl-pack-buffer-arg-render-x", error) &&
           setKernelArg(kernel.get(), arg++, outputRect.y1, "opencl-pack-buffer-arg-render-y", error) &&
           setKernelArg(kernel.get(), arg++, renderWidth, "opencl-pack-buffer-arg-render-width", error) &&
           setKernelArg(kernel.get(), arg++, renderHeight, "opencl-pack-buffer-arg-render-height", error) &&
           setKernelArg(kernel.get(), arg++, request.src.bounds.x1, "opencl-pack-buffer-arg-src-x1", error) &&
           setKernelArg(kernel.get(), arg++, request.src.bounds.y1, "opencl-pack-buffer-arg-src-y1", error) &&
           setKernelArg(kernel.get(), arg++, request.dst.bounds.x1, "opencl-pack-buffer-arg-dst-x1", error) &&
           setKernelArg(kernel.get(), arg++, request.dst.bounds.y1, "opencl-pack-buffer-arg-dst-y1", error) &&
           setKernelArg(kernel.get(), arg++, transfer, "opencl-pack-buffer-arg-transfer", error) &&
           setKernelArg(kernel.get(), arg++, static_cast<int>(encodeFinal ? 1 : 0), "opencl-pack-buffer-arg-encode", error) &&
           setKernelArg(kernel.get(), arg++, static_cast<int>(preserveSourceAlpha ? 1 : 0), "opencl-pack-buffer-arg-alpha", error) &&
           enqueue2D(queue, kernel.get(), static_cast<std::size_t>(renderWidth), static_cast<std::size_t>(renderHeight),
                     "opencl-pack-buffer", error);
}


// ---------------------------------------------------------------------------
// GPU PSF raw synthesis for OpenCL.
//
// Pupil amplitude is built once on the host (shared with the CPU reference),
// embedded with per-wavelength phase rasters in OpenCL, transformed in one
// batched VkFFT C2C forward FFT, resampled into unnormalized base kernels on
// the GPU, then final-shaped by the shared CPU finalize (parallel across all
// banks/bins). This replaces dozens of CPU Bluestein 2D FFTs while keeping
// the kernel shaping math identical to the CPU path.
// ---------------------------------------------------------------------------

struct OpenClPhaseRasterParams {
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
static_assert(sizeof(OpenClPhaseRasterParams) == 80, "OpenClPhaseRasterParams layout mismatch");

void fillOpenClPhaseRasterParams(const LensDiffParams& params,
                                 int pupilSize,
                                 OpenClPhaseRasterParams* out) {
    *out = {};
    out->size = pupilSize;
    out->hasPhase = HasLensDiffNonFlatPhase(params) ? 1 : 0;
    const float kPi = 3.14159265358979323846f;
    out->rotationRad = static_cast<float>(params.rotationDeg * kPi / 180.0);
    out->outerRadius = 0.86f;
    out->pupilDecenterX = static_cast<float>(params.pupilDecenterX);
    out->pupilDecenterY = static_cast<float>(params.pupilDecenterY);
    out->phaseDefocus = static_cast<float>(params.phaseDefocus);
    out->phaseAstigmatism0 = static_cast<float>(params.phaseAstigmatism0);
    out->phaseAstigmatism45 = static_cast<float>(params.phaseAstigmatism45);
    out->phaseComaX = static_cast<float>(params.phaseComaX);
    out->phaseComaY = static_cast<float>(params.phaseComaY);
    out->phaseSpherical = static_cast<float>(params.phaseSpherical);
    out->phaseTrefoilX = static_cast<float>(params.phaseTrefoilX);
    out->phaseTrefoilY = static_cast<float>(params.phaseTrefoilY);
    out->phaseSecondaryAstigmatism0 = static_cast<float>(params.phaseSecondaryAstigmatism0);
    out->phaseSecondaryAstigmatism45 = static_cast<float>(params.phaseSecondaryAstigmatism45);
    out->phaseQuadrafoil0 = static_cast<float>(params.phaseQuadrafoil0);
    out->phaseQuadrafoil45 = static_cast<float>(params.phaseQuadrafoil45);
    out->phaseSecondaryComaX = static_cast<float>(params.phaseSecondaryComaX);
    out->phaseSecondaryComaY = static_cast<float>(params.phaseSecondaryComaY);
}

std::shared_ptr<const std::vector<float>> openClCachedPupilAmplitude(const LensDiffParams& params,
                                                                     int pupilSize) {
    static std::mutex mutex;
    static std::map<std::string, std::shared_ptr<const std::vector<float>>> cache;
    std::ostringstream keyStream;
    keyStream << std::setprecision(17)
              << pupilSize << '|' << static_cast<int>(params.apertureMode) << '|'
              << static_cast<int>(params.apodizationMode) << '|' << params.bladeCount << '|'
              << params.vaneCount << '|' << params.roundness << '|' << params.rotationDeg << '|'
              << params.centralObstruction << '|' << params.vaneThickness << '|'
              << params.pupilDecenterX << '|' << params.pupilDecenterY << '|'
              << (params.customApertureNormalize ? 1 : 0) << '|'
              << (params.customApertureInvert ? 1 : 0) << '|' << params.customAperturePath;
    const std::string key = keyStream.str();
    {
        std::lock_guard<std::mutex> lock(mutex);
        const auto found = cache.find(key);
        if (found != cache.end()) {
            return found->second;
        }
    }
    auto built = std::make_shared<const std::vector<float>>(
        BuildLensDiffPupilAmplitudeForPsf(params));
    std::lock_guard<std::mutex> lock(mutex);
    if (cache.size() >= 16U) {
        cache.erase(cache.begin());
    }
    cache.emplace(key, built);
    return built;
}

bool sameOpenClPupilParams(const LensDiffParams& a, const LensDiffParams& b) {
    return a.apertureMode == b.apertureMode &&
           a.apodizationMode == b.apodizationMode &&
           a.bladeCount == b.bladeCount &&
           a.vaneCount == b.vaneCount &&
           a.roundness == b.roundness &&
           a.rotationDeg == b.rotationDeg &&
           a.centralObstruction == b.centralObstruction &&
           a.vaneThickness == b.vaneThickness &&
           a.pupilDecenterX == b.pupilDecenterX &&
           a.pupilDecenterY == b.pupilDecenterY &&
           a.customAperturePath == b.customAperturePath &&
           a.customApertureNormalize == b.customApertureNormalize &&
           a.customApertureInvert == b.customApertureInvert;
}

float openClReferenceFirstZeroRadius(int pupilSize, int rawPsfSize) {
    return GetLensDiffReferenceFirstZeroRadius(pupilSize, rawPsfSize);
}

bool openClGpuPsfDisabled() {
    const char* value = std::getenv("LENSDIFF_OPENCL_CPU_PSF");
    if (value == nullptr || *value == '\0') {
        return false;
    }
    const std::string text(value);
    return text != "0" && text != "false" && text != "FALSE" && text != "off" && text != "OFF";
}


struct OpenClRingLists {
    int kernelSize = 0;
    int radiusMax = 0;
    std::vector<int> roundOffsets;
    std::vector<int> roundPixels;
    std::vector<int> ceilOffsets;
    std::vector<int> ceilPixels;
};

std::shared_ptr<const OpenClRingLists> getOpenClRingLists(int kernelSize) {
    static std::mutex mutex;
    static std::map<int, std::shared_ptr<const OpenClRingLists>> cache;
    {
        std::lock_guard<std::mutex> lock(mutex);
        const auto found = cache.find(kernelSize);
        if (found != cache.end()) {
            return found->second;
        }
    }
    auto lists = std::make_shared<OpenClRingLists>();
    lists->kernelSize = kernelSize;
    const int radiusMax = std::max(1, kernelSize / 2);
    lists->radiusMax = radiusMax;
    const int bins = radiusMax + 1;
    std::vector<int> roundCounts(static_cast<std::size_t>(bins), 0);
    std::vector<int> ceilCounts(static_cast<std::size_t>(bins), 0);
    const float center = static_cast<float>(kernelSize - 1) * 0.5f;
    for (int y = 0; y < kernelSize; ++y) {
        const float dy = static_cast<float>(y) - center;
        for (int x = 0; x < kernelSize; ++x) {
            const float dx = static_cast<float>(x) - center;
            const float dist = std::sqrt(dx * dx + dy * dy);
            const int roundRing = std::min(radiusMax, static_cast<int>(std::round(dist)));
            const int ceilRing = std::min(radiusMax, static_cast<int>(std::ceil(dist)));
            roundCounts[static_cast<std::size_t>(roundRing)] += 1;
            ceilCounts[static_cast<std::size_t>(ceilRing)] += 1;
        }
    }
    lists->roundOffsets.resize(static_cast<std::size_t>(bins + 1), 0);
    lists->ceilOffsets.resize(static_cast<std::size_t>(bins + 1), 0);
    for (int r = 0; r < bins; ++r) {
        lists->roundOffsets[static_cast<std::size_t>(r + 1)] =
            lists->roundOffsets[static_cast<std::size_t>(r)] + roundCounts[static_cast<std::size_t>(r)];
        lists->ceilOffsets[static_cast<std::size_t>(r + 1)] =
            lists->ceilOffsets[static_cast<std::size_t>(r)] + ceilCounts[static_cast<std::size_t>(r)];
    }
    const std::size_t pixelCount = static_cast<std::size_t>(kernelSize) * kernelSize;
    lists->roundPixels.resize(pixelCount, 0);
    lists->ceilPixels.resize(pixelCount, 0);
    std::vector<int> roundCursor = lists->roundOffsets;
    std::vector<int> ceilCursor = lists->ceilOffsets;
    for (int y = 0; y < kernelSize; ++y) {
        const float dy = static_cast<float>(y) - center;
        for (int x = 0; x < kernelSize; ++x) {
            const float dx = static_cast<float>(x) - center;
            const float dist = std::sqrt(dx * dx + dy * dy);
            const int roundRing = std::min(radiusMax, static_cast<int>(std::round(dist)));
            const int ceilRing = std::min(radiusMax, static_cast<int>(std::ceil(dist)));
            const int pixel = y * kernelSize + x;
            lists->roundPixels[static_cast<std::size_t>(roundCursor[static_cast<std::size_t>(roundRing)]++)] = pixel;
            lists->ceilPixels[static_cast<std::size_t>(ceilCursor[static_cast<std::size_t>(ceilRing)]++)] = pixel;
        }
    }
    std::lock_guard<std::mutex> lock(mutex);
    if (cache.size() >= 8U) {
        cache.erase(cache.begin());
    }
    cache.emplace(kernelSize, lists);
    return lists;
}

bool openClNormalizeSlices(cl_command_queue queue,
                           cl_context context,
                           const std::shared_ptr<ProgramEntry>& program,
                           cl_mem values,
                           int countPerSlice,
                           int sliceCount,
                           std::string* error) {
    if (sliceCount <= 0 || countPerSlice <= 0) {
        return true;
    }
    UniqueKernel reducePartials = makeKernel(program, "lensDiffStackReducePartials", error);
    UniqueKernel reduceSums = makeKernel(program, "lensDiffStackReduceSums", error);
    UniqueKernel scaleSlices = makeKernel(program, "lensDiffScaleSlices", error);
    if (!reducePartials || !reduceSums || !scaleSlices) {
        return false;
    }
    const int blockThreads = 256;
    int blocksPerSlice = (countPerSlice + blockThreads * 8 - 1) / (blockThreads * 8);
    blocksPerSlice = std::max(1, std::min(64, blocksPerSlice));
    const int groups = sliceCount * blocksPerSlice;
    UniqueMem partials = makeFloatBuffer(context, static_cast<std::size_t>(groups), "psf-reduce-partials", error);
    UniqueMem sums = makeFloatBuffer(context, static_cast<std::size_t>(sliceCount), "psf-reduce-sums", error);
    if (!partials || !sums) {
        return false;
    }
    cl_uint arg = 0;
    if (!setKernelArg(reducePartials.get(), arg++, values, "opencl-psf-reduce-partials-arg-values", error) ||
        !setKernelArg(reducePartials.get(), arg++, partials.get(), "opencl-psf-reduce-partials-arg-partials", error) ||
        !setKernelArg(reducePartials.get(), arg++, countPerSlice, "opencl-psf-reduce-partials-arg-count", error) ||
        !setKernelArg(reducePartials.get(), arg++, blocksPerSlice, "opencl-psf-reduce-partials-arg-blocks", error) ||
        !enqueue1D(queue, reducePartials.get(),
                   static_cast<std::size_t>(groups) * static_cast<std::size_t>(blockThreads),
                   "opencl-psf-reduce-partials", error)) {
        return false;
    }
    arg = 0;
    if (!setKernelArg(reduceSums.get(), arg++, partials.get(), "opencl-psf-reduce-sums-arg-partials", error) ||
        !setKernelArg(reduceSums.get(), arg++, sums.get(), "opencl-psf-reduce-sums-arg-sums", error) ||
        !setKernelArg(reduceSums.get(), arg++, blocksPerSlice, "opencl-psf-reduce-sums-arg-blocks", error) ||
        !setKernelArg(reduceSums.get(), arg++, sliceCount, "opencl-psf-reduce-sums-arg-slices", error) ||
        !enqueue1D(queue, reduceSums.get(), static_cast<std::size_t>(sliceCount),
                   "opencl-psf-reduce-sums", error)) {
        return false;
    }
    arg = 0;
    return setKernelArg(scaleSlices.get(), arg++, values, "opencl-psf-scale-slices-arg-values", error) &&
           setKernelArg(scaleSlices.get(), arg++, sums.get(), "opencl-psf-scale-slices-arg-sums", error) &&
           setKernelArg(scaleSlices.get(), arg++, countPerSlice, "opencl-psf-scale-slices-arg-count", error) &&
           setKernelArg(scaleSlices.get(), arg++, sliceCount, "opencl-psf-scale-slices-arg-slices", error) &&
           setKernelArg(scaleSlices.get(), arg++, 1.0e-6f, "opencl-psf-scale-slices-arg-eps", error) &&
           enqueue1D(queue, scaleSlices.get(),
                     static_cast<std::size_t>(countPerSlice) * static_cast<std::size_t>(sliceCount),
                     "opencl-psf-scale-slices", error);
}

int estimateOpenClSupportRadiusFromRings(const float* ringEnergy,
                                         const float* ringPeak,
                                         int radiusMax,
                                         float totalEnergy,
                                         float globalPeak) {
    if (radiusMax < 0 || totalEnergy <= 1e-6f || globalPeak <= 1e-6f) {
        return std::max(4, radiusMax);
    }
    std::vector<float> outsidePeak(static_cast<std::size_t>(radiusMax + 2), 0.0f);
    for (int r = radiusMax; r >= 0; --r) {
        outsidePeak[static_cast<std::size_t>(r)] = std::max(
            ringPeak[static_cast<std::size_t>(r)],
            outsidePeak[static_cast<std::size_t>(r + 1)]);
    }
    float cumulativeEnergy = 0.0f;
    for (int r = 0; r <= radiusMax; ++r) {
        cumulativeEnergy += ringEnergy[static_cast<std::size_t>(r)];
        const float captured = cumulativeEnergy / totalEnergy;
        const float remainingPeak = outsidePeak[static_cast<std::size_t>(std::min(radiusMax + 1, r + 1))];
        if (captured >= 0.9999f && remainingPeak <= globalPeak * 2e-4f) {
            return std::max(4, r + 1);
        }
    }
    return std::max(4, radiusMax);
}

int paddedOpenClSupportRadius(int estimatedRadius, int maxRadius) {
    const int padding = std::max(6, std::min(24, static_cast<int>(std::ceil(std::max(1, estimatedRadius) * 0.05))));
    return std::max(4, std::min(std::max(4, maxRadius), estimatedRadius + padding));
}

bool openClCpuFinalizeForced() {
    const char* value = std::getenv("LENSDIFF_OPENCL_CPU_FINALIZE");
    if (value == nullptr || *value == '\0') {
        return false;
    }
    const std::string text(value);
    return text != "0" && text != "false" && text != "FALSE" && text != "off" && text != "OFF";
}

struct OpenClPsfBuildPlan {
    LensDiffParams params;
    LensDiffPsfBankKey key;
    int zoneIndex = -1;
    int zoneX = 0;
    int zoneY = 0;
    float normalizedX = 0.0f;
    float normalizedY = 0.0f;
    float radialNorm = 0.0f;
    std::vector<float> wavelengths;
};


bool finalizePsfBankGpuOpenCL(cl_command_queue queue,
                              cl_context context,
                              const std::shared_ptr<ProgramEntry>& program,
                              cl_mem baseKernels,
                              const std::vector<OpenClPsfBuildPlan>& plans,
                              int kernelSize,
                              int maxKernelRadiusPx,
                              bool keepCoreStructure,
                              float anisotropyEmphasis,
                              std::vector<LensDiffPsfBankCache>& results,
                              bool* outNormalizedBase,
                              bool* outCompleted,
                              std::string* error) {
    if (outNormalizedBase != nullptr) *outNormalizedBase = false;
    if (outCompleted != nullptr) *outCompleted = false;
    const int bankCount = static_cast<int>(plans.size());
    const int binCount = bankCount > 0 ? static_cast<int>(plans[0].wavelengths.size()) : 0;
    if (bankCount <= 0 || binCount <= 0 || results.size() != plans.size()) {
        return setError(error, "opencl-psf-finalize-invalid");
    }
    const int totalBins = bankCount * binCount;
    const std::size_t kernelCount = static_cast<std::size_t>(kernelSize) * kernelSize;
    const int radiusMax = std::max(1, kernelSize / 2);
    const int ringBins = radiusMax + 1;
    const std::size_t ringTotal = static_cast<std::size_t>(totalBins) * ringBins;
    const std::size_t kernelTotal = kernelCount * static_cast<std::size_t>(totalBins);

    if (!openClNormalizeSlices(queue, context, program, baseKernels,
                               static_cast<int>(kernelCount), totalBins, error)) {
        return false;
    }
    if (outNormalizedBase != nullptr) *outNormalizedBase = true;

    const std::shared_ptr<const OpenClRingLists> ringLists = getOpenClRingLists(kernelSize);
    UniqueMem roundOffsets = makeBuffer(context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                                        ringLists->roundOffsets.size() * sizeof(int),
                                        const_cast<int*>(ringLists->roundOffsets.data()),
                                        "psf-ring-round-offsets", error);
    UniqueMem roundPixels = makeBuffer(context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                                       ringLists->roundPixels.size() * sizeof(int),
                                       const_cast<int*>(ringLists->roundPixels.data()),
                                       "psf-ring-round-pixels", error);
    UniqueMem ceilOffsets = makeBuffer(context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                                       ringLists->ceilOffsets.size() * sizeof(int),
                                       const_cast<int*>(ringLists->ceilOffsets.data()),
                                       "psf-ring-ceil-offsets", error);
    UniqueMem ceilPixels = makeBuffer(context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                                      ringLists->ceilPixels.size() * sizeof(int),
                                      const_cast<int*>(ringLists->ceilPixels.data()),
                                      "psf-ring-ceil-pixels", error);
    UniqueMem meanKernels = makeBuffer(context, CL_MEM_READ_WRITE,
                                       kernelTotal * sizeof(float), nullptr, "psf-mean-kernels", error);
    UniqueMem shapedKernels = makeBuffer(context, CL_MEM_READ_WRITE,
                                         kernelTotal * sizeof(float), nullptr, "psf-shaped-kernels", error);
    UniqueMem structureKernels;
    if (keepCoreStructure) {
        structureKernels = makeBuffer(context, CL_MEM_READ_WRITE,
                                      kernelTotal * sizeof(float), nullptr, "psf-structure-kernels", error);
    }
    UniqueMem ringSums = makeBuffer(context, CL_MEM_READ_WRITE,
                                    ringTotal * sizeof(float), nullptr, "psf-ring-sums", error);
    UniqueMem ringEnergy = makeBuffer(context, CL_MEM_READ_WRITE,
                                      ringTotal * sizeof(float), nullptr, "psf-ring-energy", error);
    UniqueMem ringPeak = makeBuffer(context, CL_MEM_READ_WRITE,
                                    ringTotal * sizeof(float), nullptr, "psf-ring-peak", error);
    if (!roundOffsets || !roundPixels || !ceilOffsets || !ceilPixels || !meanKernels ||
        !shapedKernels || (keepCoreStructure && !structureKernels) ||
        !ringSums || !ringEnergy || !ringPeak) {
        return false;
    }

    UniqueKernel ringSumKernel = makeKernel(program, "lensDiffRingSumKernel", error);
    UniqueKernel expandMeanKernel = makeKernel(program, "lensDiffExpandMeanRings", error);
    UniqueKernel reshapeKernel = makeKernel(program, "lensDiffReshapeBatched", error);
    UniqueKernel positiveResidualKernel = makeKernel(program, "lensDiffPositiveResidualBatched", error);
    UniqueKernel ringEnergyPeakKernel = makeKernel(program, "lensDiffRingEnergyPeakKernel", error);
    if (!ringSumKernel || !expandMeanKernel || !reshapeKernel ||
        (keepCoreStructure && !positiveResidualKernel) || !ringEnergyPeakKernel) {
        return false;
    }

    cl_uint arg = 0;
    if (!setKernelArg(ringSumKernel.get(), arg++, baseKernels, "opencl-psf-ring-sum-arg-values", error) ||
        !setKernelArg(ringSumKernel.get(), arg++, roundOffsets.get(), "opencl-psf-ring-sum-arg-offsets", error) ||
        !setKernelArg(ringSumKernel.get(), arg++, roundPixels.get(), "opencl-psf-ring-sum-arg-pixels", error) ||
        !setKernelArg(ringSumKernel.get(), arg++, static_cast<int>(kernelCount), "opencl-psf-ring-sum-arg-count", error) ||
        !setKernelArg(ringSumKernel.get(), arg++, ringBins, "opencl-psf-ring-sum-arg-rings", error) ||
        !setKernelArg(ringSumKernel.get(), arg++, totalBins, "opencl-psf-ring-sum-arg-slices", error) ||
        !setKernelArg(ringSumKernel.get(), arg++, ringSums.get(), "opencl-psf-ring-sum-arg-out", error) ||
        !enqueue1D(queue, ringSumKernel.get(), ringTotal, "opencl-psf-ring-sum", error)) {
        return false;
    }
    arg = 0;
    if (!setKernelArg(expandMeanKernel.get(), arg++, ringSums.get(), "opencl-psf-expand-arg-sums", error) ||
        !setKernelArg(expandMeanKernel.get(), arg++, roundOffsets.get(), "opencl-psf-expand-arg-offsets", error) ||
        !setKernelArg(expandMeanKernel.get(), arg++, meanKernels.get(), "opencl-psf-expand-arg-out", error) ||
        !setKernelArg(expandMeanKernel.get(), arg++, kernelSize, "opencl-psf-expand-arg-size", error) ||
        !setKernelArg(expandMeanKernel.get(), arg++, radiusMax, "opencl-psf-expand-arg-radius", error) ||
        !setKernelArg(expandMeanKernel.get(), arg++, totalBins, "opencl-psf-expand-arg-slices", error) ||
        !enqueue2D(queue, expandMeanKernel.get(),
                   static_cast<std::size_t>(kernelSize),
                   static_cast<std::size_t>(kernelSize) * static_cast<std::size_t>(totalBins),
                   "opencl-psf-expand-mean", error)) {
        return false;
    }
    if (!openClNormalizeSlices(queue, context, program, meanKernels.get(),
                               static_cast<int>(kernelCount), totalBins, error)) {
        return false;
    }
    const float gain = 1.0f + std::max(0.0f, anisotropyEmphasis) * 4.0f;
    arg = 0;
    if (!setKernelArg(reshapeKernel.get(), arg++, baseKernels, "opencl-psf-reshape-arg-base", error) ||
        !setKernelArg(reshapeKernel.get(), arg++, meanKernels.get(), "opencl-psf-reshape-arg-mean", error) ||
        !setKernelArg(reshapeKernel.get(), arg++, shapedKernels.get(), "opencl-psf-reshape-arg-out", error) ||
        !setKernelArg(reshapeKernel.get(), arg++, gain, "opencl-psf-reshape-arg-gain", error) ||
        !setKernelArg(reshapeKernel.get(), arg++, static_cast<int>(kernelCount), "opencl-psf-reshape-arg-count", error) ||
        !setKernelArg(reshapeKernel.get(), arg++, totalBins, "opencl-psf-reshape-arg-slices", error) ||
        !enqueue1D(queue, reshapeKernel.get(), kernelTotal, "opencl-psf-reshape", error)) {
        return false;
    }
    if (!openClNormalizeSlices(queue, context, program, shapedKernels.get(),
                               static_cast<int>(kernelCount), totalBins, error)) {
        return false;
    }
    if (keepCoreStructure) {
        arg = 0;
        if (!setKernelArg(positiveResidualKernel.get(), arg++, shapedKernels.get(), "opencl-psf-structure-arg-shaped", error) ||
            !setKernelArg(positiveResidualKernel.get(), arg++, meanKernels.get(), "opencl-psf-structure-arg-mean", error) ||
            !setKernelArg(positiveResidualKernel.get(), arg++, structureKernels.get(), "opencl-psf-structure-arg-out", error) ||
            !setKernelArg(positiveResidualKernel.get(), arg++, static_cast<int>(kernelCount), "opencl-psf-structure-arg-count", error) ||
            !setKernelArg(positiveResidualKernel.get(), arg++, totalBins, "opencl-psf-structure-arg-slices", error) ||
            !enqueue1D(queue, positiveResidualKernel.get(), kernelTotal, "opencl-psf-structure", error)) {
            return false;
        }
        if (!openClNormalizeSlices(queue, context, program, structureKernels.get(),
                                   static_cast<int>(kernelCount), totalBins, error)) {
            return false;
        }
    }
    arg = 0;
    if (!setKernelArg(ringEnergyPeakKernel.get(), arg++, shapedKernels.get(), "opencl-psf-ring-ep-arg-values", error) ||
        !setKernelArg(ringEnergyPeakKernel.get(), arg++, ceilOffsets.get(), "opencl-psf-ring-ep-arg-offsets", error) ||
        !setKernelArg(ringEnergyPeakKernel.get(), arg++, ceilPixels.get(), "opencl-psf-ring-ep-arg-pixels", error) ||
        !setKernelArg(ringEnergyPeakKernel.get(), arg++, static_cast<int>(kernelCount), "opencl-psf-ring-ep-arg-count", error) ||
        !setKernelArg(ringEnergyPeakKernel.get(), arg++, ringBins, "opencl-psf-ring-ep-arg-rings", error) ||
        !setKernelArg(ringEnergyPeakKernel.get(), arg++, totalBins, "opencl-psf-ring-ep-arg-slices", error) ||
        !setKernelArg(ringEnergyPeakKernel.get(), arg++, ringEnergy.get(), "opencl-psf-ring-ep-arg-energy", error) ||
        !setKernelArg(ringEnergyPeakKernel.get(), arg++, ringPeak.get(), "opencl-psf-ring-ep-arg-peak", error) ||
        !enqueue1D(queue, ringEnergyPeakKernel.get(), ringTotal, "opencl-psf-ring-energy-peak", error)) {
        return false;
    }

    std::vector<float> hostEnergy(ringTotal, 0.0f);
    std::vector<float> hostPeak(ringTotal, 0.0f);
    if (!checkCl(clEnqueueReadBuffer(queue, ringEnergy.get(), CL_FALSE, 0,
                                     ringTotal * sizeof(float), hostEnergy.data(),
                                     0, nullptr, nullptr),
                 "opencl-psf-read-ring-energy", error) ||
        !checkCl(clEnqueueReadBuffer(queue, ringPeak.get(), CL_FALSE, 0,
                                     ringTotal * sizeof(float), hostPeak.data(),
                                     0, nullptr, nullptr),
                 "opencl-psf-read-ring-peak", error) ||
        !checkCl(clFinish(queue), "opencl-psf-read-rings-finish", error)) {
        return false;
    }

    std::vector<int> effectiveRadii(static_cast<std::size_t>(totalBins), 4);
    for (int slice = 0; slice < totalBins; ++slice) {
        const float* energy = hostEnergy.data() + static_cast<std::size_t>(slice) * ringBins;
        const float* peak = hostPeak.data() + static_cast<std::size_t>(slice) * ringBins;
        float totalEnergy = 0.0f;
        float globalPeak = 0.0f;
        for (int r = 0; r <= radiusMax; ++r) {
            totalEnergy += energy[r];
            globalPeak = std::max(globalPeak, peak[r]);
        }
        const int estimated = estimateOpenClSupportRadiusFromRings(
            energy, peak, radiusMax, totalEnergy, globalPeak);
        effectiveRadii[static_cast<std::size_t>(slice)] =
            paddedOpenClSupportRadius(estimated, maxKernelRadiusPx);
    }
    const int firstRadius = effectiveRadii[0];
    bool sameRadius = true;
    for (int slice = 1; slice < totalBins; ++slice) {
        if (effectiveRadii[static_cast<std::size_t>(slice)] != firstRadius) {
            sameRadius = false;
            break;
        }
    }
    if (!sameRadius) {
        // Caller falls back to the shared CPU finalize using the already
        // GPU-normalized base kernels.
        return true;
    }

    const int croppedSize = firstRadius * 2 + 1;
    const std::size_t croppedCount = static_cast<std::size_t>(croppedSize) * croppedSize;
    const std::size_t croppedTotal = croppedCount * static_cast<std::size_t>(totalBins);
    UniqueMem cropFull = makeBuffer(context, CL_MEM_READ_WRITE,
                                    croppedTotal * sizeof(float), nullptr, "psf-crop-full", error);
    UniqueMem cropCore;
    UniqueMem cropStructure;
    if (keepCoreStructure) {
        cropCore = makeBuffer(context, CL_MEM_READ_WRITE,
                              croppedTotal * sizeof(float), nullptr, "psf-crop-core", error);
        cropStructure = makeBuffer(context, CL_MEM_READ_WRITE,
                                   croppedTotal * sizeof(float), nullptr, "psf-crop-structure", error);
    }
    if (!cropFull || (keepCoreStructure && (!cropCore || !cropStructure))) {
        return false;
    }
    UniqueKernel cropKernel = makeKernel(program, "lensDiffCropKernelBatched", error);
    UniqueKernel taperKernel = makeKernel(program, "lensDiffTaperKernelBatched", error);
    if (!cropKernel || !taperKernel) {
        return false;
    }
    auto encodeCropAndTaper = [&](cl_mem src, cl_mem dst) -> bool {
        cl_uint cropArg = 0;
        if (!setKernelArg(cropKernel.get(), cropArg++, src, "opencl-psf-crop-arg-src", error) ||
            !setKernelArg(cropKernel.get(), cropArg++, dst, "opencl-psf-crop-arg-dst", error) ||
            !setKernelArg(cropKernel.get(), cropArg++, kernelSize, "opencl-psf-crop-arg-src-size", error) ||
            !setKernelArg(cropKernel.get(), cropArg++, firstRadius, "opencl-psf-crop-arg-radius", error) ||
            !setKernelArg(cropKernel.get(), cropArg++, croppedSize, "opencl-psf-crop-arg-dst-size", error) ||
            !setKernelArg(cropKernel.get(), cropArg++, totalBins, "opencl-psf-crop-arg-slices", error) ||
            !enqueue2D(queue, cropKernel.get(),
                       static_cast<std::size_t>(croppedSize),
                       static_cast<std::size_t>(croppedSize) * static_cast<std::size_t>(totalBins),
                       "opencl-psf-crop", error)) {
            return false;
        }
        cl_uint taperArg = 0;
        return setKernelArg(taperKernel.get(), taperArg++, dst, "opencl-psf-taper-arg-kernel", error) &&
               setKernelArg(taperKernel.get(), taperArg++, croppedSize, "opencl-psf-taper-arg-size", error) &&
               setKernelArg(taperKernel.get(), taperArg++, firstRadius, "opencl-psf-taper-arg-radius", error) &&
               setKernelArg(taperKernel.get(), taperArg++, totalBins, "opencl-psf-taper-arg-slices", error) &&
               enqueue2D(queue, taperKernel.get(),
                         static_cast<std::size_t>(croppedSize),
                         static_cast<std::size_t>(croppedSize) * static_cast<std::size_t>(totalBins),
                         "opencl-psf-taper", error);
    };
    if (!encodeCropAndTaper(shapedKernels.get(), cropFull.get())) {
        return false;
    }
    if (keepCoreStructure) {
        if (!encodeCropAndTaper(meanKernels.get(), cropCore.get()) ||
            !encodeCropAndTaper(structureKernels.get(), cropStructure.get())) {
            return false;
        }
    }

    for (int bank = 0; bank < bankCount; ++bank) {
        const OpenClPsfBuildPlan& plan = plans[static_cast<std::size_t>(bank)];
        LensDiffPsfBankCache& cache = results[static_cast<std::size_t>(bank)];
        cache = {};
        cache.valid = true;
        cache.key = plan.key;
        cache.supportRadiusPx = firstRadius;
        cache.trimmedCoreStructure = !keepCoreStructure;
        cache.bins.resize(static_cast<std::size_t>(binCount));
        for (int bin = 0; bin < binCount; ++bin) {
            LensDiffPsfBin& outBin = cache.bins[static_cast<std::size_t>(bin)];
            outBin.wavelengthNm = plan.wavelengths[static_cast<std::size_t>(bin)];
            outBin.full.size = croppedSize;
            outBin.full.values.assign(croppedCount, 0.0f);
            if (keepCoreStructure) {
                outBin.core.size = croppedSize;
                outBin.core.values.assign(croppedCount, 0.0f);
                outBin.structure.size = croppedSize;
                outBin.structure.values.assign(croppedCount, 0.0f);
            }
        }
    }
    for (int bank = 0; bank < bankCount; ++bank) {
        for (int bin = 0; bin < binCount; ++bin) {
            const int slice = bank * binCount + bin;
            LensDiffPsfBin& outBin = results[static_cast<std::size_t>(bank)].bins[static_cast<std::size_t>(bin)];
            const std::size_t sourceOffset = static_cast<std::size_t>(slice) * croppedCount * sizeof(float);
            if (!checkCl(clEnqueueReadBuffer(queue, cropFull.get(), CL_FALSE, sourceOffset,
                                             croppedCount * sizeof(float), outBin.full.values.data(),
                                             0, nullptr, nullptr),
                         "opencl-psf-final-read-full", error)) {
                return false;
            }
            if (keepCoreStructure) {
                if (!checkCl(clEnqueueReadBuffer(queue, cropCore.get(), CL_FALSE, sourceOffset,
                                                 croppedCount * sizeof(float), outBin.core.values.data(),
                                                 0, nullptr, nullptr),
                             "opencl-psf-final-read-core", error) ||
                    !checkCl(clEnqueueReadBuffer(queue, cropStructure.get(), CL_FALSE, sourceOffset,
                                                 croppedCount * sizeof(float), outBin.structure.values.data(),
                                                 0, nullptr, nullptr),
                             "opencl-psf-final-read-structure", error)) {
                    return false;
                }
            }
        }
    }
    if (!checkCl(clFinish(queue), "opencl-psf-final-read-finish", error)) {
        return false;
    }
    // Final kernel normalization runs on the host in the same row-major
    // sequential float order as normalizeKernel so the result matches the
    // shared CPU finalize contract bit-for-bit at the final crop scale.
    std::vector<LensDiffKernel*> kernelsToNormalize;
    kernelsToNormalize.reserve(static_cast<std::size_t>(totalBins) * (keepCoreStructure ? 3U : 1U));
    for (int bank = 0; bank < bankCount; ++bank) {
        LensDiffPsfBankCache& cache = results[static_cast<std::size_t>(bank)];
        for (int bin = 0; bin < binCount; ++bin) {
            LensDiffPsfBin& outBin = cache.bins[static_cast<std::size_t>(bin)];
            kernelsToNormalize.push_back(&outBin.full);
            if (keepCoreStructure) {
                kernelsToNormalize.push_back(&outBin.core);
                kernelsToNormalize.push_back(&outBin.structure);
            }
        }
    }
    const unsigned hw = std::max(1U, std::thread::hardware_concurrency());
    const int workerCount = std::max(
        1, std::min<int>(static_cast<int>(kernelsToNormalize.size()),
                         static_cast<int>(std::min(hw, 32U))));
    std::atomic<int> nextKernel {0};
    auto normalizeWorker = [&]() {
        for (;;) {
            const int index = nextKernel.fetch_add(1, std::memory_order_relaxed);
            if (index >= static_cast<int>(kernelsToNormalize.size())) {
                break;
            }
            LensDiffKernel& kernel = *kernelsToNormalize[static_cast<std::size_t>(index)];
            float sum = 0.0f;
            for (float value : kernel.values) {
                sum += value;
            }
            if (sum > 0.0f) {
                const float invSum = 1.0f / sum;
                for (float& value : kernel.values) {
                    value *= invSum;
                }
            }
        }
    };
    if (workerCount <= 1) {
        normalizeWorker();
    } else {
        std::vector<std::thread> workers;
        workers.reserve(static_cast<std::size_t>(workerCount - 1));
        for (int t = 0; t < workerCount - 1; ++t) {
            workers.emplace_back(normalizeWorker);
        }
        normalizeWorker();
        for (std::thread& worker : workers) {
            worker.join();
        }
    }
    if (outCompleted != nullptr) *outCompleted = true;
    return true;
}

bool ensureLensDiffPsfBankOpenCLGpu(cl_command_queue queue,
                                    cl_context context,
                                    const std::shared_ptr<ProgramEntry>& program,
                                    const LensDiffParams& params,
                                    LensDiffPsfBankCache& cache,
                                    std::string* error) {
    if (openClGpuPsfDisabled()) {
        EnsureLensDiffPsfBank(params, cache);
        return true;
    }
    LensDiffScopedTimer timer("opencl-psf-gpu-build");
    auto psfStageNow = []() { return std::chrono::steady_clock::now(); };
    auto psfStageMs = [](std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) {
        return std::chrono::duration_cast<std::chrono::duration<double, std::milli>>(b - a).count();
    };
    auto stageStart = psfStageNow();

    const LensDiffPsfBankKey key = MakeLensDiffPsfBankKey(params);
    const bool needFieldZones = HasLensDiffFieldPhase(params);
    const LensDiffFieldKey fieldKey = MakeLensDiffFieldKey(params);
    const int pupilSize = GetLensDiffEffectivePupilResolution(params.pupilResolution);
    const int rawPsfSize = ChooseLensDiffRawPsfSize(params);
    const bool keepCoreStructure =
        params.lookMode == LensDiffLookMode::Split ||
        params.debugView == LensDiffDebugView::Core ||
        params.debugView == LensDiffDebugView::Structure;
    const bool trimmedReady = !(keepCoreStructure && cache.trimmedCoreStructure);
    const bool canReuseFieldZones = needFieldZones &&
                                    cache.fieldGridSize == 3 &&
                                    cache.fieldZones.size() == 9U &&
                                    cache.fieldKey == fieldKey;
    if (cache.valid && cache.key == key && trimmedReady &&
        !cache.hostBinsDeferred &&
        ((!needFieldZones && cache.fieldZones.empty()) || canReuseFieldZones)) {
        return true;
    }
    const bool globalValid =
        cache.valid && cache.key == key && trimmedReady && !cache.hostBinsDeferred;
    if (!needFieldZones && globalValid) {
        cache.fieldGridSize = 0;
        cache.fieldKey = {};
        cache.fieldZones.clear();
        return true;
    }

    std::vector<OpenClPsfBuildPlan> plans;
    plans.reserve((globalValid ? 0U : 1U) + (needFieldZones ? 9U : 0U));
    if (!globalValid) {
        OpenClPsfBuildPlan plan;
        plan.params = params;
        plan.key = key;
        plan.zoneIndex = -1;
        plan.wavelengths = GetLensDiffSpectralWavelengths(params.spectralMode);
        plans.push_back(std::move(plan));
    }
    if (needFieldZones) {
        for (int zoneY = 0; zoneY < 3; ++zoneY) {
            for (int zoneX = 0; zoneX < 3; ++zoneX) {
                const float normalizedX = static_cast<float>(zoneX - 1);
                const float normalizedY = static_cast<float>(zoneY - 1);
                OpenClPsfBuildPlan plan;
                plan.params = ResolveLensDiffFieldZoneParams(params, normalizedX, normalizedY);
                plan.key = MakeLensDiffPsfBankKey(plan.params);
                plan.zoneIndex = zoneY * 3 + zoneX;
                plan.zoneX = zoneX;
                plan.zoneY = zoneY;
                plan.normalizedX = normalizedX;
                plan.normalizedY = normalizedY;
                plan.radialNorm = std::min(
                    1.0f, std::sqrt(normalizedX * normalizedX + normalizedY * normalizedY) / std::sqrt(2.0f));
                plan.wavelengths = GetLensDiffSpectralWavelengths(plan.params.spectralMode);
                plans.push_back(std::move(plan));
            }
        }
    }
    if (plans.empty()) {
        return true;
    }

    const int maxKernelRadiusPx = std::max(4, ResolveLensDiffMaxKernelRadiusPx(plans[0].params));
    const int kernelSize = maxKernelRadiusPx * 2 + 1;
    const int binCount = static_cast<int>(plans[0].wavelengths.size());
    bool uniformGeometry = binCount > 0;
    for (const OpenClPsfBuildPlan& plan : plans) {
        if (GetLensDiffEffectivePupilResolution(plan.params.pupilResolution) != pupilSize ||
            ChooseLensDiffRawPsfSize(plan.params) != rawPsfSize ||
            std::max(4, ResolveLensDiffMaxKernelRadiusPx(plan.params)) != maxKernelRadiusPx ||
            static_cast<int>(plan.wavelengths.size()) != binCount ||
            plan.params.anisotropyEmphasis != plans[0].params.anisotropyEmphasis) {
            uniformGeometry = false;
            break;
        }
    }
    if (!uniformGeometry) {
        EnsureLensDiffPsfBank(params, cache);
        return true;
    }

    const int bankCount = static_cast<int>(plans.size());
    const int totalBins = bankCount * binCount;
    const auto prepStart = psfStageNow();
    const float referenceFirstZeroRadius = openClReferenceFirstZeroRadius(pupilSize, rawPsfSize);
    LogLensDiffTimingStage("opencl-psf-pref", psfStageMs(stageStart, prepStart));
    LogLensDiffTimingStage("opencl-psf-reference", psfStageMs(prepStart, psfStageNow()));

    std::vector<OpenClPhaseRasterParams> phaseHost(static_cast<std::size_t>(totalBins));
    std::vector<float> invScaleHost(static_cast<std::size_t>(totalBins), 1.0f);
    for (int bank = 0; bank < bankCount; ++bank) {
        const OpenClPsfBuildPlan& plan = plans[static_cast<std::size_t>(bank)];
        const float scaleBase =
            static_cast<float>(std::max(1.0, ResolveLensDiffDiffractionScalePx(plan.params))) /
            referenceFirstZeroRadius;
        const float radiusScale = ResolveLensDiffKernelRadiusScale(plan.params);
        for (int bin = 0; bin < binCount; ++bin) {
            const float wavelength = plan.wavelengths[static_cast<std::size_t>(bin)];
            const float wavelengthOffset = (wavelength - 550.0f) / 110.0f;
            LensDiffParams wavelengthParams = plan.params;
            wavelengthParams.phaseDefocus += plan.params.chromaticFocus * wavelengthOffset;
            if (std::abs(wavelengthParams.phaseDefocus) > 1e-6) {
                wavelengthParams.phaseMode = LensDiffPhaseMode::Enabled;
            }
            const float chromaticScale = std::max(
                0.25f, 1.0f + static_cast<float>(plan.params.chromaticSpread) * wavelengthOffset);
            const float scaleFactor =
                scaleBase * (wavelength / 550.0f) * chromaticScale * radiusScale;
            const int index = bank * binCount + bin;
            invScaleHost[static_cast<std::size_t>(index)] = 1.0f / std::max(scaleFactor, 0.05f);
            fillOpenClPhaseRasterParams(wavelengthParams,
                                        pupilSize,
                                        &phaseHost[static_cast<std::size_t>(index)]);
        }
    }

    bool sharedPupil = true;
    for (int bank = 1; bank < bankCount; ++bank) {
        if (!sameOpenClPupilParams(plans[0].params, plans[static_cast<std::size_t>(bank)].params)) {
            sharedPupil = false;
            break;
        }
    }
    const std::size_t pupilCount = static_cast<std::size_t>(pupilSize) * pupilSize;
    std::vector<float> pupilHost;
    int pupilBankStride = 0;
    if (sharedPupil) {
        const std::shared_ptr<const std::vector<float>> cachedPupil =
            openClCachedPupilAmplitude(plans[0].params, pupilSize);
        if (cachedPupil->size() != pupilCount) {
            return setError(error, "opencl-psf-pupil-size-mismatch");
        }
        pupilHost = *cachedPupil;
    } else {
        pupilBankStride = static_cast<int>(pupilCount);
        pupilHost.resize(pupilCount * static_cast<std::size_t>(bankCount));
        for (int bank = 0; bank < bankCount; ++bank) {
            const std::shared_ptr<const std::vector<float>> bankPupil =
                openClCachedPupilAmplitude(plans[static_cast<std::size_t>(bank)].params, pupilSize);
            if (bankPupil->size() != pupilCount) {
                return setError(error, "opencl-psf-pupil-size-mismatch");
            }
            std::memcpy(pupilHost.data() + pupilCount * static_cast<std::size_t>(bank),
                        bankPupil->data(),
                        pupilCount * sizeof(float));
        }
    }

    const auto pupilBuiltAt = psfStageNow();
    LogLensDiffTimingStage("opencl-psf-pupil-phase-host", psfStageMs(prepStart, pupilBuiltAt));
    UniqueMem pupilMem = makeBuffer(context,
                                    CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                                    pupilHost.size() * sizeof(float),
                                    pupilHost.data(),
                                    "psf-pupil-stack",
                                    error);
    UniqueMem phaseMem = makeBuffer(context,
                                    CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                                    phaseHost.size() * sizeof(OpenClPhaseRasterParams),
                                    phaseHost.data(),
                                    "psf-phase-params",
                                    error);
    UniqueMem invScaleMem = makeBuffer(context,
                                       CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                                       invScaleHost.size() * sizeof(float),
                                       invScaleHost.data(),
                                       "psf-inv-scales",
                                       error);
    if (!pupilMem || !phaseMem || !invScaleMem) {
        return false;
    }

    const auto uploadsBuiltAt = psfStageNow();
    const std::size_t rawCount = static_cast<std::size_t>(rawPsfSize) * rawPsfSize;
    const std::size_t spectrumBytes = rawCount * static_cast<std::size_t>(totalBins) * sizeof(float) * 2U;
    UniqueMem spectrumMem = makeBuffer(context,
                                       CL_MEM_READ_WRITE,
                                       spectrumBytes,
                                       nullptr,
                                       "psf-spectrum-stack",
                                       error);
    if (!spectrumMem) {
        return false;
    }
    const float zeroPattern = 0.0f;
    if (!checkCl(clEnqueueFillBuffer(queue,
                                     spectrumMem.get(),
                                     &zeroPattern,
                                     sizeof(zeroPattern),
                                     0,
                                     spectrumBytes,
                                     0,
                                     nullptr,
                                     nullptr),
                 "opencl-psf-zero-spectrum",
                 error)) {
        return false;
    }

    UniqueKernel embedKernel = makeKernel(program, "lensDiffEmbedPupilSpectrum", error);
    if (!embedKernel) {
        return false;
    }
    const int offset = std::max(0, (rawPsfSize - pupilSize) / 2);
    cl_uint arg = 0;
    if (!setKernelArg(embedKernel.get(), arg++, pupilMem.get(), "opencl-psf-embed-arg-pupil", error) ||
        !setKernelArg(embedKernel.get(), arg++, phaseMem.get(), "opencl-psf-embed-arg-phase", error) ||
        !setKernelArg(embedKernel.get(), arg++, pupilSize, "opencl-psf-embed-arg-pupil-size", error) ||
        !setKernelArg(embedKernel.get(), arg++, rawPsfSize, "opencl-psf-embed-arg-raw-size", error) ||
        !setKernelArg(embedKernel.get(), arg++, offset, "opencl-psf-embed-arg-offset", error) ||
        !setKernelArg(embedKernel.get(), arg++, pupilBankStride, "opencl-psf-embed-arg-stride", error) ||
        !setKernelArg(embedKernel.get(), arg++, binCount, "opencl-psf-embed-arg-bins-per-bank", error) ||
        !setKernelArg(embedKernel.get(), arg++, totalBins, "opencl-psf-embed-arg-total-bins", error) ||
        !setKernelArg(embedKernel.get(), arg++, spectrumMem.get(), "opencl-psf-embed-arg-spectrum", error) ||
        !enqueue2D(queue,
                   embedKernel.get(),
                   static_cast<std::size_t>(pupilSize),
                   static_cast<std::size_t>(pupilSize) * static_cast<std::size_t>(totalBins),
                   "opencl-psf-embed",
                   error)) {
        return false;
    }

    const auto embedDoneAt = psfStageNow();
    LogLensDiffTimingStage(
        "opencl-psf-embed",
        psfStageMs(uploadsBuiltAt, embedDoneAt),
        "bins=" + std::to_string(totalBins) + ",raw=" + std::to_string(rawPsfSize));
    if (!lensDiffOpenCLVkFFTEncodeRect(queue,
                                       spectrumMem.get(),
                                       rawPsfSize,
                                       rawPsfSize,
                                       totalBins,
                                       false,
                                       false,
                                       error)) {
        return false;
    }
    const auto fftDoneAt = psfStageNow();
    LogLensDiffTimingStage(
        "opencl-psf-fft-call",
        psfStageMs(embedDoneAt, fftDoneAt),
        "bins=" + std::to_string(totalBins) + ",raw=" + std::to_string(rawPsfSize));

    const std::size_t kernelCount = static_cast<std::size_t>(kernelSize) * kernelSize;
    const std::size_t kernelValues = kernelCount * static_cast<std::size_t>(totalBins);
    UniqueMem kernelMem = makeBuffer(context,
                                     CL_MEM_READ_WRITE,
                                     kernelValues * sizeof(float),
                                     nullptr,
                                     "psf-base-kernels",
                                     error);
    if (!kernelMem) {
        return false;
    }
    UniqueKernel resampleKernel = makeKernel(program, "lensDiffResampleBaseKernels", error);
    if (!resampleKernel) {
        return false;
    }
    arg = 0;
    if (!setKernelArg(resampleKernel.get(), arg++, spectrumMem.get(), "opencl-psf-resample-arg-spectra", error) ||
        !setKernelArg(resampleKernel.get(), arg++, invScaleMem.get(), "opencl-psf-resample-arg-invscales", error) ||
        !setKernelArg(resampleKernel.get(), arg++, rawPsfSize, "opencl-psf-resample-arg-raw-size", error) ||
        !setKernelArg(resampleKernel.get(), arg++, maxKernelRadiusPx, "opencl-psf-resample-arg-support", error) ||
        !setKernelArg(resampleKernel.get(), arg++, kernelSize, "opencl-psf-resample-arg-kernel-size", error) ||
        !setKernelArg(resampleKernel.get(), arg++, totalBins, "opencl-psf-resample-arg-bins", error) ||
        !setKernelArg(resampleKernel.get(), arg++, kernelMem.get(), "opencl-psf-resample-arg-out", error) ||
        !enqueue2D(queue,
                   resampleKernel.get(),
                   static_cast<std::size_t>(kernelSize),
                   static_cast<std::size_t>(kernelSize) * static_cast<std::size_t>(totalBins),
                   "opencl-psf-resample",
                   error)) {
        return false;
    }

    const auto resampleDoneAt = psfStageNow();
    std::vector<LensDiffPsfBankCache> results(static_cast<std::size_t>(bankCount));
    bool gpuFinalizeCompleted = false;
    bool baseNormalizedByGpu = false;
    if (!openClCpuFinalizeForced()) {
        if (!finalizePsfBankGpuOpenCL(queue,
                                      context,
                                      program,
                                      kernelMem.get(),
                                      plans,
                                      kernelSize,
                                      maxKernelRadiusPx,
                                      keepCoreStructure,
                                      static_cast<float>(plans[0].params.anisotropyEmphasis),
                                      results,
                                      &baseNormalizedByGpu,
                                      &gpuFinalizeCompleted,
                                      error)) {
            return false;
        }
        const auto finalizeDoneAt = psfStageNow();
        LogLensDiffTimingStage("opencl-psf-gpu-finalize",
                               psfStageMs(resampleDoneAt, finalizeDoneAt),
                               std::string("completed=") + (gpuFinalizeCompleted ? "1" : "0"));
    }
    if (!gpuFinalizeCompleted) {
        std::vector<std::vector<LensDiffKernel>> baseKernelsByPlan(static_cast<std::size_t>(bankCount));
        for (int bank = 0; bank < bankCount; ++bank) {
            auto& bankKernels = baseKernelsByPlan[static_cast<std::size_t>(bank)];
            bankKernels.resize(static_cast<std::size_t>(binCount));
            for (int bin = 0; bin < binCount; ++bin) {
                LensDiffKernel& kernel = bankKernels[static_cast<std::size_t>(bin)];
                kernel.size = kernelSize;
                kernel.values.resize(kernelCount);
            }
        }
        // Enqueue one non-blocking read per slice directly into the final
        // LensDiffKernel storage (avoids a second 94 MB host staging copy).
        for (int bank = 0; bank < bankCount; ++bank) {
            for (int bin = 0; bin < binCount; ++bin) {
                const std::size_t sliceOffset =
                    static_cast<std::size_t>(bank * binCount + bin) * kernelCount;
                LensDiffKernel& kernel =
                    baseKernelsByPlan[static_cast<std::size_t>(bank)][static_cast<std::size_t>(bin)];
                if (!checkCl(clEnqueueReadBuffer(queue,
                                                 kernelMem.get(),
                                                 CL_FALSE,
                                                 sliceOffset * sizeof(float),
                                                 kernelCount * sizeof(float),
                                                 kernel.values.data(),
                                                 0,
                                                 nullptr,
                                                 nullptr),
                             "opencl-psf-read-base-kernel-slice",
                             error)) {
                    return false;
                }
            }
        }
        if (!checkCl(clFinish(queue), "opencl-psf-read-base-kernels-finish", error)) {
            return false;
        }
        const auto readbackDoneAt = psfStageNow();
        LogLensDiffTimingStage("opencl-psf-readback", psfStageMs(resampleDoneAt, readbackDoneAt));

        // Normalize each base kernel in parallel (one thread per slice); the
        // summation order inside each slice stays row-major to match the CPU
        // normalizeKernel contract. Skip when the GPU finalize helper already
        // normalized the base kernels before detecting non-uniform radii.
        if (!baseNormalizedByGpu) {
            const int totalKernelSlices = bankCount * binCount;
            const unsigned hardwareThreads = std::max(1U, std::thread::hardware_concurrency());
            const int workerCount = std::max(
                1,
                std::min(totalKernelSlices, static_cast<int>(std::min(hardwareThreads, 32U))));
            std::atomic<int> nextSlice {0};
            auto normalizeWorker = [&]() {
                for (;;) {
                    const int index = nextSlice.fetch_add(1, std::memory_order_relaxed);
                    if (index >= totalKernelSlices) {
                        break;
                    }
                    const int bank = index / binCount;
                    const int bin = index - bank * binCount;
                    LensDiffKernel& kernel =
                        baseKernelsByPlan[static_cast<std::size_t>(bank)][static_cast<std::size_t>(bin)];
                    float sum = 0.0f;
                    for (float value : kernel.values) {
                        sum += value;
                    }
                    if (sum > 0.0f) {
                        const float invSum = 1.0f / sum;
                        for (float& value : kernel.values) {
                            value *= invSum;
                        }
                    }
                }
            };
            if (workerCount <= 1) {
                normalizeWorker();
            } else {
                std::vector<std::thread> workers;
                workers.reserve(static_cast<std::size_t>(workerCount - 1));
                for (int t = 0; t < workerCount - 1; ++t) {
                    workers.emplace_back(normalizeWorker);
                }
                normalizeWorker();
                for (std::thread& worker : workers) {
                    worker.join();
                }
            }
        }

        std::vector<LensDiffPsfBankFinalizeInput> finalizeInputs(static_cast<std::size_t>(bankCount));
        for (int bank = 0; bank < bankCount; ++bank) {
            LensDiffPsfBankFinalizeInput& input = finalizeInputs[static_cast<std::size_t>(bank)];
            input.params = &plans[static_cast<std::size_t>(bank)].params;
            input.key = &plans[static_cast<std::size_t>(bank)].key;
            input.wavelengths = &plans[static_cast<std::size_t>(bank)].wavelengths;
            input.baseKernels = &baseKernelsByPlan[static_cast<std::size_t>(bank)];
            input.cache = &results[static_cast<std::size_t>(bank)];
        }
        const auto basePrepDoneAt = psfStageNow();
        LogLensDiffTimingStage("opencl-psf-base-prep", psfStageMs(readbackDoneAt, basePrepDoneAt));
        FinalizeLensDiffPsfBanksFromBaseKernels(finalizeInputs, keepCoreStructure);
        const auto finalizeDoneAt = psfStageNow();
        LogLensDiffTimingStage("opencl-psf-cpu-finalize", psfStageMs(basePrepDoneAt, finalizeDoneAt));
    }

    std::size_t resultOffset = 0;
    if (!globalValid) {
        cache = std::move(results[0]);
        resultOffset = 1;
    }
    cache.trimmedCoreStructure = !keepCoreStructure;
    if (needFieldZones) {
        cache.fieldGridSize = 3;
        cache.fieldKey = fieldKey;
        cache.fieldZones.clear();
        cache.fieldZones.reserve(9);
        for (std::size_t i = resultOffset; i < results.size(); ++i) {
            const OpenClPsfBuildPlan& plan = plans[i];
            LensDiffPsfBankCache& zoneCache = results[i];
            LensDiffFieldZoneCache zone {};
            zone.zoneX = plan.zoneX;
            zone.zoneY = plan.zoneY;
            zone.normalizedX = plan.normalizedX;
            zone.normalizedY = plan.normalizedY;
            zone.radialNorm = plan.radialNorm;
            zone.resolvedParams = plan.params;
            zone.key = zoneCache.key;
            zone.bins = std::move(zoneCache.bins);
            zone.supportRadiusPx = zoneCache.supportRadiusPx;
            zone.pupilDisplaySize = zoneCache.pupilDisplaySize;
            zone.pupilDisplay = std::move(zoneCache.pupilDisplay);
            zone.phaseDisplaySize = zoneCache.phaseDisplaySize;
            zone.phaseDisplay = std::move(zoneCache.phaseDisplay);
            cache.fieldZones.push_back(std::move(zone));
        }
    } else {
        cache.fieldGridSize = 0;
        cache.fieldKey = {};
        cache.fieldZones.clear();
    }
    return true;
}

bool ensureLensDiffPsfBankOpenCL(cl_command_queue queue,
                                 cl_context context,
                                 const std::shared_ptr<ProgramEntry>& program,
                                 const LensDiffParams& params,
                                 LensDiffPsfBankCache& cache,
                                 std::string* error) {
    std::string gpuError;
    if (ensureLensDiffPsfBankOpenCLGpu(queue, context, program, params, cache, &gpuError)) {
        return true;
    }
    const char* strictValue = std::getenv("LENSDIFF_OPENCL_GPU_PSF_STRICT");
    const bool strict = strictValue != nullptr && *strictValue != '\0' &&
                        std::string(strictValue) != "0" && std::string(strictValue) != "false" &&
                        std::string(strictValue) != "FALSE";
    if (strict) {
        if (error != nullptr) {
            *error = gpuError.empty() ? std::string("opencl-gpu-psf-failed") : gpuError;
        }
        return false;
    }
    LogLensDiffDiagnosticEvent("opencl-gpu-psf-fallback",
                               gpuError.empty() ? std::string("unknown") : gpuError);
    EnsureLensDiffPsfBank(params, cache);
    return true;
}

} // namespace

bool RunLensDiffOpenCL(const LensDiffRenderRequest& request,
                       const LensDiffParams& params,
                       LensDiffPsfBankCache& cache,
                       std::string* error) {
    cl_command_queue queue = static_cast<cl_command_queue>(request.openCLCommandQueue);
    if (!request.hostEnabledOpenCLRender || queue == nullptr) {
        return setError(error, "opencl-render-not-enabled");
    }
    OpenClScratchRenderScope scratchRenderScope;

    cl_context context = nullptr;
    cl_device_id device = nullptr;
    cl_int err = clGetCommandQueueInfo(queue, CL_QUEUE_CONTEXT, sizeof(context), &context, nullptr);
    if (!checkCl(err, "opencl-get-context", error)) return false;
    err = clGetCommandQueueInfo(queue, CL_QUEUE_DEVICE, sizeof(device), &device, nullptr);
    if (!checkCl(err, "opencl-get-device", error)) return false;
    if (context == nullptr || device == nullptr) {
        return setError(error, "opencl-missing-context-or-device");
    }

    bool trimRequested = gOpenClCacheTrimRequested.exchange(false, std::memory_order_acq_rel);
    if (!trimRequested && cache.valid) {
        const LensDiffPsfBankKey currentKey = MakeLensDiffPsfBankKey(params);
        const LensDiffFieldKey currentFieldKey = MakeLensDiffFieldKey(params);
        if (!(cache.key == currentKey) || !(cache.fieldKey == currentFieldKey)) {
            trimRequested = true;
        }
    }
    if (trimRequested) {
        trimOpenClCachesForRender();
    }

    const bool imageMode = request.src.openCLImage != nullptr || request.dst.openCLImage != nullptr;
    if (imageMode) {
        if (request.src.openCLImage == nullptr || request.dst.openCLImage == nullptr) {
            return setError(error, "opencl-image-mode-requires-source-and-destination-images");
        }
    } else if (request.src.data == nullptr || request.dst.data == nullptr) {
        return setError(error, "opencl-buffer-mode-missing-source-or-destination-buffer");
    }

    const int nativeWidth = request.src.bounds.width();
    const int nativeHeight = request.src.bounds.height();
    if (nativeWidth <= 0 || nativeHeight <= 0 || request.dst.bounds.width() <= 0 || request.dst.bounds.height() <= 0) {
        return setError(error, "opencl-invalid-bounds");
    }
    if (!imageMode && (request.src.rowBytes <= 0 || request.dst.rowBytes <= 0)) {
        return setError(error, "opencl-invalid-rowbytes");
    }

    auto program = getProgram(context, device, error);
    if (!program) return false;

    LogLensDiffDiagnosticEvent("opencl-render-mode", imageMode ? "image" : "buffer");

    const double workingScale = ResolveLensDiffEffectWorkingScale(params);
    const bool resolutionAwareActive = params.resolutionAware && std::abs(workingScale - 1.0) > 1.0e-6;
    const int width = resolutionAwareActive ? std::max(1, static_cast<int>(std::lround(nativeWidth * workingScale))) : nativeWidth;
    const int height = resolutionAwareActive ? std::max(1, static_cast<int>(std::lround(nativeHeight * workingScale))) : nativeHeight;
    const int nativeCount = nativeWidth * nativeHeight;
    const int workingCount = width * height;
    const bool splitMode = params.lookMode == LensDiffLookMode::Split;
    const int debug = static_cast<int>(params.debugView);
    const bool needCore = splitMode || (!resolutionAwareActive && debug == kLensDiffDebugCore);
    const bool needStructure = splitMode || (!resolutionAwareActive && debug == kLensDiffDebugStructure);
    const bool needCoreOutput = !resolutionAwareActive && debug == kLensDiffDebugCore;
    const bool needStructureOutput = !resolutionAwareActive && debug == kLensDiffDebugStructure;
    const bool staticDebug = params.debugView == LensDiffDebugView::Pupil ||
                             params.debugView == LensDiffDebugView::Psf ||
                             params.debugView == LensDiffDebugView::Otf ||
                             params.debugView == LensDiffDebugView::Phase ||
                             params.debugView == LensDiffDebugView::PhaseEdge ||
                             params.debugView == LensDiffDebugView::FieldPsf ||
                             params.debugView == LensDiffDebugView::ChromaticSplit;

    if (staticDebug) {
        EnsureLensDiffPsfBank(params, cache);
        const std::vector<float>& staticDebugRgba =
            GetLensDiffStaticDebugRgbaCached(params, &cache, nativeWidth, nativeHeight);
        if (staticDebugRgba.empty()) {
            return setError(error, "opencl-static-debug-empty");
        }
        UniqueMem debugUpload = makeBuffer(context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                                           staticDebugRgba.size() * sizeof(float),
                                           const_cast<float*>(staticDebugRgba.data()), "debug-static", error);
        if (!debugUpload) return false;
        if (!packOutput(queue, context, program, request, params, debugUpload.get(), debugUpload.get(), imageMode,
                        false, false, nativeWidth, nativeHeight, error) ||
            !checkCl(clFinish(queue), "opencl-finish-static-debug", error)) {
            return false;
        }
        return true;
    }

    // Frame-scoped main buffers come from the persistent main-buffer cache:
    // they are fully rewritten each frame, and keeping them alive avoids the
    // per-frame clCreateBuffer/clReleaseMemObject churn (~0.7 GiB per 4K
    // frame). Scratch buffers still use the bounded LRU pool below.
    const bool profileFrame = std::getenv("LENSDIFF_OPENCL_PROFILE_BATCH") != nullptr;
    const auto frameT0 = std::chrono::steady_clock::now();
    auto frameMs = [&frameT0] {
        return std::chrono::duration_cast<std::chrono::duration<double, std::milli>>(
                   std::chrono::steady_clock::now() - frameT0)
            .count();
    };
    double framePrepMs = 0.0;
    const std::size_t nativeRgbaBytes = static_cast<std::size_t>(nativeCount) * sizeof(float) * 4U;
    const std::size_t workingRgbaBytes = static_cast<std::size_t>(workingCount) * sizeof(float) * 4U;
    const std::size_t workingScalarBytes = static_cast<std::size_t>(workingCount) * sizeof(float);
    BorrowedMem linearNative = getOpenClMainBuffer(context, queue, "linear-native",
                                                   CL_MEM_READ_WRITE, nativeRgbaBytes, error);
    BorrowedMem workingSrc = getOpenClMainBuffer(context, queue, "working-src",
                                                 CL_MEM_READ_WRITE, workingRgbaBytes, error);
    BorrowedMem mask = getOpenClMainBuffer(context, queue, "mask",
                                           CL_MEM_READ_WRITE, workingScalarBytes, error);
    BorrowedMem redistributed = getOpenClMainBuffer(context, queue, "redistributed",
                                                    CL_MEM_READ_WRITE, workingRgbaBytes, error);
    BorrowedMem driver = getOpenClMainBuffer(context, queue, "driver",
                                             CL_MEM_READ_WRITE, workingScalarBytes, error);
    if (!linearNative.get() || !workingSrc.get() || !mask.get() || !redistributed.get() || !driver.get()) {
        return false;
    }

    const int transfer = params.inputTransfer == LensDiffInputTransfer::DavinciIntermediate ? 1 : 0;
    if (imageMode) {
        UniqueKernel decode = makeKernel(program, "lensDiffDecodeImage", error);
        if (!decode) return false;
        cl_mem srcImage = static_cast<cl_mem>(request.src.openCLImage);
        cl_uint arg = 0;
        if (!setKernelArg(decode.get(), arg++, srcImage, "opencl-decode-image-arg-src", error) ||
            !setKernelArg(decode.get(), arg++, linearNative.get(), "opencl-decode-image-arg-dst", error) ||
            !setKernelArg(decode.get(), arg++, nativeWidth, "opencl-decode-image-arg-width", error) ||
            !setKernelArg(decode.get(), arg++, nativeHeight, "opencl-decode-image-arg-height", error) ||
            !setKernelArg(decode.get(), arg++, transfer, "opencl-decode-image-arg-transfer", error) ||
            !enqueue2D(queue, decode.get(), static_cast<std::size_t>(nativeWidth), static_cast<std::size_t>(nativeHeight),
                       "opencl-decode-image", error)) {
            return false;
        }
    } else {
        UniqueKernel decode = makeKernel(program, "lensDiffDecodeBuffer", error);
        if (!decode) return false;
        cl_mem srcBuffer = static_cast<cl_mem>(request.src.data);
        const cl_long rowBytes = static_cast<cl_long>(request.src.rowBytes);
        cl_uint arg = 0;
        if (!setKernelArg(decode.get(), arg++, srcBuffer, "opencl-decode-buffer-arg-src", error) ||
            !setKernelArg(decode.get(), arg++, linearNative.get(), "opencl-decode-buffer-arg-dst", error) ||
            !setKernelArg(decode.get(), arg++, nativeWidth, "opencl-decode-buffer-arg-width", error) ||
            !setKernelArg(decode.get(), arg++, nativeHeight, "opencl-decode-buffer-arg-height", error) ||
            !setKernelArg(decode.get(), arg++, rowBytes, "opencl-decode-buffer-arg-rowbytes", error) ||
            !setKernelArg(decode.get(), arg++, transfer, "opencl-decode-buffer-arg-transfer", error) ||
            !enqueue2D(queue, decode.get(), static_cast<std::size_t>(nativeWidth), static_cast<std::size_t>(nativeHeight),
                       "opencl-decode-buffer", error)) {
            return false;
        }
    }

    {
        UniqueKernel prepare = makeKernel(program, "lensDiffPrepare", error);
        if (!prepare) return false;
        const int extraction = params.extractionMode == LensDiffExtractionMode::Luma ? 1 : 0;
        const float threshold = static_cast<float>(params.threshold);
        const float softness = static_cast<float>(params.softnessStops);
        const float pointEmphasis = static_cast<float>(params.pointEmphasis);
        const float redistributionScale = 1.0f - static_cast<float>(std::clamp(params.corePreserve, 0.0, 1.0));
        cl_uint arg = 0;
        if (!setKernelArg(prepare.get(), arg++, linearNative.get(), "opencl-prepare-arg-native", error) ||
            !setKernelArg(prepare.get(), arg++, workingSrc.get(), "opencl-prepare-arg-working", error) ||
            !setKernelArg(prepare.get(), arg++, mask.get(), "opencl-prepare-arg-mask", error) ||
            !setKernelArg(prepare.get(), arg++, redistributed.get(), "opencl-prepare-arg-redistributed", error) ||
            !setKernelArg(prepare.get(), arg++, driver.get(), "opencl-prepare-arg-driver", error) ||
            !setKernelArg(prepare.get(), arg++, nativeWidth, "opencl-prepare-arg-native-width", error) ||
            !setKernelArg(prepare.get(), arg++, nativeHeight, "opencl-prepare-arg-native-height", error) ||
            !setKernelArg(prepare.get(), arg++, width, "opencl-prepare-arg-width", error) ||
            !setKernelArg(prepare.get(), arg++, height, "opencl-prepare-arg-height", error) ||
            !setKernelArg(prepare.get(), arg++, extraction, "opencl-prepare-arg-extraction", error) ||
            !setKernelArg(prepare.get(), arg++, threshold, "opencl-prepare-arg-threshold", error) ||
            !setKernelArg(prepare.get(), arg++, softness, "opencl-prepare-arg-softness", error) ||
            !setKernelArg(prepare.get(), arg++, pointEmphasis, "opencl-prepare-arg-point", error) ||
            !setKernelArg(prepare.get(), arg++, redistributionScale, "opencl-prepare-arg-redist-scale", error) ||
            !enqueue2D(queue, prepare.get(), static_cast<std::size_t>(width), static_cast<std::size_t>(height),
                       "opencl-prepare", error)) {
            return false;
        }
    }

    if (params.debugView == LensDiffDebugView::Selection) {
        UniqueMem debugSelection = makeRgbaBuffer(context, static_cast<std::size_t>(nativeCount), "debug-selection", error);
        if (!debugSelection) return false;
        if (!runGrayToRgbaResample(queue, program, mask.get(), debugSelection.get(),
                                   width, height, nativeWidth, nativeHeight, error) ||
            !packOutput(queue, context, program, request, params, debugSelection.get(), linearNative.get(), imageMode,
                        false, false, nativeWidth, nativeHeight, error) ||
            !checkCl(clFinish(queue), "opencl-finish-selection", error)) {
            return false;
        }
        return true;
    }

    if (!ensureLensDiffPsfBankOpenCL(queue, context, program, params, cache, error)) {
        return false;
    }
    if (cache.bins.empty()) {
        return setError(error, "opencl-psf-cache-empty");
    }
    // The PSF field-zone cache key covers optical field parameters only;
    // look edits (gains, shoulders, spectrum force, physical/split switch)
    // reuse the cached bins. Refresh each zone's resolved look parameters
    // from the current request so render paths never consume a stale
    // snapshot from when the cache was built.
    for (LensDiffFieldZoneCache& zone : cache.fieldZones) {
        zone.resolvedParams = ResolveLensDiffFieldZoneParams(params, zone.normalizedX, zone.normalizedY);
    }

    framePrepMs = frameMs();
    const double scatterRadiusPx = ResolveLensDiffScatterRadiusPx(params);
    const bool scatterActive = params.scatterAmount > 1.0e-6 && scatterRadiusPx > 0.25;
    const bool scatterDebug = !resolutionAwareActive && debug == kLensDiffDebugScatter;
    const char* scatterSpatialEnv = std::getenv("LENSDIFF_OPENCL_SCATTER_SPATIAL");
    const bool useSpatialScatter = scatterRadiusPx <= 256.0 &&
        (scatterSpatialEnv == nullptr || std::strcmp(scatterSpatialEnv, "0") != 0);
    const bool needScatterPreview = scatterDebug || (scatterActive && !useSpatialScatter);
    const float creativeFringePx = static_cast<float>(std::max(0.0, ResolveLensDiffCreativeFringePx(params)));
    const bool creativeFringeActive = creativeFringePx > 1.0e-6f;
    const bool needCreativePreview = creativeFringeActive ||
                                     (!resolutionAwareActive && debug == kLensDiffDebugCreativeFringe);
    // Non-field Split needs the Core/Structure planes as the real
    // convolution intermediates for renderBins, even when they are not
    // separately displayed as debug outputs. Field Split uses per-zone
    // temporaries instead and only keeps these when the debug view asks.
    const bool needCoreBuffer = needCoreOutput || (cache.fieldZones.empty() && needCore);
    const bool needStructureBuffer = needStructureOutput || (cache.fieldZones.empty() && needStructure);
    BorrowedMem coreEffect;
    if (needCoreBuffer) {
        coreEffect = getOpenClMainBuffer(context, queue, "core-effect",
                                         CL_MEM_READ_WRITE, workingRgbaBytes, error);
    }
    BorrowedMem structureEffect;
    if (needStructureBuffer) {
        structureEffect = getOpenClMainBuffer(context, queue, "structure-effect",
                                              CL_MEM_READ_WRITE, workingRgbaBytes, error);
    }
    BorrowedMem effect = getOpenClMainBuffer(context, queue, "effect",
                                             CL_MEM_READ_WRITE, workingRgbaBytes, error);
    BorrowedMem finalImage = getOpenClMainBuffer(context, queue, "final",
                                                 CL_MEM_READ_WRITE, nativeRgbaBytes, error);
    BorrowedMem scatterPreview;
    if (needScatterPreview) {
        scatterPreview = getOpenClMainBuffer(context, queue, "scatter-preview",
                                             CL_MEM_READ_WRITE, workingRgbaBytes, error);
    }
    BorrowedMem creativePreview;
    if (needCreativePreview) {
        creativePreview = getOpenClMainBuffer(context, queue, "creative-preview",
                                              CL_MEM_READ_WRITE, workingRgbaBytes, error);
    }
    if ((needCoreBuffer && !coreEffect.get()) || (needStructureBuffer && !structureEffect.get()) ||
        !effect.get() || !finalImage.get() || (needScatterPreview && !scatterPreview.get()) ||
        (needCreativePreview && !creativePreview.get())) {
        return false;
    }

    std::unordered_map<std::string, cl_mem> rgbSourceSpectrumCache;
    std::unordered_map<std::string, cl_mem> scalarSourceSpectrumCache;
    std::unordered_map<std::string, std::shared_ptr<PersistentKernelSpectrum>> kernelSpectrumCache;

    if (cache.fieldZones.empty()) {
        if (!renderBins(queue, context, program, redistributed.get(), driver.get(), cache.bins, params,
                        needCore ? coreEffect.get() : nullptr,
                        needStructure ? structureEffect.get() : nullptr,
                        effect.get(), width, height,
                        rgbSourceSpectrumCache, scalarSourceSpectrumCache, kernelSpectrumCache, error)) {
            return false;
        }
    } else {
        if ((needCoreOutput && !runClear(queue, program, coreEffect.get(), workingCount, error)) ||
            (needStructureOutput && !runClear(queue, program, structureEffect.get(), workingCount, error)) ||
            !runClear(queue, program, effect.get(), workingCount, error)) {
            return false;
        }
        const char* batchedR2cEnv = std::getenv("LENSDIFF_OPENCL_VKFFT_R2C");
        const char* batchedEnv = std::getenv("LENSDIFF_OPENCL_FIELD_BATCHED");
        const bool r2cRequested =
            batchedR2cEnv == nullptr || std::strcmp(batchedR2cEnv, "0") != 0;
        bool splitFusedSelected =
            splitMode && needCore && needStructure && r2cRequested &&
            openClSplitFusedEnabled() &&
            (params.spectralMode == LensDiffSpectralMode::Spectral5 ||
             params.spectralMode == LensDiffSpectralMode::Spectral9) &&
            !cache.fieldZones.empty();
        int splitFusedZoneSlots = static_cast<int>(cache.fieldZones.size());
        if (splitFusedSelected) {
            std::size_t maxZoneScratchBytes = 0;
            std::size_t maxZoneStackBytes = 0;
            std::size_t maxWorkStackBytes = 0;
            std::size_t maxDriverBytes = 0;
            for (const auto& zone : cache.fieldZones) {
                const int binCount = std::min<int>(
                    static_cast<int>(zone.bins.size()), kLensDiffMaxSpectralBins);
                if (binCount <= 0) {
                    splitFusedSelected = false;
                    break;
                }
                int maxKernelSize = 1;
                for (int i = 0; i < binCount; ++i) {
                    const LensDiffPsfBin& bin = zone.bins[static_cast<std::size_t>(i)];
                    if (bin.core.size <= 0 || bin.structure.size <= 0) {
                        splitFusedSelected = false;
                        break;
                    }
                    maxKernelSize = std::max(maxKernelSize, bin.core.size);
                    maxKernelSize = std::max(maxKernelSize, bin.structure.size);
                }
                if (!splitFusedSelected) break;
                const int paddedWidth = nextFastFourierSize(width + maxKernelSize - 1);
                const int paddedHeight = nextFastFourierSize(height + maxKernelSize - 1);
                const std::size_t sliceBytes =
                    static_cast<std::size_t>(paddedWidth + 2) *
                    static_cast<std::size_t>(paddedHeight) * sizeof(float);
                const std::size_t stackBytes =
                    sliceBytes * static_cast<std::size_t>(2 * binCount);
                maxZoneStackBytes = std::max(maxZoneStackBytes, stackBytes);
                maxWorkStackBytes = std::max(maxWorkStackBytes, stackBytes);
                maxDriverBytes = std::max(maxDriverBytes, sliceBytes);
                // One zone needs its combined kernel stack, work stack and
                // the cached driver spectrum live at the same time.
                const std::size_t needed =
                    sliceBytes * static_cast<std::size_t>(4 * binCount + 1);
                maxZoneScratchBytes = std::max(maxZoneScratchBytes, needed);
            }
            const std::size_t scratchBudget = openClScratchBudgetBytes(device);
            if (splitFusedSelected && maxZoneScratchBytes > scratchBudget) {
                splitFusedSelected = false;
            }
            if (splitFusedSelected && maxZoneStackBytes > 0) {
                const std::size_t reserved =
                    maxWorkStackBytes + maxDriverBytes;
                const std::size_t available = scratchBudget > reserved
                    ? scratchBudget - reserved
                    : 0;
                const std::size_t slots = std::max<std::size_t>(1, available / maxZoneStackBytes);
                splitFusedZoneSlots = static_cast<int>(std::min<std::size_t>(
                    slots, std::max<std::size_t>(1, cache.fieldZones.size())));
            }
        }
        BorrowedMem zoneCore;
        if (needCore && !splitFusedSelected) {
            zoneCore = getOpenClMainBuffer(context, queue, "zone-core",
                                           CL_MEM_READ_WRITE, workingRgbaBytes, error);
        }
        BorrowedMem zoneStructure;
        if (needStructure && !splitFusedSelected) {
            zoneStructure = getOpenClMainBuffer(context, queue, "zone-structure",
                                                CL_MEM_READ_WRITE, workingRgbaBytes, error);
        }
        if ((needCore && !splitFusedSelected && !zoneCore.get()) ||
            (needStructure && !splitFusedSelected && !zoneStructure.get())) {
            return false;
        }

        // Fused Split field path: per zone build a Core+Structure R2C
        // kernel stack, multiply/inverse into the shared work stack once,
        // then map both effects, apply shoulders/gains, weight and
        // accumulate directly into the final effect/core/structure buffers.
        // Eliminates per-zone extract/map/shoulder/combine/accumulate
        // passes and zoneCore/zoneStructure temporary buffers. Roll back
        // with LENSDIFF_OPENCL_SPLIT_FUSED=0.
        bool splitFusedDone = false;
        if (splitFusedSelected) {
            bool ok = true;
            int zoneIndex = 0;
            for (const auto& zone : cache.fieldZones) {
                const int binCount = std::min<int>(
                    static_cast<int>(zone.bins.size()), kLensDiffMaxSpectralBins);
                int maxKernelSize = 1;
                for (int i = 0; i < binCount; ++i) {
                    const LensDiffPsfBin& bin = zone.bins[static_cast<std::size_t>(i)];
                    maxKernelSize = std::max(maxKernelSize, bin.core.size);
                    maxKernelSize = std::max(maxKernelSize, bin.structure.size);
                }
                const int paddedWidth = nextFastFourierSize(width + maxKernelSize - 1);
                const int paddedHeight = nextFastFourierSize(height + maxKernelSize - 1);
                const int rowStrideFloats = paddedWidth + 2;
                const int sliceStrideFloats = rowStrideFloats * paddedHeight;
                const std::size_t sliceBytes =
                    static_cast<std::size_t>(sliceStrideFloats) * sizeof(float);
                const int totalSlices = 2 * binCount;
                const int halfCount = (paddedWidth / 2 + 1) * paddedHeight;
                const std::string workKey =
                    "split-r2c-work:" + std::to_string(paddedWidth) + "x" +
                    std::to_string(paddedHeight) + ":slices=" + std::to_string(totalSlices);
                cl_mem driverSpectrum = nullptr;
                if (!ensureDriverR2CSpectrum(queue, context, program, driver.get(), width, height,
                                             paddedWidth, paddedHeight, scalarSourceSpectrumCache,
                                             &driverSpectrum, error)) {
                    ok = false;
                    break;
                }
                std::string combinedSignature;
                for (int i = 0; i < binCount; ++i) {
                    const LensDiffPsfBin& bin = zone.bins[static_cast<std::size_t>(i)];
                    combinedSignature += kernelSpectrumCacheKey(bin.core, paddedWidth, paddedHeight);
                    combinedSignature += '|';
                    combinedSignature += kernelSpectrumCacheKey(bin.structure, paddedWidth, paddedHeight);
                    combinedSignature += '|';
                }
                bool kernelStackFresh = false;
                const int slot = splitFusedZoneSlots > 0
                    ? (zoneIndex % splitFusedZoneSlots)
                    : zoneIndex;
                const std::string kernelStackKey =
                    "r2c-split-kernel-stack:" + std::to_string(paddedWidth) + "x" +
                    std::to_string(paddedHeight) + ":slices=" + std::to_string(totalSlices) +
                    ":slot=" + std::to_string(slot);
                const std::string slotContentKey = openClScratchKey(context, queue, kernelStackKey);
                const std::string contentSignature =
                    std::to_string(paddedWidth) + "x" + std::to_string(paddedHeight) + ":" +
                    std::to_string(totalSlices) + ":" +
                    std::to_string(std::hash<std::string>{}(combinedSignature));
                cl_mem kernelStack = getOpenClScratchMem(
                    context, queue, kernelStackKey,
                    sliceBytes * static_cast<std::size_t>(totalSlices),
                    &kernelStackFresh, error);
                if (kernelStack == nullptr) {
                    ok = false;
                    break;
                }
                bool kernelStackCurrent = false;
                if (!kernelStackFresh) {
                    std::lock_guard<std::mutex> lock(gOpenClSplitSlotContentMutex);
                    const auto found = gOpenClSplitSlotContent.find(slotContentKey);
                    kernelStackCurrent =
                        found != gOpenClSplitSlotContent.end() &&
                        found->second == contentSignature;
                }
                if (!kernelStackCurrent) {
                    std::vector<const LensDiffKernel*> sliceKernels(
                        static_cast<std::size_t>(totalSlices), nullptr);
                    for (int i = 0; i < binCount; ++i) {
                        const LensDiffPsfBin& bin = zone.bins[static_cast<std::size_t>(i)];
                        sliceKernels[static_cast<std::size_t>(i)] = &bin.core;
                        sliceKernels[static_cast<std::size_t>(binCount + i)] = &bin.structure;
                    }
                    if (!buildKernelSpectrumStackR2C(queue, context, program, sliceKernels,
                                                     paddedWidth, paddedHeight, kernelStack,
                                                     rowStrideFloats, sliceStrideFloats, error)) {
                        ok = false;
                        break;
                    }
                    std::lock_guard<std::mutex> lock(gOpenClSplitSlotContentMutex);
                    if (gOpenClSplitSlotContent.size() > 256U) {
                        gOpenClSplitSlotContent.clear();
                    }
                    gOpenClSplitSlotContent[slotContentKey] = contentSignature;
                }
                // Allocate/touch the work buffer last so it is the newest
                // LRU entry before multiply/inverse/map consume it.
                cl_mem workStack = getOpenClScratchMem(
                    context, queue, workKey,
                    sliceBytes * static_cast<std::size_t>(totalSlices), nullptr, error);
                if (workStack == nullptr) {
                    ok = false;
                    break;
                }
                if (!multiplySpectralStack(queue, program, driverSpectrum, kernelStack,
                                           halfCount, totalSlices, workStack, 0, 0, error) ||
                    !encodeOpenClVkfftR2CStack(queue, workStack, paddedWidth, paddedHeight,
                                               totalSlices,
                                               static_cast<std::size_t>(sliceStrideFloats),
                                               true, error)) {
                    ok = false;
                    break;
                }
                (void)getOpenClScratchMem(context, queue, workKey,
                                          sliceBytes * static_cast<std::size_t>(totalSlices),
                                          nullptr, error);
                const LensDiffSpectrumConfig zoneConfig =
                    BuildLensDiffSpectrumConfig(zone.resolvedParams, zone.bins);
                if (!runMapSpectralR2CSplitAccumulate(
                        queue, context, program, workStack, 0,
                        effect.get(), coreEffect.get(), structureEffect.get(),
                        zoneConfig, zone.resolvedParams, width, height,
                        paddedWidth, paddedHeight, binCount, zone.zoneX, zone.zoneY, error)) {
                    ok = false;
                    break;
                }
                ++zoneIndex;
            }
            if (!ok) {
                return false;
            }
            splitFusedDone = true;
        }

        // Batched spectral field path: multiply every zone into one shared
        // work buffer, run a single batched inverse over all zone x bin
        // slices, then map + accumulate per zone. Mirrors the CUDA
        // batchDepth=9 design; falls back to the per-zone loop when the
        // zones do not share geometry (or split/core debug outputs are
        // requested).
        const bool batchedCandidate =
            !splitFusedDone &&
            (batchedEnv == nullptr || std::strcmp(batchedEnv, "0") != 0) &&
            !needCore && !needStructure &&
            (params.spectralMode == LensDiffSpectralMode::Spectral5 ||
             params.spectralMode == LensDiffSpectralMode::Spectral9) &&
            r2cRequested;
        bool batchedDone = false;
        if (batchedCandidate) {
            int batchPw = -1;
            int batchPh = -1;
            int batchBins = -1;
            bool uniform = true;
            for (const auto& zone : cache.fieldZones) {
                int pw = 0;
                int ph = 0;
                int bc = 0;
                lensDiffSpectralPaddedDims(zone.bins, true, true, width, height, &pw, &ph, &bc);
                if (batchPw < 0) {
                    batchPw = pw;
                    batchPh = ph;
                    batchBins = bc;
                } else if (pw != batchPw || ph != batchPh || bc != batchBins) {
                    uniform = false;
                    break;
                }
            }
            if (uniform && batchPw > 0) {
                const int probeSlices = static_cast<int>(cache.fieldZones.size()) * batchBins;
                const std::size_t probeSliceBytes =
                    static_cast<std::size_t>((batchPw + 2) * batchPh) * sizeof(float);
                // One kernel stack for all zones + one reuseable per-zone
                // work stack + the cached driver spectrum.
                const std::size_t requiredScratch =
                    probeSliceBytes *
                    (static_cast<std::size_t>(probeSlices + batchBins) + 1U);
                if (requiredScratch > openClScratchBudgetBytes(device)) {
                    // Fall back to the per-zone path rather than thrashing
                    // or evicting in-flight scratch handles under a tiny cap.
                    uniform = false;
                }
            }
            if (uniform && batchPw > 0) {
                const int totalSlices = static_cast<int>(cache.fieldZones.size()) * batchBins;
                const int sliceStrideFloats = (batchPw + 2) * batchPh;
                const std::size_t sliceBytes = static_cast<std::size_t>(sliceStrideFloats) * sizeof(float);
                const std::string zoneWorkKey =
                    "field-zone-work-seq:" + std::to_string(batchPw) + "x" + std::to_string(batchPh) +
                    ":slices=" + std::to_string(batchBins);
                cl_mem zoneWork = getOpenClScratchMem(context, queue, zoneWorkKey,
                                                      sliceBytes * static_cast<std::size_t>(batchBins),
                                                      nullptr, error);
                if (zoneWork == nullptr) return false;
                const int batchHalfCount = (batchPw / 2 + 1) * batchPh;
                cl_mem driverSpectrum = nullptr;
                if (!ensureDriverR2CSpectrum(queue, context, program, driver.get(), width, height,
                                             batchPw, batchPh, scalarSourceSpectrumCache,
                                             &driverSpectrum, error)) {
                    return false;
                }
                // One contiguous kernel stack for all zones: mirrors CUDA's
                // sliceCount stack so the multiply is a single launch over
                // every zone x bin instead of one launch per zone.
                std::string combinedStackSignature;
                for (const auto& zone : cache.fieldZones) {
                    for (int i = 0; i < batchBins; ++i) {
                        const auto& bin = zone.bins[static_cast<std::size_t>(i)];
                        combinedStackSignature += kernelSpectrumCacheKey(bin.full, batchPw, batchPh);
                        combinedStackSignature += '|';
                    }
                }
                bool combinedStackFresh = false;
                const std::string kernelStackBaseKey =
                    "r2c-kernel-stack:" + std::to_string(batchPw) + "x" +
                    std::to_string(batchPh) + ":slices=" + std::to_string(totalSlices) +
                    (openClPerBinKernelFftForced() ? ":perbin" : ":batched");
                const std::string kernelStackContentKey =
                    openClScratchKey(context, queue, kernelStackBaseKey);
                const std::string combinedStackContent =
                    std::to_string(std::hash<std::string>{}(combinedStackSignature));
                cl_mem kernelStackAll = getOpenClScratchMem(
                    context, queue, kernelStackBaseKey,
                    sliceBytes * static_cast<std::size_t>(totalSlices), &combinedStackFresh, error);
                if (kernelStackAll == nullptr) return false;
                bool combinedStackCurrent = false;
                if (!combinedStackFresh) {
                    std::lock_guard<std::mutex> lock(gOpenClSplitSlotContentMutex);
                    const auto found = gOpenClSplitSlotContent.find(kernelStackContentKey);
                    combinedStackCurrent =
                        found != gOpenClSplitSlotContent.end() &&
                        found->second == combinedStackContent;
                }
                if (!combinedStackCurrent) {
                    if (!openClPerBinKernelFftForced()) {
                        std::vector<const LensDiffKernel*> sliceKernels(
                            static_cast<std::size_t>(totalSlices), nullptr);
                        int sliceIndex = 0;
                        for (const auto& zone : cache.fieldZones) {
                            for (int i = 0; i < batchBins; ++i) {
                                sliceKernels[static_cast<std::size_t>(sliceIndex++)] =
                                    &zone.bins[static_cast<std::size_t>(i)].full;
                            }
                        }
                        if (!buildKernelSpectrumStackR2C(queue, context, program, sliceKernels,
                                                         batchPw, batchPh, kernelStackAll,
                                                         batchPw + 2, sliceStrideFloats, error)) {
                            return false;
                        }
                    } else {
                        int sliceIndex = 0;
                        for (const auto& zone : cache.fieldZones) {
                            for (int i = 0; i < batchBins; ++i) {
                                const auto& bin = zone.bins[static_cast<std::size_t>(i)];
                                cl_mem kernelSpectrum = nullptr;
                                if (!getKernelSpectrum(queue, context, program, kernelSpectrumCache,
                                                       bin.full, batchPw, batchPh, true,
                                                       &kernelSpectrum, error)) {
                                    return false;
                                }
                                if (!checkCl(clEnqueueCopyBuffer(queue, kernelSpectrum, kernelStackAll, 0,
                                                                 sliceBytes * static_cast<std::size_t>(sliceIndex),
                                                                 sliceBytes, 0, nullptr, nullptr),
                                             "opencl-r2c-copy-kernel-spectrum", error)) {
                                    return false;
                                }
                                ++sliceIndex;
                            }
                        }
                    }
                    if (kernelStackAll != nullptr) {
                        std::lock_guard<std::mutex> lock(gOpenClSplitSlotContentMutex);
                        if (gOpenClSplitSlotContent.size() > 256U) {
                            gOpenClSplitSlotContent.clear();
                        }
                        gOpenClSplitSlotContent[kernelStackContentKey] = combinedStackContent;
                    }
                }
                const char* profileBatchEnv = std::getenv("LENSDIFF_OPENCL_PROFILE_BATCH");
                const bool profileBatch = profileBatchEnv != nullptr && std::strcmp(profileBatchEnv, "2") == 0;
                auto batchNow = [] { return std::chrono::steady_clock::now(); };
                auto batchMs = [](std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) {
                    return std::chrono::duration_cast<std::chrono::duration<double, std::milli>>(b - a).count();
                };
                auto tBatch0 = batchNow();
                // Reuse one per-zone work stack instead of a 9-zone-wide
                // work stack: keeps all cached kernel spectra resident while
                // cutting transient scratch by (zones - 1) * batchBins
                // slices (about 2 GiB at 4K spectral5). Queue order preserves
                // the zone accumulation order exactly. A single leased VkFFT
                // plan serves every zone's inverse so the zone loop does not
                // churn plan entries or completion callbacks.
                const bool sequentialPerSlice =
                    openClVkfftR2CPerSliceEnabled(batchPw, batchPh);
                const int leaseImageCount = sequentialPerSlice ? 1 : batchBins;
                LensDiffOpenCLVkFFTLease* fftLease = lensDiffOpenCLVkFFTAcquireLease(
                    queue, batchPw, batchPh, leaseImageCount, true, error);
                if (fftLease == nullptr) {
                    return false;
                }
                bool ok = true;
                int zoneIndex = 0;
                for (const auto& zone : cache.fieldZones) {
                    const int kernelSliceOffset = zoneIndex * batchBins;
                    if (!multiplySpectralStack(queue, program, driverSpectrum, kernelStackAll,
                                               batchHalfCount, batchBins, zoneWork, 0,
                                               kernelSliceOffset, error)) {
                        ok = false;
                        break;
                    }
                    // Touch so the LRU does not evict the zone work before
                    // the inverse reads it.
                    (void)getOpenClScratchMem(context, queue, zoneWorkKey,
                                              sliceBytes * static_cast<std::size_t>(batchBins),
                                              nullptr, error);
                    if (!lensDiffOpenCLVkFFTEncodeLease(
                            fftLease,
                            queue,
                            zoneWork,
                            batchBins,
                            static_cast<std::size_t>(sliceStrideFloats) * sizeof(float),
                            true,
                            sequentialPerSlice,
                            error)) {
                        ok = false;
                        break;
                    }
                    const LensDiffSpectrumConfig zoneConfig =
                        BuildLensDiffSpectrumConfig(zone.resolvedParams, zone.bins);
                    if (!runMapSpectralR2CAccumulate(queue, context, program, zoneWork, 0,
                                                    effect.get(), zoneConfig,
                                                    zone.resolvedParams, width, height, batchPw, batchPh,
                                                    batchBins, zone.zoneX, zone.zoneY, error)) {
                        ok = false;
                        break;
                    }
                    ++zoneIndex;
                }
                std::string leaseError;
                if (!lensDiffOpenCLVkFFTReleaseLease(fftLease, queue, &leaseError)) {
                    if (error != nullptr && error->empty()) {
                        *error = leaseError;
                    }
                    ok = false;
                }
                auto tBatch1 = batchNow();
                if (profileBatch) {
                    clFinish(queue);
                    std::fprintf(stderr, "[batch-profile] sequential field=%.2f sync=%.2f\n",
                                 batchMs(tBatch0, tBatch1), batchMs(tBatch1, batchNow()));
                }
                if (!ok) return false;
                batchedDone = true;
            }
        }
        if (!batchedDone && !splitFusedDone) {
            BorrowedMem zoneEffect = getOpenClMainBuffer(context, queue, "zone-effect",
                                                         CL_MEM_READ_WRITE, workingRgbaBytes, error);
            if (!zoneEffect.get()) return false;
            for (const auto& zone : cache.fieldZones) {
                if (!renderBins(queue, context, program, redistributed.get(), driver.get(), zone.bins, zone.resolvedParams,
                                needCore ? zoneCore.get() : nullptr,
                                needStructure ? zoneStructure.get() : nullptr,
                                zoneEffect.get(), width, height,
                                rgbSourceSpectrumCache, scalarSourceSpectrumCache, kernelSpectrumCache, error) ||
                    (needCoreOutput && !runAccumulate(queue, program, zoneCore.get(), coreEffect.get(), width, height, zone.zoneX, zone.zoneY, error)) ||
                    (needStructureOutput && !runAccumulate(queue, program, zoneStructure.get(), structureEffect.get(), width, height, zone.zoneX, zone.zoneY, error)) ||
                    !runAccumulate(queue, program, zoneEffect.get(), effect.get(), width, height, zone.zoneX, zone.zoneY, error)) {
                    return false;
                }
            }
        }
    }

    const double frameFieldMs = frameMs();
    if (params.energyMode == LensDiffEnergyMode::Preserve) {
        float inputEnergy = 0.0f;
        float effectEnergy = 0.0f;
        if (!reduceLuma(queue, context, program, redistributed.get(), workingCount, &inputEnergy, error) ||
            !reduceLuma(queue, context, program, effect.get(), workingCount, &effectEnergy, error)) {
            return false;
        }
        if (effectEnergy > 1.0e-6f) {
            if (!runScaleRgba(queue, program, effect.get(), workingCount, inputEnergy / effectEnergy, error)) {
                return false;
            }
        }
    }

    const double frameEnergyMs = frameMs();
    if (scatterActive) {
        if (useSpatialScatter) {
            const std::vector<float> kernel1d = buildGaussian1D(static_cast<float>(scatterRadiusPx));
            const int kernelRadius = static_cast<int>((kernel1d.size() - 1U) / 2U);
            cl_mem scatterTmp = getOpenClScratchMem(
                context, queue, "main:scatter-tmp:" + std::to_string(workingCount),
                static_cast<std::size_t>(workingCount) * 4U * sizeof(float), nullptr, error);
            UniqueMem kernel1dBuffer = makeBuffer(context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                                                  kernel1d.size() * sizeof(float),
                                                  const_cast<float*>(kernel1d.data()), "scatter-kernel-1d", error);
            UniqueKernel horizontal = makeKernel(program, "lensDiffScatterHorizontal", error);
            const bool useVertical16 = kernelRadius <= 192;
            UniqueKernel vertical = makeKernel(program,
                                               useVertical16 ? "lensDiffScatterVertical16" : "lensDiffScatterVertical",
                                               error);
            if (scatterTmp == nullptr || !kernel1dBuffer || !horizontal || !vertical) {
                return false;
            }
            cl_uint arg = 0;
            if (!setKernelArg(horizontal.get(), arg++, effect.get(), "opencl-scatter-h-arg-src", error) ||
                !setKernelArg(horizontal.get(), arg++, scatterTmp, "opencl-scatter-h-arg-dst", error) ||
                !setKernelArg(horizontal.get(), arg++, kernel1dBuffer.get(), "opencl-scatter-h-arg-kernel", error) ||
                !setKernelArg(horizontal.get(), arg++, width, "opencl-scatter-h-arg-width", error) ||
                !setKernelArg(horizontal.get(), arg++, height, "opencl-scatter-h-arg-height", error) ||
                !setKernelArg(horizontal.get(), arg++, kernelRadius, "opencl-scatter-h-arg-radius", error) ||
                !enqueue2DWithLocal(queue, horizontal.get(),
                                    static_cast<std::size_t>((width + 511) / 512) * 128U,
                                    static_cast<std::size_t>(height), 128, 1,
                                    "opencl-scatter-horizontal", error)) {
                return false;
            }
            cl_mem verticalDst = scatterDebug ? scatterPreview.get() : effect.get();
            const int useBase = scatterDebug ? 0 : 1;
            const float blendGain = static_cast<float>(std::max(0.0, params.scatterAmount));
            arg = 0;
            if (!setKernelArg(vertical.get(), arg++, scatterTmp, "opencl-scatter-v-arg-src", error) ||
                !setKernelArg(vertical.get(), arg++, verticalDst, "opencl-scatter-v-arg-dst", error) ||
                !setKernelArg(vertical.get(), arg++, verticalDst, "opencl-scatter-v-arg-base", error) ||
                !setKernelArg(vertical.get(), arg++, kernel1dBuffer.get(), "opencl-scatter-v-arg-kernel", error) ||
                !setKernelArg(vertical.get(), arg++, width, "opencl-scatter-v-arg-width", error) ||
                !setKernelArg(vertical.get(), arg++, height, "opencl-scatter-v-arg-height", error) ||
                !setKernelArg(vertical.get(), arg++, kernelRadius, "opencl-scatter-v-arg-radius", error) ||
                !setKernelArg(vertical.get(), arg++, useBase, "opencl-scatter-v-arg-usebase", error) ||
                !setKernelArg(vertical.get(), arg++, blendGain, "opencl-scatter-v-arg-blend", error) ||
                (useVertical16
                     ? !enqueue2DWithLocal(queue, vertical.get(),
                                           static_cast<std::size_t>((width + 15) / 16) * 16U,
                                           static_cast<std::size_t>((height + 31) / 32) * 32U,
                                           16, 8, "opencl-scatter-vertical16", error)
                     : !enqueue2DWithLocal(queue, vertical.get(),
                                           static_cast<std::size_t>((width + 7) / 8) * 8U,
                                           static_cast<std::size_t>((height + 15) / 16) * 16U,
                                           8, 8, "opencl-scatter-vertical", error))) {
                return false;
            }
        } else {
            const std::vector<float> gaussian = buildGaussianKernel(static_cast<float>(scatterRadiusPx));
            LensDiffKernel kernel {};
            kernel.size = static_cast<int>(std::sqrt(static_cast<double>(gaussian.size())));
            kernel.values = gaussian;
            const int paddedWidth = nextFastFourierSize(width + kernel.size - 1);
            const int paddedHeight = nextFastFourierSize(height + kernel.size - 1);
            cl_mem sourceSpectrum = nullptr;
            cl_mem kernelSpectrum = nullptr;
            if (!getRgbaSourceSpectrum(queue, context, program, rgbSourceSpectrumCache, effect.get(),
                                       width, height, paddedWidth, paddedHeight, &sourceSpectrum, error) ||
                !getKernelSpectrum(queue, context, program, kernelSpectrumCache, kernel,
                                   paddedWidth, paddedHeight, false, &kernelSpectrum, error) ||
                !runConvolveRgbaFromSpectra(queue, context, program, sourceSpectrum, kernelSpectrum, effect.get(),
                                            scatterPreview.get(), width, height, paddedWidth, paddedHeight, 0.0f, error) ||
                !runAddImages(queue, program, effect.get(), scatterPreview.get(), effect.get(), workingCount, 1.0f,
                              static_cast<float>(std::max(0.0, params.scatterAmount)), error)) {
                return false;
            }
        }
    } else if (needScatterPreview && !runClear(queue, program, scatterPreview.get(), workingCount, error)) {
        return false;
    }

    if (creativeFringeActive || (!resolutionAwareActive && debug == kLensDiffDebugCreativeFringe)) {
        BorrowedMem fringed = getOpenClMainBuffer(context, queue, "fringed-effect",
                                                  CL_MEM_READ_WRITE, workingRgbaBytes, error);
        if (!fringed) return false;
        if (!runCreativeFringe(queue, program, effect.get(), fringed.get(), creativePreview.get(),
                               width, height, creativeFringePx, error)) {
            return false;
        }
        if (creativeFringeActive) {
            std::swap(effect, fringed);
        }
    }

    const double frameScatterMs = frameMs();
    if (!runComposite(queue, program, linearNative.get(), redistributed.get(), effect.get(), finalImage.get(),
                      nativeWidth, nativeHeight, width, height, params, error)) {
        return false;
    }

    cl_mem output = finalImage.get();
    UniqueMem debugUpload;
    UniqueMem debugDynamic;
    bool encodeFinal = true;
    bool preserveSourceAlpha = true;
    if (debug != kLensDiffDebugFinal) {
        encodeFinal = false;
        preserveSourceAlpha = false;
        if (debug == kLensDiffDebugSelection) {
            debugDynamic = makeRgbaBuffer(context, static_cast<std::size_t>(nativeCount), "debug-selection", error);
            if (!debugDynamic) return false;
            if (resolutionAwareActive) {
                // Selection is a working-size scalar; debug it at working resolution only when dimensions match.
                // Static fallback is clearer than writing mismatched coordinates.
                const std::vector<float>& staticDebug =
                    GetLensDiffStaticDebugRgbaCached(params, &cache, nativeWidth, nativeHeight);
                debugUpload = makeBuffer(context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                                         staticDebug.size() * sizeof(float),
                                         const_cast<float*>(staticDebug.data()), "debug-static", error);
                if (!debugUpload) return false;
                output = debugUpload.get();
            } else {
                if (!runGrayToRgba(queue, program, mask.get(), debugDynamic.get(), nativeWidth, nativeHeight, error)) {
                    return false;
                }
                output = debugDynamic.get();
            }
        } else if (!resolutionAwareActive && debug == kLensDiffDebugCore) {
            output = coreEffect.get();
        } else if (!resolutionAwareActive && debug == kLensDiffDebugStructure) {
            output = structureEffect.get();
        } else if (!resolutionAwareActive && debug == kLensDiffDebugEffect) {
            output = effect.get();
        } else if (!resolutionAwareActive && debug == kLensDiffDebugCreativeFringe) {
            output = creativePreview.get();
        } else if (!resolutionAwareActive && debug == kLensDiffDebugScatter) {
            output = scatterPreview.get();
        } else {
            const std::vector<float>& staticDebug =
                GetLensDiffStaticDebugRgbaCached(params, &cache, nativeWidth, nativeHeight);
            if (staticDebug.empty()) {
                return setError(error, "opencl-static-debug-empty");
            }
            debugUpload = makeBuffer(context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                                     staticDebug.size() * sizeof(float),
                                     const_cast<float*>(staticDebug.data()), "debug-static", error);
            if (!debugUpload) return false;
            output = debugUpload.get();
        }
    }

    if (!packOutput(queue, context, program, request, params, output, linearNative.get(), imageMode,
                    encodeFinal, preserveSourceAlpha, nativeWidth, nativeHeight, error)) {
        return false;
    }

    if (!checkCl(clFinish(queue), "opencl-finish", error)) {
        return false;
    }
    if (profileFrame) {
        const double total = frameMs();
        std::fprintf(stderr,
                     "[frame-profile] prep=%.2f field=%.2f energy=%.2f scatter=%.2f composite+pack=%.2f total=%.2f\n",
                     framePrepMs, frameFieldMs - framePrepMs, frameEnergyMs - frameFieldMs,
                     frameScatterMs - frameEnergyMs, total - frameScatterMs, total);
    }
    return true;
}

void RequestLensDiffOpenCLCacheTrim() {
    gOpenClCacheTrimRequested.store(true, std::memory_order_release);
}
