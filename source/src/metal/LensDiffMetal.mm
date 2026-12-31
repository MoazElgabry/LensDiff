#include "LensDiffMetal.h"
#include "LensDiffMetalVkFFT.h"

#if defined(__APPLE__)

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <dlfcn.h>

#include "../core/LensDiffApertureImage.h"
#include "../core/LensDiffCpuReference.h"
#include "../core/LensDiffDiagnostics.h"
#include "../core/LensDiffPhase.h"
#include "../core/LensDiffSpectrum.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstring>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <unordered_map>
#include <vector>

namespace {

using Complex = std::complex<float>;

constexpr float kPi = 3.14159265358979323846f;
constexpr float kMinimumSelectedCoreFloor = 0.2f;

struct PaddedFftDims {
    int paddedWidth = 0;
    int paddedHeight = 0;
    std::size_t paddedCount() const {
        return static_cast<std::size_t>(paddedWidth) * static_cast<std::size_t>(paddedHeight);
    }
    std::string key() const {
        return std::to_string(paddedWidth) + "x" + std::to_string(paddedHeight);
    }
};

std::uint64_t hashKernelValues(const LensDiffKernel& kernel) {
    // Sample across the whole array (up to 16K values): hashing every
    // value of a 2049x2049 Fogy kernel on every frame cost noticeable
    // host time, while head/tail-only sampling collides because tapered
    // borders are zero.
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

struct MetalCacheBudgetSetting {
    std::size_t bytes = 0;
    bool explicitValue = false;
};

MetalCacheBudgetSetting parseMetalCacheBudgetSetting(const char* envName, std::size_t defaultBytes) {
    if (const char* env = std::getenv(envName); env != nullptr && *env != '\0') {
        const long long parsed = std::atoll(env);
        if (parsed > 0) {
            return {static_cast<std::size_t>(parsed) * 1024ull * 1024ull, true};
        }
    }
    return {defaultBytes, false};
}

// Keep persistent Metal caches within one third of the device's
// recommended working set when no explicit override is requested, matching
// the CUDA/OpenCL constrained-memory behavior.
std::size_t metalAutoCapCacheBudget(id<MTLDevice> device,
                                    const MetalCacheBudgetSetting& setting,
                                    std::size_t floorBytes) {
    if (setting.explicitValue || device == nil) {
        return setting.bytes;
    }
    const std::size_t recommendedBytes =
        static_cast<std::size_t>([device recommendedMaxWorkingSetSize]);
    if (recommendedBytes == 0) {
        return setting.bytes;
    }
    const std::size_t cap = std::max(floorBytes, recommendedBytes / 3U);
    return std::min(setting.bytes, cap);
}

struct PersistentMetalKernelSpectrum {
    id<MTLBuffer> spectrum = nil;
    std::size_t bytes = 0;
    std::uint64_t stamp = 0;
};

std::atomic<bool> gMetalCacheTrimRequested {false};
std::mutex gPersistentMetalKernelSpectrumMutex;
std::unordered_map<std::string, std::shared_ptr<PersistentMetalKernelSpectrum>> gPersistentMetalKernelSpectra;
std::size_t gPersistentMetalKernelSpectrumBytes = 0;
std::uint64_t gPersistentMetalKernelSpectrumStamp = 0;
constexpr std::size_t kPersistentMetalKernelSpectrumBudgetBytes = 2ull * 1024ull * 1024ull * 1024ull;

std::size_t persistentMetalKernelSpectrumBudgetBytes(id<MTLDevice> device) {
    static const MetalCacheBudgetSetting setting = parseMetalCacheBudgetSetting(
        "LENSDIFF_METAL_KERNEL_SPECTRUM_CACHE_MB",
        kPersistentMetalKernelSpectrumBudgetBytes);
    return metalAutoCapCacheBudget(device, setting, 512ull * 1024ull * 1024ull);
}

std::string metalKernelSpectrumCacheKey(const LensDiffKernel& kernel, const PaddedFftDims& dims) {
    return dims.key() + ":" + std::to_string(kernel.size) + ":" +
           std::to_string(hashKernelValues(kernel));
}

std::string persistentMetalKernelSpectrumCacheKey(id<MTLDevice> device,
                                                  const LensDiffKernel& kernel,
                                                  const PaddedFftDims& dims) {
    return std::to_string(reinterpret_cast<std::uintptr_t>(device)) + ":" +
           metalKernelSpectrumCacheKey(kernel, dims);
}

// Persistent source spectra across frames, keyed by padded dims + kind.
// A hit requires the same source buffer pointer and a matching
// sampled-content fingerprint, so a host-reused buffer holding a new
// frame recomputes instead of going stale. Shared-storage buffers are
// CPU-readable, so the fingerprint samples contents directly.
struct PersistentMetalSourceSpectrum {
    id<MTLBuffer> spectrum = nil;
    std::uintptr_t sourcePtr = 0;
    std::uint64_t fingerprint = 0;
    std::size_t bytes = 0;
    std::uint64_t stamp = 0;
};
std::mutex gPersistentMetalSourceSpectrumMutex;
std::unordered_map<std::string, PersistentMetalSourceSpectrum> gPersistentMetalSourceSpectra;
std::size_t gPersistentMetalSourceSpectrumBytes = 0;
std::uint64_t gPersistentMetalSourceSpectrumStamp = 0;
constexpr std::size_t kPersistentMetalSourceSpectrumBudgetBytes =
    1536ull * 1024ull * 1024ull;
std::mutex gPersistentMetalR2CKernelSpectrumMutex;
std::unordered_map<std::string, std::shared_ptr<PersistentMetalKernelSpectrum>> gPersistentMetalR2CKernelSpectra;
std::unordered_map<std::string, std::uint64_t> gPersistentMetalR2CKernelSpectrumStamps;
std::size_t gPersistentMetalR2CKernelSpectrumBytes = 0;
std::uint64_t gPersistentMetalR2CKernelSpectrumStamp = 0;
// Keep a full 9-zone x 5-bin field render resident at 4K (~2.25 GiB of
// half-width spectra); a smaller cap thrashes the LRU and rebuilds every
// kernel FFT each frame. Still bounded to avoid growth across parameter
// sweeps.
constexpr std::size_t kPersistentMetalR2CKernelSpectrumBudgetBytes =
    3072ull * 1024ull * 1024ull;

std::size_t persistentMetalSourceSpectrumBudgetBytes(id<MTLDevice> device) {
    static const MetalCacheBudgetSetting setting = parseMetalCacheBudgetSetting(
        "LENSDIFF_METAL_SOURCE_SPECTRUM_CACHE_MB",
        kPersistentMetalSourceSpectrumBudgetBytes);
    return metalAutoCapCacheBudget(device, setting, 512ull * 1024ull * 1024ull);
}

std::size_t persistentMetalR2CKernelSpectrumBudgetBytes(id<MTLDevice> device) {
    static const MetalCacheBudgetSetting setting = parseMetalCacheBudgetSetting(
        "LENSDIFF_METAL_R2C_KERNEL_SPECTRUM_CACHE_MB",
        kPersistentMetalR2CKernelSpectrumBudgetBytes);
    return metalAutoCapCacheBudget(device, setting, 512ull * 1024ull * 1024ull);
}

std::uint64_t fingerprintRgbaBuffer(id<MTLBuffer> buffer, int width, int height) {
    if (buffer == nil || width <= 0 || height <= 0 || buffer.contents == nullptr) {
        return 0;
    }
    // MTLBuffer contents are RGBA float4; read them as scalar floats so this
    // host helper does not depend on Metal shader-language vector typedefs.
    const float* pixels = static_cast<const float*>(buffer.contents);
    std::uint64_t hash = 1469598103934665603ull;
    const std::size_t pixelCount =
        static_cast<std::size_t>(width) * static_cast<std::size_t>(height);
    for (std::size_t index = 0; index < pixelCount; ++index) {
        for (int channel = 0; channel < 3; ++channel) {
            std::uint32_t bits = 0;
            const float value = pixels[index * 4U + static_cast<std::size_t>(channel)];
            std::memcpy(&bits, &value, sizeof(bits));
            hash ^= static_cast<std::uint64_t>(bits);
            hash *= 1099511628211ULL;
        }
    }
    return hash;
}

std::uint64_t fingerprintScalarBuffer(id<MTLBuffer> buffer, int width, int height) {
    if (buffer == nil || width <= 0 || height <= 0) {
        return 0;
    }
    const float* values = static_cast<const float*>(buffer.contents);
    std::uint64_t hash = 1469598103934665603ull;
    const std::size_t valueCount =
        static_cast<std::size_t>(width) * static_cast<std::size_t>(height);
    for (std::size_t index = 0; index < valueCount; ++index) {
        std::uint32_t bits = 0;
        std::memcpy(&bits, &values[index], sizeof(bits));
        hash ^= static_cast<std::uint64_t>(bits);
        hash *= 1099511628211ull;
    }
    return hash;
}

bool loadPersistentMetalSourceSpectrum(id<MTLDevice> device,
                                       const std::string& key,
                                       id<MTLBuffer> source,
                                       std::uint64_t fingerprint,
                                       id<MTLBuffer>* outSpectrum) {
    if (device == nil || outSpectrum == nullptr || fingerprint == 0 ||
        source == nil) {
        return false;
    }
    std::lock_guard<std::mutex> lock(gPersistentMetalSourceSpectrumMutex);
    auto persistent = gPersistentMetalSourceSpectra.find(key);
    if (persistent == gPersistentMetalSourceSpectra.end() ||
        persistent->second.spectrum == nil ||
        persistent->second.sourcePtr != reinterpret_cast<std::uintptr_t>(source) ||
        persistent->second.fingerprint != fingerprint) {
        return false;
    }
    persistent->second.stamp = ++gPersistentMetalSourceSpectrumStamp;
    *outSpectrum = persistent->second.spectrum;
    return true;
}

void storePersistentMetalSourceSpectrum(id<MTLDevice> device,
                                        const std::string& key,
                                        id<MTLBuffer> source,
                                        id<MTLBuffer> spectrum,
                                        std::uint64_t fingerprint) {
    if (device == nil || spectrum == nil) {
        return;
    }
    const std::size_t bytes = static_cast<std::size_t>([spectrum length]);
    if (bytes == 0) {
        return;
    }
    const std::size_t budget = persistentMetalSourceSpectrumBudgetBytes(device);
    std::lock_guard<std::mutex> lock(gPersistentMetalSourceSpectrumMutex);
    auto existing = gPersistentMetalSourceSpectra.find(key);
    if (existing != gPersistentMetalSourceSpectra.end()) {
        gPersistentMetalSourceSpectrumBytes -= existing->second.bytes;
        gPersistentMetalSourceSpectra.erase(existing);
    }
    while (!gPersistentMetalSourceSpectra.empty() &&
           gPersistentMetalSourceSpectrumBytes + bytes > budget) {
        auto oldest = gPersistentMetalSourceSpectra.end();
        for (auto it = gPersistentMetalSourceSpectra.begin();
             it != gPersistentMetalSourceSpectra.end(); ++it) {
            if (oldest == gPersistentMetalSourceSpectra.end() ||
                it->second.stamp < oldest->second.stamp) {
                oldest = it;
            }
        }
        if (oldest == gPersistentMetalSourceSpectra.end()) {
            break;
        }
        gPersistentMetalSourceSpectrumBytes -= oldest->second.bytes;
        gPersistentMetalSourceSpectra.erase(oldest);
    }
    if (gPersistentMetalSourceSpectrumBytes + bytes > budget) {
        // Do not retain a single spectrum larger than the budget; the
        // caller's render-local strong reference keeps it alive for the
        // current frame.
        return;
    }
    PersistentMetalSourceSpectrum entry {};
    entry.spectrum = spectrum;
    entry.sourcePtr = reinterpret_cast<std::uintptr_t>(source);
    entry.fingerprint = fingerprint;
    entry.bytes = bytes;
    entry.stamp = ++gPersistentMetalSourceSpectrumStamp;
    gPersistentMetalSourceSpectrumBytes += bytes;
    gPersistentMetalSourceSpectra.emplace(key, entry);
}

void trimPersistentMetalCaches() {
    {
        std::lock_guard<std::mutex> lock(gPersistentMetalKernelSpectrumMutex);
        gPersistentMetalKernelSpectra.clear();
        gPersistentMetalKernelSpectrumBytes = 0;
    }
    {
        std::lock_guard<std::mutex> lock(gPersistentMetalR2CKernelSpectrumMutex);
        gPersistentMetalR2CKernelSpectra.clear();
        gPersistentMetalR2CKernelSpectrumStamps.clear();
        gPersistentMetalR2CKernelSpectrumBytes = 0;
    }
    {
        std::lock_guard<std::mutex> lock(gPersistentMetalSourceSpectrumMutex);
        gPersistentMetalSourceSpectra.clear();
        gPersistentMetalSourceSpectrumBytes = 0;
    }
}

template <typename T>
T clampValue(T value, T lo, T hi) {
    return std::max(lo, std::min(value, hi));
}

float saturate(float value) {
    return clampValue(value, 0.0f, 1.0f);
}

float safeLuma(float r, float g, float b) {
    return 0.2126f * r + 0.7152f * g + 0.0722f * b;
}

float softShoulder(float value, float shoulder) {
    if (shoulder <= 0.0f) {
        return std::max(0.0f, value);
    }
    const float x = std::max(0.0f, value);
    return shoulder * (1.0f - std::exp(-x / shoulder));
}

int nextPowerOfTwo(int value) {
    int out = 1;
    while (out < value) {
        out <<= 1;
    }
    return out;
}

// Smallest 5-smooth size (>= value) with prime factors only 2, 3 and 5.
// VkFFT handles these with native radix stages (no Bluestein fallback).
// The previous square power-of-two rule wasted up to 2x per dimension:
// at 1920x1080 with a 129-tap kernel it forced 4096x4096 instead of
// 2304x1458. Padding must stay >= width + kernel - 1 for linear
// (non-circular) convolution, which this preserves per dimension.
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
// passes equals the normalized 2D kernel, so a separable blur
// reproduces the FFT scatter convolution apart from float rounding.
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

void applySupportBoundaryTaperHost(LensDiffKernel& kernel, int supportRadius) {
    if (kernel.size <= 0 || kernel.values.empty() || supportRadius <= 0) {
        return;
    }

    const float center = static_cast<float>(kernel.size - 1) * 0.5f;
    const float extent = std::max(1.0f, static_cast<float>(supportRadius));
    const float fadeWidth = std::max(6.0f, std::min(24.0f, extent * 0.04f));
    const float fadeStart = std::max(0.0f, extent - fadeWidth);

    for (int y = 0; y < kernel.size; ++y) {
        for (int x = 0; x < kernel.size; ++x) {
            const float dx = static_cast<float>(x) - center;
            const float dy = static_cast<float>(y) - center;
            const float radius = std::sqrt(dx * dx + dy * dy);
            float weight = 1.0f;
            if (radius >= extent) {
                weight = 0.0f;
            } else {
                const float t = clampValue((radius - fadeStart) / std::max(fadeWidth, 1e-6f), 0.0f, 1.0f);
                const float s = t * t * (3.0f - 2.0f * t);
                weight = std::max(0.0f, std::cos(s * (kPi * 0.5f)));
            }
            kernel.values[static_cast<std::size_t>(y) * kernel.size + x] *= weight;
        }
    }
}

void normalizeKernelHost(LensDiffKernel& kernel) {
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

int paddedAdaptiveSupportRadiusHost(int estimatedRadius, int maxRadius) {
    const int padding = std::max(6, std::min(24, static_cast<int>(std::ceil(std::max(1, estimatedRadius) * 0.05f))));
    return std::max(4, std::min(maxRadius, estimatedRadius + padding));
}

bool isPowerOfTwo(int value) {
    return value > 0 && (value & (value - 1)) == 0;
}

void radix2Fft1d(std::vector<Complex>& data, bool inverse) {
    const int count = static_cast<int>(data.size());
    if (!isPowerOfTwo(count)) {
        return;
    }

    for (int i = 1, j = 0; i < count; ++i) {
        int bit = count >> 1;
        for (; j & bit; bit >>= 1) {
            j ^= bit;
        }
        j ^= bit;
        if (i < j) {
            std::swap(data[i], data[j]);
        }
    }

    for (int len = 2; len <= count; len <<= 1) {
        const float angle = 2.0f * kPi / static_cast<float>(len) * (inverse ? 1.0f : -1.0f);
        const Complex wlen(std::cos(angle), std::sin(angle));
        for (int i = 0; i < count; i += len) {
            Complex w(1.0f, 0.0f);
            for (int j = 0; j < len / 2; ++j) {
                const Complex u = data[i + j];
                const Complex v = data[i + j + len / 2] * w;
                data[i + j] = u + v;
                data[i + j + len / 2] = u - v;
                w *= wlen;
            }
        }
    }

    if (inverse) {
        const float invCount = 1.0f / static_cast<float>(count);
        for (Complex& value : data) {
            value *= invCount;
        }
    }
}

void fft1d(std::vector<Complex>& data, bool inverse) {
    const int count = static_cast<int>(data.size());
    if (count <= 1) {
        return;
    }
    if (isPowerOfTwo(count)) {
        radix2Fft1d(data, inverse);
        return;
    }

    const int workspaceSize = nextPowerOfTwo(count * 2 - 1);
    std::vector<Complex> a(static_cast<std::size_t>(workspaceSize), Complex(0.0f, 0.0f));
    std::vector<Complex> b(static_cast<std::size_t>(workspaceSize), Complex(0.0f, 0.0f));
    const double sign = inverse ? 1.0 : -1.0;

    for (int i = 0; i < count; ++i) {
        const double index = static_cast<double>(i);
        const double phase = sign * static_cast<double>(kPi) * index * index / static_cast<double>(count);
        const Complex chirp(static_cast<float>(std::cos(phase)), static_cast<float>(std::sin(phase)));
        const Complex chirpConjugate(static_cast<float>(std::cos(-phase)), static_cast<float>(std::sin(-phase)));
        a[static_cast<std::size_t>(i)] = data[static_cast<std::size_t>(i)] * chirp;
        b[static_cast<std::size_t>(i)] = chirpConjugate;
        if (i != 0) {
            b[static_cast<std::size_t>(workspaceSize - i)] = chirpConjugate;
        }
    }

    radix2Fft1d(a, false);
    radix2Fft1d(b, false);
    for (int i = 0; i < workspaceSize; ++i) {
        a[static_cast<std::size_t>(i)] *= b[static_cast<std::size_t>(i)];
    }
    radix2Fft1d(a, true);

    const float inverseScale = inverse ? (1.0f / static_cast<float>(count)) : 1.0f;
    for (int i = 0; i < count; ++i) {
        const double index = static_cast<double>(i);
        const double phase = sign * static_cast<double>(kPi) * index * index / static_cast<double>(count);
        const Complex chirp(static_cast<float>(std::cos(phase)), static_cast<float>(std::sin(phase)));
        data[static_cast<std::size_t>(i)] = a[static_cast<std::size_t>(i)] * chirp * inverseScale;
    }
}

void fft2d(std::vector<Complex>& data, int width, int height, bool inverse) {
    for (int y = 0; y < height; ++y) {
        std::vector<Complex> row(static_cast<std::size_t>(width));
        for (int x = 0; x < width; ++x) {
            row[x] = data[static_cast<std::size_t>(y) * width + x];
        }
        fft1d(row, inverse);
        for (int x = 0; x < width; ++x) {
            data[static_cast<std::size_t>(y) * width + x] = row[x];
        }
    }

    for (int x = 0; x < width; ++x) {
        std::vector<Complex> column(static_cast<std::size_t>(height));
        for (int y = 0; y < height; ++y) {
            column[y] = data[static_cast<std::size_t>(y) * width + x];
        }
        fft1d(column, inverse);
        for (int y = 0; y < height; ++y) {
            data[static_cast<std::size_t>(y) * width + x] = column[y];
        }
    }
}

std::vector<float> fftShiftSquare(const std::vector<float>& src, int size) {
    std::vector<float> out(src.size(), 0.0f);
    const int half = size / 2;
    for (int y = 0; y < size; ++y) {
        for (int x = 0; x < size; ++x) {
            const int sx = (x + half) % size;
            const int sy = (y + half) % size;
            out[static_cast<std::size_t>(y) * size + x] = src[static_cast<std::size_t>(sy) * size + sx];
        }
    }
    return out;
}

float sampleSquareBilinear(const std::vector<float>& image, int size, float x, float y) {
    if (x < 0.0f || y < 0.0f || x > static_cast<float>(size - 1) || y > static_cast<float>(size - 1)) {
        return 0.0f;
    }

    const int x0 = static_cast<int>(std::floor(x));
    const int y0 = static_cast<int>(std::floor(y));
    const int x1 = std::min(x0 + 1, size - 1);
    const int y1 = std::min(y0 + 1, size - 1);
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

std::vector<float> computeOtfMagnitudeImage(const LensDiffKernel& kernel) {
    const int size = std::max(1, kernel.size);
    std::vector<Complex> spectrum(static_cast<std::size_t>(size) * size, Complex(0.0f, 0.0f));
    const int center = kernel.size / 2;
    for (int y = 0; y < kernel.size; ++y) {
        for (int x = 0; x < kernel.size; ++x) {
            const int px = (x - center + size) % size;
            const int py = (y - center + size) % size;
            spectrum[static_cast<std::size_t>(py) * size + px] =
                Complex(kernel.values[static_cast<std::size_t>(y) * kernel.size + x], 0.0f);
        }
    }
    fft2d(spectrum, size, size, false);

    std::vector<float> out(static_cast<std::size_t>(size) * size, 0.0f);
    for (int y = 0; y < size; ++y) {
        for (int x = 0; x < size; ++x) {
            out[static_cast<std::size_t>(y) * size + x] =
                std::abs(spectrum[static_cast<std::size_t>(y) * size + x]);
        }
    }
    return fftShiftSquare(out, size);
}

std::vector<float> makeCenteredSquareImage(const LensDiffParams& params,
                                           const LensDiffPsfBankCache& cache,
                                           int* outSquareSize) {
    switch (params.debugView) {
        case LensDiffDebugView::Pupil:
            if (outSquareSize) {
                *outSquareSize = cache.pupilDisplaySize;
            }
            return cache.pupilDisplay;
        case LensDiffDebugView::Psf:
            if (outSquareSize) {
                *outSquareSize = cache.bins.empty() ? 0 : cache.bins.front().full.size;
            }
            return cache.bins.empty() ? std::vector<float>() : cache.bins.front().full.values;
        case LensDiffDebugView::Otf:
            if (cache.bins.empty()) {
                if (outSquareSize) {
                    *outSquareSize = 0;
                }
                return {};
            }
            if (outSquareSize) {
                *outSquareSize = std::max(1, cache.bins.front().full.size);
            }
            return computeOtfMagnitudeImage(cache.bins.front().full);
        default:
            if (outSquareSize) {
                *outSquareSize = 0;
            }
            return {};
    }
}

std::vector<float> buildStaticDebugRgba(const LensDiffParams& params,
                                        const LensDiffPsfBankCache& cache,
                                        int outWidth,
                                        int outHeight) {
    LensDiffPsfBankCache* mutableCache = const_cast<LensDiffPsfBankCache*>(&cache);
    return GetLensDiffStaticDebugRgbaCached(params, mutableCache, outWidth, outHeight);
}

std::string nsErrorString(NSError* error) {
    if (!error) {
        return {};
    }
    NSString* description = error.localizedDescription ?: @"unknown metal error";
    return std::string(description.UTF8String ? description.UTF8String : "unknown metal error");
}

constexpr const char* kLensDiffMetalLibraryFilename = "LensDiff.metallib";
extern std::mutex gWorkQueueMutex;
extern id<MTLDevice> gWorkQueueDevice;
extern id<MTLCommandQueue> gWorkQueue;

std::string lensDiffBundledMetalLibraryPath() {
    if (const char* overridePath = std::getenv("LENSDIFF_METAL_LIBRARY_PATH")) {
        if (overridePath != nullptr && *overridePath != '\0') {
            return std::string(overridePath);
        }
    }
    Dl_info info {};
    if (dladdr(reinterpret_cast<const void*>(&RunLensDiffMetal), &info) == 0 || info.dli_fname == nullptr) {
        return {};
    }
    const std::filesystem::path binaryPath(info.dli_fname);
    const std::filesystem::path resourcePath = binaryPath.parent_path().parent_path() / "Resources" / kLensDiffMetalLibraryFilename;
    if (!std::filesystem::exists(resourcePath)) {
        return {};
    }
    return resourcePath.string();
}

id<MTLCommandQueue> ensureWorkQueue(id<MTLDevice> device, std::string* error) {
    if (device == nil) {
        if (error) *error = "missing-metal-device";
        return nil;
    }

    std::lock_guard<std::mutex> lock(gWorkQueueMutex);
    if (gWorkQueueDevice == device && gWorkQueue != nil) {
        return gWorkQueue;
    }

    id<MTLCommandQueue> queue = [device newCommandQueue];
    if (queue == nil) {
        if (error) *error = "failed-metal-work-queue";
        return nil;
    }

    gWorkQueueDevice = device;
    gWorkQueue = queue;
    return gWorkQueue;
}

bool validateRowBytes(const LensDiffImageView& view) {
    const std::ptrdiff_t minRowBytes = static_cast<std::ptrdiff_t>(view.bounds.width()) * 4 * static_cast<std::ptrdiff_t>(sizeof(float));
    return view.data != nullptr &&
           view.bounds.width() > 0 &&
           view.bounds.height() > 0 &&
           view.rowBytes >= minRowBytes &&
           (view.rowBytes % static_cast<std::ptrdiff_t>(sizeof(float))) == 0;
}

uint32_t rowFloats(const LensDiffImageView& view) {
    return static_cast<uint32_t>(view.rowBytes / static_cast<std::ptrdiff_t>(sizeof(float)));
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

NSUInteger ceilDiv(NSUInteger value, NSUInteger divisor) {
    return divisor == 0 ? 0 : (value + divisor - 1) / divisor;
}

struct DecodeParamsGpu {
    int srcWidth = 0;
    int srcHeight = 0;
    uint32_t srcRowFloats = 0;
    int inputTransfer = 0;
};

struct PrepareParamsGpu {
    int width = 0;
    int height = 0;
    int extractionMode = 0;
    float threshold = 0.0f;
    float softnessStops = 0.0f;
    float pointEmphasis = 0.0f;
    float corePreserve = 0.0f;
};

struct ResampleParamsGpu {
    int srcWidth = 0;
    int srcHeight = 0;
    int dstWidth = 0;
    int dstHeight = 0;
};

struct FftImageParamsGpu {
    int width = 0;
    int height = 0;
    int paddedWidth = 0;
    int paddedHeight = 0;
    int batchStride = 0;
    int batchCount = 0;
    int channelIndex = 0;
    int kernelSize = 0;
};

// VkFFT R2C rows use a float stride of paddedWidth + 2 (half-width
// complex rows). halfWidth is paddedWidth / 2 + 1.
struct R2CParamsGpu {
    int width = 0;
    int height = 0;
    int paddedWidth = 0;
    int paddedHeight = 0;
    int rowStrideFloats = 0;
    int halfWidth = 0;
    int kernelSize = 0;
    float scale = 0.0f;
};

struct ConvolutionParamsGpu {
    int width = 0;
    int height = 0;
    int kernelSize = 0;
    int kernelRadius = 0;
};

struct ShoulderParamsGpu {
    int width = 0;
    int height = 0;
    float shoulder = 0.0f;
};

struct CombineParamsGpu {
    int width = 0;
    int height = 0;
    float coreGain = 1.0f;
    float structureGain = 1.0f;
};

struct SpectralMapParamsGpu {
    int width = 0;
    int height = 0;
    int binCount = 1;
    int chromaticAffectsLuma = 0;
    float spectrumForce = 0.0f;
    float spectrumSaturation = 1.0f;
    float naturalMatrix[kLensDiffMaxSpectralBins * 3] = {0.0f};
    float styleMatrix[kLensDiffMaxSpectralBins * 3] = {0.0f};
};

// Fused R2C extract+map: maps the clamped frame region straight out of
// the padded work stack (slice-major) into RGBA in one pass.
struct SpectralR2CMapParamsGpu {
    int width = 0;
    int height = 0;
    int binCount = 1;
    int activeBins = 1;
    int chromaticAffectsLuma = 0;
    int rowStrideFloats = 0;
    int sliceStrideFloats = 0;
    int pad = 0;
    float scale = 1.0f;
    float spectrumForce = 0.0f;
    float spectrumSaturation = 1.0f;
    float naturalMatrix[kLensDiffMaxSpectralBins * 3] = {0.0f};
    float styleMatrix[kLensDiffMaxSpectralBins * 3] = {0.0f};
};

// Fused Split R2C map + shoulder + combine + weighted accumulate.
struct SpectralR2CSplitParamsGpu {
    int width = 0;
    int height = 0;
    int binCount = 1;
    int activeBins = 1;
    int chromaticAffectsLuma = 0;
    int rowStrideFloats = 0;
    int sliceStrideFloats = 0;
    int zoneX = 0;
    int zoneY = 0;
    int regionX = 0;
    int regionY = 0;
    int regionWidth = 0;
    int regionHeight = 0;
    float scale = 1.0f;
    float spectrumForce = 0.0f;
    float spectrumSaturation = 1.0f;
    float coreShoulder = 0.0f;
    float structureShoulder = 0.0f;
    float coreGain = 1.0f;
    float structureGain = 1.0f;
    int writeCore = 1;
    int writeStructure = 1;
    float naturalMatrix[kLensDiffMaxSpectralBins * 3] = {0.0f};
    float styleMatrix[kLensDiffMaxSpectralBins * 3] = {0.0f};
};

struct ScatterParamsGpu {
    int width = 0;
    int height = 0;
    int radius = 0;
    int useBase = 0;
    float blendGain = 0.0f;
};

struct RgbR2CParamsGpu {
    int width = 0;
    int height = 0;
    int paddedWidth = 0;
    int paddedHeight = 0;
    int rowStrideFloats = 0;
    int sliceStrideFloats = 0;
    float scale = 1.0f;
    float shoulder = 0.0f;
};

struct CompositeParamsGpu {
    int width = 0;
    int height = 0;
    float effectGain = 1.0f;
    float coreCompensation = 1.0f;
    float maxRedistributedSubtractScale = 0.0f;
    float preserveScale = 1.0f;
};

struct CompositePackedParamsGpu {
    int width = 0;
    int height = 0;
    float effectGain = 1.0f;
    float coreCompensation = 1.0f;
    float maxRedistributedSubtractScale = 0.0f;
    float preserveScale = 1.0f;
    int inputTransfer = 0;
    int pad = 0;
};

struct ScaleParamsGpu {
    int width = 0;
    int height = 0;
    float scale = 1.0f;
};

struct FieldBlendParamsGpu {
    int width = 0;
    int height = 0;
    int zoneX = 0;
    int zoneY = 0;
    float gain = 1.0f;
};

struct FringeParamsGpu {
    int width = 0;
    int height = 0;
    float fringeAmount = 0.0f;
    int writePreview = 0;
};

struct OutputParamsGpu {
    int srcWidth = 0;
    int srcHeight = 0;
    int srcOriginX = 0;
    int srcOriginY = 0;
    int dstOriginX = 0;
    int dstOriginY = 0;
    int dstX2 = 0;
    int dstY2 = 0;
    int renderX1 = 0;
    int renderY1 = 0;
    int renderX2 = 0;
    int renderY2 = 0;
    uint32_t dstRowFloats = 0;
    int inputTransfer = 0;
    int encodeOutput = 0;
    int writeAlphaFromLinear = 0;
};

struct ReductionParamsGpu {
    int width = 0;
    int height = 0;
};

struct ScalarReduceParamsGpu {
    int count = 0;
};

struct HashParamsGpu {
    uint32_t valueCount = 0;
};

struct DynamicScaleParamsGpu {
    int width = 0;
    int height = 0;
};

struct ScalarScaleParamsGpu {
    int count = 0;
    float epsilon = 1e-6f;
};

struct PreserveScaleParamsGpu {
    float epsilon = 1e-6f;
};

struct KernelShapeParamsGpu {
    int kernelSize = 0;
    int radiusMax = 0;
};

struct PupilRasterParamsGpu {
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

struct PhaseRasterParamsGpu {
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

struct EmbedComplexParamsGpu {
    int pupilSize = 0;
    int rawPsfSize = 0;
    int offset = 0;
};

struct FftParamsGpu {
    int size = 0;
    int log2Size = 0;
};

struct FftStageParamsGpu {
    int size = 0;
    int halfSize = 0;
    int stageSize = 0;
};

struct BatchFftParamsGpu {
    int length = 0;
    int log2Length = 0;
    int batchStride = 0;
    int batchCount = 0;
};

struct BatchFftStageParamsGpu {
    int length = 0;
    int halfSize = 0;
    int stageSize = 0;
    int batchStride = 0;
    int batchCount = 0;
    int inverse = 0;
};

struct BluesteinParamsGpu {
    int signalLength = 0;
    int convolutionLength = 0;
    int batchCount = 0;
};

struct ReplicateComplexParamsGpu {
    int length = 0;
    int srcBatchCount = 0;
    int dstBatchCount = 0;
    int srcStride = 0;
    int dstStride = 0;
};

struct StackImageParamsGpu {
    int width = 0;
    int height = 0;
    int stackDepth = 0;
    int planeStride = 0;
};

struct ZonePlaneStackParamsGpu {
    int width = 0;
    int height = 0;
    int zoneCount = 0;
    int binCount = 0;
    int planeStride = 0;
};

struct ZonePlaneAccumulateParamsGpu {
    int width = 0;
    int height = 0;
    int zoneCount = 0;
    int binCount = 0;
    int planeStride = 0;
    int binIndex = 0;
};

struct PipelineBundle {
    id<MTLDevice> device = nil;
    id<MTLLibrary> library = nil;
    id<MTLComputePipelineState> buildPupil = nil;
    id<MTLComputePipelineState> buildPhase = nil;
    id<MTLComputePipelineState> embedComplexPupil = nil;
    id<MTLComputePipelineState> bitReverseRows = nil;
    id<MTLComputePipelineState> fftRowsStage = nil;
    id<MTLComputePipelineState> bitReverseColumns = nil;
    id<MTLComputePipelineState> fftColumnsStage = nil;
    id<MTLComputePipelineState> extractShiftedIntensity = nil;
    id<MTLComputePipelineState> transposeComplex = nil;
    id<MTLComputePipelineState> bitReverseBatched = nil;
    id<MTLComputePipelineState> fftBatchedStage = nil;
    id<MTLComputePipelineState> scaleComplexBatched = nil;
    id<MTLComputePipelineState> copyComplexBatched = nil;
    id<MTLComputePipelineState> buildBluesteinChirp = nil;
    id<MTLComputePipelineState> buildBluesteinInput = nil;
    id<MTLComputePipelineState> multiplyBluesteinSpectra = nil;
    id<MTLComputePipelineState> extractBluesteinOutput = nil;
    id<MTLComputePipelineState> decodeSource = nil;
    id<MTLComputePipelineState> prepare = nil;
    id<MTLComputePipelineState> prepareFromLinear = nil;
    id<MTLComputePipelineState> decodeAndPrepare = nil;
    id<MTLComputePipelineState> convolveRgb = nil;
    id<MTLComputePipelineState> convolveScalar = nil;
    id<MTLComputePipelineState> padPlaneToComplex = nil;
    id<MTLComputePipelineState> padRgbChannelToComplex = nil;
    id<MTLComputePipelineState> padRgbToComplexStack = nil;
    id<MTLComputePipelineState> scatterKernelToComplex = nil;
    id<MTLComputePipelineState> multiplyComplex = nil;
    id<MTLComputePipelineState> multiplyComplexBroadcast = nil;
    id<MTLComputePipelineState> multiplyComplexPairsStack = nil;
    id<MTLComputePipelineState> multiplySharedDriverStack = nil;
    id<MTLComputePipelineState> replicateComplexStack = nil;
    id<MTLComputePipelineState> extractRealPlane = nil;
    id<MTLComputePipelineState> padPlaneToRealStride = nil;
    id<MTLComputePipelineState> padRgbToRealStrideStack = nil;
    id<MTLComputePipelineState> scatterKernelToRealStride = nil;
    id<MTLComputePipelineState> multiplySharedKernelOverStack = nil;
    id<MTLComputePipelineState> extractClampRgbR2CStack = nil;
    id<MTLComputePipelineState> repackHalfSpectrum = nil;
    id<MTLComputePipelineState> unrepackHalfSpectrum = nil;
    id<MTLComputePipelineState> extractClampR2CPlane = nil;
    id<MTLComputePipelineState> packPlanesToRgba = nil;
    id<MTLComputePipelineState> packPlaneTripletsToRgbaStack = nil;
    id<MTLComputePipelineState> applyShoulder = nil;
    id<MTLComputePipelineState> applyShoulderStack = nil;
    id<MTLComputePipelineState> combine = nil;
    id<MTLComputePipelineState> combineStack = nil;
    id<MTLComputePipelineState> mapSpectral = nil;
    id<MTLComputePipelineState> mapSpectralStack = nil;
    id<MTLComputePipelineState> mapSpectralR2CStack = nil;
    id<MTLComputePipelineState> mapSpectralR2CSplitAccumulate = nil;
    id<MTLComputePipelineState> composite = nil;
    id<MTLComputePipelineState> compositeToPacked = nil;
    id<MTLComputePipelineState> scaleRgb = nil;
    id<MTLComputePipelineState> scaleScalar = nil;
    id<MTLComputePipelineState> accumulateWeighted = nil;
    id<MTLComputePipelineState> accumulateWeightedRgbStack = nil;
    id<MTLComputePipelineState> accumulateWeightedPlanesStack = nil;
    id<MTLComputePipelineState> creativeFringe = nil;
    id<MTLComputePipelineState> scatterHorizontal = nil;
    id<MTLComputePipelineState> scatterVertical = nil;
    id<MTLComputePipelineState> scatterHorizontalWide = nil;
    id<MTLComputePipelineState> scatterVerticalWide = nil;
    id<MTLComputePipelineState> packGray = nil;
    id<MTLComputePipelineState> packRgb = nil;
    id<MTLComputePipelineState> resampleRgba = nil;
    id<MTLComputePipelineState> resampleGray = nil;
    id<MTLComputePipelineState> reduceLuma = nil;
    id<MTLComputePipelineState> reduceFloat = nil;
    id<MTLComputePipelineState> computeScalarScale = nil;
    id<MTLComputePipelineState> computePreserveScale = nil;
    id<MTLComputePipelineState> scaleRgbDynamic = nil;
    id<MTLComputePipelineState> resampleRawPsf = nil;
    id<MTLComputePipelineState> ringSumCount = nil;
    id<MTLComputePipelineState> expandMean = nil;
    id<MTLComputePipelineState> reshapeKernel = nil;
    id<MTLComputePipelineState> positiveResidual = nil;
    id<MTLComputePipelineState> ringEnergyPeak = nil;
    id<MTLComputePipelineState> cropKernel = nil;
    id<MTLComputePipelineState> hashBuffer = nil;
};

bool encodeForwardFft(id<MTLCommandBuffer> commandBuffer,
                      id<MTLComputeCommandEncoder> encoder,
                      id<MTLBuffer> spectrum,
                      int paddedWidth,
                      int paddedHeight,
                      std::string* error);
bool encodeInverseFft(id<MTLCommandBuffer> commandBuffer,
                      id<MTLComputeCommandEncoder> encoder,
                      id<MTLBuffer> spectrum,
                      int paddedWidth,
                      int paddedHeight,
                      std::string* error);
bool encodeForwardFftStack(id<MTLCommandBuffer> commandBuffer,
                           id<MTLComputeCommandEncoder> encoder,
                           id<MTLBuffer> spectrum,
                           int paddedWidth,
                           int paddedHeight,
                           int imageCount,
                           std::string* error);
bool encodeInverseFftStack(id<MTLCommandBuffer> commandBuffer,
                           id<MTLComputeCommandEncoder> encoder,
                           id<MTLBuffer> spectrum,
                           int paddedWidth,
                           int paddedHeight,
                           int imageCount,
                           std::string* error);

std::mutex gPipelineMutex;
std::shared_ptr<PipelineBundle> gPipelinesPtr;
std::mutex gWorkQueueMutex;
id<MTLDevice> gWorkQueueDevice = nil;
id<MTLCommandQueue> gWorkQueue = nil;

const char* kLensDiffMetalSource = R"METAL(
#include <metal_stdlib>
using namespace metal;

constant float kGray18 = 0.18f;
constant float kLensDiffPi = 3.14159265358979323846f;
#define LENSDIFF_MAX_SPECTRAL_BINS 9

struct DecodeParamsGpu {
    int srcWidth;
    int srcHeight;
    uint srcRowFloats;
    int inputTransfer;
};

struct PrepareParamsGpu {
    int width;
    int height;
    int extractionMode;
    float threshold;
    float softnessStops;
    float pointEmphasis;
    float corePreserve;
};

struct ResampleParamsGpu {
    int srcWidth;
    int srcHeight;
    int dstWidth;
    int dstHeight;
};

struct FftImageParamsGpu {
    int width;
    int height;
    int paddedWidth;
    int paddedHeight;
    int batchStride;
    int batchCount;
    int channelIndex;
    int kernelSize;
};

struct R2CParamsGpu {
    int width;
    int height;
    int paddedWidth;
    int paddedHeight;
    int rowStrideFloats;
    int halfWidth;
    int kernelSize;
    float scale;
};

struct ConvolutionParamsGpu {
    int width;
    int height;
    int kernelSize;
    int kernelRadius;
};

struct ShoulderParamsGpu {
    int width;
    int height;
    float shoulder;
};

struct CombineParamsGpu {
    int width;
    int height;
    float coreGain;
    float structureGain;
};

struct SpectralMapParamsGpu {
    int width;
    int height;
    int binCount;
    int chromaticAffectsLuma;
    float spectrumForce;
    float spectrumSaturation;
    float naturalMatrix[LENSDIFF_MAX_SPECTRAL_BINS * 3];
    float styleMatrix[LENSDIFF_MAX_SPECTRAL_BINS * 3];
};

struct SpectralR2CMapParamsGpu {
    int width;
    int height;
    int binCount;
    int activeBins;
    int chromaticAffectsLuma;
    int rowStrideFloats;
    int sliceStrideFloats;
    int pad;
    float scale;
    float spectrumForce;
    float spectrumSaturation;
    float naturalMatrix[LENSDIFF_MAX_SPECTRAL_BINS * 3];
    float styleMatrix[LENSDIFF_MAX_SPECTRAL_BINS * 3];
};

struct SpectralR2CSplitParamsGpu {
    int width;
    int height;
    int binCount;
    int activeBins;
    int chromaticAffectsLuma;
    int rowStrideFloats;
    int sliceStrideFloats;
    int zoneX;
    int zoneY;
    int regionX;
    int regionY;
    int regionWidth;
    int regionHeight;
    float scale;
    float spectrumForce;
    float spectrumSaturation;
    float coreShoulder;
    float structureShoulder;
    float coreGain;
    float structureGain;
    int writeCore;
    int writeStructure;
    float naturalMatrix[LENSDIFF_MAX_SPECTRAL_BINS * 3];
    float styleMatrix[LENSDIFF_MAX_SPECTRAL_BINS * 3];
};

struct ScatterParamsGpu {
    int width;
    int height;
    int radius;
    int useBase;
    float blendGain;
};

struct RgbR2CParamsGpu {
    int width;
    int height;
    int paddedWidth;
    int paddedHeight;
    int rowStrideFloats;
    int sliceStrideFloats;
    float scale;
    float shoulder;
};

struct CompositeParamsGpu {
    int width;
    int height;
    float effectGain;
    float coreCompensation;
    float maxRedistributedSubtractScale;
    float preserveScale;
};

struct CompositePackedParamsGpu {
    int width;
    int height;
    float effectGain;
    float coreCompensation;
    float maxRedistributedSubtractScale;
    float preserveScale;
    int inputTransfer;
    int pad;
};

struct ScaleParamsGpu {
    int width;
    int height;
    float scale;
};

struct FieldBlendParamsGpu {
    int width;
    int height;
    int zoneX;
    int zoneY;
    float gain;
};

struct FringeParamsGpu {
    int width;
    int height;
    float fringeAmount;
    int writePreview;
};

struct OutputParamsGpu {
    int srcWidth;
    int srcHeight;
    int srcOriginX;
    int srcOriginY;
    int dstOriginX;
    int dstOriginY;
    int dstX2;
    int dstY2;
    int renderX1;
    int renderY1;
    int renderX2;
    int renderY2;
    uint dstRowFloats;
    int inputTransfer;
    int encodeOutput;
    int writeAlphaFromLinear;
};

struct ReductionParamsGpu {
    int width;
    int height;
};

struct ScalarReduceParamsGpu {
    int count;
};

struct DynamicScaleParamsGpu {
    int width;
    int height;
};

struct ScalarScaleParamsGpu {
    int count;
    float epsilon;
};

struct PreserveScaleParamsGpu {
    float epsilon;
};

struct KernelShapeParamsGpu {
    int kernelSize;
    int radiusMax;
};

struct PupilRasterParamsGpu {
    int size;
    int apertureMode;
    int apodizationMode;
    int bladeCount;
    int vaneCount;
    int customWidth;
    int customHeight;
    float roundness;
    float rotationRad;
    float outerRadius;
    float centralObstruction;
    float vaneThickness;
    float pupilDecenterX;
    float pupilDecenterY;
    float fitHalfWidth;
    float fitHalfHeight;
    float starInnerRadiusRatio;
};

struct PhaseRasterParamsGpu {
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
};

struct EmbedComplexParamsGpu {
    int pupilSize;
    int rawPsfSize;
    int offset;
};

struct FftParamsGpu {
    int size;
    int log2Size;
};

struct FftStageParamsGpu {
    int size;
    int halfSize;
    int stageSize;
};

struct BatchFftParamsGpu {
    int length;
    int log2Length;
    int batchStride;
    int batchCount;
};

struct BatchFftStageParamsGpu {
    int length;
    int halfSize;
    int stageSize;
    int batchStride;
    int batchCount;
    int inverse;
};

struct BluesteinParamsGpu {
    int signalLength;
    int convolutionLength;
    int batchCount;
};

struct ReplicateComplexParamsGpu {
    int length;
    int srcBatchCount;
    int dstBatchCount;
    int srcStride;
    int dstStride;
};

struct StackImageParamsGpu {
    int width;
    int height;
    int stackDepth;
    int planeStride;
};

struct ZonePlaneStackParamsGpu {
    int width;
    int height;
    int zoneCount;
    int binCount;
    int planeStride;
};

struct ZonePlaneAccumulateParamsGpu {
    int width;
    int height;
    int zoneCount;
    int binCount;
    int planeStride;
    int binIndex;
};

inline float saturateSafe(float value) {
    return clamp(value, 0.0f, 1.0f);
}

inline float safeLuma(float3 rgb) {
    return dot(rgb, float3(0.2126f, 0.7152f, 0.0722f));
}

inline float softShoulderSafe(float value, float shoulder) {
    if (shoulder <= 0.0f) {
        return max(0.0f, value);
    }
    const float x = max(0.0f, value);
    return shoulder * (1.0f - exp(-x / shoulder));
}

inline float decodeChannel(float x, int tf) {
    if (tf == 1) {
        return x <= 0.02740668f ? x / 10.44426855f : exp2(x / 0.07329248f - 7.0f) - 0.0075f;
    }
    return x;
}

inline float encodeChannel(float x, int tf) {
    if (tf == 1) {
        constexpr float kA = 0.0075f;
        constexpr float kB = 7.0f;
        constexpr float kC = 0.07329248f;
        constexpr float kM = 10.44426855f;
        constexpr float kLinCut = 0.00262409f;
        return x <= kLinCut ? (x * kM) : ((log2(max(x, 0.0f) + kA) + kB) * kC);
    }
    return x;
}

inline float4 loadSourcePixel(device const float* src,
                              uint rowFloats,
                              int width,
                              int height,
                              int x,
                              int y) {
    if (x < 0 || y < 0 || x >= width || y >= height) {
        return float4(0.0f);
    }
    const uint index = uint(y) * rowFloats + uint(x) * 4u;
    return float4(src[index + 0u], src[index + 1u], src[index + 2u], src[index + 3u]);
}

inline float3 mulSpectralMatrix(const constant float* matrix, thread const float* bins, int binCount) {
    if (binCount <= 1) {
        return float3(bins[0]);
    }
    float3 out = float3(0.0f);
    const int count = min(binCount, LENSDIFF_MAX_SPECTRAL_BINS);
    for (int i = 0; i < count; ++i) {
        out.x += matrix[i] * bins[i];
        out.y += matrix[LENSDIFF_MAX_SPECTRAL_BINS + i] * bins[i];
        out.z += matrix[LENSDIFF_MAX_SPECTRAL_BINS * 2 + i] * bins[i];
    }
    return out;
}

inline float3 mapSpectral(thread const float* bins, constant SpectralMapParamsGpu& params) {
    const float3 natural = mulSpectralMatrix(params.naturalMatrix, bins, params.binCount);
    const float3 styled = mulSpectralMatrix(params.styleMatrix, bins, params.binCount);
    float3 rgb = mix(natural, styled, saturateSafe(params.spectrumForce));
    rgb = max(rgb, float3(0.0f));

    const float gray = safeLuma(rgb);
    rgb = float3(gray) + (rgb - float3(gray)) * max(0.0f, params.spectrumSaturation);

    if (params.chromaticAffectsLuma == 0) {
        const float targetLuma = safeLuma(natural);
        const float currentLuma = safeLuma(rgb);
        if (currentLuma > 1e-6f) {
            rgb *= targetLuma / currentLuma;
        }
    }
    return rgb;
}

inline float sampleSquareBilinear(device const float* image, int size, float x, float y) {
    if (x < 0.0f || y < 0.0f || x > float(size - 1) || y > float(size - 1)) {
        return 0.0f;
    }
    const int x0 = int(floor(x));
    const int y0 = int(floor(y));
    const int x1 = min(x0 + 1, size - 1);
    const int y1 = min(y0 + 1, size - 1);
    const float tx = x - float(x0);
    const float ty = y - float(y0);
    const float v00 = image[uint(y0 * size + x0)];
    const float v10 = image[uint(y0 * size + x1)];
    const float v01 = image[uint(y1 * size + x0)];
    const float v11 = image[uint(y1 * size + x1)];
    const float vx0 = mix(v00, v10, tx);
    const float vx1 = mix(v01, v11, tx);
    return mix(vx0, vx1, ty);
}

inline float4 sampleRgbaBilinear(device const float4* image, int width, int height, float x, float y) {
    const float clampedX = clamp(x, 0.0f, float(max(0, width - 1)));
    const float clampedY = clamp(y, 0.0f, float(max(0, height - 1)));
    const int x0 = int(floor(clampedX));
    const int y0 = int(floor(clampedY));
    const int x1 = min(x0 + 1, width - 1);
    const int y1 = min(y0 + 1, height - 1);
    const float tx = clampedX - float(x0);
    const float ty = clampedY - float(y0);
    const float4 p00 = image[uint(y0 * width + x0)];
    const float4 p10 = image[uint(y0 * width + x1)];
    const float4 p01 = image[uint(y1 * width + x0)];
    const float4 p11 = image[uint(y1 * width + x1)];
    const float4 a = mix(p00, p10, tx);
    const float4 b = mix(p01, p11, tx);
    return mix(a, b, ty);
}

inline float samplePlaneBilinear(device const float* image, int width, int height, float x, float y) {
    if (x < 0.0f || y < 0.0f || x > float(width - 1) || y > float(height - 1)) {
        return 0.0f;
    }
    const int x0 = int(floor(x));
    const int y0 = int(floor(y));
    const int x1 = min(x0 + 1, width - 1);
    const int y1 = min(y0 + 1, height - 1);
    const float tx = x - float(x0);
    const float ty = y - float(y0);
    const float v00 = image[uint(y0 * width + x0)];
    const float v10 = image[uint(y0 * width + x1)];
    const float v01 = image[uint(y1 * width + x0)];
    const float v11 = image[uint(y1 * width + x1)];
    const float vx0 = mix(v00, v10, tx);
    const float vx1 = mix(v01, v11, tx);
    return mix(vx0, vx1, ty);
}

inline float sampleSquareFiltered(device const float* image, int size, float x, float y, float footprint) {
    if (footprint <= 1.0f) {
        return sampleSquareBilinear(image, size, x, y);
    }
    const int taps = clamp(int(ceil(footprint)), 2, 6);
    const float step = footprint / float(taps);
    float sum = 0.0f;
    for (int ty = 0; ty < taps; ++ty) {
        const float oy = (float(ty) + 0.5f) * step - footprint * 0.5f;
        for (int tx = 0; tx < taps; ++tx) {
            const float ox = (float(tx) + 0.5f) * step - footprint * 0.5f;
            sum += sampleSquareBilinear(image, size, x + ox, y + oy);
        }
    }
    return sum / float(taps * taps);
}

inline float clampUnit(float value) {
    return clamp(value, 0.0f, 1.0f);
}

inline float polygonMetricGpu(float nx,
                              float ny,
                              int bladeCount,
                              float roundness,
                              float rotationRad,
                              float outerRadius) {
    const float radius = length(float2(nx, ny));
    const float circleMetric = radius / max(outerRadius, 1e-5f);
    if (bladeCount < 3) {
        return circleMetric;
    }

    const float angle = atan2(ny, nx) - rotationRad;
    const float sector = 2.0f * kLensDiffPi / float(bladeCount);
    float local = fmod(angle, sector);
    if (local < 0.0f) {
        local += sector;
    }
    local -= sector * 0.5f;
    const float polygonRadius = outerRadius * cos(kLensDiffPi / float(bladeCount)) / max(cos(local), 1e-4f);
    const float polygonMetricValue = radius / max(polygonRadius, 1e-5f);
    return circleMetric * roundness + polygonMetricValue * (1.0f - roundness);
}

inline bool blockedByVanesGpu(float nx,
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
        const float angle = rotationRad + float(i) * kLensDiffPi / float(lineCount);
        const float cs = cos(angle);
        const float sn = sin(angle);
        const float xr = nx * cs + ny * sn;
        const float yr = -nx * sn + ny * cs;
        if (abs(yr) <= scaledThickness && abs(xr) <= outerRadius) {
            return true;
        }
    }
    return false;
}

inline float starMetricGpu(float nx,
                           float ny,
                           int points,
                           float innerRadiusRatio,
                           float rotationRad,
                           float outerRadius) {
    const float radius = length(float2(nx, ny));
    if (radius <= 1e-6f) {
        return 0.0f;
    }

    const int pointCount = max(3, points);
    const float innerRadius = outerRadius * clamp(innerRadiusRatio, 0.1f, 0.95f);
    const float angle = atan2(ny, nx) - rotationRad + kLensDiffPi * 0.5f;
    const float sector = 2.0f * kLensDiffPi / float(pointCount);
    float local = fmod(angle, sector);
    if (local < 0.0f) {
        local += sector;
    }
    const float halfSector = sector * 0.5f;
    const float t = local <= halfSector
        ? local / max(halfSector, 1e-6f)
        : (sector - local) / max(halfSector, 1e-6f);
    const float boundaryRadius = innerRadius + (outerRadius - innerRadius) * clampUnit(t);
    return radius / max(boundaryRadius, 1e-5f);
}

inline float distancePointToSegmentGpu(float px, float py, float ax, float ay, float bx, float by) {
    const float vx = bx - ax;
    const float vy = by - ay;
    const float len2 = vx * vx + vy * vy;
    if (len2 <= 1e-10f) {
        return length(float2(px - ax, py - ay));
    }
    const float t = clamp(((px - ax) * vx + (py - ay) * vy) / len2, 0.0f, 1.0f);
    const float cx = ax + t * vx;
    const float cy = ay + t * vy;
    return length(float2(px - cx, py - cy));
}

inline bool squareGridMaskOpenGpu(float nx,
                                  float ny,
                                  int bladeCount,
                                  float roundness,
                                  float rotationRad,
                                  float outerRadius) {
    const float cs = cos(-rotationRad);
    const float sn = sin(-rotationRad);
    const float rx = nx * cs - ny * sn;
    const float ry = nx * sn + ny * cs;
    const float squareHalf = outerRadius * 0.82f;
    if (abs(rx) > squareHalf || abs(ry) > squareHalf) {
        return false;
    }

    const int divisions = max(3, bladeCount);
    const float pitch = (2.0f * squareHalf) / float(divisions);
    const float barHalf = pitch * (0.06f + (1.0f - clampUnit(roundness)) * 0.12f);
    float wrappedX = fmod(rx + squareHalf, pitch);
    float wrappedY = fmod(ry + squareHalf, pitch);
    if (wrappedX < 0.0f) wrappedX += pitch;
    if (wrappedY < 0.0f) wrappedY += pitch;
    const float distX = min(wrappedX, pitch - wrappedX);
    const float distY = min(wrappedY, pitch - wrappedY);
    const float edgeDistX = abs(abs(rx) - squareHalf);
    const float edgeDistY = abs(abs(ry) - squareHalf);
    return distX <= barHalf || distY <= barHalf || edgeDistX <= barHalf || edgeDistY <= barHalf;
}

inline bool snowflakeMaskOpenGpu(float nx,
                                 float ny,
                                 int bladeCount,
                                 float roundness,
                                 float rotationRad,
                                 float outerRadius) {
    const float radius = length(float2(nx, ny));
    if (radius > outerRadius) {
        return false;
    }

    const int branchLevels = max(2, min(5, max(2, bladeCount / 2)));
    const float mainLength = outerRadius * 0.92f;
    const float branchAngle = kLensDiffPi / 5.5f;
    const float baseThickness = outerRadius * (0.045f + (1.0f - clampUnit(roundness)) * 0.05f);
    float minDistance = 1e20f;
    for (int arm = 0; arm < 6; ++arm) {
        const float angle = rotationRad - kLensDiffPi * 0.5f + float(arm) * (kLensDiffPi / 3.0f);
        const float cs = cos(angle);
        const float sn = sin(angle);
        const float ex = cs * mainLength;
        const float ey = sn * mainLength;
        minDistance = min(minDistance, distancePointToSegmentGpu(nx, ny, 0.0f, 0.0f, ex, ey));
        for (int level = 0; level < branchLevels; ++level) {
            const float t = 0.34f + float(level) * (0.44f / float(max(1, branchLevels - 1)));
            const float mx = cs * mainLength * t;
            const float my = sn * mainLength * t;
            const float branchLength = outerRadius * (0.16f + 0.03f * float(level));
            for (int side = -1; side <= 1; side += 2) {
                const float branchTheta = angle + float(side) * branchAngle;
                const float bx = mx + cos(branchTheta) * branchLength;
                const float by = my + sin(branchTheta) * branchLength;
                minDistance = min(minDistance, distancePointToSegmentGpu(nx, ny, mx, my, bx, by));
            }
        }
    }
    return minDistance <= baseThickness;
}

inline bool spiralMaskOpenGpu(float nx,
                              float ny,
                              int bladeCount,
                              float roundness,
                              float rotationRad,
                              float outerRadius) {
    const float radius = length(float2(nx, ny));
    if (radius > outerRadius) {
        return false;
    }
    const float radialNorm = radius / max(outerRadius, 1e-6f);
    const float angle = atan2(ny, nx) - rotationRad;
    const float clampedRoundness = clampUnit(roundness);
    const float twist = 4.0f + (1.0f - clampedRoundness) * 8.0f;
    const float opening = 0.18f + clampedRoundness * 0.26f;
    const float phase = float(max(3, bladeCount)) * angle + twist * radialNorm * (2.0f * kLensDiffPi);
    const float band = 0.5f + 0.5f * cos(phase);
    return band >= (1.0f - opening);
}

inline float apodizationWeightGpu(int mode, float radialNorm) {
    switch (mode) {
        case 1:
            return cos(min(radialNorm, 1.0f) * (kLensDiffPi * 0.5f));
        case 2:
            return exp(-4.0f * radialNorm * radialNorm);
        case 0:
        default:
            return 1.0f;
    }
}

inline float evaluatePhaseWavesGpu(constant PhaseRasterParamsGpu& params, float px, float py) {
    constexpr float kZernikeDefocusNorm = 1.7320508075688772f;
    constexpr float kZernikeAstigNorm = 2.4494897427831781f;
    constexpr float kZernikeComaNorm = 2.8284271247461901f;
    constexpr float kZernikeSphericalNorm = 2.2360679774997898f;
    constexpr float kZernikeTrefoilNorm = 2.8284271247461901f;
    constexpr float kZernikeSecondaryAstigNorm = 3.1622776601683795f;
    constexpr float kZernikeQuadrafoilNorm = 3.1622776601683795f;
    constexpr float kZernikeSecondaryComaNorm = 3.4641016151377544f;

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

inline uint bitReverseGpu(uint value, uint bits) {
    uint out = 0u;
    for (uint i = 0u; i < bits; ++i) {
        out = (out << 1u) | (value & 1u);
        value >>= 1u;
    }
    return out;
}

inline float2 complexMul(float2 a, float2 b) {
    return float2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

kernel void lensDiffBuildPupilKernel(device const float* customImage [[buffer(0)]],
                                     device float* outPupil [[buffer(1)]],
                                     constant PupilRasterParamsGpu& params [[buffer(2)]],
                                     uint2 gid [[thread_position_in_grid]]) {
    if (int(gid.x) >= params.size || int(gid.y) >= params.size) {
        return;
    }
    const uint index = gid.y * uint(params.size) + gid.x;
    outPupil[index] = 0.0f;

    const float nx = ((float(gid.x) + 0.5f) / float(params.size) - 0.5f) * 2.0f;
    const float ny = ((float(gid.y) + 0.5f) / float(params.size) - 0.5f) * 2.0f;
    const float dx = nx - params.pupilDecenterX;
    const float dy = ny - params.pupilDecenterY;
    const float radius = length(float2(dx, dy));
    if (radius > params.outerRadius) {
        return;
    }

    if (params.apertureMode == 4) {
        if (customImage == nullptr || params.customWidth <= 0 || params.customHeight <= 0) {
            return;
        }
        const float cs = cos(-params.rotationRad);
        const float sn = sin(-params.rotationRad);
        const float rx = dx * cs - dy * sn;
        const float ry = dx * sn + dy * cs;
        const float ux = rx / params.outerRadius;
        const float uy = ry / params.outerRadius;
        if (abs(ux) > params.fitHalfWidth || abs(uy) > params.fitHalfHeight) {
            return;
        }
        const float sx = ((ux / params.fitHalfWidth) * 0.5f + 0.5f) * float(params.customWidth - 1);
        const float sy = ((uy / params.fitHalfHeight) * 0.5f + 0.5f) * float(params.customHeight - 1);
        const float radialNorm = radius / params.outerRadius;
        outPupil[index] = samplePlaneBilinear(customImage, params.customWidth, params.customHeight, sx, sy) *
                          apodizationWeightGpu(params.apodizationMode, radialNorm);
        return;
    }

    bool insideShape = false;
    const bool useHexagon = params.apertureMode == 5;
    const bool useStar = params.apertureMode == 2;
    const bool useSpiral = params.apertureMode == 3;
    const bool useSquareGrid = params.apertureMode == 6;
    const bool useSnowflake = params.apertureMode == 7;
    if (params.apertureMode == 1 || useHexagon) {
        const int sides = useHexagon ? 6 : max(3, params.bladeCount);
        insideShape = polygonMetricGpu(dx, dy, sides, params.roundness, params.rotationRad, params.outerRadius) <= 1.0f;
    } else if (useSquareGrid) {
        insideShape = squareGridMaskOpenGpu(dx, dy, max(3, params.bladeCount), params.roundness, params.rotationRad, params.outerRadius);
    } else if (useSnowflake) {
        insideShape = snowflakeMaskOpenGpu(dx, dy, max(3, params.bladeCount), params.roundness, params.rotationRad, params.outerRadius);
    } else if (useStar) {
        insideShape = starMetricGpu(dx, dy, max(3, params.bladeCount), params.starInnerRadiusRatio, params.rotationRad, params.outerRadius) <= 1.0f;
    } else if (useSpiral) {
        insideShape = spiralMaskOpenGpu(dx, dy, max(3, params.bladeCount), params.roundness, params.rotationRad, params.outerRadius);
    } else {
        const float metric = polygonMetricGpu(dx, dy, max(3, params.bladeCount), params.roundness, params.rotationRad, params.outerRadius);
        insideShape = params.apertureMode == 0 ? radius <= params.outerRadius : metric <= 1.0f;
    }

    if (!insideShape || radius < params.centralObstruction) {
        return;
    }
    if (blockedByVanesGpu(dx, dy, params.vaneCount, params.vaneThickness, params.rotationRad, params.outerRadius)) {
        return;
    }
    outPupil[index] = apodizationWeightGpu(params.apodizationMode, radius / params.outerRadius);
}

kernel void lensDiffBuildPhaseKernel(device float* outPhase [[buffer(0)]],
                                     constant PhaseRasterParamsGpu& params [[buffer(1)]],
                                     uint2 gid [[thread_position_in_grid]]) {
    if (int(gid.x) >= params.size || int(gid.y) >= params.size) {
        return;
    }
    const uint index = gid.y * uint(params.size) + gid.x;
    outPhase[index] = 0.0f;
    if (params.hasPhase == 0) {
        return;
    }

    const float nx = ((float(gid.x) + 0.5f) / float(params.size) - 0.5f) * 2.0f;
    const float ny = ((float(gid.y) + 0.5f) / float(params.size) - 0.5f) * 2.0f;
    const float radius = length(float2(nx, ny));
    if (radius > params.outerRadius) {
        return;
    }
    const float cs = cos(-params.rotationRad);
    const float sn = sin(-params.rotationRad);
    const float rx = nx * cs - ny * sn;
    const float ry = nx * sn + ny * cs;
    outPhase[index] = evaluatePhaseWavesGpu(params, rx / params.outerRadius, ry / params.outerRadius);
}

kernel void lensDiffEmbedComplexPupilKernel(device const float* amplitude [[buffer(0)]],
                                            device const float* phaseWaves [[buffer(1)]],
                                            device float2* dst [[buffer(2)]],
                                            constant EmbedComplexParamsGpu& params [[buffer(3)]],
                                            uint2 gid [[thread_position_in_grid]]) {
    if (int(gid.x) >= params.pupilSize || int(gid.y) >= params.pupilSize) {
        return;
    }
    const uint srcIndex = gid.y * uint(params.pupilSize) + gid.x;
    const uint dstIndex = uint(int(gid.y) + params.offset) * uint(params.rawPsfSize) + uint(int(gid.x) + params.offset);
    const float amplitudeValue = amplitude[srcIndex];
    const float phaseRadians = phaseWaves != nullptr ? phaseWaves[srcIndex] * (2.0f * kLensDiffPi) : 0.0f;
    dst[dstIndex] = float2(amplitudeValue * cos(phaseRadians), amplitudeValue * sin(phaseRadians));
}

kernel void lensDiffBitReverseRowsKernel(device const float2* src [[buffer(0)]],
                                         device float2* dst [[buffer(1)]],
                                         constant FftParamsGpu& params [[buffer(2)]],
                                         uint2 gid [[thread_position_in_grid]]) {
    if (int(gid.x) >= params.size || int(gid.y) >= params.size) {
        return;
    }
    const uint reversed = bitReverseGpu(gid.x, uint(params.log2Size));
    dst[gid.y * uint(params.size) + reversed] = src[gid.y * uint(params.size) + gid.x];
}

kernel void lensDiffFftRowsStageKernel(device const float2* src [[buffer(0)]],
                                       device float2* dst [[buffer(1)]],
                                       constant FftStageParamsGpu& params [[buffer(2)]],
                                       uint2 gid [[thread_position_in_grid]]) {
    if (int(gid.x) >= params.size / 2 || int(gid.y) >= params.size) {
        return;
    }
    const int butterfly = int(gid.x);
    const int group = butterfly / params.halfSize;
    const int k = butterfly % params.halfSize;
    const int base = group * params.stageSize;
    const int evenIndex = base + k;
    const int oddIndex = evenIndex + params.halfSize;
    const float angle = -2.0f * kLensDiffPi * float(k) / float(params.stageSize);
    const float2 twiddle = float2(cos(angle), sin(angle));
    const uint rowBase = gid.y * uint(params.size);
    const float2 u = src[rowBase + uint(evenIndex)];
    const float2 v = complexMul(src[rowBase + uint(oddIndex)], twiddle);
    dst[rowBase + uint(evenIndex)] = u + v;
    dst[rowBase + uint(oddIndex)] = u - v;
}

kernel void lensDiffBitReverseColumnsKernel(device const float2* src [[buffer(0)]],
                                            device float2* dst [[buffer(1)]],
                                            constant FftParamsGpu& params [[buffer(2)]],
                                            uint2 gid [[thread_position_in_grid]]) {
    if (int(gid.x) >= params.size || int(gid.y) >= params.size) {
        return;
    }
    const uint reversed = bitReverseGpu(gid.y, uint(params.log2Size));
    dst[reversed * uint(params.size) + gid.x] = src[gid.y * uint(params.size) + gid.x];
}

kernel void lensDiffFftColumnsStageKernel(device const float2* src [[buffer(0)]],
                                          device float2* dst [[buffer(1)]],
                                          constant FftStageParamsGpu& params [[buffer(2)]],
                                          uint2 gid [[thread_position_in_grid]]) {
    if (int(gid.x) >= params.size || int(gid.y) >= params.size / 2) {
        return;
    }
    const int butterfly = int(gid.y);
    const int group = butterfly / params.halfSize;
    const int k = butterfly % params.halfSize;
    const int base = group * params.stageSize;
    const int evenIndex = base + k;
    const int oddIndex = evenIndex + params.halfSize;
    const float angle = -2.0f * kLensDiffPi * float(k) / float(params.stageSize);
    const float2 twiddle = float2(cos(angle), sin(angle));
    const uint x = gid.x;
    const uint evenOffset = uint(evenIndex) * uint(params.size) + x;
    const uint oddOffset = uint(oddIndex) * uint(params.size) + x;
    const float2 u = src[evenOffset];
    const float2 v = complexMul(src[oddOffset], twiddle);
    dst[evenOffset] = u + v;
    dst[oddOffset] = u - v;
}

kernel void lensDiffExtractShiftedIntensityKernel(device const float2* spectrum [[buffer(0)]],
                                                  device float* out [[buffer(1)]],
                                                  constant FftParamsGpu& params [[buffer(2)]],
                                                  uint2 gid [[thread_position_in_grid]]) {
    if (int(gid.x) >= params.size || int(gid.y) >= params.size) {
        return;
    }
    const uint halfOffset = uint(params.size / 2);
    const uint sx = (gid.x + halfOffset) % uint(params.size);
    const uint sy = (gid.y + halfOffset) % uint(params.size);
    const float2 value = spectrum[sy * uint(params.size) + sx];
    out[gid.y * uint(params.size) + gid.x] = dot(value, value);
}

kernel void lensDiffTransposeComplexKernel(device const float2* src [[buffer(0)]],
                                           device float2* dst [[buffer(1)]],
                                           constant FftParamsGpu& params [[buffer(2)]],
                                           uint2 gid [[thread_position_in_grid]]) {
    if (int(gid.x) >= params.size || int(gid.y) >= params.size) {
        return;
    }
    dst[gid.x * uint(params.size) + gid.y] = src[gid.y * uint(params.size) + gid.x];
}

kernel void lensDiffTransposeComplexStackKernel(device const float2* src [[buffer(0)]],
                                                device float2* dst [[buffer(1)]],
                                                constant FftImageParamsGpu& params [[buffer(2)]],
                                                uint2 gid [[thread_position_in_grid]]) {
    if (int(gid.x) >= params.paddedWidth || int(gid.y) >= params.paddedHeight * params.batchCount) {
        return;
    }
    const int batchIndex = int(gid.y) / params.paddedHeight;
    const int localY = int(gid.y) - batchIndex * params.paddedHeight;
    const uint srcIndex = uint(batchIndex * params.batchStride + localY * params.paddedWidth + int(gid.x));
    const uint dstIndex = uint(batchIndex * params.batchStride + int(gid.x) * params.paddedHeight + localY);
    dst[dstIndex] = src[srcIndex];
}

kernel void lensDiffBitReverseBatchedKernel(device const float2* src [[buffer(0)]],
                                            device float2* dst [[buffer(1)]],
                                            constant BatchFftParamsGpu& params [[buffer(2)]],
                                            uint2 gid [[thread_position_in_grid]]) {
    if (int(gid.x) >= params.length || int(gid.y) >= params.batchCount) {
        return;
    }
    const uint reversed = bitReverseGpu(gid.x, uint(params.log2Length));
    dst[gid.y * uint(params.batchStride) + reversed] = src[gid.y * uint(params.batchStride) + gid.x];
}

kernel void lensDiffFftBatchedStageKernel(device const float2* src [[buffer(0)]],
                                          device float2* dst [[buffer(1)]],
                                          constant BatchFftStageParamsGpu& params [[buffer(2)]],
                                          uint2 gid [[thread_position_in_grid]]) {
    if (int(gid.x) >= params.length / 2 || int(gid.y) >= params.batchCount) {
        return;
    }
    const int butterfly = int(gid.x);
    const int group = butterfly / params.halfSize;
    const int k = butterfly % params.halfSize;
    const int base = group * params.stageSize;
    const int evenIndex = base + k;
    const int oddIndex = evenIndex + params.halfSize;
    const float angle = (params.inverse != 0 ? 2.0f : -2.0f) * kLensDiffPi * float(k) / float(params.stageSize);
    const float2 twiddle = float2(cos(angle), sin(angle));
    const uint batchBase = gid.y * uint(params.batchStride);
    const float2 u = src[batchBase + uint(evenIndex)];
    const float2 v = complexMul(src[batchBase + uint(oddIndex)], twiddle);
    dst[batchBase + uint(evenIndex)] = u + v;
    dst[batchBase + uint(oddIndex)] = u - v;
}

kernel void lensDiffScaleComplexBatchedKernel(device float2* values [[buffer(0)]],
                                              constant BatchFftParamsGpu& params [[buffer(1)]],
                                              uint2 gid [[thread_position_in_grid]]) {
    if (int(gid.x) >= params.length || int(gid.y) >= params.batchCount) {
        return;
    }
    const float scale = 1.0f / max(float(params.length), 1.0f);
    values[gid.y * uint(params.batchStride) + gid.x] *= scale;
}

kernel void lensDiffCopyComplexBatchedKernel(device const float2* src [[buffer(0)]],
                                             device float2* dst [[buffer(1)]],
                                             constant BatchFftParamsGpu& params [[buffer(2)]],
                                             uint2 gid [[thread_position_in_grid]]) {
    if (int(gid.x) >= params.length || int(gid.y) >= params.batchCount) {
        return;
    }
    const uint index = gid.y * uint(params.batchStride) + gid.x;
    dst[index] = src[index];
}

kernel void lensDiffBuildBluesteinChirpKernel(device float2* out [[buffer(0)]],
                                              constant BluesteinParamsGpu& params [[buffer(1)]],
                                              uint gid [[thread_position_in_grid]]) {
    if (int(gid) >= params.convolutionLength) {
        return;
    }
    out[gid] = float2(0.0f, 0.0f);
    if (int(gid) < params.signalLength) {
        const float k = float(gid);
        const float angle = kLensDiffPi * (k * k) / float(params.signalLength);
        const float2 chirp = float2(cos(angle), sin(angle));
        out[gid] = chirp;
        if (gid != 0u) {
            out[uint(params.convolutionLength) - gid] = chirp;
        }
    }
}

kernel void lensDiffBuildBluesteinInputKernel(device const float2* src [[buffer(0)]],
                                              device float2* dst [[buffer(1)]],
                                              constant BluesteinParamsGpu& params [[buffer(2)]],
                                              uint2 gid [[thread_position_in_grid]]) {
    if (int(gid.x) >= params.convolutionLength || int(gid.y) >= params.batchCount) {
        return;
    }
    const uint index = gid.y * uint(params.convolutionLength) + gid.x;
    dst[index] = float2(0.0f, 0.0f);
    if (int(gid.x) >= params.signalLength) {
        return;
    }
    const float k = float(gid.x);
    const float angle = -kLensDiffPi * (k * k) / float(params.signalLength);
    const float2 chirp = float2(cos(angle), sin(angle));
    dst[index] = complexMul(src[gid.y * uint(params.signalLength) + gid.x], chirp);
}

kernel void lensDiffMultiplyBluesteinSpectraKernel(device const float2* lhs [[buffer(0)]],
                                                   device const float2* rhs [[buffer(1)]],
                                                   device float2* dst [[buffer(2)]],
                                                   constant BluesteinParamsGpu& params [[buffer(3)]],
                                                   uint2 gid [[thread_position_in_grid]]) {
    if (int(gid.x) >= params.convolutionLength || int(gid.y) >= params.batchCount) {
        return;
    }
    const uint index = gid.y * uint(params.convolutionLength) + gid.x;
    dst[index] = complexMul(lhs[index], rhs[gid.x]);
}

kernel void lensDiffExtractBluesteinOutputKernel(device const float2* src [[buffer(0)]],
                                                 device float2* dst [[buffer(1)]],
                                                 constant BluesteinParamsGpu& params [[buffer(2)]],
                                                 uint2 gid [[thread_position_in_grid]]) {
    if (int(gid.x) >= params.signalLength || int(gid.y) >= params.batchCount) {
        return;
    }
    const float k = float(gid.x);
    const float angle = -kLensDiffPi * (k * k) / float(params.signalLength);
    const float2 chirp = float2(cos(angle), sin(angle));
    const uint srcIndex = gid.y * uint(params.convolutionLength) + gid.x;
    const uint dstIndex = gid.y * uint(params.signalLength) + gid.x;
    dst[dstIndex] = complexMul(src[srcIndex], chirp);
}

kernel void lensDiffDecodeSourceKernel(device const float* src [[buffer(0)]],
                                       device float4* linearSrc [[buffer(1)]],
                                       constant DecodeParamsGpu& params [[buffer(2)]],
                                       uint2 gid [[thread_position_in_grid]]) {
    if (int(gid.x) >= params.srcWidth || int(gid.y) >= params.srcHeight) {
        return;
    }
    const uint index = gid.y * uint(params.srcWidth) + gid.x;
    const float4 raw = loadSourcePixel(src, params.srcRowFloats, params.srcWidth, params.srcHeight, int(gid.x), int(gid.y));
    linearSrc[index] = float4(
        decodeChannel(raw.x, params.inputTransfer),
        decodeChannel(raw.y, params.inputTransfer),
        decodeChannel(raw.z, params.inputTransfer),
        raw.w);
}

kernel void lensDiffResampleRgbaKernel(device const float4* src [[buffer(0)]],
                                       device float4* dst [[buffer(1)]],
                                       constant ResampleParamsGpu& params [[buffer(2)]],
                                       uint2 gid [[thread_position_in_grid]]) {
    if (int(gid.x) >= params.dstWidth || int(gid.y) >= params.dstHeight) {
        return;
    }
    const float scaleX = float(params.srcWidth) / float(max(1, params.dstWidth));
    const float scaleY = float(params.srcHeight) / float(max(1, params.dstHeight));
    const float sx = (float(gid.x) + 0.5f) * scaleX - 0.5f;
    const float sy = (float(gid.y) + 0.5f) * scaleY - 0.5f;
    dst[gid.y * uint(params.dstWidth) + gid.x] = sampleRgbaBilinear(src, params.srcWidth, params.srcHeight, sx, sy);
}

kernel void lensDiffResampleGrayKernel(device const float* src [[buffer(0)]],
                                       device float* dst [[buffer(1)]],
                                       constant ResampleParamsGpu& params [[buffer(2)]],
                                       uint2 gid [[thread_position_in_grid]]) {
    if (int(gid.x) >= params.dstWidth || int(gid.y) >= params.dstHeight) {
        return;
    }
    const float scaleX = float(params.srcWidth) / float(max(1, params.dstWidth));
    const float scaleY = float(params.srcHeight) / float(max(1, params.dstHeight));
    const float sx = (float(gid.x) + 0.5f) * scaleX - 0.5f;
    const float sy = (float(gid.y) + 0.5f) * scaleY - 0.5f;
    dst[gid.y * uint(params.dstWidth) + gid.x] = samplePlaneBilinear(src, params.srcWidth, params.srcHeight, sx, sy);
}

kernel void lensDiffPrepareFromLinearKernel(device const float4* linearSrc [[buffer(0)]],
                                            device float4* redistributed [[buffer(1)]],
                                            device float* driver [[buffer(2)]],
                                            device float* mask [[buffer(3)]],
                                            constant PrepareParamsGpu& params [[buffer(4)]],
                                            uint2 gid [[thread_position_in_grid]]) {
    if (int(gid.x) >= params.width || int(gid.y) >= params.height) {
        return;
    }

    const uint index = gid.y * uint(params.width) + gid.x;
    const float4 linearSrcPixel = linearSrc[index];
    const float3 linear = linearSrcPixel.xyz;
    const float signal = params.extractionMode == 1 ? safeLuma(linear) : max(max(linear.x, linear.y), linear.z);
    float gate = 0.0f;
    if (signal > 0.0f) {
        const float stops = log2(max(signal, 1e-6f) / kGray18);
        const float edge0 = params.threshold - params.softnessStops * 0.5f;
        const float edge1 = params.threshold + params.softnessStops * 0.5f;
        const float t = saturateSafe((stops - edge0) / max(edge1 - edge0, 1e-4f));
        gate = t * t * (3.0f - 2.0f * t);
    }

    const float thresholdLinear = kGray18 * exp2(params.threshold);
    const float maxRgb = max(max(linear.x, linear.y), linear.z);
    const float pointBoost = 1.0f + params.pointEmphasis * max(0.0f, maxRgb / max(thresholdLinear, 1e-4f) - 1.0f);
    const float finalMask = saturateSafe(gate * pointBoost);
    const float redistributionScale = 1.0f - clamp(params.corePreserve, 0.0f, 1.0f);
    const float m = finalMask * redistributionScale;

    mask[index] = finalMask;
    redistributed[index] = float4(linear * m, linearSrcPixel.w);
    driver[index] = signal * m;
}

kernel void lensDiffPrepareKernel(device const float* src [[buffer(0)]],
                                  device float4* linearSrc [[buffer(1)]],
                                  device float4* redistributed [[buffer(2)]],
                                  device float* driver [[buffer(3)]],
                                  device float* mask [[buffer(4)]],
                                  constant PrepareParamsGpu& params [[buffer(5)]],
                                  uint2 gid [[thread_position_in_grid]]) {
    if (int(gid.x) >= params.width || int(gid.y) >= params.height) {
        return;
    }

    const uint index = gid.y * uint(params.width) + gid.x;
    const float4 raw = loadSourcePixel(src, 0u, params.width, params.height, int(gid.x), int(gid.y));
    const float3 linear = raw.xyz;
    linearSrc[index] = raw;

    const float signal = params.extractionMode == 1 ? safeLuma(linear) : max(max(linear.x, linear.y), linear.z);
    float gate = 0.0f;
    if (signal > 0.0f) {
        const float stops = log2(max(signal, 1e-6f) / kGray18);
        const float edge0 = params.threshold - params.softnessStops * 0.5f;
        const float edge1 = params.threshold + params.softnessStops * 0.5f;
        const float t = saturateSafe((stops - edge0) / max(edge1 - edge0, 1e-4f));
        gate = t * t * (3.0f - 2.0f * t);
    }

    const float thresholdLinear = kGray18 * exp2(params.threshold);
    const float maxRgb = max(max(linear.x, linear.y), linear.z);
    const float pointBoost = 1.0f + params.pointEmphasis * max(0.0f, maxRgb / max(thresholdLinear, 1e-4f) - 1.0f);
    const float finalMask = saturateSafe(gate * pointBoost);
    const float redistributionScale = 1.0f - clamp(params.corePreserve, 0.0f, 1.0f);
    const float m = finalMask * redistributionScale;

    mask[index] = finalMask;
    redistributed[index] = float4(linear * m, raw.w);
    driver[index] = signal * m;
}

// Fused decodeSource + prepareFromLinear for the native (non-resampled)
// working resolution: one read of the packed source writes the decoded
// linear image, the redistributed RGB, the scalar driver and the mask.
kernel void lensDiffDecodeAndPrepareKernel(device const float* src [[buffer(0)]],
                                           device float4* linearSrc [[buffer(1)]],
                                           device float4* redistributed [[buffer(2)]],
                                           device float* driver [[buffer(3)]],
                                           device float* mask [[buffer(4)]],
                                           constant DecodeParamsGpu& decodeParams [[buffer(5)]],
                                           constant PrepareParamsGpu& params [[buffer(6)]],
                                           uint2 gid [[thread_position_in_grid]]) {
    if (int(gid.x) >= params.width || int(gid.y) >= params.height) {
        return;
    }
    const uint index = gid.y * uint(params.width) + gid.x;
    const float4 raw = loadSourcePixel(src, decodeParams.srcRowFloats, decodeParams.srcWidth, decodeParams.srcHeight,
                                       int(gid.x), int(gid.y));
    const float3 linear = float3(decodeChannel(raw.x, decodeParams.inputTransfer),
                                 decodeChannel(raw.y, decodeParams.inputTransfer),
                                 decodeChannel(raw.z, decodeParams.inputTransfer));
    linearSrc[index] = float4(linear, raw.w);

    const float signal = params.extractionMode == 1 ? safeLuma(linear) : max(max(linear.x, linear.y), linear.z);
    float gate = 0.0f;
    if (signal > 0.0f) {
        const float stops = log2(max(signal, 1e-6f) / kGray18);
        const float edge0 = params.threshold - params.softnessStops * 0.5f;
        const float edge1 = params.threshold + params.softnessStops * 0.5f;
        const float t = saturateSafe((stops - edge0) / max(edge1 - edge0, 1e-4f));
        gate = t * t * (3.0f - 2.0f * t);
    }

    const float thresholdLinear = kGray18 * exp2(params.threshold);
    const float maxRgb = max(max(linear.x, linear.y), linear.z);
    const float pointBoost = 1.0f + params.pointEmphasis * max(0.0f, maxRgb / max(thresholdLinear, 1e-4f) - 1.0f);
    const float finalMask = saturateSafe(gate * pointBoost);
    const float redistributionScale = 1.0f - clamp(params.corePreserve, 0.0f, 1.0f);
    const float m = finalMask * redistributionScale;

    mask[index] = finalMask;
    redistributed[index] = float4(linear * m, raw.w);
    driver[index] = signal * m;
}

kernel void lensDiffPadPlaneToComplexKernel(device const float* src [[buffer(0)]],
                                            device float2* dst [[buffer(1)]],
                                            constant FftImageParamsGpu& params [[buffer(2)]],
                                            uint2 gid [[thread_position_in_grid]]) {
    if (int(gid.x) >= params.paddedWidth || int(gid.y) >= params.paddedHeight) {
        return;
    }
    const uint index = gid.y * uint(params.paddedWidth) + gid.x;
    float value = 0.0f;
    if (int(gid.x) < params.width && int(gid.y) < params.height) {
        value = src[gid.y * uint(params.width) + gid.x];
    }
    dst[index] = float2(value, 0.0f);
}

kernel void lensDiffPadRgbChannelToComplexKernel(device const float4* src [[buffer(0)]],
                                                 device float2* dst [[buffer(1)]],
                                                 constant FftImageParamsGpu& params [[buffer(2)]],
                                                 uint2 gid [[thread_position_in_grid]]) {
    if (int(gid.x) >= params.paddedWidth || int(gid.y) >= params.paddedHeight) {
        return;
    }
    const uint index = gid.y * uint(params.paddedWidth) + gid.x;
    float value = 0.0f;
    if (int(gid.x) < params.width && int(gid.y) < params.height) {
        const float4 pixel = src[gid.y * uint(params.width) + gid.x];
        switch (params.channelIndex) {
            case 1: value = pixel.y; break;
            case 2: value = pixel.z; break;
            default: value = pixel.x; break;
        }
    }
    dst[index] = float2(value, 0.0f);
}

kernel void lensDiffPadRgbToComplexStackKernel(device const float4* src [[buffer(0)]],
                                               device float2* dst [[buffer(1)]],
                                               constant FftImageParamsGpu& params [[buffer(2)]],
                                               uint2 gid [[thread_position_in_grid]]) {
    if (int(gid.x) >= params.paddedWidth || int(gid.y) >= params.paddedHeight * params.batchCount) {
        return;
    }
    const int batchIndex = int(gid.y) / params.paddedHeight;
    const int localY = int(gid.y) - batchIndex * params.paddedHeight;
    const uint index = uint(batchIndex * params.batchStride + localY * params.paddedWidth + int(gid.x));
    float value = 0.0f;
    if (int(gid.x) < params.width && localY < params.height) {
        const float4 pixel = src[uint(localY) * uint(params.width) + gid.x];
        switch (batchIndex) {
            case 1: value = pixel.y; break;
            case 2: value = pixel.z; break;
            default: value = pixel.x; break;
        }
    }
    dst[index] = float2(value, 0.0f);
}

kernel void lensDiffScatterKernelToComplexKernel(device const float* kernelValues [[buffer(0)]],
                                                 device float2* dst [[buffer(1)]],
                                                 constant FftImageParamsGpu& params [[buffer(2)]],
                                                 uint2 gid [[thread_position_in_grid]]) {
    if (int(gid.x) >= params.kernelSize || int(gid.y) >= params.kernelSize) {
        return;
    }
    const int radius = params.kernelSize / 2;
    const int dx = (int(gid.x) - radius + params.paddedWidth) % params.paddedWidth;
    const int dy = (int(gid.y) - radius + params.paddedHeight) % params.paddedHeight;
    dst[uint(dy) * uint(params.paddedWidth) + uint(dx)] =
        float2(kernelValues[gid.y * uint(params.kernelSize) + gid.x], 0.0f);
}

kernel void lensDiffMultiplyComplexKernel(device const float2* lhs [[buffer(0)]],
                                          device const float2* rhs [[buffer(1)]],
                                          device float2* dst [[buffer(2)]],
                                          uint gid [[thread_position_in_grid]]) {
    dst[gid] = complexMul(lhs[gid], rhs[gid]);
}

kernel void lensDiffMultiplyComplexBroadcastKernel(device const float2* lhs [[buffer(0)]],
                                                   device const float2* rhs [[buffer(1)]],
                                                   device float2* dst [[buffer(2)]],
                                                   constant BatchFftParamsGpu& params [[buffer(3)]],
                                                   uint2 gid [[thread_position_in_grid]]) {
    if (int(gid.x) >= params.length || int(gid.y) >= params.batchCount) {
        return;
    }
    const uint batchBase = gid.y * uint(params.batchStride);
    const uint index = batchBase + gid.x;
    dst[index] = complexMul(lhs[index], rhs[gid.x]);
}

kernel void lensDiffMultiplyComplexPairsStackKernel(device const float2* lhs [[buffer(0)]],
                                                    device const float2* rhs [[buffer(1)]],
                                                    device float2* dst [[buffer(2)]],
                                                    constant BatchFftParamsGpu& params [[buffer(3)]],
                                                    uint2 gid [[thread_position_in_grid]]) {
    if (int(gid.x) >= params.length || int(gid.y) >= params.batchCount) {
        return;
    }
    const uint batchBase = gid.y * uint(params.batchStride);
    const uint index = batchBase + gid.x;
    dst[index] = complexMul(lhs[index], rhs[index]);
}

// Shared-driver multiply: each thread loads its driver element once
// and loops over the kernel slices instead of re-reading the driver
// once per slice.
kernel void lensDiffMultiplySharedDriverStackKernel(device const float2* driver [[buffer(0)]],
                                                    device const float2* kernelStack [[buffer(1)]],
                                                    device float2* dst [[buffer(2)]],
                                                    constant BatchFftParamsGpu& params [[buffer(3)]],
                                                    uint gid [[thread_position_in_grid]]) {
    if (int(gid) >= params.length) {
        return;
    }
    const float2 d = driver[gid];
    for (int s = 0; s < params.batchCount; ++s) {
        const uint offset = uint(s) * uint(params.batchStride) + gid;
        dst[offset] = complexMul(kernelStack[offset], d);
    }
}

kernel void lensDiffReplicateComplexStackKernel(device const float2* src [[buffer(0)]],
                                                device float2* dst [[buffer(1)]],
                                                constant ReplicateComplexParamsGpu& params [[buffer(2)]],
                                                uint2 gid [[thread_position_in_grid]]) {
    if (int(gid.x) >= params.length || int(gid.y) >= params.dstBatchCount) {
        return;
    }
    const int srcBatch = params.srcBatchCount > 0 ? (int(gid.y) % params.srcBatchCount) : 0;
    const uint srcIndex = uint(srcBatch * params.srcStride) + gid.x;
    const uint dstIndex = uint(int(gid.y) * params.dstStride) + gid.x;
    dst[dstIndex] = src[srcIndex];
}

// VkFFT R2C: pad a real plane into a strided real buffer (row pitch
// paddedWidth + 2 floats) so a VkFFT R2C append can transform it in
// place, and scatter a kernel into the same layout.
kernel void lensDiffPadPlaneToRealStrideKernel(device const float* src [[buffer(0)]],
                                               device float* dst [[buffer(1)]],
                                               constant R2CParamsGpu& params [[buffer(2)]],
                                               uint2 gid [[thread_position_in_grid]]) {
    if (int(gid.x) >= params.rowStrideFloats || int(gid.y) >= params.paddedHeight) {
        return;
    }
    dst[uint(gid.y) * uint(params.rowStrideFloats) + gid.x] =
        (int(gid.x) < params.paddedWidth && int(gid.x) < params.width && int(gid.y) < params.height)
            ? src[uint(gid.y) * uint(params.width) + gid.x]
            : 0.0f;
}

kernel void lensDiffScatterKernelToRealStrideKernel(device const float* kernelValues [[buffer(0)]],
                                                    device float* dst [[buffer(1)]],
                                                    constant R2CParamsGpu& params [[buffer(2)]],
                                                    uint2 gid [[thread_position_in_grid]]) {
    if (int(gid.x) >= params.kernelSize || int(gid.y) >= params.kernelSize) {
        return;
    }
    const int radius = params.kernelSize / 2;
    const int dx = (int(gid.x) - radius + params.paddedWidth) % params.paddedWidth;
    const int dy = (int(gid.y) - radius + params.paddedHeight) % params.paddedHeight;
    dst[uint(dy) * uint(params.rowStrideFloats) + uint(dx)] =
        kernelValues[uint(gid.y) * uint(params.kernelSize) + gid.x];
}

// Copy half-width complex rows between the contiguous halfCount
// layout (row pitch 2 * halfWidth floats) and the VkFFT R2C layout
// (row pitch paddedWidth + 2 floats).
kernel void lensDiffRepackHalfSpectrumKernel(device const float* src [[buffer(0)]],
                                             device float* dst [[buffer(1)]],
                                             constant R2CParamsGpu& params [[buffer(2)]],
                                             uint2 gid [[thread_position_in_grid]]) {
    if (int(gid.x) >= params.halfWidth || int(gid.y) >= params.paddedHeight) {
        return;
    }
    const uint srcIndex = uint(gid.y) * uint(params.halfWidth * 2) + uint(gid.x) * 2u;
    const uint dstIndex = uint(gid.y) * uint(params.rowStrideFloats) + uint(gid.x) * 2u;
    dst[dstIndex] = src[srcIndex];
    dst[dstIndex + 1] = src[srcIndex + 1];
}

kernel void lensDiffUnrepackHalfSpectrumKernel(device const float* src [[buffer(0)]],
                                               device float* dst [[buffer(1)]],
                                               constant R2CParamsGpu& params [[buffer(2)]],
                                               uint2 gid [[thread_position_in_grid]]) {
    if (int(gid.x) >= params.halfWidth || int(gid.y) >= params.paddedHeight) {
        return;
    }
    const uint srcIndex = uint(gid.y) * uint(params.rowStrideFloats) + uint(gid.x) * 2u;
    const uint dstIndex = uint(gid.y) * uint(params.halfWidth * 2) + uint(gid.x) * 2u;
    dst[dstIndex] = src[srcIndex];
    dst[dstIndex + 1] = src[srcIndex + 1];
}

// After an inverse R2C, extract one frame-sized, 1/N-clamped plane
// from a strided padded real row layout.
// Mono RGB R2C path: pad RGB into a slice-major VkFFT R2C work stack
// (row pitch paddedWidth + 2 floats), multiply all three slices by the
// shared monochrome kernel spectrum in place, then extract clamped RGBA
// straight out of the padded inverse stack.
kernel void lensDiffPadRgbToRealStrideStackKernel(device const float4* src [[buffer(0)]],
                                                  device float* dst [[buffer(1)]],
                                                  constant RgbR2CParamsGpu& params [[buffer(2)]],
                                                  uint2 gid [[thread_position_in_grid]]) {
    if (int(gid.x) >= params.rowStrideFloats || int(gid.y) >= params.paddedHeight * 3) {
        return;
    }
    const int slice = int(gid.y) / params.paddedHeight;
    const int y = int(gid.y) - slice * params.paddedHeight;
    float value = 0.0f;
    if (int(gid.x) < params.paddedWidth && int(gid.x) < params.width && y < params.height) {
        const float4 pixel = src[uint(y) * uint(params.width) + gid.x];
        value = slice == 0 ? pixel.x : (slice == 1 ? pixel.y : pixel.z);
    }
    const uint sliceStride = uint(params.sliceStrideFloats);
    dst[uint(slice) * sliceStride + uint(y) * uint(params.rowStrideFloats) + gid.x] = value;
}

kernel void lensDiffMultiplySharedKernelOverStackKernel(device const float2* kernelSpec [[buffer(0)]],
                                                        device float2* data [[buffer(1)]],
                                                        constant BatchFftParamsGpu& params [[buffer(2)]],
                                                        uint gid [[thread_position_in_grid]]) {
    if (int(gid) >= params.length) {
        return;
    }
    const float2 k = kernelSpec[gid];
    for (int s = 0; s < params.batchCount; ++s) {
        const uint offset = uint(s) * uint(params.batchStride) + gid;
        data[offset] = complexMul(k, data[offset]);
    }
}

kernel void lensDiffExtractClampRgbR2CStackKernel(device const float* workStack [[buffer(0)]],
                                                 device float4* dst [[buffer(1)]],
                                                 constant RgbR2CParamsGpu& params [[buffer(2)]],
                                                 uint2 gid [[thread_position_in_grid]]) {
    if (int(gid.x) >= params.width || int(gid.y) >= params.height) {
        return;
    }
    const uint index = gid.y * uint(params.width) + gid.x;
    const uint base = gid.y * uint(params.rowStrideFloats) + gid.x;
    const uint sliceStride = uint(params.sliceStrideFloats);
    float3 rgb = float3(max(0.0f, workStack[base] * params.scale),
                        max(0.0f, workStack[base + sliceStride] * params.scale),
                        max(0.0f, workStack[base + 2u * sliceStride] * params.scale));
    if (params.shoulder > 0.0f) {
        rgb.x = softShoulderSafe(rgb.x, params.shoulder);
        rgb.y = softShoulderSafe(rgb.y, params.shoulder);
        rgb.z = softShoulderSafe(rgb.z, params.shoulder);
    }
    dst[index] = float4(rgb, 1.0f);
}

kernel void lensDiffExtractClampR2CPlaneKernel(device const float* src [[buffer(0)]],
                                               device float* dst [[buffer(1)]],
                                               constant R2CParamsGpu& params [[buffer(2)]],
                                               uint2 gid [[thread_position_in_grid]]) {
    if (int(gid.x) >= params.width || int(gid.y) >= params.height) {
        return;
    }
    dst[uint(gid.y) * uint(params.width) + gid.x] = max(
        0.0f, src[uint(gid.y) * uint(params.rowStrideFloats) + gid.x] * params.scale);
}

kernel void lensDiffExtractRealPlaneKernel(device const float2* spectrum [[buffer(0)]],
                                           device float* dst [[buffer(1)]],
                                           constant FftImageParamsGpu& params [[buffer(2)]],
                                           uint2 gid [[thread_position_in_grid]]) {
    if (int(gid.x) >= params.width || int(gid.y) >= params.height) {
        return;
    }
    const uint srcIndex = gid.y * uint(params.paddedWidth) + gid.x;
    const uint dstIndex = gid.y * uint(params.width) + gid.x;
    const float scale = 1.0f / max(float(params.batchStride), 1.0f);
    dst[dstIndex] = max(0.0f, spectrum[srcIndex].x * scale);
}

kernel void lensDiffPackPlanesToRgbaKernel(device const float* rPlane [[buffer(0)]],
                                           device const float* gPlane [[buffer(1)]],
                                           device const float* bPlane [[buffer(2)]],
                                           device float4* dst [[buffer(3)]],
                                           constant FftImageParamsGpu& params [[buffer(4)]],
                                           uint2 gid [[thread_position_in_grid]]) {
    if (int(gid.x) >= params.width || int(gid.y) >= params.height) {
        return;
    }
    const uint index = gid.y * uint(params.width) + gid.x;
    dst[index] = float4(max(rPlane[index], 0.0f), max(gPlane[index], 0.0f), max(bPlane[index], 0.0f), 1.0f);
}

kernel void lensDiffPackPlaneTripletsToRgbaStackKernel(device const float* planeStack [[buffer(0)]],
                                                       device float4* dst [[buffer(1)]],
                                                       constant StackImageParamsGpu& params [[buffer(2)]],
                                                       uint2 gid [[thread_position_in_grid]]) {
    if (int(gid.x) >= params.width || int(gid.y) >= params.height * params.stackDepth) {
        return;
    }
    const int stackIndex = int(gid.y) / params.height;
    const int localY = int(gid.y) - stackIndex * params.height;
    const uint pixelIndex = uint(localY * params.width + int(gid.x));
    const uint sliceBase = uint(stackIndex * 3 * params.planeStride);
    const float r = planeStack[sliceBase + pixelIndex];
    const float g = planeStack[sliceBase + uint(params.planeStride) + pixelIndex];
    const float b = planeStack[sliceBase + uint(params.planeStride * 2) + pixelIndex];
    dst[uint(stackIndex * params.planeStride) + pixelIndex] = float4(max(r, 0.0f), max(g, 0.0f), max(b, 0.0f), 1.0f);
}

kernel void lensDiffConvolveRgbKernel(device const float4* src [[buffer(0)]],
                                      device const float* kernelValues [[buffer(1)]],
                                      device float4* dst [[buffer(2)]],
                                      constant ConvolutionParamsGpu& params [[buffer(3)]],
                                      uint2 gid [[thread_position_in_grid]]) {
    if (int(gid.x) >= params.width || int(gid.y) >= params.height) {
        return;
    }

    float3 accum = float3(0.0f);
    for (int ky = 0; ky < params.kernelSize; ++ky) {
        const int sy = int(gid.y) + ky - params.kernelRadius;
        if (sy < 0 || sy >= params.height) {
            continue;
        }
        for (int kx = 0; kx < params.kernelSize; ++kx) {
            const int sx = int(gid.x) + kx - params.kernelRadius;
            if (sx < 0 || sx >= params.width) {
                continue;
            }
            const float weight = kernelValues[uint(ky * params.kernelSize + kx)];
            const float4 sample = src[uint(sy * params.width + sx)];
            accum += sample.xyz * weight;
        }
    }
    dst[gid.y * uint(params.width) + gid.x] = float4(max(accum, float3(0.0f)), 1.0f);
}

kernel void lensDiffConvolveScalarKernel(device const float* src [[buffer(0)]],
                                         device const float* kernelValues [[buffer(1)]],
                                         device float* dst [[buffer(2)]],
                                         constant ConvolutionParamsGpu& params [[buffer(3)]],
                                         uint2 gid [[thread_position_in_grid]]) {
    if (int(gid.x) >= params.width || int(gid.y) >= params.height) {
        return;
    }

    float accum = 0.0f;
    for (int ky = 0; ky < params.kernelSize; ++ky) {
        const int sy = int(gid.y) + ky - params.kernelRadius;
        if (sy < 0 || sy >= params.height) {
            continue;
        }
        for (int kx = 0; kx < params.kernelSize; ++kx) {
            const int sx = int(gid.x) + kx - params.kernelRadius;
            if (sx < 0 || sx >= params.width) {
                continue;
            }
            const float weight = kernelValues[uint(ky * params.kernelSize + kx)];
            accum += src[uint(sy * params.width + sx)] * weight;
        }
    }
    dst[gid.y * uint(params.width) + gid.x] = max(accum, 0.0f);
}

kernel void lensDiffApplyShoulderKernel(device float4* image [[buffer(0)]],
                                        constant ShoulderParamsGpu& params [[buffer(1)]],
                                        uint2 gid [[thread_position_in_grid]]) {
    if (int(gid.x) >= params.width || int(gid.y) >= params.height) {
        return;
    }
    const uint index = gid.y * uint(params.width) + gid.x;
    float4 pixel = image[index];
    pixel.x = softShoulderSafe(pixel.x, params.shoulder);
    pixel.y = softShoulderSafe(pixel.y, params.shoulder);
    pixel.z = softShoulderSafe(pixel.z, params.shoulder);
    image[index] = pixel;
}

kernel void lensDiffApplyShoulderStackKernel(device float4* image [[buffer(0)]],
                                             constant StackImageParamsGpu& stackParams [[buffer(1)]],
                                             constant ShoulderParamsGpu& params [[buffer(2)]],
                                             uint2 gid [[thread_position_in_grid]]) {
    if (int(gid.x) >= stackParams.width || int(gid.y) >= stackParams.height * stackParams.stackDepth) {
        return;
    }
    const int stackIndex = int(gid.y) / stackParams.height;
    const int localY = int(gid.y) - stackIndex * stackParams.height;
    const uint index = uint(stackIndex * stackParams.planeStride + localY * stackParams.width + int(gid.x));
    float4 pixel = image[index];
    pixel.x = softShoulderSafe(pixel.x, params.shoulder);
    pixel.y = softShoulderSafe(pixel.y, params.shoulder);
    pixel.z = softShoulderSafe(pixel.z, params.shoulder);
    image[index] = pixel;
}

kernel void lensDiffCombineKernel(device const float4* core [[buffer(0)]],
                                  device const float4* structure [[buffer(1)]],
                                  device float4* effect [[buffer(2)]],
                                  constant CombineParamsGpu& params [[buffer(3)]],
                                  uint2 gid [[thread_position_in_grid]]) {
    if (int(gid.x) >= params.width || int(gid.y) >= params.height) {
        return;
    }
    const uint index = gid.y * uint(params.width) + gid.x;
    const float3 rgb = core[index].xyz * max(0.0f, params.coreGain) +
                       structure[index].xyz * max(0.0f, params.structureGain);
    effect[index] = float4(max(rgb, float3(0.0f)), 1.0f);
}

kernel void lensDiffCombineStackKernel(device const float4* core [[buffer(0)]],
                                       device const float4* structure [[buffer(1)]],
                                       device float4* effect [[buffer(2)]],
                                       constant StackImageParamsGpu& stackParams [[buffer(3)]],
                                       constant CombineParamsGpu& params [[buffer(4)]],
                                       uint2 gid [[thread_position_in_grid]]) {
    if (int(gid.x) >= stackParams.width || int(gid.y) >= stackParams.height * stackParams.stackDepth) {
        return;
    }
    const int stackIndex = int(gid.y) / stackParams.height;
    const int localY = int(gid.y) - stackIndex * stackParams.height;
    const uint index = uint(stackIndex * stackParams.planeStride + localY * stackParams.width + int(gid.x));
    const float3 rgb = core[index].xyz * max(0.0f, params.coreGain) +
                       structure[index].xyz * max(0.0f, params.structureGain);
    effect[index] = float4(max(rgb, float3(0.0f)), 1.0f);
}

kernel void lensDiffMapSpectralKernel(device const float* bin0 [[buffer(0)]],
                                      device const float* bin1 [[buffer(1)]],
                                      device const float* bin2 [[buffer(2)]],
                                      device const float* bin3 [[buffer(3)]],
                                      device const float* bin4 [[buffer(4)]],
                                      device const float* bin5 [[buffer(5)]],
                                      device const float* bin6 [[buffer(6)]],
                                      device const float* bin7 [[buffer(7)]],
                                      device const float* bin8 [[buffer(8)]],
                                      device float4* dst [[buffer(9)]],
                                      constant SpectralMapParamsGpu& params [[buffer(10)]],
                                      uint2 gid [[thread_position_in_grid]]) {
    if (int(gid.x) >= params.width || int(gid.y) >= params.height) {
        return;
    }
    const uint index = gid.y * uint(params.width) + gid.x;
    float bins[LENSDIFF_MAX_SPECTRAL_BINS] = {
        bin0[index], bin1[index], bin2[index], bin3[index], bin4[index],
        bin5[index], bin6[index], bin7[index], bin8[index]
    };
    const float3 rgb = mapSpectral(bins, params);
    dst[index] = float4(max(rgb, float3(0.0f)), 1.0f);
}

kernel void lensDiffMapSpectralStackKernel(device const float* planeStack [[buffer(0)]],
                                           device float4* dst [[buffer(1)]],
                                           constant ZonePlaneStackParamsGpu& stackParams [[buffer(2)]],
                                           constant SpectralMapParamsGpu& params [[buffer(3)]],
                                           uint2 gid [[thread_position_in_grid]]) {
    if (int(gid.x) >= stackParams.width || int(gid.y) >= stackParams.height * stackParams.zoneCount) {
        return;
    }
    const int zoneIndex = int(gid.y) / stackParams.height;
    const int localY = int(gid.y) - zoneIndex * stackParams.height;
    const uint pixelIndex = uint(localY * stackParams.width + int(gid.x));
    const uint zoneBase = uint(zoneIndex * stackParams.binCount * stackParams.planeStride);
    float bins[LENSDIFF_MAX_SPECTRAL_BINS] = {0.0f};
    const int activeBins = min(params.binCount, stackParams.binCount);
    for (int i = 0; i < activeBins; ++i) {
        bins[i] = planeStack[zoneBase + uint(i * stackParams.planeStride) + pixelIndex];
    }
    const float3 rgb = mapSpectral(bins, params);
    dst[uint(zoneIndex * stackParams.planeStride) + pixelIndex] = float4(max(rgb, float3(0.0f)), 1.0f);
}

// Fused extract+map for the VkFFT R2C stack: reads the clamped frame
// region straight out of the padded work stack (slice-major) and maps
// all active bins to RGB in one pass, skipping per-bin frame planes.
kernel void lensDiffMapSpectralR2CStackKernel(device const float* workStack [[buffer(0)]],
                                              device float4* dst [[buffer(1)]],
                                              constant SpectralR2CMapParamsGpu& params [[buffer(2)]],
                                              uint2 gid [[thread_position_in_grid]]) {
    if (int(gid.x) >= params.width || int(gid.y) >= params.height) {
        return;
    }
    const uint pixelIndex = gid.y * uint(params.width) + gid.x;
    const uint baseIndex = gid.y * uint(params.rowStrideFloats) + gid.x;
    const int localBinCount = min(params.binCount, LENSDIFF_MAX_SPECTRAL_BINS);
    float bins[LENSDIFF_MAX_SPECTRAL_BINS] = {0.0f};
    for (int i = 0; i < localBinCount; ++i) {
        const int srcSlice = i < params.activeBins ? i : 0;
        bins[i] = max(0.0f, workStack[baseIndex + uint(srcSlice) * uint(params.sliceStrideFloats)] * params.scale);
    }
    const float3 natural = mulSpectralMatrix(params.naturalMatrix, bins, params.binCount);
    const float3 styled = mulSpectralMatrix(params.styleMatrix, bins, params.binCount);
    float3 rgb = mix(natural, styled, saturateSafe(params.spectrumForce));
    rgb = max(rgb, float3(0.0f));
    const float gray = safeLuma(rgb);
    rgb = float3(gray) + (rgb - float3(gray)) * max(0.0f, params.spectrumSaturation);
    if (params.chromaticAffectsLuma == 0) {
        const float targetLuma = safeLuma(natural);
        const float currentLuma = safeLuma(rgb);
        if (currentLuma > 1e-6f) {
            rgb *= targetLuma / currentLuma;
        }
    }
    dst[pixelIndex] = float4(max(rgb, float3(0.0f)), 1.0f);
}

inline float3 lensDiffFinishSpectralR2CMap(float3 natural,
                                           float3 styled,
                                           float spectrumForce,
                                           float spectrumSaturation,
                                           int chromaticAffectsLuma) {
    float3 rgb = mix(natural, styled, saturateSafe(spectrumForce));
    rgb = max(rgb, float3(0.0f));
    const float gray = safeLuma(rgb);
    rgb = float3(gray) + (rgb - float3(gray)) * max(0.0f, spectrumSaturation);
    if (chromaticAffectsLuma == 0) {
        const float targetLuma = safeLuma(natural);
        const float currentLuma = safeLuma(rgb);
        if (currentLuma > 1e-6f) {
            rgb *= targetLuma / currentLuma;
        }
    }
    return max(rgb, float3(0.0f));
}

kernel void lensDiffMapSpectralR2CSplitAccumulateKernel(
        device const float* workStack [[buffer(0)]],
        device float4* dstEffect [[buffer(1)]],
        device float4* dstCore [[buffer(2)]],
        device float4* dstStructure [[buffer(3)]],
        constant SpectralR2CSplitParamsGpu& params [[buffer(4)]],
        uint2 gid [[thread_position_in_grid]]) {
    if (int(gid.x) >= params.regionWidth || int(gid.y) >= params.regionHeight) {
        return;
    }
    const int x = params.regionX + int(gid.x);
    const int y = params.regionY + int(gid.y);
    if (x < 0 || y < 0 || x >= params.width || y >= params.height) {
        return;
    }
    const float denomX = float(max(1, params.width - 1));
    const float denomY = float(max(1, params.height - 1));
    const float px = (float(x) / denomX) * 2.0f;
    const float py = (float(y) / denomY) * 2.0f;
    const float wx = max(0.0f, 1.0f - abs(px - float(params.zoneX)));
    const float wy = max(0.0f, 1.0f - abs(py - float(params.zoneY)));
    const float weight = wx * wy;
    if (weight <= 0.0f) {
        return;
    }

    const uint baseIndex = uint(y) * uint(params.rowStrideFloats) + uint(x);
    const uint sliceStride = uint(params.sliceStrideFloats);
    const int localBinCount = min(params.binCount, LENSDIFF_MAX_SPECTRAL_BINS);
    float coreBins[LENSDIFF_MAX_SPECTRAL_BINS] = {0.0f};
    float structureBins[LENSDIFF_MAX_SPECTRAL_BINS] = {0.0f};
    for (int i = 0; i < localBinCount; ++i) {
        coreBins[i] = max(0.0f, workStack[baseIndex + uint(i) * sliceStride] * params.scale);
        structureBins[i] = max(0.0f,
            workStack[baseIndex + uint(params.activeBins + i) * sliceStride] * params.scale);
    }
    const float3 coreNatural = mulSpectralMatrix(params.naturalMatrix, coreBins, params.binCount);
    const float3 coreStyled = mulSpectralMatrix(params.styleMatrix, coreBins, params.binCount);
    const float3 structureNatural = mulSpectralMatrix(params.naturalMatrix, structureBins, params.binCount);
    const float3 structureStyled = mulSpectralMatrix(params.styleMatrix, structureBins, params.binCount);
    float3 coreRgb = lensDiffFinishSpectralR2CMap(coreNatural, coreStyled,
                                                  params.spectrumForce, params.spectrumSaturation,
                                                  params.chromaticAffectsLuma);
    float3 structureRgb = lensDiffFinishSpectralR2CMap(structureNatural, structureStyled,
                                                       params.spectrumForce, params.spectrumSaturation,
                                                       params.chromaticAffectsLuma);
    if (params.coreShoulder > 0.0f) {
        coreRgb.x = softShoulderSafe(coreRgb.x, params.coreShoulder);
        coreRgb.y = softShoulderSafe(coreRgb.y, params.coreShoulder);
        coreRgb.z = softShoulderSafe(coreRgb.z, params.coreShoulder);
    }
    if (params.structureShoulder > 0.0f) {
        structureRgb.x = softShoulderSafe(structureRgb.x, params.structureShoulder);
        structureRgb.y = softShoulderSafe(structureRgb.y, params.structureShoulder);
        structureRgb.z = softShoulderSafe(structureRgb.z, params.structureShoulder);
    }
    const float3 effectRgb = max(coreRgb * max(0.0f, params.coreGain) +
                                 structureRgb * max(0.0f, params.structureGain),
                                 float3(0.0f));
    const uint index = uint(y) * uint(params.width) + uint(x);
    dstEffect[index] += float4(effectRgb * weight, 0.0f);
    if (params.writeCore != 0) {
        dstCore[index] += float4(coreRgb * weight, 0.0f);
    }
    if (params.writeStructure != 0) {
        dstStructure[index] += float4(structureRgb * weight, 0.0f);
    }
}

kernel void lensDiffCompositeKernel(device const float4* linearSrc [[buffer(0)]],
                                    device const float4* redistributed [[buffer(1)]],
                                    device const float4* effect [[buffer(2)]],
                                    device float4* dst [[buffer(3)]],
                                    constant CompositeParamsGpu& params [[buffer(4)]],
                                    uint2 gid [[thread_position_in_grid]]) {
    if (int(gid.x) >= params.width || int(gid.y) >= params.height) {
        return;
    }
    const uint index = gid.y * uint(params.width) + gid.x;
    const float3 scaledEffect = effect[index].xyz * params.preserveScale;
    const float3 raw = max(float3(0.0f),
                           linearSrc[index].xyz - redistributed[index].xyz * params.coreCompensation +
                               scaledEffect * params.effectGain);
    const float3 floorRgb = max(float3(0.0f),
                                linearSrc[index].xyz - redistributed[index].xyz * params.maxRedistributedSubtractScale);
    const float3 rgb = max(raw, floorRgb);
    dst[index] = float4(rgb, linearSrc[index].w);
}

// Fused composite + output packing for the full-frame contiguous
// destination case: writes encoded RGB + alpha straight into the host
// destination buffer, skipping the intermediate RGBA buffer and the
// separate pack pass.
kernel void lensDiffCompositeToPackedKernel(device const float4* linearSrc [[buffer(0)]],
                                            device const float4* redistributed [[buffer(1)]],
                                            device const float4* effect [[buffer(2)]],
                                            device float* dst [[buffer(3)]],
                                            constant CompositePackedParamsGpu& params [[buffer(4)]],
                                            uint2 gid [[thread_position_in_grid]]) {
    if (int(gid.x) >= params.width || int(gid.y) >= params.height) {
        return;
    }
    const uint index = gid.y * uint(params.width) + gid.x;
    const float3 src = linearSrc[index].xyz;
    const float3 redist = redistributed[index].xyz;
    const float3 scaledEffect = effect[index].xyz * params.preserveScale;
    const float3 raw = max(float3(0.0f),
                           src - redist * params.coreCompensation + scaledEffect * params.effectGain);
    const float3 floorRgb = max(float3(0.0f), src - redist * params.maxRedistributedSubtractScale);
    const float3 rgb = max(raw, floorRgb);
    const uint dstIndex = index * 4u;
    dst[dstIndex + 0u] = encodeChannel(rgb.x, params.inputTransfer);
    dst[dstIndex + 1u] = encodeChannel(rgb.y, params.inputTransfer);
    dst[dstIndex + 2u] = encodeChannel(rgb.z, params.inputTransfer);
    dst[dstIndex + 3u] = linearSrc[index].w;
}

kernel void lensDiffScaleRgbKernel(device float4* image [[buffer(0)]],
                                   constant ScaleParamsGpu& params [[buffer(1)]],
                                   uint2 gid [[thread_position_in_grid]]) {
    if (int(gid.x) >= params.width || int(gid.y) >= params.height) {
        return;
    }
    const uint index = gid.y * uint(params.width) + gid.x;
    image[index] = float4(image[index].xyz * params.scale, image[index].w);
}

kernel void lensDiffScaleScalarKernel(device float* values [[buffer(0)]],
                                      device const float* scale [[buffer(1)]],
                                      constant ScalarScaleParamsGpu& params [[buffer(2)]],
                                      uint gid [[thread_position_in_grid]]) {
    if (int(gid) >= params.count) {
        return;
    }
    values[gid] *= scale[0];
}

kernel void lensDiffComputePreserveScaleKernel(device const float* inputEnergy [[buffer(0)]],
                                               device const float* effectEnergy [[buffer(1)]],
                                               device float* outScale [[buffer(2)]],
                                               constant PreserveScaleParamsGpu& params [[buffer(3)]],
                                               uint gid [[thread_position_in_grid]]) {
    if (gid != 0u) {
        return;
    }
    const float effect = effectEnergy[0];
    const float input = inputEnergy[0];
    outScale[0] = effect > params.epsilon ? input / effect : 1.0f;
}

kernel void lensDiffScaleRgbDynamicKernel(device float4* image [[buffer(0)]],
                                          device const float* scale [[buffer(1)]],
                                          constant DynamicScaleParamsGpu& params [[buffer(2)]],
                                          uint2 gid [[thread_position_in_grid]]) {
    if (int(gid.x) >= params.width || int(gid.y) >= params.height) {
        return;
    }
    const uint index = gid.y * uint(params.width) + gid.x;
    image[index] = float4(image[index].xyz * scale[0], image[index].w);
}

kernel void lensDiffAccumulateWeightedKernel(device const float4* src [[buffer(0)]],
                                             device float4* dst [[buffer(1)]],
                                             constant FieldBlendParamsGpu& params [[buffer(2)]],
                                             uint2 gid [[thread_position_in_grid]]) {
    if (int(gid.x) >= params.width || int(gid.y) >= params.height) {
        return;
    }
    const float denomX = float(max(1, params.width - 1));
    const float denomY = float(max(1, params.height - 1));
    const float px = (float(gid.x) / denomX) * 2.0f;
    const float py = (float(gid.y) / denomY) * 2.0f;
    const float wx = max(0.0f, 1.0f - abs(px - float(params.zoneX)));
    const float wy = max(0.0f, 1.0f - abs(py - float(params.zoneY)));
    const float weight = wx * wy * params.gain;
    if (weight <= 0.0f) {
        return;
    }
    const uint index = gid.y * uint(params.width) + gid.x;
    const float4 srcPixel = src[index];
    dst[index] += float4(srcPixel.xyz * weight, 0.0f);
}

kernel void lensDiffAccumulateWeightedRgbStackKernel(device const float4* srcStack [[buffer(0)]],
                                                     device float4* dst [[buffer(1)]],
                                                     constant StackImageParamsGpu& params [[buffer(2)]],
                                                     uint2 gid [[thread_position_in_grid]]) {
    if (int(gid.x) >= params.width || int(gid.y) >= params.height) {
        return;
    }
    const float denomX = float(max(1, params.width - 1));
    const float denomY = float(max(1, params.height - 1));
    const float px = (float(gid.x) / denomX) * 2.0f;
    const float py = (float(gid.y) / denomY) * 2.0f;
    const uint pixelIndex = gid.y * uint(params.width) + gid.x;
    float3 accum = float3(0.0f);
    for (int zoneIndex = 0; zoneIndex < params.stackDepth; ++zoneIndex) {
        const int zoneX = zoneIndex % 3;
        const int zoneY = zoneIndex / 3;
        const float wx = max(0.0f, 1.0f - abs(px - float(zoneX)));
        const float wy = max(0.0f, 1.0f - abs(py - float(zoneY)));
        const float weight = wx * wy;
        if (weight <= 0.0f) {
            continue;
        }
        const uint srcIndex = uint(zoneIndex * params.planeStride) + pixelIndex;
        accum += srcStack[srcIndex].xyz * weight;
    }
    dst[pixelIndex] += float4(accum, 0.0f);
}

kernel void lensDiffAccumulateWeightedPlanesStackKernel(device const float* planeStack [[buffer(0)]],
                                                        device float* dst [[buffer(1)]],
                                                        constant ZonePlaneAccumulateParamsGpu& params [[buffer(2)]],
                                                        uint2 gid [[thread_position_in_grid]]) {
    if (int(gid.x) >= params.width || int(gid.y) >= params.height) {
        return;
    }
    const float denomX = float(max(1, params.width - 1));
    const float denomY = float(max(1, params.height - 1));
    const float px = (float(gid.x) / denomX) * 2.0f;
    const float py = (float(gid.y) / denomY) * 2.0f;
    const uint pixelIndex = gid.y * uint(params.width) + gid.x;
    float accum = 0.0f;
    for (int zoneIndex = 0; zoneIndex < params.zoneCount; ++zoneIndex) {
        const int zoneX = zoneIndex % 3;
        const int zoneY = zoneIndex / 3;
        const float wx = max(0.0f, 1.0f - abs(px - float(zoneX)));
        const float wy = max(0.0f, 1.0f - abs(py - float(zoneY)));
        const float weight = wx * wy;
        if (weight <= 0.0f) {
            continue;
        }
        const uint srcIndex =
            uint(zoneIndex * params.binCount * params.planeStride + params.binIndex * params.planeStride) + pixelIndex;
        accum += planeStack[srcIndex] * weight;
    }
    dst[pixelIndex] = max(accum, 0.0f);
}

kernel void lensDiffCreativeFringeKernel(device const float4* src [[buffer(0)]],
                                         device float4* dst [[buffer(1)]],
                                         device float4* preview [[buffer(2)]],
                                         constant FringeParamsGpu& params [[buffer(3)]],
                                         uint2 gid [[thread_position_in_grid]]) {
    if (int(gid.x) >= params.width || int(gid.y) >= params.height) {
        return;
    }
    const float cx = float(max(0, params.width - 1)) * 0.5f;
    const float cy = float(max(0, params.height - 1)) * 0.5f;
    const float2 delta = float2(float(gid.x) - cx, float(gid.y) - cy);
    const float lengthValue = length(delta);
    const float2 direction = lengthValue > 1e-6f ? delta / lengthValue : float2(0.0f);
    const float2 shift = direction * params.fringeAmount;
    const float4 red = sampleRgbaBilinear(src, params.width, params.height, float(gid.x) + shift.x, float(gid.y) + shift.y);
    const float4 green = sampleRgbaBilinear(src, params.width, params.height, float(gid.x), float(gid.y));
    const float4 blue = sampleRgbaBilinear(src, params.width, params.height, float(gid.x) - shift.x, float(gid.y) - shift.y);
    const uint index = gid.y * uint(params.width) + gid.x;
    const float4 sourcePixel = src[index];
    const float4 outPixel = float4(red.x, green.y, blue.z, sourcePixel.w);
    dst[index] = outPixel;
    if (params.writePreview != 0) {
        preview[index] = float4(abs(outPixel.x - sourcePixel.x),
                                abs(outPixel.y - sourcePixel.y),
                                abs(outPixel.z - sourcePixel.z),
                                1.0f);
    }
}

// Separable Gaussian blur, horizontal pass (radius <= 128). Each
// threadgroup covers a 512-pixel row tile with 128 threads, each
// thread producing 4 adjacent outputs; the shared tile is swizzled
// (index + index / 32) for bank-conflict-free stride-4 access.
kernel void lensDiffScatterHorizontalKernel(device const float4* src [[buffer(0)]],
                                            device float4* dst [[buffer(1)]],
                                            device const float* kernel1d [[buffer(2)]],
                                            constant ScatterParamsGpu& params [[buffer(3)]],
                                            uint2 tg [[threadgroup_position_in_grid]],
                                            uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float tileR[792];
    threadgroup float tileG[792];
    threadgroup float tileB[792];
    threadgroup float wpad[264];

    constexpr int kOutputsPerThread = 4;
    constexpr int kTileWidth = 512;
    const int radius = params.radius;
    const int loadWidth = kTileWidth + 2 * radius;
    const int wpadLen = 2 * radius + 1 + 2 * (kOutputsPerThread - 1);
    const int row = int(tg.y);
    if (row >= params.height) {
        return;
    }
    const int baseX = int(tg.x) * kTileWidth - radius;
    for (int index = int(tid); index < loadWidth; index += 128) {
        const int x = baseX + index;
        const int swz = index + (index >> 5);
        if (x >= 0 && x < params.width) {
            const uint srcIndex = uint(row) * uint(params.width) + uint(x);
            const float4 pixel = src[srcIndex];
            tileR[swz] = pixel.x;
            tileG[swz] = pixel.y;
            tileB[swz] = pixel.z;
        } else {
            tileR[swz] = 0.0f;
            tileG[swz] = 0.0f;
            tileB[swz] = 0.0f;
        }
    }
    for (int index = int(tid); index < wpadLen; index += 128) {
        const int sourceIndex = index - (kOutputsPerThread - 1);
        wpad[index] = (sourceIndex >= 0 && sourceIndex <= 2 * radius)
            ? kernel1d[uint(sourceIndex)]
            : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int outBase = int(tg.x) * kTileWidth + int(tid) * kOutputsPerThread;
    if (outBase >= params.width) {
        return;
    }
    float outR[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float outG[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float outB[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    constexpr int kPad = kOutputsPerThread - 1;
    float weights[4];
    for (int k = 0; k < kOutputsPerThread; ++k) {
        weights[k] = wpad[kPad - k];
    }
    const int windowQMax = 2 * radius + kPad;
    int tileIndex = int(tid) * kOutputsPerThread;
    for (int q = 0; q <= windowQMax; ++q, ++tileIndex) {
        const int swz = tileIndex + (tileIndex >> 5);
        const float vR = tileR[swz];
        const float vG = tileG[swz];
        const float vB = tileB[swz];
        for (int k = 0; k < kOutputsPerThread; ++k) {
            const float w = weights[k];
            outR[k] = fma(w, vR, outR[k]);
            outG[k] = fma(w, vG, outG[k]);
            outB[k] = fma(w, vB, outB[k]);
        }
        if (q < windowQMax) {
            for (int k = kOutputsPerThread - 1; k >= 1; --k) {
                weights[k] = weights[k - 1];
            }
            weights[0] = wpad[kPad + q + 1];
        }
    }
    const uint rowOffset = uint(row) * uint(params.width);
    for (int k = 0; k < kOutputsPerThread; ++k) {
        const int x = outBase + k;
        if (x < params.width) {
            dst[rowOffset + uint(x)] = float4(outR[k], outG[k], outB[k], 1.0f);
        }
    }
}

// Separable Gaussian blur, vertical pass (radius <= 128). Each
// threadgroup covers a 16x64 tile with 128 threads (16 x 8), each
// thread producing 8 adjacent outputs per column. Channels are
// processed one at a time through one shared tile (row stride 18).
// When useBase is set, blends base + blendGain * blur into dst.
kernel void lensDiffScatterVerticalKernel(device const float4* src [[buffer(0)]],
                                          device float4* dst [[buffer(1)]],
                                          device const float4* base [[buffer(2)]],
                                          device const float* kernel1d [[buffer(3)]],
                                          constant ScatterParamsGpu& params [[buffer(4)]],
                                          uint2 tg [[threadgroup_position_in_grid]],
                                          uint2 ltid [[thread_position_in_threadgroup]]) {
    threadgroup float tile[5760];
    threadgroup float wpad[272];

    constexpr int kOutputsPerThread = 8;
    constexpr int kTileWidth = 16;
    constexpr int kTileHeight = 64;
    constexpr int kRowStride = 18;
    constexpr int kPad = kOutputsPerThread - 1;
    const int radius = params.radius;
    const int loadRows = kTileHeight + 2 * radius;
    const int wpadLen = 2 * radius + 1 + 2 * kPad;
    const int tx = int(ltid.x);
    const int ty = int(ltid.y);
    const int tid = ty * kTileWidth + tx;
    for (int index = tid; index < wpadLen; index += 128) {
        const int sourceIndex = index - kPad;
        wpad[index] = (sourceIndex >= 0 && sourceIndex <= 2 * radius)
            ? kernel1d[uint(sourceIndex)]
            : 0.0f;
    }
    const int baseX = int(tg.x) * kTileWidth;
    const int tileBaseY = int(tg.y) * kTileHeight - radius;
    const int outY0 = int(tg.y) * kTileHeight + ty * kOutputsPerThread;
    const int x = baseX + tx;
    const int windowQMax = 2 * radius + kPad;
    float outR[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float outG[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float outB[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const int loadCount = loadRows * kTileWidth;
    for (int channel = 0; channel < 3; ++channel) {
        for (int index = tid; index < loadCount; index += 128) {
            const int loadRow = index / kTileWidth;
            const int loadCol = index - loadRow * kTileWidth;
            const int gx = baseX + loadCol;
            const int gy = tileBaseY + loadRow;
            float value = 0.0f;
            if (gx >= 0 && gx < params.width && gy >= 0 && gy < params.height) {
                const float4 pixel = src[uint(gy) * uint(params.width) + uint(gx)];
                value = channel == 0 ? pixel.x : (channel == 1 ? pixel.y : pixel.z);
            }
            tile[loadRow * kRowStride + loadCol] = value;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float out[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float weights[8];
        for (int k = 0; k < kOutputsPerThread; ++k) {
            weights[k] = wpad[kPad - k];
        }
        const int tileColumnBase = (ty * kOutputsPerThread) * kRowStride + tx;
        for (int q = 0; q <= windowQMax; ++q) {
            const float v = tile[tileColumnBase + q * kRowStride];
            for (int k = 0; k < kOutputsPerThread; ++k) {
                out[k] = fma(weights[k], v, out[k]);
            }
            if (q < windowQMax) {
                for (int k = kOutputsPerThread - 1; k >= 1; --k) {
                    weights[k] = weights[k - 1];
                }
                weights[0] = wpad[kPad + q + 1];
            }
        }
        if (channel == 0) {
            for (int k = 0; k < kOutputsPerThread; ++k) outR[k] = out[k];
        } else if (channel == 1) {
            for (int k = 0; k < kOutputsPerThread; ++k) outG[k] = out[k];
        } else {
            for (int k = 0; k < kOutputsPerThread; ++k) outB[k] = out[k];
        }
        if (channel < 2) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    if (x < params.width) {
        for (int k = 0; k < kOutputsPerThread; ++k) {
            const int y = outY0 + k;
            if (y < params.height) {
                const uint dstIndex = uint(y) * uint(params.width) + uint(x);
                if (params.useBase != 0) {
                    const float4 basePixel = base[dstIndex];
                    dst[dstIndex] = float4(basePixel.x + params.blendGain * outR[k],
                                           basePixel.y + params.blendGain * outG[k],
                                           basePixel.z + params.blendGain * outB[k],
                                           1.0f);
                } else {
                    dst[dstIndex] = float4(outR[k], outG[k], outB[k], 1.0f);
                }
            }
        }
    }
}

// Wide-radius separable scatter variants (128 < radius <= 256).
// Horizontal uses a 1056-float swizzled tile per channel; vertical uses
// an 8x16 tile with 64 threads (8x8) and 2 outputs/thread to stay under
// the 32 KB threadgroup-memory limit.
kernel void lensDiffScatterHorizontalWideKernel(device const float4* src [[buffer(0)]],
                                                device float4* dst [[buffer(1)]],
                                                device const float* kernel1d [[buffer(2)]],
                                                constant ScatterParamsGpu& params [[buffer(3)]],
                                                uint2 tg [[threadgroup_position_in_grid]],
                                                uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float tileR[1056];
    threadgroup float tileG[1056];
    threadgroup float tileB[1056];
    threadgroup float wpad[520];

    constexpr int kOutputsPerThread = 4;
    constexpr int kTileWidth = 512;
    const int radius = params.radius;
    const int loadWidth = kTileWidth + 2 * radius;
    const int wpadLen = 2 * radius + 1 + 2 * (kOutputsPerThread - 1);
    const int row = int(tg.y);
    if (row >= params.height) {
        return;
    }
    const int baseX = int(tg.x) * kTileWidth - radius;
    for (int index = int(tid); index < loadWidth; index += 128) {
        const int x = baseX + index;
        const int swz = index + (index >> 5);
        if (x >= 0 && x < params.width) {
            const uint srcIndex = uint(row) * uint(params.width) + uint(x);
            const float4 pixel = src[srcIndex];
            tileR[swz] = pixel.x;
            tileG[swz] = pixel.y;
            tileB[swz] = pixel.z;
        } else {
            tileR[swz] = 0.0f;
            tileG[swz] = 0.0f;
            tileB[swz] = 0.0f;
        }
    }
    for (int index = int(tid); index < wpadLen; index += 128) {
        const int sourceIndex = index - (kOutputsPerThread - 1);
        wpad[index] = (sourceIndex >= 0 && sourceIndex <= 2 * radius)
            ? kernel1d[uint(sourceIndex)]
            : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int outBase = int(tg.x) * kTileWidth + int(tid) * kOutputsPerThread;
    if (outBase >= params.width) {
        return;
    }
    float outR[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float outG[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float outB[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    constexpr int kPad = kOutputsPerThread - 1;
    float weights[4];
    for (int k = 0; k < kOutputsPerThread; ++k) {
        weights[k] = wpad[kPad - k];
    }
    const int windowQMax = 2 * radius + kPad;
    int tileIndex = int(tid) * kOutputsPerThread;
    for (int q = 0; q <= windowQMax; ++q, ++tileIndex) {
        const int swz = tileIndex + (tileIndex >> 5);
        const float vR = tileR[swz];
        const float vG = tileG[swz];
        const float vB = tileB[swz];
        for (int k = 0; k < kOutputsPerThread; ++k) {
            const float w = weights[k];
            outR[k] = fma(w, vR, outR[k]);
            outG[k] = fma(w, vG, outG[k]);
            outB[k] = fma(w, vB, outB[k]);
        }
        if (q < windowQMax) {
            for (int k = kOutputsPerThread - 1; k >= 1; --k) {
                weights[k] = weights[k - 1];
            }
            weights[0] = wpad[kPad + q + 1];
        }
    }
    const uint rowOffset = uint(row) * uint(params.width);
    for (int k = 0; k < kOutputsPerThread; ++k) {
        const int x = outBase + k;
        if (x < params.width) {
            dst[rowOffset + uint(x)] = float4(outR[k], outG[k], outB[k], 1.0f);
        }
    }
}

kernel void lensDiffScatterVerticalWideKernel(device const float4* src [[buffer(0)]],
                                              device float4* dst [[buffer(1)]],
                                              device const float4* base [[buffer(2)]],
                                              device const float* kernel1d [[buffer(3)]],
                                              constant ScatterParamsGpu& params [[buffer(4)]],
                                              uint2 tg [[threadgroup_position_in_grid]],
                                              uint2 ltid [[thread_position_in_threadgroup]]) {
    threadgroup float tile[4752];
    threadgroup float wpad[516];

    constexpr int kOutputsPerThread = 2;
    constexpr int kTileWidth = 8;
    constexpr int kTileHeight = 16;
    constexpr int kRowStride = 9;
    constexpr int kPad = kOutputsPerThread - 1;
    const int radius = params.radius;
    const int loadRows = kTileHeight + 2 * radius;
    const int wpadLen = 2 * radius + 1 + 2 * kPad;
    const int tx = int(ltid.x);
    const int ty = int(ltid.y);
    const int tid = ty * kTileWidth + tx;
    for (int index = tid; index < wpadLen; index += 64) {
        const int sourceIndex = index - kPad;
        wpad[index] = (sourceIndex >= 0 && sourceIndex <= 2 * radius)
            ? kernel1d[uint(sourceIndex)]
            : 0.0f;
    }
    const int baseX = int(tg.x) * kTileWidth;
    const int tileBaseY = int(tg.y) * kTileHeight - radius;
    const int outY0 = int(tg.y) * kTileHeight + ty * kOutputsPerThread;
    const int x = baseX + tx;
    const int windowQMax = 2 * radius + kPad;
    float outR[2] = {0.0f, 0.0f};
    float outG[2] = {0.0f, 0.0f};
    float outB[2] = {0.0f, 0.0f};
    const int loadCount = loadRows * kTileWidth;
    for (int channel = 0; channel < 3; ++channel) {
        for (int index = tid; index < loadCount; index += 64) {
            const int loadRow = index / kTileWidth;
            const int loadCol = index - loadRow * kTileWidth;
            const int gx = baseX + loadCol;
            const int gy = tileBaseY + loadRow;
            float value = 0.0f;
            if (gx >= 0 && gx < params.width && gy >= 0 && gy < params.height) {
                const float4 pixel = src[uint(gy) * uint(params.width) + uint(gx)];
                value = channel == 0 ? pixel.x : (channel == 1 ? pixel.y : pixel.z);
            }
            tile[loadRow * kRowStride + loadCol] = value;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float out[2] = {0.0f, 0.0f};
        float weights[2];
        for (int k = 0; k < kOutputsPerThread; ++k) {
            weights[k] = wpad[kPad - k];
        }
        const int tileColumnBase = (ty * kOutputsPerThread) * kRowStride + tx;
        for (int q = 0; q <= windowQMax; ++q) {
            const float v = tile[tileColumnBase + q * kRowStride];
            for (int k = 0; k < kOutputsPerThread; ++k) {
                out[k] = fma(weights[k], v, out[k]);
            }
            if (q < windowQMax) {
                for (int k = kOutputsPerThread - 1; k >= 1; --k) {
                    weights[k] = weights[k - 1];
                }
                weights[0] = wpad[kPad + q + 1];
            }
        }
        if (channel == 0) {
            for (int k = 0; k < kOutputsPerThread; ++k) outR[k] = out[k];
        } else if (channel == 1) {
            for (int k = 0; k < kOutputsPerThread; ++k) outG[k] = out[k];
        } else {
            for (int k = 0; k < kOutputsPerThread; ++k) outB[k] = out[k];
        }
        if (channel < 2) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    if (x < params.width) {
        for (int k = 0; k < kOutputsPerThread; ++k) {
            const int y = outY0 + k;
            if (y < params.height) {
                const uint dstIndex = uint(y) * uint(params.width) + uint(x);
                if (params.useBase != 0) {
                    const float4 basePixel = base[dstIndex];
                    dst[dstIndex] = float4(basePixel.x + params.blendGain * outR[k],
                                           basePixel.y + params.blendGain * outG[k],
                                           basePixel.z + params.blendGain * outB[k],
                                           1.0f);
                } else {
                    dst[dstIndex] = float4(outR[k], outG[k], outB[k], 1.0f);
                }
            }
        }
    }
}

kernel void lensDiffPackGrayKernel(device const float* gray [[buffer(0)]],
                                   device float* dst [[buffer(1)]],
                                   constant OutputParamsGpu& params [[buffer(2)]],
                                   uint2 gid [[thread_position_in_grid]]) {
    const int outWidth = params.renderX2 - params.renderX1;
    const int outHeight = params.renderY2 - params.renderY1;
    if (int(gid.x) >= outWidth || int(gid.y) >= outHeight) {
        return;
    }

    const int absoluteX = params.renderX1 + int(gid.x);
    const int absoluteY = params.renderY1 + int(gid.y);
    if (absoluteX < params.dstOriginX || absoluteY < params.dstOriginY ||
        absoluteX >= params.dstX2 || absoluteY >= params.dstY2) {
        return;
    }
    const int sx = absoluteX - params.srcOriginX;
    const int sy = absoluteY - params.srcOriginY;
    if (sx < 0 || sy < 0 || sx >= params.srcWidth || sy >= params.srcHeight) {
        return;
    }

    const float value = gray[uint(sy * params.srcWidth + sx)];
    const uint dstIndex = uint(absoluteY - params.dstOriginY) * params.dstRowFloats +
                          uint(absoluteX - params.dstOriginX) * 4u;
    dst[dstIndex + 0u] = value;
    dst[dstIndex + 1u] = value;
    dst[dstIndex + 2u] = value;
    dst[dstIndex + 3u] = 1.0f;
}

kernel void lensDiffPackRgbKernel(device const float4* src [[buffer(0)]],
                                  device const float4* linearSrc [[buffer(1)]],
                                  device float* dst [[buffer(2)]],
                                  constant OutputParamsGpu& params [[buffer(3)]],
                                  uint2 gid [[thread_position_in_grid]]) {
    const int outWidth = params.renderX2 - params.renderX1;
    const int outHeight = params.renderY2 - params.renderY1;
    if (int(gid.x) >= outWidth || int(gid.y) >= outHeight) {
        return;
    }

    const int absoluteX = params.renderX1 + int(gid.x);
    const int absoluteY = params.renderY1 + int(gid.y);
    if (absoluteX < params.dstOriginX || absoluteY < params.dstOriginY ||
        absoluteX >= params.dstX2 || absoluteY >= params.dstY2) {
        return;
    }
    const int sx = absoluteX - params.srcOriginX;
    const int sy = absoluteY - params.srcOriginY;
    if (sx < 0 || sy < 0 || sx >= params.srcWidth || sy >= params.srcHeight) {
        return;
    }

    const uint srcIndex = uint(sy * params.srcWidth + sx);
    float4 pixel = src[srcIndex];
    if (params.encodeOutput != 0) {
        pixel.x = encodeChannel(pixel.x, params.inputTransfer);
        pixel.y = encodeChannel(pixel.y, params.inputTransfer);
        pixel.z = encodeChannel(pixel.z, params.inputTransfer);
    }
    pixel.w = params.writeAlphaFromLinear != 0 ? linearSrc[srcIndex].w : 1.0f;

    const uint dstIndex = uint(absoluteY - params.dstOriginY) * params.dstRowFloats +
                          uint(absoluteX - params.dstOriginX) * 4u;
    dst[dstIndex + 0u] = pixel.x;
    dst[dstIndex + 1u] = pixel.y;
    dst[dstIndex + 2u] = pixel.z;
    dst[dstIndex + 3u] = pixel.w;
}

kernel void lensDiffReduceLumaKernel(device const float4* src [[buffer(0)]],
                                     device float* partials [[buffer(1)]],
                                     constant ReductionParamsGpu& params [[buffer(2)]],
                                     uint gid [[thread_position_in_grid]],
                                     uint tid [[thread_index_in_threadgroup]],
                                     uint tgIndex [[threadgroup_position_in_grid]]) {
    threadgroup float scratch[256];
    const uint total = uint(params.width * params.height);
    float value = 0.0f;
    if (gid < total) {
        value = safeLuma(src[gid].xyz);
    }
    scratch[tid] = value;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint offset = 128u; offset > 0u; offset >>= 1u) {
        if (tid < offset) {
            scratch[tid] += scratch[tid + offset];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        partials[tgIndex] = scratch[0];
    }
}

kernel void lensDiffReduceFloatKernel(device const float* src [[buffer(0)]],
                                      device float* partials [[buffer(1)]],
                                      constant ScalarReduceParamsGpu& params [[buffer(2)]],
                                      uint gid [[thread_position_in_grid]],
                                      uint tid [[thread_index_in_threadgroup]],
                                      uint tgIndex [[threadgroup_position_in_grid]]) {
    threadgroup float scratch[256];
    float value = 0.0f;
    if (int(gid) < params.count) {
        value = src[gid];
    }
    scratch[tid] = value;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint offset = 128u; offset > 0u; offset >>= 1u) {
        if (tid < offset) {
            scratch[tid] += scratch[tid + offset];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        partials[tgIndex] = scratch[0];
    }
}

kernel void lensDiffComputeScalarScaleKernel(device const float* sum [[buffer(0)]],
                                             device float* outScale [[buffer(1)]],
                                             constant ScalarScaleParamsGpu& params [[buffer(2)]],
                                             uint gid [[thread_position_in_grid]]) {
    if (gid != 0u) {
        return;
    }
    outScale[0] = sum[0] > params.epsilon ? (1.0f / sum[0]) : 1.0f;
}

kernel void lensDiffResampleRawPsfKernel(device const float* rawPsf [[buffer(0)]],
                                         device float* outKernel [[buffer(1)]],
                                         constant float& invScale [[buffer(2)]],
                                         constant ConvolutionParamsGpu& params [[buffer(3)]],
                                         uint2 gid [[thread_position_in_grid]]) {
    if (int(gid.x) >= params.kernelSize || int(gid.y) >= params.kernelSize) {
        return;
    }
    const float rawCenter = (params.height & 1) == 0 ? float(params.height) * 0.5f
                                                      : float(params.height - 1) * 0.5f;
    const float kernelCenter = float(params.kernelSize - 1) * 0.5f;
    const float dx = float(gid.x) - kernelCenter;
    const float dy = float(gid.y) - kernelCenter;
    const float sx = rawCenter + dx * invScale;
    const float sy = rawCenter + dy * invScale;
    outKernel[uint(gid.y) * uint(params.kernelSize) + gid.x] =
        sampleSquareFiltered(rawPsf, params.height, sx, sy, invScale);
}

kernel void lensDiffRingSumCountKernel(device const float* kernelValues [[buffer(0)]],
                                       device float* ringSums [[buffer(1)]],
                                       device uint* ringCounts [[buffer(2)]],
                                       constant KernelShapeParamsGpu& params [[buffer(3)]],
                                       uint gid [[thread_position_in_grid]]) {
    if (int(gid) > params.radiusMax) {
        return;
    }
    const int ring = int(gid);
    const int size = params.kernelSize;
    const int radiusMax = params.radiusMax;
    const float center = float(size - 1) * 0.5f;
    const int centerInt = int(center);
    const float maxCornerRadius = length(float2(center, center)) + 1.0f;
    const bool clamped = ring == radiusMax;
    const float outerRadius = clamped ? maxCornerRadius : (float(ring) + 0.75f);
    const float innerRadius = max(0.0f, float(ring) - 0.75f);
    const float outerRadiusSq = outerRadius * outerRadius;
    const float innerRadiusSq = innerRadius * innerRadius;
    const int yMin = max(0, int(floor(center - outerRadius)) - 1);
    const int yMax = min(size - 1, int(ceil(center + outerRadius)) + 1);
    float sum = 0.0f;
    uint count = 0u;
    for (int y = yMin; y <= yMax; ++y) {
        const float dy = float(y) - center;
        const float dy2 = dy * dy;
        if (dy2 > outerRadiusSq) {
            continue;
        }
        const float outerX = sqrt(max(0.0f, outerRadiusSq - dy2));
        const float innerX = (dy2 < innerRadiusSq) ? sqrt(max(0.0f, innerRadiusSq - dy2)) : 0.0f;
        const int xMin = max(0, int(floor(center - outerX)) - 1);
        const int xMax = min(size - 1, int(ceil(center + outerX)) + 1);
        if (xMin > xMax) {
            continue;
        }
        if (innerX <= 0.5f) {
            for (int x = xMin; x <= xMax; ++x) {
                const float dx = float(x) - center;
                const int r = min(radiusMax, int(round(length(float2(dx, dy)))));
                if (r == ring) {
                    sum += kernelValues[uint(y * size + x)];
                    count += 1u;
                }
            }
        } else {
            int leftMax = min(xMax, min(centerInt, int(floor(center - innerX)) + 1));
            for (int x = xMin; x <= leftMax; ++x) {
                const float dx = float(x) - center;
                const int r = min(radiusMax, int(round(length(float2(dx, dy)))));
                if (r == ring) {
                    sum += kernelValues[uint(y * size + x)];
                    count += 1u;
                }
            }
            int rightMin = max(xMin, max(centerInt + 1, int(ceil(center + innerX)) - 1));
            rightMin = max(rightMin, leftMax + 1);
            for (int x = rightMin; x <= xMax; ++x) {
                const float dx = float(x) - center;
                const int r = min(radiusMax, int(round(length(float2(dx, dy)))));
                if (r == ring) {
                    sum += kernelValues[uint(y * size + x)];
                    count += 1u;
                }
            }
        }
    }
    ringSums[gid] = sum;
    ringCounts[gid] = count;
}

kernel void lensDiffExpandMeanKernel(device const float* ringSums [[buffer(0)]],
                                     device const uint* ringCounts [[buffer(1)]],
                                     device float* meanKernel [[buffer(2)]],
                                     constant KernelShapeParamsGpu& params [[buffer(3)]],
                                     uint2 gid [[thread_position_in_grid]]) {
    if (int(gid.x) >= params.kernelSize || int(gid.y) >= params.kernelSize) {
        return;
    }
    const float center = float(params.kernelSize - 1) * 0.5f;
    const float dx = float(gid.x) - center;
    const float dy = float(gid.y) - center;
    const int r = min(params.radiusMax, int(round(length(float2(dx, dy)))));
    const uint count = max(ringCounts[uint(r)], 1u);
    meanKernel[uint(gid.y) * uint(params.kernelSize) + gid.x] = ringSums[uint(r)] / float(count);
}

kernel void lensDiffReshapeKernel(device const float* original [[buffer(0)]],
                                  device const float* meanKernel [[buffer(1)]],
                                  device float* shapedKernel [[buffer(2)]],
                                  constant float& gain [[buffer(3)]],
                                  constant KernelShapeParamsGpu& params [[buffer(4)]],
                                  uint2 gid [[thread_position_in_grid]]) {
    if (int(gid.x) >= params.kernelSize || int(gid.y) >= params.kernelSize) {
        return;
    }
    const uint index = uint(gid.y) * uint(params.kernelSize) + gid.x;
    const float meanValue = meanKernel[index];
    const float residual = original[index] - meanValue;
    shapedKernel[index] = max(0.0f, meanValue + residual * gain);
}

kernel void lensDiffPositiveResidualKernel(device const float* fullKernel [[buffer(0)]],
                                           device const float* meanKernel [[buffer(1)]],
                                           device float* residualKernel [[buffer(2)]],
                                           constant KernelShapeParamsGpu& params [[buffer(3)]],
                                           uint2 gid [[thread_position_in_grid]]) {
    if (int(gid.x) >= params.kernelSize || int(gid.y) >= params.kernelSize) {
        return;
    }
    const uint index = uint(gid.y) * uint(params.kernelSize) + gid.x;
    residualKernel[index] = max(0.0f, fullKernel[index] - meanKernel[index]);
}

kernel void lensDiffRingEnergyPeakKernel(device const float* kernelValues [[buffer(0)]],
                                         device float* ringEnergy [[buffer(1)]],
                                         device float* ringPeak [[buffer(2)]],
                                         constant KernelShapeParamsGpu& params [[buffer(3)]],
                                         uint gid [[thread_position_in_grid]]) {
    if (int(gid) > params.radiusMax) {
        return;
    }
    const int ring = int(gid);
    const int size = params.kernelSize;
    const int radiusMax = params.radiusMax;
    const float center = float(size - 1) * 0.5f;
    const int centerInt = int(center);
    const float maxCornerRadius = length(float2(center, center)) + 1.0f;
    const bool clamped = ring == radiusMax;
    const float outerRadius = clamped ? maxCornerRadius
                                      : ((ring == 0) ? 0.75f : (float(ring) + 0.75f));
    const float innerRadius = (ring == 0) ? 0.0f : max(0.0f, float(ring) - 1.75f);
    const float outerRadiusSq = outerRadius * outerRadius;
    const float innerRadiusSq = innerRadius * innerRadius;
    const int yMin = max(0, int(floor(center - outerRadius)) - 1);
    const int yMax = min(size - 1, int(ceil(center + outerRadius)) + 1);
    float energy = 0.0f;
    float peak = 0.0f;
    for (int y = yMin; y <= yMax; ++y) {
        const float dy = float(y) - center;
        const float dy2 = dy * dy;
        if (dy2 > outerRadiusSq) {
            continue;
        }
        const float outerX = sqrt(max(0.0f, outerRadiusSq - dy2));
        const float innerX = (dy2 < innerRadiusSq) ? sqrt(max(0.0f, innerRadiusSq - dy2)) : 0.0f;
        const int xMin = max(0, int(floor(center - outerX)) - 1);
        const int xMax = min(size - 1, int(ceil(center + outerX)) + 1);
        if (xMin > xMax) {
            continue;
        }
        if (innerX <= 0.5f) {
            for (int x = xMin; x <= xMax; ++x) {
                const float dx = float(x) - center;
                const int r = min(radiusMax, int(ceil(length(float2(dx, dy)))));
                if (r == ring) {
                    const float value = kernelValues[uint(y * size + x)];
                    energy += value;
                    peak = max(peak, value);
                }
            }
        } else {
            int leftMax = min(xMax, min(centerInt, int(floor(center - innerX)) + 1));
            for (int x = xMin; x <= leftMax; ++x) {
                const float dx = float(x) - center;
                const int r = min(radiusMax, int(ceil(length(float2(dx, dy)))));
                if (r == ring) {
                    const float value = kernelValues[uint(y * size + x)];
                    energy += value;
                    peak = max(peak, value);
                }
            }
            int rightMin = max(xMin, max(centerInt + 1, int(ceil(center + innerX)) - 1));
            rightMin = max(rightMin, leftMax + 1);
            for (int x = rightMin; x <= xMax; ++x) {
                const float dx = float(x) - center;
                const int r = min(radiusMax, int(ceil(length(float2(dx, dy)))));
                if (r == ring) {
                    const float value = kernelValues[uint(y * size + x)];
                    energy += value;
                    peak = max(peak, value);
                }
            }
        }
    }
    ringEnergy[gid] = energy;
    ringPeak[gid] = peak;
}

kernel void lensDiffCropKernel(device const float* src [[buffer(0)]],
                               device float* dst [[buffer(1)]],
                               constant ConvolutionParamsGpu& params [[buffer(2)]],
                               uint2 gid [[thread_position_in_grid]]) {
    if (int(gid.x) >= params.kernelSize || int(gid.y) >= params.kernelSize) {
        return;
    }
    const int srcCenter = params.width / 2;
    const int sx = srcCenter - params.kernelRadius + int(gid.x);
    const int sy = srcCenter - params.kernelRadius + int(gid.y);
    dst[uint(gid.y) * uint(params.kernelSize) + gid.x] = src[uint(sy * params.width + sx)];
}

struct LensDiffHashParams {
    uint valueCount;
};

kernel void lensDiffHashBufferKernel(device const float* values [[buffer(0)]],
                                     constant LensDiffHashParams& params [[buffer(1)]],
                                     device uint* partial [[buffer(2)]],
                                     uint gid [[thread_position_in_grid]]) {
    uint h1 = 2166136261u ^ (gid * 16777619u);
    uint h2 = 2246822519u ^ (gid * 3266489917u);
    for (uint i = gid; i < params.valueCount; i += 256u) {
        const uint bits = as_type<uint>(values[i]);
        h1 = (h1 ^ bits) * 16777619u;
        h2 = (h2 ^ (bits + 0x9E3779B9u)) * 2246822519u;
    }
    partial[gid * 2u] = h1;
    partial[gid * 2u + 1u] = h2;
}
)METAL";

id<MTLComputePipelineState> makePipeline(id<MTLDevice> device,
                                         id<MTLLibrary> library,
                                         NSString* name,
                                         std::string* error) {
    id<MTLFunction> function = [library newFunctionWithName:name];
    if (function == nil) {
        if (error) {
            *error = "missing-metal-function:" + std::string(name.UTF8String ? name.UTF8String : "unknown");
        }
        return nil;
    }

    NSError* pipelineError = nil;
    id<MTLComputePipelineState> pipeline = [device newComputePipelineStateWithFunction:function error:&pipelineError];
    if (pipeline == nil && error) {
        *error = "failed-metal-pipeline:" + std::string(name.UTF8String ? name.UTF8String : "unknown") + ":" +
                 nsErrorString(pipelineError);
    }
    return pipeline;
}

std::shared_ptr<PipelineBundle> ensurePipelines(id<MTLDevice> device, std::string* error) {
    std::lock_guard<std::mutex> lock(gPipelineMutex);
    if (gPipelinesPtr && gPipelinesPtr->device == device && gPipelinesPtr->prepare != nil) {
        return gPipelinesPtr;
    }

    const auto libraryLoadStart = std::chrono::steady_clock::now();
    std::string libraryMode = "runtime-source";
    NSError* libraryError = nil;
    id<MTLLibrary> library = nil;
    const std::string bundledLibraryPath = lensDiffBundledMetalLibraryPath();
    if (!bundledLibraryPath.empty()) {
        libraryMode = "precompiled";
        NSString* libraryPath = [NSString stringWithUTF8String:bundledLibraryPath.c_str()];
        NSURL* libraryURL = [NSURL fileURLWithPath:libraryPath];
        library = [device newLibraryWithURL:libraryURL error:&libraryError];
    }
    if (library == nil) {
        if (!bundledLibraryPath.empty()) {
            libraryMode = "runtime-source-fallback";
        }
        libraryError = nil;
        NSString* source = [NSString stringWithUTF8String:kLensDiffMetalSource];
        library = [device newLibraryWithSource:source options:nil error:&libraryError];
    }
    const double libraryLoadMs =
        std::chrono::duration_cast<std::chrono::duration<double, std::milli>>(std::chrono::steady_clock::now() - libraryLoadStart).count();
    LogLensDiffTimingStage("metal-library-load", libraryLoadMs, "mode=" + libraryMode);
    if (library == nil) {
        if (error) {
            *error = "failed-metal-library:" + nsErrorString(libraryError);
        }
        return nullptr;
    }

    PipelineBundle next {};
    next.device = device;
    next.library = library;
    next.buildPupil = makePipeline(device, library, @"lensDiffBuildPupilKernel", error);
    next.buildPhase = makePipeline(device, library, @"lensDiffBuildPhaseKernel", error);
    next.embedComplexPupil = makePipeline(device, library, @"lensDiffEmbedComplexPupilKernel", error);
    next.bitReverseRows = makePipeline(device, library, @"lensDiffBitReverseRowsKernel", error);
    next.fftRowsStage = makePipeline(device, library, @"lensDiffFftRowsStageKernel", error);
    next.bitReverseColumns = makePipeline(device, library, @"lensDiffBitReverseColumnsKernel", error);
    next.fftColumnsStage = makePipeline(device, library, @"lensDiffFftColumnsStageKernel", error);
    next.extractShiftedIntensity = makePipeline(device, library, @"lensDiffExtractShiftedIntensityKernel", error);
    next.transposeComplex = makePipeline(device, library, @"lensDiffTransposeComplexKernel", error);
    next.bitReverseBatched = makePipeline(device, library, @"lensDiffBitReverseBatchedKernel", error);
    next.fftBatchedStage = makePipeline(device, library, @"lensDiffFftBatchedStageKernel", error);
    next.scaleComplexBatched = makePipeline(device, library, @"lensDiffScaleComplexBatchedKernel", error);
    next.copyComplexBatched = makePipeline(device, library, @"lensDiffCopyComplexBatchedKernel", error);
    next.buildBluesteinChirp = makePipeline(device, library, @"lensDiffBuildBluesteinChirpKernel", error);
    next.buildBluesteinInput = makePipeline(device, library, @"lensDiffBuildBluesteinInputKernel", error);
    next.multiplyBluesteinSpectra = makePipeline(device, library, @"lensDiffMultiplyBluesteinSpectraKernel", error);
    next.extractBluesteinOutput = makePipeline(device, library, @"lensDiffExtractBluesteinOutputKernel", error);
    next.decodeSource = makePipeline(device, library, @"lensDiffDecodeSourceKernel", error);
    next.prepare = makePipeline(device, library, @"lensDiffPrepareKernel", error);
    next.prepareFromLinear = makePipeline(device, library, @"lensDiffPrepareFromLinearKernel", error);
    next.decodeAndPrepare = makePipeline(device, library, @"lensDiffDecodeAndPrepareKernel", error);
    next.convolveRgb = makePipeline(device, library, @"lensDiffConvolveRgbKernel", error);
    next.convolveScalar = makePipeline(device, library, @"lensDiffConvolveScalarKernel", error);
    next.padPlaneToComplex = makePipeline(device, library, @"lensDiffPadPlaneToComplexKernel", error);
    next.padRgbChannelToComplex = makePipeline(device, library, @"lensDiffPadRgbChannelToComplexKernel", error);
    next.padRgbToComplexStack = makePipeline(device, library, @"lensDiffPadRgbToComplexStackKernel", error);
    next.scatterKernelToComplex = makePipeline(device, library, @"lensDiffScatterKernelToComplexKernel", error);
    next.multiplyComplex = makePipeline(device, library, @"lensDiffMultiplyComplexKernel", error);
    next.multiplyComplexBroadcast = makePipeline(device, library, @"lensDiffMultiplyComplexBroadcastKernel", error);
    next.multiplyComplexPairsStack = makePipeline(device, library, @"lensDiffMultiplyComplexPairsStackKernel", error);
    next.multiplySharedDriverStack = makePipeline(device, library, @"lensDiffMultiplySharedDriverStackKernel", error);
    next.replicateComplexStack = makePipeline(device, library, @"lensDiffReplicateComplexStackKernel", error);
    next.extractRealPlane = makePipeline(device, library, @"lensDiffExtractRealPlaneKernel", error);
    next.padPlaneToRealStride = makePipeline(device, library, @"lensDiffPadPlaneToRealStrideKernel", error);
    next.padRgbToRealStrideStack = makePipeline(device, library, @"lensDiffPadRgbToRealStrideStackKernel", error);
    next.scatterKernelToRealStride = makePipeline(device, library, @"lensDiffScatterKernelToRealStrideKernel", error);
    next.multiplySharedKernelOverStack = makePipeline(device, library, @"lensDiffMultiplySharedKernelOverStackKernel", error);
    next.extractClampRgbR2CStack = makePipeline(device, library, @"lensDiffExtractClampRgbR2CStackKernel", error);
    next.repackHalfSpectrum = makePipeline(device, library, @"lensDiffRepackHalfSpectrumKernel", error);
    next.unrepackHalfSpectrum = makePipeline(device, library, @"lensDiffUnrepackHalfSpectrumKernel", error);
    next.extractClampR2CPlane = makePipeline(device, library, @"lensDiffExtractClampR2CPlaneKernel", error);
    next.packPlanesToRgba = makePipeline(device, library, @"lensDiffPackPlanesToRgbaKernel", error);
    next.packPlaneTripletsToRgbaStack = makePipeline(device, library, @"lensDiffPackPlaneTripletsToRgbaStackKernel", error);
    next.applyShoulder = makePipeline(device, library, @"lensDiffApplyShoulderKernel", error);
    next.applyShoulderStack = makePipeline(device, library, @"lensDiffApplyShoulderStackKernel", error);
    next.combine = makePipeline(device, library, @"lensDiffCombineKernel", error);
    next.combineStack = makePipeline(device, library, @"lensDiffCombineStackKernel", error);
    next.mapSpectral = makePipeline(device, library, @"lensDiffMapSpectralKernel", error);
    next.mapSpectralStack = makePipeline(device, library, @"lensDiffMapSpectralStackKernel", error);
    next.mapSpectralR2CStack = makePipeline(device, library, @"lensDiffMapSpectralR2CStackKernel", error);
    next.mapSpectralR2CSplitAccumulate = makePipeline(device, library, @"lensDiffMapSpectralR2CSplitAccumulateKernel", error);
    next.composite = makePipeline(device, library, @"lensDiffCompositeKernel", error);
    next.compositeToPacked = makePipeline(device, library, @"lensDiffCompositeToPackedKernel", error);
    next.scaleRgb = makePipeline(device, library, @"lensDiffScaleRgbKernel", error);
    next.scaleScalar = makePipeline(device, library, @"lensDiffScaleScalarKernel", error);
    next.accumulateWeighted = makePipeline(device, library, @"lensDiffAccumulateWeightedKernel", error);
    next.accumulateWeightedRgbStack = makePipeline(device, library, @"lensDiffAccumulateWeightedRgbStackKernel", error);
    next.accumulateWeightedPlanesStack = makePipeline(device, library, @"lensDiffAccumulateWeightedPlanesStackKernel", error);
    next.creativeFringe = makePipeline(device, library, @"lensDiffCreativeFringeKernel", error);
    next.scatterHorizontal = makePipeline(device, library, @"lensDiffScatterHorizontalKernel", error);
    next.scatterVertical = makePipeline(device, library, @"lensDiffScatterVerticalKernel", error);
    next.scatterHorizontalWide = makePipeline(device, library, @"lensDiffScatterHorizontalWideKernel", error);
    next.scatterVerticalWide = makePipeline(device, library, @"lensDiffScatterVerticalWideKernel", error);
    next.packGray = makePipeline(device, library, @"lensDiffPackGrayKernel", error);
    next.packRgb = makePipeline(device, library, @"lensDiffPackRgbKernel", error);
    next.resampleRgba = makePipeline(device, library, @"lensDiffResampleRgbaKernel", error);
    next.resampleGray = makePipeline(device, library, @"lensDiffResampleGrayKernel", error);
    next.reduceLuma = makePipeline(device, library, @"lensDiffReduceLumaKernel", error);
    next.reduceFloat = makePipeline(device, library, @"lensDiffReduceFloatKernel", error);
    next.computeScalarScale = makePipeline(device, library, @"lensDiffComputeScalarScaleKernel", error);
    next.computePreserveScale = makePipeline(device, library, @"lensDiffComputePreserveScaleKernel", error);
    next.scaleRgbDynamic = makePipeline(device, library, @"lensDiffScaleRgbDynamicKernel", error);
    next.resampleRawPsf = makePipeline(device, library, @"lensDiffResampleRawPsfKernel", error);
    next.ringSumCount = makePipeline(device, library, @"lensDiffRingSumCountKernel", error);
    next.expandMean = makePipeline(device, library, @"lensDiffExpandMeanKernel", error);
    next.reshapeKernel = makePipeline(device, library, @"lensDiffReshapeKernel", error);
    next.positiveResidual = makePipeline(device, library, @"lensDiffPositiveResidualKernel", error);
    next.ringEnergyPeak = makePipeline(device, library, @"lensDiffRingEnergyPeakKernel", error);
    next.cropKernel = makePipeline(device, library, @"lensDiffCropKernel", error);
    next.hashBuffer = makePipeline(device, library, @"lensDiffHashBufferKernel", error);
    if (next.buildPupil == nil || next.buildPhase == nil || next.embedComplexPupil == nil ||
        next.bitReverseRows == nil || next.fftRowsStage == nil ||
        next.bitReverseColumns == nil || next.fftColumnsStage == nil ||
        next.extractShiftedIntensity == nil || next.transposeComplex == nil ||
        next.bitReverseBatched == nil || next.fftBatchedStage == nil || next.scaleComplexBatched == nil || next.copyComplexBatched == nil ||
        next.buildBluesteinChirp == nil || next.buildBluesteinInput == nil ||
        next.multiplyBluesteinSpectra == nil || next.extractBluesteinOutput == nil ||
        next.decodeSource == nil || next.prepare == nil || next.prepareFromLinear == nil || next.decodeAndPrepare == nil ||
        next.convolveRgb == nil || next.convolveScalar == nil ||
        next.padPlaneToComplex == nil || next.padRgbChannelToComplex == nil || next.padRgbToComplexStack == nil ||
        next.scatterKernelToComplex == nil || next.multiplyComplex == nil || next.multiplyComplexBroadcast == nil ||
        next.multiplyComplexPairsStack == nil || next.multiplySharedDriverStack == nil || next.replicateComplexStack == nil ||
        next.extractRealPlane == nil || next.padPlaneToRealStride == nil || next.padRgbToRealStrideStack == nil ||
        next.scatterKernelToRealStride == nil || next.multiplySharedKernelOverStack == nil || next.extractClampRgbR2CStack == nil ||
        next.repackHalfSpectrum == nil || next.unrepackHalfSpectrum == nil || next.extractClampR2CPlane == nil ||
        next.packPlanesToRgba == nil || next.packPlaneTripletsToRgbaStack == nil ||
        next.applyShoulder == nil || next.applyShoulderStack == nil ||
        next.combine == nil || next.combineStack == nil ||
        next.mapSpectral == nil || next.mapSpectralStack == nil || next.mapSpectralR2CStack == nil ||
        next.mapSpectralR2CSplitAccumulate == nil || next.composite == nil || next.compositeToPacked == nil || next.scaleRgb == nil || next.scaleScalar == nil ||
        next.accumulateWeighted == nil || next.accumulateWeightedRgbStack == nil || next.accumulateWeightedPlanesStack == nil || next.creativeFringe == nil ||
        next.scatterHorizontal == nil || next.scatterVertical == nil ||
        next.scatterHorizontalWide == nil || next.scatterVerticalWide == nil ||
        next.packGray == nil || next.packRgb == nil || next.resampleRgba == nil || next.resampleGray == nil ||
        next.reduceLuma == nil || next.reduceFloat == nil || next.computeScalarScale == nil || next.computePreserveScale == nil ||
        next.scaleRgbDynamic == nil || next.resampleRawPsf == nil ||
        next.ringSumCount == nil || next.expandMean == nil || next.reshapeKernel == nil ||
        next.positiveResidual == nil || next.ringEnergyPeak == nil || next.cropKernel == nil ||
        next.hashBuffer == nil) {
        return nullptr;
    }

    gPipelinesPtr = std::make_shared<PipelineBundle>(std::move(next));
    return gPipelinesPtr;
}

id<MTLBuffer> makeSharedBuffer(id<MTLDevice> device, NSUInteger length, std::string* error) {
    id<MTLBuffer> buffer = [device newBufferWithLength:length options:MTLResourceStorageModeShared];
    if (buffer == nil && error) {
        *error = "failed-metal-buffer-allocation";
    }
    return buffer;
}

id<MTLBuffer> makeSharedBufferWithBytes(id<MTLDevice> device,
                                        const void* bytes,
                                        NSUInteger length,
                                        std::string* error) {
    id<MTLBuffer> buffer = makeSharedBuffer(device, length, error);
    if (buffer == nil) {
        if (error != nullptr && error->empty()) {
            *error = "failed-metal-buffer-upload";
        }
        return nil;
    }
    if (bytes != nullptr && length > 0) {
        std::memcpy(buffer.contents, bytes, length);
    }
    return buffer;
}

template <typename ParamsT>
id<MTLBuffer> makeParamBuffer(id<MTLDevice> device, const ParamsT& params, std::string* error) {
    return makeSharedBufferWithBytes(device, &params, sizeof(ParamsT), error);
}

MTLSize threadgroup2d(id<MTLComputePipelineState> pipeline) {
    const NSUInteger width = std::max<NSUInteger>(1, std::min<NSUInteger>(16, pipeline.threadExecutionWidth));
    const NSUInteger height = std::max<NSUInteger>(1, std::min<NSUInteger>(16, pipeline.maxTotalThreadsPerThreadgroup / width));
    return MTLSizeMake(width, height, 1);
}

void dispatch2d(id<MTLComputeCommandEncoder> encoder,
                id<MTLComputePipelineState> pipeline,
                int width,
                int height) {
    const MTLSize threads = threadgroup2d(pipeline);
    [encoder setComputePipelineState:pipeline];
    [encoder dispatchThreads:MTLSizeMake(static_cast<NSUInteger>(std::max(0, width)),
                                         static_cast<NSUInteger>(std::max(0, height)),
                                         1)
       threadsPerThreadgroup:threads];
}

void dispatchThreadgroups2d(id<MTLComputeCommandEncoder> encoder,
                            id<MTLComputePipelineState> pipeline,
                            int gridWidth,
                            int gridHeight,
                            NSUInteger threadsWidth,
                            NSUInteger threadsHeight) {
    [encoder setComputePipelineState:pipeline];
    [encoder dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(std::max(0, gridWidth)),
                                              static_cast<NSUInteger>(std::max(0, gridHeight)),
                                              1)
             threadsPerThreadgroup:MTLSizeMake(threadsWidth, threadsHeight, 1)];
}

void dispatch1d256(id<MTLComputeCommandEncoder> encoder,
                   id<MTLComputePipelineState> pipeline,
                   NSUInteger count) {
    [encoder setComputePipelineState:pipeline];
    [encoder dispatchThreads:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

// Reduction kernels reduce a full 256-thread scratch array in every group, so
// always dispatch complete threadgroups. Out-of-range threads still execute
// the bounds check and contribute zero instead of leaving scratch entries
// uninitialized.
void dispatch1d256Groups(id<MTLComputeCommandEncoder> encoder,
                         id<MTLComputePipelineState> pipeline,
                         NSUInteger count) {
    const NSUInteger groups = ceilDiv(count, static_cast<NSUInteger>(256));
    [encoder setComputePipelineState:pipeline];
    [encoder dispatchThreadgroups:MTLSizeMake(groups, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

bool commitAndWait(id<MTLCommandBuffer> commandBuffer, std::string* error) {
    [commandBuffer commit];
    [commandBuffer waitUntilCompleted];
    if (commandBuffer.error != nil) {
        if (error) {
            *error = "metal-command-buffer-failed:" + nsErrorString(commandBuffer.error);
        }
        std::ostringstream note;
        note << "status=" << static_cast<int>(commandBuffer.status)
             << " error=" << nsErrorString(commandBuffer.error);
        LogLensDiffDiagnosticEvent("metal-command-buffer-failed", note.str());
        return false;
    }
    return true;
}

bool finalizeEncodedCommandBuffer(id<MTLCommandBuffer> commandBuffer, bool ok, std::string* error) {
    if (!ok) {
        lensDiffMetalVkFFTAbandonCommandBuffer(commandBuffer);
        return false;
    }
    if (!commitAndWait(commandBuffer, error)) {
        lensDiffMetalVkFFTAbandonCommandBuffer(commandBuffer);
        return false;
    }
    return true;
}

struct MetalRenderTimingCounters {
    int commandBufferCount = 0;
    int waitCount = 0;
    int fieldZoneBatchDepth = 0;
    double waitMs = 0.0;
};

id<MTLBuffer> makeSharedBuffer(id<MTLDevice> device, NSUInteger length, std::string* error);
template <typename ParamsT>
id<MTLBuffer> makeParamBuffer(id<MTLDevice> device, const ParamsT& params, std::string* error);

// Full-frame content fingerprint computed on the GPU. Shared-storage buffers
// let the CPU hash them directly, but a stride-sampled CPU hash can miss
// localized frame changes and falsely hit the persistent source-spectrum
// cache. Each of 256 threads hashes every 256th float into two 32-bit lanes,
// so the result covers the whole buffer with ~64 bits of collision resistance
// without needing GPU atomics or 64-bit integer support.
std::uint64_t fingerprintBufferGpu(id<MTLDevice> device,
                                   id<MTLCommandQueue> queue,
                                   PipelineBundle* pipelines,
                                   id<MTLBuffer> buffer,
                                   NSUInteger floatCount,
                                   std::string* error) {
    if (device == nil || queue == nil || pipelines == nullptr || buffer == nil ||
        pipelines->hashBuffer == nil || floatCount == 0) {
        return 0;
    }
    constexpr NSUInteger kHashThreads = 256;
    id<MTLBuffer> partial = makeSharedBuffer(device, kHashThreads * 2u * sizeof(std::uint32_t), error);
    if (partial == nil) {
        return 0;
    }
    HashParamsGpu params {};
    params.valueCount = static_cast<std::uint32_t>(floatCount);
    id<MTLBuffer> paramsBuffer = makeParamBuffer(device, params, error);
    if (paramsBuffer == nil) {
        return 0;
    }
    id<MTLCommandBuffer> commandBuffer = [queue commandBuffer];
    if (commandBuffer == nil) {
        if (error != nullptr) *error = "metal-hash-command-buffer-failed";
        return 0;
    }
    id<MTLComputeCommandEncoder> encoder = [commandBuffer computeCommandEncoder];
    if (encoder == nil) {
        if (error != nullptr) *error = "metal-hash-encoder-failed";
        return 0;
    }
    [encoder setBuffer:buffer offset:0 atIndex:0];
    [encoder setBuffer:paramsBuffer offset:0 atIndex:1];
    [encoder setBuffer:partial offset:0 atIndex:2];
    dispatch1d256(encoder, pipelines->hashBuffer, kHashThreads);
    [encoder endEncoding];
    if (!commitAndWait(commandBuffer, error)) {
        return 0;
    }
    const auto* values = static_cast<const std::uint32_t*>(partial.contents);
    std::uint32_t h1 = 0;
    std::uint32_t h2 = 0;
    for (NSUInteger i = 0; i < kHashThreads; ++i) {
        h1 ^= values[i * 2u] * 16777619u;
        h2 ^= values[i * 2u + 1u] * 2246822519u;
    }
    std::uint64_t hash = (static_cast<std::uint64_t>(h1) << 32) ^ static_cast<std::uint64_t>(h2);
    return hash != 0 ? hash : 1ull;
}

enum class PsfBufferSlot : int {
    BaseKernel = 0,
    MeanKernel = 1,
    ShapedKernel = 2,
    StructureKernel = 3,
    RingSums = 4,
    RingCounts = 5,
    RingEnergy = 6,
    RingPeak = 7,
    CropCore = 8,
    CropFull = 9,
    CropStructure = 10,
    ReductionA = 11,
    ReductionB = 12,
    ScalarScale = 13,
};

struct PsfBufferKey {
    int slot = 0;
    NSUInteger byteCount = 0;

    bool operator==(const PsfBufferKey& other) const {
        return slot == other.slot && byteCount == other.byteCount;
    }
};

struct PsfBufferKeyHasher {
    std::size_t operator()(const PsfBufferKey& key) const noexcept {
        return (static_cast<std::size_t>(key.slot) * 2654435761u) ^ static_cast<std::size_t>(key.byteCount);
    }
};

struct MetalPsfBuildContext {
    id<MTLDevice> device = nil;
    std::unordered_map<PsfBufferKey, id<MTLBuffer>, PsfBufferKeyHasher> buffers;

    id<MTLBuffer> acquire(PsfBufferSlot slot, NSUInteger byteCount, std::string* error) {
        const PsfBufferKey key {static_cast<int>(slot), byteCount};
        auto it = buffers.find(key);
        if (it != buffers.end() && it->second != nil && it->second.length >= byteCount) {
            return it->second;
        }
        id<MTLBuffer> buffer = makeSharedBuffer(device, byteCount, error);
        if (buffer == nil) {
            return nil;
        }
        buffers[key] = buffer;
        return buffer;
    }
};

bool commitAndWaitCounted(MetalRenderTimingCounters* counters,
                          id<MTLCommandBuffer> commandBuffer,
                          std::string* error) {
    if (counters != nullptr) {
        ++counters->waitCount;
    }
    const auto waitStart = std::chrono::steady_clock::now();
    const bool ok = commitAndWait(commandBuffer, error);
    if (counters != nullptr) {
        counters->waitMs += std::chrono::duration_cast<std::chrono::duration<double, std::milli>>(
                                std::chrono::steady_clock::now() - waitStart)
                                .count();
    }
    return ok;
}

bool encodeReduceFloatToScalar(id<MTLComputeCommandEncoder> encoder,
                               id<MTLDevice> device,
                               PipelineBundle* pipelines,
                               MetalPsfBuildContext* psfContext,
                               id<MTLBuffer> srcBuffer,
                               NSUInteger count,
                               id<MTLBuffer>* outScalar,
                               std::string* error) {
    if (encoder == nil || device == nil || pipelines == nullptr || psfContext == nullptr ||
        srcBuffer == nil || outScalar == nullptr || count == 0) {
        if (error) *error = "metal-invalid-reduce-float-to-scalar";
        return false;
    }
    const NSUInteger groups = ceilDiv(count, static_cast<NSUInteger>(256));
    id<MTLBuffer> current = psfContext->acquire(PsfBufferSlot::ReductionA, groups * sizeof(float), error);
    const ScalarReduceParamsGpu paramsGpu {static_cast<int>(count)};
    id<MTLBuffer> paramsBuffer = makeParamBuffer(device, paramsGpu, error);
    if (current == nil || paramsBuffer == nil) {
        return false;
    }
    [encoder setBuffer:srcBuffer offset:0 atIndex:0];
    [encoder setBuffer:current offset:0 atIndex:1];
    [encoder setBuffer:paramsBuffer offset:0 atIndex:2];
    dispatch1d256Groups(encoder, pipelines->reduceFloat, count);

    NSUInteger currentCount = groups;
    bool useA = false;
    while (currentCount > 1u) {
        const NSUInteger nextCount = ceilDiv(currentCount, static_cast<NSUInteger>(256));
        id<MTLBuffer> next = psfContext->acquire(useA ? PsfBufferSlot::ReductionA : PsfBufferSlot::ReductionB,
                                                 nextCount * sizeof(float),
                                                 error);
        const ScalarReduceParamsGpu reduceParams {static_cast<int>(currentCount)};
        id<MTLBuffer> reduceParamsBuffer = makeParamBuffer(device, reduceParams, error);
        if (next == nil || reduceParamsBuffer == nil) {
            return false;
        }
        [encoder setBuffer:current offset:0 atIndex:0];
        [encoder setBuffer:next offset:0 atIndex:1];
        [encoder setBuffer:reduceParamsBuffer offset:0 atIndex:2];
        dispatch1d256Groups(encoder, pipelines->reduceFloat, currentCount);
        current = next;
        currentCount = nextCount;
        useA = !useA;
    }
    *outScalar = current;
    return true;
}

bool encodeNormalizeScalarBufferMetal(id<MTLComputeCommandEncoder> encoder,
                                      id<MTLDevice> device,
                                      PipelineBundle* pipelines,
                                      MetalPsfBuildContext* psfContext,
                                      id<MTLBuffer> buffer,
                                      NSUInteger count,
                                      std::string* error) {
    if (encoder == nil || device == nil || pipelines == nullptr || psfContext == nullptr || buffer == nil || count == 0) {
        if (error) *error = "metal-invalid-normalize-scalar";
        return false;
    }
    id<MTLBuffer> sumBuffer = nil;
    if (!encodeReduceFloatToScalar(encoder, device, pipelines, psfContext, buffer, count, &sumBuffer, error)) {
        return false;
    }
    id<MTLBuffer> scaleBuffer = psfContext->acquire(PsfBufferSlot::ScalarScale, sizeof(float), error);
    const ScalarScaleParamsGpu scaleParams {static_cast<int>(count), 1e-6f};
    id<MTLBuffer> scaleParamsBuffer = makeParamBuffer(device, scaleParams, error);
    if (scaleBuffer == nil || scaleParamsBuffer == nil) {
        return false;
    }
    [encoder setBuffer:sumBuffer offset:0 atIndex:0];
    [encoder setBuffer:scaleBuffer offset:0 atIndex:1];
    [encoder setBuffer:scaleParamsBuffer offset:0 atIndex:2];
    dispatch1d256(encoder, pipelines->computeScalarScale, 1);
    [encoder setBuffer:buffer offset:0 atIndex:0];
    [encoder setBuffer:scaleBuffer offset:0 atIndex:1];
    [encoder setBuffer:scaleParamsBuffer offset:0 atIndex:2];
    dispatch1d256(encoder, pipelines->scaleScalar, count);
    return true;
}

bool normalizeScalarBuffer(id<MTLDevice> device,
                           id<MTLBuffer> buffer,
                           NSUInteger count,
                           std::string* error) {
    if (buffer == nil || count == 0) {
        return false;
    }
    float* values = static_cast<float*>(buffer.contents);
    float sum = 0.0f;
    for (NSUInteger i = 0; i < count; ++i) {
        sum += values[i];
    }
    if (sum <= 0.0f) {
        return true;
    }
    const float invSum = 1.0f / sum;
    for (NSUInteger i = 0; i < count; ++i) {
        values[i] *= invSum;
    }
    return true;
}

int estimateAdaptiveSupportRadiusMetal(const float* ringEnergy,
                                       const float* ringPeak,
                                       int radiusMax,
                                       float totalEnergy,
                                       float globalPeak) {
    if (radiusMax < 0 || totalEnergy <= 1e-6f || globalPeak <= 1e-6f) {
        return std::max(4, radiusMax);
    }
    std::vector<float> outsidePeak(static_cast<std::size_t>(radiusMax + 2), 0.0f);
    for (int r = radiusMax; r >= 0; --r) {
        outsidePeak[static_cast<std::size_t>(r)] = std::max(ringPeak[static_cast<std::size_t>(r)],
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

int log2Int(int value) {
    int result = 0;
    int current = std::max(1, value);
    while (current > 1) {
        current >>= 1;
        ++result;
    }
    return result;
}

void normalizeScalarImageHost(std::vector<float>* image) {
    if (image == nullptr) {
        return;
    }
    float sum = 0.0f;
    for (float value : *image) {
        sum += value;
    }
    if (sum <= 0.0f) {
        return;
    }
    const float invSum = 1.0f / sum;
    for (float& value : *image) {
        value *= invSum;
    }
}

bool encodeBatchedForwardFft(id<MTLComputeCommandEncoder> encoder,
                             PipelineBundle* pipelines,
                             id<MTLBuffer> src,
                             id<MTLBuffer> scratch,
                             int length,
                             int batchCount,
                             std::string* error) {
    if (encoder == nil || pipelines == nullptr || src == nil || scratch == nil || length <= 0 || batchCount <= 0 || !isPowerOfTwo(length)) {
        if (error) *error = "metal-invalid-batched-fft";
        return false;
    }
    const BatchFftParamsGpu fftParams {length, log2Int(length), length, batchCount};
    id<MTLBuffer> fftParamsBuffer = makeParamBuffer(pipelines->device, fftParams, error);
    if (fftParamsBuffer == nil) {
        return false;
    }
    [encoder setBuffer:src offset:0 atIndex:0];
    [encoder setBuffer:scratch offset:0 atIndex:1];
    [encoder setBuffer:fftParamsBuffer offset:0 atIndex:2];
    dispatch2d(encoder, pipelines->bitReverseBatched, length, batchCount);

    id<MTLBuffer> stageSrc = scratch;
    id<MTLBuffer> stageDst = src;
    for (int stageSize = 2; stageSize <= length; stageSize <<= 1) {
        const BatchFftStageParamsGpu stageParams {length, stageSize / 2, stageSize, length, batchCount, 0};
        id<MTLBuffer> stageParamsBuffer = makeParamBuffer(pipelines->device, stageParams, error);
        if (stageParamsBuffer == nil) {
            return false;
        }
        [encoder setBuffer:stageSrc offset:0 atIndex:0];
        [encoder setBuffer:stageDst offset:0 atIndex:1];
        [encoder setBuffer:stageParamsBuffer offset:0 atIndex:2];
        dispatch2d(encoder, pipelines->fftBatchedStage, length / 2, batchCount);
        std::swap(stageSrc, stageDst);
    }
    if (stageSrc != src) {
        [encoder setBuffer:stageSrc offset:0 atIndex:0];
        [encoder setBuffer:src offset:0 atIndex:1];
        [encoder setBuffer:fftParamsBuffer offset:0 atIndex:2];
        dispatch2d(encoder, pipelines->copyComplexBatched, length, batchCount);
    }
    return true;
}

bool encodeBatchedInverseFft(id<MTLComputeCommandEncoder> encoder,
                             PipelineBundle* pipelines,
                             id<MTLBuffer> src,
                             id<MTLBuffer> scratch,
                             int length,
                             int batchCount,
                             std::string* error) {
    if (encoder == nil || pipelines == nullptr || src == nil || scratch == nil || length <= 0 || batchCount <= 0 || !isPowerOfTwo(length)) {
        if (error) *error = "metal-invalid-batched-ifft";
        return false;
    }
    const BatchFftParamsGpu fftParams {length, log2Int(length), length, batchCount};
    id<MTLBuffer> fftParamsBuffer = makeParamBuffer(pipelines->device, fftParams, error);
    if (fftParamsBuffer == nil) {
        return false;
    }
    [encoder setBuffer:src offset:0 atIndex:0];
    [encoder setBuffer:scratch offset:0 atIndex:1];
    [encoder setBuffer:fftParamsBuffer offset:0 atIndex:2];
    dispatch2d(encoder, pipelines->bitReverseBatched, length, batchCount);

    id<MTLBuffer> stageSrc = scratch;
    id<MTLBuffer> stageDst = src;
    for (int stageSize = 2; stageSize <= length; stageSize <<= 1) {
        const BatchFftStageParamsGpu stageParams {length, stageSize / 2, stageSize, length, batchCount, 1};
        id<MTLBuffer> stageParamsBuffer = makeParamBuffer(pipelines->device, stageParams, error);
        if (stageParamsBuffer == nil) {
            return false;
        }
        [encoder setBuffer:stageSrc offset:0 atIndex:0];
        [encoder setBuffer:stageDst offset:0 atIndex:1];
        [encoder setBuffer:stageParamsBuffer offset:0 atIndex:2];
        dispatch2d(encoder, pipelines->fftBatchedStage, length / 2, batchCount);
        std::swap(stageSrc, stageDst);
    }

    if (stageSrc != src) {
        [encoder setBuffer:stageSrc offset:0 atIndex:0];
        [encoder setBuffer:src offset:0 atIndex:1];
        [encoder setBuffer:fftParamsBuffer offset:0 atIndex:2];
        dispatch2d(encoder, pipelines->copyComplexBatched, length, batchCount);
    }
    return true;
}

bool encodeTransposeComplex(id<MTLComputeCommandEncoder> encoder,
                            PipelineBundle* pipelines,
                            id<MTLBuffer> src,
                            id<MTLBuffer> dst,
                            int size,
                            std::string* error) {
    if (encoder == nil || pipelines == nullptr || src == nil || dst == nil || size <= 0) {
        if (error) *error = "metal-invalid-complex-transpose";
        return false;
    }
    const FftParamsGpu params {size, log2Int(std::max(1, size))};
    id<MTLBuffer> paramsBuffer = makeParamBuffer(pipelines->device, params, error);
    if (paramsBuffer == nil) {
        return false;
    }
    [encoder setBuffer:src offset:0 atIndex:0];
    [encoder setBuffer:dst offset:0 atIndex:1];
    [encoder setBuffer:paramsBuffer offset:0 atIndex:2];
    dispatch2d(encoder, pipelines->transposeComplex, size, size);
    return true;
}

bool encodeBluestein2dFft(id<MTLComputeCommandEncoder> encoder,
                          PipelineBundle* pipelines,
                          id<MTLBuffer> srcSpectrum,
                          id<MTLBuffer> tempSpectrum,
                          id<MTLBuffer> tempSpectrum2,
                          int size,
                          std::string* error) {
    if (encoder == nil || pipelines == nullptr || srcSpectrum == nil || tempSpectrum == nil || tempSpectrum2 == nil || size <= 0) {
        if (error) *error = "metal-invalid-bluestein-fft";
        return false;
    }
    const int convolutionLength = nextPowerOfTwo(size * 2 - 1);
    const std::size_t convolutionCount = static_cast<std::size_t>(convolutionLength) * size;
    const std::size_t chirpCount = static_cast<std::size_t>(convolutionLength);
    const std::size_t outputCount = static_cast<std::size_t>(size) * size;

    id<MTLDevice> device = pipelines->device;
    id<MTLBuffer> chirpSpatial = makeSharedBuffer(device, chirpCount * sizeof(float) * 2U, error);
    id<MTLBuffer> chirpScratch = makeSharedBuffer(device, chirpCount * sizeof(float) * 2U, error);
    id<MTLBuffer> bluesteinInput = makeSharedBuffer(device, convolutionCount * sizeof(float) * 2U, error);
    id<MTLBuffer> bluesteinScratch = makeSharedBuffer(device, convolutionCount * sizeof(float) * 2U, error);
    id<MTLBuffer> bluesteinOutput = makeSharedBuffer(device, outputCount * sizeof(float) * 2U, error);
    if (chirpSpatial == nil || chirpScratch == nil || bluesteinInput == nil || bluesteinScratch == nil || bluesteinOutput == nil) {
        return false;
    }
    std::memset(chirpSpatial.contents, 0, chirpCount * sizeof(float) * 2U);
    std::memset(chirpScratch.contents, 0, chirpCount * sizeof(float) * 2U);
    std::memset(bluesteinInput.contents, 0, convolutionCount * sizeof(float) * 2U);
    std::memset(bluesteinScratch.contents, 0, convolutionCount * sizeof(float) * 2U);
    std::memset(bluesteinOutput.contents, 0, outputCount * sizeof(float) * 2U);

    const BluesteinParamsGpu bluesteinParams {size, convolutionLength, size};
    const BluesteinParamsGpu chirpParams {size, convolutionLength, 1};
    id<MTLBuffer> chirpParamsBuffer = makeParamBuffer(device, chirpParams, error);
    id<MTLBuffer> bluesteinParamsBuffer = makeParamBuffer(device, bluesteinParams, error);
    if (chirpParamsBuffer == nil || bluesteinParamsBuffer == nil) {
        return false;
    }

    [encoder setBuffer:chirpSpatial offset:0 atIndex:0];
    [encoder setBuffer:chirpParamsBuffer offset:0 atIndex:1];
    dispatch1d256(encoder, pipelines->buildBluesteinChirp, static_cast<NSUInteger>(convolutionLength));
    if (!encodeBatchedForwardFft(encoder, pipelines, chirpSpatial, chirpScratch, convolutionLength, 1, error)) {
        return false;
    }

    [encoder setBuffer:srcSpectrum offset:0 atIndex:0];
    [encoder setBuffer:bluesteinInput offset:0 atIndex:1];
    [encoder setBuffer:bluesteinParamsBuffer offset:0 atIndex:2];
    dispatch2d(encoder, pipelines->buildBluesteinInput, convolutionLength, size);
    if (!encodeBatchedForwardFft(encoder, pipelines, bluesteinInput, bluesteinScratch, convolutionLength, size, error)) {
        return false;
    }
    [encoder setBuffer:bluesteinInput offset:0 atIndex:0];
    [encoder setBuffer:chirpSpatial offset:0 atIndex:1];
    [encoder setBuffer:tempSpectrum offset:0 atIndex:2];
    [encoder setBuffer:bluesteinParamsBuffer offset:0 atIndex:3];
    dispatch2d(encoder, pipelines->multiplyBluesteinSpectra, convolutionLength, size);
    if (!encodeBatchedInverseFft(encoder, pipelines, tempSpectrum, bluesteinScratch, convolutionLength, size, error)) {
        return false;
    }
    [encoder setBuffer:tempSpectrum offset:0 atIndex:0];
    [encoder setBuffer:bluesteinOutput offset:0 atIndex:1];
    [encoder setBuffer:bluesteinParamsBuffer offset:0 atIndex:2];
    dispatch2d(encoder, pipelines->extractBluesteinOutput, size, size);

    if (!encodeTransposeComplex(encoder, pipelines, bluesteinOutput, tempSpectrum2, size, error)) {
        return false;
    }
    [encoder setBuffer:tempSpectrum2 offset:0 atIndex:0];
    [encoder setBuffer:bluesteinInput offset:0 atIndex:1];
    [encoder setBuffer:bluesteinParamsBuffer offset:0 atIndex:2];
    dispatch2d(encoder, pipelines->buildBluesteinInput, convolutionLength, size);
    if (!encodeBatchedForwardFft(encoder, pipelines, bluesteinInput, bluesteinScratch, convolutionLength, size, error)) {
        return false;
    }
    [encoder setBuffer:bluesteinInput offset:0 atIndex:0];
    [encoder setBuffer:chirpSpatial offset:0 atIndex:1];
    [encoder setBuffer:tempSpectrum offset:0 atIndex:2];
    [encoder setBuffer:bluesteinParamsBuffer offset:0 atIndex:3];
    dispatch2d(encoder, pipelines->multiplyBluesteinSpectra, convolutionLength, size);
    if (!encodeBatchedInverseFft(encoder, pipelines, tempSpectrum, bluesteinScratch, convolutionLength, size, error)) {
        return false;
    }
    [encoder setBuffer:tempSpectrum offset:0 atIndex:0];
    [encoder setBuffer:bluesteinOutput offset:0 atIndex:1];
    [encoder setBuffer:bluesteinParamsBuffer offset:0 atIndex:2];
    dispatch2d(encoder, pipelines->extractBluesteinOutput, size, size);
    return encodeTransposeComplex(encoder, pipelines, bluesteinOutput, srcSpectrum, size, error);
}

bool encodeForwardFft(id<MTLCommandBuffer> commandBuffer,
                      id<MTLComputeCommandEncoder> encoder,
                      id<MTLBuffer> spectrum,
                      int paddedWidth,
                      int paddedHeight,
                      std::string* error) {
    return lensDiffMetalVkFFTEncodeRect(commandBuffer, encoder, spectrum, paddedWidth, paddedHeight, 1, false, error);
}

bool encodeInverseFft(id<MTLCommandBuffer> commandBuffer,
                      id<MTLComputeCommandEncoder> encoder,
                      id<MTLBuffer> spectrum,
                      int paddedWidth,
                      int paddedHeight,
                      std::string* error) {
    return lensDiffMetalVkFFTEncodeRect(commandBuffer, encoder, spectrum, paddedWidth, paddedHeight, 1, true, error);
}

bool encodeForwardFftStack(id<MTLCommandBuffer> commandBuffer,
                           id<MTLComputeCommandEncoder> encoder,
                           id<MTLBuffer> spectrum,
                           int paddedWidth,
                           int paddedHeight,
                           int imageCount,
                           std::string* error) {
    return lensDiffMetalVkFFTEncodeRect(commandBuffer, encoder, spectrum, paddedWidth, paddedHeight, imageCount, false, error);
}

bool encodeInverseFftStack(id<MTLCommandBuffer> commandBuffer,
                           id<MTLComputeCommandEncoder> encoder,
                           id<MTLBuffer> spectrum,
                           int paddedWidth,
                           int paddedHeight,
                           int imageCount,
                           std::string* error) {
    return lensDiffMetalVkFFTEncodeRect(commandBuffer, encoder, spectrum, paddedWidth, paddedHeight, imageCount, true, error);
}

bool encodeForwardFftR2C(id<MTLCommandBuffer> commandBuffer,
                         id<MTLComputeCommandEncoder> encoder,
                         id<MTLBuffer> spectrum,
                         int paddedWidth,
                         int paddedHeight,
                         std::string* error) {
    return lensDiffMetalVkFFTEncodeRect(commandBuffer, encoder, spectrum, paddedWidth, paddedHeight, 1, false, error, 1);
}

bool metalSplitFusedEnabled() {
    const char* value = std::getenv("LENSDIFF_METAL_SPLIT_FUSED");
    if (value == nullptr || *value == '\0') {
        return true;
    }
    const std::string text(value);
    return text != "0" && text != "false" && text != "FALSE" && text != "off" && text != "OFF";
}

bool metalVkfftR2CPerSliceEnabled(int paddedWidth, int paddedHeight) {
    const char* value = std::getenv("LENSDIFF_METAL_VKFFT_R2C_PER_SLICE");
    if (value != nullptr && *value != '\0') {
        const std::string text(value);
        return text != "0" && text != "false" && text != "FALSE" && text != "off" && text != "OFF";
    }
    const std::uint64_t paddedPoints =
        static_cast<std::uint64_t>(std::max(0, paddedWidth)) *
        static_cast<std::uint64_t>(std::max(0, paddedHeight));
    return paddedPoints >= 4000000ULL;
}

bool encodeMetalR2CStack(id<MTLCommandBuffer> commandBuffer,
                         id<MTLComputeCommandEncoder> encoder,
                         id<MTLBuffer> spectrum,
                         int paddedWidth,
                         int paddedHeight,
                         int imageCount,
                         bool inverse,
                         std::string* error) {
    if (imageCount > 1 && metalVkfftR2CPerSliceEnabled(paddedWidth, paddedHeight)) {
        const std::size_t sliceStrideBytes =
            (static_cast<std::size_t>(paddedWidth) + 2U) *
            static_cast<std::size_t>(paddedHeight) * sizeof(float);
        return lensDiffMetalVkFFTEncodeRectPerSlice(commandBuffer, encoder, spectrum,
                                                    paddedWidth, paddedHeight, imageCount,
                                                    sliceStrideBytes, inverse, error, 1);
    }
    return lensDiffMetalVkFFTEncodeRect(commandBuffer, encoder, spectrum,
                                        paddedWidth, paddedHeight, imageCount,
                                        inverse, error, 1);
}

bool encodeForwardFftStackR2C(id<MTLCommandBuffer> commandBuffer,
                              id<MTLComputeCommandEncoder> encoder,
                              id<MTLBuffer> spectrum,
                              int paddedWidth,
                              int paddedHeight,
                              int imageCount,
                              std::string* error) {
    return encodeMetalR2CStack(commandBuffer, encoder, spectrum, paddedWidth, paddedHeight,
                               imageCount, false, error);
}

bool encodeInverseFftStackR2C(id<MTLCommandBuffer> commandBuffer,
                              id<MTLComputeCommandEncoder> encoder,
                              id<MTLBuffer> spectrum,
                              int paddedWidth,
                              int paddedHeight,
                              int imageCount,
                              std::string* error) {
    return encodeMetalR2CStack(commandBuffer, encoder, spectrum, paddedWidth, paddedHeight,
                               imageCount, true, error);
}

bool packPlanesToRgbaMetal(id<MTLDevice> device,
                           id<MTLCommandQueue> queue,
                           PipelineBundle* pipelines,
                           id<MTLBuffer> rPlane,
                           id<MTLBuffer> gPlane,
                           id<MTLBuffer> bPlane,
                           int width,
                           int height,
                           id<MTLBuffer>* outImage,
                           std::string* error);

bool makeScalarSpectrumMetal(id<MTLDevice> device,
                             id<MTLCommandQueue> queue,
                             PipelineBundle* pipelines,
                             id<MTLBuffer> srcPlane,
                             int width,
                             int height,
                             const PaddedFftDims& dims,
                             id<MTLBuffer>* outSpectrum,
                             std::string* error) {
    const NSUInteger paddedCount = dims.paddedCount();
    const NSUInteger fftBytes = paddedCount * sizeof(float) * 2u;
    id<MTLBuffer> spectrum = makeSharedBuffer(device, fftBytes, error);
    const FftImageParamsGpu params {width, height, dims.paddedWidth, dims.paddedHeight, static_cast<int>(paddedCount), 1, 0, 0};
    id<MTLBuffer> paramsBuffer = makeParamBuffer(device, params, error);
    if (spectrum == nil || paramsBuffer == nil) {
        return false;
    }

    id<MTLCommandBuffer> commandBuffer = [queue commandBuffer];
    id<MTLComputeCommandEncoder> encoder = [commandBuffer computeCommandEncoder];
    [encoder setBuffer:srcPlane offset:0 atIndex:0];
    [encoder setBuffer:spectrum offset:0 atIndex:1];
    [encoder setBuffer:paramsBuffer offset:0 atIndex:2];
    dispatch2d(encoder, pipelines->padPlaneToComplex, dims.paddedWidth, dims.paddedHeight);
    const bool ok = encodeForwardFft(commandBuffer, encoder, spectrum, dims.paddedWidth, dims.paddedHeight, error);
    [encoder endEncoding];
    if (!finalizeEncodedCommandBuffer(commandBuffer, ok, error)) {
        return false;
    }
    *outSpectrum = spectrum;
    return true;
}

bool makeRgbChannelSpectrumMetal(id<MTLDevice> device,
                                 id<MTLCommandQueue> queue,
                                 PipelineBundle* pipelines,
                                 id<MTLBuffer> srcImage,
                                 int channelIndex,
                                 int width,
                                 int height,
                                 const PaddedFftDims& dims,
                                 id<MTLBuffer>* outSpectrum,
                                 std::string* error) {
    const NSUInteger paddedCount = dims.paddedCount();
    const NSUInteger fftBytes = paddedCount * sizeof(float) * 2u;
    id<MTLBuffer> spectrum = makeSharedBuffer(device, fftBytes, error);
    const FftImageParamsGpu params {width, height, dims.paddedWidth, dims.paddedHeight, static_cast<int>(paddedCount), 1, channelIndex, 0};
    id<MTLBuffer> paramsBuffer = makeParamBuffer(device, params, error);
    if (spectrum == nil || paramsBuffer == nil) {
        return false;
    }

    id<MTLCommandBuffer> commandBuffer = [queue commandBuffer];
    id<MTLComputeCommandEncoder> encoder = [commandBuffer computeCommandEncoder];
    [encoder setBuffer:srcImage offset:0 atIndex:0];
    [encoder setBuffer:spectrum offset:0 atIndex:1];
    [encoder setBuffer:paramsBuffer offset:0 atIndex:2];
    dispatch2d(encoder, pipelines->padRgbChannelToComplex, dims.paddedWidth, dims.paddedHeight);
    const bool ok = encodeForwardFft(commandBuffer, encoder, spectrum, dims.paddedWidth, dims.paddedHeight, error);
    [encoder endEncoding];
    if (!finalizeEncodedCommandBuffer(commandBuffer, ok, error)) {
        return false;
    }
    *outSpectrum = spectrum;
    return true;
}

bool makeRgbSpectraStackMetal(id<MTLDevice> device,
                              id<MTLCommandQueue> queue,
                              PipelineBundle* pipelines,
                              id<MTLBuffer> srcImage,
                              int width,
                              int height,
                              const PaddedFftDims& dims,
                              id<MTLBuffer>* outSpectrum,
                              std::string* error) {
    const NSUInteger paddedCount = dims.paddedCount();
    const NSUInteger stackBytes = paddedCount * 3u * sizeof(float) * 2u;
    id<MTLBuffer> spectrum = makeSharedBuffer(device, stackBytes, error);
    const FftImageParamsGpu params {width, height, dims.paddedWidth, dims.paddedHeight, static_cast<int>(paddedCount), 3, 0, 0};
    id<MTLBuffer> paramsBuffer = makeParamBuffer(device, params, error);
    if (spectrum == nil || paramsBuffer == nil) {
        return false;
    }

    id<MTLCommandBuffer> commandBuffer = [queue commandBuffer];
    id<MTLComputeCommandEncoder> encoder = [commandBuffer computeCommandEncoder];
    [encoder setBuffer:srcImage offset:0 atIndex:0];
    [encoder setBuffer:spectrum offset:0 atIndex:1];
    [encoder setBuffer:paramsBuffer offset:0 atIndex:2];
    dispatch2d(encoder, pipelines->padRgbToComplexStack, dims.paddedWidth, dims.paddedHeight * 3);
    const bool ok = encodeForwardFftStack(commandBuffer, encoder, spectrum, dims.paddedWidth, dims.paddedHeight, 3, error);
    [encoder endEncoding];
    if (!finalizeEncodedCommandBuffer(commandBuffer, ok, error)) {
        return false;
    }
    *outSpectrum = spectrum;
    return true;
}

bool makeKernelSpectrumMetal(id<MTLDevice> device,
                             id<MTLCommandQueue> queue,
                             PipelineBundle* pipelines,
                             const LensDiffKernel& kernel,
                             const PaddedFftDims& dims,
                             id<MTLBuffer>* outSpectrum,
                             std::string* error) {
    const NSUInteger paddedCount = dims.paddedCount();
    const NSUInteger fftBytes = paddedCount * sizeof(float) * 2u;
    id<MTLBuffer> kernelValues = makeSharedBufferWithBytes(device,
                                                           kernel.values.data(),
                                                           kernel.values.size() * sizeof(float),
                                                           error);
    id<MTLBuffer> spectrum = makeSharedBuffer(device, fftBytes, error);
    const FftImageParamsGpu params {0, 0, dims.paddedWidth, dims.paddedHeight, static_cast<int>(paddedCount), 1, 0, kernel.size};
    id<MTLBuffer> paramsBuffer = makeParamBuffer(device, params, error);
    if (kernelValues == nil || spectrum == nil || paramsBuffer == nil) {
        return false;
    }
    std::memset(spectrum.contents, 0, fftBytes);

    id<MTLCommandBuffer> commandBuffer = [queue commandBuffer];
    id<MTLComputeCommandEncoder> encoder = [commandBuffer computeCommandEncoder];
    [encoder setBuffer:kernelValues offset:0 atIndex:0];
    [encoder setBuffer:spectrum offset:0 atIndex:1];
    [encoder setBuffer:paramsBuffer offset:0 atIndex:2];
    dispatch2d(encoder, pipelines->scatterKernelToComplex, kernel.size, kernel.size);
    const bool ok = encodeForwardFft(commandBuffer, encoder, spectrum, dims.paddedWidth, dims.paddedHeight, error);
    [encoder endEncoding];
    if (!finalizeEncodedCommandBuffer(commandBuffer, ok, error)) {
        return false;
    }
    *outSpectrum = spectrum;
    return true;
}

bool convolveSpectrumToPlaneMetal(id<MTLDevice> device,
                                  id<MTLCommandQueue> queue,
                                  PipelineBundle* pipelines,
                                  id<MTLBuffer> imageSpectrum,
                                  id<MTLBuffer> kernelSpectrum,
                                  int width,
                                  int height,
                                  const PaddedFftDims& dims,
                                  id<MTLBuffer>* outPlane,
                                  std::string* error) {
    const NSUInteger paddedCount = dims.paddedCount();
    const NSUInteger planeCount = static_cast<NSUInteger>(width) * static_cast<NSUInteger>(height);
    const NSUInteger fftBytes = paddedCount * sizeof(float) * 2u;
    id<MTLBuffer> tempSpectrum = makeSharedBuffer(device, fftBytes, error);
    id<MTLBuffer> plane = makeSharedBuffer(device, planeCount * sizeof(float), error);
    const FftImageParamsGpu params {width, height, dims.paddedWidth, dims.paddedHeight, static_cast<int>(paddedCount), 1, 0, 0};
    id<MTLBuffer> paramsBuffer = makeParamBuffer(device, params, error);
    if (tempSpectrum == nil || plane == nil || paramsBuffer == nil) {
        return false;
    }

    id<MTLCommandBuffer> commandBuffer = [queue commandBuffer];
    id<MTLComputeCommandEncoder> encoder = [commandBuffer computeCommandEncoder];
    [encoder setBuffer:imageSpectrum offset:0 atIndex:0];
    [encoder setBuffer:kernelSpectrum offset:0 atIndex:1];
    [encoder setBuffer:tempSpectrum offset:0 atIndex:2];
    dispatch1d256(encoder, pipelines->multiplyComplex, paddedCount);
    const bool ok = encodeInverseFft(commandBuffer, encoder, tempSpectrum, dims.paddedWidth, dims.paddedHeight, error);
    [encoder setBuffer:tempSpectrum offset:0 atIndex:0];
    [encoder setBuffer:plane offset:0 atIndex:1];
    [encoder setBuffer:paramsBuffer offset:0 atIndex:2];
    dispatch2d(encoder, pipelines->extractRealPlane, width, height);
    [encoder endEncoding];
    if (!finalizeEncodedCommandBuffer(commandBuffer, ok, error)) {
        return false;
    }
    *outPlane = plane;
    return true;
}

bool convolveRgbSpectrumStackToImageMetal(id<MTLDevice> device,
                                          id<MTLCommandQueue> queue,
                                          PipelineBundle* pipelines,
                                          id<MTLBuffer> imageSpectrumStack,
                                          id<MTLBuffer> kernelSpectrum,
                                          int width,
                                          int height,
                                          const PaddedFftDims& dims,
                                          id<MTLBuffer>* outImage,
                                          std::string* error) {
    const NSUInteger paddedCount = dims.paddedCount();
    const NSUInteger stackBytes = paddedCount * 3u * sizeof(float) * 2u;
    const NSUInteger planeCount = static_cast<NSUInteger>(width) * static_cast<NSUInteger>(height);
    id<MTLBuffer> tempSpectrum = makeSharedBuffer(device, stackBytes, error);
    id<MTLBuffer> rPlane = makeSharedBuffer(device, planeCount * sizeof(float), error);
    id<MTLBuffer> gPlane = makeSharedBuffer(device, planeCount * sizeof(float), error);
    id<MTLBuffer> bPlane = makeSharedBuffer(device, planeCount * sizeof(float), error);
    const BatchFftParamsGpu batchParams {static_cast<int>(paddedCount), 0, static_cast<int>(paddedCount), 3};
    id<MTLBuffer> batchParamsBuffer = makeParamBuffer(device, batchParams, error);
    const FftImageParamsGpu planeParams {width, height, dims.paddedWidth, dims.paddedHeight, static_cast<int>(paddedCount), 3, 0, 0};
    id<MTLBuffer> planeParamsBuffer = makeParamBuffer(device, planeParams, error);
    if (tempSpectrum == nil || rPlane == nil || gPlane == nil || bPlane == nil ||
        batchParamsBuffer == nil || planeParamsBuffer == nil) {
        return false;
    }

    id<MTLCommandBuffer> commandBuffer = [queue commandBuffer];
    id<MTLComputeCommandEncoder> encoder = [commandBuffer computeCommandEncoder];
    [encoder setBuffer:kernelSpectrum offset:0 atIndex:0];
    [encoder setBuffer:imageSpectrumStack offset:0 atIndex:1];
    [encoder setBuffer:tempSpectrum offset:0 atIndex:2];
    [encoder setBuffer:batchParamsBuffer offset:0 atIndex:3];
    dispatch1d256(encoder, pipelines->multiplySharedDriverStack, paddedCount);
    const bool ok = encodeInverseFftStack(commandBuffer, encoder, tempSpectrum, dims.paddedWidth, dims.paddedHeight, 3, error);
    [encoder setBuffer:tempSpectrum offset:0 atIndex:0];
    [encoder setBuffer:rPlane offset:0 atIndex:1];
    [encoder setBuffer:planeParamsBuffer offset:0 atIndex:2];
    dispatch2d(encoder, pipelines->extractRealPlane, width, height);
    [encoder setBuffer:tempSpectrum offset:static_cast<NSUInteger>(paddedCount * sizeof(float) * 2u) atIndex:0];
    [encoder setBuffer:gPlane offset:0 atIndex:1];
    [encoder setBuffer:planeParamsBuffer offset:0 atIndex:2];
    dispatch2d(encoder, pipelines->extractRealPlane, width, height);
    [encoder setBuffer:tempSpectrum offset:static_cast<NSUInteger>(paddedCount * 2u * sizeof(float) * 2u) atIndex:0];
    [encoder setBuffer:bPlane offset:0 atIndex:1];
    [encoder setBuffer:planeParamsBuffer offset:0 atIndex:2];
    dispatch2d(encoder, pipelines->extractRealPlane, width, height);
    [encoder endEncoding];
    if (!finalizeEncodedCommandBuffer(commandBuffer, ok, error)) {
        return false;
    }
    return packPlanesToRgbaMetal(device, queue, pipelines, rPlane, gPlane, bPlane, width, height, outImage, error);
}

// Stacked field convolution for Mono: every zone's kernel spectrum is
// replicated across the 3 RGB slices and the single source spectrum is
// replicated across zones, so all zoneCount * 3 convolutions share one
// batched inverse and one command buffer (the CUDA stacked field path).
// Output is a single buffer holding zoneCount RGBA images, in zone order.
bool convolveRgbFieldStackMetal(id<MTLDevice> device,
                                id<MTLCommandQueue> queue,
                                PipelineBundle* pipelines,
                                id<MTLBuffer> imageSpectrumStack,
                                const std::vector<id<MTLBuffer>>& kernelSpectra,
                                int width,
                                int height,
                                const PaddedFftDims& dims,
                                id<MTLBuffer>* outZoneStack,
                                std::string* error) {
    if (outZoneStack == nullptr) {
        return false;
    }
    const int zoneCount = static_cast<int>(kernelSpectra.size());
    if (zoneCount <= 0) {
        return false;
    }
    const NSUInteger paddedCount = dims.paddedCount();
    const NSUInteger sliceBytes = paddedCount * sizeof(float) * 2u;
    const NSUInteger planeCount = static_cast<NSUInteger>(width) * static_cast<NSUInteger>(height);
    const int batchCount = zoneCount * 3;
    const NSUInteger stackBytes = sliceBytes * static_cast<NSUInteger>(batchCount);
    id<MTLBuffer> sourceStack = makeSharedBuffer(device, stackBytes, error);
    id<MTLBuffer> kernelStack = makeSharedBuffer(device, stackBytes, error);
    id<MTLBuffer> tempSpectrum = makeSharedBuffer(device, stackBytes, error);
    id<MTLBuffer> planeStack = makeSharedBuffer(device, planeCount * static_cast<NSUInteger>(batchCount) * sizeof(float), error);
    id<MTLBuffer> zoneStack = makeSharedBuffer(device, planeCount * static_cast<NSUInteger>(zoneCount) * 4u * sizeof(float), error);
    if (sourceStack == nil || kernelStack == nil || tempSpectrum == nil || planeStack == nil || zoneStack == nil) {
        return false;
    }
    for (int zone = 0; zone < zoneCount; ++zone) {
        if (kernelSpectra[static_cast<std::size_t>(zone)] == nil) {
            return false;
        }
        for (int channel = 0; channel < 3; ++channel) {
            const NSUInteger slice = static_cast<NSUInteger>(zone * 3 + channel);
            std::memcpy(static_cast<char*>(sourceStack.contents) + sliceBytes * slice,
                        static_cast<const char*>(imageSpectrumStack.contents) + sliceBytes * static_cast<NSUInteger>(channel),
                        sliceBytes);
            std::memcpy(static_cast<char*>(kernelStack.contents) + sliceBytes * slice,
                        kernelSpectra[static_cast<std::size_t>(zone)].contents,
                        sliceBytes);
        }
    }
    const BatchFftParamsGpu batchParams {static_cast<int>(paddedCount), 0, static_cast<int>(paddedCount), batchCount};
    id<MTLBuffer> batchParamsBuffer = makeParamBuffer(device, batchParams, error);
    const FftImageParamsGpu planeParams {width, height, dims.paddedWidth, dims.paddedHeight,
                                         static_cast<int>(paddedCount), batchCount, 0, 0};
    id<MTLBuffer> planeParamsBuffer = makeParamBuffer(device, planeParams, error);
    const StackImageParamsGpu stackParams {width, height, zoneCount, static_cast<int>(planeCount)};
    id<MTLBuffer> stackParamsBuffer = makeParamBuffer(device, stackParams, error);
    if (batchParamsBuffer == nil || planeParamsBuffer == nil || stackParamsBuffer == nil) {
        return false;
    }
    id<MTLCommandBuffer> commandBuffer = [queue commandBuffer];
    id<MTLComputeCommandEncoder> encoder = [commandBuffer computeCommandEncoder];
    [encoder setBuffer:sourceStack offset:0 atIndex:0];
    [encoder setBuffer:kernelStack offset:0 atIndex:1];
    [encoder setBuffer:tempSpectrum offset:0 atIndex:2];
    [encoder setBuffer:batchParamsBuffer offset:0 atIndex:3];
    dispatch2d(encoder, pipelines->multiplyComplexPairsStack, static_cast<int>(paddedCount), batchCount);
    const bool ok = encodeInverseFftStack(commandBuffer, encoder, tempSpectrum, dims.paddedWidth, dims.paddedHeight, batchCount, error);
    for (int slice = 0; slice < batchCount; ++slice) {
        [encoder setBuffer:tempSpectrum offset:sliceBytes * static_cast<NSUInteger>(slice) atIndex:0];
        [encoder setBuffer:planeStack offset:planeCount * static_cast<NSUInteger>(slice) * sizeof(float) atIndex:1];
        [encoder setBuffer:planeParamsBuffer offset:0 atIndex:2];
        dispatch2d(encoder, pipelines->extractRealPlane, width, height);
    }
    [encoder setBuffer:planeStack offset:0 atIndex:0];
    [encoder setBuffer:zoneStack offset:0 atIndex:1];
    [encoder setBuffer:stackParamsBuffer offset:0 atIndex:2];
    dispatch2d(encoder, pipelines->packPlaneTripletsToRgbaStack, width, height * zoneCount);
    [encoder endEncoding];
    if (!finalizeEncodedCommandBuffer(commandBuffer, ok, error)) {
        return false;
    }
    *outZoneStack = zoneStack;
    return true;
}

// VkFFT R2C driver spectrum: pad into a stride-(paddedWidth + 2)
// real plane and transform in place. That stride equals 2 * halfWidth
// floats, so the work buffer is already the contiguous half-width
// complex layout the multiply kernel expects (no unrepack copy).
bool makeScalarSpectrumVkFFTR2CMetal(id<MTLDevice> device,
                                     id<MTLCommandQueue> queue,
                                     PipelineBundle* pipelines,
                                     id<MTLBuffer> srcPlane,
                                     int width,
                                     int height,
                                     const PaddedFftDims& dims,
                                     id<MTLBuffer>* outSpectrum,
                                     std::string* error) {
    const int halfWidth = dims.paddedWidth / 2 + 1;
    const NSUInteger workBytes = static_cast<NSUInteger>(dims.paddedWidth + 2) *
                                 static_cast<NSUInteger>(dims.paddedHeight) * sizeof(float);
    id<MTLBuffer> work = makeSharedBuffer(device, workBytes, error);
    const R2CParamsGpu params {width, height, dims.paddedWidth, dims.paddedHeight, dims.paddedWidth + 2, halfWidth, 0, 0.0f};
    id<MTLBuffer> paramsBuffer = makeParamBuffer(device, params, error);
    if (work == nil || paramsBuffer == nil) {
        return false;
    }
    id<MTLCommandBuffer> commandBuffer = [queue commandBuffer];
    id<MTLComputeCommandEncoder> encoder = [commandBuffer computeCommandEncoder];
    [encoder setBuffer:srcPlane offset:0 atIndex:0];
    [encoder setBuffer:work offset:0 atIndex:1];
    [encoder setBuffer:paramsBuffer offset:0 atIndex:2];
    dispatch2d(encoder, pipelines->padPlaneToRealStride, dims.paddedWidth + 2, dims.paddedHeight);
    const bool ok = encodeForwardFftR2C(commandBuffer, encoder, work, dims.paddedWidth, dims.paddedHeight, error);
    [encoder endEncoding];
    if (!finalizeEncodedCommandBuffer(commandBuffer, ok, error)) {
        return false;
    }
    *outSpectrum = work;
    return true;
}

bool makeKernelSpectrumVkFFTR2CMetal(id<MTLDevice> device,
                                     id<MTLCommandQueue> queue,
                                     PipelineBundle* pipelines,
                                     const LensDiffKernel& kernel,
                                     const PaddedFftDims& dims,
                                     id<MTLBuffer>* outSpectrum,
                                     std::string* error) {
    const int halfWidth = dims.paddedWidth / 2 + 1;
    const NSUInteger workBytes = static_cast<NSUInteger>(dims.paddedWidth + 2) *
                                 static_cast<NSUInteger>(dims.paddedHeight) * sizeof(float);
    id<MTLBuffer> kernelValues = makeSharedBufferWithBytes(device, kernel.values.data(),
                                                           kernel.values.size() * sizeof(float), error);
    id<MTLBuffer> work = makeSharedBuffer(device, workBytes, error);
    const R2CParamsGpu params {0, 0, dims.paddedWidth, dims.paddedHeight, dims.paddedWidth + 2, halfWidth,
                               kernel.size, 0.0f};
    id<MTLBuffer> paramsBuffer = makeParamBuffer(device, params, error);
    if (kernelValues == nil || work == nil || paramsBuffer == nil) {
        return false;
    }
    std::memset(work.contents, 0, workBytes);
    id<MTLCommandBuffer> commandBuffer = [queue commandBuffer];
    id<MTLComputeCommandEncoder> encoder = [commandBuffer computeCommandEncoder];
    [encoder setBuffer:kernelValues offset:0 atIndex:0];
    [encoder setBuffer:work offset:0 atIndex:1];
    [encoder setBuffer:paramsBuffer offset:0 atIndex:2];
    dispatch2d(encoder, pipelines->scatterKernelToRealStride, kernel.size, kernel.size);
    const bool ok = encodeForwardFftR2C(commandBuffer, encoder, work, dims.paddedWidth, dims.paddedHeight, error);
    [encoder endEncoding];
    if (!finalizeEncodedCommandBuffer(commandBuffer, ok, error)) {
        return false;
    }
    *outSpectrum = work;
    return true;
}

// Multiply driver x kernel stacks at half width directly into the
// VkFFT R2C work layout (same byte layout as the contiguous half
// spectrum, slice-major), inverse each slice in place, then run the
// fused extract+map kernel that reads the clamped frame region straight
// out of the padded work stack and writes RGBA (no per-bin planes).
// Mono RGB fast path: half-width VkFFT R2C over the three redistributed
// channels with one cached monochrome kernel spectrum, shared-kernel
// multiply, batched inverse, and a fused extract to RGBA.
bool convolveMonoRgbVkFFTR2CToImageMetal(id<MTLDevice> device,
                                         id<MTLCommandQueue> queue,
                                         PipelineBundle* pipelines,
                                         id<MTLBuffer> rgbSource,
                                         id<MTLBuffer> kernelSpectrum,
                                         int width,
                                         int height,
                                         const PaddedFftDims& dims,
                                         float shoulder,
                                         id<MTLBuffer>* outImage,
                                         std::string* error) {
    if (outImage == nullptr) {
        return false;
    }
    const int halfWidth = dims.paddedWidth / 2 + 1;
    const NSUInteger halfCount = static_cast<NSUInteger>(halfWidth) *
                                 static_cast<NSUInteger>(dims.paddedHeight);
    const NSUInteger rowStrideFloats = static_cast<NSUInteger>(dims.paddedWidth + 2);
    const NSUInteger sliceStrideFloats = rowStrideFloats * static_cast<NSUInteger>(dims.paddedHeight);
    const NSUInteger planeCount = static_cast<NSUInteger>(width) * static_cast<NSUInteger>(height);
    id<MTLBuffer> workStack = makeSharedBuffer(device, sliceStrideFloats * 3u * sizeof(float), error);
    id<MTLBuffer> image = makeSharedBuffer(device, planeCount * 4u * sizeof(float), error);
    const RgbR2CParamsGpu params {width, height, dims.paddedWidth, dims.paddedHeight,
                                  static_cast<int>(rowStrideFloats),
                                  static_cast<int>(sliceStrideFloats),
                                  1.0f / static_cast<float>(dims.paddedWidth * dims.paddedHeight),
                                  shoulder};
    id<MTLBuffer> paramsBuffer = makeParamBuffer(device, params, error);
    const BatchFftParamsGpu batchParams {static_cast<int>(halfCount), 0,
                                         static_cast<int>(halfCount), 3};
    id<MTLBuffer> batchParamsBuffer = makeParamBuffer(device, batchParams, error);
    if (workStack == nil || image == nil || paramsBuffer == nil || batchParamsBuffer == nil) {
        return false;
    }
    id<MTLCommandBuffer> commandBuffer = [queue commandBuffer];
    id<MTLComputeCommandEncoder> encoder = [commandBuffer computeCommandEncoder];
    [encoder setBuffer:rgbSource offset:0 atIndex:0];
    [encoder setBuffer:workStack offset:0 atIndex:1];
    [encoder setBuffer:paramsBuffer offset:0 atIndex:2];
    dispatch2d(encoder, pipelines->padRgbToRealStrideStack,
               static_cast<int>(rowStrideFloats), dims.paddedHeight * 3);
    const bool forwardOk = encodeForwardFftStackR2C(commandBuffer, encoder, workStack,
                                                    dims.paddedWidth, dims.paddedHeight, 3, error);
    [encoder setBuffer:kernelSpectrum offset:0 atIndex:0];
    [encoder setBuffer:workStack offset:0 atIndex:1];
    [encoder setBuffer:batchParamsBuffer offset:0 atIndex:2];
    dispatch1d256(encoder, pipelines->multiplySharedKernelOverStack, halfCount);
    const bool inverseOk = encodeInverseFftStackR2C(commandBuffer, encoder, workStack,
                                                    dims.paddedWidth, dims.paddedHeight, 3, error);
    [encoder setBuffer:workStack offset:0 atIndex:0];
    [encoder setBuffer:image offset:0 atIndex:1];
    [encoder setBuffer:paramsBuffer offset:0 atIndex:2];
    dispatch2d(encoder, pipelines->extractClampRgbR2CStack, width, height);
    [encoder endEncoding];
    if (!finalizeEncodedCommandBuffer(commandBuffer, forwardOk && inverseOk, error)) {
        return false;
    }
    *outImage = image;
    return true;
}

bool convolveScalarSpectrumVkFFTR2CToImageMetal(id<MTLDevice> device,
                                                id<MTLCommandQueue> queue,
                                                PipelineBundle* pipelines,
                                                id<MTLBuffer> imageSpectrum,
                                                const std::vector<id<MTLBuffer>>& kernelSpectra,
                                                int width,
                                                int height,
                                                const PaddedFftDims& dims,
                                                const SpectralMapParamsGpu& mapParams,
                                                id<MTLBuffer>* outImage,
                                                std::string* error) {
    if (outImage == nullptr) {
        return false;
    }
    const int activeBins = std::min<int>(static_cast<int>(kernelSpectra.size()), kLensDiffMaxSpectralBins);
    if (activeBins <= 0) {
        return false;
    }
    const int halfWidth = dims.paddedWidth / 2 + 1;
    const NSUInteger halfCount = static_cast<NSUInteger>(halfWidth) * static_cast<NSUInteger>(dims.paddedHeight);
    const NSUInteger workSliceFloats = static_cast<NSUInteger>(dims.paddedWidth + 2) *
                                       static_cast<NSUInteger>(dims.paddedHeight);
    const NSUInteger spectrumSliceBytes = halfCount * sizeof(float) * 2u;
    const NSUInteger stackBytes = spectrumSliceBytes * static_cast<NSUInteger>(activeBins);
    const NSUInteger planeCount = static_cast<NSUInteger>(width) * static_cast<NSUInteger>(height);
    id<MTLBuffer> kernelSpectrumStack = makeSharedBuffer(device, stackBytes, error);
    id<MTLBuffer> workStack = makeSharedBuffer(device, workSliceFloats * static_cast<NSUInteger>(activeBins) * sizeof(float), error);
    id<MTLBuffer> image = makeSharedBuffer(device, planeCount * 4u * sizeof(float), error);
    if (kernelSpectrumStack == nil || workStack == nil || image == nil) {
        return false;
    }
    for (int i = 0; i < activeBins; ++i) {
        if (kernelSpectra[static_cast<std::size_t>(i)] == nil) {
            return false;
        }
        std::memcpy(static_cast<char*>(kernelSpectrumStack.contents) + spectrumSliceBytes * static_cast<NSUInteger>(i),
                    kernelSpectra[static_cast<std::size_t>(i)].contents,
                    spectrumSliceBytes);
    }
    const BatchFftParamsGpu batchParams {static_cast<int>(halfCount), 0, static_cast<int>(halfCount), activeBins};
    id<MTLBuffer> batchParamsBuffer = makeParamBuffer(device, batchParams, error);
    SpectralR2CMapParamsGpu r2cMapParams {};
    r2cMapParams.width = width;
    r2cMapParams.height = height;
    r2cMapParams.binCount = mapParams.binCount;
    r2cMapParams.activeBins = activeBins;
    r2cMapParams.chromaticAffectsLuma = mapParams.chromaticAffectsLuma;
    r2cMapParams.rowStrideFloats = dims.paddedWidth + 2;
    r2cMapParams.sliceStrideFloats = static_cast<int>(workSliceFloats);
    r2cMapParams.scale = 1.0f / static_cast<float>(dims.paddedWidth * dims.paddedHeight);
    r2cMapParams.spectrumForce = mapParams.spectrumForce;
    r2cMapParams.spectrumSaturation = mapParams.spectrumSaturation;
    for (int i = 0; i < kLensDiffMaxSpectralBins * 3; ++i) {
        r2cMapParams.naturalMatrix[i] = mapParams.naturalMatrix[i];
        r2cMapParams.styleMatrix[i] = mapParams.styleMatrix[i];
    }
    id<MTLBuffer> r2cMapParamsBuffer = makeParamBuffer(device, r2cMapParams, error);
    if (batchParamsBuffer == nil || r2cMapParamsBuffer == nil) {
        return false;
    }
    id<MTLCommandBuffer> commandBuffer = [queue commandBuffer];
    id<MTLComputeCommandEncoder> encoder = [commandBuffer computeCommandEncoder];
    [encoder setBuffer:imageSpectrum offset:0 atIndex:0];
    [encoder setBuffer:kernelSpectrumStack offset:0 atIndex:1];
    [encoder setBuffer:workStack offset:0 atIndex:2];
    [encoder setBuffer:batchParamsBuffer offset:0 atIndex:3];
    dispatch1d256(encoder, pipelines->multiplySharedDriverStack, halfCount);
    const bool ok = encodeInverseFftStackR2C(commandBuffer, encoder, workStack, dims.paddedWidth,
                                             dims.paddedHeight, activeBins, error);
    [encoder setBuffer:workStack offset:0 atIndex:0];
    [encoder setBuffer:image offset:0 atIndex:1];
    [encoder setBuffer:r2cMapParamsBuffer offset:0 atIndex:2];
    dispatch2d(encoder, pipelines->mapSpectralR2CStack, width, height);
    [encoder endEncoding];
    if (!finalizeEncodedCommandBuffer(commandBuffer, ok, error)) {
        return false;
    }
    *outImage = image;
    return true;
}

bool convolveScalarSpectrumVkFFTR2CSplitAccumulateMetal(
        id<MTLDevice> device,
        id<MTLCommandQueue> queue,
        PipelineBundle* pipelines,
        id<MTLBuffer> imageSpectrum,
        const std::vector<id<MTLBuffer>>& coreKernelSpectra,
        const std::vector<id<MTLBuffer>>& structureKernelSpectra,
        int width,
        int height,
        const PaddedFftDims& dims,
        const SpectralMapParamsGpu& mapParams,
        const LensDiffParams& lensParams,
        int zoneX,
        int zoneY,
        id<MTLBuffer> dstEffect,
        id<MTLBuffer> dstCore,
        id<MTLBuffer> dstStructure,
        std::string* error) {
    const int activeBins = std::min<int>(static_cast<int>(coreKernelSpectra.size()), kLensDiffMaxSpectralBins);
    if (activeBins <= 0 ||
        static_cast<int>(structureKernelSpectra.size()) < activeBins ||
        imageSpectrum == nil || dstEffect == nil) {
        return false;
    }
    const bool writeCore = dstCore != nil;
    const bool writeStructure = dstStructure != nil;
    id<MTLBuffer> coreTarget = writeCore ? dstCore : dstEffect;
    id<MTLBuffer> structureTarget = writeStructure ? dstStructure : dstEffect;
    const int totalSlices = activeBins * 2;
    const int halfWidth = dims.paddedWidth / 2 + 1;
    const NSUInteger halfCount = static_cast<NSUInteger>(halfWidth) *
                                 static_cast<NSUInteger>(dims.paddedHeight);
    const NSUInteger workSliceFloats = static_cast<NSUInteger>(dims.paddedWidth + 2) *
                                       static_cast<NSUInteger>(dims.paddedHeight);
    const NSUInteger spectrumSliceBytes = halfCount * sizeof(float) * 2u;
    const NSUInteger stackBytes = spectrumSliceBytes * static_cast<NSUInteger>(totalSlices);
    id<MTLBuffer> kernelSpectrumStack = makeSharedBuffer(device, stackBytes, error);
    id<MTLBuffer> workStack = makeSharedBuffer(
        device, workSliceFloats * static_cast<NSUInteger>(totalSlices) * sizeof(float), error);
    if (kernelSpectrumStack == nil || workStack == nil) {
        return false;
    }
    for (int i = 0; i < activeBins; ++i) {
        id<MTLBuffer> coreSpectrum = coreKernelSpectra[static_cast<std::size_t>(i)];
        id<MTLBuffer> structureSpectrum = structureKernelSpectra[static_cast<std::size_t>(i)];
        if (coreSpectrum == nil || structureSpectrum == nil) {
            return false;
        }
        std::memcpy(static_cast<char*>(kernelSpectrumStack.contents) +
                        spectrumSliceBytes * static_cast<NSUInteger>(i),
                    coreSpectrum.contents,
                    spectrumSliceBytes);
        std::memcpy(static_cast<char*>(kernelSpectrumStack.contents) +
                        spectrumSliceBytes * static_cast<NSUInteger>(activeBins + i),
                    structureSpectrum.contents,
                    spectrumSliceBytes);
    }
    const BatchFftParamsGpu batchParams {
        static_cast<int>(halfCount), 0, static_cast<int>(halfCount), totalSlices
    };
    id<MTLBuffer> batchParamsBuffer = makeParamBuffer(device, batchParams, error);
    SpectralR2CSplitParamsGpu splitParams {};
    splitParams.width = width;
    splitParams.height = height;
    splitParams.binCount = mapParams.binCount;
    splitParams.activeBins = activeBins;
    splitParams.chromaticAffectsLuma = mapParams.chromaticAffectsLuma;
    splitParams.rowStrideFloats = dims.paddedWidth + 2;
    splitParams.sliceStrideFloats = static_cast<int>(workSliceFloats);
    splitParams.zoneX = zoneX;
    splitParams.zoneY = zoneY;
    splitParams.regionX = 0;
    splitParams.regionY = 0;
    splitParams.regionWidth = width;
    splitParams.regionHeight = height;
    splitParams.scale = 1.0f / static_cast<float>(dims.paddedWidth * dims.paddedHeight);
    splitParams.spectrumForce = mapParams.spectrumForce;
    splitParams.spectrumSaturation = mapParams.spectrumSaturation;
    splitParams.coreShoulder = static_cast<float>(lensParams.coreShoulder);
    splitParams.structureShoulder = static_cast<float>(lensParams.structureShoulder);
    splitParams.coreGain = static_cast<float>(std::max(0.0, lensParams.coreGain));
    splitParams.structureGain = static_cast<float>(std::max(0.0, lensParams.structureGain));
    splitParams.writeCore = writeCore ? 1 : 0;
    splitParams.writeStructure = writeStructure ? 1 : 0;
    for (int i = 0; i < kLensDiffMaxSpectralBins * 3; ++i) {
        splitParams.naturalMatrix[i] = mapParams.naturalMatrix[i];
        splitParams.styleMatrix[i] = mapParams.styleMatrix[i];
    }
    id<MTLBuffer> splitParamsBuffer = makeParamBuffer(device, splitParams, error);
    if (batchParamsBuffer == nil || splitParamsBuffer == nil) {
        return false;
    }
    id<MTLCommandBuffer> commandBuffer = [queue commandBuffer];
    id<MTLComputeCommandEncoder> encoder = [commandBuffer computeCommandEncoder];
    if (commandBuffer == nil || encoder == nil) {
        if (error) *error = "metal-split-r2c-command-buffer-failed";
        return false;
    }
    [encoder setBuffer:imageSpectrum offset:0 atIndex:0];
    [encoder setBuffer:kernelSpectrumStack offset:0 atIndex:1];
    [encoder setBuffer:workStack offset:0 atIndex:2];
    [encoder setBuffer:batchParamsBuffer offset:0 atIndex:3];
    dispatch1d256(encoder, pipelines->multiplySharedDriverStack, halfCount);
    const bool ok = encodeInverseFftStackR2C(commandBuffer, encoder, workStack,
                                             dims.paddedWidth, dims.paddedHeight,
                                             totalSlices, error);
    [encoder setBuffer:workStack offset:0 atIndex:0];
    [encoder setBuffer:dstEffect offset:0 atIndex:1];
    [encoder setBuffer:coreTarget offset:0 atIndex:2];
    [encoder setBuffer:structureTarget offset:0 atIndex:3];
    [encoder setBuffer:splitParamsBuffer offset:0 atIndex:4];
    dispatch2d(encoder, pipelines->mapSpectralR2CSplitAccumulate, width, height);
    [encoder endEncoding];
    if (!finalizeEncodedCommandBuffer(commandBuffer, ok, error)) {
        return false;
    }
    return true;
}

bool convolveScalarSpectrumToPlanesStackMetal(id<MTLDevice> device,
                                              id<MTLCommandQueue> queue,
                                              PipelineBundle* pipelines,
                                              id<MTLBuffer> imageSpectrum,
                                              const std::vector<id<MTLBuffer>>& kernelSpectra,
                                              int width,
                                              int height,
                                              const PaddedFftDims& dims,
                                              std::array<id<MTLBuffer>, kLensDiffMaxSpectralBins>* outPlanes,
                                              std::string* error) {
    if (outPlanes == nullptr) {
        return false;
    }
    const int activeBins = std::min<int>(static_cast<int>(kernelSpectra.size()), kLensDiffMaxSpectralBins);
    if (activeBins <= 0) {
        return false;
    }
    const NSUInteger paddedCount = dims.paddedCount();
    const NSUInteger planeCount = static_cast<NSUInteger>(width) * static_cast<NSUInteger>(height);
    const NSUInteger spectrumSliceBytes = paddedCount * sizeof(float) * 2u;
    const NSUInteger stackBytes = spectrumSliceBytes * static_cast<NSUInteger>(activeBins);
    id<MTLBuffer> kernelSpectrumStack = makeSharedBuffer(device, stackBytes, error);
    id<MTLBuffer> tempSpectrum = makeSharedBuffer(device, stackBytes, error);
    const BatchFftParamsGpu batchParams {static_cast<int>(paddedCount), 0, static_cast<int>(paddedCount), activeBins};
    id<MTLBuffer> batchParamsBuffer = makeParamBuffer(device, batchParams, error);
    const FftImageParamsGpu planeParams {width, height, dims.paddedWidth, dims.paddedHeight, static_cast<int>(paddedCount), 1, 0, 0};
    id<MTLBuffer> planeParamsBuffer = makeParamBuffer(device, planeParams, error);
    if (kernelSpectrumStack == nil || tempSpectrum == nil ||
        batchParamsBuffer == nil || planeParamsBuffer == nil) {
        return false;
    }
    for (int i = 0; i < activeBins; ++i) {
        if (kernelSpectra[static_cast<std::size_t>(i)] == nil) {
            return false;
        }
        std::memcpy(static_cast<char*>(kernelSpectrumStack.contents) + spectrumSliceBytes * static_cast<NSUInteger>(i),
                    kernelSpectra[static_cast<std::size_t>(i)].contents,
                    spectrumSliceBytes);
        (*outPlanes)[static_cast<std::size_t>(i)] = makeSharedBuffer(device, planeCount * sizeof(float), error);
        if ((*outPlanes)[static_cast<std::size_t>(i)] == nil) {
            return false;
        }
    }

    id<MTLCommandBuffer> commandBuffer = [queue commandBuffer];
    id<MTLComputeCommandEncoder> encoder = [commandBuffer computeCommandEncoder];
    [encoder setBuffer:imageSpectrum offset:0 atIndex:0];
    [encoder setBuffer:kernelSpectrumStack offset:0 atIndex:1];
    [encoder setBuffer:tempSpectrum offset:0 atIndex:2];
    [encoder setBuffer:batchParamsBuffer offset:0 atIndex:3];
    dispatch1d256(encoder, pipelines->multiplySharedDriverStack, paddedCount);
    const bool ok = encodeInverseFftStack(commandBuffer, encoder, tempSpectrum, dims.paddedWidth, dims.paddedHeight, activeBins, error);
    for (int i = 0; i < activeBins; ++i) {
        [encoder setBuffer:tempSpectrum offset:spectrumSliceBytes * static_cast<NSUInteger>(i) atIndex:0];
        [encoder setBuffer:(*outPlanes)[static_cast<std::size_t>(i)] offset:0 atIndex:1];
        [encoder setBuffer:planeParamsBuffer offset:0 atIndex:2];
        dispatch2d(encoder, pipelines->extractRealPlane, width, height);
    }
    [encoder endEncoding];
    if (!finalizeEncodedCommandBuffer(commandBuffer, ok, error)) {
        return false;
    }
    for (int i = activeBins; i < kLensDiffMaxSpectralBins; ++i) {
        (*outPlanes)[static_cast<std::size_t>(i)] = nil;
    }
    return true;
}

bool packPlanesToRgbaMetal(id<MTLDevice> device,
                           id<MTLCommandQueue> queue,
                           PipelineBundle* pipelines,
                           id<MTLBuffer> rPlane,
                           id<MTLBuffer> gPlane,
                           id<MTLBuffer> bPlane,
                           int width,
                           int height,
                           id<MTLBuffer>* outImage,
                           std::string* error) {
    const NSUInteger pixelCount = static_cast<NSUInteger>(width) * static_cast<NSUInteger>(height);
    id<MTLBuffer> image = makeSharedBuffer(device, pixelCount * 4u * sizeof(float), error);
    const FftImageParamsGpu params {width, height, 0, 0, 1, 0, 0};
    id<MTLBuffer> paramsBuffer = makeParamBuffer(device, params, error);
    if (image == nil || paramsBuffer == nil) {
        return false;
    }

    id<MTLCommandBuffer> commandBuffer = [queue commandBuffer];
    id<MTLComputeCommandEncoder> encoder = [commandBuffer computeCommandEncoder];
    [encoder setBuffer:rPlane offset:0 atIndex:0];
    [encoder setBuffer:gPlane offset:0 atIndex:1];
    [encoder setBuffer:bPlane offset:0 atIndex:2];
    [encoder setBuffer:image offset:0 atIndex:3];
    [encoder setBuffer:paramsBuffer offset:0 atIndex:4];
    dispatch2d(encoder, pipelines->packPlanesToRgba, width, height);
    [encoder endEncoding];
    if (!commitAndWait(commandBuffer, error)) {
        return false;
    }
    *outImage = image;
    return true;
}

bool buildOpticalPrepAndRawPsfMetal(const LensDiffParams& params,
                                    int pupilSize,
                                    int rawPsfSize,
                                    id<MTLDevice> device,
                                    id<MTLCommandQueue> queue,
                                    PipelineBundle* pipelines,
                                    std::vector<float>* outPupil,
                                    std::vector<float>* outPhase,
                                    id<MTLBuffer>* outRawPsfBuffer,
                                    std::string* error) {
    if (device == nil || queue == nil || pipelines == nullptr || outPupil == nullptr ||
        outPhase == nullptr || outRawPsfBuffer == nullptr) {
        if (error) *error = "metal-optical-prep-null-target";
        return false;
    }

    const std::size_t pupilCount = static_cast<std::size_t>(pupilSize) * pupilSize;
    const std::size_t rawCount = static_cast<std::size_t>(rawPsfSize) * rawPsfSize;
    id<MTLBuffer> pupilBuffer = makeSharedBuffer(device, pupilCount * sizeof(float), error);
    id<MTLBuffer> phaseBuffer = makeSharedBuffer(device, pupilCount * sizeof(float), error);
    id<MTLBuffer> spectrumA = makeSharedBuffer(device, rawCount * sizeof(float) * 2U, error);
    id<MTLBuffer> spectrumB = makeSharedBuffer(device, rawCount * sizeof(float) * 2U, error);
    id<MTLBuffer> spectrumC = makeSharedBuffer(device, rawCount * sizeof(float) * 2U, error);
    id<MTLBuffer> rawPsfBuffer = makeSharedBuffer(device, rawCount * sizeof(float), error);
    if (pupilBuffer == nil || phaseBuffer == nil || spectrumA == nil || spectrumB == nil || spectrumC == nil || rawPsfBuffer == nil) {
        return false;
    }

    std::memset(pupilBuffer.contents, 0, pupilCount * sizeof(float));
    std::memset(phaseBuffer.contents, 0, pupilCount * sizeof(float));
    std::memset(spectrumA.contents, 0, rawCount * sizeof(float) * 2U);
    std::memset(spectrumB.contents, 0, rawCount * sizeof(float) * 2U);
    std::memset(spectrumC.contents, 0, rawCount * sizeof(float) * 2U);
    std::memset(rawPsfBuffer.contents, 0, rawCount * sizeof(float));

    id<MTLBuffer> customImageBuffer = nil;
    PupilRasterParamsGpu pupilParams {};
    pupilParams.size = pupilSize;
    pupilParams.apertureMode = static_cast<int>(params.apertureMode);
    pupilParams.apodizationMode = static_cast<int>(params.apodizationMode);
    pupilParams.bladeCount = params.bladeCount;
    pupilParams.vaneCount = params.vaneCount;
    pupilParams.roundness = static_cast<float>(params.roundness);
    pupilParams.rotationRad = static_cast<float>(params.rotationDeg * kPi / 180.0);
    pupilParams.outerRadius = 0.86f;
    pupilParams.centralObstruction = static_cast<float>(std::clamp(params.centralObstruction, 0.0, 0.95)) * pupilParams.outerRadius;
    pupilParams.vaneThickness = static_cast<float>(std::max(0.0, params.vaneThickness));
    pupilParams.pupilDecenterX = static_cast<float>(params.pupilDecenterX);
    pupilParams.pupilDecenterY = static_cast<float>(params.pupilDecenterY);
    pupilParams.starInnerRadiusRatio = 0.18f + pupilParams.roundness * 0.62f;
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
            customImageBuffer = makeSharedBufferWithBytes(device, image.values.data(), image.values.size() * sizeof(float), error);
            if (customImageBuffer == nil) {
                return false;
            }
            pupilParams.customWidth = image.width;
            pupilParams.customHeight = image.height;
            const float imageAspect = static_cast<float>(image.width) / static_cast<float>(std::max(1, image.height));
            pupilParams.fitHalfWidth = imageAspect >= 1.0f ? 1.0f : imageAspect;
            pupilParams.fitHalfHeight = imageAspect >= 1.0f ? 1.0f / imageAspect : 1.0f;
        }
    }

    if (customImageBuffer == nil) {
        const float dummy = 0.0f;
        customImageBuffer = makeSharedBufferWithBytes(device, &dummy, sizeof(dummy), error);
        if (customImageBuffer == nil) {
            return false;
        }
    }

    const bool hasPhase = HasLensDiffNonFlatPhase(params);
    PhaseRasterParamsGpu phaseParams {};
    phaseParams.size = pupilSize;
    phaseParams.hasPhase = hasPhase ? 1 : 0;
    phaseParams.rotationRad = static_cast<float>(params.rotationDeg * kPi / 180.0);
    phaseParams.outerRadius = 0.86f;
    phaseParams.pupilDecenterX = static_cast<float>(params.pupilDecenterX);
    phaseParams.pupilDecenterY = static_cast<float>(params.pupilDecenterY);
    phaseParams.phaseDefocus = static_cast<float>(params.phaseDefocus);
    phaseParams.phaseAstigmatism0 = static_cast<float>(params.phaseAstigmatism0);
    phaseParams.phaseAstigmatism45 = static_cast<float>(params.phaseAstigmatism45);
    phaseParams.phaseComaX = static_cast<float>(params.phaseComaX);
    phaseParams.phaseComaY = static_cast<float>(params.phaseComaY);
    phaseParams.phaseSpherical = static_cast<float>(params.phaseSpherical);
    phaseParams.phaseTrefoilX = static_cast<float>(params.phaseTrefoilX);
    phaseParams.phaseTrefoilY = static_cast<float>(params.phaseTrefoilY);
    phaseParams.phaseSecondaryAstigmatism0 = static_cast<float>(params.phaseSecondaryAstigmatism0);
    phaseParams.phaseSecondaryAstigmatism45 = static_cast<float>(params.phaseSecondaryAstigmatism45);
    phaseParams.phaseQuadrafoil0 = static_cast<float>(params.phaseQuadrafoil0);
    phaseParams.phaseQuadrafoil45 = static_cast<float>(params.phaseQuadrafoil45);
    phaseParams.phaseSecondaryComaX = static_cast<float>(params.phaseSecondaryComaX);
    phaseParams.phaseSecondaryComaY = static_cast<float>(params.phaseSecondaryComaY);

    id<MTLBuffer> pupilParamsBuffer = makeParamBuffer(device, pupilParams, error);
    id<MTLBuffer> phaseParamsBuffer = makeParamBuffer(device, phaseParams, error);
    const EmbedComplexParamsGpu embedParams {pupilSize, rawPsfSize, std::max(0, (rawPsfSize - pupilSize) / 2)};
    id<MTLBuffer> embedParamsBuffer = makeParamBuffer(device, embedParams, error);
    if (pupilParamsBuffer == nil || phaseParamsBuffer == nil || embedParamsBuffer == nil) {
        return false;
    }

    id<MTLCommandBuffer> commandBuffer = [queue commandBuffer];
    if (commandBuffer == nil) {
        if (error) *error = "metal-command-buffer-create-failed";
        return false;
    }
    id<MTLComputeCommandEncoder> encoder = [commandBuffer computeCommandEncoder];
    if (encoder == nil) {
        if (error) *error = "metal-compute-encoder-create-failed";
        return false;
    }

    [encoder setBuffer:customImageBuffer offset:0 atIndex:0];
    [encoder setBuffer:pupilBuffer offset:0 atIndex:1];
    [encoder setBuffer:pupilParamsBuffer offset:0 atIndex:2];
    dispatch2d(encoder, pipelines->buildPupil, pupilSize, pupilSize);

    [encoder setBuffer:phaseBuffer offset:0 atIndex:0];
    [encoder setBuffer:phaseParamsBuffer offset:0 atIndex:1];
    dispatch2d(encoder, pipelines->buildPhase, pupilSize, pupilSize);

    [encoder setBuffer:pupilBuffer offset:0 atIndex:0];
    [encoder setBuffer:phaseBuffer offset:0 atIndex:1];
    [encoder setBuffer:spectrumA offset:0 atIndex:2];
    [encoder setBuffer:embedParamsBuffer offset:0 atIndex:3];
    dispatch2d(encoder, pipelines->embedComplexPupil, pupilSize, pupilSize);

    bool gpuRawPsfBuilt = false;
    if (isPowerOfTwo(rawPsfSize)) {
        const FftParamsGpu fftParams {rawPsfSize, log2Int(rawPsfSize)};
        id<MTLBuffer> fftParamsBuffer = makeParamBuffer(device, fftParams, error);
        if (fftParamsBuffer == nil) {
            [encoder endEncoding];
            return false;
        }
        [encoder setBuffer:spectrumA offset:0 atIndex:0];
        [encoder setBuffer:spectrumB offset:0 atIndex:1];
        [encoder setBuffer:fftParamsBuffer offset:0 atIndex:2];
        dispatch2d(encoder, pipelines->bitReverseRows, rawPsfSize, rawPsfSize);

        id<MTLBuffer> rowSrc = spectrumB;
        id<MTLBuffer> rowDst = spectrumA;
        for (int stageSize = 2; stageSize <= rawPsfSize; stageSize <<= 1) {
            const FftStageParamsGpu stageParams {rawPsfSize, stageSize / 2, stageSize};
            id<MTLBuffer> stageParamsBuffer = makeParamBuffer(device, stageParams, error);
            if (stageParamsBuffer == nil) {
                [encoder endEncoding];
                return false;
            }
            [encoder setBuffer:rowSrc offset:0 atIndex:0];
            [encoder setBuffer:rowDst offset:0 atIndex:1];
            [encoder setBuffer:stageParamsBuffer offset:0 atIndex:2];
            dispatch2d(encoder, pipelines->fftRowsStage, rawPsfSize / 2, rawPsfSize);
            std::swap(rowSrc, rowDst);
        }

        [encoder setBuffer:rowSrc offset:0 atIndex:0];
        [encoder setBuffer:rowDst offset:0 atIndex:1];
        [encoder setBuffer:fftParamsBuffer offset:0 atIndex:2];
        dispatch2d(encoder, pipelines->bitReverseColumns, rawPsfSize, rawPsfSize);

        id<MTLBuffer> colSrc = rowDst;
        id<MTLBuffer> colDst = rowSrc;
        for (int stageSize = 2; stageSize <= rawPsfSize; stageSize <<= 1) {
            const FftStageParamsGpu stageParams {rawPsfSize, stageSize / 2, stageSize};
            id<MTLBuffer> stageParamsBuffer = makeParamBuffer(device, stageParams, error);
            if (stageParamsBuffer == nil) {
                [encoder endEncoding];
                return false;
            }
            [encoder setBuffer:colSrc offset:0 atIndex:0];
            [encoder setBuffer:colDst offset:0 atIndex:1];
            [encoder setBuffer:stageParamsBuffer offset:0 atIndex:2];
            dispatch2d(encoder, pipelines->fftColumnsStage, rawPsfSize, rawPsfSize / 2);
            std::swap(colSrc, colDst);
        }

        [encoder setBuffer:colSrc offset:0 atIndex:0];
        [encoder setBuffer:rawPsfBuffer offset:0 atIndex:1];
        [encoder setBuffer:fftParamsBuffer offset:0 atIndex:2];
        dispatch2d(encoder, pipelines->extractShiftedIntensity, rawPsfSize, rawPsfSize);
        gpuRawPsfBuilt = true;
    } else {
        // 5-smooth non-power-of-two raw grids are fast in VkFFT; the legacy
        // Bluestein path inflated them to the next power of two.
        if (!lensDiffMetalVkFFTEncodeRect(commandBuffer, encoder, spectrumA,
                                          rawPsfSize, rawPsfSize, 1, false, error)) {
            [encoder endEncoding];
            return false;
        }
        const FftParamsGpu fftParams {rawPsfSize, log2Int(std::max(1, rawPsfSize))};
        id<MTLBuffer> fftParamsBuffer = makeParamBuffer(device, fftParams, error);
        if (fftParamsBuffer == nil) {
            [encoder endEncoding];
            return false;
        }
        [encoder setBuffer:spectrumA offset:0 atIndex:0];
        [encoder setBuffer:rawPsfBuffer offset:0 atIndex:1];
        [encoder setBuffer:fftParamsBuffer offset:0 atIndex:2];
        dispatch2d(encoder, pipelines->extractShiftedIntensity, rawPsfSize, rawPsfSize);
        gpuRawPsfBuilt = true;
    }

    [encoder endEncoding];
    if (!commitAndWait(commandBuffer, error)) {
        return false;
    }

    const float* pupilValues = static_cast<const float*>(pupilBuffer.contents);
    const float* phaseValues = static_cast<const float*>(phaseBuffer.contents);
    outPupil->assign(pupilValues, pupilValues + pupilCount);
    outPhase->assign(phaseValues, phaseValues + pupilCount);

    if (!gpuRawPsfBuilt) {
        if (error) *error = "metal-raw-psf-build-failed";
        return false;
    }
    // Keep the raw PSF in its shared GPU buffer: finalize consumes it directly
    // through resampleRawPsf instead of copying to the host and back. Raw-PSF
    // normalization is mathematically cancelled by the base-kernel normalize
    // in finalize.
    *outRawPsfBuffer = rawPsfBuffer;
    return true;
}

bool finalizePsfBankMetal(id<MTLDevice> device,
                          id<MTLCommandQueue> queue,
                          PipelineBundle* pipelines,
                          const LensDiffParams& params,
                          const LensDiffPsfBankKey& key,
                          const std::vector<float>& pupil,
                          const std::vector<float>& phaseWaves,
                          int pupilSize,
                          id<MTLBuffer> rawPsfBuffer,
                          int rawPsfSize,
                          const std::vector<float>& wavelengths,
                          float scaleBase,
                          LensDiffPsfBankCache* cache,
                          MetalPsfBuildContext* buildContext,
                          std::string* error) {
    if (cache == nullptr || pipelines == nullptr || device == nil || queue == nil || rawPsfBuffer == nil) {
        if (error) *error = "metal-null-psf-cache-or-inputs";
        return false;
    }
    MetalPsfBuildContext localBuildContext {};
    localBuildContext.device = device;
    MetalPsfBuildContext* psfContext = buildContext != nullptr ? buildContext : &localBuildContext;
    *cache = {};
    cache->valid = true;
    cache->key = key;
    cache->supportRadiusPx = 4;
    cache->pupilDisplay = pupil;
    cache->pupilDisplaySize = pupilSize;
    cache->phaseDisplay = phaseWaves;
    cache->phaseDisplaySize = pupilSize;
    const bool keepCoreStructure =
        params.lookMode == LensDiffLookMode::Split ||
        params.debugView == LensDiffDebugView::Core ||
        params.debugView == LensDiffDebugView::Structure;
    cache->trimmedCoreStructure = !keepCoreStructure;
    cache->bins.clear();
    cache->bins.reserve(wavelengths.size());
    if (wavelengths.empty()) {
        return true;
    }

    const int supportRadius = std::max(4, ResolveLensDiffMaxKernelRadiusPx(params));
    const int kernelSize = supportRadius * 2 + 1;
    const NSUInteger kernelCount = static_cast<NSUInteger>(kernelSize) * static_cast<NSUInteger>(kernelSize);
    const KernelShapeParamsGpu shapeParams {kernelSize, kernelSize / 2};
    const ConvolutionParamsGpu resampleParams {0, rawPsfSize, kernelSize, supportRadius};
    const float gain = 1.0f + std::max(0.0f, static_cast<float>(params.anisotropyEmphasis)) * 4.0f;
    const int binCount = static_cast<int>(wavelengths.size());
    const NSUInteger ringCount = static_cast<NSUInteger>(shapeParams.radiusMax + 1);
    id<MTLBuffer> shapeParamsBuffer = makeParamBuffer(device, shapeParams, error);
    id<MTLBuffer> resampleParamsBuffer = makeParamBuffer(device, resampleParams, error);
    id<MTLBuffer> gainBuffer = makeSharedBufferWithBytes(device, &gain, sizeof(float), error);
    if (shapeParamsBuffer == nil || resampleParamsBuffer == nil || gainBuffer == nil) {
        return false;
    }

    std::vector<id<MTLBuffer>> baseKernels(static_cast<std::size_t>(binCount), nil);
    std::vector<id<MTLBuffer>> meanKernels(static_cast<std::size_t>(binCount), nil);
    std::vector<id<MTLBuffer>> shapedKernels(static_cast<std::size_t>(binCount), nil);
    std::vector<id<MTLBuffer>> structureKernels(static_cast<std::size_t>(binCount), nil);
    std::vector<id<MTLBuffer>> ringSums(static_cast<std::size_t>(binCount), nil);
    std::vector<id<MTLBuffer>> ringCounts(static_cast<std::size_t>(binCount), nil);
    std::vector<id<MTLBuffer>> ringEnergy(static_cast<std::size_t>(binCount), nil);
    std::vector<id<MTLBuffer>> ringPeak(static_cast<std::size_t>(binCount), nil);
    std::vector<id<MTLBuffer>> invScaleBuffers(static_cast<std::size_t>(binCount), nil);

    // Stage 1: all wavelengths in one command buffer (resample -> normalize ->
    // azimuthal mean -> reshape -> structure -> ring histograms). Previously
    // each wavelength committed and waited separately.
    const auto stage1Start = std::chrono::steady_clock::now();
    id<MTLCommandBuffer> commandBuffer = [queue commandBuffer];
    if (commandBuffer == nil) {
        if (error) *error = "metal-psf-command-buffer-create-failed";
        return false;
    }
    id<MTLComputeCommandEncoder> encoder = [commandBuffer computeCommandEncoder];
    if (encoder == nil) {
        if (error) *error = "metal-psf-compute-encoder-create-failed";
        return false;
    }
    bool stage1Ok = true;
    for (int i = 0; i < binCount && stage1Ok; ++i) {
        const std::size_t index = static_cast<std::size_t>(i);
        const float scaleFactor = scaleBase * (wavelengths[index] / 550.0f) *
                                  ResolveLensDiffKernelRadiusScale(params);
        const float invScale = 1.0f / std::max(scaleFactor, 0.05f);
        invScaleBuffers[index] = makeSharedBufferWithBytes(device, &invScale, sizeof(float), error);
        baseKernels[index] = makeSharedBuffer(device, kernelCount * sizeof(float), error);
        meanKernels[index] = makeSharedBuffer(device, kernelCount * sizeof(float), error);
        shapedKernels[index] = makeSharedBuffer(device, kernelCount * sizeof(float), error);
        if (keepCoreStructure) {
            structureKernels[index] = makeSharedBuffer(device, kernelCount * sizeof(float), error);
        }
        ringSums[index] = makeSharedBuffer(device, ringCount * sizeof(float), error);
        ringCounts[index] = makeSharedBuffer(device, ringCount * sizeof(uint32_t), error);
        ringEnergy[index] = makeSharedBuffer(device, ringCount * sizeof(float), error);
        ringPeak[index] = makeSharedBuffer(device, ringCount * sizeof(float), error);
        if (invScaleBuffers[index] == nil || baseKernels[index] == nil || meanKernels[index] == nil ||
            shapedKernels[index] == nil || ringSums[index] == nil || ringCounts[index] == nil ||
            ringEnergy[index] == nil || ringPeak[index] == nil ||
            (keepCoreStructure && structureKernels[index] == nil)) {
            stage1Ok = false;
            break;
        }
        std::memset(ringSums[index].contents, 0, ringCount * sizeof(float));
        std::memset(ringCounts[index].contents, 0, ringCount * sizeof(uint32_t));
        std::memset(ringEnergy[index].contents, 0, ringCount * sizeof(float));
        std::memset(ringPeak[index].contents, 0, ringCount * sizeof(float));

        [encoder setBuffer:rawPsfBuffer offset:0 atIndex:0];
        [encoder setBuffer:baseKernels[index] offset:0 atIndex:1];
        [encoder setBuffer:invScaleBuffers[index] offset:0 atIndex:2];
        [encoder setBuffer:resampleParamsBuffer offset:0 atIndex:3];
        dispatch2d(encoder, pipelines->resampleRawPsf, kernelSize, kernelSize);
        if (!encodeNormalizeScalarBufferMetal(encoder, device, pipelines, psfContext,
                                              baseKernels[index], kernelCount, error)) {
            stage1Ok = false;
            break;
        }
        [encoder setBuffer:baseKernels[index] offset:0 atIndex:0];
        [encoder setBuffer:ringSums[index] offset:0 atIndex:1];
        [encoder setBuffer:ringCounts[index] offset:0 atIndex:2];
        [encoder setBuffer:shapeParamsBuffer offset:0 atIndex:3];
        dispatch1d256(encoder, pipelines->ringSumCount, ringCount);
        [encoder setBuffer:ringSums[index] offset:0 atIndex:0];
        [encoder setBuffer:ringCounts[index] offset:0 atIndex:1];
        [encoder setBuffer:meanKernels[index] offset:0 atIndex:2];
        [encoder setBuffer:shapeParamsBuffer offset:0 atIndex:3];
        dispatch2d(encoder, pipelines->expandMean, kernelSize, kernelSize);
        if (!encodeNormalizeScalarBufferMetal(encoder, device, pipelines, psfContext,
                                              meanKernels[index], kernelCount, error)) {
            stage1Ok = false;
            break;
        }
        [encoder setBuffer:baseKernels[index] offset:0 atIndex:0];
        [encoder setBuffer:meanKernels[index] offset:0 atIndex:1];
        [encoder setBuffer:shapedKernels[index] offset:0 atIndex:2];
        [encoder setBuffer:gainBuffer offset:0 atIndex:3];
        [encoder setBuffer:shapeParamsBuffer offset:0 atIndex:4];
        dispatch2d(encoder, pipelines->reshapeKernel, kernelSize, kernelSize);
        if (!encodeNormalizeScalarBufferMetal(encoder, device, pipelines, psfContext,
                                              shapedKernels[index], kernelCount, error)) {
            stage1Ok = false;
            break;
        }
        if (keepCoreStructure) {
            [encoder setBuffer:shapedKernels[index] offset:0 atIndex:0];
            [encoder setBuffer:meanKernels[index] offset:0 atIndex:1];
            [encoder setBuffer:structureKernels[index] offset:0 atIndex:2];
            [encoder setBuffer:shapeParamsBuffer offset:0 atIndex:3];
            dispatch2d(encoder, pipelines->positiveResidual, kernelSize, kernelSize);
            if (!encodeNormalizeScalarBufferMetal(encoder, device, pipelines, psfContext,
                                                  structureKernels[index], kernelCount, error)) {
                stage1Ok = false;
                break;
            }
        }
        [encoder setBuffer:shapedKernels[index] offset:0 atIndex:0];
        [encoder setBuffer:ringEnergy[index] offset:0 atIndex:1];
        [encoder setBuffer:ringPeak[index] offset:0 atIndex:2];
        [encoder setBuffer:shapeParamsBuffer offset:0 atIndex:3];
        dispatch1d256(encoder, pipelines->ringEnergyPeak, ringCount);
    }
    [encoder endEncoding];
    if (!stage1Ok || !commitAndWait(commandBuffer, error)) {
        return false;
    }
    if (LensDiffTimingEnabled()) {
        LogLensDiffTimingStage(
            "metal-psf-stage1",
            std::chrono::duration_cast<std::chrono::duration<double, std::milli>>(
                std::chrono::steady_clock::now() - stage1Start)
                .count(),
            "bins=" + std::to_string(binCount));
    }

    const int maxSupportRadiusParam = std::max(4, ResolveLensDiffMaxKernelRadiusPx(params));
    const int maxRadiusForSupport = std::min(shapeParams.radiusMax, maxSupportRadiusParam);
    std::vector<int> effectiveRadii(static_cast<std::size_t>(binCount), 4);
    std::vector<int> croppedSizes(static_cast<std::size_t>(binCount), 0);
    std::vector<NSUInteger> croppedCounts(static_cast<std::size_t>(binCount), 0);
    for (int i = 0; i < binCount; ++i) {
        const std::size_t index = static_cast<std::size_t>(i);
        const float* ringEnergyValues = static_cast<const float*>(ringEnergy[index].contents);
        const float* ringPeakValues = static_cast<const float*>(ringPeak[index].contents);
        float totalEnergy = 0.0f;
        float globalPeak = 0.0f;
        for (int r = 0; r <= shapeParams.radiusMax; ++r) {
            totalEnergy += ringEnergyValues[static_cast<std::size_t>(r)];
            globalPeak = std::max(globalPeak, ringPeakValues[static_cast<std::size_t>(r)]);
        }
        const int estimated = estimateAdaptiveSupportRadiusMetal(
            ringEnergyValues, ringPeakValues, maxRadiusForSupport, totalEnergy, globalPeak);
        const int effectiveRadius =
            paddedAdaptiveSupportRadiusHost(estimated, maxSupportRadiusParam);
        effectiveRadii[index] = effectiveRadius;
        croppedSizes[index] = effectiveRadius * 2 + 1;
        croppedCounts[index] =
            static_cast<NSUInteger>(croppedSizes[index]) * static_cast<NSUInteger>(croppedSizes[index]);
    }

    // Stage 2: crop + normalize every wavelength in one command buffer.
    const auto stage2Start = std::chrono::steady_clock::now();
    std::vector<id<MTLBuffer>> croppedCore(static_cast<std::size_t>(binCount), nil);
    std::vector<id<MTLBuffer>> croppedFull(static_cast<std::size_t>(binCount), nil);
    std::vector<id<MTLBuffer>> croppedStructure(static_cast<std::size_t>(binCount), nil);
    std::vector<id<MTLBuffer>> cropParamsBuffers(static_cast<std::size_t>(binCount), nil);
    commandBuffer = [queue commandBuffer];
    if (commandBuffer == nil) {
        if (error) *error = "metal-psf-crop-command-buffer-create-failed";
        return false;
    }
    encoder = [commandBuffer computeCommandEncoder];
    if (encoder == nil) {
        if (error) *error = "metal-psf-crop-encoder-create-failed";
        return false;
    }
    bool stage2Ok = true;
    for (int i = 0; i < binCount && stage2Ok; ++i) {
        const std::size_t index = static_cast<std::size_t>(i);
        const int croppedSize = croppedSizes[index];
        const NSUInteger croppedCount = croppedCounts[index];
        const ConvolutionParamsGpu cropParams {kernelSize, 0, croppedSize, effectiveRadii[index]};
        cropParamsBuffers[index] = makeParamBuffer(device, cropParams, error);
        croppedFull[index] = makeSharedBuffer(device, croppedCount * sizeof(float), error);
        if (keepCoreStructure) {
            croppedCore[index] = makeSharedBuffer(device, croppedCount * sizeof(float), error);
            croppedStructure[index] = makeSharedBuffer(device, croppedCount * sizeof(float), error);
        }
        if (cropParamsBuffers[index] == nil || croppedFull[index] == nil ||
            (keepCoreStructure && (croppedCore[index] == nil || croppedStructure[index] == nil))) {
            stage2Ok = false;
            break;
        }
        auto encodeCrop = [&](id<MTLBuffer> src, id<MTLBuffer> dst) {
            [encoder setBuffer:src offset:0 atIndex:0];
            [encoder setBuffer:dst offset:0 atIndex:1];
            [encoder setBuffer:cropParamsBuffers[index] offset:0 atIndex:2];
            dispatch2d(encoder, pipelines->cropKernel, croppedSize, croppedSize);
        };
        if (keepCoreStructure) {
            encodeCrop(meanKernels[index], croppedCore[index]);
            encodeCrop(shapedKernels[index], croppedFull[index]);
            encodeCrop(structureKernels[index], croppedStructure[index]);
            if (!encodeNormalizeScalarBufferMetal(encoder, device, pipelines, psfContext,
                                                  croppedCore[index], croppedCount, error) ||
                !encodeNormalizeScalarBufferMetal(encoder, device, pipelines, psfContext,
                                                  croppedFull[index], croppedCount, error) ||
                !encodeNormalizeScalarBufferMetal(encoder, device, pipelines, psfContext,
                                                  croppedStructure[index], croppedCount, error)) {
                stage2Ok = false;
                break;
            }
        } else {
            encodeCrop(shapedKernels[index], croppedFull[index]);
            if (!encodeNormalizeScalarBufferMetal(encoder, device, pipelines, psfContext,
                                                  croppedFull[index], croppedCount, error)) {
                stage2Ok = false;
                break;
            }
        }
    }
    [encoder endEncoding];
    if (!stage2Ok || !commitAndWait(commandBuffer, error)) {
        return false;
    }
    if (LensDiffTimingEnabled()) {
        LogLensDiffTimingStage(
            "metal-psf-stage2",
            std::chrono::duration_cast<std::chrono::duration<double, std::milli>>(
                std::chrono::steady_clock::now() - stage2Start)
                .count(),
            "bins=" + std::to_string(binCount));
    }

    for (int i = 0; i < binCount; ++i) {
        const std::size_t index = static_cast<std::size_t>(i);
        const int croppedSize = croppedSizes[index];
        const NSUInteger croppedCount = croppedCounts[index];
        LensDiffPsfBin bin {};
        bin.wavelengthNm = wavelengths[index];
        bin.full.size = croppedSize;
        bin.full.values.assign(static_cast<float*>(croppedFull[index].contents),
                               static_cast<float*>(croppedFull[index].contents) + croppedCount);
        applySupportBoundaryTaperHost(bin.full, effectiveRadii[index]);
        normalizeKernelHost(bin.full);
        if (keepCoreStructure) {
            bin.core.size = croppedSize;
            bin.core.values.assign(static_cast<float*>(croppedCore[index].contents),
                                   static_cast<float*>(croppedCore[index].contents) + croppedCount);
            bin.structure.size = croppedSize;
            bin.structure.values.assign(static_cast<float*>(croppedStructure[index].contents),
                                        static_cast<float*>(croppedStructure[index].contents) + croppedCount);
            applySupportBoundaryTaperHost(bin.core, effectiveRadii[index]);
            normalizeKernelHost(bin.core);
            applySupportBoundaryTaperHost(bin.structure, effectiveRadii[index]);
            normalizeKernelHost(bin.structure);
        }
        cache->supportRadiusPx = std::max(cache->supportRadiusPx, effectiveRadii[index]);
        cache->bins.push_back(std::move(bin));
    }
    return true;
}

bool buildPsfBankGlobalOnlyMetal(const LensDiffParams& params,
                                 LensDiffPsfBankCache& cache,
                                 id<MTLDevice> device,
                                 id<MTLCommandQueue> queue,
                                 PipelineBundle* pipelines,
                                 MetalPsfBuildContext* buildContext,
                                 std::string* error) {
    const LensDiffPsfBankKey key = MakeLensDiffPsfBankKey(params);
    const bool keepCoreStructure =
        params.lookMode == LensDiffLookMode::Split ||
        params.debugView == LensDiffDebugView::Core ||
        params.debugView == LensDiffDebugView::Structure;
    if (cache.valid && cache.key == key &&
        !cache.hostBinsDeferred &&
        !(keepCoreStructure && cache.trimmedCoreStructure)) {
        return true;
    }
    LensDiffScopedTimer timer("metal-psf-bank-global");
    if (device == nil || queue == nil || pipelines == nullptr) {
        if (error) *error = "metal-psf-cache-missing-device-or-queue";
        return false;
    }

    const int pupilSize = GetLensDiffEffectivePupilResolution(params.pupilResolution);
    const int rawPsfSize = ChooseLensDiffRawPsfSize(params);
    std::vector<float> pupil;
    std::vector<float> phaseWaves;
    id<MTLBuffer> rawPsfBuffer = nil;
    if (!buildOpticalPrepAndRawPsfMetal(params, pupilSize, rawPsfSize, device, queue, pipelines,
                                       &pupil, &phaseWaves, &rawPsfBuffer, error)) {
        return false;
    }
    const float referenceFirstZeroRadius = GetLensDiffReferenceFirstZeroRadius(pupilSize, rawPsfSize);
    const float scaleBase = static_cast<float>(std::max(1.0, ResolveLensDiffDiffractionScalePx(params))) / referenceFirstZeroRadius;
    const std::vector<float> wavelengths = GetLensDiffSpectralWavelengths(params.spectralMode);

    if (!finalizePsfBankMetal(device, queue, pipelines, params, key, pupil, phaseWaves, pupilSize,
                              rawPsfBuffer, rawPsfSize, wavelengths, scaleBase, &cache, buildContext, error)) {
        return false;
    }
    if (!cache.valid || !(cache.key == key)) {
        if (error) *error = "metal-psf-cache-build-failed";
        return false;
    }
    return true;
}

bool ensurePsfBankMetal(const LensDiffParams& params,
                        LensDiffPsfBankCache& cache,
                        id<MTLDevice> device,
                        id<MTLCommandQueue> queue,
                        PipelineBundle* pipelines,
                        std::string* error) {
    const LensDiffPsfBankKey key = MakeLensDiffPsfBankKey(params);
    const bool needFieldZones = HasLensDiffFieldPhase(params);
    const LensDiffFieldKey fieldKey = MakeLensDiffFieldKey(params);
    const bool keepCoreStructure =
        params.lookMode == LensDiffLookMode::Split ||
        params.debugView == LensDiffDebugView::Core ||
        params.debugView == LensDiffDebugView::Structure;
    const bool trimmedReady = !(keepCoreStructure && cache.trimmedCoreStructure);
    const bool canReuseFieldZones = needFieldZones &&
                                    cache.fieldGridSize == 3 &&
                                    cache.fieldZones.size() == 9U &&
                                    cache.fieldKey == fieldKey;
    if (cache.valid && cache.key == key &&
        trimmedReady &&
        !cache.hostBinsDeferred &&
        ((!needFieldZones && cache.fieldZones.empty()) || canReuseFieldZones)) {
        return true;
    }

    MetalPsfBuildContext buildContext {};
    buildContext.device = device;
    if (!buildPsfBankGlobalOnlyMetal(params, cache, device, queue, pipelines, &buildContext, error)) {
        return false;
    }
    if (!needFieldZones) {
        cache.fieldGridSize = 0;
        cache.fieldKey = {};
        cache.fieldZones.clear();
        cache.trimmedCoreStructure = !keepCoreStructure;
        return true;
    }

    LensDiffScopedTimer timer("metal-field-zones");
    cache.fieldGridSize = 3;
    cache.fieldKey = fieldKey;
    cache.fieldZones.clear();
    cache.fieldZones.reserve(9);
    for (int zoneY = 0; zoneY < 3; ++zoneY) {
        for (int zoneX = 0; zoneX < 3; ++zoneX) {
            const float normalizedX = static_cast<float>(zoneX - 1);
            const float normalizedY = static_cast<float>(zoneY - 1);
            LensDiffFieldZoneCache zone {};
            zone.zoneX = zoneX;
            zone.zoneY = zoneY;
            zone.normalizedX = normalizedX;
            zone.normalizedY = normalizedY;
            zone.radialNorm = std::min(1.0f, std::sqrt(normalizedX * normalizedX + normalizedY * normalizedY) / std::sqrt(2.0f));
            zone.resolvedParams = ResolveLensDiffFieldZoneParams(params, normalizedX, normalizedY);

            LensDiffPsfBankCache zoneCache {};
            if (!buildPsfBankGlobalOnlyMetal(zone.resolvedParams, zoneCache, device, queue, pipelines, &buildContext, error)) {
                return false;
            }
            zone.key = zoneCache.key;
            zone.bins = std::move(zoneCache.bins);
            zone.supportRadiusPx = zoneCache.supportRadiusPx;
            zone.pupilDisplaySize = zoneCache.pupilDisplaySize;
            zone.pupilDisplay = std::move(zoneCache.pupilDisplay);
            zone.phaseDisplaySize = zoneCache.phaseDisplaySize;
            zone.phaseDisplay = std::move(zoneCache.phaseDisplay);
            cache.fieldZones.push_back(std::move(zone));
        }
    }
    cache.trimmedCoreStructure = !keepCoreStructure;
    return true;
}

} // namespace

bool RunLensDiffMetal(const LensDiffRenderRequest& request,
                      const LensDiffParams& params,
                      LensDiffPsfBankCache& cache,
                      std::string* error) {
    if (!request.hostEnabledMetalRender || request.metalCommandQueue == nullptr) {
        if (error) *error = "metal-render-not-enabled-by-host";
        return false;
    }
    if (!validateRowBytes(request.src) || !validateRowBytes(request.dst)) {
        if (error) *error = "invalid-metal-image-layout";
        return false;
    }

    bool renderScopeResult = false;
    {
    bool renderSucceeded = false;
    struct MetalRenderScopeLogger {
        bool* success = nullptr;
        std::string* error = nullptr;

        ~MetalRenderScopeLogger() {
            std::ostringstream note;
            note << "success=" << ((success != nullptr && *success) ? "true" : "false");
            if (error != nullptr && !error->empty()) {
                note << " error=" << *error;
            }
            LogLensDiffDiagnosticEvent("metal-render-exit", note.str());
        }
    } renderScope {&renderSucceeded, error};

    LogLensDiffDiagnosticEvent("metal-render-enter");
    id<MTLCommandQueue> hostQueue = (__bridge id<MTLCommandQueue>)request.metalCommandQueue;
    id<MTLBuffer> srcBuffer = (__bridge id<MTLBuffer>)request.src.data;
    id<MTLBuffer> dstBuffer = (__bridge id<MTLBuffer>)request.dst.data;
    if (hostQueue == nil || srcBuffer == nil || dstBuffer == nil) {
        if (error) *error = "missing-metal-queue-or-buffer";
        return false;
    }

    id<MTLDevice> device = hostQueue.device;
    {
        NSString* deviceName = [device name];
        const char* deviceNameText =
            deviceName != nil && deviceName.UTF8String != nullptr ? deviceName.UTF8String : "unknown";
        std::ostringstream deviceNote;
        deviceNote << "name=" << deviceNameText
                   << ",recommendedWorkingSetBytes="
                   << static_cast<unsigned long long>([device recommendedMaxWorkingSetSize])
                   << ",hasUnifiedMemory=" << ([device hasUnifiedMemory] ? "true" : "false");
        LogLensDiffDiagnosticEvent("metal-device-info", deviceNote.str());
    }
    {
        auto envOrUnset = [](const char* name) -> std::string {
            const char* value = std::getenv(name);
            return (value != nullptr && *value != '\0') ? std::string(value) : std::string("unset");
        };
        std::ostringstream featureNote;
        featureNote << "vkfftR2C=" << envOrUnset("LENSDIFF_METAL_VKFFT_R2C")
                    << ",vkfftR2CPerSlice=" << envOrUnset("LENSDIFF_METAL_VKFFT_R2C_PER_SLICE")
                    << ",splitFused=" << envOrUnset("LENSDIFF_METAL_SPLIT_FUSED")
                    << ",scatterSpatial=" << envOrUnset("LENSDIFF_METAL_SCATTER_SPATIAL")
                    << ",kernelCacheMB=" << envOrUnset("LENSDIFF_METAL_KERNEL_SPECTRUM_CACHE_MB")
                    << ",r2cKernelCacheMB=" << envOrUnset("LENSDIFF_METAL_R2C_KERNEL_SPECTRUM_CACHE_MB")
                    << ",sourceCacheMB=" << envOrUnset("LENSDIFF_METAL_SOURCE_SPECTRUM_CACHE_MB");
        LogLensDiffDiagnosticEvent("metal-feature-config", featureNote.str());
    }
    // Resolve provides device-native Metal buffers for the source and destination images. LensDiff
    // submits its GPU passes on a plugin-owned queue on the same device, then writes the final packed
    // image directly into Resolve's destination buffer.
    id<MTLCommandQueue> queue = ensureWorkQueue(device, error);
    if (queue == nil) {
        return false;
    }
    {
        std::ostringstream queueNote;
        queueNote << "hostQueue=" << (__bridge const void*)hostQueue
                  << " workQueue=" << (__bridge const void*)queue;
        LogLensDiffDiagnosticEvent("metal-queues-ready", queueNote.str());
    }
    std::shared_ptr<PipelineBundle> pipelinesRef = ensurePipelines(device, error);
    if (!pipelinesRef) {
        return false;
    }
    PipelineBundle* pipelines = pipelinesRef.get();
    LogLensDiffDiagnosticEvent("metal-pipelines-ready");

    bool trimRequested = gMetalCacheTrimRequested.exchange(false, std::memory_order_acq_rel);
    if (!trimRequested && cache.valid) {
        const LensDiffPsfBankKey currentKey = MakeLensDiffPsfBankKey(params);
        const LensDiffFieldKey currentFieldKey = MakeLensDiffFieldKey(params);
        if (!(cache.key == currentKey) || !(cache.fieldKey == currentFieldKey)) {
            trimRequested = true;
        }
    }
    if (trimRequested) {
        trimPersistentMetalCaches();
        lensDiffMetalVkFFTClearUnusedPlans();
    }

    struct MetalRenderTimingBreakdown {
        double psfBankMs = 0.0;
        double sourceFftMs = 0.0;
        double kernelFftMs = 0.0;
        double convolutionMs = 0.0;
        double fieldZonesMs = 0.0;
        double compositeOutputMs = 0.0;
        double waitMs = 0.0;
        int commandBufferCount = 0;
        int waitCount = 0;
        int fieldZoneBatchDepth = 0;
        int rgbSourceCacheHits = 0;
        int rgbSourceCacheMisses = 0;
        int scalarSourceCacheHits = 0;
        int scalarSourceCacheMisses = 0;
        int kernelCacheHits = 0;
        int kernelCacheMisses = 0;
    } timing {};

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
        LogLensDiffTimingStage("metal-stage-psf-bank", timing.psfBankMs);
        LogLensDiffTimingStage(
            "metal-stage-source-fft",
            timing.sourceFftMs,
            "rgbHits=" + std::to_string(timing.rgbSourceCacheHits) +
                ",rgbMisses=" + std::to_string(timing.rgbSourceCacheMisses) +
                ",scalarHits=" + std::to_string(timing.scalarSourceCacheHits) +
                ",scalarMisses=" + std::to_string(timing.scalarSourceCacheMisses));
        LogLensDiffTimingStage(
            "metal-stage-kernel-fft",
            timing.kernelFftMs,
            "hits=" + std::to_string(timing.kernelCacheHits) +
                ",misses=" + std::to_string(timing.kernelCacheMisses));
        LogLensDiffTimingStage("metal-stage-convolution", timing.convolutionMs);
        LogLensDiffTimingStage(
            "metal-stage-field-zones",
            timing.fieldZonesMs,
            "zones=" + std::to_string(static_cast<int>(cache.fieldZones.size())) +
                ",batchDepth=" + std::to_string(timing.fieldZoneBatchDepth));
        LogLensDiffTimingStage(
            "metal-stage-composite-output",
            timing.compositeOutputMs,
            "commandBuffers=" + std::to_string(timing.commandBufferCount) +
                ",waits=" + std::to_string(timing.waitCount) +
                ",waitMs=" + std::to_string(timing.waitMs));
    };

    const int nativeWidth = request.src.bounds.width();
    const int nativeHeight = request.src.bounds.height();
    const NSUInteger nativePixelCount = static_cast<NSUInteger>(nativeWidth) * static_cast<NSUInteger>(nativeHeight);
    const NSUInteger nativeRgbaBytes = nativePixelCount * 4u * sizeof(float);
    const NSUInteger nativeScalarBytes = nativePixelCount * sizeof(float);
    const double workingScale = ResolveLensDiffEffectWorkingScale(params);
    const bool resolutionAwareActive = params.resolutionAware && std::abs(workingScale - 1.0) > 1e-6;
    const int width = resolutionAwareActive ? std::max(1, static_cast<int>(std::lround(nativeWidth * workingScale))) : nativeWidth;
    const int height = resolutionAwareActive ? std::max(1, static_cast<int>(std::lround(nativeHeight * workingScale))) : nativeHeight;
    const NSUInteger pixelCount = static_cast<NSUInteger>(width) * static_cast<NSUInteger>(height);
    const NSUInteger rgbaBytes = pixelCount * 4u * sizeof(float);
    const NSUInteger scalarBytes = pixelCount * sizeof(float);
    const bool splitMode = params.lookMode == LensDiffLookMode::Split;
    const bool needCore = splitMode || params.debugView == LensDiffDebugView::Core;
    const bool needStructure = splitMode || params.debugView == LensDiffDebugView::Structure;
    const bool needCoreOutput = params.debugView == LensDiffDebugView::Core;
    const bool needStructureOutput = params.debugView == LensDiffDebugView::Structure;
    const bool fieldRequested = HasLensDiffFieldPhase(params);
    {
        std::ostringstream preflightNote;
        preflightNote << "resolutionAware=" << (resolutionAwareActive ? 1 : 0)
                      << ",native=" << nativeWidth << "x" << nativeHeight
                      << ",working=" << width << "x" << height;
        LogLensDiffDiagnosticEvent("metal-render-mode-preflight", preflightNote.str());
    }
    const bool selectionDebug = params.debugView == LensDiffDebugView::Selection;
    const bool staticDebug = params.debugView == LensDiffDebugView::Pupil ||
                             params.debugView == LensDiffDebugView::Psf ||
                             params.debugView == LensDiffDebugView::Otf ||
                             params.debugView == LensDiffDebugView::Phase ||
                             params.debugView == LensDiffDebugView::PhaseEdge ||
                             params.debugView == LensDiffDebugView::FieldPsf ||
                             params.debugView == LensDiffDebugView::ChromaticSplit;
    if (!selectionDebug) {
        if (!timeCall(timing.psfBankMs, [&] { return ensurePsfBankMetal(params, cache, device, queue, pipelines, error); })) {
            return false;
        }
    }
    {
        const std::string modeNote =
            "field=" + std::to_string(cache.fieldZones.empty() ? 0 : 1) +
            ",split=" + std::to_string(splitMode ? 1 : 0) +
            ",resolutionAware=" + std::to_string(resolutionAwareActive ? 1 : 0);
        LogLensDiffDiagnosticEvent("metal-render-mode", modeNote);
    }
    MetalRenderTimingCounters renderCounters {};

    auto makeSizedBuffer = [&](NSUInteger byteCount) { return makeSharedBuffer(device, byteCount, error); };
    auto makeRgbaBuffer = [&]() { return makeSizedBuffer(rgbaBytes); };
    auto makeScalarBuffer = [&]() { return makeSizedBuffer(scalarBytes); };
    auto makeNativeRgbaBuffer = [&]() { return makeSizedBuffer(nativeRgbaBytes); };
    auto makeNativeScalarBuffer = [&]() { return makeSizedBuffer(nativeScalarBytes); };
    auto zeroBuffer = [&](id<MTLBuffer> buffer, NSUInteger byteCount) -> bool {
        if (buffer == nil) {
            return false;
        }
        std::memset(buffer.contents, 0, byteCount);
        return true;
    };
    auto zeroRgbaBuffer = [&](id<MTLBuffer> buffer) -> bool { return zeroBuffer(buffer, rgbaBytes); };
    auto zeroNativeRgbaBuffer = [&](id<MTLBuffer> buffer) -> bool { return zeroBuffer(buffer, nativeRgbaBytes); };
    auto encode2d = [&](id<MTLComputePipelineState> pipeline,
                        NSArray<id<MTLBuffer>>* buffers,
                        int dispatchWidth,
                        int dispatchHeight) -> bool {
        id<MTLCommandBuffer> commandBuffer = [queue commandBuffer];
        ++renderCounters.commandBufferCount;
        id<MTLComputeCommandEncoder> encoder = [commandBuffer computeCommandEncoder];
        for (NSUInteger i = 0; i < buffers.count; ++i) {
            [encoder setBuffer:buffers[i] offset:0 atIndex:i];
        }
        dispatch2d(encoder, pipeline, dispatchWidth, dispatchHeight);
        [encoder endEncoding];
        return commitAndWaitCounted(&renderCounters, commandBuffer, error);
    };
    auto encode2dDispatch = [&](id<MTLComputeCommandEncoder> encoder,
                                id<MTLComputePipelineState> pipeline,
                                NSArray<id<MTLBuffer>>* buffers,
                                int dispatchWidth,
                                int dispatchHeight) -> bool {
        if (encoder == nil || pipeline == nil || buffers == nil) {
            if (error) *error = "metal-invalid-2d-dispatch";
            return false;
        }
        for (NSUInteger i = 0; i < buffers.count; ++i) {
            [encoder setBuffer:buffers[i] offset:0 atIndex:i];
        }
        dispatch2d(encoder, pipeline, dispatchWidth, dispatchHeight);
        return true;
    };
    auto encode1dDispatch = [&](id<MTLComputeCommandEncoder> encoder,
                                id<MTLComputePipelineState> pipeline,
                                NSArray<id<MTLBuffer>>* buffers,
                                NSUInteger count) -> bool {
        if (encoder == nil || pipeline == nil || buffers == nil) {
            if (error) *error = "metal-invalid-1d-dispatch";
            return false;
        }
        for (NSUInteger i = 0; i < buffers.count; ++i) {
            [encoder setBuffer:buffers[i] offset:0 atIndex:i];
        }
        dispatch1d256(encoder, pipeline, count);
        return true;
    };
    auto encodeReduceEnergyToScalar = [&](id<MTLComputeCommandEncoder> encoder,
                                          id<MTLBuffer> imageBuffer,
                                          id<MTLBuffer>* outScalar) -> bool {
        if (encoder == nil || imageBuffer == nil || outScalar == nullptr) {
            if (error) *error = "metal-invalid-reduce-energy";
            return false;
        }
        const NSUInteger groups = ceilDiv(pixelCount, static_cast<NSUInteger>(256));
        id<MTLBuffer> current = makeSharedBuffer(device, groups * sizeof(float), error);
        const ReductionParamsGpu paramsGpu {width, height};
        id<MTLBuffer> paramsBuffer = makeParamBuffer(device, paramsGpu, error);
        if (current == nil || paramsBuffer == nil) {
            return false;
        }
        [encoder setBuffer:imageBuffer offset:0 atIndex:0];
        [encoder setBuffer:current offset:0 atIndex:1];
        [encoder setBuffer:paramsBuffer offset:0 atIndex:2];
        dispatch1d256Groups(encoder, pipelines->reduceLuma, pixelCount);

        NSUInteger currentCount = groups;
        while (currentCount > 1u) {
            const NSUInteger nextCount = ceilDiv(currentCount, static_cast<NSUInteger>(256));
            id<MTLBuffer> next = makeSharedBuffer(device, nextCount * sizeof(float), error);
            const ScalarReduceParamsGpu scalarParams {static_cast<int>(currentCount)};
            id<MTLBuffer> scalarParamsBuffer = makeParamBuffer(device, scalarParams, error);
            if (next == nil || scalarParamsBuffer == nil) {
                return false;
            }
            [encoder setBuffer:current offset:0 atIndex:0];
            [encoder setBuffer:next offset:0 atIndex:1];
            [encoder setBuffer:scalarParamsBuffer offset:0 atIndex:2];
            dispatch1d256Groups(encoder, pipelines->reduceFloat, currentCount);
            current = next;
            currentCount = nextCount;
        }

        *outScalar = current;
        return true;
    };
    auto encodeResampleRgbaDispatch = [&](id<MTLComputeCommandEncoder> encoder,
                                          id<MTLBuffer> srcImage,
                                          id<MTLBuffer> dstImage,
                                          int srcWidth,
                                          int srcHeight,
                                          int dstWidth,
                                          int dstHeight) -> bool {
        const ResampleParamsGpu paramsGpu {srcWidth, srcHeight, dstWidth, dstHeight};
        id<MTLBuffer> paramsBuffer = makeParamBuffer(device, paramsGpu, error);
        return paramsBuffer != nil &&
               encode2dDispatch(encoder, pipelines->resampleRgba, @[srcImage, dstImage, paramsBuffer], dstWidth, dstHeight);
    };
    auto encodeResampleGrayDispatch = [&](id<MTLComputeCommandEncoder> encoder,
                                          id<MTLBuffer> srcImage,
                                          id<MTLBuffer> dstImage,
                                          int srcWidth,
                                          int srcHeight,
                                          int dstWidth,
                                          int dstHeight) -> bool {
        const ResampleParamsGpu paramsGpu {srcWidth, srcHeight, dstWidth, dstHeight};
        id<MTLBuffer> paramsBuffer = makeParamBuffer(device, paramsGpu, error);
        return paramsBuffer != nil &&
               encode2dDispatch(encoder, pipelines->resampleGray, @[srcImage, dstImage, paramsBuffer], dstWidth, dstHeight);
    };
    if (staticDebug) {
        const std::vector<float> debugRgba = buildStaticDebugRgba(params, cache, nativeWidth, nativeHeight);
        id<MTLBuffer> debugBuffer = makeSharedBufferWithBytes(device, debugRgba.data(), nativeRgbaBytes, error);
        const LensDiffImageRect outputRect = intersectRect(request.renderWindow, request.dst.bounds);
        if (outputRect.width() <= 0 || outputRect.height() <= 0) {
            renderSucceeded = true;
            LogLensDiffDiagnosticEvent("metal-output-empty", "static-debug-renderWindow-outside-dst");
            return true;
        }
        const OutputParamsGpu outParams {
            nativeWidth, nativeHeight, request.src.bounds.x1, request.src.bounds.y1,
            request.dst.bounds.x1, request.dst.bounds.y1,
            request.dst.bounds.x2, request.dst.bounds.y2,
            outputRect.x1, outputRect.y1,
            outputRect.x2, outputRect.y2,
            rowFloats(request.dst), 0, 0, 0};
        id<MTLBuffer> outParamsBuffer = makeParamBuffer(device, outParams, error);
        if (debugBuffer == nil || outParamsBuffer == nil) {
            return false;
        }
        return encode2d(pipelines->packRgb, @[debugBuffer, debugBuffer, dstBuffer, outParamsBuffer],
                        outputRect.width(), outputRect.height());
    }

    id<MTLBuffer> linearSrcNative = makeNativeRgbaBuffer();
    id<MTLBuffer> linearSrc = resolutionAwareActive ? makeRgbaBuffer() : linearSrcNative;
    id<MTLBuffer> redistributed = makeRgbaBuffer();
    id<MTLBuffer> driver = makeScalarBuffer();
    id<MTLBuffer> mask = makeScalarBuffer();
    if (linearSrcNative == nil || linearSrc == nil || redistributed == nil || driver == nil || mask == nil) {
        return false;
    }

    const DecodeParamsGpu decodeParams {
        nativeWidth, nativeHeight, rowFloats(request.src), static_cast<int>(params.inputTransfer)};
    id<MTLBuffer> decodeParamsBuffer = makeParamBuffer(device, decodeParams, error);
    const PrepareParamsGpu prepareParams {
        width, height,
        params.extractionMode == LensDiffExtractionMode::Luma ? 1 : 0,
        static_cast<float>(params.threshold), static_cast<float>(std::max(0.01, params.softnessStops)),
        static_cast<float>(params.pointEmphasis), static_cast<float>(params.corePreserve)};
    id<MTLBuffer> prepareParamsBuffer = makeParamBuffer(device, prepareParams, error);
    id<MTLBuffer> linearResampleParamsBuffer = nil;
    if (resolutionAwareActive) {
        const ResampleParamsGpu linearResampleParams {nativeWidth, nativeHeight, width, height};
        linearResampleParamsBuffer = makeParamBuffer(device, linearResampleParams, error);
    }
    if (decodeParamsBuffer == nil || prepareParamsBuffer == nil ||
        (resolutionAwareActive && linearResampleParamsBuffer == nil)) {
        return false;
    }
    {
        id<MTLCommandBuffer> commandBuffer = [queue commandBuffer];
        ++renderCounters.commandBufferCount;
        id<MTLComputeCommandEncoder> encoder = [commandBuffer computeCommandEncoder];
        bool ok = false;
        if (!resolutionAwareActive) {
            ok = encode2dDispatch(encoder,
                                  pipelines->decodeAndPrepare,
                                  @[srcBuffer, linearSrcNative, redistributed, driver, mask,
                                    decodeParamsBuffer, prepareParamsBuffer],
                                  width,
                                  height);
        } else {
            ok = encode2dDispatch(encoder,
                                  pipelines->decodeSource,
                                  @[srcBuffer, linearSrcNative, decodeParamsBuffer],
                                  nativeWidth,
                                  nativeHeight) &&
                 encode2dDispatch(encoder,
                                  pipelines->resampleRgba,
                                  @[linearSrcNative, linearSrc, linearResampleParamsBuffer],
                                  width,
                                  height) &&
                 encode2dDispatch(encoder,
                                  pipelines->prepareFromLinear,
                                  @[linearSrc, redistributed, driver, mask, prepareParamsBuffer],
                                  width,
                                  height);
        }
        [encoder endEncoding];
        if (!ok || !commitAndWaitCounted(&renderCounters, commandBuffer, error)) {
            return false;
        }
    }
    if (selectionDebug) {
        const LensDiffImageRect outputRect = intersectRect(request.renderWindow, request.dst.bounds);
        if (outputRect.width() <= 0 || outputRect.height() <= 0) {
            renderSucceeded = true;
            LogLensDiffDiagnosticEvent("metal-output-empty", "selection-renderWindow-outside-dst");
            return true;
        }
        const OutputParamsGpu outParams {
            nativeWidth, nativeHeight, request.src.bounds.x1, request.src.bounds.y1,
            request.dst.bounds.x1, request.dst.bounds.y1,
            request.dst.bounds.x2, request.dst.bounds.y2,
            outputRect.x1, outputRect.y1,
            outputRect.x2, outputRect.y2,
            rowFloats(request.dst), 0, 0, 0};
        id<MTLBuffer> outParamsBuffer = makeParamBuffer(device, outParams, error);
        if (outParamsBuffer == nil) {
            return false;
        }
        bool outputOk = false;
        const auto outputStart = std::chrono::steady_clock::now();
        if (!resolutionAwareActive) {
            outputOk = encode2d(pipelines->packGray,
                                @[mask, dstBuffer, outParamsBuffer],
                                outputRect.width(),
                                outputRect.height());
        } else {
            id<MTLBuffer> nativeMask = makeNativeScalarBuffer();
            if (nativeMask == nil) {
                return false;
            }
            id<MTLCommandBuffer> commandBuffer = [queue commandBuffer];
            ++renderCounters.commandBufferCount;
            id<MTLComputeCommandEncoder> encoder = [commandBuffer computeCommandEncoder];
            const bool ok = encodeResampleGrayDispatch(encoder, mask, nativeMask, width, height, nativeWidth, nativeHeight) &&
                            encode2dDispatch(encoder,
                                             pipelines->packGray,
                                             @[nativeMask, dstBuffer, outParamsBuffer],
                                             outputRect.width(),
                                             outputRect.height());
            [encoder endEncoding];
            outputOk = ok && commitAndWaitCounted(&renderCounters, commandBuffer, error);
        }
        timing.compositeOutputMs += std::chrono::duration_cast<std::chrono::duration<double, std::milli>>(
                                        std::chrono::steady_clock::now() - outputStart)
                                        .count();
        timing.commandBufferCount = renderCounters.commandBufferCount;
        timing.waitCount = renderCounters.waitCount;
        timing.waitMs = renderCounters.waitMs;
        renderSucceeded = outputOk;
        if (outputOk) {
            LogLensDiffDiagnosticEvent("metal-selection-output-ready");
        }
        logTimingBreakdown();
        renderScopeResult = outputOk;
        return outputOk;
    }
    const float redistributionScale = 1.0f - static_cast<float>(clampValue(params.corePreserve, 0.0, 1.0));
    const float protectedCoreFraction = std::max(
        kMinimumSelectedCoreFloor,
        static_cast<float>(clampValue(params.corePreserve, 0.0, 1.0)));
    const float maxRedistributedSubtractScale = redistributionScale > 1e-6f
        ? (1.0f - protectedCoreFraction) / redistributionScale
        : 0.0f;

    struct RgbSourceSpectraMetal {
        PaddedFftDims dims {};
        id<MTLBuffer> stack = nil;
    };

    std::unordered_map<std::string, std::shared_ptr<PersistentMetalKernelSpectrum>> kernelSpectrumCache;
    std::unordered_map<std::string, id<MTLBuffer>> rgbSourceSpectrumCache;
    std::unordered_map<std::string, id<MTLBuffer>> scalarSourceSpectrumCache;

    auto paddedFftDimsForKernel = [&](int kernelSize) {
        return PaddedFftDims {nextFastFourierSize(width + kernelSize - 1),
                              nextFastFourierSize(height + kernelSize - 1)};
    };
    auto sourceSpectrumCacheKey = [&](id<MTLBuffer> source, const PaddedFftDims& dims) {
        return std::to_string(reinterpret_cast<std::uintptr_t>(source)) + ":" + dims.key();
    };
    auto getKernelSpectrum = [&](const LensDiffKernel& kernel, const PaddedFftDims& dims, id<MTLBuffer>* outSpectrum) -> bool {
        if (outSpectrum == nullptr) {
            return false;
        }
        const std::string key = metalKernelSpectrumCacheKey(kernel, dims);
        auto it = kernelSpectrumCache.find(key);
        if (it != kernelSpectrumCache.end() && it->second && it->second->spectrum != nil) {
            ++timing.kernelCacheHits;
            *outSpectrum = it->second->spectrum;
            return true;
        }
        const std::string persistentKey = persistentMetalKernelSpectrumCacheKey(device, kernel, dims);
        {
            std::lock_guard<std::mutex> lock(gPersistentMetalKernelSpectrumMutex);
            auto persistent = gPersistentMetalKernelSpectra.find(persistentKey);
            if (persistent != gPersistentMetalKernelSpectra.end() &&
                persistent->second && persistent->second->spectrum != nil) {
                ++timing.kernelCacheHits;
                persistent->second->stamp = ++gPersistentMetalKernelSpectrumStamp;
                kernelSpectrumCache.emplace(key, persistent->second);
                *outSpectrum = persistent->second->spectrum;
                return true;
            }
        }
        id<MTLBuffer> spectrum = nil;
        ++timing.kernelCacheMisses;
        if (!timeCall(timing.kernelFftMs, [&] {
                return makeKernelSpectrumMetal(device, queue, pipelines, kernel, dims, &spectrum, error);
            })) {
            return false;
        }
        auto entry = std::make_shared<PersistentMetalKernelSpectrum>();
        entry->spectrum = spectrum;
        entry->bytes = dims.paddedCount() * sizeof(float) * 2U;
        {
            std::lock_guard<std::mutex> lock(gPersistentMetalKernelSpectrumMutex);
            auto existing = gPersistentMetalKernelSpectra.find(persistentKey);
            if (existing != gPersistentMetalKernelSpectra.end() &&
                existing->second && existing->second->spectrum != nil) {
                entry = existing->second;
                entry->stamp = ++gPersistentMetalKernelSpectrumStamp;
            } else {
                const std::size_t budget = persistentMetalKernelSpectrumBudgetBytes(device);
                while (!gPersistentMetalKernelSpectra.empty() &&
                       gPersistentMetalKernelSpectrumBytes + entry->bytes > budget) {
                    auto oldest = gPersistentMetalKernelSpectra.begin();
                    for (auto it = gPersistentMetalKernelSpectra.begin();
                         it != gPersistentMetalKernelSpectra.end(); ++it) {
                        if (it->second && it->second->stamp < oldest->second->stamp) {
                            oldest = it;
                        }
                    }
                    gPersistentMetalKernelSpectrumBytes -= oldest->second ? oldest->second->bytes : 0;
                    gPersistentMetalKernelSpectra.erase(oldest);
                }
                if (gPersistentMetalKernelSpectrumBytes + entry->bytes <= budget) {
                    entry->stamp = ++gPersistentMetalKernelSpectrumStamp;
                    gPersistentMetalKernelSpectrumBytes += entry->bytes;
                    gPersistentMetalKernelSpectra.emplace(persistentKey, entry);
                }
            }
        }
        kernelSpectrumCache.emplace(key, entry);
        *outSpectrum = entry->spectrum;
        return true;
    };
    auto buildRgbSourceSpectra = [&](id<MTLBuffer> source,
                                     const PaddedFftDims& dims,
                                     RgbSourceSpectraMetal* out) -> bool {
        if (out == nullptr) {
            return false;
        }
        out->dims = dims;
        const std::string key = sourceSpectrumCacheKey(source, dims);
        auto it = rgbSourceSpectrumCache.find(key);
        if (it != rgbSourceSpectrumCache.end()) {
            ++timing.rgbSourceCacheHits;
            out->stack = it->second;
            return true;
        }
        // Persistent hit: same buffer pointer and full-frame content as the
        // previous frame, so the forward FFT does not repeat.
        const std::uint64_t fingerprintGpu = fingerprintBufferGpu(
            device, queue, pipelines, source,
            static_cast<NSUInteger>(width) * static_cast<NSUInteger>(height) * 4u, error);
        const std::uint64_t fingerprint =
            fingerprintGpu != 0 ? fingerprintGpu : fingerprintRgbaBuffer(source, width, height);
        {
            const std::string persistentKey = "rgb:" + dims.key();
            id<MTLBuffer> persistentSpectrum = nil;
            if (loadPersistentMetalSourceSpectrum(device, persistentKey, source, fingerprint, &persistentSpectrum)) {
                ++timing.rgbSourceCacheHits;
                out->stack = persistentSpectrum;
                rgbSourceSpectrumCache.emplace(key, out->stack);
                return true;
            }
        }
        id<MTLBuffer> spectrum = nil;
        ++timing.rgbSourceCacheMisses;
        if (!timeCall(timing.sourceFftMs, [&] {
                return makeRgbSpectraStackMetal(device, queue, pipelines, source, width, height, dims, &spectrum, error);
            })) {
            return false;
        }
        rgbSourceSpectrumCache.emplace(key, spectrum);
        out->stack = spectrum;
        if (fingerprint != 0) {
            storePersistentMetalSourceSpectrum(device, "rgb:" + dims.key(), source, spectrum, fingerprint);
        }
        return true;
    };
    auto getScalarSourceSpectrum = [&](id<MTLBuffer> source,
                                       const PaddedFftDims& dims,
                                       id<MTLBuffer>* outSpectrum) -> bool {
        if (outSpectrum == nullptr) {
            return false;
        }
        const std::string key = sourceSpectrumCacheKey(source, dims);
        auto it = scalarSourceSpectrumCache.find(key);
        if (it != scalarSourceSpectrumCache.end()) {
            ++timing.scalarSourceCacheHits;
            *outSpectrum = it->second;
            return true;
        }
        const std::uint64_t fingerprintGpu = fingerprintBufferGpu(
            device, queue, pipelines, source,
            static_cast<NSUInteger>(width) * static_cast<NSUInteger>(height), error);
        const std::uint64_t fingerprint =
            fingerprintGpu != 0 ? fingerprintGpu : fingerprintScalarBuffer(source, width, height);
        {
            const std::string persistentKey = "scalar:" + dims.key();
            id<MTLBuffer> persistentSpectrum = nil;
            if (loadPersistentMetalSourceSpectrum(device, persistentKey, source, fingerprint, &persistentSpectrum)) {
                ++timing.scalarSourceCacheHits;
                *outSpectrum = persistentSpectrum;
                scalarSourceSpectrumCache.emplace(key, *outSpectrum);
                return true;
            }
        }
        id<MTLBuffer> spectrum = nil;
        ++timing.scalarSourceCacheMisses;
        if (!timeCall(timing.sourceFftMs, [&] {
                return makeScalarSpectrumMetal(device, queue, pipelines, source, width, height, dims, &spectrum, error);
            })) {
            return false;
        }
        scalarSourceSpectrumCache.emplace(key, spectrum);
        *outSpectrum = spectrum;
        if (fingerprint != 0) {
            storePersistentMetalSourceSpectrum(device, "scalar:" + dims.key(), source, spectrum, fingerprint);
        }
        return true;
    };
    std::unordered_map<std::string, id<MTLBuffer>> scalarSourceSpectrumR2CCache;
    std::unordered_map<std::string, std::shared_ptr<PersistentMetalKernelSpectrum>> kernelSpectrumR2CCache;
    auto getScalarSourceSpectrumR2C = [&](id<MTLBuffer> source,
                                          const PaddedFftDims& dims,
                                          id<MTLBuffer>* outSpectrum) -> bool {
        if (outSpectrum == nullptr) {
            return false;
        }
        const std::string key = sourceSpectrumCacheKey(source, dims) + ":r2c";
        auto it = scalarSourceSpectrumR2CCache.find(key);
        if (it != scalarSourceSpectrumR2CCache.end()) {
            ++timing.scalarSourceCacheHits;
            *outSpectrum = it->second;
            return true;
        }
        const std::uint64_t fingerprintGpu = fingerprintBufferGpu(
            device, queue, pipelines, source,
            static_cast<NSUInteger>(width) * static_cast<NSUInteger>(height), error);
        const std::uint64_t fingerprint =
            fingerprintGpu != 0 ? fingerprintGpu : fingerprintScalarBuffer(source, width, height);
        {
            const std::string persistentKey = "vkfft-r2c:" + dims.key();
            id<MTLBuffer> persistentSpectrum = nil;
            if (loadPersistentMetalSourceSpectrum(device, persistentKey, source, fingerprint, &persistentSpectrum)) {
                ++timing.scalarSourceCacheHits;
                *outSpectrum = persistentSpectrum;
                scalarSourceSpectrumR2CCache.emplace(key, *outSpectrum);
                return true;
            }
        }
        id<MTLBuffer> spectrum = nil;
        ++timing.scalarSourceCacheMisses;
        if (!timeCall(timing.sourceFftMs, [&] {
                return makeScalarSpectrumVkFFTR2CMetal(device, queue, pipelines, source, width, height, dims, &spectrum, error);
            })) {
            return false;
        }
        scalarSourceSpectrumR2CCache.emplace(key, spectrum);
        *outSpectrum = spectrum;
        if (fingerprint != 0) {
            storePersistentMetalSourceSpectrum(device, "vkfft-r2c:" + dims.key(), source, spectrum, fingerprint);
        }
        return true;
    };
    auto getKernelSpectrumR2C = [&](const LensDiffKernel& kernel, const PaddedFftDims& dims, id<MTLBuffer>* outSpectrum) -> bool {
        if (outSpectrum == nullptr) {
            return false;
        }
        const std::string key = metalKernelSpectrumCacheKey(kernel, dims) + ":r2c";
        auto it = kernelSpectrumR2CCache.find(key);
        if (it != kernelSpectrumR2CCache.end() && it->second && it->second->spectrum != nil) {
            ++timing.kernelCacheHits;
            *outSpectrum = it->second->spectrum;
            return true;
        }
        const std::string persistentKey = std::to_string(reinterpret_cast<std::uintptr_t>(device)) + ":" + key;
        {
            std::lock_guard<std::mutex> lock(gPersistentMetalR2CKernelSpectrumMutex);
            auto persistent = gPersistentMetalR2CKernelSpectra.find(persistentKey);
            if (persistent != gPersistentMetalR2CKernelSpectra.end() &&
                persistent->second && persistent->second->spectrum != nil) {
                ++timing.kernelCacheHits;
                gPersistentMetalR2CKernelSpectrumStamps[persistentKey] = ++gPersistentMetalR2CKernelSpectrumStamp;
                kernelSpectrumR2CCache.emplace(key, persistent->second);
                *outSpectrum = persistent->second->spectrum;
                return true;
            }
        }
        id<MTLBuffer> spectrum = nil;
        ++timing.kernelCacheMisses;
        if (!timeCall(timing.kernelFftMs, [&] {
                return makeKernelSpectrumVkFFTR2CMetal(device, queue, pipelines, kernel, dims, &spectrum, error);
            })) {
            return false;
        }
        auto entry = std::make_shared<PersistentMetalKernelSpectrum>();
        entry->spectrum = spectrum;
        entry->bytes = static_cast<std::size_t>(dims.paddedWidth + 2) *
                       static_cast<std::size_t>(dims.paddedHeight) * sizeof(float);
        {
            std::lock_guard<std::mutex> lock(gPersistentMetalR2CKernelSpectrumMutex);
            auto existing = gPersistentMetalR2CKernelSpectra.find(persistentKey);
            if (existing != gPersistentMetalR2CKernelSpectra.end()) {
                if (existing->second) {
                    gPersistentMetalR2CKernelSpectrumBytes -= existing->second->bytes;
                }
                gPersistentMetalR2CKernelSpectra.erase(existing);
                gPersistentMetalR2CKernelSpectrumStamps.erase(persistentKey);
            }
            const std::size_t r2cPersistentBudget = persistentMetalR2CKernelSpectrumBudgetBytes(device);
            while (!gPersistentMetalR2CKernelSpectra.empty() &&
                   gPersistentMetalR2CKernelSpectrumBytes + entry->bytes >
                       r2cPersistentBudget) {
                auto oldestKey = gPersistentMetalR2CKernelSpectra.end();
                std::uint64_t oldestStamp = ~0ull;
                for (auto candidate = gPersistentMetalR2CKernelSpectra.begin();
                     candidate != gPersistentMetalR2CKernelSpectra.end(); ++candidate) {
                    auto stampIt = gPersistentMetalR2CKernelSpectrumStamps.find(candidate->first);
                    const std::uint64_t stamp = stampIt == gPersistentMetalR2CKernelSpectrumStamps.end()
                        ? 0
                        : stampIt->second;
                    if (stamp < oldestStamp) {
                        oldestStamp = stamp;
                        oldestKey = candidate;
                    }
                }
                if (oldestKey == gPersistentMetalR2CKernelSpectra.end()) {
                    break;
                }
                if (oldestKey->second) {
                    gPersistentMetalR2CKernelSpectrumBytes -= oldestKey->second->bytes;
                }
                gPersistentMetalR2CKernelSpectrumStamps.erase(oldestKey->first);
                gPersistentMetalR2CKernelSpectra.erase(oldestKey);
            }
            if (gPersistentMetalR2CKernelSpectrumBytes + entry->bytes <= r2cPersistentBudget) {
                gPersistentMetalR2CKernelSpectra[persistentKey] = entry;
                gPersistentMetalR2CKernelSpectrumStamps[persistentKey] = ++gPersistentMetalR2CKernelSpectrumStamp;
                gPersistentMetalR2CKernelSpectrumBytes += entry->bytes;
            }
        }
        kernelSpectrumR2CCache.emplace(key, entry);
        *outSpectrum = entry->spectrum;
        return true;
    };
    auto convolveRgbSpectraToImage = [&](const RgbSourceSpectraMetal& sourceSpectra,
                                         const LensDiffKernel& kernel,
                                         id<MTLBuffer>* outBuffer) -> bool {
        id<MTLBuffer> kernelSpectrum = nil;
        if (!getKernelSpectrum(kernel, sourceSpectra.dims, &kernelSpectrum) ||
            !timeCall(timing.convolutionMs, [&] {
                return convolveRgbSpectrumStackToImageMetal(device, queue, pipelines, sourceSpectra.stack, kernelSpectrum, width, height,
                                                           sourceSpectra.dims, outBuffer, error);
            })) {
            return false;
        }
        return true;
    };
    auto runRgbConvolutionFromSource = [&](id<MTLBuffer> source, const LensDiffKernel& kernel, id<MTLBuffer>* outBuffer) -> bool {
        RgbSourceSpectraMetal sourceSpectra {};
        return buildRgbSourceSpectra(source, paddedFftDimsForKernel(kernel.size), &sourceSpectra) &&
               convolveRgbSpectraToImage(sourceSpectra, kernel, outBuffer);
    };
    auto runShoulder = [&](id<MTLBuffer> image, float shoulder) -> bool {
        if (shoulder <= 0.0f) return true;
        const ShoulderParamsGpu shoulderParams {width, height, shoulder};
        id<MTLBuffer> shoulderBuffer = makeParamBuffer(device, shoulderParams, error);
        return shoulderBuffer != nil &&
               encode2d(pipelines->applyShoulder, @[image, shoulderBuffer], width, height);
    };
    auto mapSpectralImageFromDriver = [&](id<MTLBuffer> driverSource,
                                          const std::vector<LensDiffPsfBin>& bins,
                                          bool useCore,
                                          bool useStructure,
                                          id<MTLBuffer>* outBuffer) -> bool {
        const LensDiffSpectrumConfig zoneSpectrumConfig = BuildLensDiffSpectrumConfig(params, bins);
        std::array<id<MTLBuffer>, kLensDiffMaxSpectralBins> planes {};
        planes.fill(nil);
        const int activeBins = std::min<int>(static_cast<int>(bins.size()), kLensDiffMaxSpectralBins);
        int maxKernelSize = 1;
        for (int i = 0; i < activeBins; ++i) {
            const LensDiffKernel* kernel = &bins[static_cast<std::size_t>(i)].full;
            if (useCore && !useStructure) kernel = &bins[static_cast<std::size_t>(i)].core;
            else if (!useCore && useStructure) kernel = &bins[static_cast<std::size_t>(i)].structure;
            maxKernelSize = std::max(maxKernelSize, kernel->size);
        }
        const PaddedFftDims dims = paddedFftDimsForKernel(maxKernelSize);
        const char* metalR2CEnv = std::getenv("LENSDIFF_METAL_VKFFT_R2C");
        const bool useR2C = metalR2CEnv == nullptr ? true : std::strcmp(metalR2CEnv, "0") != 0;
        id<MTLBuffer> driverSpectrum = nil;
        if (useR2C ? !getScalarSourceSpectrumR2C(driverSource, dims, &driverSpectrum)
                   : !getScalarSourceSpectrum(driverSource, dims, &driverSpectrum)) {
            return false;
        }
        std::vector<id<MTLBuffer>> kernelSpectra;
        kernelSpectra.reserve(static_cast<std::size_t>(activeBins));
        for (int i = 0; i < activeBins; ++i) {
            const LensDiffKernel* kernel = &bins[static_cast<std::size_t>(i)].full;
            if (useCore && !useStructure) kernel = &bins[static_cast<std::size_t>(i)].core;
            else if (!useCore && useStructure) kernel = &bins[static_cast<std::size_t>(i)].structure;
            id<MTLBuffer> kernelSpectrum = nil;
            if (useR2C ? !getKernelSpectrumR2C(*kernel, dims, &kernelSpectrum)
                       : !getKernelSpectrum(*kernel, dims, &kernelSpectrum)) {
                return false;
            }
            kernelSpectra.push_back(kernelSpectrum);
        }
        SpectralMapParamsGpu spectralParams {};
        spectralParams.width = width;
        spectralParams.height = height;
        spectralParams.binCount = zoneSpectrumConfig.binCount;
        spectralParams.chromaticAffectsLuma = params.chromaticAffectsLuma ? 1 : 0;
        spectralParams.spectrumForce = static_cast<float>(std::clamp(params.spectrumForce, 0.0, 1.0));
        spectralParams.spectrumSaturation = static_cast<float>(std::max(0.0, params.spectrumSaturation));
        std::copy(zoneSpectrumConfig.naturalMatrix.begin(), zoneSpectrumConfig.naturalMatrix.end(), spectralParams.naturalMatrix);
        std::copy(zoneSpectrumConfig.styleMatrix.begin(), zoneSpectrumConfig.styleMatrix.end(), spectralParams.styleMatrix);
        if (useR2C) {
            *outBuffer = nil;
            return timeCall(timing.convolutionMs, [&] {
                return convolveScalarSpectrumVkFFTR2CToImageMetal(device, queue, pipelines, driverSpectrum, kernelSpectra,
                                                                 width, height, dims, spectralParams, outBuffer, error);
            });
        }
        if (!timeCall(timing.convolutionMs, [&] {
                return convolveScalarSpectrumToPlanesStackMetal(device, queue, pipelines, driverSpectrum, kernelSpectra, width, height,
                                                                dims, &planes, error);
            })) {
            return false;
        }
        *outBuffer = makeRgbaBuffer();
        id<MTLBuffer> spectralParamsBuffer = makeParamBuffer(device, spectralParams, error);
        for (int i = activeBins; i < kLensDiffMaxSpectralBins; ++i) {
            planes[static_cast<std::size_t>(i)] = planes[0];
        }
        return *outBuffer != nil && spectralParamsBuffer != nil &&
               encode2d(pipelines->mapSpectral,
                        @[planes[0], planes[1], planes[2], planes[3], planes[4],
                          planes[5], planes[6], planes[7], planes[8],
                          *outBuffer, spectralParamsBuffer],
                        width, height);
    };
    auto renderFromBins = [&](const std::vector<LensDiffPsfBin>& bins,
                              id<MTLBuffer>* outEffect,
                              id<MTLBuffer>* outCore,
                              id<MTLBuffer>* outStructure) -> bool {
        if (params.spectralMode == LensDiffSpectralMode::Mono) {
            const char* monoR2CEnv = std::getenv("LENSDIFF_METAL_VKFFT_R2C");
            const bool useMonoR2C = monoR2CEnv == nullptr ? true : std::strcmp(monoR2CEnv, "0") != 0;
            if (!splitMode && outCore == nullptr && outStructure == nullptr && useMonoR2C) {
                const PaddedFftDims monoDims = paddedFftDimsForKernel(bins.front().full.size);
                id<MTLBuffer> kernelSpectrum = nil;
                if (!getKernelSpectrumR2C(bins.front().full, monoDims, &kernelSpectrum)) {
                    return false;
                }
                *outEffect = nil;
                return timeCall(timing.convolutionMs, [&] {
                    return convolveMonoRgbVkFFTR2CToImageMetal(
                        device, queue, pipelines, redistributed, kernelSpectrum,
                        width, height, monoDims, 0.0f, outEffect, error);
                });
            }
            int monoMaxKernelSize = bins.front().full.size;
            if (splitMode || outCore != nullptr) monoMaxKernelSize = std::max(monoMaxKernelSize, bins.front().core.size);
            if (splitMode || outStructure != nullptr) monoMaxKernelSize = std::max(monoMaxKernelSize, bins.front().structure.size);
            RgbSourceSpectraMetal redistributedSpectra {};
            if (!buildRgbSourceSpectra(redistributed, paddedFftDimsForKernel(monoMaxKernelSize), &redistributedSpectra)) {
                return false;
            }
            auto convolveRedistributed = [&](const LensDiffKernel& kernel, id<MTLBuffer>* outBuffer) {
                return convolveRgbSpectraToImage(redistributedSpectra, kernel, outBuffer);
            };
            id<MTLBuffer> localCore = nil;
            id<MTLBuffer> localStructure = nil;
            id<MTLBuffer> localFull = nil;
            if (splitMode) {
                if (!convolveRedistributed(bins.front().core, &localCore) ||
                    !convolveRedistributed(bins.front().structure, &localStructure) ||
                    !runShoulder(localCore, static_cast<float>(params.coreShoulder)) ||
                    !runShoulder(localStructure, static_cast<float>(params.structureShoulder))) {
                    return false;
                }
                *outEffect = makeRgbaBuffer();
                const CombineParamsGpu combineParams {width, height, static_cast<float>(std::max(0.0, params.coreGain)),
                                                      static_cast<float>(std::max(0.0, params.structureGain))};
                id<MTLBuffer> combineParamsBuffer = makeParamBuffer(device, combineParams, error);
                if (*outEffect == nil || combineParamsBuffer == nil ||
                    !encode2d(pipelines->combine, @[localCore, localStructure, *outEffect, combineParamsBuffer], width, height)) {
                    return false;
                }
                if (outCore != nullptr) *outCore = localCore;
                if (outStructure != nullptr) *outStructure = localStructure;
                return true;
            }
            if (!convolveRedistributed(bins.front().full, &localFull)) {
                return false;
            }
            *outEffect = localFull;
            if (outCore != nullptr && !convolveRedistributed(bins.front().core, outCore)) return false;
            if (outStructure != nullptr && !convolveRedistributed(bins.front().structure, outStructure)) return false;
            return true;
        }

        id<MTLBuffer> localCore = nil;
        id<MTLBuffer> localStructure = nil;
        if (splitMode) {
            if (!mapSpectralImageFromDriver(driver, bins, true, false, &localCore) ||
                !mapSpectralImageFromDriver(driver, bins, false, true, &localStructure) ||
                !runShoulder(localCore, static_cast<float>(params.coreShoulder)) ||
                !runShoulder(localStructure, static_cast<float>(params.structureShoulder))) {
                return false;
            }
            *outEffect = makeRgbaBuffer();
            const CombineParamsGpu combineParams {width, height, static_cast<float>(std::max(0.0, params.coreGain)),
                                                  static_cast<float>(std::max(0.0, params.structureGain))};
            id<MTLBuffer> combineParamsBuffer = makeParamBuffer(device, combineParams, error);
            if (*outEffect == nil || combineParamsBuffer == nil ||
                !encode2d(pipelines->combine, @[localCore, localStructure, *outEffect, combineParamsBuffer], width, height)) {
                return false;
            }
            if (outCore != nullptr) *outCore = localCore;
            if (outStructure != nullptr) *outStructure = localStructure;
            return true;
        }
        if (!mapSpectralImageFromDriver(driver, bins, true, true, outEffect)) return false;
        if (outCore != nullptr && !mapSpectralImageFromDriver(driver, bins, true, false, outCore)) return false;
        if (outStructure != nullptr && !mapSpectralImageFromDriver(driver, bins, false, true, outStructure)) return false;
        return true;
    };
    id<MTLBuffer> effectBuffer = nil;
    id<MTLBuffer> coreBuffer = nil;
    id<MTLBuffer> structureBuffer = nil;
    id<MTLBuffer> scatterPreview = nil;
    id<MTLBuffer> creativeFringePreview = nil;
    id<MTLBuffer> finalBuffer = nil;

    if (cache.fieldZones.empty()) {
        if (!renderFromBins(cache.bins, &effectBuffer,
                            needCoreOutput ? &coreBuffer : nullptr,
                            needStructureOutput ? &structureBuffer : nullptr)) {
            return false;
        }
    } else {
        const auto fieldZonesStart = std::chrono::steady_clock::now();
        timing.fieldZoneBatchDepth = std::max(timing.fieldZoneBatchDepth, static_cast<int>(cache.fieldZones.size()));
        effectBuffer = makeRgbaBuffer();
        if (effectBuffer == nil || !zeroRgbaBuffer(effectBuffer) ||
            (needCoreOutput && ((coreBuffer = makeRgbaBuffer()) == nil || !zeroRgbaBuffer(coreBuffer))) ||
            (needStructureOutput && ((structureBuffer = makeRgbaBuffer()) == nil || !zeroRgbaBuffer(structureBuffer)))) {
            return false;
        }
        id<MTLCommandBuffer> fieldBlendCommandBuffer = [queue commandBuffer];
        id<MTLComputeCommandEncoder> fieldBlendEncoder = [fieldBlendCommandBuffer computeCommandEncoder];
        if (fieldBlendEncoder == nil) {
            if (error) *error = "metal-field-zone-encoder-create-failed";
            return false;
        }
        ++renderCounters.commandBufferCount;
        // Stacked Mono: one batched convolution for all zones instead of
        // one renderFromBins (and several commitAndWait) per zone.
        bool stackedDone = false;
        if (params.spectralMode == LensDiffSpectralMode::Mono && !splitMode &&
            !needCore && !needStructure && cache.fieldZones.size() == 9U) {
            int maxKernelSize = 1;
            for (const auto& zone : cache.fieldZones) {
                if (!zone.bins.empty()) {
                    maxKernelSize = std::max(maxKernelSize, zone.bins.front().full.size);
                }
            }
            RgbSourceSpectraMetal stackedSpectra {};
            std::vector<id<MTLBuffer>> stackedKernelSpectra;
            stackedKernelSpectra.reserve(cache.fieldZones.size());
            id<MTLBuffer> zoneStack = nil;
            if (buildRgbSourceSpectra(redistributed, paddedFftDimsForKernel(maxKernelSize), &stackedSpectra)) {
                for (const auto& zone : cache.fieldZones) {
                    id<MTLBuffer> kernelSpectrum = nil;
                    if (zone.bins.empty() ||
                        !getKernelSpectrum(zone.bins.front().full, stackedSpectra.dims, &kernelSpectrum)) {
                        kernelSpectrum = nil;
                        break;
                    }
                    stackedKernelSpectra.push_back(kernelSpectrum);
                }
            }
            if (stackedSpectra.stack != nil &&
                stackedKernelSpectra.size() == cache.fieldZones.size() &&
                timeCall(timing.convolutionMs, [&] {
                    return convolveRgbFieldStackMetal(device, queue, pipelines, stackedSpectra.stack,
                                                      stackedKernelSpectra, width, height,
                                                      stackedSpectra.dims, &zoneStack, error);
                })) {
                int zoneIndex = 0;
                for (const auto& zone : cache.fieldZones) {
                    const FieldBlendParamsGpu blendParams {width, height, zone.zoneX, zone.zoneY, 1.0f};
                    id<MTLBuffer> blendParamsBuffer = makeParamBuffer(device, blendParams, error);
                    if (blendParamsBuffer == nil) {
                        return false;
                    }
                    [fieldBlendEncoder setBuffer:zoneStack offset:rgbaBytes * static_cast<NSUInteger>(zoneIndex) atIndex:0];
                    [fieldBlendEncoder setBuffer:effectBuffer offset:0 atIndex:1];
                    [fieldBlendEncoder setBuffer:blendParamsBuffer offset:0 atIndex:2];
                    dispatch2d(fieldBlendEncoder, pipelines->accumulateWeighted, width, height);
                    ++zoneIndex;
                }
                stackedDone = true;
            }
        }
        bool splitFusedDone = false;
        {
            const char* metalR2CEnv = std::getenv("LENSDIFF_METAL_VKFFT_R2C");
            const bool metalR2CRequested =
                metalR2CEnv == nullptr || std::strcmp(metalR2CEnv, "0") != 0;
            bool splitFusedSelected =
                splitMode && needCore && needStructure && metalR2CRequested &&
                metalSplitFusedEnabled() &&
                (params.spectralMode == LensDiffSpectralMode::Spectral5 ||
                 params.spectralMode == LensDiffSpectralMode::Spectral9) &&
                !cache.fieldZones.empty();
            if (splitFusedSelected) {
                for (const auto& zone : cache.fieldZones) {
                    const int binCount = std::min<int>(
                        static_cast<int>(zone.bins.size()), kLensDiffMaxSpectralBins);
                    if (binCount <= 0) {
                        splitFusedSelected = false;
                        break;
                    }
                    for (int i = 0; i < binCount; ++i) {
                        if (zone.bins[static_cast<std::size_t>(i)].core.size <= 0 ||
                            zone.bins[static_cast<std::size_t>(i)].structure.size <= 0) {
                            splitFusedSelected = false;
                            break;
                        }
                    }
                    if (!splitFusedSelected) break;
                }
            }
            if (splitFusedSelected) {
                for (const auto& zone : cache.fieldZones) {
                    const int binCount = std::min<int>(
                        static_cast<int>(zone.bins.size()), kLensDiffMaxSpectralBins);
                    int maxKernelSize = 1;
                    for (int i = 0; i < binCount; ++i) {
                        const LensDiffPsfBin& bin = zone.bins[static_cast<std::size_t>(i)];
                        maxKernelSize = std::max(maxKernelSize, bin.core.size);
                        maxKernelSize = std::max(maxKernelSize, bin.structure.size);
                    }
                    const PaddedFftDims dims = paddedFftDimsForKernel(maxKernelSize);
                    id<MTLBuffer> driverSpectrum = nil;
                    if (!getScalarSourceSpectrumR2C(driver, dims, &driverSpectrum)) {
                        return false;
                    }
                    std::vector<id<MTLBuffer>> coreKernelSpectra;
                    std::vector<id<MTLBuffer>> structureKernelSpectra;
                    coreKernelSpectra.reserve(static_cast<std::size_t>(binCount));
                    structureKernelSpectra.reserve(static_cast<std::size_t>(binCount));
                    for (int i = 0; i < binCount; ++i) {
                        const LensDiffPsfBin& bin = zone.bins[static_cast<std::size_t>(i)];
                        id<MTLBuffer> coreSpectrum = nil;
                        id<MTLBuffer> structureSpectrum = nil;
                        if (!getKernelSpectrumR2C(bin.core, dims, &coreSpectrum) ||
                            !getKernelSpectrumR2C(bin.structure, dims, &structureSpectrum)) {
                            return false;
                        }
                        coreKernelSpectra.push_back(coreSpectrum);
                        structureKernelSpectra.push_back(structureSpectrum);
                    }
                    const LensDiffSpectrumConfig zoneConfig =
                        BuildLensDiffSpectrumConfig(params, zone.bins);
                    SpectralMapParamsGpu spectralParams {};
                    spectralParams.width = width;
                    spectralParams.height = height;
                    spectralParams.binCount = zoneConfig.binCount;
                    spectralParams.chromaticAffectsLuma = params.chromaticAffectsLuma ? 1 : 0;
                    spectralParams.spectrumForce = static_cast<float>(std::clamp(params.spectrumForce, 0.0, 1.0));
                    spectralParams.spectrumSaturation = static_cast<float>(std::max(0.0, params.spectrumSaturation));
                    std::copy(zoneConfig.naturalMatrix.begin(), zoneConfig.naturalMatrix.end(),
                              spectralParams.naturalMatrix);
                    std::copy(zoneConfig.styleMatrix.begin(), zoneConfig.styleMatrix.end(),
                              spectralParams.styleMatrix);
                    if (!timeCall(timing.convolutionMs, [&] {
                            return convolveScalarSpectrumVkFFTR2CSplitAccumulateMetal(
                                device, queue, pipelines, driverSpectrum,
                                coreKernelSpectra, structureKernelSpectra,
                                width, height, dims, spectralParams, params,
                                zone.zoneX, zone.zoneY,
                                effectBuffer, coreBuffer, structureBuffer, error);
                        })) {
                        return false;
                    }
                    // Drop this zone's render-local strong references so the
                    // bounded persistent cache is the only cross-zone
                    // retention; otherwise a 9-zone split render would pin
                    // every generated kernel spectrum for the whole frame
                    // even when the persistent LRU evicted it.
                    for (int i = 0; i < binCount; ++i) {
                        const LensDiffPsfBin& bin = zone.bins[static_cast<std::size_t>(i)];
                        kernelSpectrumR2CCache.erase(
                            metalKernelSpectrumCacheKey(bin.core, dims) + ":r2c");
                        kernelSpectrumR2CCache.erase(
                            metalKernelSpectrumCacheKey(bin.structure, dims) + ":r2c");
                    }
                }
                splitFusedDone = true;
            }
        }
        if (!stackedDone && !splitFusedDone) {
        for (const auto& zone : cache.fieldZones) {
            id<MTLBuffer> zoneEffect = nil;
            id<MTLBuffer> zoneCore = nil;
            id<MTLBuffer> zoneStructure = nil;
            if (!renderFromBins(zone.bins, &zoneEffect, needCore ? &zoneCore : nullptr, needStructure ? &zoneStructure : nullptr)) {
                return false;
            }
            const FieldBlendParamsGpu blendParams {width, height, zone.zoneX, zone.zoneY, 1.0f};
            id<MTLBuffer> blendParamsBuffer = makeParamBuffer(device, blendParams, error);
            if (blendParamsBuffer == nil ||
                !encode2dDispatch(fieldBlendEncoder, pipelines->accumulateWeighted, @[zoneEffect, effectBuffer, blendParamsBuffer], width, height) ||
                (needCoreOutput && !encode2dDispatch(fieldBlendEncoder, pipelines->accumulateWeighted, @[zoneCore, coreBuffer, blendParamsBuffer], width, height)) ||
                (needStructureOutput && !encode2dDispatch(fieldBlendEncoder, pipelines->accumulateWeighted, @[zoneStructure, structureBuffer, blendParamsBuffer], width, height))) {
                return false;
            }
        }
        }
        [fieldBlendEncoder endEncoding];
        if (!commitAndWaitCounted(&renderCounters, fieldBlendCommandBuffer, error)) {
            return false;
        }
        timing.fieldZonesMs += std::chrono::duration_cast<std::chrono::duration<double, std::milli>>(
                                   std::chrono::steady_clock::now() - fieldZonesStart)
                                   .count();
    }

    // Energy preserve: the effect scale is folded into the composite
    // kernel when the final image is rendered (scatter, fringe and
    // combine are linear in RGB), saving a full-frame read+write pass.
    float deferredPreserveScale = 1.0f;
    if (params.energyMode == LensDiffEnergyMode::Preserve && effectBuffer != nil) {
        id<MTLBuffer> inputEnergyBuffer = nil;
        id<MTLBuffer> effectEnergyBuffer = nil;
        id<MTLBuffer> preserveScaleBuffer = makeSizedBuffer(sizeof(float));
        const PreserveScaleParamsGpu preserveScaleParams {1e-6f};
        id<MTLBuffer> preserveScaleParamsBuffer = makeParamBuffer(device, preserveScaleParams, error);
        if (preserveScaleBuffer == nil || preserveScaleParamsBuffer == nil) {
            return false;
        }
        const bool preserveScaleDeferred = params.debugView == LensDiffDebugView::Final;
        id<MTLCommandBuffer> preserveCommandBuffer = [queue commandBuffer];
        ++renderCounters.commandBufferCount;
        id<MTLComputeCommandEncoder> preserveEncoder = [preserveCommandBuffer computeCommandEncoder];
        const bool ok = encodeReduceEnergyToScalar(preserveEncoder, redistributed, &inputEnergyBuffer) &&
                        encodeReduceEnergyToScalar(preserveEncoder, effectBuffer, &effectEnergyBuffer) &&
                        encode1dDispatch(preserveEncoder,
                                         pipelines->computePreserveScale,
                                         @[inputEnergyBuffer, effectEnergyBuffer, preserveScaleBuffer, preserveScaleParamsBuffer],
                                         1);
        [preserveEncoder endEncoding];
        if (!ok || !commitAndWaitCounted(&renderCounters, preserveCommandBuffer, error)) {
            return false;
        }
        if (preserveScaleDeferred) {
            deferredPreserveScale = *static_cast<const float*>(preserveScaleBuffer.contents);
        } else {
            const DynamicScaleParamsGpu dynamicScaleParams {width, height};
            id<MTLBuffer> dynamicScaleParamsBuffer = makeParamBuffer(device, dynamicScaleParams, error);
            if (dynamicScaleParamsBuffer == nil ||
                !encode2d(pipelines->scaleRgbDynamic,
                          @[effectBuffer, preserveScaleBuffer, dynamicScaleParamsBuffer],
                          width,
                          height)) {
                return false;
            }
        }
    }

    const double scatterRadiusPx = ResolveLensDiffScatterRadiusPx(params);
    const bool scatterActive = params.scatterAmount > 1e-6 && scatterRadiusPx > 0.25;
    const bool scatterDebug = params.debugView == LensDiffDebugView::Scatter;
    if (scatterActive || scatterDebug) {
        if (scatterActive) {
            const char* metalScatterSpatialEnv = std::getenv("LENSDIFF_METAL_SCATTER_SPATIAL");
            const bool useSpatialScatter = scatterRadiusPx <= 256.0 &&
                (metalScatterSpatialEnv == nullptr || std::strcmp(metalScatterSpatialEnv, "0") != 0);
            if (useSpatialScatter) {
                // Separable spatial Gaussian with the same discrete
                // kernel as the FFT path; the vertical pass folds in
                // the combine (effect + amount * blur) unless the
                // scatter preview is the debug output.
                if (scatterDebug) {
                    scatterPreview = makeRgbaBuffer();
                    if (scatterPreview == nil) {
                        return false;
                    }
                }
                const std::vector<float> kernel1d =
                    buildGaussian1DHost(static_cast<float>(scatterRadiusPx));
                const int kernelRadius = static_cast<int>((kernel1d.size() - 1) / 2U);
                id<MTLBuffer> scatterTmp = makeRgbaBuffer();
                id<MTLBuffer> kernel1dBuffer = makeSharedBufferWithBytes(
                    device, kernel1d.data(), kernel1d.size() * sizeof(float), error);
                const ScatterParamsGpu horizParams {width, height, kernelRadius, 0, 0.0f};
                id<MTLBuffer> horizParamsBuffer = makeParamBuffer(device, horizParams, error);
                const ScatterParamsGpu vertParams {
                    width, height, kernelRadius, scatterDebug ? 0 : 1,
                    static_cast<float>(std::max(0.0, params.scatterAmount))};
                id<MTLBuffer> vertParamsBuffer = makeParamBuffer(device, vertParams, error);
                if (scatterTmp == nil || kernel1dBuffer == nil || horizParamsBuffer == nil || vertParamsBuffer == nil) {
                    return false;
                }
                id<MTLCommandBuffer> commandBuffer = [queue commandBuffer];
                ++renderCounters.commandBufferCount;
                id<MTLComputeCommandEncoder> encoder = [commandBuffer computeCommandEncoder];
                const bool wideScatter = kernelRadius > 128;
                [encoder setBuffer:effectBuffer offset:0 atIndex:0];
                [encoder setBuffer:scatterTmp offset:0 atIndex:1];
                [encoder setBuffer:kernel1dBuffer offset:0 atIndex:2];
                [encoder setBuffer:horizParamsBuffer offset:0 atIndex:3];
                dispatchThreadgroups2d(encoder,
                                       wideScatter ? pipelines->scatterHorizontalWide : pipelines->scatterHorizontal,
                                       (width + 511) / 512, height, 128, 1);
                id<MTLBuffer> verticalDst = scatterDebug ? scatterPreview : effectBuffer;
                [encoder setBuffer:scatterTmp offset:0 atIndex:0];
                [encoder setBuffer:verticalDst offset:0 atIndex:1];
                [encoder setBuffer:verticalDst offset:0 atIndex:2];
                [encoder setBuffer:kernel1dBuffer offset:0 atIndex:3];
                [encoder setBuffer:vertParamsBuffer offset:0 atIndex:4];
                if (wideScatter) {
                    dispatchThreadgroups2d(encoder, pipelines->scatterVerticalWide,
                                           (width + 7) / 8, (height + 15) / 16, 8, 8);
                } else {
                    dispatchThreadgroups2d(encoder, pipelines->scatterVertical,
                                           (width + 15) / 16, (height + 63) / 64, 16, 8);
                }
                [encoder endEncoding];
                if (!commitAndWaitCounted(&renderCounters, commandBuffer, error)) {
                    return false;
                }
            } else {
                const LensDiffKernel scatterKernel = buildGaussianKernelHost(static_cast<float>(scatterRadiusPx));
                if (!runRgbConvolutionFromSource(effectBuffer, scatterKernel, &scatterPreview)) {
                    return false;
                }
                const CombineParamsGpu combineParams {width, height, 1.0f, static_cast<float>(std::max(0.0, params.scatterAmount))};
                id<MTLBuffer> combineParamsBuffer = makeParamBuffer(device, combineParams, error);
                id<MTLBuffer> combinedEffect = makeRgbaBuffer();
                if (combineParamsBuffer == nil || combinedEffect == nil ||
                    !encode2d(pipelines->combine, @[effectBuffer, scatterPreview, combinedEffect, combineParamsBuffer], width, height)) {
                    return false;
                }
                effectBuffer = combinedEffect;
            }
        } else {
            scatterPreview = makeRgbaBuffer();
            if (scatterPreview == nil || !zeroRgbaBuffer(scatterPreview)) {
                return false;
            }
        }
    }

    const double creativeFringePx = ResolveLensDiffCreativeFringePx(params);
    const bool creativeFringeActive = creativeFringePx > 1e-6;
    const bool creativeFringeDebug = params.debugView == LensDiffDebugView::CreativeFringe;
    if (creativeFringeActive || creativeFringeDebug) {
        if (creativeFringeActive) {
            id<MTLBuffer> fringedEffect = makeRgbaBuffer();
            if (creativeFringeDebug) {
                creativeFringePreview = makeRgbaBuffer();
            }
            const FringeParamsGpu fringeParams {
                width, height, static_cast<float>(std::max(0.0, creativeFringePx)), creativeFringeDebug ? 1 : 0};
            id<MTLBuffer> fringeParamsBuffer = makeParamBuffer(device, fringeParams, error);
            if (fringedEffect == nil || (creativeFringeDebug && creativeFringePreview == nil) || fringeParamsBuffer == nil) {
                return false;
            }
            // Swap the buffers instead of copying the fringed result
            // back over `effect`; skip preview writes unless debug.
            id<MTLBuffer> previewTarget = creativeFringeDebug ? creativeFringePreview : fringedEffect;
            if (!encode2d(pipelines->creativeFringe,
                          @[effectBuffer, fringedEffect, previewTarget, fringeParamsBuffer],
                          width, height)) {
                return false;
            }
            effectBuffer = fringedEffect;
        } else {
            creativeFringePreview = makeRgbaBuffer();
            if (creativeFringePreview == nil || !zeroRgbaBuffer(creativeFringePreview)) {
                return false;
            }
        }
    }

    const float effectGain = params.energyMode == LensDiffEnergyMode::Preserve
        ? static_cast<float>(clampValue(params.effectGain, 0.0, 1.0))
        : static_cast<float>(std::max(0.0, params.effectGain));
    const float coreCompensation = params.energyMode == LensDiffEnergyMode::Preserve
        ? effectGain
        : static_cast<float>(std::max(0.0, params.coreCompensation));

    // Direct output path: when the destination is the full contiguous
    // frame, composite and output encoding run in one pass straight
    // into the host destination buffer.
    bool directCompositeOutput = false;
    NSUInteger directCompositeOffset = 0;
    if (params.debugView == LensDiffDebugView::Final && !resolutionAwareActive && request.dst.data != nullptr) {
        const LensDiffImageRect directRect = intersectRect(request.renderWindow, request.dst.bounds);
        const int srcOffsetX = directRect.x1 - request.src.bounds.x1;
        const int srcOffsetY = directRect.y1 - request.src.bounds.y1;
        if (directRect.width() == nativeWidth && directRect.height() == nativeHeight &&
            srcOffsetX == 0 && srcOffsetY == 0 &&
            static_cast<std::size_t>(request.dst.rowBytes) ==
                static_cast<std::size_t>(nativeWidth) * 4u * sizeof(float)) {
            const std::size_t byteOffset =
                static_cast<std::size_t>(directRect.y1 - request.dst.bounds.y1) *
                    static_cast<std::size_t>(request.dst.rowBytes) +
                static_cast<std::size_t>(directRect.x1 - request.dst.bounds.x1) * 4u * sizeof(float);
            if (byteOffset + nativeRgbaBytes <= dstBuffer.length) {
                directCompositeOutput = true;
                directCompositeOffset = byteOffset;
            }
        }
    }

    if (params.debugView == LensDiffDebugView::Final) {
        const auto compositeStart = std::chrono::steady_clock::now();
        if (directCompositeOutput) {
            const CompositePackedParamsGpu packedParams {
                width, height, effectGain, coreCompensation, maxRedistributedSubtractScale,
                deferredPreserveScale, static_cast<int>(params.inputTransfer), 0};
            id<MTLBuffer> packedParamsBuffer = makeParamBuffer(device, packedParams, error);
            if (packedParamsBuffer == nil) {
                return false;
            }
            id<MTLCommandBuffer> directCommandBuffer = [queue commandBuffer];
            ++renderCounters.commandBufferCount;
            id<MTLComputeCommandEncoder> directEncoder = [directCommandBuffer computeCommandEncoder];
            [directEncoder setBuffer:linearSrcNative offset:0 atIndex:0];
            [directEncoder setBuffer:redistributed offset:0 atIndex:1];
            [directEncoder setBuffer:effectBuffer offset:0 atIndex:2];
            [directEncoder setBuffer:dstBuffer offset:directCompositeOffset atIndex:3];
            [directEncoder setBuffer:packedParamsBuffer offset:0 atIndex:4];
            dispatch2d(directEncoder, pipelines->compositeToPacked, width, height);
            [directEncoder endEncoding];
            if (!commitAndWaitCounted(&renderCounters, directCommandBuffer, error)) {
                return false;
            }
        } else {
        id<MTLBuffer> compositeRedistributed = redistributed;
        id<MTLBuffer> compositeEffect = effectBuffer;
        int compositeWidth = width;
        int compositeHeight = height;
        if (resolutionAwareActive) {
            compositeRedistributed = makeNativeRgbaBuffer();
            compositeEffect = makeNativeRgbaBuffer();
            compositeWidth = nativeWidth;
            compositeHeight = nativeHeight;
            if (compositeRedistributed == nil || compositeEffect == nil) {
                return false;
            }
        }
        finalBuffer = resolutionAwareActive ? makeNativeRgbaBuffer() : makeRgbaBuffer();
        const CompositeParamsGpu compositeParams {compositeWidth, compositeHeight, effectGain, coreCompensation, maxRedistributedSubtractScale,
                                                  deferredPreserveScale};
        id<MTLBuffer> compositeParamsBuffer = makeParamBuffer(device, compositeParams, error);
        if (finalBuffer == nil || compositeRedistributed == nil || compositeEffect == nil || compositeParamsBuffer == nil) {
            return false;
        }
        if (resolutionAwareActive) {
            id<MTLCommandBuffer> finalCompositeCommandBuffer = [queue commandBuffer];
            ++renderCounters.commandBufferCount;
            id<MTLComputeCommandEncoder> finalCompositeEncoder = [finalCompositeCommandBuffer computeCommandEncoder];
            const bool ok = encodeResampleRgbaDispatch(finalCompositeEncoder, redistributed, compositeRedistributed, width, height, nativeWidth, nativeHeight) &&
                            encodeResampleRgbaDispatch(finalCompositeEncoder, effectBuffer, compositeEffect, width, height, nativeWidth, nativeHeight) &&
                            encode2dDispatch(finalCompositeEncoder,
                                             pipelines->composite,
                                             @[linearSrcNative, compositeRedistributed, compositeEffect, finalBuffer, compositeParamsBuffer],
                                             compositeWidth,
                                             compositeHeight);
            [finalCompositeEncoder endEncoding];
            if (!ok || !commitAndWaitCounted(&renderCounters, finalCompositeCommandBuffer, error)) {
                return false;
            }
        } else if (!encode2d(pipelines->composite,
                             @[linearSrc, compositeRedistributed, compositeEffect, finalBuffer, compositeParamsBuffer],
                             compositeWidth,
                             compositeHeight)) {
            return false;
        }
        }
        timing.compositeOutputMs += std::chrono::duration_cast<std::chrono::duration<double, std::milli>>(
                                        std::chrono::steady_clock::now() - compositeStart)
                                        .count();
    }

    const LensDiffImageRect outputRect = intersectRect(request.renderWindow, request.dst.bounds);
    if (outputRect.width() <= 0 || outputRect.height() <= 0) {
        renderSucceeded = true;
        LogLensDiffDiagnosticEvent("metal-output-empty", "renderWindow-outside-dst");
        renderScopeResult = true;
        return true;
    }

    const OutputParamsGpu outParams {
        nativeWidth, nativeHeight, request.src.bounds.x1, request.src.bounds.y1,
        request.dst.bounds.x1, request.dst.bounds.y1,
        request.dst.bounds.x2, request.dst.bounds.y2,
        outputRect.x1, outputRect.y1,
        outputRect.x2, outputRect.y2,
        rowFloats(request.dst), static_cast<int>(params.inputTransfer),
        params.debugView == LensDiffDebugView::Final ? 1 : 0,
        params.debugView == LensDiffDebugView::Final ? 1 : 0};
    id<MTLBuffer> outParamsBuffer = makeParamBuffer(device, outParams, error);
    if (outParamsBuffer == nil) {
        return false;
    }

    const auto outputStart = std::chrono::steady_clock::now();
    auto encodeOutputGray = [&](id<MTLBuffer> grayBuffer) -> bool {
        if (grayBuffer == nil) {
            return false;
        }
        if (!resolutionAwareActive) {
            return encode2d(pipelines->packGray,
                            @[grayBuffer, dstBuffer, outParamsBuffer],
                            outputRect.width(),
                            outputRect.height());
        }
        id<MTLBuffer> nativeGray = makeNativeScalarBuffer();
        if (nativeGray == nil) {
            return false;
        }
        id<MTLCommandBuffer> commandBuffer = [queue commandBuffer];
        ++renderCounters.commandBufferCount;
        id<MTLComputeCommandEncoder> encoder = [commandBuffer computeCommandEncoder];
        const bool ok = encodeResampleGrayDispatch(encoder, grayBuffer, nativeGray, width, height, nativeWidth, nativeHeight) &&
                        encode2dDispatch(encoder,
                                         pipelines->packGray,
                                         @[nativeGray, dstBuffer, outParamsBuffer],
                                         outputRect.width(),
                                         outputRect.height());
        [encoder endEncoding];
        return ok && commitAndWaitCounted(&renderCounters, commandBuffer, error);
    };
    auto encodeOutputRgba = [&](id<MTLBuffer> rgbaBuffer) -> bool {
        if (rgbaBuffer == nil) {
            return false;
        }
        if (!resolutionAwareActive) {
            return encode2d(pipelines->packRgb,
                            @[rgbaBuffer, linearSrcNative, dstBuffer, outParamsBuffer],
                            outputRect.width(),
                            outputRect.height());
        }
        id<MTLBuffer> nativeRgba = makeNativeRgbaBuffer();
        if (nativeRgba == nil) {
            return false;
        }
        id<MTLCommandBuffer> commandBuffer = [queue commandBuffer];
        ++renderCounters.commandBufferCount;
        id<MTLComputeCommandEncoder> encoder = [commandBuffer computeCommandEncoder];
        const bool ok = encodeResampleRgbaDispatch(encoder, rgbaBuffer, nativeRgba, width, height, nativeWidth, nativeHeight) &&
                        encode2dDispatch(encoder,
                                         pipelines->packRgb,
                                         @[nativeRgba, linearSrcNative, dstBuffer, outParamsBuffer],
                                         outputRect.width(),
                                         outputRect.height());
        [encoder endEncoding];
        return ok && commitAndWaitCounted(&renderCounters, commandBuffer, error);
    };
    bool outputOk = false;
    switch (params.debugView) {
        case LensDiffDebugView::Selection:
            outputOk = encodeOutputGray(mask);
            break;
        case LensDiffDebugView::Core:
            outputOk = encodeOutputRgba(coreBuffer);
            break;
        case LensDiffDebugView::Structure:
            outputOk = encodeOutputRgba(structureBuffer);
            break;
        case LensDiffDebugView::Effect:
            outputOk = encodeOutputRgba(effectBuffer);
            break;
        case LensDiffDebugView::Scatter:
            outputOk = encodeOutputRgba(scatterPreview);
            break;
        case LensDiffDebugView::CreativeFringe:
            outputOk = encodeOutputRgba(creativeFringePreview);
            break;
        case LensDiffDebugView::Final:
        default:
            outputOk = directCompositeOutput ? true : encodeOutputRgba(finalBuffer);
            break;
    }
    timing.compositeOutputMs += std::chrono::duration_cast<std::chrono::duration<double, std::milli>>(
                                    std::chrono::steady_clock::now() - outputStart)
                                    .count();
    timing.commandBufferCount = renderCounters.commandBufferCount;
    timing.waitCount = renderCounters.waitCount;
    timing.waitMs = renderCounters.waitMs;
    renderSucceeded = outputOk;
    if (outputOk) {
        std::ostringstream outputNote;
        outputNote << "commandBuffers=" << renderCounters.commandBufferCount
                   << " waits=" << renderCounters.waitCount
                   << " waitMs=" << renderCounters.waitMs
                   << " fieldBatchDepth=" << renderCounters.fieldZoneBatchDepth;
        LogLensDiffDiagnosticEvent("metal-output-ready", outputNote.str());
    }
    logTimingBreakdown();
    {
        std::ostringstream returnNote;
        returnNote << "outputOk=" << (outputOk ? "true" : "false")
                   << " commandBuffers=" << renderCounters.commandBufferCount
                   << " waits=" << renderCounters.waitCount
                   << " waitMs=" << renderCounters.waitMs;
        LogLensDiffDiagnosticEvent("metal-render-return-ready", returnNote.str());
    }
    renderScopeResult = outputOk;
    }
    LogLensDiffDiagnosticEvent("metal-render-scope-exit",
                               renderScopeResult ? "outputOk=true" : "outputOk=false");
    return renderScopeResult;
}

void RequestLensDiffMetalCacheTrim() {
    gMetalCacheTrimRequested.store(true, std::memory_order_release);
}

void ShutdownLensDiffMetal() {
    std::fprintf(stderr, "[metal-shutdown] begin\n");
    std::fflush(stderr);
    lensDiffMetalVkFFTShutdown();
    std::fprintf(stderr, "[metal-shutdown] vkfft done\n");
    std::fflush(stderr);
    trimPersistentMetalCaches();
    std::fprintf(stderr, "[metal-shutdown] caches trimmed\n");
    std::fflush(stderr);
    {
        std::lock_guard<std::mutex> lock(gPipelineMutex);
        gPipelinesPtr.reset();
    }
    std::fprintf(stderr, "[metal-shutdown] pipelines released\n");
    std::fflush(stderr);
    {
        std::lock_guard<std::mutex> lock(gWorkQueueMutex);
        gWorkQueue = nil;
        gWorkQueueDevice = nil;
    }
    std::fprintf(stderr, "[metal-shutdown] queue released\n");
    std::fflush(stderr);
}

#else

bool RunLensDiffMetal(const LensDiffRenderRequest&,
                      const LensDiffParams&,
                      LensDiffPsfBankCache&,
                      std::string* error) {
    if (error) {
        *error = "metal-backend-not-available";
    }
    return false;
}

void RequestLensDiffMetalCacheTrim() {}

void ShutdownLensDiffMetal() {}

#endif
