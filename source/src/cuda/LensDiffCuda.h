#pragma once

#include "../core/LensDiffTypes.h"

#include <string>

bool RunLensDiffCuda(const LensDiffRenderRequest& request,
                     const LensDiffParams& params,
                     LensDiffPsfBankCache& cache,
                     std::string* error);

// Downloads CUDA device-resident PSF bins into the host cache when lazy host
// bins were used. Safe to call on a cache that already has host bins.
bool MaterializeLensDiffCudaPsfBanks(LensDiffPsfBankCache& cache);

// Requests a release of stale process-wide CUDA caches at the start of the
// next render. Active leases and concurrent render generations are preserved,
// so this is safe to call when parameters or presets change.
void RequestLensDiffCudaCacheTrim();
