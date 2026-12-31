#pragma once

#include "../core/LensDiffTypes.h"

#include <string>

bool RunLensDiffMetal(const LensDiffRenderRequest& request,
                      const LensDiffParams& params,
                      LensDiffPsfBankCache& cache,
                      std::string* error);

// Requests release of stale process-wide Metal caches at the start of the
// next render. Buffers still referenced by an active render stay alive.
void RequestLensDiffMetalCacheTrim();

// Releases process-wide Metal caches, pipelines and VkFFT plans while the
// Metal device is still alive. Intended for harness shutdown / reload paths.
void ShutdownLensDiffMetal();
