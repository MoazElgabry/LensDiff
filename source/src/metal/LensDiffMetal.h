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
