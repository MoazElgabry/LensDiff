#pragma once

#include "../core/LensDiffTypes.h"

#include <string>

// Full OpenCL render backend entry point. Uses the host-provided OpenCL command
// queue and renders into host OpenCL buffers/images without CPU image staging.
bool RunLensDiffOpenCL(const LensDiffRenderRequest& request,
                       const LensDiffParams& params,
                       LensDiffPsfBankCache& cache,
                       std::string* error);

// Requests release of stale process-wide OpenCL caches at the start of the
// next render. Entries still used by an active render are preserved.
void RequestLensDiffOpenCLCacheTrim();
