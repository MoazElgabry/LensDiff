#pragma once

#if defined(__APPLE__)

#include <cstddef>
#include <string>

@protocol MTLCommandBuffer;
@protocol MTLComputeCommandEncoder;
@protocol MTLBuffer;

bool lensDiffMetalVkFFTEncodeRect(id<MTLCommandBuffer> commandBuffer,
                                  id<MTLComputeCommandEncoder> encoder,
                                  id<MTLBuffer> spectrum,
                                  int width,
                                  int height,
                                  int imageCount,
                                  bool inverse,
                                  std::string* error,
                                  int performR2C = 0);

// Executes `sliceCount` independent transforms with one batch=1 plan, selecting
// each slice with VkFFTLaunchParams::bufferOffset. Mirrors the OpenCL per-slice
// path used on large grids where VkFFT's batch>1 plan is slower per slice.
bool lensDiffMetalVkFFTEncodeRectPerSlice(id<MTLCommandBuffer> commandBuffer,
                                          id<MTLComputeCommandEncoder> encoder,
                                          id<MTLBuffer> spectrum,
                                          int width,
                                          int height,
                                          int sliceCount,
                                          std::size_t sliceStrideBytes,
                                          bool inverse,
                                          std::string* error,
                                          int performR2C = 0);

// Releases any VkFFT plan slots acquired while encoding into an uncommitted
// command buffer. Safe to call on buffers that never used VkFFT or have
// already completed.
void lensDiffMetalVkFFTAbandonCommandBuffer(id<MTLCommandBuffer> commandBuffer);

// Drops every cached VkFFT plan whose GPU slot is idle. Called when optical
// geometry changes so old padded sizes stop occupying Metal memory.
void lensDiffMetalVkFFTClearUnusedPlans();

// Releases every cached VkFFT plan. Call only when no GPU work is in flight.
void lensDiffMetalVkFFTShutdown();

#endif
