# LensDiff Build Notes

`LensDiff` uses a standalone single-plugin layout:

- local OFX SDK under `source/ofx-sdk`
- staged bundle under `source/bundle/LensDiff.ofx.bundle`
- Windows helper wrappers `configure_vc.bat` and `build_vc.bat`
- Linux preset-based staging under `source/bundle/LensDiff.ofx.bundle/Contents/Linux-x86-64`

## Windows

From `source`:

```bat
configure_vc.bat
build_vc.bat
```

The wrappers expect a Visual Studio 2026 installation with CMake and Ninja.

## Linux

From `source`:

```bash
cmake --preset linux-ninja-release
cmake --build --preset linux-build-release
```

The staged Linux plugin lands at:

```text
bundle/LensDiff.ofx.bundle/Contents/Linux-x86-64/LensDiff.ofx
```

Linux GPU deployment expects a system NVIDIA driver and CUDA runtime on GPU hosts. The portable bundle does not ship NVIDIA CUDA user-space libraries, and the CPU reference path remains the safe fallback when CUDA is unavailable.

For the Linux custom-aperture import button, the host machine should provide either `zenity` or `kdialog`.

## Presets

`CMakePresets.json` includes:

- `vs2026-x64`
- `linux-ninja-release`
- `linux-ninja-debug`
- `macos-ninja-release`

## macOS Metal Smoke Harness

On macOS, configure with `-DLENSDIFF_BUILD_METAL_HARNESS=ON` to build
`build-<dir>/LensDiffMetalHarness`. Run it directly to exercise the Metal
backend against the CPU reference and report parity stats; pass `physical`,
`split-field`, or `all` (default). The GitHub macOS workflow runs it with
diagnostics enabled and uploads the resulting logs.

Relevant environment variables:

- `LENSDIFF_LOG=1`, `LENSDIFF_TIMING=1`, `LENSDIFF_LOG_FILE=<path>` — backend
  event/timing diagnostics (stderr and append-only log file).
- `MTL_DEBUG_LAYER=1`, `MTL_DEBUG_LAYER_ERROR_MODE=nslog`,
  `MTL_DEBUG_LAYER_WARNING_MODE=nslog` — Metal API validation logs.
- `LENSDIFF_METAL_LIBRARY_PATH=<path>` — optional explicit `LensDiff.metallib`
  override (useful for testing the precompiled shader path from a harness
  binary outside the OFX bundle).
- `LENSDIFF_METAL_SPLIT_FUSED=0`, `LENSDIFF_METAL_VKFFT_R2C=0`,
  `LENSDIFF_METAL_VKFFT_R2C_PER_SLICE=1` — rollback/path-selection toggles for
  A/B diagnostics.

## Current Backend Status

- CPU reference path is active and remains the correctness anchor.
- CUDA is active on supported non-macOS builds and is the intended production GPU path on Linux and Windows.
- Metal is active on macOS builds.
- Linux now has a supported preset-based build path and a portable-bundle CI workflow, but real host validation in Resolve Linux is still the release gate.
