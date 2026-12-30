# LensDiff Development Plan

## Purpose And Design Goals
- Build `LensDiff` as an OFX diffraction effect whose ground truth is a pupil-derived PSF pipeline rather than heuristic glow logic.
- Keep the system layered: OFX host glue, render-state translation, PSF and spectrum core, and backend execution.
- Treat `Selection` as a policy layer that decides what image energy enters the optical model. It is not part of the optics.
- Preserve a CPU reference path as the first correctness anchor, but do not treat it as a practical shipping render path for this effect; production priority belongs to CUDA and Metal.
- Keep LensDiff aligned to the incoherent diffraction-imaging branch described by Goodman and Rafael de la Fuente: pupil-derived PSF or OTF acting on selected highlight irradiance. Full coherent angular-spectrum propagation remains a separate experimental branch, not part of the main highlight-diffraction product path.
- Keep this document current with every architectural, mathematical, validation, or stage change.

## Current Stage
- Milestone: `v2`
- Status: `in_progress`
- Focus:
  - extend the shared spectral-bank path from the existing 5-bin mode to an explicit 9-bin mode
  - keep CPU, CUDA, and Metal on the same spectral mapping and wavelength-bank contract
  - preserve the existing `Mono`, `Tristimulus`, and `Spectral 5` looks while adding a denser `Spectral 9` option
  - treat custom aperture import as already landed and begin the next `v2` optics work with an opt-in non-flat phase scaffold
  - keep experimental coherent or near-field propagation out of the main product path until the incoherent imaging branch stays production-stable
- Exit Criteria:
  - CPU, CUDA, and Metal all accept the same four spectral modes: `Mono`, `Tristimulus`, `Spectral 5`, and `Spectral 9`
  - `Spectral 9` uses a shared 9-wavelength bank without regressing the existing 3-bin or 5-bin modes
  - Resolve validation confirms CPU/CUDA parity for `Spectral 9` in both debug and final views
  - the denser spectral bank stays luminance-disciplined under `Natural`, `Cyan-Magenta`, and `Warm-Cool`
  - the plugin-local roadmap now carries an opt-in non-flat phase path without regressing flat-phase behavior
- Immediate Next Steps:
  - validate the new `Spectral 9` mode on deterministic synthetic plates and Resolve footage
  - confirm CPU/CUDA parity for the 9-bin path, especially in debug PSF and final composite views
  - verify that `Spectral 5` remains visually stable after widening the shared spectral-bank limit
  - validate the first non-flat phase controls against known defocus, astigmatism, coma, and spherical-aberration expectations
  - decide whether the next `v2` code change should deepen the phase model or return to 9-bin tuning
  - keep Metal parity checks focused and structural until broader macOS testing is available

## Stable Architectural Principles
- The PSF engine is the truth. Creative controls may reshape PSF-derived structure, spectral mapping, and composite policy, but may not bypass the model with extra additive glow terms.
- All composite behavior must remain derivable from this sequence:
  - `selected = mask * src`
  - `retained = corePreserve * selected`
  - `redistributedInput = (1 - corePreserve) * selected`
  - `base = src - coreCompensation * redistributedInput`
  - `effect = convolve(redistributedInput, psfBank)`
  - `out = base + effectGain * effect`
- `Selection` is a policy layer, not part of the optical model.
- `anisotropyEmphasis` preserves exact unit PSF energy after reshaping. It does not preserve the core integral.
- `corePSF` and `structurePSF` define the primary artistic redistribution between isotropic and directional energy.
- Finite PSF support is a numerical boundary, not an optical shape control; resampled kernels may be support-tapered near their maximum radius to prevent square crop artefacts under aggressive settings.
- Raw PSF synthesis may use a larger internal FFT grid than the user-facing pupil raster so the exported kernel bank stays stable under aggressive scales and large support radii.
- Final composite may automatically reduce local subtraction to enforce a minimum selected-core floor; this safety lives in composite policy and does not alter PSF synthesis.
- `spectrumForce=0` must equal exactly `Natural`.
- `spectrumForce=1` must equal exactly the selected style map.
- With `chromaticAffectsLuma=off`, spectral styling may change hue and chroma but must not materially change effect luminance.

## Implementation Roadmap
- `v1A`
  - scaffold the plugin tree from the Chromaspace build skeleton
  - implement CPU pupil synthesis, FFT-derived PSF generation, highlight selection, convolution, and debug views
  - expose policy, optics, spectrum architecture, and composite controls
  - wire ROI expansion, identity handling, and cache seams
- `v1B`
  - add the tristimulus spectral path on the same PSF-bank architecture
  - implement natural, cyan-magenta, and warm-cool spectrum mappings
  - validate luminance-normalized spectral styling and chromatic luma coupling
- `v2`
  - extend the spectral-bank path beyond the existing 5-bin mode and validate the denser bank in-host
  - keep the shipped custom aperture import path and deepen non-flat phase support from the new opt-in scaffold
  - evaluate an explicit experimental coherent-propagation branch only after the main incoherent imaging path is production-stable
  - evaluate near-field or propagation experiments behind explicit opt-in controls

## Current Scope
- New plugin root: `OFX-Workshop/LensDiff`
- Canonical document: `LensDiff/docs/development-plan.md`
- Synthetic validation workflow:
  - `tools/generate_synthetic_sources.py`
  - `tools/synthetic_requirements.txt`
  - `docs/synthetic-sources.md`
  - generated output under `testdata/synthetic`
- Source layout:
  - `source/src/LensDiff.cpp`
  - `source/src/core/*`
  - `source/src/cuda/*`
  - `source/src/metal/*`
- Public groups:
  - `Selection`
  - `Optics`
  - `Phase`
  - `Spectrum`
  - `Composite`
  - `Defaults & Presets`
  - `Support`
  - `Optics` now includes `Circle`, `Polygon`, `Petals`, `Spiral`, `Hexagon`, `Square Grid`, and `Snowflake` as the startup-visible built-ins, with a user-driven injected custom aperture entry backed by a `Custom` import button and hidden file-path storage for imported grayscale or alpha masks with shared `Normalize` and `Invert` controls
  - `Phase` now owns the `Enable Phase` toggle plus nested `Primary`, `Higher Order`, `Field Variation`, `Field Higher Order`, `Chromatic`, and `Finishing` sections so the phase-facing UI reads as one coherent feature instead of being scattered through optics
  - The host UI now follows a stricter contextual-visibility policy: split-only composite controls stay hidden outside `Split`, `Core Compensation` stays hidden outside `Augment`, mono spectrum hides style-only controls, vane thickness stays hidden until vanes exist, and the phase UI keeps legacy duplicate wrappers hidden as compatibility-only params while surfacing the directly effective coefficients first
  - `Diffraction Scale`, `Kernel Radius`, `Creative Fringe`, and `Scatter Radius` now author in percent of the full frame short side, with runtime resolution into pixels done from source bounds so UHD-tuned presets keep their relative look at 1080p, UHD, and larger formats
  - `Defaults & Presets` mirrors the Chromaspace-style single-file preset workflow with a protected `Default`, shipped core presets for `Star Diff`, `Iris`, `Arrow Head`, `Snowflake`, `Fogy`, and `Imperfection`, JSON-backed user presets, and immediate menu refresh after save/update/rename/delete operations
  - `Support` currently exposes a read-only `Version` label so builds can report their packaged LensDiff version directly in-host
- OpenCL source layout:
  - `source/src/opencl/LensDiffOpenCLVkFFT.h` / `.cpp` — pooled VkFFT plan layer (VKFFT_BACKEND=3), structurally aligned to the Metal and CUDA vkFFT wrappers; uses cross-platform `std::mutex`/`std::condition_variable` guard and `clSetEventCallback` for async plan slot release
  - `source/src/opencl/LensDiffOpenCL.h` / `.cpp` — render backend entry point stub; currently returns false so the host falls back to CPU until the full OpenCL compute pipeline is implemented
- Current backend status:
  - CPU reference: active and Windows-build-verified; retained as the debugging and parity anchor rather than a practical production renderer
  - CUDA: active host-CUDA render path built with CUDA kernels plus cuFFT; this is the primary production-performance target on Windows, and it now builds the raw shifted PSF and reference PSF on CUDA before feeding the shared host-side kernel shaping and cache finalization path
  - Metal: host-Metal render path implemented with Metal compute kernels and VkFFT-backed GPU convolution; vkFFT is the unconditional FFT engine — all conditional fallback toggle infrastructure has been removed; structurally aligned to the shared spectral mapping contract and routed through its own explicit PSF-bank construction seam so a future Metal-side raw-PSF build can replace the shared host builder cleanly
  - Linux build/package path: supported through the `linux-ninja-*` CMake presets plus a portable-bundle GitHub Actions workflow that stages `Contents/Linux-x86-64/LensDiff.ofx`, verifies unresolved shared-library deps with `ldd`, and packages a `.tar.gz` artifact without bundling NVIDIA CUDA runtime libraries
  - Linux UI helpers: the custom aperture picker now uses Linux desktop helpers (`zenity` first, then `kdialog`) rather than failing unconditionally outside Windows/macOS
  - Diagnostics: `LENSDIFF_LOG` enables backend and fallback logging, `LENSDIFF_TIMING` adds per-render timing, and either toggle now also appends diagnostics to a plugin-owned log file (`%LOCALAPPDATA%\LensDiff\Logs\LensDiff.log` on Windows, `~/Library/Logs/LensDiff.log` on macOS) with optional override via `LENSDIFF_LOG_FILE`
  - `Pupil Resolution`: now exposed as explicit power-of-two choices through a visible compatibility wrapper while the legacy backing param remains hidden for project safety

## Deferred Features
- Full OpenCL render backend (`RunLensDiffOpenCL`) — the vkFFT plan layer is ready; what remains is the full selection, PSF-bank, convolution, and composite compute pipeline equivalent to `LensDiffMetal.mm` or `LensDiffCuda.cu`
- Metal-side raw PSF synthesis (Metal now uses VkFFT for convolution FFTs; the deferred item is moving the pupil-to-PSF synthesis itself onto GPU rather than building it on the host first)
- Wider GPU ownership of PSF-bank shaping beyond the current CUDA raw-PSF synthesis stage
- 5-9 wavelength multi-bin spectral rendering
- Further tuning of the CIE-informed creative style endpoints
- Broader non-power-of-two FFT support beyond the current explicit power-of-two pupil-resolution choices
- Non-flat phase aberrations
- Experimental coherent propagation modes derived from angular-spectrum or Fresnel screen-distance simulation workflows
- Near-field propagation experiments
- Broader OCIO and transfer-function handling

## Open Questions And Risks
- The diffraction scale parameterization now uses a measured clear-circle first-minimum reference, but it still needs analytic validation against circular-pupil first-zero behavior and practical host-side tuning.
- Preserve-mode exactness is straightforward for a normalized kernel, but the interaction with split core and structure shaping still needs explicit regression tests.
- Resolve GPU host-pointer behavior differs from CPU and tiled hosts and must be treated as a backend integration problem, not as a math-layer concern.
- Metal support on Intel and Apple silicon must avoid APIs that silently narrow platform coverage.
- The current shared spectral mapping is now structurally aligned across backends, but its creative style endpoints still should not be treated as the final color science target for `v1B`.
- The first CUDA pass builds and links cleanly, but still needs host validation for image correctness, parity, and stream-lifetime behavior in Resolve.
- The first Metal pass is intentionally correctness-first and uses direct GPU convolution rather than FFT, so it still needs macOS validation for correctness, render-window behavior, and acceptable performance on both Intel and Apple silicon.
- Metal now consumes the shared spectral mapping matrices structurally, but macOS validation for parity and host integration is still deferred.
- Linux now has explicit build/package support, but Resolve-on-Linux validation still needs to confirm plugin loading, CUDA routing, aperture-dialog behavior, and long-session stability before Linux can be treated as release-ready rather than CI-ready.
- The current shared FFT path only guarantees correct pupil synthesis on power-of-two grids, so the present `Pupil Resolution` control is intentionally quantized internally until the UI or FFT implementation is widened.
- The new automatic selected-core safety floor is intended to prevent visually unacceptable black-hole centers, but it slightly relaxes exact local preserve-mode subtraction and still needs host-side tuning validation on real footage.
- Aggressive settings can expose the finite PSF support boundary, so the shared kernel build now needs validation that its circular support taper suppresses square veils without materially blunting genuine aperture-driven structure.
- The shared PSF bank now oversynthesizes and adaptively crops support for robustness, but those heuristics still need validation to ensure they do not trim legitimate long tails or spikes too aggressively.
- Before moving PSF-bank construction to CUDA, the remaining broad-halo shape behavior under aggressive settings still needs one clean discrimination pass so genuine polygon/obstruction envelopes are not mistaken for numerical artifacts, and vice versa.
- CUDA now synthesizes the raw shifted PSFs for active CUDA renders, but repeated-host validation still needs to confirm that the shared host-side kernel shaping produces the same bank as the CPU-only reference path across ordinary and aggressive settings.
- The diffractsim research set mixes two different problem classes: coherent field propagation and incoherent diffraction-limited imaging. LensDiff must keep those separated so highlight diffraction for photographed footage stays grounded in the incoherent PSF or OTF model instead of drifting into lab-style propagation visualizations.
- The first custom-aperture import pass intentionally treats the loaded image as an amplitude mask in the existing pupil model, which is the right fit for LensDiff, but it still needs UX validation around path failures, aspect-fit expectations, and whether the new inversion and normalization controls are sufficient in practice.
- Runtime mutation of OFX choice-menu options appears to be a host-risk area for Resolve startup stability, so the current design should avoid constructor-time or startup-time choice mutation and limit custom-menu injection to explicit user file-selection events.
- The first expanded built-in set (`Star`, `Spiral`, `Hexagon`, `Square Grid`, `Snowflake`) is analytic and intentionally stays inside the same incoherent pupil pipeline, but it still needs look-validation to confirm the more graphic masks feel useful and not merely decorative under aggressive settings.

## Technical Lessons Learned
### OFX Host
- Symptom: The first Windows build failed in the OFX wrapper even though the CPU diffraction core compiled cleanly.
- Cause: `ChoiceParam` time sampling needs the explicit out-parameter form, and helper descriptors must use the correct OFX descriptor types.
- Rule: Treat the host wrapper as a strict API boundary; verify descriptor types and time-sampled param accessors against the local OFX SDK instead of assuming convenience overloads exist.
- Verification: Updated `LensDiff.cpp` to use the correct descriptor types and explicit `ChoiceParam::getValueAtTime(time, value)` access, after which the Windows build succeeded.

- Symptom: Once an OFX plugin advertises CUDA render support, CPU fallback is no longer a safe universal escape hatch.
- Cause: GPU-enabled hosts may provide device pointers in `getPixelData()` rather than host-readable buffers.
- Rule: When CUDA render is enabled by the host, use the true CUDA path or fail explicitly; only allow CPU fallback when the host has not enabled GPU render for that frame.
- Verification: `LensDiff.cpp` now blocks CPU fallback when Resolve enables CUDA render and routes `Auto` to CUDA on supported Windows builds.

- Symptom: It was too easy to lose track of which backend actually rendered a frame or whether a fallback had occurred.
- Cause: Backend selection and failure reasons were implicit in control flow and not surfaced through any diagnostics path.
- Rule: Keep backend selection, fallback behavior, and optional timing visible at the host-wrapper layer so parity work can be debugged without guessing from the image alone.
- Verification: `LensDiff.cpp` now honors `LENSDIFF_LOG` and `LENSDIFF_TIMING`, logging selected backend, render geometry, debug mode, transfer mode, fallback notes, and render timing through `OFX::Log`.

- Symptom: On macOS Resolve, LensDiff could appear to freeze as soon as the Metal path engaged, while normal LensDiff render logs never appeared.
- Cause: The Metal backend submits many short-lived command buffers and waits synchronously for each one; doing that work on the host-provided Resolve queue risks stalling host-managed scheduling instead of just stalling LensDiff's own work.
- Rule: Keep LensDiff's internal Metal compute work on a plugin-owned command queue for the same `MTLDevice`, and treat the host-provided queue primarily as the device handoff rather than the queue for every blocking internal stage.
- Verification: `LensDiffMetal.mm` now creates and reuses a plugin-owned work queue per Metal device before running PSF-bank, FFT, preserve, field-zone, and output command buffers.

- Symptom: On macOS Resolve, repeated LensDiff renders could make the Resolve process memory climb dramatically, reaching tens or even hundreds of GB during tester sessions.
- Cause: The Apple Objective-C and Objective-C++ sources were not explicitly built with ARC even though the Metal path allocates many owned `newBuffer`, `newLibrary`, pipeline, queue, and related objects per render; the render entry also lacked a local autorelease pool for temporary Objective-C objects such as array literals and strings.
- Rule: Build the Apple `.m` and `.mm` sources with ARC and wrap the Metal render entry in an explicit `@autoreleasepool` so owned Metal objects are reclaimed normally and per-render temporaries are drained promptly even if the host thread does not provide its own pool.
- Verification: `source/CMakeLists.txt` now enables `-fobjc-arc` for Apple Objective-C and Objective-C++ compilation, and `RunLensDiffMetal(...)` in `LensDiffMetal.mm` now executes inside an `@autoreleasepool`.

- Symptom: LensDiff could still feel heavier on macOS than simpler OFX Metal plugins even after queue and memory-lifetime fixes, especially when Resolve requested repeated renders or interactive updates.
- Cause: `LensDiff.cpp` held the plugin's shared PSF/debug cache mutex across the entire render, so all backend execution and GPU waits were serialized behind a cache-protection lock instead of only the cache snapshot/update seams.
- Rule: Treat the shared PSF/debug cache as a short critical section: snapshot it before render, run the backend on a local copy, then publish the updated cache back after a successful render instead of locking the whole render path.
- Verification: `LensDiff.cpp` now copies `cache_` into a render-local `LensDiffPsfBankCache`, runs CUDA/Metal/CPU against that local cache, and only re-enters `cacheMutex_` to publish the updated cache after a successful render.

### FFT And PSF Math
- Symptom: Early diffraction plans drifted toward "just add glow" shortcuts.
- Cause: The composite path was not constrained tightly enough around redistribution.
- Rule: Keep all effect behavior derivable from `selection -> redistribution -> convolution -> composite`; do not add external glow terms.
- Verification: Captured in the stable architectural principles and enforced by the v1A implementation contract.

- Symptom: The first tristimulus pass duplicated spectral mapping logic across CPU, CUDA, and Metal and drifted toward hand-tuned matrices.
- Cause: Spectral styling landed before a shared mapping contract existed.
- Rule: Build spectral mapping once from shared CIE-informed configuration and feed the same matrices into every active backend instead of hard-coding per-backend style math.
- Verification: Added `LensDiffSpectrum.*`, rewired CPU/CUDA to use the shared mapping config, and synced the Metal spectral kernel interface to the same host-provided matrices.

- Symptom: `diffractionScalePx` was meaningful in practice but still depended on a fixed internal bridge factor.
- Cause: The first implementation scaled the PSF with a hard-coded constant instead of measuring the raw circular-reference PSF produced by the current pupil rasterization and FFT path.
- Rule: Calibrate diffraction scale from the measured first minimum of a clear circular reference pupil built through the same PSF pipeline, then apply wavelength scaling on top of that reference.
- Verification: `LensDiffCpuReference.cpp` now measures a clear-circle reference PSF during PSF-bank rebuilds and derives the resampling scale from that measured radius.

- Symptom: Non-power-of-two `Pupil Resolution` values could make the effect disappear or behave erratically, and even-size impulse responses could look slightly off-center.
- Cause: The shared FFT implementation is radix-2 only, while the UI exposed arbitrary integer pupil sizes, and shifted even-size PSF grids were being sampled around a half-pixel center.
- Rule: Quantize the current pupil synthesis path to power-of-two sizes and sample shifted even-size FFT outputs around the integer Nyquist-centered origin; do not expose arbitrary FFT sizes unless the core truly supports them.
- Verification: `LensDiff.cpp` now quantizes `Pupil Resolution` at parameter resolution time, and `LensDiffCpuReference.cpp` reinforces that quantization in the shared core while using an even-size-aware center for raw PSF analysis and resampling.

- Symptom: A hidden power-of-two snap in the UI makes the control feel unpredictable even when the underlying FFT constraint is legitimate.
- Cause: The host-facing optics panel still exposed an integer slider after the core had already been constrained to radix-2 synthesis.
- Rule: Make FFT constraints explicit in the UI once they are known, instead of preserving a fake arbitrary-resolution control that silently maps to a smaller supported set.
- Verification: `LensDiff.cpp` now exposes `Pupil Resolution` as a choice among `64`, `128`, `256`, `512`, and `1024` rather than an arbitrary integer param.

- Symptom: Swapping an OFX param from integer to choice under the same param name can destabilize host project loading.
- Cause: OFX hosts may persist both param identity and param type across plugin upgrades, so a type change under the same name is a compatibility break rather than a harmless UI refactor.
- Rule: Preserve legacy param names and types for project compatibility, then layer new UI behavior on top with new param names or hidden compatibility shims.
- Verification: `LensDiff.cpp` now keeps the original `pupilResolution` int param hidden as the backing value and exposes the user-facing power-of-two UI through the new `pupilResolutionChoice` param.

- Symptom: Some real highlights could develop unnaturally dark or black-looking centers even though the PSF itself remained positive.
- Cause: Preserve-mode composite subtracts redistributed source energy locally before adding the convolved effect back, so extended or clipped highlights can underfill the center when the redistributed effect spreads energy outward.
- Rule: Keep the PSF and redistribution model intact, but enforce an automatic minimum selected-core floor in the final composite so pathological black-hole centers cannot appear in practical usage.
- Verification: CPU, CUDA, and Metal composite paths now clamp the final result against a minimum selected-core fraction derived from the selected source before output encoding.

- Symptom: Large or aggressively amplified highlights could reveal a square-looking outer veil even when the pupil and PSF center structure were otherwise plausible.
- Cause: The shared PSF was being resampled into a finite square support with a hard boundary, so low-energy tails near the kernel limit could leak the square crop into the final convolution.
- Rule: Treat the support boundary as a numerical window, not an optical feature; taper resampled PSFs smoothly to zero near the maximum support radius so extreme settings do not expose a square kernel box.
- Verification: `LensDiffCpuReference.cpp` now applies a circular support taper before kernel normalization, and all active backends inherit the same host-built PSF bank.

- Symptom: Even after support tapering, aggressive settings could still expose boxy diffraction envelopes because the raw PSF synthesis grid and fixed exported support were too tightly coupled to the UI limits.
- Cause: The user-facing pupil raster was also the raw FFT synthesis grid, and kernels always exported at the full requested maximum radius whether or not the tail energy justified that support.
- Rule: Decouple internal raw PSF synthesis from the UI pupil resolution and adaptively crop exported kernel support from the actual kernel energy and residual tail strength, so robustness comes from better support estimation rather than cosmetic clamping.
- Verification: `LensDiffCpuReference.cpp` now zero-pads pupil synthesis onto a larger internal FFT grid and crops each exported kernel to an adaptive support radius before caching.

- Symptom: Built-in analytic iris controls alone cannot cover the range of aperture masks explored in the diffractsim references.
- Cause: Many of the target examples are fundamentally image-defined amplitude masks rather than simple circles or polygons.
- Rule: Bring custom masks into LensDiff as amplitude pupils that feed the same incoherent PSF-bank pipeline, preserving aspect ratio inside the pupil and treating white-plus-alpha as transmissive amplitude.
- Verification: `LensDiffApertureImage.*`, `LensDiff.cpp`, and `LensDiffCpuReference.cpp` now add a `Custom` aperture mode backed by imported image masks on the shared pupil-building path.

- Symptom: Users do not want a permanently visible `Custom` entry, but unrestricted runtime choice mutation can destabilize OFX host startup.
- Cause: The risky part is not dynamic menu mutation in itself, but doing it during startup or instance restoration instead of in direct response to a user edit.
- Rule: Keep the startup aperture menu static and built-in-only, then inject and select the custom aperture entry only after the user explicitly chooses a file through the `Custom` import button and native file picker.
- Rule: Never mutate the aperture choice list in response to ordinary aperture-menu interaction; restrict custom-entry injection to the explicit import-button path to reduce Resolve host-instability risk.
- Verification: `LensDiff.cpp` now mutates `apertureMode` only from `changedParam(customAperturePath)` when the change reason is `eChangeUserEdit`, avoiding constructor-time menu mutation while still removing `Custom` from the default menu.

- Symptom: Imported masks often need external cleanup before they behave as useful pupils, especially when black/white polarity or limited value range does not match the expected transmission convention.
- Cause: The first custom-mask pass assumed the source mask was already authored in the correct polarity and full 0..1 range.
- Rule: Keep imported masks on the same amplitude-pupil path, but add explicit shared `Normalize` and `Invert` controls so common mask-prep corrections happen inside LensDiff rather than outside it.
- Verification: `LensDiff.cpp`, `LensDiffTypes.h`, and `LensDiffCpuReference.cpp` now expose `Custom Normalize` and `Custom Invert`, feed them into the cache key, and apply them before custom-mask resampling.

- Symptom: Relying only on `Circle`, `Polygon`, and imported masks makes it slower to iterate toward some of the reference pupils the user cares about.
- Cause: Several target looks, especially star-like and spiral-iris masks, are common enough to deserve built-in analytic options rather than always requiring image import.
- Rule: Add more built-in pupil modes only when they can be expressed as amplitude masks inside the same shared incoherent pupil builder so all backends inherit them automatically.
- Verification: `LensDiff.cpp` and `LensDiffCpuReference.cpp` now expose and implement analytic `Star`, `Spiral`, `Hexagon`, `Square Grid`, and `Snowflake` aperture modes alongside `Circle`, `Polygon`, and `Custom`.

### CUDA
- Symptom: The CUDA backend needs the same optical truth as the CPU path, not a second divergent PSF implementation.
- Cause: Rebuilding pupil and kernel synthesis separately on the GPU would increase drift and debugging cost.
- Rule: Keep PSF-bank synthesis shared and cached on the host side, then run highlight extraction, convolution, and compositing as true CUDA work on host CUDA buffers.
- Verification: `LensDiffCuda.cu` now reuses the shared PSF bank and performs device-side decode, selection, convolution, energy handling, and final composite.

- Symptom: Shared CPU-side PSF-bank rebuilds became the practical bottleneck once the render path itself moved to CUDA.
- Cause: Raw pupil-to-FFT synthesis still ran entirely on the host even when the active render backend was CUDA.
- Rule: Move the heavy raw pupil-to-shifted-PSF FFT stage onto CUDA first, but keep pupil generation, kernel shaping, and final cache assembly on the shared host path until parity is firmly established.
- Verification: `LensDiffCuda.cu` now builds the raw shifted PSF and clear-circle reference PSF with CUDA plus cuFFT, then finalizes the cached kernel bank through the shared host-side shaping code.

### Metal
- Symptom: Jumping straight from a stub to a Metal FFT path would have created too many moving pieces to validate safely on a non-macOS workstation.
- Cause: Host-Metal buffer handling, render-window addressing, transfer parity, and convolution math all needed to be proven before optimizing the backend architecture.
- Rule: Land Metal in two phases: first a correctness-first GPU path with explicit buffer handling and direct convolution, then replace the hot path with FFT once parity is confirmed on real macOS hosts.
- Verification: `LensDiffMetal.mm` now compiles a dedicated Metal kernel library at runtime and routes selection, convolution, spectral mapping, preserve-mode scaling, and final packing through host Metal buffers.

- Symptom: CUDA gained an explicit raw-PSF construction seam, but Metal was still calling the shared PSF-cache builder directly.
- Cause: The first Metal pass focused on correctness-first direct convolution and never needed its own cache-build gate.
- Rule: Keep Metal on the same PSF-bank construction interface as CUDA even before Metal-side FFT work lands, so backend-specific raw-PSF synthesis can be added later without disturbing render-path behavior.
- Verification: `LensDiffMetal.mm` now routes cache creation through `ensurePsfBankMetal(...)`, which validates the shared cache key and centralizes the future replacement point for Metal-side PSF building.

### Metal VkFFT Stabilization
- Symptom: macOS Resolve memory kept climbing toward hundreds of GB during repeated renders and the Metal path was significantly slower than expected even after the earlier queue and ARC fixes.
- Cause: Seven FFT helper functions each allocated scratch and transpose buffers — up to 512 MB per scalar call and 1.5 GB per RGB-stack call at 4K resolution-aware sizes — on every render, but vkFFT never read those buffers. They existed only to support a custom row/transpose fallback path that is never active when vkFFT is the FFT engine.
- Rule: Do not allocate fallback buffers speculatively when the active code path never needs them. Remove the allocation as soon as the fallback path is removed, rather than leaving it behind a conditional.
- Verification: Scratch and transpose buffer allocations removed unconditionally from all seven FFT helpers; `encodeSquare*` signatures stripped of the unused parameters.

- Symptom: Renders could fail spuriously even after the first render on the same thread completed with `commitAndWait`, appearing as if the vkFFT GPU plan was always busy.
- Cause: `dispatch_semaphore_wait` used `DISPATCH_TIME_NOW` (non-blocking), so if Metal's completion handler fired any fraction of a millisecond after `waitUntilCompleted` returned — which has no documented ordering guarantee — the next call saw the semaphore still at zero and aborted.
- Rule: Use `DISPATCH_TIME_FOREVER` when the prior command buffer is guaranteed to have been committed before the wait; there is no risk of deadlock and no render should fail simply because completion callbacks are sequenced slightly after the synchronous wait returns.
- Verification: Changed `DISPATCH_TIME_NOW` to `DISPATCH_TIME_FOREVER` in `lensDiffMetalVkFFTEncodeSquare`; spurious busy-plan failures eliminated.

- Symptom: vkFFT plan initialization (~100 ms each) was being triggered on almost every render in Resolve even when optics parameters were unchanged.
- Cause: `VkFFTPlanKey` included the `MTLCommandQueue*` pointer, and Resolve may create a fresh command queue for each render request or alternate between queues, causing cache misses on every queue rotation.
- Rule: Key plan caches by stable device identity and geometry parameters only; never include host-provided handle values that the application may rotate independently of the GPU device.
- Verification: Removed `queue` from `VkFFTPlanKey`; plan cache now keys on `(device, size, imageCount)` only.

- Symptom: Two concurrent Metal renders with the same FFT geometry would serialize on the CPU — the second render blocked in `DISPATCH_TIME_FOREVER` until the first GPU pass completed — even though having two separate plan entries would let both renders proceed in parallel.
- Cause: The plan cache stored exactly one entry per `(device, size, imageCount)` key, so the second render always found that entry busy and had to wait instead of getting its own independent plan.
- Rule: Keep a pool of plan entries per key. On acquire, scan for a free entry with a non-blocking try; if all entries are in flight, create a new one. This matches the CUDA plan repository model and ensures concurrent renders never wait on each other's GPU work.
- Verification: `gVkFFTPlans` changed from `unordered_map<key, shared_ptr<Plan>>` to `unordered_map<key, vector<shared_ptr<Plan>>>`; `acquirePlan` performs the non-blocking scan and calls `makePlan` (which runs `initializeVkFFT` outside the mutex) only when the pool is exhausted.

- Symptom: There was a thread-local `gLensDiffMetalVkFFTOverride` and a `LENSDIFF_METAL_DISABLE_VKFFT` env var that could route back to a custom FFT path that no longer existed as a complete implementation.
- Cause: The toggle infrastructure was added when vkFFT was optional, but once the custom row/transpose fallback was removed and vkFFT became the only FFT engine, the toggle became dead code that pointed at a non-existent fallback.
- Rule: Remove feature-flag infrastructure as soon as the only remaining branch it guards no longer has a working implementation; leaving it in place creates a false escape hatch and dead call sites that confuse future readers.
- Verification: Removed `LensDiffMetalVkFFTEnabled`, `LensDiffMetalVkFFTRequested`, `gLensDiffMetalVkFFTOverride`, `LensDiffMetalRuntimeOverrideScope`, and all related env-cache infrastructure from `LensDiffMetal.mm`.

### Performance
- Symptom: PSF synthesis is much more expensive than parameter reads or simple pixel loops.
- Cause: FFT-derived kernels and debug artifacts are resolution-dependent and expensive to rebuild unnecessarily.
- Rule: Cache PSF-bank artifacts by optics and spectrum key; do not treat pupil synthesis as a per-pixel concern.
- Verification: Cache key and cache struct are part of the first implementation pass.

### Validation
- Symptom: Complex optical effects can look plausible while being mathematically wrong.
- Cause: Visual spot checks alone hide normalization, wraparound, and parity errors.
- Rule: Prefer impulse, PSF sum, OTF relation, exposure invariance, and backend parity tests before look tuning.
- Verification: Included in the validation matrix below.

- Symptom: Ad hoc footage is useful for beauty checks, but poor at isolating PSF, threshold, and backend regressions.
- Cause: Real scenes mix too many variables at once and hide simple correctness failures behind production texture.
- Rule: Maintain deterministic synthetic sources for impulse, exposure, spectrum, edge, and odd-dimension checks, and use them before creative look tuning.
- Verification: Added `tools/generate_synthetic_sources.py`, the supporting requirements/doc files, and the `testdata/synthetic` output path.

- Symptom: Purely diagnostic plates are good for correctness, but they are not enough to tune default looks or judge whether creative spectrum endpoints feel cinematic.
- Cause: Endpoint tuning needs controlled but more scene-like light arrangements without giving up determinism.
- Rule: Extend the synthetic suite with beauty-oriented but still deterministic practical-light scenes and directional stress probes before moving to live-action tuning footage.
- Verification: Added advanced generator outputs for annular layouts, vane probes, diagonal glints, and a controlled practical-light beauty scene.

- Symptom: A Linux CMake preset by itself made LensDiff look portable, but it did not prove that the staged OFX bundle, runtime dialog helpers, or shared-library closure were actually ready for host use.
- Cause: Build scaffolding existed before Linux artifact verification, Linux-native file-picker support, and portable-bundle CI were treated as release-facing requirements.
- Rule: Treat Linux readiness as three separate layers: preset-based build, verified staged bundle plus dependency closure, and manual Resolve-on-Linux validation.
- Verification: Added Linux desktop-helper support for the custom aperture picker, documented the Linux build/deployment policy, and introduced a Linux CI workflow that builds, stages, verifies, and packages `LensDiff.ofx.bundle`.

## Math And Research Verification Notes
- Claim: Highlight diffraction for photographed footage should use an incoherent imaging model based on PSF convolution rather than full-scene coherent propagation.
- Source Or Paper: Rafael de la Fuente's Fourier-optics article, informed by Goodman-style Fourier optics references.
- Implementation Consequence: `LensDiff` uses pupil synthesis -> FFT-derived PSF -> highlight-only convolution as the main render path.
- Validation: Architectural review and initial v1A implementation design.
- Confidence: `tested`

- Claim: The diffractsim lens examples and article cover both coherent propagation through lenses and incoherent diffraction-limited imaging, and those should not be collapsed into one render mode.
- Source Or Paper: Rafael de la Fuente's article "Simulating Light Diffraction with Lenses - Visualizing Fourier Optics", local `diffractsim-2.2.3` package, and the `optical_imaging_system_using_convolution__polychromatic_incoherent.py` example.
- Implementation Consequence: LensDiff's mainline feature set should continue following the incoherent imaging path, while screen-distance lens animations, Fourier-plane propagation views, and other coherent field simulations remain explicit future experimental modes rather than silent scope creep in `v1B`.
- Validation: Local diffractsim source review confirmed that the package contains both angular-spectrum propagation workflows and a separate incoherent convolution-based imaging example.
- Confidence: `tested`

- Claim: The OTF is the Fourier transform of the PSF and is linked to the pupil through autocorrelation relations.
- Source Or Paper: Williams and Becklund-style OTF treatment; see also the Hopkins-style relation referenced during planning.
- Implementation Consequence: OTF debug views should be derived from the PSF, not invented separately.
- Validation: OTF debug output is computed from the cached PSF bank in the CPU reference path.
- Confidence: `tested`

- Claim: `anisotropyEmphasis` should preserve exact unit-energy normalization after reshaping.
- Source Or Paper: Internal design requirement derived from preserve-mode stability goals.
- Implementation Consequence: Every reshaped PSF is renormalized to sum exactly to 1 before use.
- Validation: CPU implementation and validation matrix checks.
- Confidence: `assumed`

- Claim: Input transfer handling must decode to linear before selection and convolution, then re-encode the final output to the chosen input transfer.
- Source Or Paper: Internal design requirement, with DaVinci Intermediate decode behavior reused from `common/color/ColorManagement.cpp`.
- Implementation Consequence: `LensDiff` now exposes an `Input Transfer` selector with `Linear` and `DaVinci Intermediate`; CPU and CUDA both process internally in linear light.
- Validation: Windows build verification complete; host-image validation is still pending.
- Confidence: `tested`

- Claim: Creative spectrum styles must be luminance-normalized when `chromaticAffectsLuma=off`.
- Source Or Paper: Internal design requirement from the v1.3 plan.
- Implementation Consequence: Style mapping endpoints are constrained so spectrum-force changes hue and chroma without unintended brightness drift.
- Validation: CPU, CUDA, and Metal now build from the same shared CIE-informed basis structurally, but still need Resolve-side regression tests and possible endpoint tuning.
- Confidence: `tested`

- Claim: `diffractionScalePx` should map to a clear circular reference radius measured from the plugin's own pupil-to-PSF pipeline rather than a fixed implementation constant.
- Source Or Paper: Internal design requirement derived from the v1.3 plan's "clear circular pupil at 550 nm" interpretation.
- Implementation Consequence: PSF-bank rebuilds now measure the first radial minimum of a clear circular reference PSF and use that radius to calibrate resampling for every wavelength bin.
- Validation: Windows build verification complete; host-image validation and analytic comparison against Airy first-zero expectations are still pending.
- Confidence: `tested`

- Claim: The current shared FFT path is only valid on power-of-two pupil grids, and even-size shifted FFT outputs must be sampled about the integer-centered shifted origin rather than a half-pixel midpoint.
- Source Or Paper: Internal implementation constraint of the current radix-2 FFT and standard even-size `fftshift` indexing behavior.
- Implementation Consequence: `Pupil Resolution` is quantized internally to power-of-two values for now, and raw PSF resampling plus radial analysis use an even-size-aware center coordinate.
- Validation: Host testing surfaced disappearing non-power-of-two pupil sizes and slight centering drift; the shared CPU core and host param resolution were updated accordingly.
- Confidence: `tested`

- Claim: A practical highlight-diffraction composite should not be allowed to form visually black core holes, even if local redistribution underfills the center.
- Source Or Paper: Internal safety requirement derived from the v1.3 design goal that composite policy may shape application without replacing the PSF truth.
- Implementation Consequence: Final composite now enforces an automatic minimum selected-core floor after redistribution and convolution but before output encoding.
- Validation: Added the safeguard consistently to CPU, CUDA, and Metal composite paths; host-image tuning validation is still pending.
- Confidence: `tested`

## Validation Matrix
- Validate PSF truth first:
  - delta input reproduces the PSF
  - PSF sums to 1
  - circular pupils show Airy-like behavior
  - annular and vane pupils produce expected structural changes
  - OTF from FFT(PSF) matches the reference relation within tolerance
- Validate energy behavior in both composite modes:
  - `Preserve` must conserve selected highlight energy numerically
  - `Augment` must deviate only by the explicit gain difference
- Validate `anisotropyEmphasis`:
  - total PSF energy remains exactly 1 after reshaping
  - no negative kernel values survive
  - exposure changes do not alter the control except through selection policy
- Validate creative spectrum behavior:
  - `spectrumForce` moves monotonically from `Natural` to the selected style
  - `spectrumForce=0` matches `Natural`
  - `spectrumForce=1` matches the selected style
  - with `chromaticAffectsLuma=off`, effect luminance remains constant within tolerance
- Validate exposure invariance:
  - scale linear source exposure up and down
  - confirm PSF geometry is unchanged
  - verify only threshold policy changes
- Validate backend parity across CPU, CUDA, and Metal on:
  - impulse tests
  - polygon pupils
  - annular pupils
  - odd image sizes
  - non-zero origins
  - cropped render windows
  - animated parameters
  - repeated renders

## Stage Changelog
- 2026-12-29
  - CUDA: field-zone VkFFT R2C renders now keep a 9-zone kernel-stack set resident at 4K by raising the complex scratch budget to 3072 MiB and sharing per-zone temporary work buffers (`render-temp-spectrum-r2c`, `render-plane-stack-r2c`, `render-work-stack-vkfft-r2c`) across zones; prismy at 3840x2160 warm drops from ~87 ms to ~31 ms (~32 fps) with peak GPU memory ~6.2 GiB.
  - Metal and OpenCL: raised the persistent R2C kernel-spectrum budgets to 3072 MiB so a full 9-zone x 5-bin 4K field frame stays cached across frames instead of rebuilding kernel FFTs each frame.
  - Fixed the defocus slider returning to an enlarged shape by forcing kernel-stack rebuilds when the cached scratch entry is freshly allocated (evicted bounded scratch caches no longer leave stale "built" keys behind).
- 2026-05-16
  - Added OpenCL VkFFT wrapper: `LensDiffOpenCLVkFFT.h` / `.cpp` with `VKFFT_BACKEND=3`, a cross-platform pool-based plan cache keyed by `(cl_device_id, cl_context, size, imageCount)`, and async plan-slot release via `clSetEventCallback` mirroring Metal's completion-handler model.
  - Used `std::mutex` + `std::condition_variable` + `bool inUse` (`PlanGuard`) instead of `dispatch_semaphore_t` so the OpenCL layer is portable across macOS, Windows, and Linux.
  - Device and context are derived from `cl_command_queue` via `clGetCommandQueueInfo` so the public interface only requires `commandQueue` + `spectrum` + geometry, matching the Metal calling convention.
  - Added `LensDiffOpenCL.h` / `LensDiffOpenCL.cpp` render backend stub (`RunLensDiffOpenCL` returns false / CPU fallback) as the landing point for a future full OpenCL compute pipeline.
  - Added `LensDiffBackendType::OpenCL` to the backend type enum and `hostEnabledOpenCLRender` / `openCLCommandQueue` fields to `LensDiffRenderRequest`.
  - Wired OpenCL into `LensDiff.cpp`: `backendFromChoice` index 4, `resolveRenderBackend` auto-detection via `args.isEnabledOpenCLRender` + `args.pOpenCLCmdQ`, `backendName` string, `cpuFallbackAllowed` guard, and the render dispatch block guarded by `LENSDIFF_HAS_OPENCL`.
  - Updated `CMakeLists.txt`: `find_package(OpenCL QUIET)`, `LENSDIFF_HAS_OPENCL` flag, source file wiring, `OpenCL_INCLUDE_DIRS` / `OpenCL_LIBRARIES` link, VkFFT include path, and `COMPILE_DEFINITIONS "VKFFT_BACKEND=3"` per-file property matching the CUDA pattern.
  - Replaced the single-plan-per-geometry Metal VkFFT cache with a pool so concurrent renders with the same FFT geometry each get their own plan without serializing behind each other's GPU work.
- 2026-05-15
  - Stabilized the Metal vkFFT path and removed all dead conditional fallback infrastructure now that vkFFT is the unconditional FFT engine on Metal.
  - Changed `dispatch_semaphore_wait` in `lensDiffMetalVkFFTEncodeSquare` from `DISPATCH_TIME_NOW` to `DISPATCH_TIME_FOREVER` to eliminate spurious render failures where the GPU completion handler fired fractionally after `waitUntilCompleted` returned; safe because the prior command buffer is always committed before the next encode begins on the same thread.
  - Removed `std::mutex mutex` from `CachedVkFFTPlan` — the `gpuSemaphore` (count=1) already guarantees only one thread reaches `VkFFTAppend` at a time, making the separate mutex redundant.
  - Removed `queue` from `VkFFTPlanKey` so plan cache misses no longer occur when Resolve rotates `MTLCommandQueue` pointers between frames; the plan is now keyed by `(device, size, imageCount)` only.
  - Eliminated all scratch and transpose buffer allocations from the seven FFT helper functions (`makeScalarSpectrumMetal`, `makeRgbChannelSpectrumMetal`, `makeRgbSpectraStackMetal`, `makeKernelSpectrumMetal`, `convolveSpectrumToPlaneMetal`, `convolveRgbSpectrumStackToImageMetal`, `convolveScalarSpectrumToPlanesStackMetal`) — at 4K resolution-aware mode those buffers consumed up to 512 MB per scalar pass and 1.5 GB for an RGB stack pass on every render but were never read by vkFFT, making them the primary driver of Metal memory exhaustion and allocation latency on macOS.
  - Reduced all four `encodeSquare*` functions to one-liner pass-throughs that call `lensDiffMetalVkFFTEncodeSquare` directly; stripped their signatures of the unused `scratch` and `transpose` buffer parameters.
  - Removed `LensDiffMetalVkFFTEnabled()`, `LensDiffMetalVkFFTRequested()`, `gLensDiffMetalVkFFTOverride`, `LensDiffMetalRuntimeOverrideScope`, `LensDiffMetalEnvFlagCache`, `cachedEnvFlags()`, `parseEnvFlag()`, and the `LENSDIFF_METAL_DISABLE_VKFFT` env-var check — all were part of a fallback toggle that no longer has a backing implementation; removing them prevents future callers from accidentally activating a code path that no longer exists.
  - Cleaned up `RunLensDiffMetal` to remove `executionModeNote` and the `vkfftEffective` field from all diagnostic log lines so the render-mode and return-ready log messages stay accurate without referencing a flag that is no longer meaningful.
  - Replaced the single-plan-per-geometry model in `LensDiffMetalVkFFT.mm` with a pool: `gVkFFTPlans` now maps each `VkFFTPlanKey` to a `vector` of `shared_ptr<CachedVkFFTPlan>`; `acquirePlan` (renamed from `initializePlan`) scans the pool with `DISPATCH_TIME_NOW` and, if every entry is in flight, creates a new entry outside the mutex so concurrent renders with the same FFT geometry each get their own plan without blocking each other; `makePlan` was extracted as a separate function to keep the slow `initializeVkFFT` call out of the pool lock; `acquirePlan` now returns with `gpuSemaphore` already held so `lensDiffMetalVkFFTEncodeSquare` no longer calls `dispatch_semaphore_wait` itself.
  - Removed `encodeTransposeComplexStack` and its backing `transposeComplexStack` pipeline state from `PipelineBundle` — this helper was the only consumer of the old row-transpose-stack convolution path and had no remaining callers after the `encodeSquare*` functions were rerouted to vkFFT; removing it also eliminates the corresponding pipeline-validity nil check and the runtime pipeline creation from `ensurePipelines`.
  - Added function-local statics to `LensDiffLogEnabled()` and `LensDiffTimingEnabled()` in `LensDiffDiagnostics.h` so the env-var reads are cached safely across concurrent render threads without a mutex.
  - Changed `gPipelines` from a raw `PipelineBundle*` to `std::shared_ptr<PipelineBundle> gPipelinesPtr` and updated `ensurePipelines()` to return a `shared_ptr`; callers in `RunLensDiffMetal` hold the shared pointer for the full render scope, preventing use-after-rebuild races when the pipeline is replaced between frames.
- 2026-04-18
  - Moved the old CPU-only phase suite features onto the backend render paths so field variation, scatter, creative fringe, and the extra phase debug views no longer force a full CPU reference render on GPU-capable hosts.
  - Extended the CUDA PSF-bank builder to synthesize 3x3 field-zone caches directly from resolved field-phase params, then blended the per-zone GPU renders with the same bilinear zone weighting used by the CPU reference.
  - Mirrored that field-zone accumulation strategy in Metal and added backend-local post passes for scatter blur and creative fringe so both GPU backends now follow the same user-facing feature contract.
- 2026-04-17
  - Reorganized the host UI so `Phase` is a dedicated top-level group with contextual subgroups for primary terms, higher-order terms, field variation, chromatic controls, and finishing controls rather than a flat optics spillover.
  - Hid inert controls more aggressively across the plugin: `Split`-only composite controls now live under a contextual subgroup, `Core Compensation` now hides outside `Augment`, mono spectrum hides style-only controls, and optics-only details such as vane thickness now hide until their parent feature is active.
  - Kept the legacy phase macro wrappers alive only as hidden compatibility shims so saved presets and older JSON still round-trip, while the public UI now surfaces the directly effective coefficients such as `Astig 0` and `Astig 45` first.
- 2026-04-17
  - Replaced the first-pass raw phase sliders with a single structured Zernike-based phase system, exposed as one advanced control set behind an `Enable Phase` toggle and shared normalized coefficients for defocus, astigmatism, coma, spherical, and trefoil terms.
  - Centralized the non-flat phase basis in a new shared core layer so CPU, CUDA, and Metal all synthesize the same phase-aware pupil contract instead of maintaining backend-local phase math.
  - Added a dedicated `Phase` debug view and carried the cached pupil phase map through all backends so phase validation can happen directly in-host rather than being inferred only from beauty output.
- 2026-04-17
  - Reworked `Spectral 9` so the canonical 9-bin mode now derives its natural and styled color columns from the balanced `Spectral 5` anchor set instead of treating every extra wavelength sample as a full new narrowband hue.
  - Kept the denser 9-bin PSF geometry, but pulled the visible color response closer to the established `Spectral 5` look after Resolve feedback showed the previous dense-bank mapping still leaning too cyan-blue.
  - Fixed a backend parity bug in the CUDA and Metal spectral mappers where only the first 5 spectral planes were being consumed during RGB reconstruction, which made `Spectral 9` disproportionately blue by dropping the warm-side bins on GPU.
- 2026-04-16
  - Tuned `Spectral 9` so the dense-bank natural and styled sums are balanced toward the established `Spectral 5` reference instead of drifting cooler under the wider wavelength set.
- 2026-04-16
  - Promoted the saved `Fuzzy` look into the shipped built-in preset catalog as `Arrow Head`, so it behaves like the existing native presets, including reserved-name protection and duplicate cleanup on load.
- 2026-04-13
  - Added an opt-in non-flat pupil phase scaffold with defocus, astigmatism, coma, and spherical controls carried through presets, cache keys, CPU raw-PSF synthesis, CUDA raw-PSF synthesis, and the Metal path's shared raw-PSF builder.
  - Kept diffraction-scale calibration anchored to a flat clear-circle reference so the first aberration pass changes PSF shape without redefining the scale reference.
- 2026-04-13
  - Started `v2` explicitly by widening the shared spectral-bank capacity from 5 bins to 9 bins and adding a new `Spectral 9` mode on the same CPU/CUDA/Metal contract.
  - Kept the previous 5-bin path as an explicit `Spectral 5` mode so existing looks and saved presets remain behaviorally stable while denser spectral work begins.
- 2026-04-13
  - Promoted the saved `Star Diff` and `Iris` looks into shipped core presets so fresh LensDiff installs expose them by default without relying on user JSON state.
  - Reserved the shipped core preset names against future user save/rename operations, matching the existing protected `Default` behavior.
  - Added startup de-duplication for exact user-preset copies of the shipped core presets and labeled any remaining legacy name collisions as `(... User)` in the preset menu for cleanup clarity.
- 2026-04-03: Added a dedicated 5-bin `Spectral` mode on top of the existing `Mono` and `Tristimulus` paths, extended the shared spectrum matrices to 5-bin mapping, and structurally synced CUDA and Metal to the same multi-bin contract so the next stage can validate look and parity instead of redesigning backend plumbing.
- 2026-04-03: Rebalanced the `Cyan-Magenta` and `Warm-Cool` creative spectrum endpoints again, pulling both styles closer to `Natural` after real-footage feedback showed each still leaning too strongly toward one side at high force and saturation.
- 2026-04-04
  - Added a new `Support` UI group with a read-only `Version` label so in-host builds report the active LensDiff version directly in the plugin controls.
  - Updated the OFX descriptor label and plugin grouping so hosts list the plugin as `LensDiff v0.1.16Beta` under `Moaz Elgabry`, matching the Chromaspace-style menu presentation.
  - Investigated warmth drift in the new 5-bin `Spectral` mode versus `Tristimulus` and confirmed the shared mapping had only been explicitly white-balanced on the 3-bin path.
  - Added a generalized neutral-balance pass for non-3-bin spectral mappings so the 5-bin `Natural` response no longer carries an avoidable warm bias relative to `Tristimulus`.
  - Fixed a Metal parity bug where the host-side composite parameter struct had fallen out of sync with the shader's selected-core safety-floor input, and tightened Metal spectral setup to use the shared resolved spectral bin count.
  - Added a Chromaspace-style LensDiff preset manager with a protected `Default`, JSON-backed user presets, menu-level `Custom` / `Modified` state, and push-button save/update/rename/delete actions that rebuild the preset menu immediately after each mutation.
  - Wired saved defaults into LensDiff's descriptor defaults so `Save Defaults` affects new instances after the next plugin or host restart, including imported custom-aperture state when that mode is the active saved look.
- 2026-04-01
  - Landed the initial `LensDiff` plugin tree under `OFX-Workshop`.
  - Added the canonical `development-plan.md` document and the layered source layout.
  - Established the v1A CPU-first implementation target with explicit CUDA and Metal seams.
  - Deferred real GPU FFT execution, multi-bin spectral rendering, and advanced optical features to later stages.
  - Identified key risks around diffraction scale calibration, preserve-mode validation, and host GPU integration.
- 2026-04-01
  - Built `LensDiff.ofx` successfully on Windows and staged the bundle under `source/bundle/LensDiff.ofx.bundle`.
  - Confirmed the CPU reference path, OFX parameter groups, ROI expansion, identity wiring, and debug-view plumbing compile together.
  - Kept CUDA as a compile-valid stub with CPU fallback rather than advertising incomplete GPU execution as production-ready.
  - Marked the current spectrum mapping as provisional so `v1B` can replace it with CIE-fitted mappings without design drift.
- 2026-04-01
  - Added an `Input Transfer` selector with `Linear` and `DaVinci Intermediate`, decoding internally to linear and re-encoding the final output.
  - Reused `OFX-Workshop/common/color/ColorManagement.cpp` for shared transfer metadata and DaVinci Intermediate decode behavior.
  - Replaced the CUDA stub with a true device render path using CUDA kernels plus cuFFT on host CUDA buffers.
  - Updated host routing so `Auto` selects CUDA when Resolve enables CUDA render, while CPU fallback remains available only for non-GPU host renders.
- 2026-04-02
  - Replaced the Metal stub with a correctness-first host-Metal render path using runtime-compiled Metal compute kernels.
  - Added direct GPU selection, mono and tristimulus convolution, spectral mapping, preserve-mode scaling, static debug views, and final compositing on Metal buffers.
  - Enabled OFX Metal render support on macOS so `Auto` can route to the Metal backend when the host provides a Metal command queue.
  - Deferred Metal FFT optimization until after macOS parity and performance validation.
- 2026-04-02
  - Moved active development into `v1B` by introducing `LensDiffSpectrum.*` as a shared spectral-mapping layer.
  - Replaced the provisional CPU and CUDA spectral matrices with a CIE-informed basis derived from the plugin's active wavelength bins.
  - Kept the creative style endpoints monotonic while balancing equal-energy tristimulus bins back toward a neutral natural response.
  - Deferred Metal spectral-sync validation with the rest of the macOS testing backlog.
- 2026-04-02
  - Synced the Metal backend to the shared `LensDiffSpectrum` matrix contract so CPU, CUDA, and Metal now share the same spectral mapping architecture.
  - Replaced the old fixed diffraction-scale bridge with a measured clear-circle reference radius derived from the PSF-bank build itself.
  - Kept Metal host validation deferred while still aligning its shader inputs and host-side parameters with the active `v1B` contracts.
  - Left further creative style tuning and real-host parity checks as the next `v1B` work items.
- 2026-04-02
  - Added host-wrapper diagnostics for backend selection, fallback reporting, and optional per-render timing via `LENSDIFF_LOG` and `LENSDIFF_TIMING`.
  - Kept the diagnostics logic in the OFX host layer so backend execution and core math remain unchanged.
  - Confirmed the Windows build still succeeds after the diagnostics pass.
  - Pointed the next `v1B` step toward creative style tuning and CPU/CUDA validation using the new logs.
- 2026-04-02
  - Added a Python-based synthetic-source generator for deterministic float32 TIFF validation plates.
  - Documented the workflow and pinned the lightweight `numpy` and `tifffile` dependencies for reproducible source generation.
  - Defined a starter suite covering impulse, edge, grid, exposure, spectrum, slit, and odd-dimension checks.
  - Shifted the validation workflow toward generated plates before footage-based creative tuning.
- 2026-04-02
  - Extended the synthetic generator with advanced annular, vane, diagonal-glint, and practical-light beauty plates.
  - Kept the new plates deterministic so they can serve both correctness checks and early creative endpoint tuning.
  - Updated the synthetic-source docs to describe the expanded suite.
  - Strengthened the validation path so look tuning can stay controlled before relying on live-action footage.
- 2026-04-02
  - Quantized `Pupil Resolution` internally to the nearest power of two in the host layer and reinforced the same rule in the shared PSF core.
  - Fixed raw PSF centering assumptions for even-size shifted FFT grids so impulse responses and scale calibration stop drifting around a half-pixel midpoint.
  - Captured the current limitation explicitly: for now the control is quantized internally, and the planned cleanup is to expose discrete power-of-two UI choices or broaden FFT support beyond power-of-two grids.
- 2026-04-02
  - Added an automatic selected-core safety floor to the final composite so pathological black-hole centers cannot form even when local redistribution underfills the source highlight center.
  - Kept the safeguard in composite policy rather than PSF synthesis so the optical model stays unchanged.
  - Synced the new safety rule across CPU, CUDA, and Metal paths and recorded the resulting preserve-mode tradeoff explicitly in the plan.
- 2026-04-02
  - Added a circular support taper to the shared resampled PSF kernel so finite kernel boundaries stop leaking square crop artifacts into extreme highlight blooms.
  - Kept the taper in the shared PSF-bank build, which means CPU, CUDA, and Metal all inherit the same robustness fix automatically.
  - Recorded the numerical-support rationale explicitly so this remains a documented stability rule rather than an unexplained look tweak.
- 2026-04-02
  - Decoupled internal raw PSF synthesis from the UI pupil raster by zero-padding onto a larger internal FFT grid.
  - Added adaptive kernel-support cropping based on captured energy and residual tail strength so exported PSFs stop carrying oversized low-energy box support by default.
  - Kept the change inside the shared PSF-bank build so CPU, CUDA, and Metal all continue to consume the same kernels and diagnostics stay comparable.
- 2026-04-02
  - Reaffirmed that the CPU backend is a correctness and parity anchor, not a practical shipping renderer for LensDiff's target workloads.
  - Prioritized one more aggressive-setting correctness pass on shared PSF/support behavior ahead of GPU PSF-bank construction.
  - Recorded CUDA-side PSF-bank construction as the next performance optimization after that validation gate, while keeping CPU synthesis as the oracle path.
- 2026-04-02
  - Reviewed the local diffractsim package and Rafael de la Fuente's Fourier-optics article against LensDiff's current architecture.
  - Confirmed that LensDiff already tracks the incoherent imaging methodology from that research, while many diffractsim showcase examples belong to a separate coherent propagation problem class.
  - Recorded explicit scope guidance so future work can pursue coherent propagation as an opt-in experimental branch without derailing the main highlight-diffraction roadmap.
- 2026-04-02
  - Moved the raw pupil-to-shifted-PSF synthesis stage onto CUDA for active CUDA renders while preserving the shared host-side kernel shaping and cache finalization path.
  - Kept CPU synthesis as the oracle and fallback path so the numerical truth of the PSF bank still lives in one shared shaping contract.
  - Set the next validation target to CPU/CUDA parity for the rebuilt PSF bank and real-host profiling of repeated optics changes.
- 2026-04-02
  - Added an explicit Metal-side PSF-bank construction gate so Metal now follows the same cache-build seam as CUDA.
  - Kept the current Metal implementation on the shared host-side PSF builder while reserving that new gate as the clean replacement point for a future Metal raw-PSF path.
  - Updated the plan to treat real Metal FFT and Metal-side raw PSF synthesis as a later validated optimization stage rather than hidden behavior.
- 2026-04-02
  - Started the first custom-aperture feature by adding a `Custom` optics mode plus a file-path parameter for imported masks.
  - Added platform image loading on the shared pupil path so imported grayscale or alpha masks become amplitude pupils inside the existing PSF-bank architecture.
  - Kept the scope disciplined: imported masks still feed the incoherent pupil -> PSF -> convolution pipeline rather than introducing a separate coherent-propagation mode.
- 2026-04-02
  - Extended the built-in analytic aperture set with `Star` and `Spiral` modes inspired by the reference masks under discussion.
  - Kept both new modes inside the shared pupil builder so CPU, CUDA, and Metal all inherit the same pupil-driven PSF behavior automatically.
  - Left honeycomb, gratings, and other more specialized mask families to either `Custom` import or a later built-in expansion pass.
- 2026-04-02
  - Extended the built-in analytic aperture set again with `Hexagon`, `Square Grid`, and `Snowflake` modes to cover more of the referenced pupil-mask family without requiring image import.
  - Kept the new masks on the same shared analytic pupil path so all active backends inherit them automatically and cache behavior remains unchanged.
  - Left more specialized families such as honeycomb arrays and other repeated lattices as either `Custom` import or a later dedicated built-in pass.
- 2026-04-02
  - Reworked the custom-aperture UX around a dedicated `Custom` import button, hidden file-path storage, and a user-driven dynamic menu entry instead of a permanently visible `Custom` item.
  - Restricted the dynamic menu injection to explicit user file-selection events so Resolve startup no longer depends on constructor-time or restoration-time choice mutation.
  - Kept auto-selection of the newly loaded custom aperture while leaving the default startup menu free of custom entries.
- 2026-04-02
  - Added shared `Custom Normalize` and `Custom Invert` controls so imported aperture masks can be corrected inside LensDiff without external preprocessing.
  - Wired those controls into the shared custom pupil builder and PSF-cache key so CPU, CUDA, and Metal continue to consume the same resolved custom aperture.
  - Kept the new controls disabled until a custom aperture file is actually loaded so the optics UI stays focused for non-custom users.
- 2026-04-03
  - Softened the creative spectral endpoint maps again and made them explicitly relative to `Natural` so `Cyan-Magenta` and `Warm-Cool` stay stylized without pulling the whole diffraction field too hard toward one endpoint.
  - Kept the luminance-normalized and monotonic blend behavior unchanged so the endpoint tuning remains grounded in the same spectrum architecture.
  - Renamed the former `Star` pupil label to `Petals` in the public optics UI to better match the actual analytic shape.
- 2026-04-03
  - Added an explicit `Custom Status` optics field so imported aperture masks report load success and image dimensions instead of failing silently.
  - Kept the status field hidden unless a loaded custom aperture is actively selected, matching the contextual behavior of the normalize and invert controls.
  - Left render-time custom-aperture behavior unchanged so this stage improves diagnostics without perturbing backend parity.
- 2026-04-02
  - Replaced the old arbitrary `Pupil Resolution` integer control with an explicit power-of-two choice so the optics UI now matches the actual FFT constraints.
  - Removed the last hidden host-side pupil-resolution quantization from the user-facing control path while keeping the same shared radix-2 synthesis contract underneath.
  - Narrowed the deferred work from "make the UI honest" to the deeper future option of adding true non-power-of-two FFT support.
- 2026-04-02
  - Adjusted the new `Pupil Resolution` UI to restore OFX project compatibility after recognizing that retyping the existing param name from int to choice was host-risky.
  - Kept the original `pupilResolution` int param as a hidden compatibility backing field and introduced `pupilResolutionChoice` as the visible power-of-two selector.
  - Preserved the same explicit FFT-size UI while avoiding a likely Resolve crash path on older saved LensDiff instances.
- 2026-04-18
  - Added shared custom-aperture image decode caching keyed by file path and last-write timestamp so repeated optics edits stop reloading the same mask from disk across CPU, CUDA, and Metal paths.
  - Added cached static-debug image reuse plus stage-level `LENSDIFF_TIMING` logging for custom aperture loads, PSF-bank global rebuilds, field-zone rebuilds, and static debug generation.
  - Reused a shared cached reference clear-circle raw PSF across backends, moved CUDA cropped-kernel taper and normalization onto the device, and reduced Metal PSF-bank command-buffer waits by batching dependent compute passes into fewer synchronized submissions.
- 2026-04-20
  - Changed the macOS Metal backend to submit LensDiff's internal command buffers through a plugin-owned `MTLCommandQueue` on the host-provided device instead of Resolve's queue directly.
  - Targeted the first-render Resolve freeze reported by the mac tester, where the plugin could hang before the normal LensDiff host-wrapper logs were emitted.
  - Kept the existing shared-buffer/device contract unchanged so the backend still uses the host-provided Metal buffers while avoiding host-queue contention during blocking internal stages.
  - Batched the early Metal decode, working-scale resample, and prepare passes into a single command buffer so ordinary renders stop paying separate submit-and-wait costs for each of those dependent stages.
  - Enabled ARC for the Apple Objective-C and Objective-C++ sources and wrapped `RunLensDiffMetal(...)` in an explicit `@autoreleasepool` after a mac tester reported Resolve memory ballooning into triple-digit GB during repeated LensDiff renders.
  - Compared LensDiff's macOS structure against Chromaspace and matched the key host-responsiveness pattern there by shrinking LensDiff's shared cache lock to a snapshot/publish seam instead of holding it across the entire render path.
  - Reworked Metal PSF-bank finalize so each wavelength now uses two synchronized GPU batches with on-device normalization, while support-radius estimation still reads back only the ring summaries needed to preserve the existing visual contract.
  - Added reusable PSF-build scratch buffers plus stacked field-zone convolution helpers, new stack-preserving Metal kernels, and canonical 3x3 zone batching so non-legacy Metal field renders can avoid per-zone waits without changing zone weighting or split-mode combine order.
  - Fixed the split-mode Metal render paths so the effect output always builds the required core and structure intermediates even when those auxiliary outputs are not separately requested by the host.
- 2026-04-21
  - Reworked the CUDA PSF-bank path so the shifted raw PSF stays device-resident through finalize, the per-wavelength base/mean/shaped/structure kernels are normalized on device, and only the final cropped cache kernels are read back to host memory.
  - Added reusable CUDA PSF scratch state plus per-render cuFFT plan, source-spectrum, and kernel-spectrum caches so ordinary CUDA renders stop recreating plans and spectra for the same buffers and kernels inside one frame.
  - Added new non-legacy stacked CUDA field paths for canonical 3x3 field renders: non-split spectral now reuses one driver spectrum and maps RGB once after weighted plane accumulation, while mono and split/core/structure modes now keep zone-local ordering through stacked kernels before the final weighted accumulation.
  - Batched the 3x3 CUDA field-zone cache rebuild so the nine zone raw PSFs share one batched cuFFT execution before each zone finalizes through the same cached kernel/shaping contract.
  - Removed the preserve-mode host scalar readback from the normal CUDA render path by switching energy scaling to device-side reductions and device-side scale application.
  - Added `LENSDIFF_CUDA_LEGACY_PIPELINE=1` plus CUDA timing notes for PSF finalize, support-radius readback, crop-normalize, source FFT, kernel FFT, field-zone stack build, stack convolution, and weighted accumulation so parity checks can flip back to the older path without code edits.
  - Routed both the host-wrapper `LENSDIFF_LOG` output and the shared `LENSDIFF_TIMING` stage logs into a plugin-owned append-only diagnostics file so testers can send one stable log artifact without needing terminal capture; added `LENSDIFF_LOG_FILE` as an optional path override.
  - Added reusable CUDA scratch buffers for stacked field-zone temp spectra, plane stacks, weighted spectral planes, and RGB stack intermediates so the canonical 3x3 field path stops reallocating the same large temporaries across full/core/structure passes inside one render.
  - Removed the mono field-path hotspot where the same RGB source spectra were copied nine times into a 27-slice stack; the CUDA path now caches one RGB triplet spectrum stack and broadcasts it across the zone stack before the existing stacked convolution.
  - Added a process-local persistent CUDA kernel-spectrum cache keyed by device, FFT size, kernel size, and kernel-value hash so repeated identical renders can reuse previously built kernel FFTs across frames instead of missing five spectra every render.
  - Extended CUDA timing output with the previously missing hot-path stages: total convolution, scatter, creative fringe, native-resolution resample, composite/output packing, and final packed-output copy.
- Added an adaptive CUDA field-phase execution guard so oversized canonical 3x3 stacked field renders no longer try to materialize giant `(zone x bin)` FFT stacks at 4K-class sizes; large non-split spectral field renders now switch to a microbatched plane-accumulation path that preserves the same weighting and final spectral map without the runaway stack memory cost.
- Oversized stacked mono/split field renders now avoid the giant stacked path too and drop back to the older per-zone cached execution path instead of trying to allocate field stacks that exceed the configured working-set budget.
- Fixed a Resolve playback correctness bug in the CUDA field-phase compositor: the 3x3 zone weights now normalize against a stable full-frame bounds rect from the OFX host request plus absolute tile origins, instead of the current tile size alone, so changing playback ROIs no longer makes field looks drift frame to frame.
- Reworked the CUDA field investigation layer so `LENSDIFF_CUDA_FIELD_VALIDATE=1` can render the active fast field branch and the legacy per-zone branch inside the same request, then log per-output hashes and max-absolute-error diagnostics for `effect`, `core`, and `structure`.
- Added `LENSDIFF_CUDA_FIELD_WEIGHT_SPACE=working|frame` for CUDA field diagnostics, but restored stable frame-bounds weighting as the default because working-image normalization makes field looks depend on the host's current ROI/tile shape during playback; `working` is kept only as an explicit parity/debug override.
- The newer stacked CUDA field branches are now dev-only behind `LENSDIFF_CUDA_FIELD_STACKED=1`. Playback logs showed host-size-dependent branch switching (`legacy` at full frame, `stacked-spectral` on smaller requests) and the stacked spectral path was still far from legacy parity on those smaller requests, which can make field colors appear to change frame to frame during playback even on one backend.
- The batched CUDA 3x3 field-zone cache builder is now also dev-only behind `LENSDIFF_CUDA_BATCHED_FIELD_CACHE=1`; the default path goes back to the older per-zone field-cache build from the stable tree so field correctness no longer depends on the newer batched cache-finalize path.
- The process-wide persistent CUDA kernel-spectrum cache is now dev-only behind `LENSDIFF_CUDA_PERSISTENT_KERNEL_CACHE=1`. The previous default shared FFT spectra across overlapping renders without any explicit cross-stream completion handoff, which made it too risky as a default in Resolve playback even when the per-render local cache was still present.
- Restored the default CUDA legacy field compositor to the old tree's width/height-only weighting kernel instead of the newer frame/tile-origin-aware accumulator. That newer accumulator was still being used inside the supposed legacy branch, so the active field path had not actually matched the older stable implementation yet.
- The persistent per-device cuFFT plan/workspace repository is now also dev-only behind `LENSDIFF_CUDA_PERSISTENT_PLANS=1`. The older stable tree created standalone plans per render; keeping shared plan handles and shared work areas alive across playback renders was too risky as a default while chasing a frame-to-frame field flicker bug.
- Restored the default CUDA field renderer more literally to the old stable tree by adding a dedicated per-zone `renderFromBins` path that uses fresh cuFFT plans and no render-local FFT/spectrum caches for field-zone execution. Earlier rollbacks still left field mode running through the newer cached renderer, so this change removes that remaining modernization from the default field path.
- Re-enabled the safer part of the CUDA optimizations by default only for non-field renders: ordinary global-path renders now use the persistent cuFFT plan repository and the persistent kernel-spectrum cache again, while field-phase renders stay on the conservative stable path. The persistent kernel cache now records a CUDA event on build and waits on that event before reuse, so cross-stream non-field reuse no longer depends on implicit completion timing.
- Added the missing completion fence for shared cuFFT plans too: cached plan handles/workspaces now record a CUDA event when a lease is released and later renders wait on that event before reuse. Without that fence, split-mode playback could reuse a plan/workspace while the prior stream was still finishing async FFT work, which matches the kind of subtle size/softness flicker seen in the split look.
- Split-mode playback logs did not show Resolve alternating smaller buffers: `renderWindow`, `srcBounds`, `dstBounds`, and `frameBounds` stayed full-size while the split flicker persisted. The default global split renderer is now routed through the same conservative old-style `renderFromBins` path used for field stability, while the faster optimized global renderer remains active for the normal physical non-field path.
- Replaced the render-local CUDA FFT cache with a persistent per-device cuFFT plan repository that uses caller-owned work areas via `cufftCreate` / `cufftSetAutoAllocation(0)` / `cufftMakePlanMany` / `cufftSetWorkArea`, so repeated field playback can reuse large batched plans without recreating their temporary work buffers every frame.
- Extended CUDA timing/log output with `frameBounds`, field/PSF key hashes, selected field branch, scratch-estimate bytes, peak cuFFT work-area bytes, and field-validation error stats so the next playback captures can distinguish correctness drift from workspace churn and branch-selection changes.
- Replaced the oversized non-split spectral field fallback with a bounded tiled CUDA path that builds tile-local source FFTs, reuses chunk-local field kernel stacks keyed by tile FFT size plus zone range, and accumulates weighted spectral planes tile-by-tile before one final spectral map; this keeps the existing 3x3 weighting/math contract while removing the default dependency on full-frame `zone x bin` FFT stacks for large field renders.
- The first tiled spectral CUDA field rollout proved both too slow and visibly wrong in validation (`effectMaxAbs ~0.47` versus legacy), so the branch is now kept behind the dev-only `LENSDIFF_CUDA_FIELD_TILED=1` toggle instead of being used by default.
- Guarded the shared OFX-side PSF/field cache publish path with a render-generation check so an older overlapping playback render can no longer finish late and overwrite a newer cache snapshot, which was a plausible source of frame-to-frame field look drift even when the params themselves were static.
- 2026-04-18
  - Moved CUDA pupil-amplitude and phase-wave raster generation onto the device so the raw-PSF build no longer uploads host-built optical intermediates before the cuFFT stage.
  - Reworked Metal optical prep so pupil and phase rasters are built on GPU too, added a direct Metal row-column FFT path for power-of-two raw-PSF grids, and added a GPU Bluestein path for non-power-of-two raw-PSF grids before the existing GPU shaping/composite stages.
  - Replaced the hot Metal image-convolution path with FFT-driven convolution built on the same GPU complex-buffer primitives, keeping the existing PSF/kernel contract and output-domain crop so the look stays aligned while large-kernel renders stop paying direct spatial-convolution cost.
  - Batched the hot Metal RGB and spectral FFT work more aggressively, added a per-render Metal kernel-spectrum cache keyed by kernel identity plus padded FFT size, and cut repeated command-buffer waits out of the most expensive repeated source-spectrum setup paths without changing the kernel math contract.
  - Added per-render Metal source-spectrum caches keyed by source buffer and padded FFT size, moved preserve-mode energy reduction and scaling fully onto the GPU, and grouped field-zone/native-resample dispatches into fewer command-buffer commits to improve node-interaction responsiveness without changing the evaluated look.
  - Switched Metal startup to prefer a bundled precompiled `.metallib` generated at build time from the existing shader source block, while keeping runtime source compilation as a fallback if the resource is missing.
  - Added Metal render-stage timing breakdowns for PSF-bank preparation, source FFTs, kernel FFT/cache activity, convolution, field-zone processing, and composite/output so performance work on Apple silicon can be guided by actual footage timings instead of guesswork.
  - Kept the internal raw-PSF sizing rule unchanged so the visual appearance of the evaluated presets does not drift under a hidden power-of-two snap, while still targeting full GPU ownership of raw-PSF synthesis on both CUDA and Metal.

- Reverted the host-side cache snapshot/publish concurrency experiment and restored the older per-instance render lock behavior from the stable tree, because same-instance overlapping renders remained a plausible source of playback drift and the snapshot path also added avoidable cache-copy cost on non-field renders.
- Disabled OFX tile support for the plugin descriptor and source/output clips. The FFT diffraction path is not tile-safe because the result depends on neighboring pixels and stable frame geometry; tester logs showed Resolve alternating full-frame renders with tiny 184x92 requests, which can make brightness appear to drift and can amplify Metal allocation churn during playback.
- Vendored `VkFFT` under `source/external/VkFFT` and wired the Apple build to compile a new `LensDiffMetalVkFFT.mm` wrapper with `VKFFT_BACKEND=5`, `metal-cpp`, and `QuartzCore` linked explicitly.
- Replaced LensDiff's low-level power-of-two square Metal FFT helpers with a cached VkFFT-backed path keyed by `(device, queue, size, batchCount)`, while keeping the older custom row/transpose FFT as the automatic fallback if VkFFT init or append fails.
- Kept the migration intentionally narrow: higher-level Metal spectrum building, convolution, PSF shaping, and composite logic still use the same LensDiff contracts, so the first VkFFT landing changes the FFT engine without reordering the plugin's image math.
- Added `LENSDIFF_METAL_DISABLE_VKFFT=1` as the immediate escape hatch for mac testing, so the tester can flip back to the pre-VkFFT custom FFT engine without rolling back the rest of the Metal backend changes.
- Aligned Metal FFT normalization with CUDA: Metal VkFFT now uses the same unnormalized C2C inverse contract as CUDA VkFFT/cuFFT, the custom Metal fallback no longer normalizes inside the inverse FFT helper, and real-plane extraction applies the single `1 / paddedArea` convolution scale shared by both GPU backends.
- Registered `source/external/VkFFT` as a real git submodule and updated the macOS Actions checkout step to fetch submodules recursively, so VkFFT is present by default in CI instead of existing only in local developer clones.
- Added a CUDA dual-FFT seam so LensDiff can request `VkFFT` by default while still forcing `cuFFT` through `LENSDIFF_CUDA_FFT_BACKEND=cufft`, with strict-mode fallback diagnostics via `LENSDIFF_CUDA_VKFFT_STRICT=1`.
- Kept the first CUDA VkFFT migration intentionally `C2C`-only to match LensDiff's existing complex-buffer pipeline and reduce parity risk; `R2C/C2R` remains a deliberate second-phase performance investigation once VkFFT stability/parity is proven, because it may unlock worthwhile memory-traffic and throughput gains but is too invasive for the first landing.
- Kept the `Enable Phase` master toggle hidden in Simple mode with the rest of the phase controls; phase remains available in Full mode where the full phase control tree is visible.
- The first real-world CUDA VkFFT field tests showed the risky part is not the ordinary non-field global path but the PSF-bank and conservative field/split paths, which were still trying to use standalone VkFFT plans. Those sensitive paths now explicitly prefer `cuFFT` again by policy while the ordinary non-field render path keeps the default requested `VkFFT` engine.
- Reworked the CUDA FFT selection into subsystem-aware policy resolution for `GlobalRender`, `PsfBank`, and `FieldRender`, with new development toggles for global policy and per-subsystem backend overrides so VkFFT-first and legacy cuFFT-oriented execution remain directly comparable in one build.
- Partitioned VkFFT plan reuse by subsystem instead of sharing one generic repository, separated non-field and field spectrum/kernel cache namespaces by backend, and moved PSF raw-FFT scratch/state into the reusable PSF build context so the VkFFT path stops behaving like a one-off cuFFT-era bolt-on in PSF-heavy and field-heavy code.
- Redesigned the conservative stable renderer path to use cached spectra and persistent subsystem-selected FFT plans instead of direct one-off plan/spectrum construction, so split/field-sensitive execution can exercise VkFFT with the same conservative math/order while still preserving a clean policy fallback to the legacy cuFFT-oriented behavior.
- The first post-redesign split/field playback check showed that making the conservative path cache/policy-aware reintroduced the exact kind of color drift and shape flicker those modes are most sensitive to. Split mode and the legacy field renderer are now routed back through a direct cuFFT-style stable path with one-off spectra/plans, while the broader VkFFT-first redesign remains in place for the ordinary global path and the shared subsystem policy infrastructure.
- Refined that rollback into a VkFFT-compatible design: split mode and the legacy field renderer still avoid the risky cached-spectrum path, but their direct stable execution now resolves the FFT backend through the subsystem policy and can use persistent VkFFT apps underneath when requested. The intended long-term rule is now "direct conservative math path, backend-selectable FFT engine" rather than "conservative path means cuFFT only."


- 2026-12-30
  - Decoupled optics-edit latency from cold-start work: parallelized the CPU reference Bluestein 2D FFT and cached its chirp/kernel plans (bit-exact first-minimum radii, ~536 ms -> ~54 ms per reference PSF), bounded the reference raw-PSF cache, and skipped pupil/phase display readbacks unless a debug view needs them.
  - CUDA PSF finalize: fused three-buffer normalization, skipped identity crop copies, replaced contended global ring atomics with shared-memory block histograms, used pinned host readback staging, and trimmed core/structure kernel generation/readback for Physical renders (cache guards reject trimmed bins in CPU/Metal/OpenCL; parity maxAbs <= 9.5e-7).
  - CUDA field path: fixed the sampled-content fingerprint kernel (all blocks raced to write 0, so the driver-spectrum cache never hit; now a full-frame atomicXor hash with thread mixing), reused one driver FFT per frame instead of nine, built the VkFFT R2C kernel stack with one batched forward FFT, kept kernel-stack scratch slots stable across edits, fused map+zone accumulate with early-out outside the bilinear tent, and fixed R2C plan cache eviction/accounting (placeholder released after init; small plans no longer evicted by large ones). 4K Prismy harness steady frame: 31-36 ms -> 25.3 ms.
  - Mirrored the R2C placeholder sizing/release change to the OpenCL and Metal VkFFT wrappers; OpenCL 4K Prismy cold render dropped 28.9 s -> 4.35 s from the shared CPU FFT optimization with identical parity stats.
  - Resolve validation: installed bundle SHA256 CD54806CC8DAC272E800D1CA190E8ECF9ED3407F028F90E8097DE98FD250730C; 4K Prismy renders in Resolve at ~26-38 fps plugin-side (depending on concurrent encoder work), and a 16-bit TIFF frame rendered with the new build is bit-for-bit identical to the previous build's frame.

  - Follow-up implementation: CUDA now synthesizes the circular reference raw PSF on GPU and runs the host first-minimum estimator on the result (A/B parity maxAbs=9.5e-7); kernel-stack rebuilds pack all slice kernels into one H2D copy; VkFFT plans are cached to `%LOCALAPPDATA%\LensDiff\VkFFTCache` using `saveApplicationToString`/`loadApplicationFromString` (fresh-process field plan init ~300 ms -> ~15 ms, PSF plan ~150+ ms -> ~3 ms); OpenCL/Metal CPU PSF finalize now parallelizes bins; Metal source fingerprints use a full-frame GPU hash kernel with CPU fallback (fixes stride-127 blind spot and double hashing). Remaining macOS-validation and OpenCL-GPU-PSF items remain tracked.

  - Remaining-plan implementation (same date):
    - CUDA PSF finalize now batches the global bank and all nine field zones into one grid-z pipeline per stage (resample, GPU normalization, shared-ring histograms, reshape/structure, support stats), reads ring stats through one pinned copy + sync, computes all effective radii, then crops/normalizes/readbacks in chunked batched batches into final bin vectors. Legacy path remains behind `LENSDIFF_CUDA_LEGACY_PSF_FINALIZE=1`. A/B parity vs legacy: `maxAbs=4.8e-7`, `meanAbs=1.5e-9`; `psf-trim-check` `maxAbs=4.8e-7`; `ref-psf-check` `maxAbs=9.5e-7`. 4K Prismy optics sweep typical edits dropped from ~185-252 ms to ~125-127 ms (radius back ~150-190 ms; first radius geometry ~190 ms vs ~244-838 ms), warm1 dropped ~482 ms -> ~165 ms; steady render unchanged at ~25.6 ms (~39 fps).
    - Added an experimental batched raw-PSF stack builder (`LENSDIFF_CUDA_BATCHED_RAW_PSF=1`), but its VkFFT batched Bluestein C2C path measured slower than ten batch=1 transforms (~101 ms vs ~64 ms per field edit), so it stays disabled by default.
    - OpenCL now synthesizes raw PSFs on GPU: cached host pupil raster, phase-wave embed kernel, batched VkFFT C2C forward FFT across banks/bins, GPU multi-sample resample to base kernels, non-blocking slice readback into final vectors, parallel CPU base normalization, and shared CPU finalize parallelized across all banks/bins at once, with trimmed Physical core/structure bins (`LENSDIFF_OPENCL_CPU_PSF=1` restores the CPU path). 4K Prismy field PSF build dropped ~2.6 s -> ~182 ms cold (~135 ms on later edits with reference/pupil caches); cold render ~2993 ms -> ~500 ms (including program/plan init), warm ~40 ms (~24-25 fps). GPU-vs-CPU PSF render parity: `maxAbs=3.8e-6`, `meanAbs=5.0e-8`, render stats unchanged (`meanAbsDiff=0.0100248 maxAbsDiff=7.90458`).
    - OpenCL field/global R2C kernel stacks are now built with one batched forward R2C VkFFT over a contiguous stack: zero once, scatter all slice kernels from one packed upload, then one forward transform per edit instead of N batch=1 FFTs + N blocking `clFinish` + N slice copies (`LENSDIFF_OPENCL_PER_BIN_KERNEL_FFT=1` restores per-bin). Batched vs per-bin render output is bit-identical (`maxAbs=0` in Prismy/Imperfection/Fogy checks); OpenCL edit latency improved ~300 ms -> ~230 ms.
    - OpenCL VkFFT wrapper now caches compiled plan binaries to `%LOCALAPPDATA%\LensDiff\VkFFTCache` (same disk-cache toggle as CUDA, keyed by device/version/dims/batch/R2C, corrupt entries fall back to fresh compile, LRU-bounded to 64 files).
    - Core reference first-minimum radius is cached per `(pupilSize, rawPsfSize)` (shared by CPU/Metal/OpenCL), and CPU PSF finalize exposes a trimmed full-bin path plus display-readiness checks so GPU-built caches without pupil/phase display vectors rebuild when debug views need them.
    - Metal: ring histogram kernels now scan each ring's annulus intervals instead of the full kernel per ring (O(area) total instead of O(radius x area), preserving row-major sum order); wavelength finalize is batched into two command buffers/waits (all ring stats then all crops) instead of two waits per wavelength; raw PSF stays in its shared Metal buffer and is consumed directly by finalize (no host round-trip; its normalization cancels in the base-kernel normalize); Physical renders trim core/structure bins with trim-aware cache guards. Metal source still requires macOS compilation and golden validation.
    - Final Windows plugin rebuilt and installed at `C:\Program Files\Common Files\OFX\Plugins\LensDiff.ofx.bundle\Contents\Win64\LensDiff.ofx`, SHA256 `0E48A5E1DC6E6B4DF5F2144CB30CE98B07023D714F1B291642BB3CCE49A8E46F` (CUDA + OpenCL verified with harnesses; Metal uncompiled on Windows).
    - Follow-up completion (same date):
      - OpenCL GPU PSF finalize is now implemented: cached ring CSR lists per kernel size, GPU slice normalization reductions, GPU radial mean expansion / anisotropic reshape / positive-residual structure, GPU support ring energy/peak stats, cached effective-radius decisions, and batched GPU crop + support-boundary taper. Final crop normalization stays on the host in parallel row-major order so it matches the shared CPU `normalizeKernel` contract (`maxAbs=9.5e-7` vs CPU after moving final normalization off the GPU; GPU-normalized crop-only was `maxAbs=4.8e-5`). Non-uniform radius batches fall back to the shared CPU finalize with GPU-normalized base kernels; `LENSDIFF_OPENCL_CPU_PSF=1` and `LENSDIFF_OPENCL_CPU_FINALIZE=1` remain A/B escape hatches. Validation on 3840x2160 Prismy: GPU-vs-CPU finalize render `maxAbs=9.5367e-7`, `meanAbs=3.27e-9`; GPU-vs-CPU PSF render parity `maxAbs=3.81e-6`, `meanAbs=5.07e-8` (unchanged stats `meanAbsDiff=0.0100248 maxAbsDiff=7.90458`); Fogy finalize `maxAbs=9.5e-7`; Imperfection 1080p finalize `maxAbs=2.77e-6`; batched-vs-per-bin kernel stack remains `maxAbs=0`. 4K Prismy OpenCL optics edits measured ~203-213 ms (from ~230 ms), warm ~43.5 ms (~23 fps) in the standalone harness.
      - CUDA device-resident / lazy-host PSF bins are implemented: batched finalize writes cropped/tapered/normalized full (and core/structure when needed) kernels into shared device allocations, computes a parallel device content fingerprint, and stores `LensDiffKernel::backendResident` state instead of allocating/readback-copying host vectors. VkFFT R2C kernel-stack builds scatter directly from those device buffers, eliminating the 94 MB H2D upload on 4K field edits. `LENSDIFF_CUDA_LAZY_HOST_BINS=0` restores eager host bins; `MaterializeLensDiffCudaPsfBanks()` downloads deferred bins for debug/harness consumers. Host-bin-only debug views (PSF/OTF/Field PSF/Chromatic Split) force a non-deferred rebuild; CPU/OpenCL/Metal cache guards reject deferred caches. Validation: `lazy-bins-check` `maxAbs=9.5367e-7` and materialized kernel `maxAbs=4.07e-10`; `psf-finalize-check`, `psf-trim-check`, `ref-psf-check`, and `zone-accum-check` all `maxAbs=4.77e-7`; `prismy-stats` unchanged. 4K Prismy batched finalize stage2 dropped ~8.1 ms -> ~3.5 ms; optics-sweep edits dropped to ~96-112 ms (from ~125-165 ms; radius geometry changes ~112-164 ms vs ~161-203 ms); steady render remains ~25.6-26.2 ms (~38-39 fps).
      - CUDA VkFFT convolution fusion was implemented and measured: `LensDiffCudaVkFFT` now supports fused R2C convolution plans (`performConvolution`, `numberKernels` spectrum stacks, dynamic input/output/kernel launch buffers, disk-cache key includes convolution kernel count). Parity vs separate multiply+inverse: 4K Prismy `maxAbs=9.5367e-7`; 1080p Prismy fused 5.62 ms vs 6.48 ms base (~13% faster), but at 4K fused steady was 69.7 ms vs 25.7 ms base (VkFFT convolution disables four-step reordering and uses a slower schedule at this size) and first 4K convolution-plan compile took ~40 s. It is therefore kept opt-in behind `LENSDIFF_CUDA_VKFFT_FUSED_CONV=1` (default off) as an experiment/possible smaller-resolution path.
      - Live Resolve validation: rebuilt Windows plugin installed at `C:\Program Files\Common Files\OFX\Plugins\LensDiff.ofx.bundle\Contents\Win64\LensDiff.ofx`, SHA256 `3DFC590E6071E48F133BE83153D708187166E4D6D603D9983CD007129F00A8DB`. Restarted DaVinci Resolve 21.1, loaded project `LensDiff Prismy Bench` / timeline `Prismy4K`, rendered RGB 16-bit TIFF frame 86400 at the golden geometry (`maxKernelRadiusPx=16.6667`; the project currently stores 17.7778 and was restored after the temp edit). Comparison against prior golden `resolve_bench_out_new2/prismy_new2_00086400.tif`: max difference 1 LSB on 0.019% of pixels, identical elsewhere; a second render of the same frame also differed from the first by at most 1 LSB on 0.017% of pixels, confirming the residual is existing atomic-reduction rounding noise rather than a look change. Resolve single-frame TIFF render job completed successfully.
      - Metal remains uncompiled/unvalidated on macOS: the ring/annulus kernels, batched wavelength finalize, trimmed bins, and source fingerprint changes still need a macOS build plus golden frame validation on Apple hardware before being considered verified.
      - Second performance audit (post-exhaustiveness question):
        - Found and fixed a large hidden CPU hotspot: the adaptive-support estimator called `std::getenv("LENSDIFF_DEBUG_SUPPORT")` on every ring iteration (50 entries x 362 rings = ~18k environment lookups per batched PSF rebuild on Windows), costing ~25 ms per CUDA optics edit. Hoisted the env check to a static bool (also in the legacy CUDA/CPU estimators). 4K Prismy edit-profile dropped ~79 ms -> ~55 ms; optics-sweep defocus/diffscale edits dropped ~89-99 ms -> ~64-68 ms; warm1 dropped ~131 ms -> ~108 ms; steady render unchanged at ~25.3-25.8 ms med (~39 fps).
        - Cached the CUDA GPU-reference first-zero radius per `(pupilSize, rawPsfSize)` so the CPU reference estimator over the 1540^2 host raw PSF runs only once per geometry pair (~2 ms saved per edit; frees the radius even when the host raw-PSF cache is populated). The CPU-reference env path now uses the shared `GetLensDiffReferenceFirstZeroRadiusCached`.
        - Switched the lazy PSF fingerprint readback from pageable `std::vector<uint64_t>` to a persistent pinned host buffer, removing the implicit pageable-D2H stall (~2 ms) from the edit path; CUDA finalize GPU kernels are now ~3 ms total on a warm edit.
        - Restricted `mapSpectralR2CStackAccumulateKernel` launches to each zone's active bilinear-support rectangle (halves/quadrants), preserving the exact pixel arithmetic and zone update order. Modest benefit (~0.1 ms on warm 4K) but exact output parity retained.
        - Parity regression after these changes: `psf-finalize-check` maxAbs=4.77e-7; `psf-trim-check` maxAbs=4.77e-7; `ref-psf-check` maxAbs=4.77e-7; `lazy-bins-check` render maxAbs=9.5e-7 and materialized-kernel maxAbs=1.46e-10; `prismy-stats` and Fogy/Imperfection stats unchanged.
        - Probed but not adopted: VkFFT `useLUT=0` showed ~2-3% faster frames in one A/B run but was inconsistent on re-runs and changed FFT rounding by up to 9.5e-7 maxAbs vs 4.8e-7 repeat noise; `registerBoost`, `aimThreads`, `coalescedMemory` tuning did not improve defaults (`coalescedMemory=64` ~29 ms vs ~25.9 ms); VkFFT convolution fusion remained ~82 ms vs ~25 ms at 4K unprofiled and stays opt-in.
        - Remaining unharvested leads identified: (1) overlap the memory-bound multiply kernel (~6.7 ms/frame, ~800 GB/s) with the VkFFT inverse (~15.2 ms/frame) via two streams and double-buffered work stacks (potential 3-5 ms warm win; requires careful Resolve fallback-stream completion handling); (2) batch field zones into groups of 3 or all 45 slices to reduce VkFFT launches and driver re-reads (VkFFT batch=45 measured ~7% faster per slice in probe, at +0.5-2.1 GiB VRAM); (3) reuse center field zone/global bank and key per-zone kernel stacks on kernel hashes rather than psf/field hashes for partial-field edits; (4) geometry-changing radius/pupil edits remain slower (~111-133 ms radius vs ~64-68 ms same-geometry) from new padded-dimension scratch/plan and allocation churn; size-classed pool/retention could help; (5) finalize ring/support reductions and scalar reductions ~1-2 ms more; (6) OpenCL steady 4K remains ~43.5 ms (~23 fps) and needs its own GPU/profile pass; (7) Metal still needs macOS validation.
      - Final Resolve re-validation after the second audit: plugin rebuilt/installed SHA256 `5F9D4191EFEB8D2110637DE5B4AC7E0E6475C909CE312EA8A78D35AFEF360C31`; 16-bit RGB TIFF frame 86400 at golden geometry matched prior golden with max 1 LSB on 0.022% of pixels (identical elsewhere).
      - Third performance pass (foreground planning + implementation):
        - Planned and benchmarked the two previously suggested steady-state leads before adopting either. (a) Two-stream overlap of the multiply kernel with the VkFFT inverse using double-buffered work stacks was implemented and measured: at 1080p it saved ~0.9 ms, but at 4K it gave no speedup (median ~22.9 vs ~22.9 ms with per-slice FFT; inverse/ multiply share the same HBM/occupancy bottleneck), so the extra cross-stream machinery was removed rather than kept as a protected path. (b) Grouping field zones into a single 45-slice VkFFT batch was measured slower per slice than per-zone batch plans, so it was not adopted.
        - Key discovery: VkFFT `numberBatches > 1` plans are significantly slower per slice than batch=1 plans on large 2D R2C grids. Direct VkFFT probes (4608x2916): batch=1 ~0.27 ms/slice (boosted ~0.18 ms/slice) vs batch=5 ~0.36-0.39 ms/slice vs batch=45 ~0.41-0.42 ms/slice; outputs were bit-identical. CUDA now uses a batch=1 R2C plan with direct per-slice pointers when `paddedWidth * paddedHeight >= 4,000,000` (1440p+; smaller 1080p frames keep the batched plan, where batching wins via occupancy). This applies to driver/kernel-stack R2C forwards, field-zone inverses and mono RGB R2C, and is overridable with `LENSDIFF_CUDA_VKFFT_R2C_PER_SLICE=0|1`.
        - CUDA 4K Prismy steady render dropped from ~25.3-25.8 ms to **~22.4-22.7 ms (~44 fps)** (`prismy-bench` min 22.36-22.37, med 22.61-22.73); 1440p Prismy ~9.2 ms (from ~10.3), 1800p ~16.2 ms (from ~18.3), 1080p unchanged at ~4.7 ms. 4K Fogy ~11.5 ms, 4K Imperfection ~8.9 ms (from ~9.6 ms). 4K Prismy `edit-profile` dropped ~55 ms -> ~49 ms; optics-sweep defocus/diffscale edits ~59-65 ms (from ~64-68 ms), warm1 ~102 ms; geometry/radius edits still ~85-130 ms depending on padded-size/plan activity.
        - CUDA VkFFT R2C kernel-stack cache keys now identify contents by sampled kernel-value signatures (plus dims/slice count/kinds) rather than PSF/field hashes, so per-zone stacks whose kernels did not change (e.g. center zone on field-only edits) can be reused. All parity checks passed: `psf-finalize-check` maxAbs=9.54e-7; `psf-trim-check` 4.77e-7; `ref-psf-check` 9.54e-7; `lazy-bins-check` render 9.54e-7 and materialized-kernel 1.31e-10; `zone-accum-check` 4.77e-7; `per-slice-check` 9.54e-7; `per-slice-mono-check` 9.54e-7; zero pixels >1e-3 in all; `prismy-stats` unchanged (meanAbsDiff=0.0100753, maxAbsDiff=7.90456).
        - OpenCL received the matching per-slice path: new `lensDiffOpenCLVkFFTEncodeRectPerSlice` uses a batch=1 plan with `specifyOffsetsAtLaunch=1` and slice `bufferOffset`, with one plan acquisition and one completion callback per stack; `LENSDIFF_OPENCL_VKFFT_R2C_PER_SLICE` defaults to the same 4M-padded-point heuristic. Applied to field batched inverse, kernel-stack R2C builds, mono RGB, and single-zone spectral R2C. OpenCL 4K Prismy steady dropped from ~41-45 ms to ~38-40 ms (~25-26 fps; profile: multiply+sync ~7.25 ms, inverse ~18-20 ms including ~0.9 ms enqueue, map ~2.3 ms), 4K Fogy ~25-26 ms (from ~28-29 ms). Parity vs batched path is bit-identical (`maxAbs=0`, nonzero=0/33,177,600) at 4K/1080p Prismy and 4K Fogy. New batch=1 OpenCL plan cache entries use the `|offset-launch=1` disk-cache key.
        - Metal received the matching per-slice wrapper (`lensDiffMetalVkFFTEncodeRectPerSlice`, batch=1 plan with `specifyOffsetsAtLaunch=1` and slice offset) and the same 4M-padded-point threshold wrapper in `LensDiffMetal.mm`; it remains uncompiled/unvalidated on Windows and needs a macOS build plus golden-frame parity before being considered verified.
        - Final Resolve validation with this build: plugin rebuilt/installed SHA256 `AD8FA3F0400FCFBD615F0021293F8113BC54820BB67ED0B92FC78F5655DC8132`; 16-bit RGB TIFF frame 86400 at golden geometry vs prior golden: max 1 LSB on 0.0196% of pixels, identical elsewhere (within the 0.017-0.022% repeat-run rounding noise). No commits/pushes.
        - Remaining leads: geometry-changing radius/pupil edit allocation/plan churn; PSF finalize ring/support reduction micro-optimizations (~1-2 ms); OpenCL map/other overhead beyond the FFT; Metal macOS compilation/validation; no further steady-state CUDA win found from overlap or zone batching.
      - Split-mode slowdown check and fix (follow-up question):
        - Measured 4K Prismy Physical vs Split with `split-bench`/`split-repeat`. Initial default: Physical steady ~22.5-23.2 ms (~43-44 fps); Split steady ~270-314 ms (~3.2-3.7 fps, ~12x slower); `coreGain`/`structureGain`/`coreShoulder`/`structureShoulder` edits ~273-316 ms each. First Physical->Split switch ~245-259 ms includes the one-time PSF rebuild that generates Core/Structure kernels (Physical trims those bins).
        - Root cause traced to CUDA complex-scratch caching, not split math itself: Split convolves Core+Structure per zone (10 slices vs 5, 90 slices total), so 9 zone kernel stacks need ~4.5 GiB while default `kComplexScratchBudgetBytes` was 3 GiB. Stacks were evicted/rebuilt every frame, and evicted 256 MiB Physical stacks filled the 2 GiB `CudaBufferPool`, causing repeated synchronous `cudaFree`/`cudaMalloc` churn for the 33 MiB per-zone planes (Split frames showed 300-550 ms host time inside the field-zone loop). At 1080p Split was ~16 ms vs ~4.8 ms Physical (~3.4x) because its stacks fit the old budget.
        - Raised CUDA default complex-scratch cap to 7168 MiB so both Physical and Split zone stacks fit (~6.8 GiB combined). 4K Split steady dropped to **~66-72 ms med (~14-15 fps)**, split-parameter edits to **~66-77 ms** (with occasional ~88-123 ms spikes), first split switch to ~152 ms (PSF rebuild + first frame), and Physical steady stayed ~22.8-23.2 ms. Split repeat-frame difference `maxAbs=9.5e-7`, no pixels >1e-3.
        - Remaining structural cost: Split is still ~3x Physical at 4K because it performs two convolutions and currently skips the fused map+accumulate path (per zone: 10 extract planes, 2 full-frame maps, combine, optional shoulder passes, 3 accumulates). A fused Split map+shoulder+combine+accumulate kernel is the next optimization if Split needs >20 fps; not implemented in this pass. Also hit an oddity where `CudaBufferPool` exact-size caching can retain evicted large stack blocks when geometry changes; separate follow-up.
        - Rebuilt/installed Windows plugin SHA256 `38041EAFB6E0AAEBB64F794914B89844723F891109BFB14CD0E9B110476C75B9`; Resolve 16-bit RGB TIFF frame 86400 at golden geometry still matches prior golden within max 1 LSB on 0.0466% of pixels (identical elsewhere). No commits/pushes.
      - Fused Split map/shoulder/combine/accumulate + memory-management follow-up:
        - Implemented CUDA `mapSpectralR2CSplitAccumulateKernel`: reads Core bins (first `binCount` slices) and Structure bins (next `binCount` slices) straight from the padded R2C work stack, computes both spectral RGB maps with the same `mulSpectralMatrixDevice` math (factored into `mapSpectralBinsToRgbDevice`), applies per-effect shoulders, combines with gains, applies the zone bilinear weight and accumulates directly into the final effect/core/structure planes. Eliminates the old split per-zone path of 10 extractClamp planes, two full-frame maps, shoulder kernels, combine kernel, and three full-frame weighted accumulate kernels (plus the ~630 MiB of per-zone temporary/final scratch planes at 4K).
        - Rollback-ready toggle: `LENSDIFF_CUDA_SPLIT_FUSED` defaults enabled; `=0` restores the exact previous split implementation. The fused path is also bypassed for validation mode, Mono, cuFFT, non-canonical grids, legacy zone accum/pipeline, and any backend mismatch; partial fused failure clears outputs and falls back to the legacy loop.
        - Parity: `split-fused-check` 4K defaults maxAbs=9.54e-7 / meanAbs=7.2e-10, gains+shoulders maxAbs=4.77e-7 / meanAbs=1.45e-9; 1080p defaults maxAbs=9.54e-7, gains+shoulders 4.77e-7; zero pixels >1e-3. Constrained-budget parity (2048/1024 MiB) tested at <=4.77e-7.
        - Performance (4K Prismy): Split steady dropped further from ~67-72 ms to **~47-49 ms med (~20-21 fps)** (vs ~22.9-23.4 ms Physical); Split parameter edits now ~46-52 ms (first coreGain edit occasionally ~52 ms); `shoulders=0.5` steady ~48-50 ms; first Physical->Split switch ~166 ms (PSF rebuild + first frame); physical steady unchanged ~22.9 ms. 1080p Split fused ~11.6-12.0 ms vs old ~16.4-17.4 ms.
        - Memory management: lowered default CUDA complex-scratch budget from 7168 MiB to **5120 MiB** (fits one mode's stacks, not both), added `LENSDIFF_CUDA_COMPLEX_SCRATCH_MB` to tune the complex budget independently, and auto-cap the default budget to 1/3 of device VRAM (minimum 256 MiB) when no budget env is set. `renderFieldZonesLegacy` now computes a per-zone stack-slot count from the complex budget and reuses slots in a ring (zones still evaluated sequentially in stream order); this makes the budget a real peak-memory cap. `CudaBufferPool` stops caching blocks >128 MiB so evicted 256-513 MiB kernel stacks cannot fill the 2 GiB exact-size pool and trigger cudaFree/cudaMalloc stalls for ~33 MiB planes. Fused split also removes per-zone spectral/zone plane allocations (~630 MiB at 4K).
        - Constrained-memory profile at 4K: `LENSDIFF_CUDA_COMPLEX_SCRATCH_MB=2048` uses 3 split slots (~1.5 GiB stack memory) and renders Split at ~80-88 ms (parity <=4.77e-7); `=1024` uses 1 slot (~0.5 GiB stack memory) and renders ~84-91 ms; physical at 2048 uses 7 slots and ~28-30 ms. Default release (5120 MiB, 9 slots at 4K) is fastest at ~47-49 ms. Auto 1/3-VRAM cap gives 24GB cards the full 5120 MiB, while smaller cards reduce the ring automatically.
        - OpenCL and Metal split paths were not given the fused Split kernel in this pass; they remain on their existing split implementations (Metal still uncompiled/unvalidated on Windows).
        - Rebuilt/installed Windows plugin SHA256 `F7E576EA50EC8DACB839698A2A9537547F09B3AB24B87C492D882167DEC82321`; Resolve 16-bit RGB TIFF frame 86400 at golden geometry vs prior golden: max 1 LSB on 0.0256% of pixels, identical elsewhere; live Resolve Split-mode frame 86400 (`lookMode=1`) rendered Complete with the fused path, then project restored to `lookMode=0` and radius 17.7778. No commits/pushes.
      - Fused Split ported to OpenCL and Metal:
        - OpenCL `lensDiffMapSpectralR2CSplitAccumulate` kernel merges Core+Structure R2C slices in the padded work stack, both spectral RGB maps, both shoulders, gain combine and zone-weighted accumulation directly into the final effect/core/structure RGBA buffers. `LENSDIFF_OPENCL_SPLIT_FUSED=0` restores the old per-zone split path. The fused field path builds per-zone combined `2*binCount` kernel stacks in the bounded scratch LRU and reuses one work stack per geometry; it skips `zoneCore`/`zoneStructure` temporary RGBA buffers and guards selection against scratch budgets too small for one zone's stack+work working set. OpenCL source was split into an 8th CLC part to stay under compiler string-literal limits.
        - OpenCL parity: 4K Prismy split fused-vs-old `maxAbs=0` (`meanAbs=0`, nonzero=0/33,177,600) for defaults and gains+shoulders; 1080p also `maxAbs=0` for both pairs; physical `per-slice-parity` remains `maxAbs=0`. 4K Prismy Split steady median ~85 ms fused vs ~98 ms old (min ~65 ms vs ~93 ms) with noisy laptop timings; 1080p ~15-16 ms fused vs ~16-17 ms old. Rollback path and per-slice R2C stack parity verified.
        - Metal `lensDiffMapSpectralR2CSplitAccumulateKernel` + `convolveScalarSpectrumVkFFTR2CSplitAccumulateMetal` + pipeline registration mirror the same fused logic; Metal field split selects it only for `LENSDIFF_METAL_VKFFT_R2C` spectral split with valid Core/Structure kernels and bypasses per-zone zoneEffect/zoneCore/zoneStructure temporary RGBA buffers. Per-zone combined stack/work buffers are allocated for one zone and released after its command buffer completes, avoiding a persistent 4.6 GiB stack set; rollback via `LENSDIFF_METAL_SPLIT_FUSED=0`. Metal remains uncompiled/unvalidated on Windows and requires a macOS build plus golden-frame parity before being considered verified.
        - Rebuilt/installed Windows plugin (OpenCL changes included; CUDA unchanged from previous validation) SHA256 `FE3B6CBC1B652ACA155F1BDB1AADB6333F4468FE4916101D1705464C4D38F55C`. No commits/pushes.
      - Memory-management and stability evaluation (follow-up audit):
        - Audited all three backend retention policies. CUDA: complex scratch default 5120 MiB with automatic 1/3-VRAM cap (minimum 256 MiB) unless `LENSDIFF_CUDA_COMPLEX_SCRATCH_MB`/`LENSDIFF_CUDA_SCRATCH_CACHE_MB` overrides it, float pool 1536 MiB, field-stack budget 4096 MiB (`LENSDIFF_CUDA_FIELD_STACK_BUDGET_MB`), persistent field-kernel stack cache 3 GiB, persistent kernel spectra 2 GiB, R2C kernel spectra 1536 MiB, driver-spectrum maps capped at 16 entries before clear, `CudaBufferPool` skips caching blocks >128 MiB, and the per-zone stack-slot ring enforces the complex budget peak. OpenCL: scratch LRU default 6144 MiB (`LENSDIFF_OPENCL_SCRATCH_CACHE_MB`), persistent kernel spectra 3 GiB, main-buffer cache capped at 2 queue sets. Metal static: C2C kernel spectra 2 GiB, R2C kernel spectra 3 GiB LRU, source spectra capped by `clear()` above 8 entries, per-zone fused Split stack/work buffers owned by the zone call and released after its command buffer, ARC enabled; still uncompiled/unvalidated on Windows.
        - CUDA stability stress (`stability-stress`, 3840x2160 Prismy): 30-frame loops held GPU memory flat (Physical 5026.8 MiB used, Split 8630.8 MiB used); 15 look edits stayed flat; 12 fused/rollback toggle cycles plateaued at +608 MiB by cycle 4; 24 unique optics edits plateaued at +728 MiB by edit 8; complex budget 2048 MiB dropped usage to 6016.8 MiB and restoring 5120 MiB returned to 9100.8 MiB. All repeat comparisons stayed at `maxAbs <= 9.54e-7` with zero pixels >1e-3; edited-parameter repeat was bit-identical (`maxAbs=0`). `compute-sanitizer --tool memcheck --error-exitcode 1` passed with 0 errors on `split-fused-check` and `prismy-bench` at 640x360.
        - OpenCL audit fixes: (1) scratch-pool eviction now tracks active render generations (`OpenClScratchRenderScope`/`gOpenClScratchActiveGenerations`) and never evicts entries touched by any in-flight render, fixing a constrained-budget use-after-evict that produced `opencl-r2c-multiply:CL_INVALID_MEM_OBJECT` even on 1080p Physical; (2) added automatic 1/3-VRAM caps (floor 512 MiB) for both the scratch pool and persistent kernel spectra when no explicit env override is set, plus `LENSDIFF_OPENCL_KERNEL_SPECTRUM_CACHE_MB` for independent tuning; (3) the batched spectral field path now checks required scratch against the budget and falls back to the per-zone path instead of thrashing/over-committing under a tiny cap; (4) fixed stale `LensDiffFieldZoneCache::resolvedParams` after PSF cache reuse, where the field cache key covers optical field params only, so look edits (gains/shoulders/spectrumForce/saturation) or a Split-to-Physical switch could render with old look params or fail in the legacy split fallback with `opencl-split-missing-spectral-core-or-structure-output`; resolved params are now refreshed from the current request after `ensureLensDiffPsfBankOpenCL`.
        - OpenCL validation after fixes: fused Split vs old rollback parity remains bit-identical (`maxAbs=0`, 0 nonzero pixels) at 4K and 1080p for defaults and gains+shoulders; reused-cache vs fresh-cache renders are bit-identical (`maxAbs=0`) for fused look edits, rollback look edits, and Split-to-Physical at 1080p and 4K; 84-frame stress loops pass at 4K default budget and at 1080p with `LENSDIFF_OPENCL_SCRATCH_CACHE_MB=1024`; 4K renders complete under the 1024 MiB cap (Physical ~120 ms, Split ~226 ms, ~8/4 fps constrained). Observed GPU peaks: 4K Physical ~6062 MiB, 4K Split ~7570 MiB, 4K 84-frame stress max ~10230 MiB; 1080p default timings remain ~9.8 ms Physical / ~16.8 ms Split.
        - Metal static review: host and MSL `SpectralR2CSplitParamsGpu` field order/types match; the fused Split pipeline is registered and wired into the field path; per-zone temporary stack/work buffers are released after each zone's blocking command buffer; rollback via `LENSDIFF_METAL_SPLIT_FUSED=0` is present. Open follow-ups before Metal can be considered verified: macOS compile (both Objective-C++ and `.metal`), golden-frame parity, fused-vs-rollback and Split/Physical mode-switch checks, repeated-render memory plateau, and constrained-memory runs; its persistent budgets currently lack the CUDA/OpenCL-style 1/3-VRAM auto-cap and source-spectrum retention is bounded by entry count rather than bytes.
        - Residual caveats: CUDA static driver-spectrum caches return raw device pointers into map entries after releasing their mutex, assuming one render thread per process (per-instance `cacheMutex_` does not serialize concurrent OFX instances); OpenCL may transiently exceed its scratch budget within one frame by design because in-flight entries are protected from eviction, so a working set smaller than the budget is required for steady-state reuse. Rebuilt/installed Windows plugin (CUDA binary unchanged from the prior Resolve-validated build; OpenCL fixes included) SHA256 `0BC9BD082FF18E5EA78883E60DAAA2637E25EADA37CE74764E5F8AE50D9CA012`; no live Resolve golden re-run was needed for the unchanged CUDA path. No commits/pushes.
      - Remaining audit points + memory-efficiency pass:
        - CUDA concurrency/bounds: converted persistent driver-spectrum caches (C2C, cuFFT R2C, VkFFT R2C) and the persistent field-kernel stack cache to `shared_ptr` entries with per-render keep-alive vectors, so cache eviction/clear from another render can no longer free a buffer still in use; cuFFT R2C kernel-spectrum copies retain their shared reference through the D2D copy. Driver-spectrum maps now use a byte budget (default 512 MiB, auto-capped to `max(128 MiB, VRAM/16)` when no env is set, `LENSDIFF_CUDA_DRIVER_SPECTRUM_CACHE_MB` override) with LRU eviction instead of the 16-entry clear. Fixed `zoneStackSlotCount` in `renderFieldZonesLegacy` so split mode counts Core+Structure stacks even on the new effect-only final path (otherwise the ring stayed at 9 slots under constrained budgets). Fused Split Final now skips allocating/clearing/writing the unused Core/Structure output plane sets (`splitFusedEffectOnly`); debug Core/Structure views and rollback keep the full path. 4K stability stress: physical 5026.8 MiB, split 8534.8 MiB (was 8630.8), complex budget 2048 MiB 6016.8 MiB; repeats <=9.54e-7, zero pixels >1e-3; 4K `split-fused-check` defaults 4.77e-7 / gains+shoulders 9.54e-7; compute-sanitizer memcheck 0 errors; 4K split steady median ~46.2 ms (edits ~44-48 ms), physical ~23.2 ms.
        - OpenCL physical-memory reduction: batched spectral field rendering now keeps the single all-zone kernel stack but processes zones sequentially against one reused per-zone work stack instead of a 9-zone-wide work stack. The sequential loop also leases one VkFFT plan across all zone inverses (`lensDiffOpenCLVkFFTAcquireLease`/`EncodeLease`/`ReleaseLease` in `LensDiffOpenCLVkFFT`), avoiding per-zone plan acquisition and callback churn. Scratch guard now reserves `kernelStackAll + batchBins work + driver`; 4K Physical peak dropped **6062 MiB -> 4740 MiB** (-1322 MiB) with bit-identical output vs per-zone (`maxAbs=0` at 1080p/4K) and no speed loss (4K ~39-41 ms, 1080p ~7.5 ms vs ~9.5 ms previously). Split Final similarly skips Core/Structure main-buffer allocation/clear and suppresses their writes via kernel flags (`writeCore`/`writeStructure`), while debug Core/Structure still produce them: parity maxAbs=0 for fused vs rollback at 1080p/4K defaults, gains+shoulders, and debug Core/Structure; 4K Split peak dropped **7570 MiB -> 7314 MiB** (-256 MiB). Added a budget-bounded zone-stack slot ring for fused Split (`splitFusedZoneSlots`) with slot content tracking, bounding 4K/constrained spectral renders to the scratch budget; 1080p Split under `LENSDIFF_OPENCL_SCRATCH_CACHE_MB=1024` remains bit-identical vs rollback (`maxAbs=0`, fused ~36-41 ms vs old ~64 ms), and 84-frame stress loops pass at 4K default and 1080p 1024 MiB.
        - Metal memory caps (static, uncompiled on Windows): added one-third `recommendedMaxWorkingSetSize` auto-caps with 512 MiB floors for persistent C2C kernel spectra, R2C kernel spectra, and source spectra, with explicit env overrides `LENSDIFF_METAL_KERNEL_SPECTRUM_CACHE_MB`, `LENSDIFF_METAL_R2C_KERNEL_SPECTRUM_CACHE_MB`, and `LENSDIFF_METAL_SOURCE_SPECTRUM_CACHE_MB`. Source-spectrum retention is now byte-budgeted with LRU stamps instead of the previous count-based clear, and fused Split releases each zone's render-local R2C kernel-spectrum references after its command buffer so local maps cannot pin spectra evicted by the persistent LRU. Still requires macOS compilation, golden parity, debug Core/Structure checks, and constrained-memory validation on Apple hardware.
        - Rebuilt/installed Windows plugin (CUDA + OpenCL changes; Metal source uncompiled on Windows) SHA256 `B617BD3879FCCD2D10462B1415367FD4B8BFDAAC518B7896A3B5DECB11C20786`; no live Resolve re-run after this pass (CUDA/OpenCL parity verified via harnesses). No commits/pushes.
      - GLM-5.3 cross-backend performance/memory review fixes:
        - CUDA threads/bounds: guarded the static complex/float/plane scratch caches, byte counters, stamps and generation with one mutex, added active-render generation tracking (an eviction skips any entry belonging to an in-flight render, mirroring OpenCL), and prefixed scratch keys with the current CUDA device and stream so concurrent renders on separate streams never share mutable scratch storage. Converted cuFFT R2C/C2R plan caches to per-stream leased entries with a per-plan use mutex and explicit `cufftSetStream` binding on acquire, so concurrent renders cannot share a cuFFT plan handle. `CudaBufferPool::evictOne` now evicts the largest cached block on the target device during OOM retries. Per-render cached split-fused/VkFFT-R2C env toggles reduce per-zone `getenv` calls while still honoring runtime toggles between renders. Fused Split effect-only partial failure now allocates temporary Core/Structure planes and falls back through the legacy zone path instead of hard-failing. Added `cuda-concurrent` harness mode (simultaneous Physical+Split renders with parameter edits): 1080p passed with failures=0 and concurrent-vs-serial parity `maxAbs=4.77e-7` physical / `9.54e-7` split.
        - CUDA validation after review fixes: 4K `split-fused-check` defaults `maxAbs=4.77e-7`, gains+shoulders `4.77e-7`, zero pixels >1e-3; 4K `prismy-bench` med ~23.1 ms; `compute-sanitizer memcheck` 0 errors on 640x360 split-fused-check; 4K stability stress remained flat (Physical 5026.8 MiB, Split 8534.8 MiB, complex 2048 MiB -> 6016.8 MiB) with all repeat `maxAbs <= 9.54e-7`; cuFFT-backend `prismy-stats` matches the same reference stats.
        - OpenCL allocation/edit efficiency: `getOpenClScratchMem` now evicts inactive LRU entries (and stale same-key entries) before `clCreateBuffer`, avoiding the transient one-entry budget overrun, refuses to replace an active same-key different-size entry, and caches queue-device lookup per thread. The physical batched all-zone kernel stack now uses a stable base key plus the shared slot-content map to rebuild contents in place across optics edits instead of allocating a new ~1.5 GiB signature-keyed buffer every edit. Validation: 4K physical sequential-vs-per-zone `maxAbs=0`, 4K split fused vs rollback `maxAbs=0`, 1080p/4K look-edit/reused-cache `maxAbs=0`, 1080p split under 1024 MiB scratch `maxAbs=0` (fused ~33–43 ms vs old ~70 ms), and 84-frame stress loops pass at 4K default and 1080p 1024 MiB.
        - Metal static fixes (uncompiled/unvalidated on Windows): fused Split now accepts nil Core/Structure outputs and suppresses their writes via host/MSL `writeCore`/`writeStructure` flags, and Split Final skips allocating/zeroing those two full-frame buffers; added a pending command-buffer plan registry with `lensDiffMetalVkFFTAbandonCommandBuffer` and `finalizeEncodedCommandBuffer`, invoked by every VkFFT-encoding command-buffer helper, so an abandoned uncommitted buffer releases its pooled plan semaphore instead of leaking it; VkFFT plan cache keys now include the command queue; CPU fallback source fingerprints hash every pixel instead of stride-127 sampling. Still requires macOS compilation, golden-frame parity, debug Core/Structure checks, and constrained-memory validation on Apple hardware.
        - Rebuilt/installed Windows plugin (CUDA + OpenCL changed; Metal source uncompiled on Windows) SHA256 `96122646E4B00D900F447BC349A8ACC78647CAAD75219FF62F145EC25A747FB6`; no live Resolve re-run after this pass (CUDA/OpenCL parity verified via harnesses). No commits/pushes.
- 2026-12-31
  - Parameter-coupling study (CUDA, cuFFT, 960x540/1080p working): confirmed Diffraction Scale, Pupil Resolution, and Kernel Radius were coupled in look and cost. Root causes: referenceFirstZeroRadius was measured from an under-sampled raw PSF (~2.8 raw px first zero at raw=2P) with a 1-2-1 smoothed first-minimum estimator that jumped between higher sidelobes (P=674/raw=1444 -> 28.46, P=768/raw=1536 -> 45.0, P=512/raw=1444 -> 8.31); rawPsfSize = max(2P, 512, 4*Mref) tied the raw grid to kernel radius and produced non-FFT-smooth sizes (1444, 1480, 1660, 1736, 1956, 4096); kernel-radius scale used ceil-rounded radius ratios and also perturbed effective scale; cache keys used raw authoring percentages. Raw-grid sampling ratio raw/P was the dominant residual look/timing coupling: matching the old ratio reproduced legacy looks almost exactly (Fogy F=4.8 -> maxAbs 9.5e-7).
  - Calibration decoupled: clear-circle reference first zero is now analytic (1.4182208 * rawPsfSize / pupilSize from outer radius 0.86 and J1 first zero 3.83170597), removing the runtime reference-PSF FFT/readback on the new path. rawPsfSize is now next even 5-smooth(max(2.2 * P, 512)), independent of kernel radius. Kernel radius scale uses the exact working/reference short-side ratio for the new path. MakeLensDiffPsfBankKey stores canonical resolved working kernel radius and working diffraction scale (legacy mode keeps authoring values and its old measured reference PSF).
  - Compatibility/UI: added Legacy Calibration toggle (old raw-grid/reference-estimator/radius-scale semantics; matches pre-change goldens within repeat noise maxAbs <= 1.9e-6 for all built-ins plus Prismy) and Auto Pupil Resolution (minimal raster resolution from aperture mode, blade/vane complexity, and phase order; built-in presets auto-select their stored P values; legacy mode keeps stored P and shows the manual control). Preset store schema bumped to 2; schema 1 user presets migrate diffractionScalePx by the legacy-to-analytic reference ratio and keep explicit P/M. Built-in presets remapped and P reduced: Default (D=1.56705868%, P=256 auto), Star Diff (1.27295226, 512), Iris (2.66940511, 384), Arrow Head (1.57171234, 384), Snowflake (3.98559753, 384), Fogy (21.90560473, 384), Imperfection (0.30560883, 512); Prismy-shaped user presets migrate canonically (D=1.2653601 at P=674, M=16.67%).
  - Cross-backend: CUDA/OpenCL/CPU/Metal share the raw-size/calibration helpers; Metal raw PSF FFTs for non-power-of-two 5-smooth grids use the existing VkFFT C2C path instead of Bluestein (still needs macOS compile/runtime validation).
  - Validation: 960x540 and 1920x1080 old-vs-new preset goldens at CUDA/cuFFT differ by maxAbs <= 0.0075 / 0.0048 and meanAbs <= 1.4e-4 / 1.7e-4; legacy switch matches old goldens within repeat noise (<=1.9e-6). P sweeps with fixed D converge monotonically (Prismy final D: P256/384/512 vs P674 maxAbs 7.5e-4/3.8e-4/2.0e-4, all <1e-3). OpenCL-vs-CUDA at 1080p on new 5-smooth grids: Arrow maxAbs 1.4e-6, Fogy 9.5e-7, Star Diff 5.7e-6; Prismy/Imperfection/Snowflake retain pre-existing field/multibin/scatter differences unchanged vs legacy. Cold PSF build at 960x540 dropped to ~2-10 ms (Prismy ~9-10 ms vs 40-87 ms old; Fogy ~1.8-3.7 ms vs ~272 ms cold old); warm convolutions unchanged because kernel support/taper behavior is preserved. CUDA harness regression checks (psf-finalize, psf-trim, ref-psf, lazy-bins, split-fused, fused-conv, fogy-check, imperfection-pathcheck, cuda-concurrent, psf-accum, zone-accum) all pass at <=9.54e-7.
  - Version bumped to 0.2.16. macOS Metal validation still requires CI/Apple hardware.
- 2026-12-31 (follow-up GPU error 716 fix)
  - Reproduced the root cause from the user's Resolve error log: cudaErrorMisalignedAddress (716) in OFX_kernel.cu occurred after changing kernel radius to ~40% on Prismy at 4K. The VkFFT R2C convolution path assumed a row pitch of paddedWidth + 2 floats and slice stride (paddedWidth + 2) * paddedHeight, but for odd 5-smooth padded widths (e.g., 5625 from 3840 + 2*869 - 1) the real R2C row pitch is 2 * (paddedWidth / 2 + 1) = paddedWidth + 1. That made scatter/multiply/inverse offsets drift, produced the striped/corrupted frame in the screenshot, and wrote past the kernel-stack allocation; for some heights the per-slice VkFFT buffer offset was also only 8-byte aligned instead of 16-byte aligned. Long-standing latent bug from the per-slice R2C optimization, exposed by new high-radius/new-preset geometries.
  - Fixed nextFastFourierSize in CUDA, OpenCL, and Metal to return only 5-smooth sizes that are multiples of 4. That guarantees paddedWidth is even (so paddedWidth + 2 is the exact VkFFT R2C row pitch) and (paddedWidth + 2) * paddedHeight is a multiple of 4 floats (16-byte aligned slice offsets) for every per-slice R2C plan.
  - Validation: CUDA VkFFT R2C vs C2C (LENSDIFF_CUDA_VKFFT_R2C=0) at 3840x2160, Prismy-like split/field, D=0.90%, M=40.22% now matches maxAbs=4.77e-7 / meanAbs=1.5e-9 (previously corrupted); same exact match at M=16.67% and M=21.12% and at 1080p. Old-vs-new preset goldens and legacy-calibration parity unchanged (legacy still <=9.54e-7). OpenCL-vs-CUDA 1080p parity on new sizes: Fogy 9.54e-7, Arrow 1.43e-6.
