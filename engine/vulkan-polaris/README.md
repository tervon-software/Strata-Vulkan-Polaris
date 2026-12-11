# Experimental Polaris Vulkan Runtime and compute validation

Status: **HARDWARE-TESTED, PASS**. Branch: `work/vulkan-polaris`.

This isolated CMake project uses the existing **pinned** llama.cpp Vulkan backend as a donor. It computes a 128×512 Q4_0 matrix × F32 vector on the AMD RX 570, and compares it against **Strata's own** `strata::quant::dequant_row()` CPU reference. It checks row-byte layout, rejects other devices (including llvmpipe), and refuses CPU fallback. A missing GPU or mismatched result is **FAIL**, never PASS.

It does **not** link or modify Strata's inference engine, replace its quantization layer, change the CPU-expert scheduler, copy the ggml runtime into a release package, or establish model inference support.

## Build and test on the RX 570 workstation

From the root of `tervon-software/Strata-Vulkan-Polaris`, checkout branch `work/vulkan-polaris`. The donor must already exist at `~/develop/llama-vulkan-polaris-test`, pinned to `5e070c0360bf0e32d2d2c4c8ff4f360f6dd2a566`.

```bash
cmake -S engine/vulkan-polaris -B build-vulkan-polaris -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_LLAMA_CPP_DIR="$HOME/develop/llama-vulkan-polaris-test"
cmake --build build-vulkan-polaris --target strata-vulkan-q4-smoke --parallel 8
GGML_VK_VISIBLE_DEVICES=0 ctest --test-dir build-vulkan-polaris \
  -R '^strata_vulkan_polaris_q4_0_smoke$' --output-on-failure
```

A successful CTest exit must also print `GPU=AMD Radeon RX 570 ...`, `BACKEND=VULKAN`, `STRATA_CPU_REFERENCE=dequant_row`, and `RESULT=PASS` when running the executable directly. The prior 407/407 `MUL_MAT` and 424/424 `MUL_MAT_ID` checks are **donor-only evidence** and do not count as this module's test result.

**Hold point:** Do not merge this module into the Strata model execution path until this separate parity check is confirmed on the RX 570. Do not mark the module PASS based on compilation or the donor's earlier tests.

## Hardware validation — 2026-12-08

- Base commit: 3f72fa282604d2405e00a73c928c5076bc0c0df0
- Donor commit: 5e070c0360bf0e32d2d2c4c8ff4f360f6dd2a566
- GPU: AMD Radeon RX 570 Series (RADV POLARIS10)
- Backend: Vulkan
- Wavefront: 64
- Native FP16: unavailable
- Integer dot acceleration: unavailable
- Matrix cores: none
- Shape: 128x512 Q4_0 x F32
- CPU reference: Strata dequant_row
- MAX_ABS_ERROR=0
- CTest: 1/1 passed
- Test duration: 0.05 seconds
- RESULT=PASS

Scope: isolated Q4_0 smoke test only.
Full model inference is not implemented or validated.
Existing Strata inference backends remain unchanged.

## Q4_K hardware validation — 2026-12-08

- Parent commit: fdd8093092d2ab39d58712221dc3b734957e2269
- Donor commit: 5e070c0360bf0e32d2d2c4c8ff4f360f6dd2a566
- GPU: AMD Radeon RX 570 Series (RADV POLARIS10)
- Backend: Vulkan
- Shape: 128x512 Q4_K x F32
- Quant block: 256 weights, 144 bytes
- CPU reference: Strata dequant_row
- MAX_ABS_ERROR=0
- Q4_K hardware test: PASS
- Q4_0 regression test: PASS
- Q4_0 MAX_ABS_ERROR=0
- CTest: 2/2 passed
- Total test duration: 0.10 seconds
- RESULT=PASS

Changed implementation files:
- engine/vulkan-polaris/q4_smoke.cpp
- engine/vulkan-polaris/CMakeLists.txt

Scope: isolated Q4_0 and Q4_K smoke tests.
Existing Strata inference backends remain unchanged.
Full model inference is not yet validated.

Next stage: IQ4_XS x F32 hardware parity.

## IQ4_XS hardware validation — 2026-12-08

- Parent commit: 10c06333125d34bf08b3c9ae9a8ae559c7454834
- Donor commit: 5e070c0360bf0e32d2d2c4c8ff4f360f6dd2a566
- GPU: AMD Radeon RX 570 Series (RADV POLARIS10)
- Backend: Vulkan
- Shape: 128x512 IQ4_XS x F32
- Quant block: 256 weights, 136 bytes
- CPU reference: Strata dequant_row
- IQ4_XS MAX_ABS_ERROR=0
- IQ4_XS hardware test: PASS
- Q4_0 regression: PASS, MAX_ABS_ERROR=0
- Q4_K regression: PASS, MAX_ABS_ERROR=0
- CTest: 3/3 passed
- Total test duration: 0.13 seconds
- RESULT=PASS

Changed implementation files:
- engine/vulkan-polaris/q4_smoke.cpp
- engine/vulkan-polaris/CMakeLists.txt

Scope: isolated Q4_0, Q4_K and IQ4_XS smoke tests.
Existing Strata inference backends remain unchanged.
Full model inference is not yet validated.

Next stage: Q8_0 x F32 hardware parity.

## Q8_0 hardware validation — 2026-12-08

- Parent commit: 9c0ec075c57b5c64bde0be4b7f1888b03f46c904
- Donor commit: 5e070c0360bf0e32d2d2c4c8ff4f360f6dd2a566
- GPU: AMD Radeon RX 570 Series (RADV POLARIS10)
- Backend: Vulkan
- Shape: 128x512 Q8_0 x F32
- Quant block: 32 weights, 34 bytes
- CPU reference: Strata dequant_row
- Q8_0 MAX_ABS_ERROR=0
- Q8_0 hardware test: PASS
- Q4_0 regression: PASS, MAX_ABS_ERROR=0
- Q4_K regression: PASS, MAX_ABS_ERROR=0
- IQ4_XS regression: PASS, MAX_ABS_ERROR=0
- CTest: 4/4 passed
- Total test duration: 0.18 seconds
- RESULT=PASS

Changed implementation files:
- engine/vulkan-polaris/q4_smoke.cpp
- engine/vulkan-polaris/CMakeLists.txt

All four planned quantization smoke tests passed.
Existing Strata inference backends remain unchanged.
Full model inference is not yet validated.

Next stage: MoE MUL_MAT_ID hardware parity.

## MoE MUL_MAT_ID hardware validation — 2026-12-08

- Parent commit: 62d489b12d773c4f4be3edfc79f759af3d88cb51
- Donor commit: 5e070c0360bf0e32d2d2c4c8ff4f360f6dd2a566
- GPU: AMD Radeon RX 570 Series (RADV POLARIS10)
- Backend: Vulkan
- Operation: MUL_MAT_ID
- Expert matrix: 128x512
- Total experts: 8
- Active experts per token: 2
- Tokens: 4
- Checked outputs per format: 1024
- Total checked MoE outputs: 4096
- CPU reference: Strata dequant_row

MoE hardware results:
- Q4_0: PASS, MAX_ABS_ERROR=0
- Q4_K: PASS, MAX_ABS_ERROR=0
- IQ4_XS: PASS, MAX_ABS_ERROR=0
- Q8_0: PASS, MAX_ABS_ERROR=0

Regression results:
- Q4_0 MUL_MAT: PASS
- Q4_K MUL_MAT: PASS
- IQ4_XS MUL_MAT: PASS
- Q8_0 MUL_MAT: PASS

CTest: 8/8 passed.
Total test duration: 0.38 seconds.
RESULT=PASS

Changed implementation files:
- engine/vulkan-polaris/q4_smoke.cpp
- engine/vulkan-polaris/CMakeLists.txt

All planned isolated quantization and MoE smoke tests passed.
Existing Strata inference backends remain unchanged.
Full model inference and production performance are not validated.

Next stage: Vulkan integration into the Strata inference engine.

Preserve existing Strata mechanisms:
- Adaptive expert cache and residency policy.
- Expert routing and CPU/GPU workload distribution.
- Expert frequency profiling and profile persistence.
- VRAM/RAM/NVMe memory management.
- MTP and existing inference optimizations.

CUDA-specific memory operations require Vulkan adaptation.
Do not replace Strata's existing expert-cache policy.

## Vulkan Runtime hardware validation — 2026-12-08

- Parent commit: 72189212e2ca6a89109e4213e27974528e5ab242
- Donor commit: 5e070c0360bf0e32d2d2c4c8ff4f360f6dd2a566
- Target architecture: AMD Polaris, gfx803
- Target GPUs: Radeon RX 470 and RX 570
- Tested GPU: AMD Radeon RX 570 Series (RADV POLARIS10)
- Backend: Vulkan
- ROCm: not required
- Wavefront: 64
- VRAM_TOTAL=8589934592
- VRAM_FREE=7631855616
- TRANSFER_BYTES=16777216
- ALLOCATION_RELEASE=PASS
- RAM_VRAM_RAM=BYTE_EXACT
- SYNCHRONIZATION=PASS
- VULKAN_RUNTIME=PASS

Regression results:
- MUL_MAT: 4/4 PASS
- MoE MUL_MAT_ID: 4/4 PASS
- MAX_ABS_ERROR=0 for all compute tests
- CTest: 9/9 passed
- Total test duration: 0.47 seconds

Implementation:
- Shared strata_vulkan_runtime library.
- Polaris architecture-name detection.
- Vulkan backend initialization.
- Device memory information.
- Buffer allocation and release.
- Memory transfer and synchronization validation.
- Existing compute tests use the shared Runtime.

Changed implementation files:
- engine/vulkan-polaris/runtime.hpp
- engine/vulkan-polaris/runtime.cpp
- engine/vulkan-polaris/runtime_smoke.cpp
- engine/vulkan-polaris/q4_smoke.cpp
- engine/vulkan-polaris/CMakeLists.txt

Limitations:
- RX 470 separate hardware validation pending.
- Device selection uses RADV architecture descriptions.
- Asynchronous streams and events are not implemented.
- Expert Cache integration is not implemented.
- Full model inference is not validated.
- Existing Strata inference backends remain unchanged.

RESULT=PASS

Next stage: integrate the validated compute operations
through the shared Vulkan Runtime.

## Persistent Vulkan Compute validation — 2026-12-08

- Parent commit: 5ceb547cc7611f49eeb6c42f5c1a0bf73c69e080
- Donor commit: 5e070c0360bf0e32d2d2c4c8ff4f360f6dd2a566
- Target architecture: AMD Polaris, gfx803
- Target GPUs: Radeon RX 470 and RX 570
- Tested GPU: AMD Radeon RX 570 Series (RADV POLARIS10)
- Backend: Vulkan

Implementation:
- Reusable Vulkan Compute interface.
- Persistent GPU weight buffers.
- Single explicit weight upload per compute session.
- Repeated graph execution.
- Dynamic input and expert-index updates.
- Invalid input and expert-index rejection.
- RAII resource ownership.

Hardware validation:
- Q4_0 MUL_MAT: PASS
- Q4_K MUL_MAT: PASS
- IQ4_XS MUL_MAT: PASS
- Q8_0 MUL_MAT: PASS
- Q4_0 MUL_MAT_ID: PASS
- Q4_K MUL_MAT_ID: PASS
- IQ4_XS MUL_MAT_ID: PASS
- Q8_0 MUL_MAT_ID: PASS

For every compute test:
- WEIGHT_UPLOADS=1
- EXECUTIONS=16
- INVALID_INPUT_REJECTED=PASS
- WEIGHT_REUSE=PASS
- MAX_ABS_ERROR=0

Total validation:
- Compute executions: 128
- Dense checked outputs: 8192
- MoE checked outputs: 65536
- Total checked outputs: 73728
- Vulkan Runtime regression: PASS
- RAM_VRAM_RAM=BYTE_EXACT
- CTest: 9/9 passed
- Total test duration: 0.55 seconds
- RESULT=PASS

Changed implementation files:
- engine/vulkan-polaris/compute.hpp
- engine/vulkan-polaris/compute.cpp
- engine/vulkan-polaris/q4_smoke.cpp
- engine/vulkan-polaris/CMakeLists.txt

Limitations:
- Fixed-shape synchronous compute sessions.
- Upload counters measure explicit application uploads,
  not physical PCIe traffic.
- Individual expert eviction is not implemented.
- Adaptive Expert Cache is not integrated.
- RX 470 separate hardware validation is pending.
- Full model inference is not validated.
- Existing Strata inference backends remain unchanged.

Next stage:
Adapt the original Strata Expert Cache and residency
mechanisms to the validated Vulkan compute interface.

Preserve the original expert selection, profiling,
replacement policy and CPU/GPU workload distribution.

## Stage 8.1 — Vulkan expert slot storage — 2026-12-08

- Parent commit: c369de8704990eddf2502224cae12e291c48a952
- Target GPUs: AMD Radeon RX 470 / RX 570
- Tested GPU: RX 570, RADV POLARIS10
- Backend: Vulkan

Implementation:
- Expert slot addressing within the existing GPU weight tensor.
- Fixed-size slot capacity reporting.
- Bounds-checked slot readback.
- No duplicate GPU weight arena.
- Existing compute graph retained.
- Original Strata Expert Cache policy unchanged.

Hardware validation:
- Slot count and capacity: PASS.
- Initial slot contents: BYTE_EXACT.
- Final slot contents: BYTE_EXACT.
- Distinct expert weights: PASS.
- Invalid slot rejection: PASS.
- Persistent weight reuse: PASS.
- CTest: 9/9 passed.
- Failed tests: 0.
- Total test duration: 0.56 seconds.

Changed implementation files:
- engine/vulkan-polaris/compute.hpp
- engine/vulkan-polaris/compute.cpp
- engine/vulkan-polaris/q4_smoke.cpp

Limitations:
- Fixed-size homogeneous expert matrix slots.
- Slot readback is for validation, not the token path.
- Individual slot replacement is not implemented.
- Original Expert Cache integration is pending.
- Full model inference is not validated.

RESULT=PASS

Next stage:
8.2 — Individual expert slot upload and replacement
without rebuilding the compute graph or re-uploading
unaffected expert weights.

## Stage 8.2 — Vulkan expert slot replacement — 2026-12-08

- Parent commit: e680063622a77879fc56277baa40cdcf5228c72a
- Target GPUs: AMD Radeon RX 470 / RX 570
- Tested GPU: RX 570, RADV POLARIS10
- Backend: Vulkan

Implementation:
- Individual expert slot replacement through write_slot().
- Existing GPU weight tensor and compute graph retained.
- Bounds and payload-size validation.
- Synchronous replacement completion.
- Explicit slot upload and transferred-byte counters.
- No duplicate GPU weight arena.
- Original Strata Expert Cache policy unchanged.

Hardware validation:
- Q4_0: PASS.
- Q4_K: PASS.
- IQ4_XS: PASS.
- Q8_0: PASS.
- 15 slot replacements per MoE test.
- 60 slot replacements across four MoE tests.
- SLOT_REPLACEMENT=PASS.
- SLOT_ISOLATION=BYTE_EXACT.
- UPDATED_EXPERT_COMPUTE=PASS.
- INVALID_SLOT_WRITE_REJECTED=PASS.
- WEIGHT_UPLOADS=1 per compute session.
- CTest: 9/9 passed.
- Failed tests: 0.
- Total test duration: 0.60 seconds.

Validation evidence:
- User-reported aggregate CTest result.
- Individual verbose test output not retained in this report.

Changed implementation files:
- engine/vulkan-polaris/compute.hpp
- engine/vulkan-polaris/compute.cpp
- engine/vulkan-polaris/q4_smoke.cpp

Limitations:
- Synchronous, externally serialized slot replacement.
- Fixed-size GPU allocation.
- Counters measure explicit application uploads,
  not physical PCIe traffic.
- Adaptive residency policy is not yet connected.
- Full model inference is not validated.
- Separate RX 470 hardware validation is pending.

RESULT=PASS

Next stage:
8.3 — Adapt the original Strata Expert Cache residency
policy to the validated Vulkan slot interface.
Preserve the existing admission, replacement,
expert ranking and CPU/GPU distribution mechanisms.

## Stage 8.3 — Adaptive expert residency adapter — 2026-12-08

- Parent commit: 35342293d5d649302ac88bd13c116c31a4bf1223
- Target GPUs: AMD Radeon RX 470 / RX 570
- Tested GPU: RX 570, RADV POLARIS10
- Backend: Vulkan

Implementation:
- Shared original Strata expert ranking policy.
- Two original generate.cpp ranking blocks use
  the shared implementation.
- Original candidate filters and gain thresholds preserved.
- Vulkan single-layer expert residency adapter.
- Logical expert ID to physical GPU slot translation.
- Adaptive replacement using the original ranking algorithm.
- Residency publication after synchronous slot upload.
- Pinned expert protection.
- Fixed GPU weight arena without duplicate allocation.

Validation:
- Policy equivalence: 10000/10000 cases passed.
- Policy mismatches: 0.
- Shared header compilation: PASS.
- Adaptive Vulkan tests: 4/4 passed.
- Q4_0, Q4_K, IQ4_XS, Q8_0: PASS.
- Logical experts per test: 16.
- Physical GPU slots per test: 8.
- Adaptive replacements per test: 4.
- Total adaptive replacements: 16.
- Residency byte verification: PASS.
- Updated expert computation: PASS.
- Failed upload publication protection: PASS.
- Full Vulkan regression: 13/13 passed.
- Failed tests: 0.
- Total hardware test duration: 0.80 seconds.

Evidence:
- User-reported policy equivalence test output.
- User-reported aggregate hardware CTest output.

Changed files:
- engine/include/strata/program/adaptive_expert_policy.hpp
- engine/src/program/generate.cpp
- engine/vulkan-polaris/expert_cache.hpp
- engine/vulkan-polaris/expert_cache_smoke.cpp
- engine/vulkan-polaris/policy_equivalence_test.cpp
- engine/vulkan-polaris/CMakeLists.txt

Limitations:
- Single-layer, homogeneous matrix slots.
- Fixed-size GPU allocation.
- Synchronous, externally serialized operations.
- Original asynchronous adaptation path unchanged.
- Full CUDA/HIP engine compilation not validated.
- Model-driven routing statistics not yet connected.
- CPU execution of cache misses not yet integrated.
- Composite expert blobs and multi-layer model
  integration remain pending.
- Full model inference not validated.
- Separate RX 470 hardware validation pending.

ADAPTIVE_RESIDENCY_ADAPTER=PASS
FULL_ENGINE_INTEGRATION=PENDING

Next stage:
8.4 — Reuse original Strata expert profile persistence.

## Stage 8.4 — Expert profile persistence — 2026-12-08

Parent commit:
8959c2e229e2b88c7d5f1269d9cabc8af299e2e0

Target GPUs: AMD Radeon RX 470 / RX 570.
Tested GPU: RX 570, RADV POLARIS10.

Implementation:
- Shared original Strata STRP profile implementation.
- Original ranking and binary format preserved.
- Original public backend function signatures preserved.
- Strict version validation for CUDA/HIP/Vulkan.
- Existing SYCL version behavior preserved.
- Vulkan ExpertCache profile save and load.
- Resident experts prioritized during profile ranking.
- GPU slot budget determines restored expert count.
- Duplicate expert entries rejected by Vulkan loader.
- Profile restoration uses a fresh GPU allocation.

Validation:
- Shared component compilation: PASS.
- STRP v1 binary compatibility: BYTE_EXACT.
- Profile ranking: PASS.
- Profile roundtrip: PASS.
- Wrong model layout rejection: PASS.
- Strict version validation: PASS.
- SYCL legacy version behavior: PASS.
- Profile overwrite: PASS.
- Truncated header rejection: PASS.
- Vulkan profile restoration: 4/4 PASS.
- Q4_0, Q4_K, IQ4_XS, Q8_0: PASS.
- Restored expert weights: BYTE_EXACT.
- Restored expert computation: PASS.
- Smaller cache priority selection: PASS.
- Full regression: 18/18 PASS.
- Failed tests: 0.
- Total CTest duration: 1.00 seconds.

Evidence:
- User-reported STRP compatibility test output.
- User-reported aggregate Vulkan CTest output.

Changed files:
- engine/include/strata/core/expert_profile.hpp
- engine/src/core/expert_cache.cpp
- engine/sycl/src/core/expert_cache.cpp
- engine/vulkan-polaris/expert_cache.hpp
- engine/vulkan-polaris/profile_smoke.cpp
- engine/vulkan-polaris/profile_restore_smoke.cpp
- engine/vulkan-polaris/CMakeLists.txt
- engine/vulkan-polaris/README.md

Limitations:
- Single-layer homogeneous expert slots.
- Profile heat supplied by the test workload.
- GPU cache recreation within one process.
- Full application restart not validated.
- Full CUDA/HIP/Metal/SYCL builds not validated.
- Model-driven routing statistics not integrated.
- CPU execution of cache misses remains pending.
- RX 470 separate hardware validation pending.
- Full model inference remains pending.

STRP_COMPATIBILITY=PASS
VULKAN_PROFILE_RESTORE=PASS
FULL_ENGINE_INTEGRATION=PENDING

Next stage:
8.5 — Integrated Vulkan expert cache validation.

## Stage 8.5 — Integrated Expert Cache validation — 2026-12-08

Parent commit:
9035636ec0fdb9fdcc2ddf85d91e0a6efca7c478

Target GPUs: AMD Radeon RX 470 / RX 570.
Tested GPU: RX 570, RADV POLARIS10.

Implementation:
- Integrated adaptive expert cache stress tests.
- Existing production code unchanged.
- Existing Strata ranking policy preserved.
- Existing STRP profile format preserved.

Stress workload:
- Quantization formats: Q4_0, Q4_K, IQ4_XS, Q8_0.
- Logical experts: 16 per test.
- Physical GPU slots: 8 per test.
- Pinned experts: 1 per test.
- Adaptation rounds: 256 per format.
- Expert replacements: 512 per format.
- Total stress adaptation rounds: 1024.
- Total stress expert replacements: 2048.
- Total stress numerical outputs checked: 1048576.

Validation:
- Repeated expert admission and eviction: PASS.
- Previously evicted expert reloading: PASS.
- Pinned expert preservation: PASS.
- Retained expert slot stability: PASS.
- GPU slot isolation: BYTE_EXACT.
- Numerical comparison with Strata CPU oracle: PASS.
- Weight arena size unchanged: PASS.
- Additional full weight uploads during stress: 0.
- Learned STRP profile persistence: PASS.
- GPU cache recreation and restoration: PASS.
- Integrated stress tests: 4/4 PASS.
- Full regression: 22/22 PASS.
- Failed tests: 0.
- Total CTest duration: 2.93 seconds.

Evidence:
- User-reported aggregate CTest output.
- Workload counts derived from passing test assertions.

Changed files:
- engine/vulkan-polaris/expert_cache_stress.cpp
- engine/vulkan-polaris/CMakeLists.txt
- engine/vulkan-polaris/README.md

Limitations:
- Synthetic workload, not real model inference.
- Single-layer homogeneous expert slots.
- Fixed GPU weight allocation.
- Synchronous externally serialized operations.
- Weight arena stability does not prove absence
  of all possible GPU memory leaks.
- CPU execution of cache misses not integrated.
- Model-driven routing statistics not integrated.
- Full CUDA/HIP/Metal/SYCL builds not validated.
- Separate RX 470 hardware validation pending.
- No inference throughput claim.

Stage 8 summary:
- 8.1 Expert slot storage: PASS.
- 8.2 Expert slot replacement: PASS.
- 8.3 Adaptive residency: PASS.
- 8.4 STRP persistence: PASS.
- 8.5 Integrated validation: PASS.

VULKAN_EXPERT_CACHE_MODULE=PASS
FULL_ENGINE_INTEGRATION=PENDING

Next approved stage:
Integration of remaining model computation operations.

## Stage 9.2 — Vulkan RMSNorm — 2026-12-08

Parent commit:
c006e1e29fb2a20a7a3bc0fdaefbe3e6eefda618

Target GPUs: AMD Radeon RX 470 / RX 570.
Tested GPU: RX 570, RADV POLARIS10.
Subgroup width: 64.
Vulkan donor: llama.cpp 5e070c0360bf0e32d2d2c4c8ff4f360f6dd2a566.

Implementation:
- Reusable FP32 RMSNorm component.
- Existing Vulkan runtime reused.
- Persistent computation graph.
- Normalization weights uploaded during initialization.
- Unweighted normalization.
- Shared gamma weights.
- Per-row gamma weights with token broadcasting.
- GPU normalization and multiplication in one graph.
- No intermediate host transfers between operations.
- Existing CUDA/HIP/Metal/SYCL sources unchanged.

Hardware validation:
- Tensor widths: 32 through 16384.
- Width variants: 19.
- Row counts: 1, 5, 9.
- Input scales: 0.001, 1, 300.
- Epsilon: 1e-5.
- Numerical reference: CPU FP64.
- Relative tolerance: 1e-5.
- Total RMSNorm cases: 513.
- Verified numerical values: 11811150.
- Maximum absolute error: 1.51693e-06.
- Row independence checks: 4275.
- Host alias checks: 513.

Results:
- Build: PASS.
- Unweighted RMSNorm: PASS.
- Shared gamma: PASS.
- Per-row gamma: PASS.
- Multi-token RMSNorm: PASS.
- Row independence: BYTE_EXACT.
- Host in-place: BYTE_EXACT.
- Invalid arguments rejected: PASS.
- Dedicated RMSNorm test: PASS, 2.91 seconds.
- Full regression: 23/23 PASS.
- Failed tests: 0.
- Full regression duration: 4.85 seconds.

Evidence:
- User-provided verbose hardware test and regression log.

Changed files:
- engine/vulkan-polaris/rms_norm.hpp
- engine/vulkan-polaris/rms_norm.cpp
- engine/vulkan-polaris/rms_norm_smoke.cpp
- engine/vulkan-polaris/CMakeLists.txt
- engine/vulkan-polaris/README.md

Limitations:
- Fixed tensor shape per initialized component.
- Synchronous host-facing execution.
- Host buffer aliasing tested, not GPU tensor in-place.
- Asynchronous Strata execution contract pending.
- Full model graph integration pending.
- Separate RX 470 hardware validation pending.
- No inference throughput claim.

VULKAN_RMSNORM_MODULE=PASS
FULL_ENGINE_INTEGRATION=PENDING

## Stage 9.3.1 — Vulkan Basic RoPE — 2026-12-08

Parent commit:
14f5bde218bb9ce8a7c570b4f1bdc05824e439ce

Target GPUs: AMD Radeon RX 470 / RX 570.
Tested GPU: RX 570, RADV POLARIS10.
Vulkan donor: llama.cpp 5e070c0360bf0e32d2d2c4c8ff4f360f6dd2a566.

Implementation:
- Reusable FP32 RoPE component.
- Existing Vulkan runtime reused.
- NORMAL adjacent-pair rotation.
- NEOX split-half rotation.
- Partial rotary dimensions.
- Persistent computation graph.
- Dynamic device position tensor.
- Existing CUDA/HIP/Metal/SYCL sources unchanged.

Hardware validation:
- Rotation modes: 2.
- Tensor geometries: 7.
- Initial position variants: 6.
- Total combinations: 84.
- Head dimensions: 64, 128, 256.
- Rotary dimensions: 64, 128.
- Frequency bases: 1e4, 1e7.
- Initial positions: 0, 7, 4096, 32768,
  262144, 1000000.
- Pair length relative error below 1e-5.
- Unrotated tail: BYTE_EXACT.
- Host buffer aliasing: BYTE_EXACT.
- Dynamic positions: PASS.
- Persistent graph replay: PASS.
- Invalid arguments rejected: PASS.

Results:
- Build: PASS.
- NORMAL RoPE: PASS.
- NEOX RoPE: PASS.
- Partial RoPE: PASS.
- Dedicated RoPE test: PASS.
- Full regression: 24/24 PASS.
- Failed tests: 0.
- Full regression duration: 5.08 seconds.

Evidence:
- User-reported aggregate CTest result.
- Individual criteria derived from passing assertions.
- Actual maximum numerical error not supplied.

Changed files:
- engine/vulkan-polaris/rope.hpp
- engine/vulkan-polaris/rope.cpp
- engine/vulkan-polaris/rope_smoke.cpp
- engine/vulkan-polaris/CMakeLists.txt
- engine/vulkan-polaris/README.md

Limitations:
- Analytical RoPE only.
- Original Strata FP64 angle table parity pending.
- Additional long-position tolerances are
  interpolated test budgets, not original
  Strata acceptance thresholds.
- Fixed tensor geometry per component.
- Synchronous host-facing execution.
- GPU tensor in-place not validated.
- Linear and YaRN scaling pending.
- Native IMRoPE and MRoPE pending.
- Fused RMSNorm and RoPE pending.
- Full model integration pending.
- Separate RX 470 hardware validation pending.

VULKAN_BASIC_ROPE=PASS
FULL_ENGINE_INTEGRATION=PENDING

Next approved stage:
9.3.2 — Original Strata angle tables,
Linear scaling and YaRN.

## Stage 9.3.2 — Vulkan RoPE Table, Linear and YaRN — 2026-12-08

Parent commit:
fa52c5196ac2f4686e6bd09f30e26d399bfed390

Target GPUs: AMD Radeon RX 470 / RX 570.
Tested GPU: RX 570, RADV POLARIS10.
Vulkan donor: llama.cpp 5e070c0360bf0e32d2d2c4c8ff4f360f6dd2a566.

Implementation:
- Original Strata FP64 table builders extracted
  into a shared header without formula changes.
- Existing CUDA/HIP public interfaces preserved.
- Original RopeScaling configuration reused.
- None, Linear and YaRN scaling.
- Original magnitude correction and correction window.
- Persistent FP32 cosine and sine tables in VRAM.
- Dynamic per-row position selection using GET_ROWS.
- NEOX rotation using Vulkan FP32 operations.
- Full and partial rotary dimensions.
- Persistent computation graph.
- Existing analytical Vulkan RoPE unchanged.

Hardware validation:
- Original scaling configurations: 8.
- Tensor geometries per configuration: 2.
- Total initialized components: 16.
- Graph executions per component: 16.
- Total graph executions: 256.
- Rows per execution: 8.
- Maximum tested position: 1000000.
- Maximum combined table size: 256000256 bytes.
- Explicit table uploads per component: 2.
- GPU rotation tolerance:
  2e-6 + 2e-6 * abs(reference).

Results:
- Build: PASS.
- Original FP64-generated tables: BYTE_EXACT.
- None scaling: PASS.
- Linear scaling: PASS.
- YaRN scaling: PASS.
- Magnitude correction: PASS.
- Dynamic positions: PASS.
- Long context: PASS.
- Persistent table reuse: PASS.
- Table contents after execution: BYTE_EXACT.
- Unrotated channels: BYTE_EXACT.
- Invalid positions rejected: PASS.
- Full regression: 25/25 PASS.
- Failed tests: 0.
- Full regression duration: 12.50 seconds.

Evidence:
- User-reported aggregate CTest result.
- Individual criteria derived from passing assertions.
- Actual maximum numerical error not supplied.

Changed files:
- engine/include/strata/kernels/rope_table_math.hpp
- engine/src/kernels/cuda/rope.cu
- engine/vulkan-polaris/rope_table.hpp
- engine/vulkan-polaris/rope_table.cpp
- engine/vulkan-polaris/rope_table_reference.hpp
- engine/vulkan-polaris/rope_table_smoke.cpp
- engine/vulkan-polaris/CMakeLists.txt
- engine/vulkan-polaris/README.md

Limitations:
- Fixed tensor geometry and table capacity.
- Synchronous host-facing execution.
- GPU rotation uses composed Vulkan operations,
  not a dedicated fused shader.
- Upload counters track explicit application uploads,
  not independently measured PCIe traffic.
- Numerical tolerance is specific to this module test.
- Full CUDA/HIP builds after extraction not validated.
- Rotation throughput not measured.
- Native IMRoPE and MRoPE pending.
- Fused RMSNorm and RoPE pending.
- Full model integration pending.
- Separate RX 470 hardware validation pending.

VULKAN_ROPE_TABLE=PASS
FULL_ENGINE_INTEGRATION=PENDING

Next approved stage:
9.3.3 — Native IMRoPE and MRoPE.

## Stage 9.3.3 — Native IMRoPE and MRoPE — 2026-12-08

Parent commit:
2949cf008c782d6861f6a22ce54efdfbde5f31ed

Target GPUs: AMD Radeon RX 470 / RX 570.
Tested GPU: RX 570, RADV POLARIS10.
Vulkan donor: llama.cpp 5e070c0360bf0e32d2d2c4c8ff4f360f6dd2a566.

Implementation:
- Existing Rope and RopeTable components extended.
- Analytical IMRoPE using ggml_rope_multi.
- Original Strata sections 11/11/10/0.
- Original pair-to-coordinate mapping: pair modulo 3.
- Text and multimodal T/H/W coordinates.
- FP32, head dimensions 128 and 256.
- 64 rotary channels, 32 rotary pairs.
- None, Linear and YaRN scaling.
- Original FP64-generated angle tables reused.
- Persistent cosine and sine tables in VRAM.
- Three constant coordinate selection masks.
- No duplication of angle tables.
- Analytical fallback outside table capacity.
- Pair-level selection for mixed coordinates.
- Lazy initialization of analytical fallback.
- Existing NORMAL and NEOX interfaces preserved.
- Existing CUDA/HIP/Metal/SYCL sources unchanged.

Hardware validation:

9.3.3.1 — Vulkan donor:
- ROPE backend tests: 710/710 PASS.

9.3.3.2 — Analytical IMRoPE:
- Numerical cases: 180.
- Graph executions: 360.
- Text IMRoPE: PASS.
- Multimodal IMRoPE: PASS.
- None, Linear and YaRN: PASS.
- Unrotated channels: BYTE_EXACT.
- Host aliasing: BYTE_EXACT.
- Full regression: 26/26 PASS.
- Duration: 12.71 seconds.

9.3.3.3 — Table IMRoPE:
- Component configurations: 18.
- Numerical cases: 576.
- Graph executions: 1152.
- Original angle tables: BYTE_EXACT.
- Persistent table reuse: PASS.
- Explicit cosine/sine uploads: 2 per component.
- Constant masks: 384 bytes per component.
- Text and multimodal rotation: PASS.
- Unrotated channels: BYTE_EXACT.
- Host aliasing: BYTE_EXACT.
- Full regression: 27/27 PASS.
- Duration: 14.33 seconds.

9.3.3.4 — Analytical fallback:
- Component configurations: 18.
- Integrated cases: 2304.
- All eight T/H/W availability combinations.
- All cached: PASS.
- All analytical: PASS.
- Mixed coordinates: PASS.
- Pair-level result selection: BYTE_EXACT.
- Table boundary 4095/4096: PASS.
- Positions up to 262144: PASS.
- Table contents unchanged: BYTE_EXACT.
- No repeated angle table uploads.
- Host aliasing: BYTE_EXACT.
- Invalid positions rejected: PASS.

9.3.3.5 — Integrated validation:
- Build: PASS.
- Full regression: 28/28 PASS.
- Failed tests: 0.
- Duration: 17.31 seconds.
- Integrated fallback test covers both components.

Evidence:
- User-reported aggregate CTest results.
- Individual criteria derived from passing assertions.
- Actual maximum numerical errors not supplied.

Changed files:
- engine/vulkan-polaris/rope.hpp
- engine/vulkan-polaris/rope.cpp
- engine/vulkan-polaris/rope_table.hpp
- engine/vulkan-polaris/rope_table.cpp
- engine/vulkan-polaris/imrope_smoke.cpp
- engine/vulkan-polaris/imrope_table_smoke.cpp
- engine/vulkan-polaris/imrope_fallback_smoke.cpp
- engine/vulkan-polaris/CMakeLists.txt
- engine/vulkan-polaris/README.md

Limitations:
- Fixed tensor geometry and table capacity.
- Synchronous host-facing execution.
- Coordinate packing performed on CPU.
- Mixed fallback uses two GPU computations
  and CPU-side pair selection.
- Temporary host buffers required for mixed fallback.
- Analytical fallback graph initialized on demand.
- No dedicated fused Vulkan shader.
- GPU tensor in-place not validated.
- Pair-level BYTE_EXACT means exact selection
  of previously validated component outputs,
  not bitwise parity with original CUDA kernels.
- Analytical numerical tolerances are specific
  to the current module tests.
- Table upload counters exclude constant masks.
- Throughput and transfer overhead not measured.
- Full engine integration pending.
- Separate RX 470 hardware validation pending.

VULKAN_ANALYTICAL_IMROPE=PASS
VULKAN_TABLE_IMROPE=PASS
VULKAN_IMROPE_FALLBACK=PASS
VULKAN_IMROPE_MODULE=PASS
FULL_ENGINE_INTEGRATION=PENDING

Next approved stage:
9.3.4 — Fused RMSNorm and RoPE.

## Stage 9.3.4 — Fused RMSNorm and IMRoPE — 2026-12-08

Parent commit:
693f6e66a6542308e9790fa85447802f1c8a269e

Target GPUs: AMD Radeon RX 470 / RX 570.
Tested GPU: RX 570, RADV POLARIS10.

Pinned Vulkan donor:
5e070c0360bf0e32d2d2c4c8ff4f360f6dd2a566

Required donor patch:
patches/llama-imrope-fusion.patch

Implementation:
- Existing Vulkan RMSNorm/MUL/RoPE fusion extended
  to support IMRoPE.
- Existing RMSNorm and IMRoPE shader logic reused.
- FP32, head dimensions 128 and 256.
- Rotary dimensions: 64.
- Original Strata sections 11/11/10/0.
- Original FP64-generated cosine/sine tables.
- Persistent interleaved FP32 angle table.
- Pair-level analytical fallback inside the same shader.
- No intermediate CPU result selection.
- Shared gamma weights.
- Strided input and dense output.
- Existing shader input addressing preserved.
- Reusable FusedNormRope Runtime component.
- Persistent GPU buffers and computation graph.
- Analytical-only and cached-angle modes.
- Explicit table upload once per initialized component.
- Existing standalone RMSNorm and RoPE preserved.
- Exact donor patch checked during CMake configuration.

Hardware validation:

9.3.4.1 — Donor fusion audit:
- Existing donor RMS_NORM_MUL_ROPE tests: 445/445 PASS.
- Original donor did not fuse IMRoPE.

9.3.4.2 — Analytical IMRoPE fusion:
- Extended donor tests: 445/445 PASS.
- IMRoPE fused dispatch confirmed by GPU profiler.

9.3.4.3 — Fused table and fallback:
- Configurations: 18.
- Numerical cases: 2304.
- Verified values: 6045696.
- Maximum absolute error: 7.15256e-07.
- Fused dispatches: 4608.
- All eight coordinate availability combinations: PASS.
- Table readback: BYTE_EXACT.
- Unfused table guard: PASS.
- Regression: 29/29 PASS.
- Regression duration: 17.96 seconds.

9.3.4.4 — Strided input:
- Configurations: 72.
- Numerical cases: 9216.
- Verified values: 24182784.
- Maximum absolute error: 7.15256e-07.
- Single fused dispatches: 18432/18432 PASS.
- Tested strides: head_dim, head_dim+16,
  2*head_dim and 3*head_dim.
- Padding sentinel: 10000.
- Table readback: BYTE_EXACT.

9.3.4.5 — Runtime integration:
- FusedNormRope static library build: PASS.

9.3.4.6 — Runtime hardware validation:
- Configurations: 180.
- Numerical cases: 5760.
- Verified values: 15114240.
- Maximum absolute error against separately
  validated RMSNorm and RoPE components: 0.
- Host alias cases: 1152.
- Host alias results: BYTE_EXACT.
- Additional stride head_dim+1: PASS.
- Analytical mode: PASS.
- Table fallback mode: PASS.
- Persistent graph replay: PASS.
- Table upload counter: PASS.
- Invalid arguments: PASS.
- Dedicated Runtime test: PASS.
- Remaining regression tests: 29/29 PASS.
- Remaining regression duration: 20.01 seconds.
- Combined test result: 30/30 PASS.

Evidence:
- User-provided hardware execution logs.
- GPU dispatch profile validation.
- User-provided numerical and regression results.

Changed Strata files:
- engine/vulkan-polaris/fused_norm_rope.hpp
- engine/vulkan-polaris/fused_norm_rope.cpp
- engine/vulkan-polaris/fused_norm_rope_smoke.cpp
- engine/vulkan-polaris/fused_imrope_table_smoke.cpp
- engine/vulkan-polaris/patches/llama-imrope-fusion.patch
- engine/vulkan-polaris/CMakeLists.txt
- engine/vulkan-polaris/README.md

Reproducing the donor checkout:

Use an existing clean checkout of llama.cpp at the
pinned donor commit above. Apply the retained patch:

    git -C "$HOME/develop/llama-vulkan-polaris-test" apply \
      "$HOME/develop/Strata-Vulkan-Polaris/engine/vulkan-polaris/patches/llama-imrope-fusion.patch"

The donor HEAD remains at the pinned base commit.
Do not apply the patch twice.
CMake verifies the exact tracked donor diff.

Limitations:
- Fixed tensor geometry and table capacity.
- Synchronous host-facing Runtime.
- Host aliasing is not GPU tensor in-place.
- Coordinate packing is performed on CPU.
- Upload counters measure explicit application uploads,
  not independently measured PCIe traffic.
- Unfused table guard currently aborts on misuse.
- Fusion must remain enabled for cached-angle execution.
- Numerical equality against separate Vulkan components
  does not establish bitwise parity with CUDA/HIP.
- Full model integration remains pending.
- Asynchronous native execution contract remains pending.
- Separate RX 470 hardware validation pending.
- No full-model throughput claim.

FUSED_IMROPE_ANALYTICAL=PASS
FUSED_IMROPE_TABLE=PASS
FUSED_IMROPE_FALLBACK=PASS
FUSED_IMROPE_STRIDE=PASS
FUSED_NORM_ROPE_RUNTIME=PASS
VULKAN_FUSED_NORM_ROPE_MODULE=PASS
FULL_ENGINE_INTEGRATION=PENDING

## Stage 9.4.1-9.4.3 — Attention donor validation

Target GPUs: AMD Radeon RX 470 / RX 570.
Tested GPU: RX 570, RADV POLARIS10, Wave64.
Mesa: 26.0.8.

Pinned Vulkan donor:
5e070c0360bf0e32d2d2c4c8ff4f360f6dd2a566

Parent Strata commit:
5fcc5166e2eb7096fdba0b1a28f4d6b93b7466d4

9.4.1 — Source audit:
- Existing SIMT FlashAttention.
- Indexed KV row addressing.
- GQA support.
- Split-K and GPU-side reduction.
- Existing donor mechanisms retained.

9.4.2 — Hardware validation:
- Donor FLASH_ATTN_EXT suite: 6050/6050 reported.
- Unsupported FP8 cases excluded from hardware PASS.
- Query heads: 24.
- KV heads: 2.
- Head dimension: 256.
- GQA ratio: 12.
- Indexed KV pool capacity: 16384.
- Boundary widths:
  1, 63, 64, 65, 255, 256, 257,
  2047, 2048, 2049, 2050, 2051.
- FP16: 36/36 PASS.
- BF16: 36/36 PASS.
- Q8_0: 36/36 PASS.
- Q4_0: 36/36 PASS.
- Total boundary cases: 144/144 PASS.
- Exact width 2051: 12/12 PASS.
- GPU profile records: 144.

9.4.3 — Split-K hardware validation:
- Indexed KV pool capacity: 8192.
- Selected width: 2304.
- Numerical tests: 12/12 PASS.
- Split-K 4: 4 recorded cases.
- Split-K 9: 4 recorded cases.
- Split-K 24: 4 recorded cases.
- Main Split-K dispatch records: 12.
- Reduction dispatch records: 12.
- Temporary diagnostic instrumentation removed.
- Donor tracked source diff unchanged: PASS.
- Normal donor build restored: PASS.

Evidence:
- User-provided hardware execution logs.
- Numerical test results.
- Temporary dispatch instrumentation.
- GPU operation profiling.

Limitations:
- Donor validation only.
- Original Strata paged KV layout not integrated.
- Original INT8 block-64 and K8V4 not integrated.
- FP8 unsupported by the tested donor path.
- Donor Q8_0 is not Strata INT8.
- Slice count is not Split-K count.
- No full-model throughput claim.
- RX 470 hardware validation pending.
- Temporary diagnostic tests not retained as
  permanent Strata regression tests.

ATTENTION_DONOR_AUDIT=PASS
ATTENTION_BOUNDARY_VALIDATION=PASS
ATTENTION_SPLIT_K_DONOR=PASS
STRATA_QSA_INTEGRATION=PENDING

Next approved stage:
9.4.4 — Direct paged KV addressing.

## Stage 9.4.4 — Direct Paged KV Attention — 2026-12-09

Parent Strata commit:
448b5e9d9ef520f6164dd7fdbd2b7714a1dc0c94

Branch:
work/vulkan-polaris

Target GPUs: AMD Radeon RX 470 / RX 570.
Tested GPU: RX 570, RADV POLARIS10, Wave64.

Pinned Vulkan donor:
5e070c0360bf0e32d2d2c4c8ff4f360f6dd2a566

Required combined donor patch:
patches/llama-imrope-fusion.patch

Approved implementation:
- Extend existing indexed Vulkan FlashAttention.
- Preserve original Strata paged KV layout.
- Resolve logical KV indices inside Attention shader.
- No separate address translation dispatch.
- No intermediate physical index buffer.
- No KV gather or repacking in the selected path.
- Preserve ordinary donor Attention behavior.

Implementation:
- FP16 K/V storage.
- Original layout: page/head/cell/channel.
- Page size: 4 cells.
- Query heads: 24.
- KV heads: 2.
- Head dimension: 256.
- GQA ratio: 12.
- GPU-resident logical index tensor.
- GPU-resident page table.
- GPU-resident QsaStep tensor.
- Explicit paged specialization flag.
- Original 128-byte push constant layout preserved.
- Page and QsaStep descriptor bindings.
- Logical-to-physical addressing inside shader.
- Invalid row exclusion inside SIMT Attention.
- Inactive capacity excluded without external mask.
- Existing Split-K reduction reused.
- Existing IMRoPE fusion patch preserved.

Donor helper files:
- ggml/src/ggml-vulkan/strata_paged_kv.hpp
- ggml/src/ggml-vulkan/vulkan-shaders/strata_paged_kv.glsl

Hardware validation:
- Logical KV pool capacity: 8192 cells.
- Physical pages: 2048.
- Selected index capacity: 2051.
- Randomized page table configurations: 8.
- Selected widths:
  1, 4, 63, 64, 65, 255, 256, 257,
  2047, 2048, 2049, 2050, 2051.
- Positive numerical cases: 104/104 PASS.
- Positive verified values: 638976.
- Maximum absolute error: 2.18237e-07.
- Negative cases: 14/14 PASS.
- Negative verified values: 86016.
- Total cases: 118.
- Total verified values: 724992.
- Independent CPU numerical oracle: PASS.
- Explicit KV uploads: 2.
- KV pool readback: BYTE_EXACT.
- Dynamic page table: PASS.
- GPU logical IDs: PASS.
- GPU QsaStep: PASS.
- Zero external mask: PASS.

Negative validation:
- Negative logical ID: PASS.
- Logical ID equal to n_kv: PASS.
- INT32_MAX logical ID: PASS.
- Negative physical page: PASS.
- Physical page equal to capacity: PASS.
- INT32_MAX physical page: PASS.
- All selected IDs invalid: PASS.
- Negative position: PASS.
- Position mismatch: PASS.
- Zero context: PASS.
- Invalid n_bid: PASS.
- Zero width: PASS.
- Width above capacity: PASS.
- Recovery after invalid step: PASS.

Execution branch audit:
- Audited Attention calls: 118/118.
- Split-K: 33 in all audited cases.
- Direct indexed path: enabled.
- KV dequantization: disabled.
- KV compact: disabled.
- Sparse compact: disabled.
- Mask optimization: disabled.
- XE Attention path: disabled.
- Existing main Attention and Split-K reduction
  dispatch structure retained.
- Temporary diagnostics removed.
- Donor source restored: PASS.
- Normal Strata build restored: PASS.

Operation profiling:
- FLASH_ATTN_EXT operation profiling: PASS.
- Numerical validation with profiling: PASS.
- Profiling measures the complete operation,
  not individual internal Vulkan commands.

Final regression:
- Full Strata regression: 31/31 PASS.
- Failed tests: 0.
- Duration: 27.79 seconds.
- Paged KV test in final regression: 4.11 seconds.
- Donor FLASH_ATTN_EXT runner: 6050/6050 reported.
- Backend Vulkan0: OK.
- Unsupported cases are not independent hardware PASS.
- Donor patch exact comparison: PASS.
- Donor patch reverse applicability: PASS.
- Source whitespace validation: PASS.

Changed Strata files:
- engine/vulkan-polaris/CMakeLists.txt
- engine/vulkan-polaris/paged_kv_smoke.cpp
- engine/vulkan-polaris/patches/llama-imrope-fusion.patch
- engine/vulkan-polaris/README.md

Development issues resolved:
- Initial push constant extension exceeded
  the 128-byte limit.
- Descriptor-length mode detection replaced
  by explicit specialization flag.
- GQA zero-mask numerical failure corrected.
- SIMT index load order and invalid-row masking fixed.

Limitations:
- Tested FP16 decode geometry only.
- Fixed graph capacity and single-query execution.
- Page table and QsaStep uploaded by the test host;
  native GPU producers are not integrated yet.
- Execution branch audit is not Vulkan API interception.
- Explicit upload counters are not measured PCIe traffic.
- No claim of independently measured zero internal
  buffer copies across the entire Vulkan backend.
- Ordinary donor regression covers supported test cases.
- Original Strata INT8 block-64 and K8V4 pending.
- FP8 support not established on Polaris.
- Prompt Attention integration pending.
- Native asynchronous runtime integration pending.
- Full model integration pending.
- Separate RX 470 hardware validation pending.
- No full-model inference throughput claim.
- Display artifacts observed during earlier builds;
  no corresponding kernel fault was reported in
  the supplied diagnostic windows. Cause unresolved.

DIRECT_PAGED_KV_FP16=PASS
PAGED_KV_NEGATIVE_VALIDATION=PASS
PAGED_KV_BRANCH_AUDIT=PASS
VULKAN_PAGED_KV_MODULE=PASS
FULL_ENGINE_INTEGRATION=PENDING

Next approved stage:
9.4.5 — Original Strata KV storage formats.

## Stage 9.4.5.1 — Original KV storage audit — 2026-12-09

Source baseline: 66029dd11423055a75a6001f8fa0c76703e82536.
Branch: work/vulkan-polaris.

Reviewed original sources:
- engine/include/strata/kernels/{kv_q8,kv_q4,qsa,qsa_decode_attn}.hpp
- engine/src/kernels/cuda/{kv_q8,qsa_decode_attn}.cu
- engine/src/kernels/kv_hybrid_parity.cpp
- engine/src/core/layer.cpp
- engine/src/prefill/prefill.cpp
- engine/vulkan-polaris/patches/llama-imrope-fusion.patch

Storage contract (two KV heads, 256 channels):
- FP16: 2048 bytes per cell/layer.
- INT8: 1056 bytes, signed codes and separate FP16 scales per 64 channels.
  Quantize against the stored scale, ties-to-even, clamp to [-127,127].
- Q4_0: 576 bytes, packed 18-byte blocks of 32 channels.
- K8V4: 816 bytes, unrotated INT8 K and rotated Q4_0 V.
- Physical layout remains page/head/cell/channel; scale rows use four groups.
- Direct decode load8 uses FP32 products; gather rounds to FP16.
  Do not conflate these reference paths.
- Q4_0 rotates Q/K/V and applies inverse FWHT256 to output.
- K8V4 rotates only V and output.
- Optional STRATA_KV_ROT also rotates INT8 Q/K/V and output.
- FP8 is a separate format, not equivalent to INT8.

Vulkan integration boundary:
- Existing validator accepts only FP16 and 512-byte rows.
- Existing direct shader resolves physical rows from logical IDs and page table.
- Separate INT8 scale storage must be exposed to the shader.
- Preserve QsaStep, GQA, Split-K, invalid-row exclusion, and the 128-byte
  push constant layout. No gather/repack or donor Q8_0 substitution.
- Descriptor capacity and shader implementation require validation.

SOURCE_AUDIT=PASS
QUANTIZED_VULKAN_IMPLEMENTATION=PENDING
QUANTIZED_HARDWARE_VALIDATION=PENDING

No executable changes or new hardware tests in this audit.
Next stage: 9.4.5.2 — Direct Paged INT8 block-64 Attention.

## Stage 9.4.5.2 — Direct Paged INT8 block-64 Attention — 2026-12-09

Branch: work/vulkan-polaris.
Parent Strata commit: fd47d0f7d7af71cca7f4f05b272e3c6f59f4b4cb.
Pinned Vulkan donor: 5e070c0360bf0e32d2d2c4c8ff4f360f6dd2a566.

- SIMT Attention reads signed INT8 K/V codes directly from physical pages
  and applies separate FP16 scales in FP32, one scale per 64 channels.
- The explicit INT8 mode uses the existing GGML auxiliary inputs and
  descriptor slots. Page Table, QsaStep, GQA, Split-K, and the 128-byte
  push constant layout are preserved.
- A single bit-mask comparison for the shader specialization resolved the
  shaderc 2026.1-1 SPIR-V optimization failure. Final validation used -O.
- The FP16 and INT8 block-64 modes have separate CTest entries.

Validation on AMD Radeon RX 570, RADV POLARIS10, Wave64:

- Optimized Vulkan shader build: PASS.
- Full Strata regression: 32/32 PASS in 32.34 s.
- INT8 numerical cases: 104/104, 638976 verified values.
- INT8 negative cases: 14/14, 86016 verified values.
- Maximum absolute error: 2.16604e-07.
- K/V codes and scales readback: BYTE_EXACT.
- Dynamic Page Table, GPU logical IDs, GPU QsaStep, and zero external mask: PASS.
- FLASH_ATTN_EXT profiling: 118 operation records. Timings cover the
  operation and do not isolate internal dispatches.

DIRECT_PAGED_KV_INT8_BLOCK64=PASS

Validation covers the single-query decode geometry on RX 570.
RX 470 and full-model integration remain pending.

## Stage 9.4.5 — Direct Paged K8V4 Attention — 2026-12-10

Branch: work/vulkan-polaris.
Parent Strata commit: 4998e77c5c7e019ffb29ae5df4640ec04a12ba08.
Pinned Vulkan donor: 5e070c0360bf0e32d2d2c4c8ff4f360f6dd2a566.

- SIMT Attention reads unrotated signed INT8 K with separate FP16 scales
  per 64 channels and rotated Q4_0 V directly from physical pages.
- A Vulkan FWHT256 dispatch applies the normalized inverse transform
  to the output after Attention and any Split-K reduction.
- A separate K8V4 CTest entry checks numerical parity, invalid inputs,
  recovery, and byte-exact readback of K codes, K scales, and V blocks.

Validation on AMD Radeon RX 570, RADV POLARIS10, Wave64:

- Optimized Vulkan build: PASS.
- Full Strata regression: 33/33 PASS in 35.82 s.
- K8V4 numerical cases: 104/104, 638976 verified values.
- K8V4 negative cases: 14/14, 86016 verified values.
- Maximum absolute error: 3.03181e-07.
- Three explicit KV uploads and byte-exact storage readback: PASS.
- Dynamic Page Table, GPU logical IDs, GPU QsaStep, and zero external mask: PASS.
- FLASH_ATTN_EXT profiling: 118 operation records. Timings cover the
  operation, including the output transform, without isolating dispatches.

DIRECT_PAGED_K8V4=PASS

Validation covers single-query decode on Polaris using the RX 570.

## Prompt Attention — batched direct paged KV — 2026-12-10

Branch: work/vulkan-polaris.
Parent Strata commit: 29c3af4e3a243be08db144c100d3b9712bb0ff60.
Pinned Vulkan donor: 5e070c0360bf0e32d2d2c4c8ff4f360f6dd2a566.

- Indexed Attention uses one GGML slice per prompt token. Each slice
  has its own selected KV IDs and QsaStep and shares the GPU page table.
- The Vulkan path reads paged FP16, INT8 block-64, and K8V4 storage.
  K8V4 applies the inverse FWHT256 to the Attention output.
- Tests use eight slices with different selections and widths from 1
  to 2051. Each format checks the CPU oracle, isolation of one invalid
  QsaStep, and recovery after restoring that step.

Validation on AMD Radeon RX 570, RADV POLARIS10, Wave64:

- Optimized Vulkan build: PASS.
- Full Strata regression: 36/36 PASS in 37.86 s.
- FP16 and INT8: 147456 verified values each, max absolute error 1.78814e-07.
- K8V4: 147456 verified values, max absolute error 2.38419e-07.
- FLASH_ATTN_EXT profiling: three operation records per format.

VULKAN_PROMPT_ATTENTION=PASS

Validation covers the batched Attention operation. Native asynchronous
runtime integration and full-model inference remain pending.

## Vulkan Attention runtime — asynchronous graph completion — 2026-12-10

Branch: work/vulkan-polaris.
Parent Strata commit: a5e796bf0390c1af3323ffd2a03248e8961dab8b.

- AsyncGraph submits one GGML graph and records a Vulkan completion event.
- A second submission on the same object is rejected until the pending
  event is waited on. The backend, graph and tensors outlive the submission.
- Prompt and Decode tests use the shared runtime and wait for the event
  before reading the Attention output.

Validation on AMD Radeon RX 570, RADV POLARIS10, Wave64:
full Strata regression 36/36 PASS in 37.12 s.

VULKAN_ASYNC_ATTENTION_RUNTIME=PASS

Validation covers the isolated Vulkan runtime. Native engine graph
integration and full-model inference remain pending.

## Shared Paged Attention graph node — 2026-12-10

Branch: work/vulkan-polaris.
Parent Strata commit: 62474d86dc6e352aaaa62e23d8bfa68de5f8b8c3.

The Vulkan runtime constructs the Paged Attention node from caller-owned
graph tensors. Prompt and Decode use the same path for FP16, INT8 block-64,
and K8V4. The donor patch is unchanged.

RX 570, RADV POLARIS10: full regression 36/36 PASS in 37.73 s.
Native engine graph integration and full-model inference remain pending.

## Automatic Polaris runtime probe — 2026-12-10

The strata-vulkan-probe executable selects a Polaris device through Vulkan,
reports VRAM and PCI identity, and verifies asynchronous event completion.

RX 570, RADV POLARIS10: POLARIS_PROBE=PASS without a device override.
Detected Vulkan0, PCI 0000:03:00.0, and 8589934592 bytes of VRAM.

## QSA output gate in the Vulkan graph — 2026-12-10

The runtime reads the gate half of the packed per-head Q projection
and applies sigmoid(gate) to the GPU Attention result before the FP16
prefill output. Attention and gating run in the same graph.

RX 570, RADV POLARIS10: all three gated Prompt tests passed against
the CPU oracle for FP16, INT8 block-64, and K8V4. Tests also cover
invalid-step isolation and recovery.

## QSA output projection in the Vulkan graph — 2026-12-10

Attention, output gating, and the output matrix multiplication run in
one Vulkan graph. The projection flattens the attention heads per token.
RX 570, RADV POLARIS10: all three projected Prompt tests passed against
the CPU oracle with synthetic FP16 weights and FP16, INT8 block-64, or
K8V4 KV storage. Tests cover invalid-step isolation and recovery.

Real model weights and end-to-end inference remain pending.

## QSA output projection with real Qwen weights — 2026-12-10

RX 570, RADV POLARIS10: verified the Attention, gate and projection graph
against a CPU oracle using blk.3.attn_output.weight from the Qwen3.8
Flash Next GSQ-RCO Q2_0 pack. The test reads only the 6144 x 2560 Q4_K
tensor (8847360 bytes) from the first GGUF shard.

- FP16 KV: 61440 values, maximum absolute error 3.34978e-05.
- INT8 block-64 KV: 61440 values, maximum absolute error 1.508e-05.
- K8V4 KV: 61440 values, maximum absolute error 8.52346e-06.
- Invalid-step isolation, recovery, and asynchronous completion: PASS.

REAL_MODEL_PROJECTION=PASS

The Attention inputs are controlled test tensors. Full-model inference
remains pending.

## QSA input projections with real Qwen weights — 2026-12-10

RX 570, RADV POLARIS10: the Vulkan graph projects eight controlled
input vectors using the original Qwen3.8 Flash Next layer 3 weights.
The test reads the Q, K, and V matrices from the first GGUF shard.

- Q and gate, Q2_0, 2560 x 12288: 98304 values, max error 8.89772e-08.
- K, Q3_K, 2560 x 512: 4096 values, max error 6.03386e-08.
- V, Q5_K, 2560 x 512: 4096 values, max error 2.19938e-07.

REAL_QSA_QKV_PROJECTIONS=PASS

Q/K normalization and rotation, KV cache writes, and the complete QSA
layer graph remain pending.

## QSA layer graph with real Qwen weights — 2026-12-10

RX 570, RADV POLARIS10: the layer 3 test uses real Qwen3.8 Flash Next
Q/K/V, RMSNorm and output weights. Eight controlled inputs run through
Q/K/V projection, weighted RMSNorm, text RoPE, GPU writes to the
paged FP16 KV cache, Attention, output gating and output projection
in one Vulkan graph. The CPU oracle checks 20480 output values.

The layer run completed and the full regression passed: 43/43 in 40.59 s.
The test supplies causal KV IDs. Native indexer integration and
end-to-end full-model inference remain pending.

## GPU address calculation for FP16 paged KV writes

RX 570, RADV POLARIS10: the real-weight QSA layer test passed with
GPU-calculated write addresses and a permuted page table. KV writes
and Attention use the same page table in one Vulkan graph.
Full regression: 43/43 PASS in 42.31 s.

The layer test still supplies causal KV selections. End-to-end use
of this paged cache in the qwen4exp model graph remains pending.

## qwen4exp end-to-end inference with Paged QSA — 2026-12-11

AMD Radeon RX 570, RADV POLARIS10: the pinned Vulkan donor generated
"The capital of France is Paris." from the two Qwen3.8 Flash Next
GSQ-RCO Q2_0 shards. Four of 49 layers were offloaded.

With STRATA_POLARIS_PAGED_QSA=1, the qwen4exp graph derives compact KV
rows from the indexer's visibility mask and uses the FP16 paged cache.
Vulkan dispatch markers confirmed prompt (five slices) and decode (one
slice). The tested mode is one dialogue, FP16 KV, no context shift, and
a 512-token context. AppImage launcher integration remains pending.

PAGED_QSA_END_TO_END=PASS

Full regression: 100% tests passed, 0 tests failed out of 43

## Polaris generation through Strata Control — 2026-12-11

RX 570, RADV POLARIS10: Strata Control started the loopback Polaris
server from an explicit profile. The Vulkan probe selected Vulkan0
without a device override. Control confirmed API identity, launch
attestation, and one-token generation with Qwen3.8 Flash Next Q2_0.

POLARIS_CONTROL_GENERATION=PASS

Desktop profile selection and AppImage packaging remain pending.

## Desktop Vulkan Polaris pilot

Run the desktop host with the Polaris-capable Strata Control component.
Configure these environment variables with absolute paths:

- `STRATA_POLARIS_SERVER`: patched donor `llama-server` with its build libraries.
- `STRATA_POLARIS_PROBE`: `strata-vulkan-probe`.
- `STRATA_POLARIS_MODEL`: local GGUF, or its first shard with the other
  shards beside it.

On Linux the first-run screen offers Vulkan Polaris after the probe
confirms the device. Selecting it starts the verified Control path and
makes Vulkan Polaris available in the chat model picker for that app
session. The app owns the process and stops it on exit. The local model
connection and its API key are held in memory.

Desktop validation requires opening the first-run screen on Polaris,
selecting Vulkan Polaris, and receiving generated text in the app chat.
AppImage packaging and launch validation follow this hardware check.

Hardware validation on AMD Radeon RX 570 (RADV Polaris): the first-run
screen offered Vulkan Polaris, Strata Control started the split Qwen3.8
Flash Next Q2_0 GGUF, and the Strata browser chat generated
"The capital of France is Paris."

POLARIS_DESKTOP_CHAT=PASS
