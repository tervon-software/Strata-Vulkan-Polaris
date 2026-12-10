cmake_minimum_required(VERSION 3.24)
project(strata_vulkan_polaris_smoke LANGUAGES C CXX)

# Isolated test executable only. This never configures the Strata GPU engine.
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

get_filename_component(STRATA_ENGINE_ROOT "${CMAKE_CURRENT_LIST_DIR}/.." ABSOLUTE)
set(STRATA_LLAMA_CPP_DIR "" CACHE PATH "Existing local checkout of the pinned Vulkan donor")
if(NOT STRATA_LLAMA_CPP_DIR OR NOT EXISTS "${STRATA_LLAMA_CPP_DIR}/ggml/CMakeLists.txt")
  message(FATAL_ERROR "Set -DSTRATA_LLAMA_CPP_DIR=/path/to/llama-vulkan-polaris-test")
endif()

find_package(Git REQUIRED)
execute_process(
  COMMAND "${GIT_EXECUTABLE}" -C "${STRATA_LLAMA_CPP_DIR}" rev-parse HEAD
  OUTPUT_VARIABLE STRATA_DONOR_HEAD OUTPUT_STRIP_TRAILING_WHITESPACE
  RESULT_VARIABLE STRATA_DONOR_HEAD_RESULT ERROR_QUIET)
set(STRATA_REQUIRED_DONOR_HEAD "5e070c0360bf0e32d2d2c4c8ff4f360f6dd2a566")
if(NOT STRATA_DONOR_HEAD_RESULT EQUAL 0 OR NOT STRATA_DONOR_HEAD STREQUAL STRATA_REQUIRED_DONOR_HEAD)
  message(FATAL_ERROR "Vulkan donor HEAD mismatch: got '${STRATA_DONOR_HEAD}', expected '${STRATA_REQUIRED_DONOR_HEAD}'")
endif()


# Require the exact hardware-validated donor patch.
set(STRATA_DONOR_PATCH
    "${CMAKE_CURRENT_LIST_DIR}/patches/llama-imrope-fusion.patch")

execute_process(
  COMMAND "${GIT_EXECUTABLE}"
          -C "${STRATA_LLAMA_CPP_DIR}"
          diff --binary --full-index HEAD --
  OUTPUT_VARIABLE STRATA_DONOR_ACTUAL_PATCH
  RESULT_VARIABLE STRATA_DONOR_PATCH_RESULT)

file(READ "${STRATA_DONOR_PATCH}"
     STRATA_DONOR_EXPECTED_PATCH)

if(NOT STRATA_DONOR_PATCH_RESULT EQUAL 0 OR
   NOT STRATA_DONOR_ACTUAL_PATCH STREQUAL STRATA_DONOR_EXPECTED_PATCH)
  message(FATAL_ERROR
    "Vulkan donor patch mismatch. Apply the documented pinned patch.")
endif()

message(STATUS "Strata Vulkan donor patch verified")

# Use the donor's tested Vulkan implementation without importing its inference engine
# or replacing the trimmed ggml oracle shipped by Strata.
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(GGML_STATIC ON CACHE BOOL "" FORCE)
set(GGML_VULKAN ON CACHE BOOL "" FORCE)
set(GGML_CUDA OFF CACHE BOOL "" FORCE)
set(GGML_HIP OFF CACHE BOOL "" FORCE)
set(GGML_BACKEND_DL OFF CACHE BOOL "" FORCE)
set(GGML_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(GGML_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(GGML_CCACHE OFF CACHE BOOL "" FORCE)
add_subdirectory("${STRATA_LLAMA_CPP_DIR}/ggml" "${CMAKE_BINARY_DIR}/donor-ggml" EXCLUDE_FROM_ALL)

# Reuse Strata's actual quantization source and scalar dequantizer as the CPU oracle.
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64|x64|X64)$")
  set(STRATA_CPU_X86 ON)
else()
  message(FATAL_ERROR "This first Polaris test module is restricted to the approved x86_64 workstation")
endif()
set(STRATA_QUANT_ROOT "${STRATA_ENGINE_ROOT}")
set(STRATA_BUILD_TESTS OFF)
include("${STRATA_ENGINE_ROOT}/cmake/backends/quant.cmake")
strata_quant_layer()


add_library(strata_vulkan_runtime STATIC
    runtime.cpp
    compute.cpp
    rms_norm.cpp
    rope.cpp
    rope_table.cpp
    fused_norm_rope.cpp)

target_link_libraries(strata_vulkan_runtime PUBLIC ggml)

target_include_directories(strata_vulkan_runtime PRIVATE
    "${STRATA_LLAMA_CPP_DIR}/ggml/src/ggml-vulkan")

target_include_directories(strata_vulkan_runtime PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${STRATA_ENGINE_ROOT}/include")

add_executable(strata-vulkan-runtime-smoke runtime_smoke.cpp)

target_link_libraries(strata-vulkan-runtime-smoke PRIVATE
    strata_vulkan_runtime)

add_executable(strata-vulkan-q4-smoke q4_smoke.cpp)
target_include_directories(strata-vulkan-q4-smoke PRIVATE "${STRATA_ENGINE_ROOT}/include")
target_link_libraries(strata-vulkan-q4-smoke PRIVATE strata_vulkan_runtime strata_quant)

add_executable(strata-vulkan-probe polaris_probe.cpp)
target_link_libraries(strata-vulkan-probe PRIVATE strata_vulkan_runtime)

enable_testing()
add_test(NAME strata_vulkan_polaris_probe COMMAND strata-vulkan-probe)
set_tests_properties(strata_vulkan_polaris_probe PROPERTIES TIMEOUT 120)

add_test(NAME strata_vulkan_polaris_q4_0_smoke COMMAND strata-vulkan-q4-smoke)
set_tests_properties(strata_vulkan_polaris_q4_0_smoke PROPERTIES TIMEOUT 120)

add_test(NAME strata_vulkan_polaris_q4_k_smoke
         COMMAND strata-vulkan-q4-smoke q4_k)
set_tests_properties(strata_vulkan_polaris_q4_k_smoke
                     PROPERTIES TIMEOUT 120)

add_test(NAME strata_vulkan_polaris_iq4_xs_smoke
         COMMAND strata-vulkan-q4-smoke iq4_xs)
set_tests_properties(strata_vulkan_polaris_iq4_xs_smoke
                     PROPERTIES TIMEOUT 120)

add_test(NAME strata_vulkan_polaris_q8_0_smoke
         COMMAND strata-vulkan-q4-smoke q8_0)
set_tests_properties(strata_vulkan_polaris_q8_0_smoke
                     PROPERTIES TIMEOUT 120)

foreach(fmt q4_0 q4_k iq4_xs q8_0)
  add_test(NAME strata_vulkan_polaris_moe_${fmt}
           COMMAND strata-vulkan-q4-smoke moe_${fmt})
  set_tests_properties(strata_vulkan_polaris_moe_${fmt}
                       PROPERTIES TIMEOUT 120)
endforeach()

add_test(NAME strata_vulkan_polaris_runtime
         COMMAND strata-vulkan-runtime-smoke)

set_tests_properties(strata_vulkan_polaris_runtime
                     PROPERTIES TIMEOUT 120)

add_executable(strata-vulkan-expert-cache-smoke
    expert_cache_smoke.cpp)

target_include_directories(
    strata-vulkan-expert-cache-smoke PRIVATE
    "${STRATA_ENGINE_ROOT}/include")

target_link_libraries(
    strata-vulkan-expert-cache-smoke PRIVATE
    strata_vulkan_runtime strata_quant)

foreach(fmt q4_0 q4_k iq4_xs q8_0)
  add_test(
    NAME strata_vulkan_polaris_adaptive_${fmt}
    COMMAND strata-vulkan-expert-cache-smoke ${fmt})

  set_tests_properties(
    strata_vulkan_polaris_adaptive_${fmt}
    PROPERTIES TIMEOUT 120)
endforeach()

add_executable(strata-vulkan-profile-smoke
    profile_smoke.cpp)

target_include_directories(
    strata-vulkan-profile-smoke PRIVATE
    "${STRATA_ENGINE_ROOT}/include")

add_test(
    NAME strata_vulkan_polaris_profile_format
    COMMAND strata-vulkan-profile-smoke
    "${CMAKE_CURRENT_BINARY_DIR}/profile-format-test.bin")

add_executable(strata-vulkan-profile-restore-smoke
    profile_restore_smoke.cpp)

target_include_directories(
    strata-vulkan-profile-restore-smoke PRIVATE
    "${STRATA_ENGINE_ROOT}/include")

target_link_libraries(
    strata-vulkan-profile-restore-smoke PRIVATE
    strata_vulkan_runtime strata_quant)

foreach(fmt q4_0 q4_k iq4_xs q8_0)
  add_test(
    NAME strata_vulkan_polaris_profile_restore_${fmt}
    COMMAND strata-vulkan-profile-restore-smoke
    ${fmt}
    "${CMAKE_CURRENT_BINARY_DIR}/profile-${fmt}.bin")

  set_tests_properties(
    strata_vulkan_polaris_profile_restore_${fmt}
    PROPERTIES TIMEOUT 120)
endforeach()

add_executable(strata-vulkan-expert-cache-stress
    expert_cache_stress.cpp)

target_include_directories(
    strata-vulkan-expert-cache-stress PRIVATE
    "${STRATA_ENGINE_ROOT}/include")

target_link_libraries(
    strata-vulkan-expert-cache-stress PRIVATE
    strata_vulkan_runtime strata_quant)

foreach(fmt q4_0 q4_k iq4_xs q8_0)
  add_test(
    NAME strata_vulkan_polaris_stress_${fmt}
    COMMAND strata-vulkan-expert-cache-stress
    ${fmt}
    "${CMAKE_CURRENT_BINARY_DIR}/stress-${fmt}.bin")

  set_tests_properties(
    strata_vulkan_polaris_stress_${fmt}
    PROPERTIES TIMEOUT 300)
endforeach()

add_executable(strata-vulkan-rms-norm-smoke
    rms_norm_smoke.cpp)

target_link_libraries(
    strata-vulkan-rms-norm-smoke PRIVATE
    strata_vulkan_runtime)

add_test(
    NAME strata_vulkan_polaris_rms_norm
    COMMAND strata-vulkan-rms-norm-smoke)

set_tests_properties(
    strata_vulkan_polaris_rms_norm
    PROPERTIES TIMEOUT 600)

add_executable(strata-vulkan-rope-smoke
    rope_smoke.cpp)

target_link_libraries(
    strata-vulkan-rope-smoke PRIVATE
    strata_vulkan_runtime)

add_test(
    NAME strata_vulkan_polaris_rope
    COMMAND strata-vulkan-rope-smoke)

set_tests_properties(
    strata_vulkan_polaris_rope
    PROPERTIES TIMEOUT 600)

add_executable(strata-vulkan-rope-table-smoke
    rope_table_smoke.cpp)

target_link_libraries(
    strata-vulkan-rope-table-smoke PRIVATE
    strata_vulkan_runtime)

add_test(
    NAME strata_vulkan_polaris_rope_table
    COMMAND strata-vulkan-rope-table-smoke)

set_tests_properties(
    strata_vulkan_polaris_rope_table
    PROPERTIES TIMEOUT 600)

add_executable(strata-vulkan-imrope-smoke
    imrope_smoke.cpp)

target_link_libraries(
    strata-vulkan-imrope-smoke PRIVATE
    strata_vulkan_runtime)

add_test(
    NAME strata_vulkan_polaris_imrope
    COMMAND strata-vulkan-imrope-smoke)

set_tests_properties(
    strata_vulkan_polaris_imrope
    PROPERTIES TIMEOUT 600)

add_executable(strata-vulkan-imrope-table-smoke
    imrope_table_smoke.cpp)

target_link_libraries(
    strata-vulkan-imrope-table-smoke PRIVATE
    strata_vulkan_runtime)

add_test(
    NAME strata_vulkan_polaris_imrope_table
    COMMAND strata-vulkan-imrope-table-smoke)

set_tests_properties(
    strata_vulkan_polaris_imrope_table
    PROPERTIES TIMEOUT 600)

add_executable(strata-vulkan-imrope-fallback-smoke
    imrope_fallback_smoke.cpp)

target_link_libraries(
    strata-vulkan-imrope-fallback-smoke PRIVATE
    strata_vulkan_runtime)

add_test(
    NAME strata_vulkan_polaris_imrope_fallback
    COMMAND strata-vulkan-imrope-fallback-smoke)

set_tests_properties(
    strata_vulkan_polaris_imrope_fallback
    PROPERTIES TIMEOUT 600)

add_executable(strata-vulkan-fused-imrope-table-smoke
    fused_imrope_table_smoke.cpp)

target_link_libraries(
    strata-vulkan-fused-imrope-table-smoke PRIVATE
    strata_vulkan_runtime)

add_test(
    NAME strata_vulkan_polaris_fused_imrope_table
    COMMAND strata-vulkan-fused-imrope-table-smoke)

set_tests_properties(
    strata_vulkan_polaris_fused_imrope_table
    PROPERTIES TIMEOUT 600)

add_executable(strata-vulkan-fused-norm-rope-smoke
    fused_norm_rope_smoke.cpp)

target_link_libraries(
    strata-vulkan-fused-norm-rope-smoke PRIVATE
    strata_vulkan_runtime)

add_test(
    NAME strata_vulkan_polaris_fused_norm_rope
    COMMAND strata-vulkan-fused-norm-rope-smoke)

set_tests_properties(
    strata_vulkan_polaris_fused_norm_rope
    PROPERTIES TIMEOUT 600)

add_executable(strata-vulkan-paged-kv-smoke
    paged_kv_smoke.cpp)

target_link_libraries(
    strata-vulkan-paged-kv-smoke PRIVATE
    strata_vulkan_runtime)

add_test(
    NAME strata_vulkan_polaris_paged_kv
    COMMAND strata-vulkan-paged-kv-smoke)

set_tests_properties(
    strata_vulkan_polaris_paged_kv
    PROPERTIES TIMEOUT 600)

add_test(
    NAME strata_vulkan_polaris_paged_kv_int8
    COMMAND strata-vulkan-paged-kv-smoke --int8)

set_tests_properties(
    strata_vulkan_polaris_paged_kv_int8
    PROPERTIES TIMEOUT 600)

add_test(
    NAME strata_vulkan_polaris_paged_kv_k8v4
    COMMAND strata-vulkan-paged-kv-smoke --k8v4)

set_tests_properties(
    strata_vulkan_polaris_paged_kv_k8v4
    PROPERTIES TIMEOUT 600)

foreach(format fp16 int8 k8v4)
    set(prompt_args --prompt)
    if(NOT format STREQUAL "fp16")
        list(APPEND prompt_args --${format})
    endif()
    add_test(
        NAME strata_vulkan_polaris_prompt_${format}
        COMMAND strata-vulkan-paged-kv-smoke ${prompt_args})
    add_test(
        NAME strata_vulkan_polaris_prompt_gated_${format}
        COMMAND strata-vulkan-paged-kv-smoke ${prompt_args} --gate)
    add_test(
        NAME strata_vulkan_polaris_prompt_projected_${format}
        COMMAND strata-vulkan-paged-kv-smoke ${prompt_args} --gate --project)
    set_tests_properties(
        strata_vulkan_polaris_prompt_${format}
        strata_vulkan_polaris_prompt_gated_${format}
        strata_vulkan_polaris_prompt_projected_${format}
        PROPERTIES TIMEOUT 600)
endforeach()

add_executable(strata-vulkan-qsa-qkv-smoke qsa_qkv_smoke.cpp)
target_link_libraries(strata-vulkan-qsa-qkv-smoke PRIVATE strata_vulkan_runtime)
