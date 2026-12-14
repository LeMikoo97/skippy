cmake_minimum_required(VERSION 3.27)

project(skippy_api LANGUAGES CXX)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(SKIPPY_LINK_COMPILE_COMMANDS
  "Symlink compile_commands.json into the source tree"
  OFF)

if(SKIPPY_LINK_COMPILE_COMMANDS
   AND CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR
   AND NOT CMAKE_BINARY_DIR STREQUAL CMAKE_SOURCE_DIR)
  file(CREATE_LINK
    "${CMAKE_BINARY_DIR}/compile_commands.json"
    "${CMAKE_SOURCE_DIR}/compile_commands.json"
    SYMBOLIC)
endif()

set(SKIPPY_SANITIZERS "" CACHE STRING
  "Semicolon list of sanitizers, e.g. 'address;undefined' or 'thread'")

if(SKIPPY_SANITIZERS)
  if("thread" IN_LIST SKIPPY_SANITIZERS AND
     ("address" IN_LIST SKIPPY_SANITIZERS OR "memory" IN_LIST SKIPPY_SANITIZERS))
    message(FATAL_ERROR "thread sanitizer cannot be combined with address or memory")
  endif()

  if("memory" IN_LIST SKIPPY_SANITIZERS AND NOT CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    message(FATAL_ERROR "memory sanitizer requires Clang")
  endif()

  list(JOIN SKIPPY_SANITIZERS "," _skippy_sanitize)

  # Restrict to C/C++ so llama.cpp's GPU backends (CUDA etc.) don't get the flags.
  set(_skippy_c_cxx "$<COMPILE_LANGUAGE:C,CXX>")
  add_compile_options(
    "$<${_skippy_c_cxx}:-fsanitize=${_skippy_sanitize}>"
    "$<${_skippy_c_cxx}:-fno-omit-frame-pointer>"
    "$<${_skippy_c_cxx}:-fno-sanitize-recover=all>"
    "$<${_skippy_c_cxx}:-g>"
  )
  if("memory" IN_LIST SKIPPY_SANITIZERS)
    add_compile_options("$<${_skippy_c_cxx}:-fsanitize-memory-track-origins=2>")
  endif()
  add_link_options("-fsanitize=${_skippy_sanitize}")

  message(STATUS "skippy: sanitizers enabled: ${_skippy_sanitize}")
endif()

set(_skippy_has_sanitizers OFF)
if(SKIPPY_SANITIZERS)
  set(_skippy_has_sanitizers ON)
endif()

add_compile_definitions(
  "$<$<AND:$<COMPILE_LANGUAGE:C,CXX>,$<OR:$<CONFIG:Debug>,$<BOOL:${_skippy_has_sanitizers}>>>:_LIBCPP_HARDENING_MODE=_LIBCPP_HARDENING_MODE_DEBUG>"
  "$<$<AND:$<COMPILE_LANGUAGE:C,CXX>,$<OR:$<CONFIG:Debug>,$<BOOL:${_skippy_has_sanitizers}>>>:_GLIBCXX_ASSERTIONS>"
)
option(SKIPPY_ENABLE_CLANG_TIDY "Run clang-tidy while compiling skippy targets" OFF)
if(SKIPPY_ENABLE_CLANG_TIDY)
  find_program(SKIPPY_CLANG_TIDY_EXE NAMES clang-tidy REQUIRED)
endif()

function(skippy_enable_tidy target)
  if(SKIPPY_ENABLE_CLANG_TIDY)
    set_target_properties(${target} PROPERTIES
      CXX_CLANG_TIDY "${SKIPPY_CLANG_TIDY_EXE}")
  endif()
endfunction()

if(SKIPPY_ENABLE_CLANG_TIDY)
  set(CMAKE_CXX_CLANG_TIDY
          "$<$<STREQUAL:$<TARGET_PROPERTY:SOURCE_DIR>,${CMAKE_CURRENT_SOURCE_DIR}>:${SKIPPY_CLANG_TIDY_EXE}>")
endif()


# The platform seam (cards/PLATFORM.md): the OS is selected here, never by an
# #ifdef in a shared source. One file per platform implements each seam header
# (src/platform/logit_tile.h, src/platform/cpu_topology.h,
# src/platform/file_mapping.h); exactly one of each joins skippy_core.
set(skippy_platform_sources
    src/platform/portable_logit_tile.cpp
)
if(APPLE)
  list(APPEND skippy_platform_sources src/platform/apple_logit_tile.cpp)
else()
  list(APPEND skippy_platform_sources src/platform/default_logit_tile.cpp)
endif()
if(APPLE)
  list(APPEND skippy_platform_sources src/platform/apple_cpu_topology.cpp)
elseif(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  list(APPEND skippy_platform_sources src/platform/linux_cpu_topology.cpp)
elseif(WIN32)
  list(APPEND skippy_platform_sources src/platform/windows_cpu_topology.cpp)
  set_source_files_properties(src/platform/windows_cpu_topology.cpp PROPERTIES
    COMPILE_DEFINITIONS "NOMINMAX;WIN32_LEAN_AND_MEAN")
else()
  list(APPEND skippy_platform_sources src/platform/portable_cpu_topology.cpp)
endif()
if(WIN32)
  list(APPEND skippy_platform_sources src/platform/windows_file_mapping.cpp)
  set_source_files_properties(src/platform/windows_file_mapping.cpp PROPERTIES
    COMPILE_DEFINITIONS "NOMINMAX;WIN32_LEAN_AND_MEAN")
else()
  list(APPEND skippy_platform_sources src/platform/posix_file_mapping.cpp)
endif()

find_package(Threads REQUIRED)

add_library(skippy_core STATIC
    src/runtime.cpp
    src/normalize.cpp
    src/selected_log_probs.cpp
    src/host_experts.cpp
    src/argmax_sampling.cpp
    src/sampling_policy.cpp
    src/model_load_config.cpp
    src/chat_sampling.cpp
    src/chat_parser_registry.cpp
    src/stage_plan.cpp
    src/execution_contract.cpp
    src/stage_execution.cpp
    src/family.cpp
    src/stage_load.cpp
    src/logit_math.cpp
    src/logprobs.cpp
    src/signals.cpp
    src/task_pool.cpp
    src/asr.cpp
    src/clef.cpp
    src/events.cpp
    src/laya.cpp
    src/model_package.cpp
    src/ngram_cache.cpp
    src/receipts_draw.cpp
    src/receipts_layers.cpp
    src/receipts_replay.cpp
    src/receipts_values.cpp
    src/session_state.cpp
    src/kv_page.cpp
    src/verify_window.cpp
    src/system_one.cpp
    src/receipts_digest.cpp
    src/tracing.cpp
    src/checkpoint_pool.cpp
    src/activation_layout.cpp
    src/mtp_draft.cpp
    ${skippy_platform_sources}
)
add_library(Skippy::Core ALIAS skippy_core)

target_compile_features(skippy_core PUBLIC cxx_std_23)
target_compile_options(skippy_core PRIVATE -Wall -Wextra -Wpedantic -Werror)
target_include_directories(skippy_core
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
)
target_link_libraries(skippy_core PUBLIC Threads::Threads)
if(APPLE)
  # src/platform/apple_logit_tile.cpp uses vDSP and vvexpf; every core-only
  # consumer (tests, benchmarks, the ASAN tree) needs the framework too.
  target_link_libraries(skippy_core PUBLIC "-framework Accelerate")
endif()


option(SKIPPY_BUILD_LLAMA "Build the llama.cpp backend (needs SKIPPY_LLAMA_SOURCE_DIR)" ON)
option(SKIPPY_PREBUILT_LLAMA
  "Compile skippy_llama against prebuilt llama.cpp headers without add_subdirectory" OFF)

if(SKIPPY_BUILD_LLAMA)
  #TODO, lets figure this out properly, aso I can just add_subdir
  set(SKIPPY_LLAMA_SOURCE_DIR "" CACHE PATH
        "Path to the prepared llama.cpp source checkout")
  # Speech recognition source checkout; skippy_api builds whisper.cpp as a
  # sibling archive against this tree's ggml targets in standalone mode, and
  # compiles against its headers in prebuilt/dynamic modes.
  set(SKIPPY_WHISPER_SOURCE_DIR "" CACHE PATH
        "Path to the whisper.cpp source checkout that speech recognition is built from; OFF disables it")

  if(SKIPPY_PREBUILT_LLAMA OR NOT TARGET llama)
    if(NOT EXISTS "${SKIPPY_LLAMA_SOURCE_DIR}/include/llama.h")
      message(FATAL_ERROR
                "Set SKIPPY_LLAMA_SOURCE_DIR to the llama.cpp source checkout, "
                "or configure with -DSKIPPY_BUILD_LLAMA=OFF for core + tests only")
    endif()
  endif()

  # The prebuilt mode is the Rust co-linking seam (skippy-sys features
  # `shared-stage-closure` and `dynamic-loader`): skippy_llama compiles
  # against the headers only and this tree builds no llama.cpp archive, so the
  # process takes llama.cpp from exactly one closure, the one skippy-ffi links.
  if(NOT SKIPPY_PREBUILT_LLAMA AND NOT TARGET llama)
    set(LLAMA_BUILD_COMMON ON CACHE BOOL "" FORCE)
    set(LLAMA_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
    set(LLAMA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
    set(LLAMA_BUILD_SERVER OFF CACHE BOOL "" FORCE)
    set(LLAMA_OPENSSL OFF CACHE BOOL "" FORCE)
    set(LLAMA_LLGUIDANCE OFF CACHE BOOL "" FORCE)
    set(GGML_CPU_KLEIDIAI OFF CACHE BOOL "" FORCE)

    add_subdirectory(
            "${SKIPPY_LLAMA_SOURCE_DIR}"
            "${CMAKE_CURRENT_BINARY_DIR}/llama"
            EXCLUDE_FROM_ALL
        )
  endif()

  add_library(skippy_laya STATIC
    src/laya/laya.cpp
  )
  add_library(Skippy::Laya ALIAS skippy_laya)
  target_compile_features(skippy_laya PRIVATE cxx_std_23)
  set_target_properties(skippy_laya PROPERTIES POSITION_INDEPENDENT_CODE ON)
  target_compile_options(skippy_laya PRIVATE -Wall -Wextra -Wpedantic -Werror)
  target_include_directories(skippy_laya
    PUBLIC
      $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
      $<INSTALL_INTERFACE:include>
    PRIVATE
      "${CMAKE_CURRENT_SOURCE_DIR}/src/laya"
  )
  if(SKIPPY_PREBUILT_LLAMA)
    target_include_directories(skippy_laya SYSTEM PRIVATE
      "${SKIPPY_LLAMA_SOURCE_DIR}/ggml/include"
    )
  else()
    target_link_libraries(skippy_laya PRIVATE ggml)
  endif()

  add_library(skippy_llama STATIC
    src/llama/backend.cpp
    src/llama/causal_readout.cpp
    src/llama/chat_sampling.cpp
    src/llama/events_bridge.cpp
    src/llama/model_inventory.cpp
    src/llama/batch.cpp
    src/llama/stage_planner.cpp
    src/llama/staged.cpp
    src/llama/stage_chain.cpp
    src/llama/type_contracts.cpp
    src/llama/asr.cpp
    src/llama/clef.cpp
    src/llama/devices.cpp
    src/llama/laya.cpp
    src/llama/logprobs.cpp
    src/llama/model_package.cpp
    src/llama/signals.cpp
    src/llama/system_one.cpp
    src/llama/tracing.cpp
    src/llama/vocab.cpp
    src/llama/workloads.cpp
    src/llama/receipts.cpp
    src/llama/receipts_runtime.cpp
    src/llama/resident_prefix.cpp
    src/llama/kv_pages.cpp
    src/llama/stage_execution.cpp
    src/llama/verify_window.cpp
    src/llama/mtp.cpp
    )
  add_library(Skippy::Llama ALIAS skippy_llama)
  target_compile_options(skippy_llama PRIVATE -Wall -Wextra -Wpedantic -Werror)
  if(WIN32)
    # windows.h, reached through whisper.cpp and miniaudio in src/llama/asr.cpp,
    # defines min/max macros that rewrite std::max; the definition belongs to
    # the build, not to a #define in the source (cards/PLATFORM.md).
    target_compile_definitions(skippy_llama PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
  endif()
  if(SKIPPY_PREBUILT_LLAMA)
    target_include_directories(skippy_llama PUBLIC
        "${SKIPPY_LLAMA_SOURCE_DIR}/include"
        "${SKIPPY_LLAMA_SOURCE_DIR}/ggml/include")
    target_link_libraries(skippy_llama PUBLIC Skippy::Core Skippy::Laya)
  else()
    target_link_libraries(skippy_llama PUBLIC Skippy::Core llama llama-common Skippy::Laya)
  endif()

  # Speech recognition: whisper.cpp built on this build's ggml targets rather
  # than its own copy, and linked into skippy_llama. Without a source directory
  # the ASR entry points stay defined and report Unsupported. An unset one
  # defaults to the checkout the native recipe prepares beside llama.cpp; OFF
  # keeps speech recognition out even when that checkout is present. The
  # default is not written to the cache, so it configures this library only.
  if(SKIPPY_WHISPER_SOURCE_DIR STREQUAL ""
     AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../.deps/whisper.cpp/include/whisper.h")
    set(SKIPPY_WHISPER_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../.deps/whisper.cpp")
  endif()
  if(SKIPPY_WHISPER_SOURCE_DIR)
    if(NOT EXISTS "${SKIPPY_WHISPER_SOURCE_DIR}/include/whisper.h")
      message(FATAL_ERROR
                "SKIPPY_WHISPER_SOURCE_DIR has no include/whisper.h: "
                "${SKIPPY_WHISPER_SOURCE_DIR}")
    endif()
    # A prebuilt build compiles against the headers only, like llama.cpp's: the
    # archive comes from the closure that links llama.cpp (skippy-ffi's
    # native_link.rs links libwhisper.a, a dynamic bundle ships sibling
    # libwhisper.{dylib,so} / whisper.dll), so building or linking whisper.cpp
    # here would carry it twice.
    if(NOT SKIPPY_PREBUILT_LLAMA)
      if(NOT TARGET whisper)
        # Satisfy whisper.cpp's find_package(ggml) with the in-tree targets. The
        # empty redirect makes find_package(ggml) succeed for the whole build
        # without defining anything, which relies on whisper.cpp linking the bare
        # `ggml` target (as its CMakeLists does) rather than ggml::ggml or
        # variables a real ggml-config.cmake would set.
        set(ggml_DIR "${CMAKE_CURRENT_BINARY_DIR}/skippy-ggml-package")
        file(MAKE_DIRECTORY "${ggml_DIR}")
        file(WRITE "${ggml_DIR}/ggml-config.cmake" "")
        set(WHISPER_USE_SYSTEM_GGML ON  CACHE BOOL "" FORCE)
        set(WHISPER_BUILD_EXAMPLES  OFF CACHE BOOL "" FORCE)
        set(WHISPER_BUILD_TESTS     OFF CACHE BOOL "" FORCE)
        set(WHISPER_BUILD_SERVER    OFF CACHE BOOL "" FORCE)
        set(WHISPER_ALL_WARNINGS    OFF CACHE BOOL "" FORCE)
        # whisper.cpp is linked into skippy_llama as a static, position-independent
        # archive whatever the link mode; restore both settings afterwards.
        set(SKIPPY_SAVED_BUILD_SHARED_LIBS ${BUILD_SHARED_LIBS})
        set(SKIPPY_SAVED_PIC ${CMAKE_POSITION_INDEPENDENT_CODE})
        set(BUILD_SHARED_LIBS OFF)
        set(CMAKE_POSITION_INDEPENDENT_CODE ON)
        add_subdirectory("${SKIPPY_WHISPER_SOURCE_DIR}"
                        "${CMAKE_CURRENT_BINARY_DIR}/whisper" EXCLUDE_FROM_ALL)
        set(BUILD_SHARED_LIBS ${SKIPPY_SAVED_BUILD_SHARED_LIBS})
        set(CMAKE_POSITION_INDEPENDENT_CODE ${SKIPPY_SAVED_PIC})
      endif()
      target_link_libraries(skippy_llama PRIVATE whisper)
    endif()
    target_include_directories(skippy_llama SYSTEM PRIVATE "${SKIPPY_WHISPER_SOURCE_DIR}/include")
    target_compile_definitions(skippy_llama PRIVATE SKIPPY_HAS_WHISPER)
    message(STATUS "skippy: speech recognition from ${SKIPPY_WHISPER_SOURCE_DIR}")
  endif()
  # The ASR source compiles a file-local miniaudio out of the llama.cpp
  # checkout; keep its definitions in their own translation unit, and keep the
  # Clef Jinja unit separate from unity builds too.
  target_include_directories(skippy_llama SYSTEM PRIVATE
    "${SKIPPY_LLAMA_SOURCE_DIR}/common"
    "${SKIPPY_LLAMA_SOURCE_DIR}/vendor"
  )
  set_source_files_properties(src/llama/asr.cpp src/llama/clef.cpp PROPERTIES SKIP_UNITY_BUILD_INCLUSION ON)

  set(SKIPPY_RECEIPT_SOURCE "unknown")
  set(SKIPPY_RECEIPT_UPSTREAM_FILE "${SKIPPY_LLAMA_SOURCE_DIR}/.skippy-upstream-sha")
  set(SKIPPY_RECEIPT_DIGEST_FILE "${SKIPPY_LLAMA_SOURCE_DIR}/.skippy-patch-digest")
  if(EXISTS "${SKIPPY_RECEIPT_UPSTREAM_FILE}" AND EXISTS "${SKIPPY_RECEIPT_DIGEST_FILE}")
    if(SKIPPY_PREBUILT_LLAMA)
      set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
        "${SKIPPY_RECEIPT_UPSTREAM_FILE}" "${SKIPPY_RECEIPT_DIGEST_FILE}")
    endif()
    file(STRINGS "${SKIPPY_RECEIPT_UPSTREAM_FILE}" SKIPPY_RECEIPT_UPSTREAM LIMIT_COUNT 1 REGEX "^[0-9a-f]+$")
    file(STRINGS "${SKIPPY_RECEIPT_DIGEST_FILE}" SKIPPY_RECEIPT_DIGEST LIMIT_COUNT 1 REGEX "^[0-9a-f]+$")
    if(SKIPPY_RECEIPT_UPSTREAM AND SKIPPY_RECEIPT_DIGEST)
      set(SKIPPY_RECEIPT_SOURCE "llama.cpp ${SKIPPY_RECEIPT_UPSTREAM} patches ${SKIPPY_RECEIPT_DIGEST}")
    endif()
  endif()
  set_source_files_properties(src/llama/receipts.cpp PROPERTIES
    SKIP_UNITY_BUILD_INCLUSION ON
    COMPILE_DEFINITIONS "SKIPPY_RECEIPT_SOURCE=\"${SKIPPY_RECEIPT_SOURCE}\"")

  # Clef template rendering compiles llama.cpp's pure-C++17 Jinja subset into
  # skippy_llama by default. Closures that already link libcommon.a (such as
  # shared-stage-closure) set SKIPPY_USE_EXTERNAL_JINJA=ON to reuse libcommon's
  # copies and avoid duplicate symbols.
  option(SKIPPY_USE_EXTERNAL_JINJA
    "Reuse Jinja symbols from an external llama common library instead of compiling them into skippy_llama"
    OFF)
  if(NOT SKIPPY_USE_EXTERNAL_JINJA AND NOT TARGET llama-common)
    add_library(skippy_clef_jinja OBJECT
      "${SKIPPY_LLAMA_SOURCE_DIR}/common/json.cpp"
      "${SKIPPY_LLAMA_SOURCE_DIR}/common/unicode.cpp"
      "${SKIPPY_LLAMA_SOURCE_DIR}/common/jinja/caps.cpp"
      "${SKIPPY_LLAMA_SOURCE_DIR}/common/jinja/lexer.cpp"
      "${SKIPPY_LLAMA_SOURCE_DIR}/common/jinja/parser.cpp"
      "${SKIPPY_LLAMA_SOURCE_DIR}/common/jinja/runtime.cpp"
      "${SKIPPY_LLAMA_SOURCE_DIR}/common/jinja/string.cpp"
      "${SKIPPY_LLAMA_SOURCE_DIR}/common/jinja/value.cpp"
    )
    target_compile_features(skippy_clef_jinja PRIVATE cxx_std_17)
    set_target_properties(skippy_clef_jinja PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_include_directories(skippy_clef_jinja SYSTEM PRIVATE
      "${SKIPPY_LLAMA_SOURCE_DIR}/common"
      "${SKIPPY_LLAMA_SOURCE_DIR}/include"
      "${SKIPPY_LLAMA_SOURCE_DIR}/ggml/include"
      "${SKIPPY_LLAMA_SOURCE_DIR}/vendor"
    )
    target_sources(skippy_llama PRIVATE $<TARGET_OBJECTS:skippy_clef_jinja>)
  endif()

  # What the Rust side links
  # Core, plus the llama backend
  add_library(skippy_api INTERFACE)
  add_library(Skippy::Api ALIAS skippy_api)
  target_link_libraries(skippy_api INTERFACE Skippy::Core Skippy::Llama)
endif()

option(SKIPPY_API_BUILD_TESTS "Build Skippy API tests" OFF)

if(SKIPPY_API_BUILD_TESTS)
  include(FetchContent)
  enable_testing()
  find_package(Threads REQUIRED)

  if(NOT TARGET GTest::gmock_main)
    FetchContent_Declare(
            googletest
            GIT_REPOSITORY https://github.com/google/googletest.git
            GIT_TAG v1.18.0
            GIT_SHALLOW TRUE
        )
    set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
    FetchContent_MakeAvailable(googletest)
  endif()

  if(NOT TARGET rapidcheck)
    FetchContent_Declare(
            rapidcheck
            GIT_REPOSITORY https://github.com/emil-e/rapidcheck.git
            # The repository publishes no tags; the pin is the master tip.
            GIT_TAG 2c3c4365aca21ef4e612768fdc95b1ce8b39a651
            GIT_SHALLOW TRUE
        )
    set(RAPIDCHECK_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    FetchContent_MakeAvailable(rapidcheck)
    # The GoogleTest integration lives in an extras directory with its own
    # target; googletest is already available above.
    if(NOT TARGET rapidcheck_gtest)
      add_subdirectory(${rapidcheck_SOURCE_DIR}/extras/gtest
          ${CMAKE_CURRENT_BINARY_DIR}/rapidcheck-gtest)
    endif()
  endif()

  add_executable(skippy_api_tests
      tests/runtime_test.cpp
      tests/pooling_test.cpp
      tests/selector_test.cpp
      tests/batch_test.cpp
      tests/normalize_test.cpp
      tests/selected_log_probs_test.cpp
      tests/host_experts_test.cpp
      tests/argmax_sampling_test.cpp
      tests/sampling_policy_test.cpp
      tests/model_load_config_test.cpp
      tests/chat_sampling_test.cpp
      tests/chat_parser_registry_test.cpp
      tests/verify_rollback_test.cpp
      tests/workload_test.cpp
      tests/rerank_template_test.cpp
      tests/rerank_prompt_test.cpp
      tests/rerank_test.cpp
      tests/embed_test.cpp
      tests/encode_test.cpp
      tests/types_test.cpp
      tests/stage_plan_test.cpp
      tests/execution_contract_test.cpp
      tests/stage_execution_test.cpp
    tests/family_test.cpp
    tests/stage_chain_test.cpp
      tests/stage_load_test.cpp
      tests/workload_profile_test.cpp
      tests/borrow_stress_test.cpp
      tests/inventory_parser_test.cpp
      tests/range_collect_fallback_test.cpp
      tests/range_collect_test.cpp
      tests/state_wire_test.cpp
      tests/type_contracts_test.cpp
      tests/toolchain_test.cpp
      tests/probe_arguments_test.cpp
      tests/properties_test.cpp
      tests/native_message_test.cpp
      tests/rules_consistency_test.cpp
      tests/logit_math_test.cpp
      tests/logprobs_test.cpp
      tests/signals_test.cpp
      tests/task_pool_test.cpp
      tests/asr_test.cpp
      tests/clef_test.cpp
      tests/events_test.cpp
      tests/laya_test.cpp
      tests/model_package_test.cpp
      tests/ngram_cache_test.cpp
      tests/receipts_draw_test.cpp
      tests/receipts_layers_test.cpp
      tests/receipts_replay_test.cpp
      tests/receipts_values_test.cpp
      tests/session_state_test.cpp
      tests/kv_page_test.cpp
      tests/verify_window_test.cpp
      tests/vocab_test.cpp
      tests/system_one_test.cpp
      tests/receipts_digest_test.cpp
      tests/tracing_test.cpp
      tests/checkpoint_pool_test.cpp
      tests/activation_layout_test.cpp
      tests/mtp_draft_test.cpp
      fuzz/native_free_row_size.cpp
  )
  target_compile_options(skippy_api_tests PRIVATE -Wall -Wextra -Wpedantic -Werror)
  target_compile_definitions(skippy_api_tests
    PRIVATE
      SKIPPY_API_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}"
  )
  target_link_libraries(skippy_api_tests
        PRIVATE
            Skippy::Core
            GTest::gmock_main
            rapidcheck
            rapidcheck_gtest
            Threads::Threads
    )
  include(GoogleTest)
  gtest_discover_tests(skippy_api_tests)

  if(SKIPPY_BUILD_LLAMA)
    target_compile_definitions(skippy_api_tests PRIVATE SKIPPY_HAS_LAYA=1)
    target_link_libraries(skippy_api_tests PRIVATE Skippy::Laya)
    add_executable(skippy_api_llama_tests
        tests/workloads_test.cpp
        tests/context_logprobs_test.cpp
        tests/receipts_llama_test.cpp
        tests/state_llama_test.cpp
        tests/chat_sampling_llama_test.cpp
        tests/events_llama_test.cpp
        tests/stage_execution_llama_test.cpp
        tests/mtp_llama_test.cpp
    )
    target_include_directories(skippy_api_llama_tests PRIVATE
        "${SKIPPY_LLAMA_SOURCE_DIR}/ggml/src")
    target_compile_options(skippy_api_llama_tests PRIVATE
        -Wall -Wextra -Wpedantic -Werror
        $<$<CXX_COMPILER_ID:GNU>:-Wno-missing-field-initializers>)
    target_link_libraries(skippy_api_llama_tests
        PRIVATE
            Skippy::Api
            GTest::gmock_main
            Threads::Threads
    )
    gtest_discover_tests(skippy_api_llama_tests)
  endif()
endif()

option(SKIPPY_API_BUILD_FUZZERS "Build Skippy API libFuzzer targets (clang only)" OFF)

if(SKIPPY_API_BUILD_FUZZERS)
  if(NOT CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    message(STATUS "skippy_api fuzzers: clang-only, skipping on ${CMAKE_CXX_COMPILER_ID}")
  else()
    foreach(fuzz_target fuzz_inventory fuzz_arena_slice fuzz_stage_plan_chain)
      add_executable(${fuzz_target} fuzz/${fuzz_target}.cpp fuzz/native_free_row_size.cpp)
      target_link_libraries(${fuzz_target} PRIVATE Skippy::Core)
      target_compile_options(${fuzz_target} PRIVATE -fsanitize=fuzzer,address,undefined
          -fno-omit-frame-pointer -g)
      target_link_options(${fuzz_target} PRIVATE -fsanitize=fuzzer,address,undefined
          -fno-omit-frame-pointer)
    endforeach()
  endif()
endif()

option(SKIPPY_API_BUILD_BENCHMARKS "Build Skippy API benchmarks" OFF)

if(SKIPPY_API_BUILD_BENCHMARKS)
  include(FetchContent)

  set(BENCHMARK_ENABLE_TESTING OFF CACHE BOOL "" FORCE)
  set(BENCHMARK_ENABLE_INSTALL OFF CACHE BOOL "" FORCE)

  FetchContent_Declare(
        googlebenchmark
        GIT_REPOSITORY https://github.com/google/benchmark.git
        GIT_TAG v1.10.0
        GIT_SHALLOW TRUE
    )
  FetchContent_MakeAvailable(googlebenchmark)
  # benchmark.h probes __COUNTER__ at preprocessing time; Homebrew LLVM 23
  # calls that a C2y extension and the dependency's own -pedantic-errors
  # turns the pedantry into an error. Scoped to the dependency only.
  if(TARGET benchmark)
    target_compile_options(benchmark PRIVATE -Wno-c2y-extensions)
  endif()
  if(TARGET benchmark_main)
    target_compile_options(benchmark_main PRIVATE -Wno-c2y-extensions)
  endif()

  add_executable(skippy_api_benchmarks
        benchmarks/embedding_benchmark.cpp
        benchmarks/logit_math_benchmark.cpp
    )
  target_compile_options(skippy_api_benchmarks PRIVATE -Wall -Wextra -Wpedantic -Werror)
  target_link_libraries(skippy_api_benchmarks
        PRIVATE Skippy::Core benchmark::benchmark_main
    )

  # Old C ABI (skippy.h) against the facade, in one process on one llama build.
  # Needs the backend, since the C ABI lives inside the llama target.
  option(SKIPPY_API_BUILD_FFI_BENCHMARKS
      "Build the old C ABI vs skippy_api benchmark (requires the llama backend)" OFF)

  if(SKIPPY_API_BUILD_FFI_BENCHMARKS)
    if(NOT SKIPPY_BUILD_LLAMA)
      message(FATAL_ERROR
        "SKIPPY_API_BUILD_FFI_BENCHMARKS needs SKIPPY_BUILD_LLAMA=ON")
    endif()

    add_executable(skippy_api_ffi_benchmarks
        benchmarks/ffi_vs_api_benchmark.cpp
        benchmarks/stage_plan_benchmark.cpp
        benchmarks/argmax_benchmark.cpp
        benchmarks/ngram_cache_benchmark.cpp
      )
    target_compile_options(skippy_api_ffi_benchmarks PRIVATE -Wall -Wextra -Wpedantic -Werror)
    target_include_directories(skippy_api_ffi_benchmarks PRIVATE
        "${SKIPPY_LLAMA_SOURCE_DIR}/include"
        "${SKIPPY_LLAMA_SOURCE_DIR}/common"
      )
    target_link_libraries(skippy_api_ffi_benchmarks
        PRIVATE Skippy::Api benchmark::benchmark
      )
    if(NOT SKIPPY_PREBUILT_LLAMA)
      add_executable(skippy_flash_attn_rows_perf
          benchmarks/flash_attn_rows_perf.cpp
        )
      target_compile_features(skippy_flash_attn_rows_perf PRIVATE cxx_std_23)
      target_compile_options(skippy_flash_attn_rows_perf PRIVATE -Wall -Wextra -Wpedantic -Werror)
      target_include_directories(skippy_flash_attn_rows_perf PRIVATE
          "${SKIPPY_LLAMA_SOURCE_DIR}/ggml/include"
        )
      target_link_libraries(skippy_flash_attn_rows_perf PRIVATE ggml)
    endif()
  endif()
endif()

option(SKIPPY_API_BUILD_PLANNER_PROBE
  "Build the stage planner probe (needs SKIPPY_BUILD_LLAMA)" OFF)

if(SKIPPY_API_BUILD_PLANNER_PROBE)
  if(NOT SKIPPY_BUILD_LLAMA)
    message(FATAL_ERROR "SKIPPY_API_BUILD_PLANNER_PROBE needs SKIPPY_BUILD_LLAMA=ON")
  endif()
  add_executable(skippy_api_planner_probe tools/gguf_planner_probe.cpp)
  target_link_libraries(skippy_api_planner_probe PRIVATE Skippy::Api)
  target_compile_options(skippy_api_planner_probe PRIVATE -Wall -Wextra -Wpedantic -Werror)

  add_executable(skippy_api_stage_pipeline_probe tools/stage_pipeline_probe.cpp)
  add_executable(skippy_api_staged_probe tools/staged_model_probe.cpp)
  add_executable(skippy_api_stage_chain_probe tools/stage_chain_probe.cpp)
  target_compile_options(skippy_api_stage_chain_probe PRIVATE -Wall -Wextra -Wpedantic -Werror)
  target_link_libraries(skippy_api_stage_chain_probe PRIVATE Skippy::Api)
  target_compile_options(skippy_api_staged_probe PRIVATE -Wall -Wextra -Wpedantic -Werror)
  target_link_libraries(skippy_api_staged_probe PRIVATE Skippy::Api)
  target_link_libraries(skippy_api_stage_pipeline_probe PRIVATE Skippy::Api)
  target_compile_options(skippy_api_stage_pipeline_probe PRIVATE -Wall -Wextra -Wpedantic -Werror)
endif()

# The .clang-format file in this directory is the authoritative style. The
# binary is whatever `clang-format` the build finds first on PATH; the check
# targets echo its version so a disagreement between machines is visible in
# the log instead of a mystery wrap diff.
find_program(SKIPPY_CLANG_FORMAT_EXE NAMES clang-format)

if(PROJECT_IS_TOP_LEVEL AND SKIPPY_CLANG_FORMAT_EXE)
  file(GLOB_RECURSE SKIPPY_FORMAT_SOURCES CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/include/*.h"
    "${CMAKE_CURRENT_SOURCE_DIR}/include/*.hpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/*.h"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/*.hpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/*.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/*.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/benchmarks/*.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/tools/*.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/tools/*.h"
    # The plugin sources had the same gap tools/ did: unformatted until
    # someone noticed. Fixtures under tidy/test are FileCheck-pinned test
    # data: their CONFIG/CHECK lines anchor columns, so reformatting them
    # breaks the fixture suite; they stay outside the glob.
    "${CMAKE_CURRENT_SOURCE_DIR}/tidy/checks/*.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/tidy/checks/*.h"
    "${CMAKE_CURRENT_SOURCE_DIR}/fuzz/*.cpp"
    # The bridge lives in the Rust crate but formats under the same
    # authority; without this it drifts until someone formats it by hand.
    "${CMAKE_CURRENT_SOURCE_DIR}/../skippy-api-rs/skippy-sys/cpp/*.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/../skippy-api-rs/skippy-sys/cpp/*.h"
  )

  add_custom_target(format
    COMMAND "${SKIPPY_CLANG_FORMAT_EXE}" --version
    COMMAND "${SKIPPY_CLANG_FORMAT_EXE}" -i ${SKIPPY_FORMAT_SOURCES}
    COMMENT "clang-format: rewriting sources"
    VERBATIM)

  add_custom_target(format-check
    COMMAND "${SKIPPY_CLANG_FORMAT_EXE}" --version
    COMMAND "${SKIPPY_CLANG_FORMAT_EXE}" --dry-run --Werror ${SKIPPY_FORMAT_SOURCES}
    COMMENT "clang-format: checking sources"
    VERBATIM)
endif()
# Every .cpp under this tree belongs to some target. A file outside every
# target is how benchmarks/stage_plan_benchmark.cpp carried a syntax error for
# a week: no gate built it, nothing failed (TYPE-RULES §6: an optional target
# is optional to run, never to build). Fixtures under tidy/test are
# FileCheck-pinned data, not compiled sources, and verification/ holds C
# harnesses, so neither is globbed. Adding a target means adding its name to
# this list: the failure mode of forgetting is loud (its files read as
# orphans), never silent.
if(PROJECT_IS_TOP_LEVEL)
  set(skippy_guard_targets
    skippy_core skippy_laya skippy_llama skippy_api_tests skippy_api_llama_tests
    fuzz_inventory fuzz_arena_slice fuzz_stage_plan_chain
    skippy_api_benchmarks skippy_api_ffi_benchmarks skippy_flash_attn_rows_perf
    skippy_api_planner_probe skippy_api_stage_pipeline_probe
    skippy_api_staged_probe skippy_api_stage_chain_probe)
  set(skippy_guard_known "")
  foreach(skippy_guard_target IN LISTS skippy_guard_targets)
    if(TARGET ${skippy_guard_target})
      get_target_property(skippy_guard_sources ${skippy_guard_target} SOURCES)
      if(skippy_guard_sources)
        list(APPEND skippy_guard_known ${skippy_guard_sources})
      endif()
    endif()
  endforeach()
  # SOURCES speaks the relative spelling the add_*() calls used, so the glob
  # must too or nothing ever matches. Each directory is globbed only when the
  # option that owns its targets is on in THIS configure: a fuzz orphan must
  # fire in the fuzz tree, not in the llama tree where fuzzers are off.
  set(skippy_guard_globs "src/*.cpp")
  if(SKIPPY_API_BUILD_TESTS)
    list(APPEND skippy_guard_globs "tests/*.cpp")
  endif()
  if(SKIPPY_API_BUILD_FUZZERS)
    list(APPEND skippy_guard_globs "fuzz/*.cpp")
  endif()
  if(SKIPPY_API_BUILD_BENCHMARKS AND SKIPPY_API_BUILD_FFI_BENCHMARKS)
    list(APPEND skippy_guard_globs "benchmarks/*.cpp")
  endif()
  if(SKIPPY_API_BUILD_PLANNER_PROBE)
    list(APPEND skippy_guard_globs "tools/*.cpp")
  endif()
  file(GLOB_RECURSE skippy_guard_tree_cpp CONFIGURE_DEPENDS RELATIVE
    "${CMAKE_CURRENT_SOURCE_DIR}" ${skippy_guard_globs})
  if(SKIPPY_PREBUILT_LLAMA)
    list(FILTER skippy_guard_tree_cpp EXCLUDE REGEX "^benchmarks/flash_attn_rows_perf\\.cpp$")
  endif()
  # The llama backend sources are gated on SKIPPY_BUILD_LLAMA like an option:
  # the fuzz tree builds core-only and must not see them as orphans. The
  # platform seam is selected above: only the file this build compiled joins
  # the list, so the other OS's implementation is not an orphan either.
  list(FILTER skippy_guard_tree_cpp EXCLUDE REGEX "^src/(llama|laya|platform)/")
  if(SKIPPY_BUILD_LLAMA)
    file(GLOB_RECURSE skippy_guard_llama_cpp CONFIGURE_DEPENDS RELATIVE
      "${CMAKE_CURRENT_SOURCE_DIR}" "src/llama/*.cpp" "src/laya/*.cpp")
    list(APPEND skippy_guard_tree_cpp ${skippy_guard_llama_cpp})
  else()
    list(FILTER skippy_guard_tree_cpp EXCLUDE REGEX "^tests/(workloads_test|context_logprobs_test|receipts_llama_test|state_llama_test|chat_sampling_llama_test|events_llama_test|stage_execution_llama_test|mtp_llama_test)\\.cpp$")
  endif()
  list(APPEND skippy_guard_tree_cpp ${skippy_platform_sources})
  foreach(skippy_guard_file IN LISTS skippy_guard_tree_cpp)
    if(NOT skippy_guard_file IN_LIST skippy_guard_known)
      list(APPEND skippy_guard_orphans "${skippy_guard_file}")
    endif()
  endforeach()
  if(DEFINED skippy_guard_orphans)
    message(FATAL_ERROR
      "source files outside every target (give them a target or delete them):\n  ${skippy_guard_orphans}")
  endif()
endif()
