cmake_minimum_required(VERSION 3.20)
project(wisteria CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)   # lets editors (VS Code / clangd) understand the code
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

if(MSVC)
  add_compile_options(/W4)
else()
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

# No -march=native: the binary must run on any x86-64 CPU. SIMD kernels are
# compiled separately (below) and chosen at run time. No -ffast-math either: it
# would let the compiler reorder sums and break our bit-exact tests.

add_library(wisteria_core
  src/mmap_file.cpp
  src/gguf.cpp
  src/gguf_writer.cpp
  src/quant.cpp
  src/kernels.cpp
  src/kernels_avx2.cpp
  src/kernels_avxvnni.cpp
  src/thread_pool.cpp
  src/ops.cpp
  src/kv_cache.cpp
  src/sampler.cpp
  src/model.cpp
  src/session.cpp
  src/drafter.cpp
  src/chat.cpp
  src/commands.cpp
  src/lessons.cpp
  src/http.cpp
  src/unicode.cpp
  src/tokenizer.cpp
  src/platform.cpp
  src/ollama.cpp
  src/model_choice.cpp
)
# Quantized files must be bit-identical to ggml's, so never fuse a*b+c here.
if(NOT MSVC)
  set_source_files_properties(src/quant.cpp PROPERTIES COMPILE_OPTIONS -ffp-contract=off)
  # Only these two files may use newer instructions; they run after a CPU check.
  if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64|amd64")
    set(AVX2_FLAGS -mavx2 -mfma -mf16c -ffp-contract=off)
    set_source_files_properties(src/kernels_avx2.cpp PROPERTIES COMPILE_OPTIONS "${AVX2_FLAGS}")
    set_source_files_properties(src/kernels_avxvnni.cpp PROPERTIES COMPILE_OPTIONS "${AVX2_FLAGS};-mavxvnni")
  endif()
endif()
if(WIN32)
  target_link_libraries(wisteria_core PUBLIC shell32 ws2_32)   # CommandLineToArgvW; sockets
endif()
find_package(Threads REQUIRED)
target_link_libraries(wisteria_core PUBLIC Threads::Threads)
target_include_directories(wisteria_core PUBLIC src)

add_executable(wisteria-inspect tools/inspect.cpp)
target_link_libraries(wisteria-inspect PRIVATE wisteria_core)

add_executable(wisteria-run tools/run.cpp)
target_link_libraries(wisteria-run PRIVATE wisteria_core)

add_executable(wisteria-tokenize tools/tokenize.cpp)
target_link_libraries(wisteria-tokenize PRIVATE wisteria_core)

add_executable(wisteria-quantize tools/quantize.cpp)
target_link_libraries(wisteria-quantize PRIVATE wisteria_core)

add_executable(wisteria-perplexity tools/perplexity.cpp)
target_link_libraries(wisteria-perplexity PRIVATE wisteria_core)

add_executable(wisteria-bench tools/bench.cpp)
target_link_libraries(wisteria-bench PRIVATE wisteria_core)

add_executable(wisteria-serve tools/serve.cpp)
target_link_libraries(wisteria-serve PRIVATE wisteria_core)

# C++ unit tests:  ctest --test-dir build --output-on-failure
enable_testing()
add_executable(test-sampler tests/test_sampler.cpp)
target_link_libraries(test-sampler PRIVATE wisteria_core)
add_test(NAME sampler COMMAND test-sampler)
add_executable(test-lessons tests/test_lessons.cpp)
target_link_libraries(test-lessons PRIVATE wisteria_core)
add_test(NAME lessons COMMAND test-lessons)
add_executable(test-model-choice tests/test_model_choice.cpp)
target_link_libraries(test-model-choice PRIVATE wisteria_core)
add_test(NAME model_choice COMMAND test-model-choice)
add_executable(test-quant tests/test_quant.cpp)
target_link_libraries(test-quant PRIVATE wisteria_core)
add_test(NAME quant COMMAND test-quant ${CMAKE_SOURCE_DIR}/tests/data/kquant_golden.bin)
add_executable(test-kernels tests/test_kernels.cpp)
target_link_libraries(test-kernels PRIVATE wisteria_core)
add_test(NAME kernels COMMAND test-kernels)
add_executable(test-kv-cache tests/test_kv_cache.cpp)
target_link_libraries(test-kv-cache PRIVATE wisteria_core)
add_test(NAME kv_cache COMMAND test-kv-cache ${CMAKE_SOURCE_DIR}/models/smollm2-135m-f32.gguf)
add_test(NAME kv_cache_q8_0 COMMAND test-kv-cache ${CMAKE_SOURCE_DIR}/models/smollm2-135m-q8_0.gguf)

add_executable(test-session tests/test_session.cpp)
target_link_libraries(test-session PRIVATE wisteria_core)
add_test(NAME session COMMAND test-session ${CMAKE_SOURCE_DIR}/models/smollm2-135m-q8_0.gguf)

add_executable(test-speculative tests/test_speculative.cpp)
target_link_libraries(test-speculative PRIVATE wisteria_core)
add_test(NAME speculative COMMAND test-speculative ${CMAKE_SOURCE_DIR}/models/smollm2-135m-q8_0.gguf
         ${CMAKE_SOURCE_DIR}/models/smollm2-135m-q4_0.gguf)

# MinGW: link the C++ runtime statically so the .exe runs outside the MSYS2 shell.
if(MINGW)
  foreach(t wisteria-inspect wisteria-run wisteria-tokenize wisteria-quantize wisteria-perplexity wisteria-bench wisteria-serve
            test-sampler test-quant test-kernels test-kv-cache test-session test-speculative)
    target_link_options(${t} PRIVATE -static)
  endforeach()
endif()
