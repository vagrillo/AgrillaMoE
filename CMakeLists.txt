cmake_minimum_required(VERSION 3.14...3.28)
project(AgrillaMoE VERSION 1.1.0 LANGUAGES C CXX)

# AgrillaMoE — server di inferenza dedicato a Qwen3.6-35B-A3B (GGUF Unsloth)
# basato sul fork llama.cpp "moe-expansion" (github.com/vagrillo/llama.cpp).
#
# Collega la libreria llama-server-impl del fork e aggiunge:
#   - selezione interattiva del quant Unsloth (proposta in base alla VRAM)
#   - download automatico via CLI `hf` quando il modello manca
#   - profilo MoE-expansion di default del benchmark RUN1209 (Q8_0, GPQA-D 84.34%)
#   - bind di default 127.0.0.1:8071 e apertura automatica del browser

# ---- individua l'albero llama.cpp (fork moe-expansion) ----
set(AGRILLA_LLAMA_DIR "" CACHE PATH "Cartella del fork llama.cpp (branch moe-expansion)")
if(NOT AGRILLA_LLAMA_DIR)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../repo/tools/server/CMakeLists.txt")
        set(AGRILLA_LLAMA_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../repo")
    elseif(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/llama.cpp/tools/server/CMakeLists.txt")
        set(AGRILLA_LLAMA_DIR "${CMAKE_CURRENT_SOURCE_DIR}/llama.cpp")
    else()
        message(FATAL_ERROR
            "llama.cpp (branch moe-expansion) non trovato. Esegui ./bootstrap-llama.sh nella cartella AgrillaMoE, oppure passa -DAGRILLA_LLAMA_DIR=/percorso/di/llama.cpp")
    endif()
endif()
message(STATUS "AgrillaMoE: uso llama.cpp da ${AGRILLA_LLAMA_DIR}")

# ---- default di build (overridabili da riga di comando: niente FORCE) ----
if(NOT DEFINED BUILD_SHARED_LIBS)
    set(BUILD_SHARED_LIBS OFF CACHE BOOL "build statico")
endif()
if(NOT DEFINED GGML_CUDA)
    if(APPLE)
        set(GGML_CUDA OFF CACHE BOOL "su macOS si usa Metal")
    else()
        set(GGML_CUDA ON CACHE BOOL "backend CUDA")
    endif()
endif()
if(NOT DEFINED GGML_STATIC)
    set(GGML_STATIC ON CACHE BOOL "link statico cudart/cublas")
endif()
if(NOT DEFINED GGML_BACKEND_DL)
    set(GGML_BACKEND_DL OFF CACHE BOOL "backend incorporati")
endif()
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES "native" CACHE STRING "arch CUDA (es. 61, 75;86, native)")
endif()
if(NOT DEFINED CMAKE_CUDA_RUNTIME_LIBRARY)
    set(CMAKE_CUDA_RUNTIME_LIBRARY Static CACHE STRING "cudart statico")
endif()
if(NOT DEFINED LLAMA_CURL)
    set(LLAMA_CURL OFF CACHE BOOL "niente dipendenza libcurl")
endif()
if(NOT DEFINED LLAMA_OPENSSL)
    set(LLAMA_OPENSSL OFF CACHE BOOL "niente dipendenza openssl")
endif()
if(NOT DEFINED LLAMA_BUILD_IS_DEV)
    set(LLAMA_BUILD_IS_DEV OFF CACHE BOOL "release")
endif()
if(NOT DEFINED LLAMA_BUILD_COMMON)
    set(LLAMA_BUILD_COMMON ON CACHE BOOL "")
endif()
if(NOT DEFINED LLAMA_BUILD_TOOLS)
    set(LLAMA_BUILD_TOOLS ON CACHE BOOL "")
endif()
if(NOT DEFINED LLAMA_BUILD_SERVER)
    set(LLAMA_BUILD_SERVER ON CACHE BOOL "")
endif()
if(NOT DEFINED LLAMA_BUILD_TESTS)
    set(LLAMA_BUILD_TESTS OFF CACHE BOOL "")
endif()
if(NOT DEFINED LLAMA_BUILD_EXAMPLES)
    set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "")
endif()
if(NOT DEFINED LLAMA_BUILD_APP)
    set(LLAMA_BUILD_APP OFF CACHE BOOL "")
endif()
if(NOT DEFINED CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()
if(MSVC AND NOT DEFINED CMAKE_MSVC_RUNTIME_LIBRARY)
    set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded" CACHE STRING "runtime MT statico")
endif()

# ---- fork overlay: the checkout is never modified. cmake/AgrillaForkOverlay.cmake
#      copies it into the build directory and applies the anchored edits of the MoE
#      extensions (liquid expansion, layer looping); the configure step fails with
#      the edit name if the fork moved away from an anchor
include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/AgrillaForkOverlay.cmake")
agrilla_fork_overlay("${AGRILLA_LLAMA_DIR}" "${CMAKE_BINARY_DIR}/llama.cpp-agrilla" AGRILLA_OVERLAY_DIR)

# build info of the fork (the overlay carries no .git): commit and build number
# come from the original checkout, so --version keeps naming the fork revision
if (NOT DEFINED LLAMA_BUILD_COMMIT)
    execute_process(COMMAND git -C "${AGRILLA_LLAMA_DIR}" rev-parse --short HEAD
            OUTPUT_VARIABLE agrilla_fork_commit ERROR_QUIET OUTPUT_STRIP_TRAILING_WHITESPACE)
    if (agrilla_fork_commit)
        set(LLAMA_BUILD_COMMIT "${agrilla_fork_commit}" CACHE STRING "llama: commit hash")
    endif()
endif()
if (NOT DEFINED LLAMA_BUILD_NUMBER)
    execute_process(COMMAND git -C "${AGRILLA_LLAMA_DIR}" rev-list --count HEAD
            OUTPUT_VARIABLE agrilla_fork_count ERROR_QUIET OUTPUT_STRIP_TRAILING_WHITESPACE)
    if (agrilla_fork_count)
        set(LLAMA_BUILD_NUMBER "${agrilla_fork_count}" CACHE STRING "llama: build number")
    endif()
endif()

add_subdirectory("${AGRILLA_OVERLAY_DIR}" llama.cpp EXCLUDE_FROM_ALL)

# the extension module is called from the patched build_moe_ffn / llama-context
if (NOT TARGET llama)
    message(FATAL_ERROR "AgrillaMoE: target llama non trovato nel fork (LLAMA_BUILD_COMMON/LLAMA_STANDALONE)")
endif()
target_sources(llama PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/moe-ext/agrilla-moe-ext.cpp")
target_include_directories(llama PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/moe-ext")

add_executable(agrillamoe src/main.cpp)
target_compile_features(agrillamoe PRIVATE cxx_std_17)
if(MSVC)
    target_compile_options(agrillamoe PRIVATE /utf-8)
endif()
# main.cpp only needs the header-only parts of the module (index names, config structs)
target_include_directories(agrillamoe PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/moe-ext")
target_link_libraries(agrillamoe PRIVATE llama-server-impl)
if(WIN32)
    target_link_libraries(agrillamoe PRIVATE shell32 ws2_32)
endif()

install(TARGETS agrillamoe RUNTIME)

# ---- unit test of the extension module (CPU ggml only, no model needed):
#      cmake --build <build> --target agrillamoe-moe-ext-test && ctest -R moe-ext
enable_testing()
add_executable(agrillamoe-moe-ext-test EXCLUDE_FROM_ALL
    tests/test-moe-ext.cpp
    "${CMAKE_CURRENT_SOURCE_DIR}/moe-ext/agrilla-moe-ext.cpp")
target_compile_features(agrillamoe-moe-ext-test PRIVATE cxx_std_17)
if(MSVC)
    target_compile_options(agrillamoe-moe-ext-test PRIVATE /utf-8)
else()
    target_compile_options(agrillamoe-moe-ext-test PRIVATE -Wall -Wextra -Wno-unused-parameter)
endif()
target_include_directories(agrillamoe-moe-ext-test PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/moe-ext" "${AGRILLA_OVERLAY_DIR}/ggml/include")
target_link_libraries(agrillamoe-moe-ext-test PRIVATE ggml-cpu ggml-base)
add_test(NAME moe-ext COMMAND agrillamoe-moe-ext-test)


# AgrillaMoE: the server-context static lib reads the experts/token mean from moe-ext
if (TARGET server-context)
    target_include_directories(server-context PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/moe-ext")
endif()
