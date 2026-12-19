cmake_minimum_required(VERSION 3.20)
project(GlassCortexWasm LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_executable(glass-cortex-wasm run_glasscortex.c bindings.cpp)
target_include_directories(glass-cortex-wasm PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})

set_target_properties(glass-cortex-wasm PROPERTIES
    OUTPUT_NAME "glass-cortex"
    SUFFIX ".js"
)

target_link_options(glass-cortex-wasm PRIVATE
    "-sMODULARIZE=1"
    "-sEXPORT_NAME=createGlassCortexModule"
    "-sEXPORT_ES6=1"
    "-sENVIRONMENT=web,worker,node"
    "-sALLOW_MEMORY_GROWTH=1"
    "-sASSERTIONS=1"
    "-sEXPORTED_RUNTIME_METHODS=HEAPU8"
    "-sEXPORTED_FUNCTIONS=['_malloc','_free']"
    "--bind"
)