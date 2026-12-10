cmake_minimum_required(VERSION 3.16)
project(aether_dsp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_library(aether_dsp SHARED dsp_fast.cpp)
set_target_properties(aether_dsp PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
)

if (MSVC)
    target_compile_options(aether_dsp PRIVATE /O2 /W4)
else()
    target_compile_options(aether_dsp PRIVATE -O3 -Wall -Wextra -fvisibility=hidden)
endif()
