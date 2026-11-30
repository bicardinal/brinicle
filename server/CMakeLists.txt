# Standalone build of brinicle-server. Independent of the Python wheel build
# (the root CMakeLists.txt); both compile the same headers in brinicle/src.
#
#   cmake -S server -B build-server -DCMAKE_BUILD_TYPE=Release
#   cmake --build build-server -j
cmake_minimum_required(VERSION 3.18)
project(brinicle_server LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if (NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# SIMD in operations.h is chosen at compile time. The default targets
# x86-64-v3 (AVX2 + FMA, nearly every x86 server since ~2015) so the binary
# runs on hosts other than the build machine. Use "native" for a local build
# or "x86-64-v4" for an AVX-512 build.
set(BRINICLE_MARCH "x86-64-v3" CACHE STRING "-march value for brinicle-server")

find_package(OpenMP REQUIRED)
find_package(Threads REQUIRED)

add_executable(brinicle-server main.cpp cpu_check.cpp)
target_include_directories(brinicle-server PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/../brinicle/src
  ${CMAKE_CURRENT_SOURCE_DIR}/third_party
)
target_compile_options(brinicle-server PRIVATE -O3 -DNDEBUG -funroll-loops)
if (BRINICLE_MARCH)
  target_compile_options(brinicle-server PRIVATE -march=${BRINICLE_MARCH})
endif()

# cpu_check.cpp tells the user, instead of crashing with SIGILL, when the CPU
# lacks the instruction set above. It must itself run on any x86-64 CPU, so it
# is compiled for the baseline (this -march comes after the target's and wins).
if (BRINICLE_MARCH MATCHES "^x86-64-v[234]$")
  string(TOUPPER "${BRINICLE_MARCH}" _level)
  string(REPLACE "-" "_" _level "${_level}")
  set_source_files_properties(cpu_check.cpp PROPERTIES
    COMPILE_OPTIONS "-march=x86-64"
    COMPILE_DEFINITIONS "BRINICLE_REQUIRE_${_level}")
endif()
target_link_libraries(brinicle-server PRIVATE OpenMP::OpenMP_CXX Threads::Threads)

install(TARGETS brinicle-server RUNTIME DESTINATION bin)
