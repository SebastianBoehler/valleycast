cmake_minimum_required(VERSION 3.24)
project(valleycast_engine CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
# -O2 and no -ffast-math: floating-point semantics must match numpy/LightGBM for parity.
set(CMAKE_CXX_FLAGS_RELEASE "-O2 -mcpu=native")

find_package(Python 3.12 COMPONENTS Interpreter Development.Module REQUIRED)
execute_process(COMMAND ${Python_EXECUTABLE} -m pybind11 --cmakedir OUTPUT_VARIABLE pybind11_DIR
                OUTPUT_STRIP_TRAILING_WHITESPACE)
find_package(pybind11 CONFIG REQUIRED)

pybind11_add_module(vcengine src/bindings.cpp)
target_include_directories(vcengine PRIVATE include)

add_executable(vc_bench src/bench.cpp)
target_include_directories(vc_bench PRIVATE include)
