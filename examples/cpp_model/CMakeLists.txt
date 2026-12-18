# Build the friction factor into a shared library for honeycomb_uq.CppModel:
#   cmake -S examples/cpp_model -B build-colebrook -DSPARROW_ROOT=/path/to/Sparrow -DPython3_EXECUTABLE=$(which python)
#   cmake --build build-colebrook
cmake_minimum_required(VERSION 3.16)
project(colebrook CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# SPARROW: an installed package, or a checkout given as SPARROW_ROOT (the folder holding include/otinum).
find_package(otinum CONFIG QUIET)
if(NOT TARGET oti::otinum)
  set(SPARROW_ROOT "$ENV{SPARROW_ROOT}" CACHE PATH "SPARROW checkout")
  find_path(OTINUM_INCLUDE otinum/otinum.hpp HINTS "${SPARROW_ROOT}/include")
  if(NOT OTINUM_INCLUDE)
    message(FATAL_ERROR "SPARROW not found: install it, or pass -DSPARROW_ROOT=/path/to/Sparrow")
  endif()
  add_library(oti::otinum INTERFACE IMPORTED)
  set_target_properties(oti::otinum PROPERTIES INTERFACE_INCLUDE_DIRECTORIES "${OTINUM_INCLUDE}")
endif()

# Honeycomb UQ's headers, from the Python package that will load the library.
find_package(Python3 COMPONENTS Interpreter REQUIRED)
execute_process(COMMAND "${Python3_EXECUTABLE}" -c "import honeycomb_uq; print(honeycomb_uq.include_dir())"
                OUTPUT_VARIABLE HONEYCOMB_INCLUDE OUTPUT_STRIP_TRAILING_WHITESPACE RESULT_VARIABLE found)
if(NOT found EQUAL 0)
  message(FATAL_ERROR "honeycomb_uq not importable by ${Python3_EXECUTABLE}")
endif()

add_library(colebrook SHARED module.cpp)
target_include_directories(colebrook PRIVATE "${HONEYCOMB_INCLUDE}")
target_link_libraries(colebrook PRIVATE oti::otinum)
set_target_properties(colebrook PROPERTIES CXX_VISIBILITY_PRESET hidden)
target_compile_options(colebrook PRIVATE $<$<CXX_COMPILER_ID:GNU>:-Wno-psabi>)
