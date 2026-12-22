cmake_minimum_required(VERSION 3.16)
project(honeycomb_uq VERSION 0.1.0 LANGUAGES CXX)
option(SROM_BUILD_PYTHON "Build the CPython extension" ON)
option(SROM_BUILD_TESTS "Build C++ correctness checks" ON)
set(SPARROW_ROOT "" CACHE PATH "External SPARROW source/install prefix")

find_package(otinum CONFIG QUIET)
if(NOT TARGET oti::otinum)
  find_path(SPARROW_INCLUDE_DIR otinum/otinum.hpp
    HINTS "${SPARROW_ROOT}/include" "$ENV{SPARROW_ROOT}/include")
  if(NOT SPARROW_INCLUDE_DIR)
    message(FATAL_ERROR "SPARROW not found. Set SPARROW_ROOT or CMAKE_PREFIX_PATH.")
  endif()
  add_library(srom_sparrow INTERFACE)
  target_include_directories(srom_sparrow INTERFACE "${SPARROW_INCLUDE_DIR}")
  add_library(oti::otinum ALIAS srom_sparrow)
endif()

add_library(honeycomb_uq INTERFACE)
add_library(honeycomb::uq ALIAS honeycomb_uq)
target_compile_features(honeycomb_uq INTERFACE cxx_std_17)
target_include_directories(honeycomb_uq INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(honeycomb_uq INTERFACE oti::otinum)
target_compile_options(honeycomb_uq INTERFACE
  $<$<CXX_COMPILER_ID:GNU>:-Wno-psabi>
  $<$<CXX_COMPILER_ID:Clang,AppleClang>:-fbracket-depth=65536>)

if(SROM_BUILD_PYTHON)
  find_package(Threads REQUIRED)
  if(CMAKE_VERSION VERSION_LESS 3.18)
    find_package(Python3 COMPONENTS Interpreter Development REQUIRED)
  else()
    find_package(Python3 COMPONENTS Interpreter Development.Module REQUIRED)
  endif()
  Python3_add_library(_core MODULE src/python_module.cpp)
  execute_process(COMMAND "${Python3_EXECUTABLE}" -c
    "import sysconfig; print(sysconfig.get_config_var('EXT_SUFFIX'))"
    OUTPUT_VARIABLE SROM_EXTENSION_SUFFIX OUTPUT_STRIP_TRAILING_WHITESPACE)
  set_target_properties(_core PROPERTIES SUFFIX "${SROM_EXTENSION_SUFFIX}")
  target_link_libraries(_core PRIVATE honeycomb_uq Threads::Threads)
  if(DEFINED SROM_PYTHON_OUTPUT_DIR)
    set_target_properties(_core PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${SROM_PYTHON_OUTPUT_DIR}")
  endif()
  install(TARGETS _core LIBRARY DESTINATION honeycomb_uq)

  # Each time a module is linked, name the SPARROW commit it was built with in a file beside it (tools/build_info.py).
  # A function, not one command here: CMake attaches it only from the folder that defines the module.
  function(honeycomb_build_info module)
    add_custom_command(TARGET ${module} POST_BUILD VERBATIM COMMAND "${Python3_EXECUTABLE}"
      "${PROJECT_SOURCE_DIR}/tools/build_info.py" "$<TARGET_FILE:${module}>"
      "$<TARGET_PROPERTY:oti::otinum,INTERFACE_INCLUDE_DIRECTORIES>")
  endfunction()
  honeycomb_build_info(_core)
endif()

if(SROM_BUILD_TESTS)
  enable_testing()
  add_executable(test_core tests/test_core.cpp)
  target_link_libraries(test_core PRIVATE honeycomb_uq)
  add_test(NAME core COMMAND test_core)
  find_package(Threads REQUIRED)
  add_executable(test_prepared_core tests/test_prepared_core.cpp)
  target_link_libraries(test_prepared_core PRIVATE honeycomb_uq Threads::Threads)
  add_test(NAME prepared_core COMMAND test_prepared_core)
endif()

option(SROM_BUILD_BENCHMARKS "Build benchmark model applications (those present under benchmarks/)" ON)
if(SROM_BUILD_BENCHMARKS)
  # fresh: the fresh held-out battery (2026-11-10)
  foreach(app implicit_system thermal_fin ridge convergence fresh borehole vlse)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/benchmarks/${app}/CMakeLists.txt")
      add_subdirectory(benchmarks/${app})
    endif()
  endforeach()
endif()
