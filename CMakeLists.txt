# CMakeLists.txt
#
# This file is part of NEST GPU.
#
# Copyright (C) 2004 The NEST Initiative
#
# NEST GPU is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 2 of the License, or
# (at your option) any later version.
#
# NEST GPU is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with NEST GPU.  If not, see <http://www.gnu.org/licenses/>

cmake_minimum_required( VERSION 3.31 )

# add cmake modules: for all `include(...)` first look here
list( APPEND CMAKE_MODULE_PATH ${CMAKE_CURRENT_SOURCE_DIR}/cmake )

# Function definitions only; nestgpu_process_cuda_arch() runs before project().
include( ProcessOptions )

# The CUDA architectures are processed before project(), which reads
# CMAKE_CUDA_ARCHITECTURES when it enables CUDA.
set( with-gpu-arch 80 CACHE STRING "Specify the GPU compute architectures: a list such as '80;90', with optional '-real'/'-virtual' suffixes, or 'native', 'all', 'all-major'. Ignored when CMAKE_CUDA_ARCHITECTURES or CUDAARCHS is given [default=80]." )
nestgpu_process_cuda_arch()

# The release number lives in the VERSION file (major.minor.patch, numbers
# only, as project() requires; a pre-release tag goes in with-version-suffix);
# editing it reconfigures.
file( STRINGS "${CMAKE_CURRENT_SOURCE_DIR}/VERSION" nestgpu_version LIMIT_COUNT 1 )
string( STRIP "${nestgpu_version}" nestgpu_version )
if ( NOT nestgpu_version MATCHES "^[0-9]+\\.[0-9]+\\.[0-9]+$" )
  message( FATAL_ERROR "VERSION must hold major.minor.patch (e.g. 2.0.0), not '${nestgpu_version}'." )
endif ()
set_property( DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS VERSION )
project( nestgpu VERSION ${nestgpu_version} LANGUAGES CUDA CXX )
set( CMAKE_CXX_STANDARD 20 )
set( CMAKE_CXX_STANDARD_REQUIRED ON )
# Standard dialect (-std=c++20): the code needs no GNU extensions, and the
# library objects are byte-identical to a -std=gnu++20 build.
set( CMAKE_CXX_EXTENSIONS OFF )
# No C++20 modules are used; with the Ninja and Visual Studio generators,
# scanning for them would add a scan step and flags to every C++ compilation.
set( CMAKE_CXX_SCAN_FOR_MODULES OFF )
set( CMAKE_CUDA_STANDARD 20 )
set( CMAKE_CUDA_STANDARD_REQUIRED ON )

# reverse the search order for lib extensions
set( CMAKE_FIND_LIBRARY_SUFFIXES ".so;.dylib;.a;.lib" )

# 12.0: the first nvcc with C++20, which the CUDA sources are compiled with
# (CMAKE_CUDA_STANDARD 20). CUB, used by the sorting code, ships with the
# toolkit since 11.0.
find_package( CUDAToolkit 12.0 REQUIRED )

# check if the given CMAKE_INSTALL_PREFIX is not empty
if("${CMAKE_INSTALL_PREFIX}" STREQUAL "")
  message( FATAL_ERROR "CMAKE_INSTALL_PREFIX cannot be an empty string")
endif()

# handle relative installation prefixes
if( NOT IS_ABSOLUTE ${CMAKE_INSTALL_PREFIX})
    # convert relative path to absolute path
    get_filename_component(absPath ${CMAKE_INSTALL_PREFIX} ABSOLUTE BASE_DIR ${CMAKE_BINARY_DIR})
    set(CMAKE_INSTALL_PREFIX ${absPath})
    message( STATUS "Relative CMAKE_INSTALL_PREFIX has been converted to absolute path ${CMAKE_INSTALL_PREFIX}")
endif()

################################################################################
##################         All User Defined options           ##################
################################################################################

# select parallelization scheme
# with-gpu-arch is declared before project().
set( with-mpi ON CACHE STRING "Build with MPI parallelization [default=ON]. To use a specific MPI, give its install path." )
set( with-openmp ON CACHE STRING "Build with OpenMP parallelization [default=ON]. To use a specific OpenMP, give its install path." )

# external libraries
# libltdl not yet needed but will be useful for NESTML
set( with-ltdl OFF CACHE STRING "Build with ltdl library [default=OFF]. To use a specific ltdl, give its install path. NEST GPU uses ltdl for dynamic loading of external user modules, which needs the shared runtime (not with with-static-runtime)." )
set( with-libraries OFF CACHE STRING "Link additional libraries [default=OFF]. Give full path. Separate multiple libraries by ';'." )
set( with-includes OFF CACHE STRING "Add additional include paths [default=OFF]. Give full path without '-I'. Separate multiple include paths by ';'." )
set( with-defines OFF CACHE STRING "Additional defines, e.g. '-DXYZ=1' [default=OFF]. Separate multiple defines by ';'." )

# compiler options; explicit compiler flags can be given.
set( with-maxrregcount "55" CACHE STRING "Set the maximum number of registers per thread of CUDA kernels (nvcc --maxrregcount) [default=55]." )
set( with-ptxas-options OFF CACHE STRING "Options passed to ptxas (nvcc --ptxas-options) [default=OFF]. Separate multiple flags by ';'." )
# Per language: the C++ lists go to the C++ compiler, the CUDA lists to nvcc as
# they are (host-compiler flags as one token, -Xcompiler=<flag>: CMake removes
# repeated options, which can break a separate -Xcompiler <flag> pair).
set( with-cxx-optimize ON CACHE STRING "C++ optimization flags [default=ON (uses '-O3;-march=native;-mtune=native')]. When OFF, none are passed. Separate multiple flags by ';'." )
set( with-cuda-optimize ON CACHE STRING "CUDA (nvcc) optimization flags [default=ON (uses '-O3;-Xcompiler=-march=native;-Xcompiler=-mtune=native')]. When OFF, none are passed. Host-compiler flags take '-Xcompiler='. Separate multiple flags by ';'." )
set( with-cxx-warning ON CACHE STRING "C++ warning flags [default=ON (uses '-Wall'; the SAPI library also gets '-Wextra;-pedantic;-Wconversion;-Wsign-conversion;-Wfloat-conversion', its tests '-Wextra;-pedantic')]. When OFF, none are passed, SAPI's included. Separate multiple flags by ';'." )
option( with-sapi-werror "Treat warnings in the SAPI library and its tests as errors, for CI: a newer compiler can add warnings [default=OFF]." OFF )
set( with-cuda-warning ON CACHE STRING "CUDA (nvcc) warning flags [default=ON (uses '-Xcompiler=-Wall')]. When OFF, none are passed. Host-compiler flags take '-Xcompiler='. Separate multiple flags by ';'." )
set( with-cxx-debug OFF CACHE STRING "C++ debug flags [default=OFF; when ON, uses '-g']. Separate multiple flags by ';'." )
set( with-cuda-debug OFF CACHE STRING "CUDA (nvcc) debug flags [default=OFF; when ON, uses '-g;-G']. '-G' turns off device optimization and adds no host debug information (that needs '-g'). Separate multiple flags by ';'." )
option( with-static-runtime "Link the CUDA runtime, cuRAND and the C++ runtime (libstdc++, libgcc) statically; the CUDA driver, MPI, OpenMP and the C library stay shared. libnestgpu.so then exports only its C API (no C++ classes), and with-ltdl cannot be used [default=OFF]." OFF )

# generic build configuration
set( with-version-suffix OFF CACHE STRING "Set a user defined version suffix [default=OFF (no suffix)]." )
option( with-cpp-tests "Compile the C++ SAPI tests [default=OFF]." OFF )

# ON, OFF or an install path: the GUI lists ON and OFF, a path can be typed.
set_property( CACHE with-mpi with-openmp with-ltdl PROPERTY STRINGS ON OFF )

################################################################################
##################                Load includes               ##################
################################################################################

# Before GNUInstallDirs: it can set CMAKE_INSTALL_PREFIX to the virtual
# environment.
include( NestGpuPython )

# These includes publish function names (ProcessOptions is included before
# project()).
include( ConfigureSummary )

include( GNUInstallDirs )
nest_post_process_with_python()

nest_process_with_mpi()
nest_process_with_openmp()

nest_process_with_libltdl()
# with-libraries, with-includes, with-defines and with-static-runtime: usage
# requirements of this target, which the SAPI and CUDA kernel libraries pass
# on (PUBLIC) to every target that links them, so a define reaches every
# compilation of their headers and the runtime choice every final link.
add_library( nestgpu_user_options INTERFACE )
nest_process_with_libraries()
nest_process_with_includes()
nest_process_with_defines()
# Before the targets: CMAKE_CUDA_RUNTIME_LIBRARY initializes their
# CUDA_RUNTIME_LIBRARY property.
nestgpu_process_static_runtime()

nestgpu_process_with_maxrregcount()
nestgpu_process_with_ptxas_options()
nestgpu_process_compiler_flags()

nest_process_version_suffix()

################################################################################
##################           Create version string            ##################
################################################################################

include( VersionInfo )
get_version_info()
message( STATUS "NEST GPU version: ${PROJECT_VERSION} (${NEST_GPU_VERSION_STRING})")

################################################################################
##################        Define Subdirectories here          ##################
################################################################################

# Tests are registered with CTest (testsuite/): ctest in the build directory.
enable_testing()
add_subdirectory( libnestutil )
add_subdirectory( sapi )
add_subdirectory( src )
add_subdirectory( nestgpu )
add_subdirectory( pythonlib )
add_subdirectory( bin )
add_subdirectory( testsuite )
# Documentation targets (not built by default): doc, sapi_doc.
add_subdirectory( doc/doxygen )

################################################################################
##################            Install Extra Files             ##################
################################################################################

install( FILES LICENSE README.md
    DESTINATION ${CMAKE_INSTALL_DOCDIR}
    )

nest_print_config_summary()
