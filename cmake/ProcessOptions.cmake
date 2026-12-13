# cmake/ProcessOptions.cmake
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
# along with NEST GPU.  If not, see <http://www.gnu.org/licenses/>.

# Here all user defined options will be processed.


# Sets CMAKE_CUDA_ARCHITECTURES from with-gpu-arch; called before project().
# A value given as -DCMAKE_CUDA_ARCHITECTURES or in the CUDAARCHS environment
# variable wins. Otherwise with-gpu-arch sets it, and later changes of
# with-gpu-arch apply as long as CMAKE_CUDA_ARCHITECTURES still holds the
# value it set (NESTGPU_CUDA_ARCHITECTURES_FROM_OPTION, empty when a given
# value won).
# A build directory configured before this rule (project() wrote
# nestgpu_BINARY_DIR, which no -D gives) has no marker; its
# CMAKE_CUDA_ARCHITECTURES entry is CMake's default (nvcc's, e.g. 75), which
# with-gpu-arch always overrode, so it is replaced as before.
function( NESTGPU_PROCESS_CUDA_ARCH )
  if ( NOT with-gpu-arch MATCHES "^(native|all|all-major|[0-9]+[af]?(-real|-virtual)?(;[0-9]+[af]?(-real|-virtual)?)*)$" )
    # message() rather than printError(), which cuts its text at the first
    # semicolon, and both the value and the example contain them.
    message( FATAL_ERROR "with-gpu-arch='${with-gpu-arch}' is not a list of CUDA architectures (e.g. '80', '80;90-real') or 'native', 'all', 'all-major'." )
  endif ()

  set( replace_cached OFF )
  if ( DEFINED CACHE{nestgpu_BINARY_DIR} AND NOT DEFINED CACHE{NESTGPU_CUDA_ARCHITECTURES_FROM_OPTION}
       AND DEFINED CACHE{CMAKE_CUDA_ARCHITECTURES} )
    set( replace_cached ON )
    message( STATUS "Replacing the cached CMAKE_CUDA_ARCHITECTURES=${CMAKE_CUDA_ARCHITECTURES} of an earlier configure by with-gpu-arch=${with-gpu-arch} (from now on, -DCMAKE_CUDA_ARCHITECTURES takes precedence)" )
  endif ()

  if ( ( NOT DEFINED CMAKE_CUDA_ARCHITECTURES AND NOT DEFINED ENV{CUDAARCHS} )
       OR replace_cached
       OR ( DEFINED CACHE{NESTGPU_CUDA_ARCHITECTURES_FROM_OPTION}
            AND CMAKE_CUDA_ARCHITECTURES STREQUAL NESTGPU_CUDA_ARCHITECTURES_FROM_OPTION ) )
    set( CMAKE_CUDA_ARCHITECTURES "${with-gpu-arch}" CACHE STRING "CUDA architectures to build for." FORCE )
    set( NESTGPU_CUDA_ARCHITECTURES_FROM_OPTION "${with-gpu-arch}" CACHE INTERNAL "with-gpu-arch value that set CMAKE_CUDA_ARCHITECTURES" )
  elseif ( NOT DEFINED CACHE{NESTGPU_CUDA_ARCHITECTURES_FROM_OPTION} )
    # The given value won; an empty marker keeps it from being taken for an
    # earlier configure's default on the next run.
    set( NESTGPU_CUDA_ARCHITECTURES_FROM_OPTION "" CACHE INTERNAL "with-gpu-arch value that set CMAKE_CUDA_ARCHITECTURES" )
  endif ()
endfunction ()


function( NEST_PROCESS_WITH_MPI )
  # Find MPI
  set( HAVE_MPI OFF PARENT_SCOPE )

  string( TOUPPER "${with-mpi}" WITHMPI )
  if( NOT WITHMPI STREQUAL "OFF" )

    if( NOT WITHMPI STREQUAL "ON" )
      # if set, use this prefix
      set( MPI_ROOT "${with-mpi}" )
    endif ()

    find_package( MPI REQUIRED COMPONENTS CXX )

    if( MPI_CXX_FOUND )
      set( HAVE_MPI ON PARENT_SCOPE )

      # export found variables to parent scope
      set( MPI_CXX_FOUND "${MPI_CXX_FOUND}" PARENT_SCOPE )
      set( MPI_CXX_VERSION "${MPI_CXX_VERSION}" PARENT_SCOPE )
      set( MPI_CXX_COMPILER "${MPI_CXX_COMPILER}" PARENT_SCOPE )
      set( MPI_CXX_COMPILE_OPTIONS "${MPI_CXX_COMPILE_OPTIONS}" PARENT_SCOPE )
      set( MPI_CXX_COMPILE_DEFINITIONS "${MPI_CXX_COMPILE_DEFINITIONS}" PARENT_SCOPE )
      set( MPI_CXX_INCLUDE_DIRS "${MPI_CXX_INCLUDE_DIRS}" PARENT_SCOPE )
      set( MPI_CXX_LINK_FLAGS "${MPI_CXX_LINK_FLAGS}" PARENT_SCOPE )
      set( MPI_CXX_LIBRARIES "${MPI_CXX_LIBRARIES}" PARENT_SCOPE )
      set( MPIEXEC_EXECUTABLE "${MPIEXEC_EXECUTABLE}" PARENT_SCOPE )
      set( MPIEXEC_NUMPROC_FLAG "${MPIEXEC_NUMPROC_FLAG}" PARENT_SCOPE )
      set( MPIEXEC_MAX_NUMPROCS "${MPIEXEC_MAX_NUMPROCS}" PARENT_SCOPE )
      set( MPIEXEC_PREFLAGS "${MPIEXEC_PREFLAGS}" PARENT_SCOPE )
      set( MPIEXEC_POSTFLAGS "${MPIEXEC_POSTFLAGS}" PARENT_SCOPE )
    endif ()

  endif ()

  # Provide a dummy MPI::MPI_CXX if no MPI or if flags explicitly
  # given. Needed to avoid problems where MPI::MPI_CXX is used.
  if ( NOT TARGET MPI::MPI_CXX )
    add_library( MPI::MPI_CXX INTERFACE IMPORTED )
  endif()

endfunction()


function( NEST_PROCESS_WITH_OPENMP )
  # Find OPENMP
  set( HAVE_OMP OFF PARENT_SCOPE )

  string( TOUPPER "${with-openmp}" WITHOMP )
  if ( NOT WITHOMP STREQUAL "OFF" )

    if ( NOT WITHOMP STREQUAL "ON" )
      # if set, use this prefix
      set( OpenMP_ROOT "${with-openmp}" )
    endif ()

    find_package( OpenMP REQUIRED COMPONENTS CXX )

    if ( OpenMP_CXX_FOUND )
      set( HAVE_OMP ON PARENT_SCOPE )

      # export found variables to parent scope
      set( OpenMP_CXX_FOUND "${OpenMP_CXX_FOUND}" PARENT_SCOPE )
      set( OpenMP_CXX_VERSION "${OpenMP_CXX_VERSION}" PARENT_SCOPE )
      set( OpenMP_CXX_INCLUDE_DIRS "${OpenMP_CXX_INCLUDE_DIRS}" PARENT_SCOPE )
      set( OpenMP_CXX_FLAGS "${OpenMP_CXX_FLAGS}" PARENT_SCOPE )
      set( OpenMP_CXX_LIBRARIES "${OpenMP_CXX_LIBRARIES}" PARENT_SCOPE )
    endif ()

  endif ()

  # Provide a dummy OpenMP::OpenMP_CXX if no OpenMP or if flags explicitly
  # given. Needed to avoid problems where OpenMP::OpenMP_CXX is used.
  if ( NOT TARGET OpenMP::OpenMP_CXX )
    add_library( OpenMP::OpenMP_CXX INTERFACE IMPORTED )
  endif()

endfunction()


function( NEST_PROCESS_WITH_LIBLTDL )
  # Find LTDL
  set( HAVE_LIBLTDL OFF PARENT_SCOPE )

  string( TOUPPER "${with-ltdl}" WITHLTDL )
  if ( NOT WITHLTDL STREQUAL "OFF" )

    if ( NOT WITHLTDL STREQUAL "ON" )
      # if set, use this prefix
      set( LTDL_ROOT "${with-ltdl}" )
    endif ()

    find_package( LTDL )

    if ( LTDL_FOUND )
      set( HAVE_LIBLTDL ON PARENT_SCOPE )

      # The target LTDL::LTDL carries the include directory; these variables
      # are for the configure summary.
      set( LTDL_FOUND ON PARENT_SCOPE )
      set( LTDL_VERSION "${LTDL_VERSION}" PARENT_SCOPE )
      set( LTDL_LIBRARIES "${LTDL_LIBRARIES}" PARENT_SCOPE )
      set( LTDL_INCLUDE_DIRS "${LTDL_INCLUDE_DIRS}" PARENT_SCOPE )
    endif ()

  endif ()
endfunction()


function( NEST_PROCESS_WITH_LIBRARIES )
  if ( with-libraries )

    if ( with-libraries STREQUAL "ON" )
      printError( "-Dwith-libraries requires full library paths." )
    endif ()

    foreach ( lib ${with-libraries} )
      if ( EXISTS "${lib}" )
        target_link_libraries( nestgpu_user_options INTERFACE "${lib}" )
      else ()
        printError( "Library '${lib}' does not exist!" )
      endif ()
    endforeach ()

  endif ()
endfunction()


function( NEST_PROCESS_WITH_INCLUDES )
  if ( with-includes )

    if ( with-includes STREQUAL "ON" )
      printError( "-Dwith-includes requires full paths." )
    endif ()

    foreach ( inc ${with-includes} )
      if ( IS_DIRECTORY "${inc}" )
        target_include_directories( nestgpu_user_options INTERFACE "${inc}" )
      else ()
        printError( "Include path '${inc}' does not exist!" )
      endif ()
    endforeach ()

  endif ()
endfunction()


function( NEST_PROCESS_WITH_DEFINES )
  if ( with-defines )

    string( TOUPPER "${with-defines}" WITHDEFINES )
    if ( WITHDEFINES STREQUAL "ON" )
      printError( "-Dwith-defines requires compiler defines -DXYZ=... ." )
    endif ()

    foreach ( def ${with-defines} )
      # "-D" followed by at least one character that is not "=": a name is
      # required, its syntax (and any value) is left to the compiler, which
      # also accepts function-like macros such as -D'MAX(a,b)=...'.
      if ( "${def}" MATCHES "^-D[^=]" )
        string( REGEX REPLACE "^-D" "" def "${def}" )
        target_compile_definitions( nestgpu_user_options INTERFACE "${def}" )
      else ()
        printError( "Define '${def}' is not of the form -D<name> or -D<name>=<value>." )
      endif ()
    endforeach ()

  endif ()
endfunction()


# Appends --maxrregcount to NESTGPU_CUDA_KERNEL_OPTIONS, the options of the
# CUDA kernel library (src/CMakeLists.txt).
function( NESTGPU_PROCESS_WITH_MAXRREGCOUNT )
  if( with-maxrregcount )

    if ( NOT "${with-maxrregcount}" MATCHES "^[0-9]+$" )
      printError( "with-maxrregcount='${with-maxrregcount}' is not a register count" )
    endif ()

    set( NESTGPU_CUDA_KERNEL_OPTIONS ${NESTGPU_CUDA_KERNEL_OPTIONS}
      "--maxrregcount=${with-maxrregcount}" PARENT_SCOPE )

  endif()
endfunction()


# Appends --ptxas-options to NESTGPU_CUDA_KERNEL_OPTIONS.
function( NESTGPU_PROCESS_WITH_PTXAS_OPTIONS )
  if ( with-ptxas-options )

    set( CUDA_PTXAS "" )
    string( JOIN "," CUDA_PTXAS ${with-ptxas-options} )
    set( NESTGPU_CUDA_KERNEL_OPTIONS ${NESTGPU_CUDA_KERNEL_OPTIONS}
      "--ptxas-options=${CUDA_PTXAS}" PARENT_SCOPE )

  endif ()
endfunction()


# Resolves a flag option: OFF (or another false value, or empty) gives no
# flags, ON (or YES, TRUE, Y, 1) gives the flags after <option>, any other
# value is the flag list itself.
function( NESTGPU_RESOLVE_FLAGS option out_var )
  string( TOUPPER "${${option}}" value )
  if ( value MATCHES "^(ON|YES|TRUE|Y|1)$" )
    set( flags ${ARGN} )
  elseif ( NOT ${option} )
    set( flags "" )
  else ()
    set( flags ${${option}} )
  endif ()
  set( ${out_var} ${flags} PARENT_SCOPE )
endfunction()


# The optimize, debug and warning flags of each language, in this order.
# The CUDA lists go to nvcc as they are, so host-compiler flags in them take
# -Xcompiler=. Sets NESTGPU_CXX_OPTION_FLAGS and NESTGPU_CUDA_OPTION_FLAGS
# for the configure summary.
function( NESTGPU_PROCESS_COMPILER_FLAGS )
  foreach ( old optimize warning debug )
    if ( DEFINED with-${old} )
      printError( "with-${old} was replaced by with-cxx-${old} and with-cuda-${old}: remove it with -Uwith-${old} or configure a fresh build directory." )
    endif ()
  endforeach ()

  nestgpu_resolve_flags( with-cxx-optimize cxx_optimize -O3 -march=native -mtune=native )
  nestgpu_resolve_flags( with-cuda-optimize cuda_optimize
    -O3 -Xcompiler=-march=native -Xcompiler=-mtune=native )
  nestgpu_resolve_flags( with-cxx-debug cxx_debug -g )
  nestgpu_resolve_flags( with-cuda-debug cuda_debug -g -G )
  nestgpu_resolve_flags( with-cxx-warning cxx_warning -Wall )
  nestgpu_resolve_flags( with-cuda-warning cuda_warning -Xcompiler=-Wall )

  set( cxx_flags ${cxx_optimize} ${cxx_debug} ${cxx_warning} )
  set( cuda_flags ${cuda_optimize} ${cuda_debug} ${cuda_warning} )
  foreach ( flag IN LISTS cxx_flags )
    add_compile_options( $<$<COMPILE_LANGUAGE:CXX>:${flag}> )
  endforeach ()
  foreach ( flag IN LISTS cuda_flags )
    add_compile_options( $<$<COMPILE_LANGUAGE:CUDA>:${flag}> )
  endforeach ()

  set( NESTGPU_CXX_OPTION_FLAGS ${cxx_flags} PARENT_SCOPE )
  set( NESTGPU_CUDA_OPTION_FLAGS ${cuda_flags} PARENT_SCOPE )
endfunction()


# with-static-runtime: the CUDA runtime and cuRAND (static archives, or the
# shared libraries) and, when ON, the static C++ runtime on every final link
# (libnestgpu.so, the tests) through nestgpu_user_options. Sets
# CMAKE_CUDA_RUNTIME_LIBRARY, which must agree with the runtime linked here
# (CMake links it into every CUDA link), and NESTGPU_CUDA_RUNTIME_LIBRARIES.
# The CUDA driver, MPI, OpenMP and the C library stay shared.
function( NESTGPU_PROCESS_STATIC_RUNTIME )
  if ( DEFINED with-static-libc )
    printError( "with-static-libc was replaced by with-static-runtime: remove it with -Uwith-static-libc or configure a fresh build directory." )
  endif ()

  string( TOUPPER "${with-ltdl}" with_ltdl )
  if ( with-static-runtime AND NOT with_ltdl STREQUAL "OFF" )
    printError( "with-static-runtime and with-ltdl exclude each other: dynamically loaded modules need the symbols of libnestgpu.so, which the static runtime hides. Use the shared runtime (with-static-runtime=OFF) for dynamic loading." )
  endif ()

  if ( with-static-runtime )
    set( CMAKE_CUDA_RUNTIME_LIBRARY Static PARENT_SCOPE )
    set( NESTGPU_CUDA_RUNTIME_LIBRARIES CUDA::cudart_static CUDA::curand_static PARENT_SCOPE )
    target_link_options( nestgpu_user_options INTERFACE
      "$<$<LINK_LANG_AND_ID:CXX,GNU,Clang>:-static-libstdc++;-static-libgcc>" )
  else ()
    set( CMAKE_CUDA_RUNTIME_LIBRARY Shared PARENT_SCOPE )
    set( NESTGPU_CUDA_RUNTIME_LIBRARIES CUDA::cudart CUDA::curand PARENT_SCOPE )
  endif ()
endfunction()


function( NEST_PROCESS_VERSION_SUFFIX )
  if ( with-version-suffix )

    foreach ( flag ${with-version-suffix} )
      set( NEST_GPU_VERSION_SUFFIX "${flag}" PARENT_SCOPE )
    endforeach ()

  endif ()
endfunction()
