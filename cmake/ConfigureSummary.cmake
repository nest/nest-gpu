# cmake/ConfigureSummary.cmake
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

# A system triple <arch>-<vendor>-<os>, by the rules the configure output has
# always used: x86 is reported as i686; the vendor is apple on Darwin, else
# <vendor_override> (a toolchain file's TRIPLET_VENDOR) if given, else pc; the
# os is win32 on Windows, else the lower-case system name.
# The summary calls it twice: for the host, the machine running CMake
# (CMAKE_HOST_SYSTEM_*, e.g. a login node), and for the target, the platform
# compiled for (CMAKE_SYSTEM_*). They differ only in a cross build, where a
# toolchain file sets the target (e.g. aarch64 compute nodes configured from an
# x86 login node); otherwise CMake copies the host values to the target.
function( nestgpu_system_triple out processor system_name vendor_override )
  set( arch "${processor}" )
  if ( arch STREQUAL "x86" )
    set( arch "i686" )
  endif ()
  if ( system_name MATCHES "^Darwin" )
    set( vendor "apple" )
  elseif ( vendor_override )
    set( vendor "${vendor_override}" )
  else ()
    set( vendor "pc" )
  endif ()
  if ( system_name STREQUAL "Windows" )
    set( os "win32" )
  else ()
    string( TOLOWER "${system_name}" os )
  endif ()
  set( ${out} "${arch}-${vendor}-${os}" PARENT_SCOPE )
endfunction()


function( NEST_PRINT_CONFIG_SUMMARY )
  # The flags of the build type and of the with-* options, per language, in
  # the order the options add them.
  string( TOUPPER "${CMAKE_BUILD_TYPE}" build_type )
  set( cxx_flags ${CMAKE_CXX_FLAGS_${build_type}} )
  set( cuda_flags ${CMAKE_CUDA_FLAGS_${build_type}} )
  if ( with-defines )
    list( APPEND cxx_flags ${with-defines} )
    list( APPEND cuda_flags ${with-defines} )
  endif ()
  if ( with-maxrregcount )
    list( APPEND cuda_flags "--maxrregcount=${with-maxrregcount}" )
  endif ()
  if ( with-ptxas-options )
    string( JOIN "," ptxas_options ${with-ptxas-options} )
    list( APPEND cuda_flags "--ptxas-options=${ptxas_options}" )
  endif ()
  # optimize, debug and warning flags, from nestgpu_process_compiler_flags()
  list( APPEND cxx_flags ${NESTGPU_CXX_OPTION_FLAGS} )
  list( APPEND cuda_flags ${NESTGPU_CUDA_OPTION_FLAGS} )
  list( JOIN cxx_flags " " cxx_flags )
  list( JOIN cuda_flags " " cuda_flags )

  # The machine and the toolchain.
  nestgpu_system_triple( host_triple "${CMAKE_HOST_SYSTEM_PROCESSOR}" "${CMAKE_HOST_SYSTEM_NAME}" "" )
  nestgpu_system_triple( target_triple "${CMAKE_SYSTEM_PROCESSOR}" "${CMAKE_SYSTEM_NAME}" "${TRIPLET_VENDOR}" )
  cmake_host_system_information( RESULT distribution QUERY DISTRIB_PRETTY_NAME )
  cmake_host_system_information( RESULT processor QUERY PROCESSOR_DESCRIPTION )
  cmake_host_system_information( RESULT os_release QUERY OS_RELEASE )
  set( cxx_dialect "c++${CMAKE_CXX_STANDARD}" )
  if ( CMAKE_CXX_EXTENSIONS )
    set( cxx_dialect "gnu++${CMAKE_CXX_STANDARD}" )
  endif ()
  set( build_type_text "${CMAKE_BUILD_TYPE}" )
  if ( NOT build_type_text )
    set( build_type_text "none (only the with-* flags below)" )
  endif ()
  set( runtime "shared CUDA and C++ runtime" )
  if ( with-static-runtime )
    set( runtime "static CUDA runtime, cuRAND and C++ runtime (libnestgpu.so exports only its C API)" )
  endif ()

  set( rule "--------------------------------------------------------------------------------" )
  message( "${rule}" )
  message( "NEST GPU Configuration Summary" )
  message( "${rule}" )
  message( "" )
  message( "NEST GPU version    : ${PROJECT_VERSION} (${NEST_GPU_VERSION_STRING})" )
  message( "Host triple         : ${host_triple} (${distribution}, ${CMAKE_HOST_SYSTEM_NAME} ${os_release})" )
  message( "    CPU             : ${processor}" )
  message( "Target triple       : ${target_triple}" )
  message( "Target System       : ${CMAKE_SYSTEM_NAME}" )
  message( "Cross Compiling     : ${CMAKE_CROSSCOMPILING}" )
  message( "Build type          : ${build_type_text}" )
  message( "C++ compiler        : ${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION} (${CMAKE_CXX_COMPILER})" )
  message( "    Target          : ${CMAKE_CXX_LIBRARY_ARCHITECTURE}" )
  message( "    Language        : ${cxx_dialect}" )
  message( "    Flags           : ${cxx_flags}" )
  message( "    SAPI -Werror    : ${with-sapi-werror}" )
  message( "CUDA compiler       : ${CMAKE_CUDA_COMPILER_ID} ${CMAKE_CUDA_COMPILER_VERSION} (${CMAKE_CUDA_COMPILER})" )
  message( "    Language        : c++${CMAKE_CUDA_STANDARD}" )
  message( "    Flags           : ${cuda_flags}" )
  message( "    Architectures   : ${CMAKE_CUDA_ARCHITECTURES}" )
  message( "Runtime libraries   : ${runtime}" )

  message( "" )
  message( "Python bindings     : Yes (Python ${Python_VERSION}: ${Python_EXECUTABLE})" )
  if ( Cython_FOUND )
    list( JOIN Cython_COMMAND " " cython_command )
    message( "    Cython          : Yes (Cython ${Cython_VERSION}: ${cython_command})" )
  else ()
    message( "    Cython          : No" )
  endif ()

  if ( TARGET sapi_doc )
    message( "Doxygen             : Yes (Doxygen ${NESTGPU_DOXYGEN_VERSION}: targets doc, sapi_doc)" )
    message( "    -Werror         : ${with-doxygen-werror}" )
  else ()
    message( "Doxygen             : No (no doc targets)" )
  endif ()

  message( "" )
  if ( OpenMP_CXX_FOUND )
    message( "Use threading       : Yes (OpenMP ${OpenMP_CXX_VERSION}: ${OpenMP_CXX_FLAGS})" )
    message( "    Includes        : ${OpenMP_CXX_INCLUDE_DIRS}" )
    message( "    Libraries       : ${OpenMP_CXX_LIBRARIES}" )
  else ()
    message( "Use threading       : No" )
  endif ()

  message( "" )
  if ( HAVE_MPI )
    message( "Use MPI             : Yes (MPI ${MPI_CXX_VERSION}: ${MPI_CXX_COMPILER})" )
    message( "    Includes        : ${MPI_CXX_INCLUDE_DIRS}" )
    message( "    Libraries       : ${MPI_CXX_LIBRARIES}" )
    if ( MPI_CXX_COMPILE_OPTIONS )
      message( "    Compile Flags   : ${MPI_CXX_COMPILE_OPTIONS}" )
    endif ()
    if ( MPI_CXX_LINK_FLAGS )
      message( "    Link Flags      : ${MPI_CXX_LINK_FLAGS}" )
    endif ()
    set( launcher "${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} <np> ${MPIEXEC_PREFLAGS} <prog> ${MPIEXEC_POSTFLAGS} <args>" )
    string( REGEX REPLACE "  +" " " launcher "${launcher}" )
    message( "    Launcher        : ${launcher}" )
    if ( MPIEXEC_MAX_NUMPROCS )
      message( "    Max num procs   : ${MPIEXEC_MAX_NUMPROCS}" )
    endif ()
  else ()
    message( "Use MPI             : No" )
  endif ()

  message( "" )
  if ( HAVE_LIBLTDL )
    message( "Use libltdl         : Yes (LTDL ${LTDL_VERSION})" )
    message( "    Includes        : ${LTDL_INCLUDE_DIRS}" )
    message( "    Libraries       : ${LTDL_LIBRARIES}" )
  else ()
    message( "Use libltdl         : No" )
  endif ()

  foreach ( kind defines libraries includes )
    if ( with-${kind} )
      message( "" )
      message( "Additional ${kind}:" )
      foreach ( item IN LISTS with-${kind} )
        message( "                      ${item}" )
      endforeach ()
    endif ()
  endforeach ()

  if ( HAVE_MPI )
    message( "" )
    message( "For details on setting specific flags for your MPI launcher command, see the" )
    message( "CMake documentation at https://cmake.org/cmake/help/latest/module/FindMPI.html" )
  endif ()

  message( "" )
  message( "${rule}" )
  message( "" )
  message( "The NEST GPU Python package (nestgpu, with libnestgpu.so) will be installed to:" )
  message( "  ${CMAKE_INSTALL_PREFIX}/${PYEXECDIR}/nestgpu/" )
  message( "" )
  message( "The NEST GPU headers will be installed to:" )
  message( "  ${CMAKE_INSTALL_FULL_INCLUDEDIR}/nestgpu/" )
  message( "" )
  message( "The license and README (and, if built, the SAPI doxygen" )
  message( "documentation in sapi/) will be installed to:" )
  message( "  ${CMAKE_INSTALL_FULL_DOCDIR}/" )
  message( "" )
  if ( NESTGPU_PYTHON_ON_SYS_PATH )
    message( "The package goes into the site-packages of ${Python_EXECUTABLE}:" )
    message( "no environment variables are needed; activate its environment" )
    message( "(if it is a venv or conda environment) to import nestgpu." )
  else ()
    message( "Python does not search this location by itself. To set PYTHONPATH," )
    message( "add the following line to your ~/.bashrc :" )
    message( "  source ${CMAKE_INSTALL_FULL_BINDIR}/nestgpu_vars.sh" )
  endif ()
  message( "" )
  message( "${rule}" )
  message( "" )

  message( "You can now build and install NEST GPU with" )
  message( "  make" )
  message( "  make install" )
  set( labels "python, gpu, install" )
  if ( with-cpp-tests )
    set( labels "sapi, mpi, memcap, ${labels}" )
    message( "run the C++ SAPI tests with" )
    message( "  make sapicheck" )
  endif ()
  message( "and run the tests with ctest in the build directory (labels: ${labels})." )
  message( "" )

  message( "If you experience problems with the installation or the use of NEST GPU," )
  message( "go to https://nest-gpu.readthedocs.io/en/latest/community.html to find out how to" )
  message( "join the user mailing list." )
endfunction()
