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
  if ( with-optimize )
    list( APPEND cxx_flags ${with-optimize} )
    list( APPEND cuda_flags ${with-optimize} )
  endif ()
  if ( with-debug )
    list( APPEND cxx_flags ${CXX_DBG} )
    list( APPEND cuda_flags ${CUDA_DBG} )
  endif ()
  if ( with-warning )
    list( APPEND cxx_flags ${with-warning} )
    string( JOIN "," cuda_warnings ${with-warning} )
    list( APPEND cuda_flags "--compiler-options=${cuda_warnings}" )
  endif ()
  list( JOIN cxx_flags " " cxx_flags )
  list( JOIN cuda_flags " " cuda_flags )

  # set summary color: here please choose appropriate color!
  message( "${BoldCyan}" )
  message( "--------------------------------------------------------------------------------" )
  message( "NEST GPU Configuration Summary" )
  message( "--------------------------------------------------------------------------------" )

  message( "" )
  if( CMAKE_BUILD_TYPE )
  message( "Build type          : ${CMAKE_BUILD_TYPE}" )
  endif()
  message( "Target System       : ${CMAKE_SYSTEM_NAME}" )
  message( "Cross Compiling     : ${CMAKE_CROSSCOMPILING}" )
  message( "C++ compiler        : ${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION} (${CMAKE_CXX_COMPILER})" )
  message( "C++ compiler flags  : ${cxx_flags}" )
  message( "CUDA compiler       : ${CMAKE_CUDA_COMPILER_ID} ${CMAKE_CUDA_COMPILER_VERSION} (${CMAKE_CUDA_COMPILER})" )
  message( "CUDA compiler flags : ${cuda_flags}" )
  message( "Language standard   : ${CMAKE_CXX_STANDARD}" )
  message( "GPU architecture    : ${CMAKE_CUDA_ARCHITECTURES}" )
  message( "Build dynamic       : ${BUILD_SHARED_LIBS}" )

  message( "" )
  message( "Python bindings     : Yes (Python ${Python_VERSION}: ${Python_EXECUTABLE})" )
  if( Cython_FOUND )
  list( JOIN Cython_COMMAND " " cython_command )
  message( "    Cython          : Yes (Cython ${Cython_VERSION}: ${cython_command})" )
  else()
  message( "    Cython          : No" )
  endif()

  message( "" )
  if( OpenMP_CXX_FOUND )
  message( "Use threading       : Yes (OpenMP: ${OpenMP_CXX_FLAGS})" )
  message( "    Includes        : ${OpenMP_CXX_INCLUDE_DIRS}" )
  message( "    Libraries       : ${OpenMP_CXX_LIBRARIES}" )
  else()
  message( "Use threading       : No" )
  endif()

  message( "" )
  if( HAVE_MPI )
  message( "Use MPI             : Yes (MPI: ${MPI_CXX_COMPILER})" )
  message( "    Includes        : ${MPI_CXX_INCLUDE_DIRS}" )
  message( "    Libraries       : ${MPI_CXX_LIBRARIES}" )
  if( MPI_CXX_COMPILE_OPTIONS )
  message( "    Compile Flags   : ${MPI_CXX_COMPILE_OPTIONS}" )
  endif ()
  if( MPI_CXX_LINK_FLAGS )
  message( "    Link Flags      : ${MPI_CXX_LINK_FLAGS}" )
  endif ()
  set( MPI_LAUNCHER "${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} <np> ${MPIEXEC_PREFLAGS} <prog> ${MPIEXEC_POSTFLAGS} <args>" )
  string(REPLACE "  " " " MPI_LAUNCHER ${MPI_LAUNCHER})
  message( "    Launcher        : ${MPI_LAUNCHER}")
  if( MPIEXEC_MAX_NUMPROCS )
  message( "    Max num procs   : ${MPIEXEC_MAX_NUMPROCS}" )
  endif()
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

  if ( with-defines )
  message( "" )
  message( "Additional defines  :" )
  foreach ( def ${with-defines} )
  message( "                      ${def}" )
  endforeach ()
  endif ()

  if ( with-libraries )
  message( "" )
  message( "Additional libraries:" )
  foreach ( lib ${with-libraries} )
  message( "                      ${lib}" )
  endforeach ()
  endif ()

  if ( with-includes )
  message( "" )
  message( "Additional includes:" )
  foreach ( inc ${with-includes} )
    message( "                     -I${inc}" )
  endforeach ()
  endif ()

  if ( HAVE_MPI )
    message( "" )
    message( "For details on setting specific flags for your MPI launcher command, see the" )
    message( "CMake documentation at https://cmake.org/cmake/help/latest/module/FindMPI.html")
  endif ()

  message( "" )
  message( "--------------------------------------------------------------------------------" )
  message( "" )
  message( "The NEST GPU Python package (nestgpu, with libnestgpu.so) will be installed to:" )
  message( "  ${CMAKE_INSTALL_PREFIX}/${PYEXECDIR}/nestgpu/" )
  message( "" )
  message( "The NEST GPU headers will be installed to:" )
  message( "  ${CMAKE_INSTALL_FULL_INCLUDEDIR}/nestgpu/" )
  message( "" )
  message( "The license and README will be installed to:" )
  message( "  ${CMAKE_INSTALL_FULL_DOCDIR}/" )
  message( "" )
  message( "To set necessary environment variables, add the following line" )
  message( "to your ~/.bashrc :" )
  message( "  source ${CMAKE_INSTALL_FULL_BINDIR}/nestgpu_vars.sh" )
  message( "" )
  message( "--------------------------------------------------------------------------------" )
  message( "" )

  message( "You can now build and install NEST GPU with" )
  message( "  make" )
  message( "  make install" )
  if ( with-cpp-tests )
  message( "and run the C++ SAPI tests with" )
  message( "  make sapicheck" )
  endif ()
  message( "" )

  message( "If you experience problems with the installation or the use of NEST GPU," )
  message( "go to https://nest-gpu.readthedocs.io/en/latest/community.html to find out how to" )
  message( "join the user mailing list." )

  # reset output color
  message( "${Reset}" )
endfunction()
