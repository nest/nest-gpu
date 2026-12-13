# cmake/NestGpuPython.cmake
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

# The Python package loads libnestgpu.so through ctypes, so only the
# interpreter is needed: it gives the install location and, without an
# explicit prefix, the active virtual environment as the prefix.
find_package( Python 3.8 REQUIRED COMPONENTS Interpreter )
# Optional, for the configure summary: no module is built with Cython yet
# (UseCython.cmake builds them).
find_package( Cython QUIET )

if ( CMAKE_INSTALL_PREFIX_INITIALIZED_TO_DEFAULT )
  execute_process( COMMAND "${Python_EXECUTABLE}" "-c"
    "import sys, os; print(int(bool(os.environ.get('CONDA_DEFAULT_ENV', False)) or (sys.prefix != sys.base_prefix)))"
    OUTPUT_VARIABLE Python_InVirtualEnv OUTPUT_STRIP_TRAILING_WHITESPACE )

  if ( NOT Python_InVirtualEnv )
    printError( "No virtual Python environment found and no installation prefix specified. "
      "Please either build and install NEST in a virtual Python environment or specify CMake option -DCMAKE_INSTALL_PREFIX=<nest_install_dir>.")
  endif()

  # Must come before GNUInstallDirs, which derives CMAKE_INSTALL_<dir> and
  # CMAKE_INSTALL_FULL_<dir> from the prefix.
  get_filename_component( Python_EnvRoot "${Python_SITELIB}/../../.." ABSOLUTE)
  set ( CMAKE_INSTALL_PREFIX "${Python_EnvRoot}" CACHE PATH "Default install prefix for the active Python interpreter" FORCE )
endif ()

# define python execution path
function( NEST_POST_PROCESS_WITH_PYTHON )
  set( PYEXECDIR "${CMAKE_INSTALL_LIBDIR}/python${Python_VERSION_MAJOR}.${Python_VERSION_MINOR}/site-packages" PARENT_SCOPE )
endfunction()
