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
# 3.10: the package uses `X | None` annotations and typing.TypeAlias.
find_package( Python 3.10 REQUIRED COMPONENTS Interpreter )
# Optional, for the configure summary: no module is built with Cython yet
# (UseCython.cmake builds them).
find_package( Cython QUIET )

if ( CMAKE_INSTALL_PREFIX_INITIALIZED_TO_DEFAULT )
  execute_process( COMMAND "${Python_EXECUTABLE}" "-c"
    "import sys, os; print(int(bool(os.environ.get('CONDA_DEFAULT_ENV', False)) or bool(os.environ.get('VIRTUAL_ENV', False)) or (sys.prefix != sys.base_prefix)))"
    OUTPUT_VARIABLE Python_InVirtualEnv OUTPUT_STRIP_TRAILING_WHITESPACE )

  if ( NOT Python_InVirtualEnv )
    message( FATAL_ERROR "No virtual Python environment found and no installation prefix specified. "
      "Please either build and install NEST in a virtual Python environment or specify CMake option -DCMAKE_INSTALL_PREFIX=<nest_install_dir>.")
  endif()

  # Must come before GNUInstallDirs, which derives CMAKE_INSTALL_<dir> and
  # CMAKE_INSTALL_FULL_<dir> from the prefix.
  get_filename_component( Python_EnvRoot "${Python_SITELIB}/../../.." ABSOLUTE)
  set ( CMAKE_INSTALL_PREFIX "${Python_EnvRoot}" CACHE PATH "Default install prefix for the active Python interpreter" FORCE )
endif ()

set( NESTGPU_PYTHON_INSTALL_DIR "" CACHE STRING "Directory, relative to CMAKE_INSTALL_PREFIX, that receives the nestgpu Python package [default: the interpreter's site-packages when it lies inside the prefix, else <libdir>/pythonX.Y/site-packages, where <libdir> (CMAKE_INSTALL_LIBDIR) is usually lib, lib64 on some distributions]." )

# PYEXECDIR: where the nestgpu package goes, relative to the prefix, so that
# cmake --install --prefix relocates it. The package holds the compiled
# libnestgpu.so, so the interpreter's platform-dependent site-packages
# (Python_SITEARCH) is the right one; the CMAKE_INSTALL_LIBDIR form remains
# for prefixes outside the interpreter's environment. Real paths are compared,
# so a prefix given through a symbolic link still matches.
function( NEST_POST_PROCESS_WITH_PYTHON )
  get_filename_component( prefix "${CMAKE_INSTALL_PREFIX}" REALPATH )
  get_filename_component( sitearch "${Python_SITEARCH}" REALPATH )
  cmake_path( IS_PREFIX prefix "${sitearch}" NORMALIZE sitearch_in_prefix )
  if ( NESTGPU_PYTHON_INSTALL_DIR )
    if ( IS_ABSOLUTE "${NESTGPU_PYTHON_INSTALL_DIR}" )
      message( FATAL_ERROR "NESTGPU_PYTHON_INSTALL_DIR='${NESTGPU_PYTHON_INSTALL_DIR}' must be relative to CMAKE_INSTALL_PREFIX." )
    endif ()
    set( dir "${NESTGPU_PYTHON_INSTALL_DIR}" )
  elseif ( sitearch_in_prefix )
    file( RELATIVE_PATH dir "${prefix}" "${sitearch}" )
    # The prefix is site-packages itself: the package goes directly into it.
    if ( dir STREQUAL "" )
      set( dir "." )
    endif ()
  else ()
    set( dir "${CMAKE_INSTALL_LIBDIR}/python${Python_VERSION_MAJOR}.${Python_VERSION_MINOR}/site-packages" )
  endif ()
  set( PYEXECDIR "${dir}" PARENT_SCOPE )
  # Whether the package lands where the configuring interpreter looks for
  # packages (an active venv, or a prefix that matches the interpreter's):
  # then no PYTHONPATH is needed, and the configure summary says so.
  get_filename_component( install_dir "${dir}" ABSOLUTE BASE_DIR "${prefix}" )
  if ( install_dir STREQUAL sitearch )
    set( NESTGPU_PYTHON_ON_SYS_PATH ON PARENT_SCOPE )
  else ()
    set( NESTGPU_PYTHON_ON_SYS_PATH OFF PARENT_SCOPE )
  endif ()
endfunction()
