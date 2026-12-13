# cmake/FindLTDL.cmake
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

# - Find ltdl header and library
#
# This module defines
#  LTDL_FOUND, if false, do not try to use LTDL.
#  LTDL::LTDL, imported target with the library and its include directory.
#  LTDL_INCLUDE_DIRS, where to find ltdl.h.
#  LTDL_LIBRARIES, the libraries to link against to use libltdl.
#  LTDL_VERSION, the library version
#  LIBTOOL_EXECUTABLE, executable that provide generalized library-building support services.
#
# find_package( LTDL ) also searches the prefix in LTDL_ROOT (policy CMP0074),
# which -Dwith-ltdl=<path> sets.

find_path( LTDL_INCLUDE_DIR NAMES ltdl.h )
find_library( LTDL_LIBRARY NAMES ltdl )
find_program( LIBTOOL_EXECUTABLE NAMES glibtool libtool libtoolize )

if ( LIBTOOL_EXECUTABLE )
  execute_process(
      COMMAND ${LIBTOOL_EXECUTABLE} --version
      RESULT_VARIABLE RESULT
      OUTPUT_VARIABLE LTDL_VAR_OUTPUT
      OUTPUT_STRIP_TRAILING_WHITESPACE
  )
  if ( RESULT EQUAL 0 )
    string( REGEX REPLACE ".* ([0-9]+\\.[0-9]+\\.[0-9]+).*" "\\1"
                          LTDL_VERSION ${LTDL_VAR_OUTPUT} )
  endif ()
endif ()

include( FindPackageHandleStandardArgs )
find_package_handle_standard_args( LTDL
  FOUND_VAR
    LTDL_FOUND
  REQUIRED_VARS
    LTDL_LIBRARY
    LTDL_INCLUDE_DIR
  VERSION_VAR
    LTDL_VERSION
    )

if ( LTDL_FOUND )
  set( LTDL_INCLUDE_DIRS "${LTDL_INCLUDE_DIR}" )
  set( LTDL_LIBRARIES "${LTDL_LIBRARY}" )
  if ( NOT TARGET LTDL::LTDL )
    add_library( LTDL::LTDL UNKNOWN IMPORTED )
    set_target_properties( LTDL::LTDL PROPERTIES
      IMPORTED_LOCATION "${LTDL_LIBRARY}"
      INTERFACE_INCLUDE_DIRECTORIES "${LTDL_INCLUDE_DIR}" )
  endif ()
endif ()

mark_as_advanced( LTDL_INCLUDE_DIR LTDL_LIBRARY LIBTOOL_EXECUTABLE )
