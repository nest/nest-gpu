# doc/doxygen/CMakeLists.txt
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

# The doxygen documentation: the target sapi_doc, collected by doc; neither
# is part of the default build. This directory is also a project of its own,
# for machines without the CUDA toolkit that the main project needs (CI, Read
# the Docs): cmake -S doc/doxygen -B <dir>, then
# cmake --build <dir> --target sapi_doc.
if ( CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR )
  cmake_minimum_required( VERSION 3.31 )
  cmake_path( GET CMAKE_CURRENT_SOURCE_DIR PARENT_PATH nestgpu_source_dir )
  cmake_path( GET nestgpu_source_dir PARENT_PATH nestgpu_source_dir )
  file( STRINGS "${nestgpu_source_dir}/VERSION" nestgpu_version LIMIT_COUNT 1 )
  string( STRIP "${nestgpu_version}" nestgpu_version )
  set_property( DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
    "${nestgpu_source_dir}/VERSION" )
  project( nestgpu_doc VERSION ${nestgpu_version} LANGUAGES NONE )
  set( doxygen_required REQUIRED )
  set( doc_standalone TRUE )
else ()
  set( nestgpu_source_dir "${PROJECT_SOURCE_DIR}" )
  set( doxygen_required QUIET )
  set( doc_standalone FALSE )
endif ()

option( with-doxygen-werror "Treat doxygen warnings as errors, for CI: the warnings are still written to the log, then the target fails [default=OFF]." OFF )

# 1.9.1: Ubuntu 22.04's doxygen; it knows every setting in the Doxyfile
# templates, including WARN_AS_ERROR = FAIL_ON_WARNINGS. The documentation is
# checked for warnings with newer versions only, so an older doxygen may warn.
find_package( Doxygen 1.9.1 ${doxygen_required} )
if ( NOT doc_standalone )
  # For the configure summary of the main project.
  set( NESTGPU_DOXYGEN_VERSION "${DOXYGEN_VERSION}" PARENT_SCOPE )
endif ()
if ( NOT DOXYGEN_FOUND )
  return()
endif ()

if ( with-doxygen-werror )
  set( nestgpu_doxygen_warn_as_error FAIL_ON_WARNINGS )
else ()
  set( nestgpu_doxygen_warn_as_error NO )
endif ()

configure_file( sapi/Doxyfile.in sapi/Doxyfile @ONLY )
add_custom_target( sapi_doc
  COMMAND Doxygen::doxygen "${CMAKE_CURRENT_BINARY_DIR}/sapi/Doxyfile"
  WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/sapi"
  COMMENT "Building the SAPI doxygen documentation in ${CMAKE_CURRENT_BINARY_DIR}/sapi/html"
  VERBATIM
)

add_custom_target( doc )
add_dependencies( doc sapi_doc )

# Installed only if built (OPTIONAL), so a plain install stays unchanged. The
# standalone project only builds the documentation, for CI and Read the Docs.
if ( NOT doc_standalone )
  install( DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/sapi/html/"
    DESTINATION "${CMAKE_INSTALL_DOCDIR}/sapi"
    OPTIONAL
  )
endif ()
