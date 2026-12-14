# libnestutil/CMakeLists.txt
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

# config.h: the configuration (HAVE_MPI, HAVE_OMP) for the sources;
# nestgpu_config carries its directory to the libraries that link it. The
# version is in its own header: it changes with every commit, and config.h is
# included by most sources, which would then all recompile.
configure_file( config.h.in "${CMAKE_CURRENT_BINARY_DIR}/config.h" @ONLY )
configure_file( nestgpu_version.h.in "${CMAKE_CURRENT_BINARY_DIR}/nestgpu_version.h" @ONLY )

add_library( nestgpu_config INTERFACE )
target_include_directories( nestgpu_config INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_BINARY_DIR}>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}/nestgpu> )

install( FILES "${CMAKE_CURRENT_BINARY_DIR}/config.h"
    "${CMAKE_CURRENT_BINARY_DIR}/nestgpu_version.h"
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/nestgpu )
