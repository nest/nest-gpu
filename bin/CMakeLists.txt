# bin/CMakeLists.txt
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

# The script holds the configured prefix: after cmake --install --prefix
# <other>, set PYTHONPATH to <other>/${PYEXECDIR} instead.
configure_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/nestgpu_vars.sh.in"
    "${CMAKE_CURRENT_BINARY_DIR}/nestgpu_vars.sh" @ONLY
)

install( PROGRAMS ${CMAKE_CURRENT_BINARY_DIR}/nestgpu_vars.sh
    DESTINATION ${CMAKE_INSTALL_BINDIR} )
