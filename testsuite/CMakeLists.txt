# testsuite/CMakeLists.txt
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

# Multi-process test runs use 2 up to 4 MPI processes, fewer if mpiexec
# reports fewer slots (none below 2).
set( max_processes 4 )
if ( MPIEXEC_MAX_NUMPROCS MATCHES "^[0-9]+$" AND MPIEXEC_MAX_NUMPROCS LESS max_processes )
    set( max_processes ${MPIEXEC_MAX_NUMPROCS} )
endif ()

if ( with-cpp-tests )
    add_subdirectory( sapi )
endif()

# The Python tests and the check of the installed package (nothing to build).
add_subdirectory( python )
