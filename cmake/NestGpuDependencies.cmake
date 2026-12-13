# cmake/NestGpuDependencies.cmake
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

# Required packages that no option selects (MPI, OpenMP and libltdl are
# found in ProcessOptions.cmake, Python in NestGpuPython.cmake).
find_package( CUDAToolkit REQUIRED )
find_library( MATH_LIBRARY m REQUIRED )


# given a list, filter all header files
function( FILTER_HEADERS in_list out_list )
    set( tmp_list ${in_list} )
    list( FILTER tmp_list INCLUDE REGEX "^.*\\.h(pp)?$")
    set( ${out_list} ${tmp_list} PARENT_SCOPE )
endfunction ()
