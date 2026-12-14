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
# 12.0: the first nvcc with C++20, which the CUDA sources are compiled with
# (CMAKE_CUDA_STANDARD 20). CUB, used by the sorting code, ships with the
# toolkit since 11.0.
find_package( CUDAToolkit 12.0 REQUIRED )
