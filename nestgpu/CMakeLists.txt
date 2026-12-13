# nestgpu/CMakeLists.txt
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

set( nestgpu_lib_sources
    nestgpu_C.cpp nestgpu_C.h
    propagate_error.h
)

add_library( nestgpu SHARED ${nestgpu_lib_sources} )
set_target_properties( nestgpu PROPERTIES POSITION_INDEPENDENT_CODE ON )

target_link_libraries( nestgpu PRIVATE
    nestgpu_kernel
    sapi_kernel
)

# With with-static-runtime, export only the symbols defined here (the C API
# Python calls), none from the static archives linked in: they then include
# libstdc++, and exported copies of its symbols get mixed with the libstdc++
# that the Python process has already loaded (a crash in std::ostream).
# Without it, everything stays exported, so C++ programs can use the NESTGPU
# and SAPI classes through this library.
if ( with-static-runtime )
  target_link_options( nestgpu PRIVATE "$<$<PLATFORM_ID:Linux>:-Wl,--exclude-libs,ALL>" )
endif ()

# The installed library finds the CUDA runtime, cuRAND and MPI where it was
# linked against them (RUNPATH), without LD_LIBRARY_PATH. With
# with-static-runtime the CUDA libraries are static archives, so the RUNPATH
# holds only MPI's directory.
set_target_properties( nestgpu PROPERTIES INSTALL_RPATH_USE_LINK_PATH ON )

# Relative to the prefix, so cmake --install --prefix relocates it.
install( TARGETS nestgpu
    LIBRARY DESTINATION ${PYEXECDIR}/nestgpu
)

FILTER_HEADERS( "${nestgpu_lib_sources}" install_headers )
install( FILES ${install_headers}
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/nestgpu )
