# pythonlib/CMakeLists.txt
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

set( PY_FILES
    __init__.py
    ll_sapi.py
    nestgpu_api.py
    spatial_api.py
    spatial_functors.py
)

install( FILES ${PY_FILES} DESTINATION ${PYEXECDIR}/nestgpu )

# A copy of the package in the build tree (<build>/pythonlib/nestgpu, the
# library included), so the Python tests run on what was just built, without
# an install.
set( stage_dir "${CMAKE_CURRENT_BINARY_DIR}/nestgpu" )
set( staged_files "" )
foreach ( file IN LISTS PY_FILES )
  add_custom_command( OUTPUT "${stage_dir}/${file}"
    COMMAND "${CMAKE_COMMAND}" -E copy
      "${CMAKE_CURRENT_SOURCE_DIR}/${file}" "${stage_dir}/${file}"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/${file}"
    VERBATIM )
  list( APPEND staged_files "${stage_dir}/${file}" )
endforeach ()
add_custom_command( OUTPUT "${stage_dir}/libnestgpu.so"
  COMMAND "${CMAKE_COMMAND}" -E copy $<TARGET_FILE:nestgpu> "${stage_dir}/libnestgpu.so"
  DEPENDS nestgpu $<TARGET_FILE:nestgpu>
  VERBATIM )
add_custom_target( nestgpu_python_stage ALL
  DEPENDS ${staged_files} "${stage_dir}/libnestgpu.so" )
