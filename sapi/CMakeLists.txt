# sapi/CMakeLists.txt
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

set ( sapi_kernel_sources
nf_creators.cpp
node_slicing.h
tile_geometry.h
api_converters.h
mask_containers.h
grid_generation.h
sapi_config.h
sapi_forward_declarations.h
tile2d_geometry.h
timer_manager.h
connection_containers.h
creator_registry.h
c_api.cpp
grid_centering.h
mask_geometry.h
comparisons.h
bounding_box.h
mask_creators.cpp
node_distribution.h
grid_containers.h
spatial_manager.h
rng_creators.cpp
connection_rules.h
timer_manager.cpp
gf_creators.h
numerics.h
gf2d_geometry.h
gf2d_lattice.h
gf3d_geometry.h
node_insertion.h
node_creation.h
grid_functors.h
numeric_functors.cpp
node_containers.h
numeric_functors.h
nf_creators.h
cg_creators.h
spatial_communication.h
connection_generator.h
dispatch.h
task_helpers.h
thread_aligned_array.h
task_helpers.cpp
tile2d_geometry.cpp
tile3d_geometry.h
tile3d_geometry.cpp
type_erasure_helpers.h
CMakeLists.txt
grid_neighborhood.h
gf_geometry.h
mask_collection.h
node_distribution.cpp
mask_creators.h
cg_creators.cpp
tile.h
connection_containers.cpp
mask2d_geometry.h
mask3d_geometry.h
mask_query_geometry.h
random_manager.h
tile_grid.h
enum_store.h
node_containers_init.h
garbage_collector.h
thirdparty/pcg_extras.hpp
thirdparty/pcg_random.hpp
thirdparty/randutils.hpp
grid_neighborhood.cpp
coordinate_geometry.cpp
random_manager.cpp
payload_preparation.h
coordinates.h
gf_collection.h
rng_creators.h
api_containers.h
mask_node_processing.h
vp_interface.h
mask2d_geometry.cpp
mask3d_geometry.cpp
algebraic_functors.h
mask.h
gf3d_creators.cpp
gf2d_creators.cpp
coordinate_geometry.h
convex_intersection.h
inplace_vector.h
spatial_containers.h
mask_tile_processing.h
api_converters.cpp
c_api.h
spatial_manager.cpp
)

add_library( sapi_kernel STATIC ${sapi_kernel_sources} )
set_target_properties( sapi_kernel PROPERTIES POSITION_INDEPENDENT_CODE ON )
# Every function starts on a cache line: the timing of the connection loops
# then no longer depends on where unrelated code changes shift them (up to 5%
# measured otherwise)
target_compile_options( sapi_kernel PRIVATE -falign-functions=64 )

# GCC's inlining limits (GCC-only parameters): the per-pair connection loops
# rely on inlining their helpers and mask tests (24-50% slower when a helper
# is called). The per-callee limit (max-inline-insns-single, default 200)
# outlined find_minimal_displacement, and the unit-wide budget
# (inline-unit-growth, default 40%, a share of each translation unit's size)
# outlined almost_equal and tile-level mask tests as units changed. Both are
# set to 4x GCC 15.2's defaults: 120/600 already kept every per-pair helper
# inlined (checked 2026-12-03), the rest is slack for future growth. Other GCC
# versions estimate sizes differently: after a compiler change, recheck the
# per-pair functions for calls (objdump -dr).
if ( CMAKE_CXX_COMPILER_ID STREQUAL "GNU" )
  target_compile_options( sapi_kernel PRIVATE --param=inline-unit-growth=160
    --param=max-inline-insns-single=800 )
endif ()

# SAPI's own warnings, on every build unless with-cxx-warning turns warnings
# off: -Wextra, and implicit conversions that can change a value (narrowing,
# signedness, float to integer). PRIVATE, so code that only includes SAPI
# headers is not held to them. Warning flags do not change the generated code.
if ( with-cxx-warning )
  target_compile_options( sapi_kernel PRIVATE
    "$<$<CXX_COMPILER_ID:GNU,Clang>:-Wextra;-Wconversion;-Wsign-conversion;-Wfloat-conversion>" )
endif ()

if ( with-static-libc )
    target_link_options( sapi_kernel PUBLIC -static-libstdc++ -static-libgcc )
endif()

# PUBLIC: the headers include mpi.h and contain OpenMP pragmas, and the user
# options must reach every compilation of them. libm is only linked (a static
# library still passes PRIVATE libraries on to the final link).
target_link_libraries( sapi_kernel PUBLIC
    MPI::MPI_CXX
    OpenMP::OpenMP_CXX
    nestgpu_user_options
)
target_link_libraries( sapi_kernel PRIVATE m )

target_include_directories( sapi_kernel PUBLIC
    ${PROJECT_SOURCE_DIR}/sapi
    ${PROJECT_BINARY_DIR}/libnestutil
)
# PRIVATE: only rng_creators.cpp includes the third-party headers, no SAPI
# header does. SYSTEM (-isystem): warnings inside them are not ours to fix;
# they exist only there, so lookup finds the same files.
target_include_directories( sapi_kernel SYSTEM PRIVATE
    ${PROJECT_SOURCE_DIR}/sapi/thirdparty
)

FILTER_HEADERS( "${sapi_kernel_sources}" install_headers )
install( FILES ${install_headers}
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/nestgpu )
