# testsuite/sapi/CMakeLists.txt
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


set( sapi_tests_helper_headers
test_helpers.h
geometry_test_helpers.h
geometry_oracle.h
geometry2d_oracle.h
api_test_helpers.h
geometry3d_test_helpers.h
geometry3d_oracle.h
)

set ( sapi_tests_sources
tile2d_grid_gen_test.cpp
grid_rotation_test.cpp
node_generation_test.cpp
node_slicing_test.cpp
masks2d_test.cpp
tiles2d_test.cpp
api_conversion_test.cpp
random_test.cpp
mask_tile_processing_test.cpp
grid_neighborhood_test.cpp
mask_node_processing_test.cpp
coordinate_test.cpp
tile_creators_test.cpp
cg_registry_test.cpp
bounding_box2d_test.cpp
mask_array_test.cpp
mask_registry_test.cpp
node_creation_test.cpp
c_api_test.cpp
spatial_manager_test.cpp
spatial_manager3d_test.cpp
node_distribution_test.cpp
tile2d_indexing_test.cpp
numeric_functors_test.cpp
repeatability_test.cpp
cg_array_test.cpp
spatial_communication_test.cpp
node_insertion_test.cpp
node_sequence_jointure_test.cpp
tile2d_projection_test.cpp
mask_tile_overlap_test.cpp
source_target_mask_test.cpp
blueprint_range_test.cpp
geometry_connections_test.cpp
capi_error_handling_test.cpp
input_validation_test.cpp
tileless_rank_test.cpp
invalid_kernel_test.cpp
empty_population_test.cpp
special_members_test.cpp
triangular_mask_bounds_test.cpp
exact_geometry_test.cpp
convex_intersection_test.cpp
coordinate3d_test.cpp
tiles3d_test.cpp
finite_parameters_test.cpp
tile3d_grid_gen_test.cpp
grid_neighborhood3d_test.cpp
masks3d_test.cpp
exact_geometry3d_test.cpp
convex_intersection3d_test.cpp
circle_filter_margin_test.cpp
degeneracy_checks_test.cpp
cell_tolerance_test.cpp
triangle_tile_disk_test.cpp
mask_reach_test.cpp
node_test_scale_test.cpp
stored_radius_test.cpp
tile_disk_cover_test.cpp
shifted_blueprint_test.cpp
blueprint_headroom_test.cpp
thin_tiles3d_test.cpp
hexagonal_prism_cells_test.cpp
curved_mask_scale_test.cpp
)

# Tests that may run on more than one MPI process; the others are serial and
# may assume a single-rank layout.
set( multi_processing_tests
    node_creation_test
    node_distribution_test
    node_slicing_test
    spatial_communication_test
    spatial_manager_test
    spatial_manager3d_test
    repeatability_test
    c_api_test
    source_target_mask_test
    geometry_connections_test
    capi_error_handling_test
    input_validation_test
    tileless_rank_test
    mask_reach_test
    invalid_kernel_test
    empty_population_test
)

# Tests that pass oversized inputs (huge grids, billions of nodes) on purpose.
# They run with a virtual memory limit per process, so a broken input check
# fails the test instead of exhausting the memory of the machine.
set( memory_capped_tests
    input_validation_test
)
set( SAPI_TEST_MEMORY_CAP_KB "4000000" CACHE STRING
    "Virtual memory limit (KiB, per process) for SAPI tests with oversized inputs" )
if ( NOT SAPI_TEST_MEMORY_CAP_KB MATCHES "^[0-9]+$" )
  message( FATAL_ERROR "SAPI_TEST_MEMORY_CAP_KB='${SAPI_TEST_MEMORY_CAP_KB}' is not a number of KiB." )
endif ()

# Tests built a second time at -O0, as <test>_O0 (np 1): their boundary checks
# run in node tests compiled in the test unit (inline templates), which must
# not pass only by how an optimized build rounds (contraction, evaluation
# order). The library they link keeps its own flags.
set( unoptimized_tests
    curved_mask_scale_test
)

# A test source that is not listed is never built; a misspelled name in the
# lists above would silently drop its MPI runs or memory limit.
file( GLOB on_disk RELATIVE "${CMAKE_CURRENT_SOURCE_DIR}" CONFIGURE_DEPENDS *_test.cpp )
foreach ( source IN LISTS on_disk )
  if ( NOT source IN_LIST sapi_tests_sources )
    message( WARNING "testsuite/sapi/${source} is not in sapi_tests_sources: it is not built." )
  endif ()
endforeach ()
foreach ( name IN LISTS multi_processing_tests memory_capped_tests unoptimized_tests )
  if ( NOT "${name}.cpp" IN_LIST sapi_tests_sources )
    message( FATAL_ERROR "${name} (multi_processing_tests, memory_capped_tests or unoptimized_tests) is not in sapi_tests_sources." )
  endif ()
endforeach ()

# One executable per source, and a second one at -O0 for unoptimized_tests
# (<test>_O0); CTest cases sapi.<test>.np<N>, labeled sapi, and mpi (N > 1)
# or memcap (memory_capped_tests). Every run through mpiexec runs alone
# (RUN_SERIAL), also under ctest -j: mpiexec binds each rank to a core
# counting from the first core for every launch, so concurrent launches would
# share the same cores (and each process starts one OpenMP thread per
# hardware thread). Memory-capped tests run alone too.
set( sapi_tests )
foreach( source IN LISTS sapi_tests_sources )
    get_filename_component(name "${source}" NAME_WE)
    set( variants "${name}" )
    if ( name IN_LIST unoptimized_tests )
        list( APPEND variants "${name}_O0" )
    endif ()
    foreach( target IN LISTS variants )
        add_executable(
            "${target}"
            "${source}"
            ${sapi_tests_helper_headers}
        )

        set_target_properties( "${target}" PROPERTIES POSITION_INDEPENDENT_CODE ON )

        # MPI, OpenMP and libm come with sapi_kernel.
        target_link_libraries( "${target}" PRIVATE sapi_kernel )

        if ( NOT target STREQUAL name )
            target_compile_options( "${target}" PRIVATE $<$<CXX_COMPILER_ID:GNU,Clang>:-O0> )
        endif ()

        # -Wextra and -pedantic as for the library (its warning options are
        # PRIVATE), and -Werror with with-sapi-werror.
        if ( with-cxx-warning )
            target_compile_options( "${target}" PRIVATE
                "$<$<CXX_COMPILER_ID:GNU,Clang>:-Wextra;-pedantic>" )
        endif ()
        if ( with-sapi-werror )
            target_compile_options( "${target}" PRIVATE $<$<CXX_COMPILER_ID:GNU,Clang>:-Werror> )
        endif ()

        set( process_counts 1 )
        if ( HAVE_MPI AND target IN_LIST multi_processing_tests AND max_processes GREATER_EQUAL 2 )
            foreach ( np RANGE 2 ${max_processes} )
                list( APPEND process_counts ${np} )
            endforeach ()
        endif ()
        foreach ( np IN LISTS process_counts )
            if ( HAVE_MPI )
                set( command "${MPIEXEC_EXECUTABLE}" ${MPIEXEC_NUMPROC_FLAG} ${np}
                    ${MPIEXEC_PREFLAGS} $<TARGET_FILE:${target}> ${MPIEXEC_POSTFLAGS} )
            else ()
                set( command $<TARGET_FILE:${target}> )
            endif ()
            set( labels sapi )
            if ( np GREATER 1 )
                list( APPEND labels mpi )
            endif ()
            set( serial ${HAVE_MPI} )
            if ( name IN_LIST memory_capped_tests )
                # The limit is inherited by mpiexec and every process it starts.
                set( command /bin/sh -c "ulimit -v ${SAPI_TEST_MEMORY_CAP_KB} && exec \"$@\"" sh ${command} )
                list( APPEND labels memcap )
                set( serial ON )
            endif ()
            add_test( NAME sapi.${target}.np${np} COMMAND ${command}
                WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}" )
            set_tests_properties( sapi.${target}.np${np} PROPERTIES
                LABELS "${labels}" RUN_SERIAL ${serial} )
        endforeach ()

        list( APPEND sapi_tests "${target}" )
    endforeach()
endforeach()

# The only test that includes a third-party header (randutils.hpp); the
# library keeps that directory PRIVATE.
target_include_directories( finite_parameters_test SYSTEM PRIVATE
    ${PROJECT_SOURCE_DIR}/sapi/thirdparty )

# Builds the tests, then runs them through CTest (the label sapi).
add_custom_target( sapicheck
  COMMAND "${CMAKE_CTEST_COMMAND}" --test-dir "${PROJECT_BINARY_DIR}" -L sapi --output-on-failure
  COMMENT "Running the SAPI tests (CTest label sapi)"
  DEPENDS ${sapi_tests}
  USES_TERMINAL
  VERBATIM
)
