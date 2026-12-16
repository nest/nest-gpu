# testsuite/python/CMakeLists.txt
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

# The Python tests, labeled python and gpu (importing nestgpu initializes the
# GPU). The spatial unit and GPU tests run once per grid, each in its own
# process because the library holds one spatial manager, on 1 MPI process and
# also on 2 when mpiexec allows two; the converter and functor tests are
# serial. They import the package that pythonlib/ stages in the build tree, so
# they test what was just built. The gpu resource lock keeps them from sharing
# the GPU under ctest -j. Runs through mpiexec run alone, as explained in
# testsuite/sapi/CMakeLists.txt.
set( tests_dir "${CMAKE_CURRENT_SOURCE_DIR}" )
set( staged_package "PYTHONPATH=${PROJECT_BINARY_DIR}/pythonlib" )

# nestgpu_add_python_test( <name> <processes> <labels> <script> [<args>...] )
# processes 0 runs the script without mpiexec.
function( nestgpu_add_python_test name processes labels script )
  set( serial OFF )
  if ( processes GREATER 0 AND HAVE_MPI )
    set( command "${MPIEXEC_EXECUTABLE}" ${MPIEXEC_NUMPROC_FLAG} ${processes}
      ${MPIEXEC_PREFLAGS} "${Python_EXECUTABLE}" ${MPIEXEC_POSTFLAGS} "${script}" ${ARGN} )
    set( serial ON )
  else ()
    set( command "${Python_EXECUTABLE}" "${script}" ${ARGN} )
  endif ()
  add_test( NAME ${name} COMMAND ${command} WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}" )
  set_tests_properties( ${name} PROPERTIES LABELS "${labels}" RESOURCE_LOCK gpu
    RUN_SERIAL ${serial} )
endfunction()

set( process_counts 1 )
if ( HAVE_MPI AND max_processes GREATER_EQUAL 2 )
  list( APPEND process_counts 2 )
endif ()
foreach ( np IN LISTS process_counts )
  foreach ( dims 2 3 )
    foreach ( shape rectangle triangle hexagon )
      nestgpu_add_python_test( python.unit.d${dims}.${shape}.np${np} ${np} "python;gpu"
        "${tests_dir}/sapi_unit_test.py" --dims ${dims} --shape ${shape} )
      set_tests_properties( python.unit.d${dims}.${shape}.np${np} PROPERTIES ENVIRONMENT "${staged_package}" )
    endforeach ()
    nestgpu_add_python_test( python.gpu.d${dims}.np${np} ${np} "python;gpu"
      "${tests_dir}/sapi_gpu_test.py" --dims ${dims} )
    set_tests_properties( python.gpu.d${dims}.np${np} PROPERTIES ENVIRONMENT "${staged_package}" )
  endforeach ()
endforeach ()
foreach ( test converters spatial )
  set( script test_ctypes_converters.py )
  if ( test STREQUAL spatial )
    set( script test_spatial.py )
  endif ()
  nestgpu_add_python_test( python.${test} 0 "python;gpu" "${tests_dir}/${script}" )
  set_tests_properties( python.${test} PROPERTIES ENVIRONMENT "${staged_package}" )
endforeach ()

# The installed package, which the staged one cannot show (install
# destinations, files missing from the install, RUNPATH): install.prepare
# installs the build into a private prefix (the venv is not touched),
# install.cleanup removes it, and the install.* checks between them need it.
set( prefix "${CMAKE_CURRENT_BINARY_DIR}/test-install" )
set( installed_package "PYTHONPATH=${prefix}/${PYEXECDIR}" )
add_test( NAME install.prepare
  COMMAND "${CMAKE_COMMAND}" --install "${PROJECT_BINARY_DIR}" --prefix "${prefix}" )
add_test( NAME install.cleanup COMMAND "${CMAKE_COMMAND}" -E rm -rf "${prefix}" )
set_tests_properties( install.prepare PROPERTIES FIXTURES_SETUP nestgpu_install LABELS install )
set_tests_properties( install.cleanup PROPERTIES FIXTURES_CLEANUP nestgpu_install LABELS install )

# install.runpath: ldd lists each shared library the installed libnestgpu.so
# needs (its NEEDED entries) and where the loader would find it. With
# LD_LIBRARY_PATH removed, a missing or wrong RUNPATH shows as "not found",
# which fails the test, as does a failing ldd. Nothing is loaded, so no GPU is
# needed; the CUDA driver is not a NEEDED entry and is not covered.
if ( CMAKE_SYSTEM_NAME STREQUAL "Linux" )
  add_test( NAME install.runpath
    COMMAND /bin/sh -c "out=$(env -u LD_LIBRARY_PATH ldd \"$1\") || exit 1; echo \"$out\"; ! echo \"$out\" | grep -q 'not found'"
      sh "${prefix}/${PYEXECDIR}/nestgpu/libnestgpu.so" )
  set_tests_properties( install.runpath PROPERTIES FIXTURES_REQUIRED nestgpu_install LABELS install )
endif ()

# The installed package imports from the private prefix (not a staged or
# venv copy) and passes the library/mirror layout check.
nestgpu_add_python_test( install.import 0 "python;install;gpu"
  "${tests_dir}/check_installed_package.py" "${prefix}" )
nestgpu_add_python_test( install.unit_np1 1 "python;install;gpu"
  "${tests_dir}/sapi_unit_test.py" --dims 2 --shape rectangle )
set_tests_properties( install.import install.unit_np1 PROPERTIES
  ENVIRONMENT "${installed_package}" FIXTURES_REQUIRED nestgpu_install )
