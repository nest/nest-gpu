# Find the Cython compiler.
#
# Cython is run as a module of the Python interpreter that FindPython found
# ("python -m cython"), so it always matches that interpreter, also when a
# different cython script comes first on PATH.
#
# This code sets the following variables:
#
#  Cython_FOUND    (and CYTHON_FOUND)
#  Cython_VERSION
#  Cython_COMMAND  the command line that runs Cython, as a list
#
# See also UseCython.cmake

#=============================================================================
# Copyright 2011 Kitware, Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#=============================================================================

# Modifications copyright (C) 2004 The NEST Initiative

if ( NOT Python_Interpreter_FOUND )
  find_package( Python 3.10 QUIET COMPONENTS Interpreter )
endif ()

if ( Python_Interpreter_FOUND )
  execute_process(
      COMMAND "${Python_EXECUTABLE}" -m cython --version
      RESULT_VARIABLE _cython_result
      OUTPUT_VARIABLE _cython_output
      ERROR_VARIABLE _cython_output
      OUTPUT_STRIP_TRAILING_WHITESPACE
      ERROR_STRIP_TRAILING_WHITESPACE
  )
  if ( _cython_result EQUAL 0 )
    string( REGEX REPLACE ".* ([0-9]+\\.[0-9]+(\\.[0-9]+)?).*" "\\1"
                          Cython_VERSION "${_cython_output}" )
    set( Cython_COMMAND "${Python_EXECUTABLE}" -m cython )
  endif ()
endif ()

include( FindPackageHandleStandardArgs )
find_package_handle_standard_args( Cython
  REQUIRED_VARS
    Cython_COMMAND
  VERSION_VAR
    Cython_VERSION
    )
