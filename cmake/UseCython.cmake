# Define functions to create Cython modules.
#
# For more information on the Cython project, see https://cython.org/.
# "Cython is a language that makes writing C extensions for the Python language
# as easy as Python itself."
#
# To use it, first include this file.
#
#   include( UseCython )
#
# Then call cython_add_module to create a Python extension module.
#
#   cython_add_module( <module_name> <src1> <src2> ... <srcN> )
#
# To create a standalone executable that embeds the Python interpreter, the
# function
#
#   cython_add_standalone_executable( <executable_name> [MAIN_MODULE src1] <src1> <src2> ... <srcN> )
#
# If a MAIN_MODULE source is specified, the "if __name__ == '__main__':" from
# that module is used as the C main() method for the executable. Without
# MAIN_MODULE, the source with the same basename as <executable_name> is the
# main module.
#
# Where <module_name> is the name of the resulting Python module and
# <src1> <src2> ... are source files to be compiled into the module, e.g. *.pyx,
# *.py, *.c, *.cxx, etc. A module takes exactly one *.pyx or *.py source, and
# <module_name> must equal its basename: Python imports the module through
# the PyInit_<basename> function Cython generates. A CMake target is created
# with name <module_name>. This can be used for target_link_libraries(), etc.
#
# The include directories of the current directory (include_directories())
# are passed to Cython to search for *.pxd files. Cython writes a dependency
# file for each generated source, so changes to cimported *.pxd files and
# included headers trigger a rebuild.
#
# Cache variables that effect the behavior include:
#
#  CYTHON_ANNOTATE
#  CYTHON_NO_DOCSTRINGS
#  CYTHON_FLAGS
#
# Source file properties that effect the build process are
#
#  CYTHON_IS_CXX
#
# If this is set of a *.pyx file with CMake set_source_files_properties()
# command, the file will be compiled as a C++ file.
#
# See also FindCython.cmake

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

# Extension modules need the Python headers; only the Cython build needs them.
find_package( Python 3.10 REQUIRED COMPONENTS Interpreter Development.Module )
find_package( Cython REQUIRED )

# Cython generates C unless CYTHON_IS_CXX is set, and a project may enable only
# C++ (and CUDA). enable_language() must be called at file scope, so here.
get_property( _cython_languages GLOBAL PROPERTY ENABLED_LANGUAGES )
if ( NOT "C" IN_LIST _cython_languages )
  enable_language( C )
endif ()

# Configuration options.
set( CYTHON_ANNOTATE OFF
    CACHE BOOL "Create an annotated .html file when compiling *.pyx." )
set( CYTHON_NO_DOCSTRINGS OFF
    CACHE BOOL "Strip docstrings from the compiled module." )
set( CYTHON_FLAGS "" CACHE STRING
    "Extra flags to the cython compiler, as on a command line." )
mark_as_advanced( CYTHON_ANNOTATE CYTHON_NO_DOCSTRINGS CYTHON_FLAGS )

# compile_pyx( <name> <generated_file_var> <pyx_file> [<extra cython flags>...] )
# Adds the command that generates <name>.c (or <name>.cxx with CYTHON_IS_CXX)
# in the current binary directory from <pyx_file>, and returns its path.
function( compile_pyx _name generated_file pyx_file )
  get_source_file_property( is_cxx "${pyx_file}" CYTHON_IS_CXX )
  if ( is_cxx )
    set( cxx_arg "--cplus" )
    set( extension "cxx" )
  else ()
    set( cxx_arg "" )
    set( extension "c" )
  endif ()

  get_filename_component( pyx_location "${pyx_file}" ABSOLUTE )
  get_filename_component( pyx_path "${pyx_location}" DIRECTORY )
  get_directory_property( include_dirs INCLUDE_DIRECTORIES )
  set( include_args "-I" "${pyx_path}" )
  foreach ( dir IN LISTS include_dirs )
    list( APPEND include_args "-I" "${dir}" )
  endforeach ()

  set( option_args "" )
  if ( CYTHON_ANNOTATE )
    list( APPEND option_args "--annotate" )
  endif ()
  if ( CYTHON_NO_DOCSTRINGS )
    list( APPEND option_args "--no-docstrings" )
  endif ()
  if ( CMAKE_BUILD_TYPE MATCHES "^(Debug|RelWithDebInfo)$" )
    list( APPEND option_args "--gdb" )
  endif ()
  # CYTHON_FLAGS is a command-line string such as "-X boundscheck=False";
  # VERBATIM would pass it as one argument.
  separate_arguments( cython_flags NATIVE_COMMAND "${CYTHON_FLAGS}" )

  set( output "${CMAKE_CURRENT_BINARY_DIR}/${_name}.${extension}" )
  # --depfile writes <output>.dep, in Makefile syntax, with the *.pxd files
  # and headers the source depends on.
  add_custom_command( OUTPUT "${output}"
      COMMAND ${Cython_COMMAND} ${cxx_arg} -3 --depfile ${include_args}
              ${option_args} ${cython_flags} ${ARGN}
              --output-file "${output}" "${pyx_location}"
      DEPENDS "${pyx_location}"
      DEPFILE "${output}.dep"
      COMMENT "Compiling Cython source ${pyx_file} for ${_name}"
      VERBATIM
      )
  set( ${generated_file} "${output}" PARENT_SCOPE )
endfunction()

# Splits sources into Cython (*.pyx, *.py) and others.
function( _cython_split_sources pyx_var other_var )
  set( pyx_sources "" )
  set( other_sources "" )
  foreach ( file IN LISTS ARGN )
    if ( file MATCHES "\\.pyx?$" )
      list( APPEND pyx_sources "${file}" )
    else ()
      list( APPEND other_sources "${file}" )
    endif ()
  endforeach ()
  set( ${pyx_var} "${pyx_sources}" PARENT_SCOPE )
  set( ${other_var} "${other_sources}" PARENT_SCOPE )
endfunction()

# cython_add_module( <name> src1 src2 ... srcN )
# Build the Cython Python module.
function( cython_add_module _name )
  _cython_split_sources( pyx_sources other_sources ${ARGN} )
  list( LENGTH pyx_sources pyx_count )
  if ( NOT pyx_count EQUAL 1 )
    message( FATAL_ERROR "cython_add_module( ${_name} ): give exactly one *.pyx or *.py source (got ${pyx_count})." )
  endif ()
  compile_pyx( ${_name} generated_file ${pyx_sources} )
  # MODULE + WITH_SOABI: the extension file name the interpreter imports
  # (e.g. name.cpython-314-x86_64-linux-gnu.so), linked against the Python
  # module target, not libpython.
  Python_add_library( ${_name} MODULE WITH_SOABI ${generated_file} ${other_sources} )
endfunction()

# cython_add_standalone_executable( _name [MAIN_MODULE src3.py] src1 src2 ... srcN )
# Creates a standalone executable from the given sources.
function( cython_add_standalone_executable _name )
  # An embedded interpreter links libpython.
  find_package( Python 3.10 REQUIRED COMPONENTS Development.Embed )
  cmake_parse_arguments( PARSE_ARGV 1 cython_arguments "" "MAIN_MODULE" "" )
  _cython_split_sources( pyx_sources other_sources ${cython_arguments_UNPARSED_ARGUMENTS} )

  set( main_module "${cython_arguments_MAIN_MODULE}" )
  if ( NOT main_module )
    foreach ( file IN LISTS pyx_sources )
      get_filename_component( file_we "${file}" NAME_WE )
      if ( file_we STREQUAL _name )
        set( main_module "${file}" )
      endif ()
    endforeach ()
  endif ()
  if ( NOT main_module )
    message( FATAL_ERROR "cython_add_standalone_executable( ${_name} ): main module not found." )
  endif ()
  list( REMOVE_ITEM pyx_sources "${main_module}" )

  set( generated_sources "" )
  foreach ( file IN LISTS pyx_sources )
    get_filename_component( file_we "${file}" NAME_WE )
    compile_pyx( "${file_we}_static" generated_file "${file}" )
    list( APPEND generated_sources "${generated_file}" )
  endforeach ()
  get_filename_component( main_module_we "${main_module}" NAME_WE )
  compile_pyx( "${main_module_we}_static" generated_file "${main_module}" --embed )

  add_executable( ${_name} ${generated_file} ${generated_sources} ${other_sources} )
  target_link_libraries( ${_name} PRIVATE Python::Python )
endfunction()
