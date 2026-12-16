# cmake/VersionInfo.cmake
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

# NEST_GPU_VERSION_STRING: "<branch>[-<suffix>]@<commit>[-dirty]" from git, or
# "<PROJECT_VERSION>[-<suffix>]" without git or when the source tree is not
# the top of its own git repository (e.g. a release tarball unpacked inside
# another repository). The number itself (PROJECT_VERSION) comes from the
# VERSION file. CMake reconfigures when git's HEAD, its reflog or the current
# branch moves, so the string follows commits; it goes only into
# nestgpu_version.h, which nothing includes, so a new commit recompiles
# nothing. "-dirty" reflects the work tree at configure time.
# NEST_GPU_VERSION_STRING_C is the same string escaped for a C string literal.
function( get_version_info )
  set( versionsuffix "" )
  if ( NEST_GPU_VERSION_SUFFIX )
    set( versionsuffix "-${NEST_GPU_VERSION_SUFFIX}" )
  endif ()
  set( version_string "${PROJECT_VERSION}${versionsuffix}" )

  find_package( Git QUIET )
  set( own_repository OFF )
  if ( Git_FOUND )
    execute_process( COMMAND "${GIT_EXECUTABLE}" rev-parse --show-toplevel
      WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}"
      RESULT_VARIABLE git_result OUTPUT_VARIABLE git_toplevel
      OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET )
    if ( git_result EQUAL 0 )
      get_filename_component( git_toplevel "${git_toplevel}" REALPATH )
      get_filename_component( source_dir "${PROJECT_SOURCE_DIR}" REALPATH )
      if ( git_toplevel STREQUAL source_dir )
        set( own_repository ON )
      endif ()
    endif ()
  endif ()

  if ( own_repository )
    # Fails in a repository without commits: then the release number stays.
    execute_process( COMMAND "${GIT_EXECUTABLE}" rev-parse --short HEAD
      WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}"
      RESULT_VARIABLE git_result OUTPUT_VARIABLE git_hash
      OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET )
    if ( NOT git_result EQUAL 0 )
      set( own_repository OFF )
    endif ()
  endif ()

  if ( own_repository )
    execute_process( COMMAND "${GIT_EXECUTABLE}" rev-parse --abbrev-ref HEAD
      WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}"
      OUTPUT_VARIABLE git_branch OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET )
    execute_process( COMMAND "${GIT_EXECUTABLE}" diff --quiet HEAD
      WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}"
      RESULT_VARIABLE git_dirty ERROR_QUIET )
    set( dirty "" )
    if ( NOT git_dirty EQUAL 0 )
      set( dirty "-dirty" )
    endif ()
    set( version_string "${git_branch}${versionsuffix}@${git_hash}${dirty}" )

    # Reconfigure when HEAD, its reflog (also after git gc packed the branch
    # ref) or the branch it points to moves.
    execute_process( COMMAND "${GIT_EXECUTABLE}" symbolic-ref -q HEAD
      WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}"
      OUTPUT_VARIABLE git_ref OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET )
    set( git_path_args --git-path HEAD --git-path logs/HEAD --git-path packed-refs )
    if ( git_ref )
      list( APPEND git_path_args --git-path "${git_ref}" )
    endif ()
    execute_process( COMMAND "${GIT_EXECUTABLE}" rev-parse ${git_path_args}
      WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}"
      OUTPUT_VARIABLE git_files OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET )
    string( REPLACE "\n" ";" git_files "${git_files}" )
    foreach ( file IN LISTS git_files )
      cmake_path( ABSOLUTE_PATH file BASE_DIRECTORY "${PROJECT_SOURCE_DIR}" )
      if ( EXISTS "${file}" )
        set_property( DIRECTORY "${PROJECT_SOURCE_DIR}" APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${file}" )
      endif ()
    endforeach ()
  endif ()

  # A branch name may contain characters that end a C string literal.
  string( REPLACE "\\" "\\\\" version_string_c "${version_string}" )
  string( REPLACE "\"" "\\\"" version_string_c "${version_string_c}" )
  set( NEST_GPU_VERSION_STRING "${version_string}" PARENT_SCOPE )
  set( NEST_GPU_VERSION_STRING_C "${version_string_c}" PARENT_SCOPE )
endfunction()
