==========================
CMake Options for NEST GPU
==========================

NEST GPU is installed with ``cmake`` (at least version 3.31). In the simplest case, the commands::

    cmake -DCMAKE_INSTALL_PREFIX:PATH=<nestgpu_install_dir> <nestgpu_source_dir>
    make
    make install

should build and install NEST GPU to ``nestgpu_install_dir``. A relative path is taken
relative to the directory ``cmake`` is run from (usually the build directory). Without ``-DCMAKE_INSTALL_PREFIX``, the active Python
virtual environment (venv or conda) is the installation prefix, and the ``nestgpu``
package is installed into its ``site-packages``; without an active environment, ``cmake``
stops with an error.

The source tree also has CMake presets (``cmake --list-presets``), which build in
``build/<preset>`` inside the source tree:

- ``default``: the default options, e.g. ``cmake --preset default -DCMAKE_INSTALL_PREFIX:PATH=<nestgpu_install_dir>``,
  then ``cmake --build --preset default`` and ``cmake --install build/default``.
- ``dev``: also the C++ SAPI tests, ``with-sapi-werror`` (SAPI warnings are errors) and
  ``compile_commands.json`` for editors; run the tests
  with ``ctest --preset dev`` (all) or ``ctest --preset sapi`` (C++ SAPI tests only).


Options for configuring NEST GPU
================================

NEST GPU allows for several configuration options for custom builds:

Set GPU architecture
--------------------

See `here <https://arnon.dk/matching-sm-architectures-arch-and-gencode-for-various-nvidia-cards/>`_
to choose the best NVIDIA GPU architecture for your GPU card.

+-----------------------------------------------+----------------------------------------------------------------+
| ``-Dwith-gpu-arch=<list>``                    | GPU compute architectures: a list such as '80;90', each with   |
|                                               | an optional '-real' or '-virtual' suffix, or 'native' (the     |
|                                               | GPUs of the build machine), 'all', 'all-major'. A value given  |
|                                               | as -DCMAKE_CUDA_ARCHITECTURES or in the CUDAARCHS environment  |
|                                               | variable takes precedence; -UCMAKE_CUDA_ARCHITECTURES returns  |
|                                               | to with-gpu-arch. [default=80]                                 |
+-----------------------------------------------+----------------------------------------------------------------+

Change parallelization scheme
-----------------------------

+-----------------------------------------------+----------------------------------------------------------------+
| ``-Dwith-mpi=[OFF|ON|<path>]``                | Build with MPI parallelization. To use a specific MPI, give    |
|                                               | its install path. [default=ON]                                 |
+-----------------------------------------------+----------------------------------------------------------------+
| ``-Dwith-openmp=[OFF|ON|<path>]``             | Build with OpenMP parallelization. To use a specific OpenMP,   |
|                                               | give its install path. [default=ON]                            |
+-----------------------------------------------+----------------------------------------------------------------+

External libraries
------------------

+-----------------------------------------------+----------------------------------------------------------------+
| ``-Dwith-ltdl=[OFF|ON|<path>]``               | Build with ltdl library. To use a specific ltdl, give its      |
|                                               | install path. NEST GPU uses ltdl for dynamic loading of        |
|                                               | external user modules, which needs the shared runtime (not     |
|                                               | with with-static-runtime). [default=OFF]                       |
+-----------------------------------------------+----------------------------------------------------------------+
| ``-Dwith-libraries=<list;of;libraries>``      | Link additional libraries. Give full path. Separate multiple   |
|                                               | libraries by ';'. [default=OFF]                                |
+-----------------------------------------------+----------------------------------------------------------------+
| ``-Dwith-includes=<list;of;includes>``        | Add additional include paths. Give full path without '-I'.     |
|                                               | Separate multiple include paths by ';'. [default=OFF]          |
+-----------------------------------------------+----------------------------------------------------------------+
| ``-Dwith-defines=<list;of;defines>``          | Additional defines, e.g. '-DXYZ=1'. Separate multiple defines  |
|                                               | by ';'. [default=OFF]                                          |
+-----------------------------------------------+----------------------------------------------------------------+

Compiler options
----------------

Explicit compiler flags can be given, separately for C++ and CUDA sources, as lists separated by ';'. The CUDA lists are passed to nvcc as they are: host-compiler flags take '-Xcompiler=', as one token (or 'SHELL:-Xcompiler <flag>'), because CMake removes repeated options and keeps the first occurrence.

+-----------------------------------------------+----------------------------------------------------------------+
| ``-Dwith-cxx-optimize=[OFF|ON|<list>]``       | C++ optimization flags. When OFF, none are passed. [default=ON |
|                                               | (uses '-O3;-march=native;-mtune=native')]                      |
+-----------------------------------------------+----------------------------------------------------------------+
| ``-Dwith-cuda-optimize=[OFF|ON|<list>]``      | CUDA (nvcc) optimization flags. When OFF, none are passed.     |
|                                               | [default=ON (uses                                              |
|                                               | '-O3;-Xcompiler=-march=native;-Xcompiler=-mtune=native')]      |
+-----------------------------------------------+----------------------------------------------------------------+
| ``-Dwith-cxx-warning=[OFF|ON|<list>]``        | C++ warning flags. When OFF, none are passed, and the SAPI     |
|                                               | library and its tests get no extra warnings either. SAPI's     |
|                                               | flags come after the list, so a '-Wno-...' in it does not turn |
|                                               | them off for SAPI. [default=ON (uses '-Wall'; the SAPI library |
|                                               | also gets '-Wextra;-pedantic;-Wconversion;-Wsign-conversion;   |
|                                               | -Wfloat-conversion', its tests '-Wextra;-pedantic')]           |
+-----------------------------------------------+----------------------------------------------------------------+
| ``-Dwith-sapi-werror=[OFF|ON]``               | Treat warnings in the SAPI library and its tests as errors     |
|                                               | ('-Werror'), for CI: a newer compiler can add warnings, so it  |
|                                               | is off by default. [default=OFF]                               |
+-----------------------------------------------+----------------------------------------------------------------+
| ``-Dwith-cuda-warning=[OFF|ON|<list>]``       | CUDA (nvcc) warning flags. When OFF, none are passed.          |
|                                               | [default=ON (uses '-Xcompiler=-Wall')]                         |
+-----------------------------------------------+----------------------------------------------------------------+
| ``-Dwith-cxx-debug=[OFF|ON|<list>]``          | C++ debug flags. [default=OFF; when ON, uses '-g']             |
+-----------------------------------------------+----------------------------------------------------------------+
| ``-Dwith-cuda-debug=[OFF|ON|<list>]``         | CUDA (nvcc) debug flags. '-G' turns off device optimization    |
|                                               | and adds no host debug information, which needs '-g'.          |
|                                               | [default=OFF; when ON, uses '-g;-G']                           |
+-----------------------------------------------+----------------------------------------------------------------+
| ``-Dwith-static-runtime=[OFF|ON]``            | Link the CUDA runtime, cuRAND and the C++ runtime (libstdc++,  |
|                                               | libgcc) statically. The CUDA driver, MPI, OpenMP and the C     |
|                                               | library stay shared. libnestgpu.so then exports only its C     |
|                                               | API, not the C++ classes, and with-ltdl cannot be used.        |
|                                               | [default=OFF]                                                  |
+-----------------------------------------------+----------------------------------------------------------------+

CUDA options
------------

+-----------------------------------------------+----------------------------------------------------------------+
| ``-Dwith-maxrregcount=[int]``                 | Set the maximum number of registers per thread of CUDA kernels |
|                                               | (nvcc --maxrregcount). [default=55]                            |
+-----------------------------------------------+----------------------------------------------------------------+
| ``-Dwith-ptxas-options=[<list;of;flags>]``    | Options passed to ptxas (nvcc --ptxas-options). Separate       |
|                                               | multiple flags by ';'. [default=OFF]                           |
+-----------------------------------------------+----------------------------------------------------------------+

Documentation
-------------

If `Doxygen <https://www.doxygen.nl/>`_ (1.9.1 or higher) is found, the target ``sapi_doc`` builds the
C++ reference documentation of the spatial library (SAPI) into ``<build_dir>/doc/doxygen/sapi/html``,
with its warnings in ``<build_dir>/doc/doxygen/sapi/warnings.log``; the target ``doc`` builds all
documentation. Neither is part of the default build::

    cmake --build <build_dir> --target sapi_doc

When built, ``make install`` also installs the HTML documentation to
``<nestgpu_install_dir>/share/doc/nestgpu/sapi`` (``CMAKE_INSTALL_DOCDIR``); otherwise it
installs none. Doxygen does not delete pages from earlier runs, and the install copies
everything in ``<build_dir>/doc/doxygen/sapi/html``: build in a fresh build directory for
an exact set.

The documentation can also be configured on its own, without the CUDA toolkit, from the
``doc/doxygen`` directory of the source tree::

    cmake -S <nestgpu_source_dir>/doc/doxygen -B <doc_build_dir>
    cmake --build <doc_build_dir> --target sapi_doc

+-----------------------------------------------+----------------------------------------------------------------+
| ``-Dwith-doxygen-werror=[OFF|ON]``            | Treat doxygen warnings as errors, for CI: the warnings are     |
|                                               | still written to the log, then the target fails.               |
|                                               | [default=OFF]                                                  |
+-----------------------------------------------+----------------------------------------------------------------+

Generic build configuration
---------------------------

+-----------------------------------------------+----------------------------------------------------------------+
| ``-Dwith-cpp-tests=[OFF|ON]``                 | Compile the C++ SAPI tests; run them with 'make sapicheck' or  |
|                                               | 'ctest -L sapi' (all tests: 'ctest' in the build directory).   |
|                                               | [default=OFF]                                                  |
+-----------------------------------------------+----------------------------------------------------------------+
| ``-Dwith-version-suffix=[str]``               | Set a user defined version suffix. [default=OFF (no suffix)]   |
+-----------------------------------------------+----------------------------------------------------------------+
| ``-DNESTGPU_PYTHON_INSTALL_DIR=<dir>``        | Directory, relative to the installation prefix, that receives  |
|                                               | the ``nestgpu`` Python package. [default: the interpreter's    |
|                                               | site-packages when it lies inside the prefix, else             |
|                                               | <libdir>/pythonX.Y/site-packages, where <libdir> is usually    |
|                                               | lib (lib64 on some distributions)]                             |
+-----------------------------------------------+----------------------------------------------------------------+
