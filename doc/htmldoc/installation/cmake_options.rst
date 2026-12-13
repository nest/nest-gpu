==========================
CMake Options for NEST GPU
==========================

NEST GPU is installed with ``cmake`` (at least version 3.31). In the simplest case, the commands::

    cmake -DCMAKE_INSTALL_PREFIX:PATH=<nestgpu_install_dir> <nestgpu_source_dir>
    make
    make install

should build and install NEST GPU to ``nestgpu_install_dir``, which should be an absolute
path.


Options for configuring NEST GPU
================================

NEST GPU allows for several configuration options for custom builds:

..
    Use Cython
    ----------

    +-----------------------------------------------+----------------------------------------------------------------+
    | ``-Dcythonize-pynestpgu=[OFF|ON]``            | Use Cython to cythonize pynestgpukernel.pyx.                   |
    |                                               | If OFF, NEST GPU Python interface has to be build from a       |
    |                                               | pre-cythonized pynestgpukernel.pyx. [default=ON]               |
    +-----------------------------------------------+----------------------------------------------------------------+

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
|                                               | external user modules. [default=OFF]                           |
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

Explicit compiler flags can be given. These options apply to C++ and CUDA sources.

+-----------------------------------------------+----------------------------------------------------------------+
| ``-Dwith-optimize=[OFF|ON|<list;of;flags>]``  | Enable user defined optimizations. When OFF, no optimization   |
|                                               | flags are passed to the compilers. Separate multiple flags by  |
|                                               | ';'. [default=ON (uses '-O3;-march=native;-mtune=native')]     |
+-----------------------------------------------+----------------------------------------------------------------+
| ``-Dwith-warning=[OFF|ON|<list;of;flags>]``   | Enable user defined warnings; for CUDA sources they are passed |
|                                               | to the host compiler. Separate multiple flags by ';'.          |
|                                               | [default=ON (uses '-Wall')]                                    |
+-----------------------------------------------+----------------------------------------------------------------+
| ``-Dwith-debug=[OFF|ON|<list;of;flags>]``     | Enable user defined debug flags. Separate multiple flags by    |
|                                               | ';'. [default=OFF; when ON, '-g' (CUDA: '-g;-G')]              |
+-----------------------------------------------+----------------------------------------------------------------+
| ``-Dwith-static-libc=[OFF|ON]``               | Statically link the C++ runtime (libstdc++ and libgcc).        |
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

Generic build configuration
---------------------------

+-----------------------------------------------+----------------------------------------------------------------+
| ``-Dwith-cpp-tests=[OFF|ON]``                 | Compile the C++ SAPI tests; run them with 'make sapicheck'.    |
|                                               | [default=OFF]                                                  |
+-----------------------------------------------+----------------------------------------------------------------+
| ``-Dwith-version-suffix=[str]``               | Set a user defined version suffix. [default=OFF (no suffix)]   |
+-----------------------------------------------+----------------------------------------------------------------+
