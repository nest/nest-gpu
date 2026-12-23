Install NEST GPU
================

The NEST GPU installation procedure is similar to the one of NEST CPU (compare with :ref:`nest:dev_install`).

Requirements
------------

* Currently NEST GPU supports only NVIDIA GPUs and can only be installed on linux systems.

* To build NEST GPU you need `CMake <https://cmake.org/install>`_ (version 3.31 or higher).
  If your system's CMake is older, install a recent one in the venv described below
  (``pip install cmake``).
  You also need the `NVIDIA drivers <https://www.nvidia.com/Download/index.aspx?lang=en-us>`_
  for the GPU card installed in your machine and the
  `NVIDIA CUDA development toolkit <https://developer.nvidia.com/cuda-toolkit>`_ (version 12.0 or higher).
  If you are using Ubuntu, `here <https://linuxhint.com/install-nvidia-drivers-on-ubuntu/>`_
  you can find a guide to install the NVIDIA drivers for the GPU card on your machine.

* The Python interface needs `Python <https://www.python.org/>`_ 3.10 or higher.

* Optional: `Doxygen <https://www.doxygen.nl/>`_ 1.9.1 or higher builds the C++ reference
  documentation of the spatial library (see *Documentation* in the :doc:`CMake Options <cmake_options>`).

* If you want to run parallel simulations with MPI (on per default), you can use `Open MPI <https://www.open-mpi.org/>`_.

* You can obtain the base packages from your system, for example:

.. code-block:: sh

   sudo apt update

   sudo apt install -y \
   cmake \
   openmpi-bin \
   openmpi-common \
   libopenmpi-dev

* Install the CUDA toolkit from `NVIDIA's package repository <https://developer.nvidia.com/cuda-downloads>`_.
  On Ubuntu, add the repository through its keyring package (replace ``ubuntu2404`` with your release,
  e.g. ``ubuntu2204``, and ``x86_64`` with ``sbsa`` on ARM servers) and install the toolkit:

.. code-block:: sh

   wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb
   sudo dpkg -i cuda-keyring_1.1-1_all.deb
   sudo apt update
   sudo apt install -y cuda-toolkit

* ``cuda-toolkit`` installs the newest CUDA. CUDA 13 no longer compiles for GPUs with compute
  capability below 7.5 (the Maxwell, Pascal and Volta generations, e.g. P100 and V100), and each
  CUDA version needs a recent enough GPU driver (see NVIDIA's
  `compatibility table <https://docs.nvidia.com/deploy/cuda-compatibility/>`_).
  For such GPUs or drivers, install a 12.x toolkit instead, e.g. the last 12.x release
  (NEST GPU needs 12.0 or higher):

.. code-block:: sh

   sudo apt install -y cuda-toolkit-12-9

* For these GPUs, also set their architecture when configuring, e.g. ``-Dwith-gpu-arch=70``
  for the V100 (the default is 80; see the :doc:`CMake Options <cmake_options>`).

* The toolkit is installed in ``/usr/local/cuda``; add its compilers to your path, e.g. in your ``.bashrc``:

.. code-block:: sh

   export PATH=/usr/local/cuda/bin:$PATH

* Ubuntu's own ``nvidia-cuda-toolkit`` package is often older than NEST GPU needs:
  Ubuntu 22.04 provides CUDA 11.5, below the required 12.0, and ``cmake`` then stops
  with an error. Ubuntu 24.04 provides CUDA 12.0, which meets the minimum, but CUDA 12.0
  supports host compilers only up to GCC 12, while Ubuntu 24.04's default is GCC 13.
  Use NVIDIA's repository for a current toolkit.

* We recommend to install the following Python packages using a venv environment:

.. code-block:: sh

   python3 -m venv venv-nestgpu
   source venv-nestgpu/bin/activate
   pip install --upgrade pip

   pip install numpy scipy matplotlib mpi4py

NEST GPU installation from source
---------------------------------

* Define the directory where your source code should be available, for example:

.. code-block:: sh

   export SOURCE_DIR=$HOME/repositories/nest-gpu

* Get the source code from GitHub. If you want to use the main branch, run:

.. code-block:: sh

   git clone git@github.com:nest/nest-gpu.git $SOURCE_DIR

Alternatively, you can checkout a specific release or also download a version as a tarball from https://github.com/nest/nest-gpu/releases and unpack it:

.. code-block:: sh

    tar -xzvf nest-gpu-x.tar.gz -C $SOURCE_DIR

* Define the name of your installation, and provide the paths to your preferred build and install directories, then change to the build directory:

.. code-block:: sh

   export NAME=nest-gpu-x
   export BUILD_DIR=$HOME/software/nest-gpu/$NAME/build
   export INSTALL_DIR=$HOME/software/nest-gpu/$NAME/install

   mkdir -pv $BUILD_DIR
   cd $BUILD_DIR

* Configure NEST GPU. For additional ``cmake`` options see the :doc:`CMake Options <cmake_options>`, but for a default installation just run:

.. code-block:: sh

   cmake -DCMAKE_INSTALL_PREFIX:PATH=$INSTALL_DIR $SOURCE_DIR

* Alternatively, install NEST GPU into your venv: activate it and configure without an
  installation prefix:

.. code-block:: sh

   source venv-nestgpu/bin/activate
   cmake $SOURCE_DIR

* The venv then becomes the installation prefix, and ``make install`` puts the ``nestgpu``
  Python package, together with its shared library ``libnestgpu.so``, directly into the
  venv's ``site-packages``. The library records where it found the CUDA and MPI libraries
  at build time, so no ``LD_LIBRARY_PATH`` is needed either. Activating the venv is then
  enough to ``import nestgpu``, and sourcing ``nestgpu_vars.sh`` (next section) is not
  necessary. Without an installation prefix and without an active venv (or conda
  environment), ``cmake`` stops with an error.

* Compile and install NEST GPU - note that you can speed up make by using as many jobs as you have cores available (e.g., ``make -j 8``):

.. code-block:: sh

    make
    make install

* NEST GPU should now be successfully installed on your system.

Environment variables
---------------------

* This section applies to installations with a custom installation prefix (``-DCMAKE_INSTALL_PREFIX``).
  For an installation into the active venv, see above: no variables need to be set.

* To find the installation, the following environment variable is defined in ``nestgpu_vars.sh``:

.. list-table::
   :header-rows: 1
   :widths: 10 30

   * - Variable
     - Description
   * - ``PYTHONPATH``
     - Search path for non-standard Python module locations. Will be newly set or prepended to the already existing
       variable if it is already set. The ``nestgpu`` package finds its shared library ``libnestgpu.so``
       in its own directory.

* You can set the environment variables in your active shell session:

.. code-block:: sh

   source $INSTALL_DIR/bin/nestgpu_vars.sh

* You may want to include this line in your ``.bashrc`` file, so that the environment variables
  are set automatically whenever you open a new terminal.
  If you installed using a venv environment, make sure that this is also loaded.

* If Python does not find the ``nestgpu`` module, your path variables may not be set correctly.
  This may also be the case if Python cannot load the ``nestgpu`` module due to missing or
  incompatible libraries.

Installation tests
------------------

* To quickly check if Python can load the ``nestgpu`` module run:

.. code-block:: sh

   python3 -c "import nestgpu"

* To check the correctness of the NEST GPU installation more in depth you can find some tests in the directory
  ``$SOURCE_DIR/python/tests/static_tests``.
  Each Python script tests a specific feature of the library.
  To run all non-MPI tests you can execute the bash script ``test_all.sh``, and for the MPI-related tests run ``test_mpi.sh``.
  If everything worked well, for every test you should see a line indicating ``TEST PASSED`` or ``MPI TEST PASSED``.

* The build directory also holds tests registered with CTest: run ``ctest`` in it.
  The Python cases need a GPU and use the package as built, so they need no installation;
  the ``install`` cases test an installation into a private directory of the build tree.
  The C++ tests of the spatial library are built with ``-Dwith-cpp-tests=ON``
  (see the :doc:`CMake Options <cmake_options>`).

.. toctree::
   :hidden:

   cmake_options
