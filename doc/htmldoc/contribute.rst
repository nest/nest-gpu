.. _contribute:

Contact us and contribute
=========================

NEST GPU users and developers are encouraged to get in touch via the routes established by NEST simulator:

* You can directly contact us on the :ref:`NEST GPU GitHub repository <contribute_github>`
  by submitting issues for reporting bugs and requesting features.
* We also welcome pull requests for contributing to the source code or the documentation.
  To improve our code quality we use `clang-format <https://clang.llvm.org/docs/ClangFormat.html>`_ for C++/CUDA code
  and `ruff-format <https://docs.astral.sh/ruff/formatter>`_ for Python code.
  Both were added as `pre-commit <https://pre-commit.com>`_ hooks.
  Check `here <https://pre-commit.com/#quick-start>`_ to install these hooks into your development
  and get started with your contributions.
  See also `this short guide <https://nest-simulator.readthedocs.io/en/stable/developer_space/guidelines/coding_guidelines_check.html#pre-commit>`_ on how does a regular development workflow using pre-commit look like.
* You can also contact the NEST community through the :ref:`mailing list <contribute_mailing_list>`
  or in the :ref:`open video conference <contribute_video_conference>`,
  where NEST GPU-specific topics are equally welcome to discuss.
* In general NEST GPU aims to adhere to the development workflow of the NEST simulator.
  You can inspect the
  :doc:`NEST developer space <nest:developer_space/index>`
  for further useful information and guidelines.

.. _contribute_github:

.. card:: NEST GPU GitHub

   Possible features, bugs, or other issues can be discussed on GitHub.
   We encourage our whole community to provide feedback and help contribute to improving our code and documentation.

.. grid:: 3

  .. grid-item-card::
       :link-type: url
       :link: https://github.com/nest/nest-gpu
       :class-card: nest-button

       Open NEST GPU GitHub

  .. grid-item-card::
       :link-type: url
       :link: https://github.com/nest/nest-gpu/issues/new
       :class-card: nest-button

       Submit an issue

  .. grid-item-card::
       :link-type: url
       :link: https://github.com/nest/nest-gpu/compare
       :class-card: nest-button

       Submit a pull request

.. _contribute_mailing_list:

.. card:: Mailing list

  The NEST users mailing list is intended to be a forum for questions on the usage
  of NEST, the exchange of code and general discussions about NEST. The philosophy is that all users profit by sharing their
  experience. All NEST core developers are subscribed to this list and will participate
  in the discussions as far as time allows.

  By subscribing to the mailing list you will also get notified of all NEST related events!

.. grid:: 3

  .. grid-item-card::
       :link-type: doc
       :link: nest:developer_space/guidelines/mailing_list_guidelines
       :class-card: nest-button

       See mailing list

.. _contribute_video_conference:

.. card:: Open video conference

   Every two weeks, we have an open video conference to discuss current issues and developments in NEST.
   We welcome users with questions regarding their implementations or issues they want help solving to join.
   This is an opportunity to have discussions in real time with developers.

   Information for dates and how to join can be found on our GitHub wiki.

.. grid:: 3

  .. grid-item-card::
       :link-type: url
       :link: https://github.com/nest/nest-simulator/wiki/Open-NEST-Developer-Video-Conference
       :class-card: nest-button

       Open video conference wiki

.. _contribute_developer_documentation:

Developer documentation
-----------------------

Developer documentation is generated with `Doxygen <https://www.doxygen.nl/>`_ from the
comments in the C++ source files.

.. note::

   Currently only the spatial library (SAPI), which places nodes in space and generates
   spatially masked connections across MPI ranks and OpenMP threads, has a complete
   doxygen reference.

.. only:: sapi_doxygen and not dirhtml

   `Open the SAPI C++ reference <doxygen/sapi/index.html>`_

.. only:: not sapi_doxygen or dirhtml

   This build of the documentation does not include the SAPI reference. To include it,
   build it before running Sphinx, from the root of the source tree:

   .. code-block:: sh

      cmake -S doc/doxygen -B build-doc
      cmake --build build-doc --target sapi_doc

   Or build it in a NEST GPU build directory with the ``sapi_doc`` target and open
   ``<build_dir>/doc/doxygen/sapi/html/index.html`` (see *Documentation* in the
   :doc:`CMake Options <installation/cmake_options>`).
