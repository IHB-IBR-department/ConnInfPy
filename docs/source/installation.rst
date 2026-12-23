Installation
============

ConnInfPy supports Python **3.12, 3.13 and 3.14** (enforced by the package
metadata, so ``pip`` refuses other versions instead of failing later inside
``numba``).

From PyPI
---------

.. code-block:: bash

    python -m pip install conninfpy

To add the Streamlit app, quote the extra so the shell does not treat ``[app]``
as a glob pattern:

.. code-block:: bash

    python -m pip install "conninfpy[app]"

Dependencies are resolved on installation; a source checkout is not needed.

From a clone (development version)
----------------------------------

Use this to work on ConnInfPy itself or to try changes that are not released
yet:

.. code-block:: bash

    git clone https://github.com/IHB-IBR-department/ConnInfPy.git
    cd ConnInfPy
    conda create -n conninfpy python=3.13 -y
    conda activate conninfpy
    python -m pip install -e .

From a built artifact
----------------------

After ``python -m pip install build``, ``python -m build`` produces
``dist/conninfpy-<version>-py3-none-any.whl`` and
``dist/conninfpy-<version>.tar.gz``. Either installs with its dependencies and
the bundled atlas data, and the checkout is no longer needed afterwards. Run
these commands from the folder containing the built files:

.. code-block:: bash

    python -m pip install build
    python -m build
    python -m pip install ./conninfpy-<version>-py3-none-any.whl   # or the .tar.gz

To add the Streamlit app when installing a wheel, use a quoted PEP 508 direct
reference so ``[app]`` is not lost to shell globbing (appending ``[app]`` to a
plain wheel filename does not select the extra):

.. code-block:: bash

    python -m pip install "conninfpy[app] @ file://$(pwd)/conninfpy-<version>-py3-none-any.whl"

Optional extras
---------------

=================  ==============================================================
Extra              Adds
=================  ==============================================================
``[app]``          Streamlit interface (``streamlit``, ``networkx``, ``nilearn``)
``[full]``         ``networkx``
``[notebooks]``    Jupyter, for the tutorials in ``examples/notebooks/``
``[dev]``          ``pytest``, Sphinx and the other tools used to test and build the docs
=================  ==============================================================

For example ``python -m pip install "conninfpy[app,dev]"``, or
``python -m pip install -e ".[app,dev]"`` inside a clone. Contributor setup is
described in ``CONTRIBUTE.md``.

Data archive (optional)
-----------------------

The single data archive is ``conninfpy-demo-v2.zip``; it contains
``visualization/START_HERE.html`` and a two-CSV connectogram example. There is
no second archive and no nested ZIP. From the folder containing the archive,
verify it without writing anything, then extract only that component:

.. code-block:: bash

    conninfpy download-examples --from-file ./conninfpy-demo-v2.zip --dataset visualization --verify-only
    conninfpy download-examples --from-file ./conninfpy-demo-v2.zip --dataset visualization --dest ./work
    cd work/visualization
    conninfpy plot connectogram --adjacency-matrix adjacency.csv --rois rois.csv --preview-only
    conninfpy plot connectogram --adjacency-matrix adjacency.csv --rois rois.csv --out example.png

``--dataset visualization`` is for selective local verification or extraction of
that component only; other archive components are advanced material. Bundled
atlas metadata ships in the wheel; repository demo datasets, manifests and
example configs require a source checkout. Third-party atlas caches are an
optional download (``conninfpy download-atlases``) and some files require manual
acquisition. The connectogram example needs neither participant data nor a
statistical run.

Requirements
------------

Core: ``numpy``, ``scipy``, ``pandas``, ``matplotlib``,
``numba``, ``scikit-learn``, ``joblib``, ``threadpoolctl``, ``pyyaml``,
``nibabel>=3.2``.

.. note::
   **Without numba.** If ``numba`` / ``llvmlite`` cannot be installed on your
   platform, install without dependencies and add the rest by hand:

   .. code-block:: bash

       python -m pip install conninfpy --no-deps
       python -m pip install numpy scipy pandas matplotlib scikit-learn joblib threadpoolctl pyyaml "nibabel>=3.2"

   Which code runs instead depends on the method and scoring path: exact TFNBS
   (``n=None``) executes its pure-Python graph and block sweeps, exact
   NI-TFNBS / FBC-TFNBS use vectorized NumPy, and the legacy threshold grid
   (an explicit ``n``) plus NBS use their SciPy implementations. The active
   fallback backend is logged once per call, e.g. ``Numba is not installed;
   TFNBS (exact) is running on the 'python' fallback backend.``
   The permutations, the correction and the
   significance level are not affected by this choice; the runtime of the
   uncompiled paths is not benchmarked here. ``conninfpy info`` reports whether
   ``numba`` was found.
   ``nibabel`` is not optional — the atlas and the interpretation step read
   their label images with it, so annotation fails without it even though the
   statistics still run.
