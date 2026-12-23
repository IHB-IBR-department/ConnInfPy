Installation
============

ConnInfPy supports Python **3.12, 3.13 and 3.14** (enforced by the package
metadata, so ``pip`` refuses other versions instead of failing later inside
``numba``).

From PyPI
---------

In an activated virtual environment, install the Python API and CLI from
`PyPI <https://pypi.org/project/conninfpy/>`_ and check the installation.

.. code-block:: bash

    python -m pip install conninfpy
    conninfpy info
    conninfpy selftest

For the interactive workspace, install the app extra. It includes the API
and CLI. The app runs locally and opens in a browser.

.. code-block:: bash

    python -m pip install "conninfpy[app]"
    conninfpy app

For a specific version, use a pin such as
``python -m pip install "conninfpy[app]==1.1.1"``.

The third-party Brainnetome (BNA-246) and SUIT cerebellar atlases are not
bundled. SUIT is fetched by ``conninfpy download-atlases --atlas suit
--accept-licenses``. For Brainnetome, ``conninfpy download-atlases --atlas bna
--accept-licenses`` downloads the BrainMap profiles only: five files are
acquired manually from https://atlas.brainnetome.org/download.html, placed in
one folder and imported with ``conninfpy download-atlases --atlas bna
--from-dir <folder> --accept-licenses``. The command lists the files and
exits nonzero until they are in place; ``conninfpy download-atlases --atlas
all --verify-only`` then reports ``14/14 valid``.

From a clone (development version)
----------------------------------

.. code-block:: bash

    git clone https://github.com/IHB-IBR-department/ConnInfPy.git
    cd ConnInfPy
    conda create -n conninfpy python=3.13 -y
    conda activate conninfpy
    python -m pip install -e .

From a built artifact
----------------------

After ``python -m pip install build``, run ``python -m build`` from the
repository root to create a wheel and source distribution in ``dist/``.
Install either file with ``python -m pip install <path>``, replacing
``<path>`` with the actual filename. For the app extra, use a direct
reference to the wheel, for example on macOS or Linux:

.. code-block:: bash

    # In a clean build directory with exactly one wheel
    set -- dist/conninfpy-*.whl
    python -m pip install "conninfpy[app] @ file://$(pwd)/$1"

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

For example ``python -m pip install -e ".[app,dev]"``. Contributor setup is
described in ``CONTRIBUTE.md``.

Data archive (optional)
-----------------------

The example archive (https://doi.org/10.5281/zenodo.25562707, shown here as
``conninf_examples.zip``) contains ``visualization/START_HERE.html`` and a
two-CSV connectogram example. There is no second archive and no nested ZIP.
From the folder containing the archive, verify it without writing anything,
then extract only that component:

.. code-block:: bash

    conninfpy download-examples --from-file ./conninf_examples.zip --dataset visualization --verify-only
    conninfpy download-examples --from-file ./conninf_examples.zip --dataset visualization --dest ./work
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
``nibabel>=3.2``, ``openpyxl`` (``.xlsx`` phenotype tables and the Brainnetome
source table).

.. note::
   **Without numba.** If ``numba`` / ``llvmlite`` cannot be installed on your
   platform, install without dependencies and add the rest by hand:

   .. code-block:: bash

       python -m pip install -e . --no-deps
       python -m pip install numpy scipy pandas matplotlib scikit-learn joblib threadpoolctl pyyaml "nibabel>=3.2" openpyxl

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
