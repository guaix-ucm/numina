
.. _release:

*******************
Releasing a version
*******************

The version is computed by setuptools-scm from the last tag of git, it is not
written in the code. The packages are built and uploaded to PyPI by GitHub
Actions when a release is published in GitHub, and Zenodo archives each
release with its own DOI.

In the examples, ``X.Y.Z`` is the new version, ``upstream`` is the repository
``guaix-ucm/numina`` and ``gh`` is the command line tool of GitHub.

Before the release
==================

#. Choose the number. A version with new features or with changes in the API
   increases ``Y``, a version with only fixes increases ``Z``. The merged pull
   requests are in the milestone ``Numina X.Y.x``.

#. Review the deprecations. An API is deprecated with a warning during at least
   one release cycle before it is removed, and it is not removed while the
   released versions of the pipelines (``megaradrp``, ``pyemir``) use it. The
   messages of the warnings must not announce a version already released::

      git grep -nE "removed in|deprecated::" src

#. Work in a clean copy of the commit that is going to be released::

      git fetch upstream --tags
      git worktree add --detach ../numina-release upstream/main
      cd ../numina-release

   Do not install from a repository with an old ``build`` directory, its files
   end up in the package. An archive made with ``git archive`` lacks the data
   files, since setuptools-scm needs the repository to list them.

Checks
======

#. The tests with all the supported versions of Python, with the slow tests::

      tox -e py311,py312,py313,py314,py315 -- --runslow

#. The documentation, the style and the types. The type check is not in the
   continuous integration. It needs the compiled modules in the source tree::

      tox -e docs
      tox -e codestyle
      pre-commit run --all-files
      python setup.py build_ext --inplace
      tox -e typecheck

   Each new error is fixed or, if it is a false positive that cannot be avoided
   in the code, added to ``.basedpyright/baseline.json``::

      tox -e typecheck -- --writebaseline

#. The packages::

      SETUPTOOLS_SCM_PRETEND_VERSION=X.Y.Z python -m build
      twine check dist/*

#. The pipelines. Install the wheel in a new environment for each pipeline and
   run its tests, both with its last released version and with its main branch.
   The released versions must keep working with the new Numina::

      pip install dist/numina-X.Y.Z-*.whl
      cd ../megaradrp
      pip install ".[test]" pytest-remotedata
      pytest --remote-data

#. The continuous integration of ``main``, and the wheels of all the platforms,
   that are built without uploading them by the workflow *Build wheels
   manually*::

      gh run list -R guaix-ucm/numina -b main
      gh workflow run manual.yml -R guaix-ucm/numina --ref main

   A job of macOS cancelled after 15 minutes without any step had no machine
   available, it is not a failure of the tests. Run it again with
   ``gh run rerun ID --failed``.

Release
=======

#. Write the release notes from the commits since the last version, with the
   sections *New*, *Changes*, *Fixes*, *Deprecated* and *Removed*. Say if the
   results of the pipelines change::

      git log vA.B.C..upstream/main

#. Update ``version`` and ``date-released`` in ``CITATION.cff``, commit it and
   push it to ``main``. The date is the one of the publication.

#. Create a signed tag in that commit and push it::

      git tag -s vX.Y.Z -m "Release vX.Y.Z"
      git push upstream vX.Y.Z

#. Create the release in GitHub as a draft, and review it::

      gh release create vX.Y.Z -R guaix-ucm/numina --verify-tag --draft \
          --title "Release vX.Y.Z" --notes-file notes.md

#. Wait until the tests of ``main`` finish: their jobs of macOS compete with
   the wheels for the machines, at most 5 jobs of macOS run at once.

#. Publish the draft. This starts the workflow *Build wheels and upload to
   PyPI* (``upload.yml``). When the packages are built, the workflow waits
   until a reviewer of the environment ``release`` approves the upload in the
   page of the workflow. Nothing is uploaded until all the wheels are built: if
   a job is cancelled because there are no machines of macOS, run it again with
   ``gh run rerun ID --failed``, the tag and the release do not change. A
   version uploaded to PyPI cannot be replaced: if something is wrong, a new
   version is needed.

After the release
=================

#. Check that the workflow has finished, that PyPI has the source archive and
   the wheels of all the platforms and versions of Python, and that the
   version can be installed in a new environment::

      pip install numina==X.Y.Z
      python -c "import numina; print(numina.__version__)"

#. Check the new record in `Zenodo <https://doi.org/10.5281/zenodo.593638>`_
   and the documentation in Read the Docs.

#. Close the milestone.

#. Increase the minimum version of Numina in the pipelines that need the new
   features. Their pull requests can only pass the continuous integration once
   the version is in PyPI.
