# Releasing rankFD

Releases are published to PyPI from GitHub Actions using PyPI Trusted
Publishing. No long-lived PyPI token is stored in GitHub.

## One-time setup

1. Create and verify a PyPI account at <https://pypi.org/>.
2. At <https://pypi.org/manage/account/publishing/>, add a pending publisher:
   - PyPI project name: `rankFD`
   - Owner: `okumuralab`
   - Repository: `rankFD`
   - Workflow: `publish-to-pypi.yml`
   - Environment: `pypi`
3. In the GitHub repository settings, create an environment named `pypi`.
   Protect it with required reviewers so publication needs manual approval.

The pending publisher creates the PyPI project on its first successful run.

## Publishing a release

1. Update `__version__` in `rankfd/__init__.py`.
2. Run:

   ```sh
   python3 -m unittest discover -s tests -v
   python3 -m build
   python3 -m twine check --strict dist/*
   ```

3. Commit the version change and push it.
4. Create a Git tag matching the version, for example `v0.1.0`, and push it.
5. Create and publish the corresponding GitHub release.
6. Approve the `pypi` environment deployment in GitHub Actions.
7. Verify the release at <https://pypi.org/project/rankFD/>.

PyPI does not allow an uploaded version to be replaced. If a release needs a
fix, increment the version before publishing again.
