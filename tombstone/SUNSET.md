# Sunsetting amzn-nova-forge

Final steps to retire the `amzn-nova-forge` package. Users should migrate to
`sagemaker>=3.19.0`. Do the steps in order: placeholder release first, then
remove old releases, then archive. That way the package always has a safe latest
version, and the name stays reserved.

Two people take part in every PyPI step: one runs it and the other reviews it.

## 1. Build the 2.0.0 placeholder release

```bash
cd tombstone
./build_tombstone.sh
```

The script builds the wheel and sdist, runs `twine check`, checks the wheel
contents, and checks in a clean virtual environment that the package installs and
that `import amzn_nova_forge` raises `ImportError`. It never uploads.

Before you remove anything, save a copy of the current 1.x release files and their
sha256 hashes.

## 2. Publish the placeholder release

Upload it manually. Don't create a GitHub release, because that triggers the
publish workflow.

```bash
twine upload dist/*
```

Then check it in a fresh virtual environment:

```bash
pip install amzn-nova-forge            # installs 2.0.0
python -c "import amzn_nova_forge"     # raises ImportError
```

## 3. Remove the 1.x releases from PyPI

In the PyPI web UI, open the project's releases page. Then, for each 1.x version,
choose Options > Delete. Start with 1.4.11, then go from 1.4.10 down to 1.3.14.

- Delete releases. Don't yank them, because yanked releases can still be installed
  with `==`.
- Don't delete the project. That would free the name for anyone to register.

## 4. Verify

```bash
pip download amzn-nova-forge==1.4.11 --no-deps -d /tmp/x   # fails: no matching distribution
pip download amzn-nova-forge==1.4.10 --no-deps -d /tmp/x   # fails
pip install amzn-nova-forge                                 # installs 2.0.0
curl -s https://pypi.org/pypi/amzn-nova-forge/json | jq '.releases | keys'   # ["2.0.0"]
```

## 5. Archive

1. Disable the PyPI publish workflow in this repository.
2. Add a deprecation notice to the top of the repository README that points to
   `sagemaker>=3.19.0`.
3. On PyPI, choose Settings > Archive project.
4. Revoke the PyPI upload token.
5. Archive this GitHub repository.
