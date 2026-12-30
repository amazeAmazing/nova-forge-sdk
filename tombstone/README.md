# amzn-nova-forge (discontinued)

**This package has been discontinued and contains no functionality.**

All functional releases of `amzn-nova-forge` have been removed from PyPI for security
reasons. This placeholder release only keeps the package name reserved. Importing
`amzn_nova_forge` raises an `ImportError`.

## What to use instead

Use the [SageMaker Python SDK](https://pypi.org/project/sagemaker/) version 3.19.0 or later,
which provides Amazon Nova model customization:

```bash
pip uninstall amzn-nova-forge
pip install "sagemaker>=3.19.0"
```

If you still have an earlier version of `amzn-nova-forge` installed (for example from a
lock file, a cached wheel, or a container image), remove it and migrate to `sagemaker`.

The source repository, [aws/nova-forge-sdk](https://github.com/aws/nova-forge-sdk), is archived and read-only.
