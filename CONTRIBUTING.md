# Contributing

Start from a fresh checkout and a Python 3.11 or 3.12 virtual environment. Run commands from the repository root.

```sh
python -m pip install -c requirements/ci-constraints.txt -e ".[dev,cifar]"
python -m ruff check src scripts tests
python -m ruff format --check src scripts tests
python -m mypy
python -m pytest --cov=theta_rebound
python -m build
```

The test suite uses small tensors and temporary files. It does not need a Theta checkpoint or network access. CI runs on Linux and Windows. It checks formatting, lint, package types, branch-aware test coverage, the source distribution and the installed wheel.

## Change a numerical routine

1. Write a regression test with a small deterministic input. Include a failure case when changing a numerical or data validation boundary.
2. Check both the edited entries and the untouched entries. Keep the float64 solve and float32 writeback explicit.
3. Run the [archived replay](docs/reproduction.md) if the source checkpoints and caches are available. Report any changed digest, paired count or input fingerprint.
4. Document behavioral changes in [the changelog](CHANGELOG.md). Keep derivations in [the method guide](docs/algorithm.md) and command usage in help text.

## Handle artifacts

Keep raw data, weights, feature caches, credentials, virtual environments and local paths out of contributions. Place generated files in a new directory under `artifacts/`. Check model names, relative paths, row IDs and file fingerprints before sharing reports.

Write code, messages and documentation in English. Use descriptive names and small functions. Keep explanations in the guides and omit code comments and docstrings.

## Review a distribution

Build in a clean checkout. Inspect the source archive for the guides, tests, scripts, reference files and example manifests. The wheel should contain only the importable package and its distribution metadata.

In a separate environment with the runtime dependencies installed, use the following commands from outside the checkout. Replace `path/to/dist` with the build directory.

```sh
python -m pip install --no-deps --no-index --find-links path/to/dist theta-rebound-editing
theta-rebound --version
python -m theta_rebound.demo demo
theta-rebound edit --manifest demo/trajectory.json --dataset toy --spec demo/spec.json --output demo/edited.safetensors
theta-rebound evaluate --manifest demo/trajectory.json --dataset toy --candidate demo/edited.safetensors --features demo/features.npz
```

Expect seven correct before editing and eight afterward. The development installation and wheel must agree. Build and validation do not publish artifacts.
