# Changelog

## Unreleased

- Use `python -m theta_rebound.demo` for the demo and the [manifests](examples/manifests/) for round scores.
- Evaluate the screening complement with `--exclude-rows examples/splits/cifar10-screen.json`.
- Edit reports store the output filename. Reconstruction reports use relative checkpoint paths, omit local asset directories and record a Theta revision only for a full 40-digit hexadecimal commit ID.

## 0.2.0

### Compatibility

- Existing output files and nonempty reconstruction destinations are rejected. Choose a fresh path for each run.
- A manifest with dataset digests requires the matching dataset and checkpoint digests in the feature cache.
- Invalid JSON, malformed NPZ arrays, escaping paths and ambiguous candidate IDs now fail before export.

### Added

- A package-level tensor API, CLI version reporting and a wheel-compatible demo.
- Reconstruction report import with linked checkpoint verification and relocation support.
- A replay command for the two archived ViT edits, plus consistency tests for the published tables.
- English method, format and reproduction guides. The research article is maintained separately.

### Fixed

- An overflowing candidate no longer ends a whole screen.
- Bitwise checks handle strided singleton tensors.
- Paired exports protect existing files and roll back incomplete publication.

## 0.1.0

- Initial classifier editing, trajectory selection, candidate screening and paired evaluation.
