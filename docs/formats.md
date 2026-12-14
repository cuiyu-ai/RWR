# Data contracts

The CLI reads UTF-8 JSON, SafeTensors weights and NumPy NPZ archives. JSON objects must have unique keys. Numbers must be finite. Counts and row IDs are integers, with booleans excluded.

## Trajectory manifest

The [ViT example](../examples/manifests/vit-seed01.json) and [ResNet example](../examples/manifests/resnet18.json) use schema version 1.

| Field | Meaning |
| --- | --- |
| `schema_version` | Integer 1 |
| `model` | Nonempty name recorded in reports |
| `head.weight` and `head.bias` | Distinct state keys in a nested `head` object. Defaults are `head.weight` and `head.bias`. ResNet uses `fc.weight` and `fc.bias`. |
| `dataset_sha256` | Optional mapping from dataset name to an ordered, nonempty array of file digests |
| `rounds` | At least two checkpoints numbered consecutively from 0 |
| `rounds[].checkpoint` | Relative path under the checkpoint root. Absolute paths, parent traversal and paths escaping the root are rejected. |
| `rounds[].sha256` | SHA-256 of the complete raw checkpoint file, 64 hexadecimal characters |
| `rounds[].scores` | Map from dataset name to integer `correct` and `examples` fields |

Selection needs the named dataset at every round, a common positive sample count and a strictly positive eligible improvement. Measurement can add evaluation paths, environment information and the digest of the reconstruction report. The raw paths always identify the weights used by the edit.

## Classifier and edit spec

The original head consists of a float32 matrix of shape `[classes, features]` and a float32 bias of shape `[classes]`. The packed representation appends the bias as the final column. Reference heads need the same dimensions and class order.

```json
{
  "classes": [0, 7, 8],
  "strength": 4.0,
  "gain": 2.0,
  "fields": "both",
  "family": "class_mix"
}
```

`classes` contains distinct zero-based row indices. `strength` is required. `gain` defaults to 1. The default field selection is `both`. Alternatives are `weight` and `bias`. The default family is `class_mix`. See the [algorithm](algorithm.md) for the three other families and numerical constraints. A grid is a nonempty JSON array of specs.

## Features and splits

NumPy loading disables pickle. Matrix entries must be finite.

| NPZ field | Shape or type | Meaning |
| --- | --- | --- |
| `features` | Floating matrix `[N, D]` | Original backbone outputs before the classifier |
| `labels` | Integer vector `[N]` | Zero-based class indices |
| `logits` | Optional floating matrix `[N, C]` | Original outputs for checking the original head's predictions |
| `rows` | Optional integer vector `[N]` | Unique nonnegative example IDs. Defaults to array positions. |
| `checkpoint_sha256` | Scalar string | Original checkpoint digest |
| `dataset_sha256` | String or vector of strings | Ordered input digests, image file before label file when separate |

For a manifest with dataset fingerprints, the named dataset must be present and both fingerprint fields are required in the cache. For manifests without dataset fingerprints, the cache can omit the hashes. A supplied checkpoint hash must match the original.

A split is a nonempty JSON list of unique nonnegative IDs. The [screen](../examples/splits/cifar10-screen.json) contains 1,000 CIFAR-10 IDs. Use `evaluate --exclude-rows` with that file to select the other 9,000 in increasing ID order. All excluded IDs must exist in the cache and at least one row must remain. Use `--rows` to include specific IDs. A reordered cache must preserve the original IDs in `rows`.

## Outputs

Commands print a JSON report or create a new file with `--report`. The edited checkpoint must use the `.safetensors` suffix. Use distinct output paths. On POSIX, atomic publication of new files uses a same-directory hard link. Choose a filesystem that permits hard links.

| Command | Report contents |
| --- | --- |
| `rebound` | Selected endpoints, score change, model, head keys and source digests |
| `screen` | Selection, cache and grid provenance, row IDs, attempts, rejected trials, numerical diagnostics and shortlist |
| `edit` | Selection, spec, relative edit norms, roundtrip error, output filename, digest and optional gate checks |
| `evaluate` | Checkpoint and cache provenance, correct counts, top-1 change in percentage points, cross-entropy and paired transitions |

Re-export from a screen by ID. The CLI checks the model, reference, source fingerprints, shortlist membership and regenerated head digest. Candidate IDs are local to one grid. The digest of a classifier head identifies its packed float32 data. The file digest also covers checkpoint metadata and serialization, so it can differ across exports with identical tensor values.
