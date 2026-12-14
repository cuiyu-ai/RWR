# Reproduction guide

Use an installed checkout or unpack the source distribution. All commands assume the repository root as the working directory. Replace paths under `archive/` and `data/` with local files. Write reports to new paths. An output collision produces an error.

## Choose the right starting point

| Available materials | What you can verify |
| --- | --- |
| Package only | Synthetic CPU example in the [quickstart](../README.md#quickstart) |
| Source distribution | Selection for all three measured trajectories and consistency of the result tables |
| Archived weights at rounds 0, 6 and 7 for ViT seed 01 | Exact classifier edits for 14072 and 13854 |
| Those weights plus two original feature caches | Head fingerprints and paired counts on both benchmarks |
| A trained classifier, Theta and labeled images | A new trajectory, measurement, screening and evaluation |

The repository excludes weights, images and feature arrays. Keep those outside version control. Only load assets from sources you trust. SHA-256 checks establish byte identity with a supplied manifest. They do not authenticate its author.

## Archived inputs

| Input | Source |
| --- | --- |
| ViT-S/4 originals | [Weight Space Labs ViT evaluation zoo](https://huggingface.co/datasets/weightspacelabs/eval-zoo-vit-cifar10) |
| ResNet-18 original | [Weight Space Labs ResNet evaluation zoo](https://huggingface.co/datasets/weightspacelabs/eval-zoo-resnet18-cifar10) |
| Reconstruction model | [Theta-200M](https://huggingface.co/weightspacelabs/theta-200M), archived revision `1ca50ef01360affdefa2f704371f9d51ba7291d8` |
| CIFAR-10 test set | [Pinned Parquet revision](https://huggingface.co/datasets/uoft-cs/cifar10/tree/0b2714987fa478483af9968de7c934580d0bb9a2/plain_text) |
| CIFAR-10.1 v6 | [Image and label arrays](https://github.com/modestyachts/CIFAR-10.1) |

The archived manifests record the exact checkpoint hashes and the ordered dataset hashes. Relative checkpoint names resolve against `--checkpoint-root`, or against the manifest directory when omitted. If moving an archive, preserve the layout or change only the path fields in a local copy. The [seed 01 manifest](../examples/manifests/vit-seed01.json) uses the following three files for the reference edits.

```text
archive/
  work/theta_eval_zoo/models/model_01/epoch_100.safetensors
  outputs/theta-vit-s4-model-01/round-06.safetensors
  outputs/theta-vit-s4-model-01/round-07.safetensors
```

A new reconstruction can differ across Theta revisions, architecture encodings and numerical environments. If a hash differs, measure a new trajectory and keep its manifest separate.

## Replay the archived edits

First inspect the selection and export one checkpoint. The optional gate check validates two fitted anchor relationships. It requires nondegenerate backbone changes and is unnecessary for the synthetic demo.

```sh
theta-rebound rebound --manifest examples/manifests/vit-seed01.json --dataset CIFAR-10
theta-rebound edit --manifest examples/manifests/vit-seed01.json --checkpoint-root archive --dataset CIFAR-10 --spec examples/specs/14072.json --verify-gate --output artifacts/14072.safetensors --report artifacts/14072.json
```

If you already have fingerprinted caches, skip feature extraction. Otherwise install the optional CIFAR dependencies and extract features from the original checkpoint.

```sh
python -m pip install -e ".[cifar]"
python scripts/extract_cifar_features.py --architecture vit_s4 --checkpoint archive/work/theta_eval_zoo/models/model_01/epoch_100.safetensors --dataset cifar10 --images data/test.parquet --output artifacts/cifar10.npz
python scripts/extract_cifar_features.py --architecture vit_s4 --checkpoint archive/work/theta_eval_zoo/models/model_01/epoch_100.safetensors --dataset cifar101 --images data/cifar10.1_v6_data.npy --labels data/cifar10.1_v6_labels.npy --output artifacts/cifar101.npz
```

The extraction script records source fingerprints, class logits and row IDs. It also checks that applying the original classifier to the captured features reproduces the network predictions.

Run the reference check for both recipes. It creates temporary checkpoints, validates the gated inverse, compares packed head digests and checks counts against [the archived controls](../results/cycle-controls.json). The output report contains the new measurements and fingerprints.

```sh
python scripts/verify_reference.py --checkpoint-root archive --cifar10-features artifacts/cifar10.npz --cifar101-features artifacts/cifar101.npz --report artifacts/replay.json
```

| Candidate | CIFAR-10 | CIFAR-10 excluding 1,000 screening rows | CIFAR-10.1 v6 |
| --- | ---: | ---: | ---: |
| Original | 8,516 | 7,668 | 1,452 |
| 14072 | 8,535 | 7,682 | 1,461 |
| 13854 | 8,519 | 7,671 | 1,454 |

The first command evaluates the 9,000 CIFAR-10 examples outside the screen. The second uses every cached CIFAR-10.1 example.

```sh
theta-rebound evaluate --manifest examples/manifests/vit-seed01.json --checkpoint-root archive --dataset CIFAR-10 --candidate artifacts/14072.safetensors --features artifacts/cifar10.npz --exclude-rows examples/splits/cifar10-screen.json
theta-rebound evaluate --manifest examples/manifests/vit-seed01.json --checkpoint-root archive --dataset CIFAR-10.1-v6 --candidate artifacts/14072.safetensors --features artifacts/cifar101.npz
```

These commands use original backbone features. For a full forward pass, run the extraction script again with the edited checkpoint and a different output path, then compare its saved logits with labels. Keep the original cache for paired evaluation.

## Screen the five archived finalists

```sh
theta-rebound screen --manifest examples/manifests/vit-seed01.json --checkpoint-root archive --dataset CIFAR-10 --features artifacts/cifar10.npz --rows examples/splits/cifar10-screen.json --grid examples/grids/seed01-shortlist.json --report artifacts/screen.json
```

The grid contains five historical finalists. It does not recreate the full historical search. Use the candidate ID from the new report's `shortlist` to export a frozen result. IDs are local to each grid. In the edit command, replace `--spec examples/specs/14072.json` with `--screen-report artifacts/screen.json --candidate-id ID_FROM_REPORT` and choose new output paths.

Use `--feature-dataset` on `screen` if the screening data differ from the selection data. A manifest that declares dataset hashes must cover every cache used.

## Build and measure a new chain

Install the optional dependencies in an environment with a compatible PyTorch build. Set aside a new directory for the decoded rounds. Put the original checkpoint and the decoded files under the same archive root.

```sh
python -m pip install -e ".[cifar,theta]"
python scripts/reconstruct_theta_cycles.py --theta-dir data/theta-200M --initial artifacts/round-00.safetensors --architecture vit_s4 --lape data/lape.safetensors --output-dir artifacts/raw-rounds --rounds 10 --batch-size 2 --threads 6
python scripts/measure_cifar_trajectory.py --checkpoint-root artifacts --architecture vit_s4 --model my-vit --reconstruction artifacts/raw-rounds/reconstruction.json --cifar10-parquet data/test.parquet --cifar101-images data/cifar10.1_v6_data.npy --cifar101-labels data/cifar10.1_v6_labels.npy --output artifacts/trajectory.json
theta-rebound rebound --manifest artifacts/trajectory.json --dataset CIFAR-10
```

Each raw decode becomes the next input. No latent optimization is applied. The measurement script checks the architecture, order, file digests and parent links recorded in the reconstruction report. Checkpoint paths are relative to the report directory. For an initial checkpoint outside the output directory's parent tree, the report stores only its filename. Pass `--initial path/to/original.safetensors` under `--checkpoint-root` to locate that file or a relocated copy. Its digest must still match.

To measure existing weights, supply `--checkpoints round-00.safetensors round-01.safetensors round-02.safetensors` instead of `--reconstruction`. The checkpoint list begins with the original and resolves under the archive root. For a three-checkpoint chain, use `--first-round 0` in selection, screening and editing. The default starting round of 4 requires six or more checkpoints. Selection fails if no eligible step improves.

For `resnet18`, use `--eval-checkpoints` with a separate, ordered list of evaluation copies when recalibrating BatchNorm. The archived evaluation recalibrated decoded rounds on the same 512 training images. Supply those copies yourself when reproducing that protocol. Keep the raw files in the reconstruction chain. The measurement script records both path sets.

## Interpreting a mismatch

| Failure | What to check |
| --- | --- |
| Checkpoint digest mismatch | The selected seed, round, root directory and exact bytes |
| Cache provenance mismatch | The original checkpoint, the named dataset, file order and row order |
| No positive adjacent change | The score curve and the requested starting round |
| No valid candidates | The numerical rejection reasons in the report |
| Existing output | Choose an unused filename or a fresh directory |
| Different paired counts | Check the split, preprocessing, numeric environment and saved original predictions |
