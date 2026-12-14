# Can Neural Networks Benefit from Their Own Degradation?

**Recursive Weight Reconstruction (RWR)**

[Method](#method) | [Results](#results) | [Ablations](#ablations) | [Quickstart](#quickstart) | [Reproduction guide](docs/reproduction.md)

## Abstract

A ViT-S/4 classifier achieves 85.16% accuracy on CIFAR-10. After six rounds of lossy weight reconstruction, its accuracy falls to 9.27%. One more round brings it to 10.44%, still near chance. Can the change between these two degraded models tell us how to improve the original?

We study this question with **Recursive Weight Reconstruction (RWR)**. Starting from a single trained checkpoint, we repeatedly pass the most recent reconstruction through a frozen weight autoencoder. We estimate how the classifier weights change across classes between two adjacent rounds and use this estimate to edit the original classifier head. The backbone remains fixed.

For ViT-S/4 seed 01, editing three rows of the original classifier increased top-1 accuracy from **85.16% to 85.35% on CIFAR-10** and from **72.60% to 73.05% on CIFAR-10.1 v6**. The linear component of the edit retained nearly all of the gain. In a separate comparison across three starting checkpoints, larger rebounds in reconstruction accuracy did not consistently yield better edits.

![RWR keeps the original classifier and recursively reconstructs a copy. Rounds 6 and 7 supply a class transformation that is applied to the original head.](docs/assets/overview.svg)

*Figure 1. Two paths from one checkpoint. The upper path generates the reference weights. The lower path retains the original backbone. All percentages are CIFAR-10 top-1 accuracies for ViT-S/4 seed 01 and its derivatives.*

## Method

Let $W_0$ be the trained model and $\mathcal{T}$ one encode-decode pass through frozen [Theta-200M](https://www.weightspacelabs.ai/theta/). Each decoded model becomes the input to the next pass. For an edit configuration $s$, the candidate $U$ is a function of the original and two of its reconstructions.

$$
W_{t+1}=\mathcal{T}(W_t), \qquad
U=\operatorname{Edit}_s\bigl(W_0,\mathcal{T}^k(W_0),\mathcal{T}^{k+1}(W_0)\bigr).
$$

1. **Generate the trajectory.** Run ten reconstruction cycles without latent refinement. This step requires neither the original training history nor labeled images.
2. **Select a reference step.** For each model and dataset, choose the step $k\to k+1$ with the largest positive change in top-1 accuracy among steps with $k\geq 4$. Choose the earliest step in a tie. If no step qualifies, the rule returns no reference. On CIFAR-10 this selects $6\to7$ for both ViT seeds and $7\to8$ for ResNet-18.
3. **Estimate a class transformation.** Let $P_t$ denote the classifier weight matrix at round $t$, excluding the bias. Fit a ridge regression $P_{k+1}-P_k\approx C P_k$ using all class rows. Each row of $C$ describes how the existing class directions contribute to a change in one class.
4. **Edit the original head.** Solve the fitted affine update in reverse on selected entries. Rank the resulting candidates on labeled screening examples. Save the chosen edit as a complete checkpoint that runs independently of Theta.

Let $H_t=[P_t\mid b_t]$ include the bias. For the selected class rows $S$ and columns $J$, write $T=H_0[S,J]$, $A=H_k[S,J]$ and $D=H_{k+1}[S,J]-A$. With step strength $\rho$ and linear gain $\gamma$, the fitted forward map is

$$
G(X)=A+\rho D+(I+\rho\gamma C_{S,S})(X-A).
$$

We seek a head whose image under this map matches the original entries. Solving $G(U_{S,J})=T$ gives

$$
L=(I+\rho\gamma C_{S,S})^{-1},\qquad
U_{S,J}=\underbrace{LT}_{\text{class mixing}}+
\underbrace{(I-L)A-\rho LD}_{\text{reference offset}}.
$$

All other parameters remain unchanged. The inverse applies to the fitted head transformation. A single observed transition cannot identify the inverse of Theta or establish that a stronger predecessor of $W_0$ existed. See the [derivation](docs/algorithm.md) and [numerical implementation](src/theta_rebound/core.py).

## Results

We saved and reloaded both edited ViT-S/4 seed 01 checkpoints, then ran full forward passes on the same images as the original. The table reports top-1 accuracy and mean cross-entropy (CE). Lower CE is better.

| Checkpoint | CIFAR-10 top-1 | CIFAR-10.1 v6 top-1 | CIFAR-10 CE | CIFAR-10.1 v6 CE |
| --- | ---: | ---: | ---: | ---: |
| Original | 85.16% | 72.60% | 0.60211 | 1.09505 |
| [Edit 14072](examples/specs/14072.json) | **85.35%** | **73.05%** | 0.63236 | 1.18125 |
| [Edit 13854](examples/specs/13854.json) | 85.19% | 72.70% | **0.59458** | **1.07743** |

Edit 14072 changed the weights and biases for airplane, horse and ship. It corrected 55 predictions and introduced 36 errors on CIFAR-10, a net gain of 19 out of 10,000. On CIFAR-10.1 v6 it corrected 16 and introduced 7, a net gain of 9 out of 2,000. Cross-entropy increased on both datasets. Edit 13854 changed only the weights for cat, dog and horse. It improved both metrics, with smaller accuracy gains.

**Selection protocol.** We used the full CIFAR-10 test accuracy curve to choose the reference step. Two searches evaluated 1,340 and 17,223 candidate heads on the same 1,000 CIFAR-10 test images, with 100 images per class. In the expanded search, 14072 ranked second by accuracy with CE as the tiebreaker. Edit 13854 had the lowest screening CE. The other 9,000 images were excluded from candidate ranking but contributed to step selection. We examined CIFAR-10.1 during exploration and did not use it to rank candidates. These are exploratory results.

## Ablations

### Which part of the edit matters?

We held the class rows and fields of 14072 fixed. The entries below are net changes in correct predictions relative to the original, computed from cached backbone features.

| Head transformation | CIFAR-10 | CIFAR-10.1 v6 |
| --- | ---: | ---: |
| Subtract the reference displacement at matched edit norm | +1 | +3 |
| Scale each class using the diagonal of $L$ | +13 | +9 |
| Apply the class matrix alone, $LT$ | +18 | +8 |
| Apply the full affine edit | +19 | +9 |

The matrix-only and full edits disagreed on just **7 of 12,000 predictions**. In this example, recombining the original class scores accounts for most of the observed gain. The [decomposition](results/edit-geometry.json) also measures how closely an affine map of the original logits can reproduce the selected edit.

### Does the largest rebound yield the best edits?

We tried the same 2,880 configurations at each of ten adjacent steps for each model. For each step, we counted how many of the four highest-ranked distinct prediction patterns improved on both the 9,000-image CIFAR-10 complement and the 2,000 CIFAR-10.1 images.

| ViT seed 01 step | Change in CIFAR-10 correct count | Edits improving both cohorts (top 4) |
| --- | ---: | ---: |
| 0 to 1 | -5,763 | 1 / 4 |
| 5 to 6 | +1 | 4 / 4 |
| 6 to 7 | +117 | 2 / 4 |
| 8 to 9 | +102 | 0 / 4 |

For ViT seed 00, only step 1 to 2 yielded a simultaneous improvement among the top four. For ResNet-18, none did. These counts describe correlated candidates from the same screen. The [full comparison](results/cycle-controls.json) includes every step and the number of candidates that passed numerical checks.

### Scope of the finding

The experiments establish that degraded reconstructions can supply a useful edit for a particular classifier. They leave open whether recursive reconstruction improves the odds of finding one. Some [permutations of the reference classes](results/reference-shifts.json) also produced successful candidates after screening. Testing the incremental value of RWR requires unseen checkpoints, an independent evaluation set and equal search budgets for simpler alternatives.

## Related work

[KNOW](https://arxiv.org/html/2508.05059v2#S4.SS1) predicts weights preceding a trajectory of controlled forgetting. RWR generates its reference trajectory by repeatedly reconstructing a single checkpoint and evaluates the edited model directly on its original task. The matrix-only ablation connects RWR to [matrix scaling](https://proceedings.mlr.press/v70/guo17a/guo17a.pdf#page=6). In RWR the matrix comes from the change in classifier weights, while labels guide the selection of steps and edits.

## Quickstart

Use `theta_rebound` in Python and `theta-rebound` on the command line. Start in the repository root with Python 3.11 or 3.12.

```sh
python -m venv .venv
```

Activate with `source .venv/bin/activate` on bash or `.venv\Scripts\Activate.ps1` in PowerShell.

```sh
python -m pip install -e .
theta-rebound --version
python -m theta_rebound.demo artifacts/demo
theta-rebound rebound --manifest artifacts/demo/trajectory.json --dataset toy
theta-rebound edit --manifest artifacts/demo/trajectory.json --dataset toy --spec artifacts/demo/spec.json --output artifacts/demo/edited.safetensors
theta-rebound evaluate --manifest artifacts/demo/trajectory.json --dataset toy --candidate artifacts/demo/edited.safetensors --features artifacts/demo/features.npz
```

The synthetic example runs on CPU without model downloads. The reference step is **4 to 5**, where the reconstructed model goes from 6 to 7 correct predictions. Editing the original model raises its score from **7 to 8** on the same eight examples. Choose a fresh directory for each run. The CLI refuses to overwrite outputs.

The wheel includes the CLI and the synthetic demo. The source distribution also includes the experiment manifests, scripts, results and tests. Use `python -m theta_rebound` as an alternative to `theta-rebound`.

## Reproducing the experiments

| Goal | Entry point | Required inputs |
| --- | --- | --- |
| Inspect the measured rebound | `theta-rebound rebound` | A [manifest](examples/manifests/) with scores |
| Rank candidate heads | `theta-rebound screen` | Reference checkpoints, feature cache, row IDs and edit grid |
| Write a complete edited checkpoint | `theta-rebound edit` | Reference checkpoints and a spec or frozen shortlist |
| Compare predictions | `theta-rebound evaluate` | Original and edited checkpoints plus original features |
| Replay both archived edits | [verify_reference.py](scripts/verify_reference.py) | Archived weights and two feature caches |
| Generate a new trajectory | [reconstruct_theta_cycles.py](scripts/reconstruct_theta_cycles.py) | A classifier, local Theta files and architecture assets |
| Measure a new trajectory | [measure_cifar_trajectory.py](scripts/measure_cifar_trajectory.py) | A reconstruction report or ordered checkpoints, and local images |

Inspect the measured reference step without downloading any weights.

```sh
theta-rebound rebound --manifest examples/manifests/vit-seed01.json --dataset CIFAR-10
```

The selected step is 6 to 7, from 927 to 1,044 correct predictions. The same rule selects 7 to 8 for ResNet-18. To verify both edits against the [archived measurements](results/README.md), supply the original checkpoint archive and the two feature caches.

```sh
python scripts/verify_reference.py --checkpoint-root archive --cifar10-features artifacts/cifar10.npz --cifar101-features artifacts/cifar101.npz --report artifacts/replay.json
```

The [reproduction guide](docs/reproduction.md) lists data sources, optional dependencies and steps to generate new trajectories. The [file formats](docs/formats.md) describe manifests, splits and fingerprint checks. We distribute the five shortlisted configurations. Replaying them does not repeat the full search.

## Python API

```python
from pathlib import Path

from theta_rebound import load_experiment, select_rebound

experiment = load_experiment(Path("examples/manifests/vit-seed01.json"))
step = select_rebound(experiment, "CIFAR-10")
print(step.as_dict())
```

Use `pack_head`, `EditSpec` and `solve_head` to work with tensors directly. The [algorithm guide](docs/algorithm.md) explains the supported edit families and the distinction between inverting the fitted map and inverting Theta.

## Development

[Contributing](CONTRIBUTING.md) covers local checks, the test matrix and distribution verification. [Changes](CHANGELOG.md) lists compatibility notes for existing workflows.
