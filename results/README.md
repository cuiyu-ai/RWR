# Experiment records

All tables describe the archived experiments. Round 0 is the original classifier. Each later round is the raw output of one more pass through the same frozen Theta-200M codec.

| File | Unit of observation |
| --- | --- |
| [Trajectory manifests](../examples/manifests/) | 66 measurements across three models, 11 rounds and two datasets. Top-1 accuracy in percent is `100 * correct / examples`. |
| [paired-candidates.csv](paired-candidates.csv) | 92 paired comparisons for 46 verified candidates |
| [evidence.json](evidence.json) | Original scores, search counts, selected steps, complete model measurements, gate residuals and early inverse experiments |
| [cycle-controls.json](cycle-controls.json) | All ten steps per model and fixed-recipe ablations for seed 01 |
| [edit-geometry.json](edit-geometry.json) | Decomposition of the two frozen edits and comparisons with logit transformations |
| [reference-shifts.json](reference-shifts.json) | Original and shifted reference class orders, each screened again |

## Model and cohort keys

`vit_s4` denotes ViT-S/4 seed 00. `vit_s4_model_01` denotes seed 01. `resnet18` denotes the ResNet-18 classifier. Only the evaluation copies of later ResNet rounds used BatchNorm statistics recalibrated on the same 512 training images. Edits preserve the original BatchNorm buffers.

CIFAR-10 cohorts include the full 10,000 images, the 9,000-image complement of screening, and a 7,000-image complement after screening and validation. CIFAR-10.1 v6 contains 2,000 images. Compare like cohorts. The archived step selection and exploratory analysis reused labels. The results are descriptive and do not establish out-of-sample reliability.

`net_pp` measures the candidate minus original top-1 accuracy in percentage points. `wrong_to_right` and `right_to_wrong` count paired correctness changes. Positive `mean_cross_entropy_delta` means higher cross-entropy. `unadjusted_mcnemar_p` is a two-sided exact paired test without correction for screening.

## What the controls show

The [main ablations](../README.md#ablations) decompose edit 14072. It changed 1,155 scalars, equivalent to 0.412% of the full floating-state norm and 51.95% of the head norm. A separate projection using the already edited weights differs on one prediction. That projection measures how well original logits can express a known edit.

With recipe 14072 fixed, changing the reference to step 0 to 1 gave 27 and 25 fewer correct answers. When each step received its own search, the first step also yielded a candidate that improved both comparison cohorts.

Each step in that comparison attempted 2,880 configurations. The grid combined 120 class triples, two field selections, two gains and six strengths. Numerical checks removed different numbers of configurations. The reported count uses the top four distinct screening prediction sequences. The extra minimum-cross-entropy candidate is excluded. A larger rebound did not reliably select more successful edits.

In the shift control, both reference heads moved together while the original and its labels stayed fixed. After screening again, three of nine nonzero shifts for seed 01 yielded a successful top-four candidate. The corresponding counts were five for seed 00 and two for ResNet-18.

[Reference data tests](../tests/test_reference_data.py) check the summary files against one another without loading model weights. [Replay instructions](../docs/reproduction.md) cover the two original recipes. The supplementary controls are archived measurements. The five-spec example grid is only a numerical replay of a shortlist.
