# From recursive reconstruction to a head edit

Start with a trained classifier $W_0$ and a frozen encoder and decoder. Each raw decode becomes the next input. Keep $W_0$ separately. An edit uses three checkpoints from the same chain and a configuration $s$.

$$
W_{t+1}=\mathcal T(W_t),\qquad
U=\operatorname{Edit}_s(W_0,\mathcal T^k(W_0),\mathcal T^{k+1}(W_0)).
$$

Generating reference weights needs no training history or labels. Selecting $k$ and ranking $s$ do use labeled images. The final model retains the original backbone and can run independently of Theta.

## Select a reference step

For a fixed dataset let $n_t$ be the number of correct predictions among the same $N$ images. Select the earliest eligible step with the largest strictly positive change.

$$
k=\min\operatorname*{arg\,max}_{t\ge t_{\min},\ n_{t+1}>n_t}
(n_{t+1}-n_t).
$$

The default $t_{\min}=4$ matches the archived experiments. An empty eligible set is an error. ViT seeds 00 and 01 selected $6\to7$ on both datasets. ResNet-18 selected $7\to8$. The magnitude of the score change plays no further role once the step is fixed. See [trajectory.py](../src/theta_rebound/trajectory.py).

## Fit class mixing

Write the head as $H_t=[P_t\mid b_t]$. The last column is the bias. Fit a ridge regression using all $c$ class rows of the weight matrix, excluding bias.

$$
P=P_k,\quad \Delta P=P_{k+1}-P_k,\quad
Q=PP^\top,\quad \lambda=0.01\,\operatorname{tr}(Q)/c.
$$

$$
C=\operatorname*{arg\,min}_X
\left(\|\Delta P-XP\|_F^2+\lambda\|X\|_F^2\right),
\qquad (Q+\lambda I)C^\top=P\Delta P^\top.
$$

The implementation solves the transposed system. Select class rows $S$ and fields $J$. For these entries define $T=H_0[S,J]$, $A=H_k[S,J]$, $B=H_{k+1}[S,J]$ and $D=B-A$. Strength $\rho$ scales the step and gain $\gamma$ scales the linear component.

$$
M=I+\rho\gamma C[S,S],\qquad
G(X)=A+\rho D+M(X-A).
$$

## Solve and write back

Set $G(U_{S,J})=T$. Solve the linear system in float64, then round the selected entries to float32. All other entries stay unchanged.

$$
MZ=T-A-\rho D,\qquad U_{S,J}=A+Z.
$$

Equivalently, with $L=M^{-1}$,

$$
U_{S,J}=LT+(I-L)A-\rho LD
        =LT+[I+(\rho-1)L]A-\rho LB.
$$

The matrix-only ablation keeps $LT$. The remaining terms provide the reference-dependent offset. When $k=0$, $A=T$ and the full edit reduces to $T-\rho LD$. The reference location, displacement and class matrix can all change as the chain progresses.

| Family | Forward linear component |
| --- | --- |
| `class_mix` | The matrix $M$ above |
| `off_diagonal_class_mix` | Set the diagonal of $C[S,S]$ to zero before forming $M$ |
| `translation` | $M=I$, giving $U_{S,J}=T-\rho D$ |
| `centered_row` | Fit a separate rank-one map over the selected columns in each class row |

For the row-wise variant, treat each selected row as a column vector and let $a_i=A_i-\operatorname{mean}(A_i)\mathbf 1$. Define $q_i=a_i/\|a_i\|_2$, $v_i=\rho\gamma(D_i-\operatorname{mean}(D_i)\mathbf 1)/\|a_i\|_2$ and $r_i=T_i-A_i-\rho D_i$. The inverse of the rank-one update gives

$$
U_i=A_i+r_i-v_i\frac{q_i^\top r_i}{1+q_i^\top v_i}.
$$

The class system requires $\sigma_{\min}(M)\ge0.25$. The row system requires $\|a_i\|_2>10^{-12}$ and $|1+q_i^\top v_i|\ge0.25$. Bias alone cannot satisfy the row condition. The rounded forward roundtrip must give relative Frobenius error at most $10^{-7}$ on the packed head. The code rejects unstable candidates. See [core.py](../src/theta_rebound/core.py).

## Screen and measure

Use the original features $f_0(x)$ for every head. The logit change is

$$
\Delta z(x)=(H_U-H_0)[f_0(x)^{\top},1]^{\top}.
$$

A top-1 prediction changes only if a margin crosses the decision boundary, including ties. Screen on a fixed set of IDs. Deduplicate packed float32 heads, then retain the lowest cross-entropy representative of each prediction sequence. Rank by correct count descending and cross-entropy ascending. Keep four distinct leaders by default, plus the overall minimum-cross-entropy candidate if absent. See [evaluation.py](../src/theta_rebound/evaluation.py).

For a paired comparison, count wrong-to-right changes $n_+$ and right-to-wrong changes $n_-$. The top-1 change in percentage points is $100(n_+-n_-)/N$. Report cross-entropy separately. Reported two-sided exact McNemar values are unadjusted for the search.

## Optional full-state check

A single observed pair cannot identify the inverse of the actual codec. The optional check verifies a constructed affine map at two anchors. This matters because $G(A)=A+\rho D$ equals $B$ only at unit strength or zero displacement.

Flatten non-head floating tensors into $b$. Let $a=b_k-b_0$, $d=b_{k+1}-b_k$, and $D_H=H_{k+1}-H_k$. The scalar gate and its backbone update are

$$
g(b)=\frac{a^\top(b-b_0)}{\|a\|_2^2},\qquad b'=b+g(b)d.
$$

On the selected set $E=S\times J$, the head output is $G(H_E)+(1-\rho)g(b)D_{H,E}$. On its complement, add $g(b)D_H$ to the corresponding input entries. At $b_k$, the gate equals one and the correction restores the measured reference displacement. At $b_U=b_0$, it is zero and the inverse edit returns the original classifier.

$$
b=b'-d\,\frac{a^\top(b'-b_0)}{\|a\|_2^2+a^\top d}.
$$

Recover the backbone first, subtract gated offsets and solve the head system. The backbone displacement must be nonzero and the absolute determinant factor $|1+a^\top d/\|a\|_2^2|$ must be at least 0.25. Nonfloating buffers must agree bit for bit. Both anchors must pass the $10^{-7}$ relative error bound. These checks concern the fitted rule. Whether the edited model makes better predictions is measured separately. See [gate.py](../src/theta_rebound/gate.py).

## Direct use with tensors

```python
from pathlib import Path

from theta_rebound import EditSpec, load_experiment, pack_head, select_rebound, solve_head
from theta_rebound.artifacts import load_checkpoint

experiment = load_experiment(Path("examples/manifests/vit-seed01.json"), Path("archive"))
step = select_rebound(experiment, "CIFAR-10")
heads = [
    pack_head(load_checkpoint(checkpoint), experiment.weight_key, experiment.bias_key)
    for checkpoint in (experiment.rounds[0], step.before, step.after)
]
spec = EditSpec(classes=(0, 7, 8), strength=4.0, gain=2.0)
edit = solve_head(*heads, spec)
print(edit.relative_edit_l2, edit.roundtrip_relative_l2)
```

Use the [reproduction guide](reproduction.md) to export a complete checkpoint, verify its provenance and reproduce the paired counts.
