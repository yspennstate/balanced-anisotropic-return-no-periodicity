# Local return without spatial periodicity in balanced anisotropic walks

**Author:** Yitzchak Shmalo (Einstein Institute of Mathematics and the Rachel and Selim Benin School of Computer Science and Engineering, The Hebrew University of Jerusalem)

## Overview

For a balanced nearest-neighbor Markov chain on $\mathbb{Z}$ with vertical jump probabilities $p_j \ge \omega > 0$ and holding probabilities $1 - 2 p_j$, we prove that a single holding site $a$ with $p_a < 1/2$ automatically implies the vertical parity-tail condition $\sup_{n \ge 1} \sqrt{n} \sup_{N \ge n} \sum_{m = n}^N (u_{2m + 2}(i) - u_{2m + 1}(i)) < \infty$ via alternating-sign conjugation $J(I + P)J = I - P + 2R$, a weighted Nash heat-kernel bound, and one-site killing survival decay. Combined with Csáki and Földes (2024, Theorem 1.1), this establishes the planar return asymptotic $\mathbb{P}(C_{2n} = (0, 0)) \sim (4\pi p_0 \sqrt{\gamma - 1}\, n)^{-1}$ without spatial periodicity or any separate parity assumption.

## Contents

- `main.tex` / `main.pdf`: Full paper in `amsart` format.
- `figures/`: Vector PDF figures (`fig1_one_site_killing_parity_decay.pdf`, `fig2_nonperiodic_return_convergence.pdf`, `fig3_spectral_edge_and_holding_site_effect.pdf`).
- `verify_exact.py`: Standalone verification script checking exact rational 2-step and homogeneous returns, 480 finite-support Nash inequalities, 120 conjugation/Feynman–Kac checks, 1,500 lifetime-transform parameter checks, single-defect spectral normalization and sharp $\sqrt{n} A_n$ limit, and nonperiodic parity-tail bounds.

## Reproducing checks

```bash
python verify_exact.py
pdflatex main.tex && pdflatex main.tex
```
