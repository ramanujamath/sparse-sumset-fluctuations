# sparse-sumset-fluctuations

Manuscript and verification code for

> **Gaussian fluctuations and moderate deviations for sparse random sumsets**
> Anonymous

Let $A_p$ contain each nonnegative integer independently with probability $p$, and let $M_p$ count
the nonnegative integers missing from $A_p+A_p$. As $p \downarrow 0$, the paper proves:

- $\operatorname{Var}(M_p) = 4p^{-3} + O(p^{-2})$;
- a Berry–Esseen bound of order $O(\sqrt p)$ for $W_p = \tfrac{p^{3/2}}{2}(M_p - \mathbb{E}M_p)$;
- logarithmic Gaussian moderate deviations on the full range $1 \ll x \ll p^{-1/2}$, which is optimal;
- relative (Cramér-type) Gaussian tails for $x = o(p^{-1/10}(\log 1/p)^{-1/5})$;
- a functional limit $-\int_0^t e^{-u/2} B(u)\,du$ for the profile of missing sums, and a Gaussian transition window;
- large-deviation lower bounds from explicit density profiles.

## Contents

| Path | Description |
| --- | --- |
| `paper/paper.tex` | LaTeX source of the manuscript |
| `paper/paper.pdf` | Compiled manuscript |
| `code/check_formulas.py` | Numerical checks of the explicit formulas, expansions and inequalities used in the proofs |
| `code/check_predictable_derivative.py` | Brute-force check of the exact predictable-derivative formula (Lemma 5.1) |
| `code/simulate_moments.py` | Monte Carlo estimates of the mean, variance and skewness of $M_p$ |
| `code/simulate_quadratic_variation.py` | Simulation of the martingale quadratic variation (Proposition 5.5) |

The proofs in the paper are self-contained and do not depend on this code. The scripts are
independent sanity checks.

## Building the paper

```sh
cd paper
pdflatex paper.tex && pdflatex paper.tex
```

## Running the checks

Requires Python 3 with NumPy and SciPy (`pip install -r requirements.txt`).

```sh
cd code
python3 check_formulas.py                  # prints PASS/FAIL per check
python3 check_predictable_derivative.py    # max discrepancy ~1e-13
python3 simulate_moments.py                # ~1 minute
python3 simulate_quadratic_variation.py    # several minutes
```
