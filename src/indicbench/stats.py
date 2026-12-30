"""Statistics for paired cross-lingual comparisons.

Two families are provided:
* paired measures at the difficulty levels actually tested (gap, bootstrap interval,
  exact McNemar test), which need few assumptions and suit small samples;
* the XLGoBench curve measures (SMD and RD), which fit accuracy against complexity.
"""

from __future__ import annotations

import numpy as np
from scipy.special import gammainc, gammaincinv
from scipy.stats import binomtest, norm


def wilson(successes: int, n: int, level: float = 0.95) -> tuple[float, float]:
    """Wilson score interval for a proportion."""
    if n == 0:
        return float("nan"), float("nan")
    z = norm.ppf(0.5 + level / 2)
    p = successes / n
    centre = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def mcnemar_exact(en: np.ndarray, other: np.ndarray) -> tuple[int, int, float]:
    """(only English right, only the other language right, two-sided exact p-value)."""
    en, other = np.asarray(en, bool), np.asarray(other, bool)
    only_en, only_other = int((en & ~other).sum()), int((~en & other).sum())
    n = only_en + only_other
    return only_en, only_other, 1.0 if n == 0 else float(binomtest(only_en, n, 0.5).pvalue)


def holm(p_values: list[float]) -> list[float]:
    """Holm step-down adjusted p-values."""
    p = np.asarray(p_values, float)
    order = np.argsort(p)
    stepped = np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1))
    adjusted = np.empty_like(p)
    adjusted[order] = np.minimum(stepped, 1.0)
    return adjusted.tolist()


def paired_bootstrap(
    difference: np.ndarray, strata: np.ndarray, n_boot: int = 5000, seed: int = 0
) -> tuple[float, float]:
    """95% interval for the mean paired difference, resampling items within each cell."""
    rng = np.random.default_rng(seed)
    difference, strata = np.asarray(difference, float), np.asarray(strata)
    total = np.zeros(n_boot)
    for stratum in np.unique(strata):
        values = difference[strata == stratum]
        total += values[rng.integers(len(values), size=(n_boot, len(values)))].sum(axis=1)
    low, high = np.quantile(total / len(difference), [0.025, 0.975])
    return float(low), float(high)


def gamma_curve(c, r: float, q: float) -> np.ndarray:
    """XLGoBench eq. 1: regularised lower incomplete gamma P(q/2, q / (2 r c^2)).

    It falls from 1 at zero complexity to 0 at high complexity.
    """
    return gammainc(q / 2, q / (2 * r * np.asarray(c, dtype=float) ** 2))


class GammaFitter:
    """Least-squares fits of `gamma_curve` at fixed complexity levels.

    The best curve is looked up in a dense grid over (midpoint, q). Uncertainty needs
    thousands of refits, and a lookup is fast and cannot stop at a local minimum.
    """

    def __init__(self, c: np.ndarray, n_midpoints: int = 240, n_q: int = 40):
        self.c = np.asarray(c, float)
        # Midpoints reach past the tested range, so near-perfect and near-zero data fit too.
        midpoints = np.geomspace(self.c.min() / 10, self.c.max() * 10, n_midpoints)
        q = np.geomspace(0.5, 100, n_q)
        # P(q/2, x) = 1/2 at the median x of a gamma variable; solve x = q / (2 r c^2) for r.
        r = q / (2 * gammaincinv(q / 2, 0.5) * midpoints[:, None] ** 2)
        self.r, self.q = r.ravel(), np.broadcast_to(q, r.shape).ravel()
        self.curves = gamma_curve(self.c[:, None], self.r, self.q)  # level x candidate
        self.norms = (self.curves**2).sum(axis=0)

    def fit(self, accuracy: np.ndarray) -> np.ndarray:
        """Index of the best candidate for each row of `accuracy` (sample x level)."""
        return np.argmin(self.norms - 2 * np.atleast_2d(accuracy) @ self.curves, axis=1)

    def on(self, grid: np.ndarray, index: np.ndarray) -> np.ndarray:
        """Fitted curves (sample x grid point)."""
        return gamma_curve(np.asarray(grid)[None, :], self.r[index, None], self.q[index, None])


def r_squared(accuracy: np.ndarray, fitted: np.ndarray) -> float:
    spread = ((accuracy - accuracy.mean()) ** 2).sum()
    return float("nan") if spread == 0 else float(1 - ((accuracy - fitted) ** 2).sum() / spread)


def signed_max(difference: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per row: the entry with the largest magnitude, and its position."""
    at = np.argmax(np.abs(difference), axis=1)
    return difference[np.arange(len(difference)), at], at


def smd_analysis(
    c: np.ndarray, en: np.ndarray, other: np.ndarray, n_samples: int = 1000, seed: int = 0
) -> dict:
    """SMD for one model, task and language.

    `en` and `other` are 0/1 matrices, one row per complexity, one column per paired item.
    The standard deviation follows the paper (refits on beta-posterior accuracy draws). The
    p-value is an addition: SMD is a maximum, so it is not zero-centred when there is no
    gap. Swapping the two languages at random within each item gives its null distribution.
    """
    rng = np.random.default_rng(seed)
    en, other = np.asarray(en, float), np.asarray(other, float)
    n, fitter = en.shape[1], GammaFitter(c)
    grid = np.linspace(fitter.c.min(), fitter.c.max(), 200)

    def smd_of(acc_en: np.ndarray, acc_other: np.ndarray):
        difference = fitter.on(grid, fitter.fit(acc_en)) - fitter.on(grid, fitter.fit(acc_other))
        return *signed_max(difference), difference

    mean_en, mean_other = en.mean(1), other.mean(1)
    smd, at, difference = smd_of(mean_en, mean_other)

    def posterior(matrix: np.ndarray) -> np.ndarray:
        hits = matrix.sum(1)
        return rng.beta(hits + 1, n - hits + 1, size=(n_samples, len(hits)))

    draws = smd_of(posterior(en), posterior(other))[0]
    swap = rng.random((n_samples, *en.shape)) < 0.5
    null = smd_of(np.where(swap, other, en).mean(2), np.where(swap, en, other).mean(2))[0]
    extreme = int((np.abs(null) >= abs(smd[0]) - 1e-12).sum())
    fitted = [fitter.curves[:, fitter.fit(m)[0]] for m in (mean_en, mean_other)]
    return {
        "smd": float(smd[0]),
        "smd_sd": float(np.std(draws, ddof=1)),
        "smd_p": (extreme + 1) / (n_samples + 1),
        "rd": float((np.sign(smd[0]) * difference[0]).min()),
        "at_complexity": float(grid[at[0]]),
        "r2_en": r_squared(mean_en, fitted[0]),
        "r2_other": r_squared(mean_other, fitted[1]),
    }


def mcnemar_power(
    n: int, p_en: float, gap: float, correlation: float, n_sim: int = 2000, seed: int = 0
) -> float:
    """Chance that the exact McNemar test finds a true gap at the 5% level.

    `correlation` is the correlation between the two languages' outcomes on one item.
    """
    p_other = p_en - gap
    covariance = correlation * np.sqrt(p_en * (1 - p_en) * p_other * (1 - p_other))
    both = p_en * p_other + covariance
    cells = np.array([p_en - both, p_other - both, both, 1 - p_en - p_other + both])
    if cells.min() < -1e-9:
        raise ValueError("this correlation is impossible for these accuracies")
    cells = np.clip(cells, 0, None)
    counts = np.random.default_rng(seed).multinomial(n, cells / cells.sum(), size=n_sim)
    pairs, inverse = np.unique(counts[:, :2], axis=0, return_inverse=True)
    significant = np.array(
        [a + b > 0 and binomtest(int(a), int(a + b), 0.5).pvalue < 0.05 for a, b in pairs]
    )
    return float(significant[inverse.ravel()].mean())
