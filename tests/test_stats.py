import numpy as np
import pytest

from indicbench.stats import (
    GammaFitter,
    gamma_curve,
    holm,
    mcnemar_exact,
    mcnemar_power,
    paired_bootstrap,
    smd_analysis,
    wilson,
)


def test_wilson_reference_value():
    low, high = wilson(8, 10)
    assert (round(low, 3), round(high, 3)) == (0.490, 0.943)
    assert wilson(0, 10)[0] == 0


def test_mcnemar_reference_value():
    en = [1] * 8 + [0] * 1 + [1] * 5
    other = [0] * 8 + [1] * 1 + [1] * 5
    only_en, only_other, p = mcnemar_exact(en, other)
    assert (only_en, only_other) == (8, 1)
    assert p == pytest.approx(2 * (1 + 9) / 2**9)
    assert mcnemar_exact([1, 0], [1, 0])[2] == 1


def test_holm_reference_value():
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def test_gamma_curve_limits_and_fit_recovery():
    c = np.array([2, 4, 6, 9, 14, 20])
    assert gamma_curve(1e-3, 0.02, 4) == pytest.approx(1)
    assert gamma_curve(1e4, 0.02, 4) == pytest.approx(0, abs=1e-6)
    fitter = GammaFitter(c)
    truth = np.stack([gamma_curve(c, 0.02, 4), gamma_curve(c, 0.3, 9), np.ones(6), np.zeros(6)])
    assert fitter.on(c, fitter.fit(truth)) == pytest.approx(truth, abs=0.02)


def test_bootstrap_interval_covers_the_mean_and_respects_strata():
    difference = np.array([1, 0, 0, 1, 0, -1, 0, 1] * 5, float)
    low, high = paired_bootstrap(difference, np.array(["a", "b"] * 20))
    assert low < difference.mean() < high
    # With no variation inside a stratum there is nothing to resample.
    assert paired_bootstrap(np.array([1.0, 1, 0, 0]), np.array(["a", "a", "b", "b"])) == (0.5, 0.5)


def test_smd_finds_a_real_gap_and_not_a_missing_one():
    rng = np.random.default_rng(1)
    c = np.array([2, 4, 6, 9, 14])

    def sample(r):
        return (rng.random((5, 60)) < gamma_curve(c, r, 4)[:, None]).astype(float)

    real = smd_analysis(c, sample(0.01), sample(0.05))
    assert real["smd"] > 0.25 and real["smd_p"] < 0.05
    null = smd_analysis(c, sample(0.02), sample(0.02))
    assert null["smd_p"] > 0.05


def test_power_increases_with_sample_size_and_has_the_right_size():
    assert mcnemar_power(400, 0.5, 0.15, 0.3) > mcnemar_power(50, 0.5, 0.15, 0.3)
    assert mcnemar_power(200, 0.5, 0.0, 0.3) <= 0.05
