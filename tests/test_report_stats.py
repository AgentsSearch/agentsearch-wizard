"""Checks for the statistics used in the paper."""
from __future__ import annotations

import numpy as np
import pytest

from analysis.report_stats import bootstrap_mean_ci, sign_flip_p


def test_sign_flip_exact_small_case():
    # Differences +1, +1, +1: only the all-positive and all-negative sign
    # patterns reach |sum| = 3, so p = 2 / 8.
    assert sign_flip_p(np.array([1.0, 1.0, 1.0]), np.random.default_rng(0)) == pytest.approx(0.25)


def test_sign_flip_ignores_zeros_and_handles_all_zero():
    rng = np.random.default_rng(0)
    assert sign_flip_p(np.array([0.0, 0.0]), rng) == 1.0
    assert sign_flip_p(np.array([1.0, 0.0, 1.0, 1.0]), rng) == pytest.approx(0.25)


def test_sign_flip_symmetric_differences_not_significant():
    d = np.array([0.1, -0.1, 0.2, -0.2])
    assert sign_flip_p(d, np.random.default_rng(0)) == pytest.approx(1.0)


def test_bootstrap_ci_contains_mean_and_shrinks_with_n():
    rng = np.random.default_rng(0)
    x_small = rng.normal(0.5, 0.1, 20)
    x_big = rng.normal(0.5, 0.1, 2000)
    lo_s, hi_s = bootstrap_mean_ci(x_small, np.random.default_rng(1), n_boot=2000)
    lo_b, hi_b = bootstrap_mean_ci(x_big, np.random.default_rng(1), n_boot=2000)
    assert lo_s < x_small.mean() < hi_s
    assert (hi_b - lo_b) < (hi_s - lo_s)


def test_bootstrap_constant_has_zero_width():
    lo, hi = bootstrap_mean_ci(np.full(10, 0.3), np.random.default_rng(0), n_boot=100)
    assert lo == pytest.approx(0.3) and hi == pytest.approx(0.3)
