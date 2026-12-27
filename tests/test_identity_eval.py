import math

import numpy as np

from hcsd_project.identity_eval import edit_budget, summarize

ALPHAS = [0, 1, 2, 3, 4]
TAU = 0.25


def test_budget_is_last_alpha_before_first_drop():
    assert edit_budget(ALPHAS, [1, 0.8, 0.3, 0.2, 0.1], TAU) == (2.0, False)


def test_budget_ignores_recovery_after_a_drop():
    assert edit_budget(ALPHAS, [1, 0.2, 0.6, 0.6, 0.6], TAU) == (0.0, False)


def test_lost_face_counts_as_a_drop():
    assert edit_budget(ALPHAS, [1, 0.9, np.nan, 0.9, 0.9], TAU) == (1.0, False)


def test_never_dropping_is_censored_at_the_largest_alpha():
    assert edit_budget(ALPHAS, [1, 0.9, 0.8, 0.7, 0.6], TAU) == (4.0, True)


def test_summary_rates_budgets_and_unusable_faces():
    id_cos = np.array([
        [1.0, 1.0, np.nan],
        [0.9, 0.2, np.nan],
        [0.3, 0.1, np.nan],
        [0.2, 0.1, np.nan],
        [0.1, 0.1, np.nan],
    ])
    delta = np.array([[0, 0, 0], [0.01, 0.02, 0], [0.02, 0.03, 0], [0.03, 0.04, 0], [0.04, 0.05, 0]], dtype=float)
    s = summarize(ALPHAS, id_cos, delta, {"0.001": TAU})
    assert s["n_faces"] == 2
    assert s["identity_kept_rate"]["0.001"] == [1.0, 0.5, 0.5, 0.0, 0.0]
    assert s["budget"]["0.001"]["per_face"] == [2.0, 0.0]
    assert s["budget"]["0.001"]["median"] == 1.0
    assert s["budget"]["0.001"]["censored_fraction"] == 0.0
    assert math.isclose(s["delta_clip_mean"][-1], 0.045)
