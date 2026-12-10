import numpy as np

from hcsd_project.synthetic_impostors import impostor_stats


def unit(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def test_distinct_faces_stay_below_threshold():
    E = np.eye(20, 32)
    s = impostor_stats(E, {"0.001": 0.244}, n_boot=50)
    assert s["n_pairs"] == 190
    assert s["above"]["0.001"]["pairs_above"] == 0
    assert s["above"]["0.001"]["ci95"] == [0.0, 0.0]


def test_lookalike_faces_are_counted():
    rng = np.random.default_rng(0)
    base = rng.normal(size=(1, 64))
    E = unit(np.vstack([base + 0.01 * rng.normal(size=(5, 64)), rng.normal(size=(15, 64))]))
    s = impostor_stats(E, {"0.001": 0.244, "0.0001": 0.313}, n_boot=100, seed=1)
    a = s["above"]["0.001"]
    assert a["pairs_above"] >= 10
    assert a["ci95"][0] <= a["fraction_above"] <= a["ci95"][1]
    assert s["above"]["0.0001"]["pairs_above"] <= a["pairs_above"]
    assert {(p["a"], p["b"]) for p in s["top_pairs"]} <= {(x, y) for x in range(5) for y in range(5) if x < y}


def test_bootstrap_is_reproducible():
    E = unit(np.random.default_rng(2).normal(size=(30, 16)))
    a = impostor_stats(E, {"0.001": 0.3}, n_boot=40, seed=3)
    b = impostor_stats(E, {"0.001": 0.3}, n_boot=40, seed=3)
    assert a == b
