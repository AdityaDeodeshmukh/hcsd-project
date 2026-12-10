import pytest

from hcsd_project.config import load_config
from hcsd_project.identity import identity_threshold


def test_default_threshold_is_lfw_fmr_1e3():
    cfg = load_config()
    assert identity_threshold(cfg) == pytest.approx(0.2443)


def test_strict_threshold_and_override():
    cfg = load_config()
    assert identity_threshold(cfg, 1e-4) == pytest.approx(0.3132)
    assert identity_threshold(cfg, "1e-4") == pytest.approx(0.3132)
    assert identity_threshold(load_config(overrides=["identity.threshold_fmr=0.0001"])) == pytest.approx(0.3132)


def test_identity_settings_present():
    ic = load_config()["identity"]
    assert ic["pad"] == 0.25 and ic["det_size"] == 640 and ic["detector"] == "buffalo_l"
    lo, hi = ic["thresholds_ci95"][0.001]
    assert lo < ic["thresholds"][0.001] < hi
