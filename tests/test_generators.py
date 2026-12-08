"""Generator registry and vendored import isolation. Does not download weights."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hcsd_project.config import load_config
from hcsd_project.generators import REGISTRY
from hcsd_project.generators.vendor import activate_repo

ROOT = Path(__file__).resolve().parents[1]


class GeneratorConfigTest(unittest.TestCase):
    def test_stylegan3_is_registered_and_not_the_default_run(self):
        self.assertIn("stylegan3", REGISTRY)
        cfg = load_config(ROOT / "configs" / "default_config.yaml")
        model = cfg["models"]["stylegan3-ffhq"]
        self.assertEqual(model["type"], "stylegan3")
        self.assertEqual(model["weights"], "stylegan3_r_ffhq")
        self.assertNotIn("layer_groups", model)
        self.assertEqual(cfg["run"]["models"], ["stylegan2-ffhq"])
        self.assertEqual(cfg["models"]["stylegan2-ffhq"]["type"], "stylegan2_ada")

    def test_each_vendor_tree_imports_on_its_own(self):
        try:
            import torch  # noqa: F401
        except ModuleNotFoundError:
            self.skipTest("torch is not installed")
        for name in ("stylegan2_ada", "stylegan3"):
            repo = activate_repo(ROOT / "third_party" / name)
            import legacy

            self.assertTrue(hasattr(legacy, "load_network_pkl"))
            self.assertEqual(Path(legacy.__file__).resolve().parent, repo)


if __name__ == "__main__":
    unittest.main()
