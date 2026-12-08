"""Experiment folders, cross-experiment reuse and resume, with a fake generator and featurizer."""
import filecmp
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

try:
    import torch
except ModuleNotFoundError:   # the fakes below return tensors, like the real models
    torch = None

if torch is not None:
    from hcsd_project import cli

MODEL = "stylegan2-ffhq"
FILES = ["w.npy", "w_avg.npy", "w_test.npy", "embeddings.npy", "attribute_scores.json", "grid.png"]


class Fakes:
    """Counts model loads and rendered latents. `fail_after` raises once that many are rendered."""

    def __init__(self):
        self.reset()
        self.fail_after = None

    def reset(self):
        self.gen_loads = self.feat_loads = self.rendered = 0

    def load_generator(self, cfg, name):
        self.gen_loads += 1
        return _FakeGen(self)

    def load_featurizer(self, cfg, name):
        self.feat_loads += 1
        return _FakeFeat(cfg)


class _FakeGen:
    device, w_dim, num_ws = "cpu", 4, 2
    w_avg = torch.zeros(4) if torch is not None else None

    def __init__(self, fakes):
        self.fakes = fakes

    def sample_w(self, n, seed, psi):
        return torch.from_numpy(np.random.RandomState(seed).randn(n, 4).astype("float32") * psi)

    def synthesize(self, w):
        if self.fakes.fail_after is not None and self.fakes.rendered >= self.fakes.fail_after:
            raise RuntimeError("simulated crash")
        self.fakes.rendered += len(w)
        v = ((w.numpy()[:, :3] + 3) * 40).clip(0, 255).astype("uint8")
        return torch.from_numpy(np.broadcast_to(v[:, None, None, :], (len(w), 32, 32, 3)).copy())


class _FakeFeat:
    def __init__(self, cfg):
        self.attribute_prompt_list = [["a", "b"]]
        self.score = cfg["featurizers"]["clip"].get("score", "cos_diff")

    def encode_images(self, imgs):
        return torch.tensor(np.stack([i.mean((0, 1)) for i in imgs]) / 255.0)

    def compute_image_attribute_similarity(self, e):
        k = 1 if self.score == "cos_diff" else 2
        return {p[0]: (np.asarray(e).sum(1) * k * len(p[0])).tolist() for p in self.attribute_prompt_list}

    def compute_attribute_cosines(self, e):
        return {p[0]: {"target": [0.1], "neutral": [0.2]} for p in self.attribute_prompt_list}


@unittest.skipIf(torch is None, "torch is not installed")
class ExperimentTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.out = Path(self._tmp.name)
        self.fakes = Fakes()
        for target, fake in (("load_generator", self.fakes.load_generator),
                             ("load_featurizer", self.fakes.load_featurizer)):
            patcher = mock.patch.object(cli, target, fake)
            patcher.start()
            self.addCleanup(patcher.stop)

    def run_exp(self, name, *sets, resume=False, reuse=True):
        cfg = cli.load_config(overrides=[
            f"paths.outputs_dir={self.out}", "run.n_latents=50", "run.chunk_size=20",
            *sets,
        ])
        self.fakes.reset()
        try:
            cli.run_experiment(cfg, name, reuse=reuse, resume=resume)
        finally:
            self.setup_of = lambda n=name: yaml.safe_load((self.out / n / "experiment.yaml").read_text())

    def source(self, name):
        return yaml.safe_load((self.out / name / "experiment.yaml").read_text())["sources"][MODEL]

    def same_files(self, a, b):
        files = FILES + [f"images/{i:06d}.png" for i in range(16)]
        return all(filecmp.cmp(self.out / a / MODEL / f, self.out / b / MODEL / f, shallow=False)
                   for f in files)

    # -- reuse ---------------------------------------------------------------------------

    def test_same_settings_reuse_everything_without_the_generator(self):
        self.run_exp("a")
        self.run_exp("b")
        self.assertEqual((self.fakes.gen_loads, self.fakes.feat_loads, self.fakes.rendered), (0, 0, 0))
        self.assertEqual(self.source("b")["reused_from"], "a")
        self.assertTrue(self.same_files("a", "b"))

    def test_new_prompts_or_score_only_load_the_featurizer(self):
        self.run_exp("a")
        prompts = self.out / "prompts.yaml"
        prompts.write_text(yaml.safe_dump({"clip": {"attribute_prompt_list": [["x", "y"]]}}))
        for name, override in (("p", f"run.prompts_file={prompts}"), ("s", "featurizers.clip.score=softmax")):
            self.run_exp(name, override)
            self.assertEqual((self.fakes.gen_loads, self.fakes.feat_loads), (0, 1), name)
            self.assertIn("attribute_scores.json", self.source(name)["computed"], name)

    def test_changed_generation_settings_run_the_generator(self):
        self.run_exp("a")
        for i, override in enumerate(["run.n_images=8", "run.n_test=10", "run.psi=0.5", "run.seed=9"]):
            self.run_exp(f"x{i}", override)
            self.assertEqual(self.source(f"x{i}"), {"generated": True}, override)
            self.assertEqual(self.fakes.rendered, 50, override)

    def test_no_reuse_flag_and_failed_experiments_are_not_sources(self):
        self.run_exp("a")
        self.run_exp("b", reuse=False)
        self.assertEqual(self.source("b"), {"generated": True})
        self.fakes.fail_after = 25
        with self.assertRaises(RuntimeError):
            self.run_exp("bad", "run.seed=5")
        self.fakes.fail_after = None
        self.run_exp("c", "run.seed=5")
        self.assertEqual(self.source("c"), {"generated": True})   # not copied from "bad"

    # -- experiment folders --------------------------------------------------------------

    def test_existing_experiment_is_never_overwritten(self):
        self.run_exp("a")
        with self.assertRaisesRegex(FileExistsError, "already exists"):
            self.run_exp("a")
        with self.assertRaisesRegex(FileExistsError, "completed"):
            self.run_exp("a", resume=True)

    def test_default_name_is_a_timestamp_and_bad_names_are_rejected(self):
        self.run_exp(None)
        names = [p.name for p in self.out.iterdir()]
        self.assertEqual(len(names), 1)
        self.assertRegex(names[0], r"^\d{8}-\d{6}$")
        with self.assertRaises(ValueError):
            self.run_exp("../escape")

    def test_experiment_yaml_records_the_setup(self):
        self.run_exp("a", "run.psi=0.6")
        setup = yaml.safe_load((self.out / "a" / "experiment.yaml").read_text())
        self.assertEqual(setup["status"], "completed")
        self.assertEqual(setup["config"]["run"]["psi"], 0.6)
        self.assertEqual(setup["models"], [MODEL])
        self.assertIn("clip", setup["prompts"])

    # -- resume --------------------------------------------------------------------------

    def crash(self, name, *sets):
        self.fakes.fail_after = 25   # chunk 0 (20 latents) finishes, chunk 1 crashes
        with self.assertRaises(RuntimeError):
            self.run_exp(name, *sets, reuse=False)
        self.fakes.fail_after = None

    def test_resume_continues_from_saved_chunks_and_matches_a_fresh_run(self):
        self.crash("r", "run.seed=3")
        self.assertEqual(self.setup_of("r")["status"], "failed")
        with self.assertRaisesRegex(FileExistsError, "--resume"):
            self.run_exp("r", "run.seed=3", reuse=False)

        self.run_exp("r", "run.seed=3", resume=True, reuse=False)
        self.assertEqual(self.fakes.rendered, 30)   # chunks 1 and 2 only
        self.assertEqual(self.setup_of("r")["status"], "completed")
        self.assertEqual(self.setup_of("r")["resumes"][0]["previous_status"], "failed")

        self.run_exp("fresh", "run.seed=3", reuse=False)
        self.assertEqual(self.fakes.rendered, 50)
        self.assertTrue(self.same_files("r", "fresh"))

    def test_resume_with_changed_generation_settings_fails(self):
        self.crash("r", "run.seed=3")
        with self.assertRaisesRegex(RuntimeError, "different run"):
            self.run_exp("r", "run.seed=4", resume=True, reuse=False)

    def test_resume_needs_an_existing_experiment_and_a_name(self):
        with self.assertRaises(FileNotFoundError):
            self.run_exp("missing", resume=True)
        with self.assertRaises(ValueError):
            self.run_exp(None, resume=True)


if __name__ == "__main__":
    unittest.main()
