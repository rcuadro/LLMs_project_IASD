import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from run_experiments import allocate, snapshot_config
from experiments.datadecide.analysis import contrasts
from experiments.datadecide.run import tasks, complete


class CoordinationTests(unittest.TestCase):
    def test_run_owns_its_input_config(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "input.json"
            source.write_text(json.dumps({"seed": 1}))
            run = root / "attempt"
            run.mkdir()
            snapshot = snapshot_config(run, source)
            self.assertEqual(snapshot, (run / "config.json").resolve())
            self.assertEqual(snapshot_config(run, source), snapshot)
            source.write_text(json.dumps({"seed": 2}))
            self.assertEqual(json.loads(snapshot.read_text()), {"seed": 1})
            with self.assertRaises(ValueError):
                snapshot_config(run, source)

    def test_force_preserves_and_resume(self):
        with tempfile.TemporaryDirectory() as d:
            with patch("run_experiments.ROOT", Path(d)):
                p = allocate(d, "datadecide")
                (p / "sentinel").write_text("keep")
                with self.assertRaises(ValueError):
                    allocate(d, "datadecide")
                self.assertEqual(allocate(d, "datadecide", resume=True), p)
                (p / "campaign.json").write_text(json.dumps({"status": "complete"}))
                with self.assertRaises(ValueError):
                    allocate(d, "datadecide", resume=True)
                q = allocate(d, "datadecide", force=True)
                self.assertNotEqual(p, q)
                self.assertEqual((p / "sentinel").read_text(), "keep")

    def test_crossed_signs(self):
        a, b, m = contrasts(np.array([[1.0, 2.0, 2.0, 1.0]]))
        self.assertGreater(m[0], 0)
        a, b, m = contrasts(np.array([[1.0, 2.0, 1.0, 2.0]]))
        self.assertAlmostEqual(m[0], 0)
        self.assertAlmostEqual(contrasts(np.ones((2, 4)))[2].sum(), 0)

    def test_legacy_temperature_is_protected(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            old = root / "runs/gpt2"
            old.mkdir(parents=True)
            (old / "resolved_config.json").write_text("{}")
            (old / "supervisor.json").write_text(json.dumps({"status": "complete"}))
            with patch("run_experiments.ROOT", root):
                with self.assertRaises(ValueError):
                    allocate(root / "runs", "temperature")
                with self.assertRaises(ValueError):
                    allocate(root / "runs", "temperature", resume=True)
                self.assertNotEqual(
                    allocate(root / "runs", "temperature", force=True), old
                )

    def test_schedule_and_duplicates(self):
        c = json.loads(Path("runs/datadecide-20261207T232149556572Z-244239/config.json").read_text())
        corpus = {"pilot": [{"id": "one"}]}
        s = tasks(c, corpus, "pilot")
        self.assertEqual(len(s), 6)
        r = [dict(**x, new_tokens=128, token_ids=[0] * 128, seconds=1.0) for x in s]
        complete(r, s, c, True)
        with self.assertRaises(ValueError):
            complete(r + r[:1], s, c)
        with self.assertRaises(ValueError):
            complete(r[:-1], s, c, True)


if __name__ == "__main__":
    unittest.main()
