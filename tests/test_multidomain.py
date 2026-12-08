import unittest
import numpy as np
from types import SimpleNamespace
from test_experiment import TinyLM, Tokenizer
from experiments.multidomain.decoding import Decoder
from experiments.multidomain.run import conditions, schedule, checked, select
from experiments.multidomain.analysis import interval, compute
import torch


class MultiTests(unittest.TestCase):
    def test_counts_histograms(self):
        self.assertEqual(len(conditions()), 34)
        d = Decoder()
        d.device = torch.device("cpu")
        d.tokenizer = Tokenizer()
        d.target = d.draft = TinyLM([[0.0, 1.0, 0.0]] * 3)
        for g in [1, 2, 4, 8]:
            x = d.generate(
                [0], 17, g, temperature=0, draft_temperature=0, stop_on_eos=False
            )
            self.assertEqual(len(x.token_ids), 17)
            self.assertEqual(sum(x.acceptance_histogram.values()), x.target_calls)
            self.assertEqual(
                sum(
                    int(k.split(":")[1]) * v for k, v in x.acceptance_histogram.items()
                ),
                x.accepted,
            )

    def test_group_disjoint_data(self):
        from unittest.mock import patch
        from experiments.multidomain.data import prepare

        class Tok:
            def __call__(self, text, **kw):
                return {
                    "input_ids": [2] * len(text),
                    "offset_mapping": [(i, i + 1) for i in range(len(text))],
                }

        def fixture(domain, revisions):
            for i in range(250):
                yield domain + str(i), "\n".join(
                    [f"{domain} example {i} content"] * 80
                ), {}

        c = {
            "seed": 42,
            "pool_documents": 200,
            "data_revisions": {},
            "documents": {"pilot": 3, "calibration": 12, "evaluation": 48},
        }
        with patch("experiments.multidomain.data.records", fixture):
            corpus = prepare(c, Tok(), set())
        self.assertEqual(len(corpus["evaluation"]), 144)
        seen = set()
        for phase in ["pilot", "calibration", "evaluation"]:
            for d in corpus[phase]:
                self.assertNotIn((d["domain"], d["group"]), seen)
                seen.add((d["domain"], d["group"]))
                self.assertEqual(len(d["tokens"]), 128)
                self.assertEqual(len(d["reference"]), 128)

    def test_balanced_statistics(self):
        docs = [dict(id=z, domain=z) for z in ["wiki", "web", "code"]]
        c = dict(seed=42, repetitions={"evaluation": 1})
        tasks = schedule(c, docs, "evaluation")
        self.assertEqual(len(tasks), 102)
        records = [
            dict(
                **x,
                token_ids=[0] * 8,
                seconds=1.0 if x["gamma"] is None else 0.5,
                accepted=0,
                verified=0,
                proposed=0,
            )
            for x in tasks
        ]
        checked(records, tasks, 8, True)
        with self.assertRaises(ValueError):
            checked(records[:-1], tasks, 8, True)
        out = compute(records, docs, 1, 100)
        self.assertTrue(all(abs(x["ratio"] - 2) < 1e-8 for x in out["curves"]))
        self.assertEqual(len(select(out["curves"])), 8)
        self.assertAlmostEqual(out["affinity"]["150M"]["J"]["ratio"], 1.0)
