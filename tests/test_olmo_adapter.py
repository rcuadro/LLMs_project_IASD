"""Optional real-architecture CPU tests; never download checkpoints."""

import os
import unittest
from types import SimpleNamespace
import torch


@unittest.skipUnless(
    os.environ.get("TEST_OLMO") == "1", "Run TEST_OLMO=1 in the OLMo environment"
)
class OLMoAdapterTests(unittest.TestCase):
    def test_padding_cache_and_greedy(self):
        from hf_olmo import OLMoConfig, OLMoForCausalLM
        from experiments.datadecide.adapter import Model
        from specdecode.decoding import Decoder

        torch.set_num_threads(1)
        torch.manual_seed(17)
        c = OLMoConfig(
            d_model=32,
            n_heads=4,
            n_layers=2,
            mlp_ratio=8,
            vocab_size=128,
            embedding_size=128,
            max_sequence_length=64,
            flash_attention=False,
            init_device="cpu",
            eos_token_id=0,
            pad_token_id=1,
        )
        c._attn_implementation = "eager"
        d = Decoder()
        d.device = torch.device("cpu")
        d.tokenizer = SimpleNamespace(eos_token_id=0)
        d.target = Model(OLMoForCausalLM(c, init_params=True).eval(), 120)
        d.draft = Model(OLMoForCausalLM(c, init_params=True).eval(), 120)
        ids = torch.tensor([[2, 3, 4, 5]])
        with torch.inference_mode():
            full = d.target(ids, use_cache=True)
            self.assertTrue(torch.isneginf(full.logits[..., 120:]).all())
            prefix = d.target(ids[:, :2], use_cache=True)
            cached = d.target(
                ids[:, 2:], past_key_values=prefix.past_key_values, use_cache=True
            )
            torch.testing.assert_close(
                cached.logits[..., :120], full.logits[:, 2:, :120], atol=1e-5, rtol=1e-4
            )
            reference = d.generate([2, 3], 9, temperature=0, stop_on_eos=False)
            for g in [1, 2, 4]:
                actual = d.generate(
                    [2, 3], 9, g, temperature=0, draft_temperature=0, stop_on_eos=False
                )
                self.assertEqual(actual.token_ids, reference.token_ids)
