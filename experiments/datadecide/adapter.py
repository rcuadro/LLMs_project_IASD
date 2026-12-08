"""Official Ai2 model wrapper, legacy KV contract, explicitly masked padding."""

from types import SimpleNamespace
import torch


class Model:
    def __init__(self, model, vocab):
        self.model = model
        self.vocab = vocab
        self.config = SimpleNamespace(
            max_position_embeddings=model.config.max_sequence_length
        )

    def __call__(self, ids, **kwargs):
        out = self.model(input_ids=ids, **kwargs)
        out.logits[..., self.vocab :] = float("-inf")
        if out.past_key_values is not None:
            out.past_key_values = tuple(tuple(layer) for layer in out.past_key_values)
        return out

    def to(self, device):
        self.model.to(device)
        return self


def load_models(c):
    from hf_olmo import OLMoForCausalLM
    from transformers import AutoTokenizer

    registry = {}
    tokenizer = None
    identity = None
    configs = {}
    for name, spec in c["models"].items():
        t = AutoTokenizer.from_pretrained(
            spec["id"], revision=spec["revision"], trust_remote_code=False
        )
        value = (t.backend_tokenizer.to_str(), t.special_tokens_map, t.get_vocab())
        if identity is not None and value != identity:
            raise ValueError("Four models must share tokenizer semantics")
        identity = value
        tokenizer = t
        model = OLMoForCausalLM.from_pretrained(
            spec["id"],
            revision=spec["revision"],
            torch_dtype=getattr(torch, c["runtime"]["dtype"]),
            attn_implementation="eager",
        ).eval()
        model.config.flash_attention = False
        key = name.split("_")[0]
        shape = (
            model.config.d_model,
            model.config.n_layers,
            model.config.n_heads,
            sum(p.numel() for p in model.parameters()),
        )
        if key in configs and configs[key] != shape:
            raise ValueError("Corpus variants differ in architecture or size")
        configs[key] = shape
        registry[name] = Model(model, len(t))
    return registry, tokenizer
