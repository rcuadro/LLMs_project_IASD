"""Tiny CPU-only fixtures shared by the active decoder tests."""
from types import SimpleNamespace
import torch


class TinyLM:
    """Conditional three-token model, whose cache encodes the full prefix."""
    def __init__(self, table):
        self.table=torch.tensor(table,dtype=torch.float32)
        self.config=SimpleNamespace(max_position_embeddings=64)

    def __call__(self, ids, past_key_values=None, use_cache=True):
        old=[] if past_key_values is None else past_key_values[0][0][0,0,:,0].int().tolist()
        full=old+ids[0].tolist()
        logits=torch.stack([self.table[sum(full[:i+1])%3].log() for i in range(len(old),len(full))])[None]
        cache=torch.tensor(full,dtype=torch.float32)[None,None,:,None]
        return SimpleNamespace(logits=logits,past_key_values=((cache,cache),))


class Tokenizer:
    eos_token_id=2
    def decode(self,ids,**kw): return str(ids)

