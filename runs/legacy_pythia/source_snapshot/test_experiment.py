"""Correctness checks independent of pretrained text quality and GPU timing."""
import itertools
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from speculative_backend import Decoder, validate_sampling
from analyze_experiment import holm, paired_arrays, analyze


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


def tiny(p=None,q=None):
    d=Decoder.__new__(Decoder); d.device=torch.device('cpu'); d.tokenizer=Tokenizer()
    p=p or [[.6,.25,.15],[.1,.6,.3],[.25,.25,.5]]
    q=q or [[.2,.5,.3],[.6,.1,.3],[.1,.75,.15]]
    d.target=TinyLM(p); d.draft=TinyLM(q)
    return d


class Tests(unittest.TestCase):
    def test_finite_distributions(self):
        self.assertEqual(validate_sampling()['exact_fixtures'],4)

    def test_conditional_joint_distribution(self):
        d=tiny(); table=d.target.table.numpy()
        expected={seq:float(table[0,seq[0]]*table[seq[0]%3,seq[1]]*table[(seq[0]+seq[1])%3,seq[2]])
                  for seq in itertools.product(range(3),repeat=3)}
        for gamma in [1,3]:
            counts={seq:0 for seq in expected}
            for seed in range(6000):
                seq=tuple(d.generate([0],3,gamma,seed=seed,stop_on_eos=False).token_ids)
                counts[seq]+=1
            self.assertLess(max(abs(counts[k]/6000-v) for k,v in expected.items()),.03)

    def test_cache_rollback_greedy_and_boundaries(self):
        for d in [tiny(),tiny([[1.,0,0]]*3,[[0.,1.,0]]*3),tiny([[1.,0,0]]*3,[[1.,0,0]]*3)]:
            for budget in [0,1,2,17]:
                ar=d.generate([0],budget,temperature=0,stop_on_eos=False)
                for gamma in [1,4,8]:
                    r=d.generate([0],budget,gamma,temperature=0,stop_on_eos=False)
                    self.assertEqual(r.token_ids,ar.token_ids)
                    self.assertEqual(len(r.token_ids),budget)
        d=tiny([[0.,0,1.]]*3,[[0.,0,1.]]*3)
        r=d.generate([0],17,8,temperature=0)
        self.assertEqual(r.token_ids,[2]); self.assertTrue(r.eos)
        self.assertEqual(r.accepted,1)
        d=tiny([[1.,0,0]]*3,[[0.,1.,0]]*3)
        r=d.generate([0],17,8,temperature=0,stop_on_eos=False)
        self.assertGreater(r.rejected_blocks,0)
        d=tiny([[1.,0,0]]*3,[[1.,0,0]]*3)
        r=d.generate([0],17,4,temperature=0,stop_on_eos=False)
        self.assertEqual(r.rejected_blocks,0); self.assertLess(r.target_calls,17)

    def test_crash_fragment_recovery(self):
        from run_experiment import repair_tail
        with tempfile.TemporaryDirectory() as directory:
            p=Path(directory)/'metrics.jsonl'
            p.write_bytes(b'{"complete": true}\n{"fragment":')
            repair_tail(p)
            self.assertEqual(p.read_bytes(),b'{"complete": true}\n')
            repair_tail(p)
            self.assertEqual(p.read_bytes(),b'{"complete": true}\n')

    def test_document_clustering_and_multiplicity(self):
        np.testing.assert_allclose(holm([.001,.02,.04]),[.003,.04,.04])
        plan=dict(gammas=[1,2,4,8],contexts=[64,256],repetitions=2,document_ids=['a','b','c','d'])
        rows=[]
        for doc in plan['document_ids']:
            for c in plan['contexts']:
                for rep in range(2):
                    for g in [None,1,2,4,8]:
                        if doc=='d' and c==256 and rep==1 and g==8: continue
                        rows.append(dict(doc_id=doc,context=c,repetition=rep,gamma=g,
                                         seconds=2 if g is None else 1, tokens_per_target_call=2))
        docs,labels,logs,tokens=paired_arrays(rows,plan)
        self.assertEqual(docs,['a','b','c']); self.assertEqual(logs.shape,(3,8))
        np.testing.assert_allclose(logs,np.log(2))
        with tempfile.TemporaryDirectory() as directory:
            p=Path(directory); (p/'plan.json').write_text(json.dumps(plan))
            (p/'metrics.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
            result=analyze(p,1000)
            self.assertEqual(result['status'],'PROVISIONAL_INCOMPLETE')
            self.assertEqual(result['family_tests'],12)
            self.assertTrue((p/'speedup.png').exists())


if __name__=='__main__': unittest.main()
