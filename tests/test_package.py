"""CPU-only correctness and stage integration; no downloads."""
import copy
import itertools
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import torch
from tests.helpers import TinyLM, Tokenizer
from specdecode.decoding import Decoder
from specdecode.config import validate,digest
from specdecode.sampling import probabilities,validate_sampling
from specdecode.storage import save,rows,append,lock
from specdecode.experiment import conditions,schedule,checked,fingerprint,execute
from specdecode.analysis import choose,estimate


def tiny():
    d=Decoder();d.device=torch.device('cpu');d.tokenizer=Tokenizer()
    d.target=TinyLM([[.6,.25,.15],[.1,.6,.3],[.25,.25,.5]])
    d.draft=TinyLM([[.2,.5,.3],[.6,.1,.3],[.1,.75,.15]])
    return d


class PackageTests(unittest.TestCase):
    def config(self):
        c=json.loads(Path('runs/software_checks/pythia_smoke/config.json').read_text());c['runtime']['device']='cpu'
        return validate(c)

    def test_unequal_temperatures_joint(self):
        d=tiny(); table=d.target.table.numpy()
        expected={s:float(table[0,s[0]]*table[s[0]%3,s[1]]) for s in itertools.product(range(3),repeat=2)}
        for tau in [.5,1.5]:
            counts={s:0 for s in expected}
            for seed in range(4000):
                s=tuple(d.generate([0],2,4,seed=seed,draft_temperature=tau,stop_on_eos=False).token_ids);counts[s]+=1
            self.assertLess(max(abs(counts[s]/4000-v) for s,v in expected.items()),.035)
        validate_sampling()

    def test_boundaries_and_temperature_validation(self):
        d=tiny()
        for n in [0,1,2,17]:
            for g in [None,1,8]:
                result=d.generate([0],n,g,draft_temperature=.75,stop_on_eos=False)
                self.assertEqual(len(result.token_ids),n)
        for t in [-1,float('nan')]:
            with self.assertRaises(ValueError):probabilities(torch.zeros(3),t)
        c=self.config();c['runtime']['dtype']='float16'
        with self.assertRaises(ValueError):validate(c)

    def test_stages_resume_overlap_and_analysis(self):
        c=self.config();c['decoding']['prompt_tokens']=1;c['decoding']['new_tokens']=3
        corpus={p:[dict(id=p+str(i),tokens=[0]) for i in range(3)] for p in ['pilot','calibration','evaluation']}
        with tempfile.TemporaryDirectory() as directory:
            run=Path(directory)
            save(run/'resolved_config.json',c);save(run/'corpus.json',corpus)
            save(run/'provenance.json',dict(config_digest=digest(c),corpus_digest=digest(corpus),code=fingerprint(),environment={}))
            save(run/'schedule.json',{p:schedule(c,corpus,p) for p in corpus})
            save(run/'validation.json',dict(toy=True))
            with patch('specdecode.models.load',return_value=tiny()),patch('specdecode.models.environment',return_value={}):
                for cmd in ['pilot','pilot','calibrate','evaluate','overlap','analyze']:execute(cmd,run)
            self.assertEqual(len(rows(run/'pilot.jsonl')),15)
            self.assertEqual(json.loads((run/'summary.json').read_text())['status'],'complete')
            self.assertTrue((run/'figures/overlap.png').exists())
            with lock(run):
                with self.assertRaises(FileExistsError):
                    with lock(run):pass
            selection=json.loads((run/'selection.json').read_text())
            selection['adjusted']={'tau':999.,'gamma':1};save(run/'selection.json',selection)
            with self.assertRaises(ValueError):execute('analyze',run)
            records=rows(run/'evaluation.jsonl')
            with self.assertRaises(ValueError):checked(records+records[:1],schedule(c,corpus,'evaluation'),c)
            with self.assertRaises(ValueError):checked(records[:-1],schedule(c,corpus,'evaluation'),c,True)

    def test_rejection_positions_and_full_acceptance(self):
        for position in range(3):
            d=tiny(); d.target=TinyLM([[0.,1.,0.]]*3)
            q=[[0.,1.,0.] for _ in range(3)];q[position]=[1.,0.,0.]
            d.draft=TinyLM(q)
            result=d.generate([0],9,4,temperature=0,draft_temperature=0,stop_on_eos=False)
            self.assertEqual(result.token_ids,[1]*9)
            self.assertGreater(result.rejected_blocks,0)
        d=tiny(); d.target=d.draft=TinyLM([[0.,1.,0.]]*3)
        r=d.generate([0],9,4,temperature=0,draft_temperature=0,stop_on_eos=False)
        self.assertEqual(r.rejected_blocks,0)
        self.assertEqual(r.token_ids,[1]*9)

    def test_storage_tail_and_malformed_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            p=Path(directory)/'rows.jsonl'
            p.write_bytes(b'{"ok":1}\n{"broken"')
            self.assertEqual(rows(p,True),[{'ok':1}])
            p.write_text('invalid\n')
            with self.assertRaises(json.JSONDecodeError):rows(p,True)

    def test_statistics(self):
        result=estimate([np.log(2)]*4,1000)
        self.assertAlmostEqual(result['ratio'],2)
        self.assertAlmostEqual(result['low'],2)

if __name__=='__main__':unittest.main()
