"""Common target histories; never part of benchmark latency."""
import torch
from .sampling import probabilities
from .config import seed


@torch.inference_mode()
def evaluate(d, c, article, phase):
    prompt=article['tokens']
    history=d.generate(prompt,c['decoding']['new_tokens'],temperature=c['decoding']['target_temperature'],seed=seed(c['experiment']['master_seed'],'overlap',phase,article['id']),stop_on_eos=False).token_ids
    ids=prompt+history
    # Sequence chunks keep full-vocabulary temporary tensors bounded.
    totals={str(t):0. for t in c['decoding']['draft_temperatures']}; count=0
    pc=qc=None
    for start in range(0,len(ids),16):
        chunk=torch.tensor([ids[start:start+16]],device=d.device)
        po=d.target(chunk,past_key_values=pc,use_cache=True); pc=po.past_key_values
        qo=d.draft(chunk,past_key_values=qc,use_cache=True); qc=qo.past_key_values
        positions=[i for i in range(chunk.shape[1]) if len(prompt)-1<=start+i<len(ids)-1]
        if not positions: continue
        p=probabilities(po.logits[0,positions],c['decoding']['target_temperature'])
        for tau in c['decoding']['draft_temperatures']:
            q=probabilities(qo.logits[0,positions],tau)
            totals[str(tau)]+=float(torch.minimum(p,q).sum())
        count+=len(positions)
    return dict(phase=phase,doc_id=article['id'],history=history,prefix_count=count,
                overlap={t:v/count for t,v in totals.items()})
