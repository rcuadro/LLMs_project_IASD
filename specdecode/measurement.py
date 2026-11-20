"""Warmup and synchronized generation latency; profiling is deliberately separate."""
from dataclasses import asdict
import torch


def measure(d, prompt, c, condition, seed):
    cuda=d.device.type=='cuda'
    if cuda: torch.cuda.reset_peak_memory_stats(d.device)
    result=d.generate(prompt, c['decoding']['new_tokens'], condition['gamma'],
        c['decoding']['target_temperature'], seed=seed, stop_on_eos=False,
        draft_temperature=condition['tau'] or 1.)
    row=result.record()
    row.update(peak_allocated_bytes=torch.cuda.max_memory_allocated(d.device) if cuda else None,
               peak_reserved_bytes=torch.cuda.max_memory_reserved(d.device) if cuda else None)
    return row


def warmup(d, prompt, c, conditions):
    for condition in conditions:
        d.generate(prompt, 8, condition['gamma'], c['decoding']['target_temperature'],
                   draft_temperature=condition['tau'] or 1., stop_on_eos=False)
