"""Validated JSON configuration and stable identities."""
import hashlib
import json
import math


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def seed(master, *parts):
    return int(digest([master, *parts])[:15], 16)


def validate(c):
    d, r = c['decoding'], c['runtime']
    for name in ['target_temperature', 'draft_temperatures']:
        values = d[name] if isinstance(d[name], list) else [d[name]]
        if not values or any(not math.isfinite(v) or v <= 0 for v in values):
            raise ValueError('Experimental temperatures must be finite and positive')
    if 1.0 not in d['draft_temperatures'] or len(set(d['draft_temperatures'])) != len(d['draft_temperatures']):
        raise ValueError('Unique draft temperatures must include 1')
    if not d['gammas'] or any(type(g) is not int or g < 1 for g in d['gammas']) or len(set(d['gammas'])) != len(d['gammas']):
        raise ValueError('Gammas must be distinct positive integers')
    if r['batch_size'] != 1 or r['dtype'] not in ['float16', 'float32'] or r['probability_dtype'] != 'float32':
        raise ValueError('Supported: batch=1, FP16/FP32 weights, FP32 probabilities')
    if r['device'] == 'cpu' and r['dtype'] != 'float32':
        raise ValueError('Use FP32 on CPU')
    if any(type(d[k]) is not int or d[k] < 1 for k in ['prompt_tokens', 'new_tokens']):
        raise ValueError('Positive integer token budgets required')
    if d['stop_on_eos']:
        raise ValueError('Equal-length benchmark requires stop_on_eos=false')
    for phase in ['pilot', 'calibration', 'evaluation']:
        if c['data'][phase+'_articles'] < 3 or c['experiment'][phase+'_repetitions'] < 1:
            raise ValueError('Need at least three articles and one repetition per phase')
    if len({c['data'][p+'_split'] for p in ['pilot','calibration','evaluation']}) != 3:
        raise ValueError('Phases require distinct dataset splits')
    return c
