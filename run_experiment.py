"""Eight-hour estimated, fixed-sample, resumable speculative decoding study.

Example: .venv/bin/python -u run_experiment.py --output runs/night --hours 8
Rerun the SAME command to resume. Does not stop on statistical significance.
"""
import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import random
import signal
import subprocess
import time

import numpy as np
from scipy import stats
import torch

from speculative_backend import Decoder, validate_sampling
from experiment_data import prepare
from analyze_experiment import analyze, load_rows, paired_arrays

GAMMAS = [1,2,4,8]
CONTEXTS = [64,256]
STOP = False


def stamp():
    return datetime.now(timezone.utc).isoformat()


def save(path, data):
    temp = path.with_suffix(path.suffix+'.tmp')
    with temp.open('w') as f:
        json.dump(data,f,indent=2); f.write('\n'); f.flush(); os.fsync(f.fileno())
    temp.replace(path)


def append(path, row):
    with path.open('a') as f:
        f.write(json.dumps(row)+'\n'); f.flush(); os.fsync(f.fileno())


def repair_tail(path):
    if not path.exists(): return
    data=path.read_bytes()
    if data and not data.endswith(b'\n'):
        # Only a final unterminated line can be a crash fragment.
        path.write_bytes(data[:data.rfind(b'\n')+1])


def telemetry():
    try:
        r=subprocess.run(['nvidia-smi','--query-gpu=temperature.gpu,memory.used,utilization.gpu,power.draw',
                          '--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=5)
        return r.stdout.strip()
    except (OSError, subprocess.TimeoutExpired): return None


def fingerprint():
    names=['speculative_backend.py','experiment_data.py','run_experiment.py','analyze_experiment.py']
    return {name:hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest() for name in names}


def run_block(decoder, doc, rep, tokens, seed, path, phase, done):
    global STOP
    conditions=[(c,g) for c in CONTEXTS for g in [None,*GAMMAS]]
    # Stable, randomized order within every document/repetition block.
    order_seed=int(hashlib.sha256(f'{seed}:{doc["id"]}:{rep}:{phase}'.encode()).hexdigest()[:12],16)
    random.Random(order_seed).shuffle(conditions)
    for context,gamma in conditions:
        key=(doc['id'],context,rep,gamma)
        if key in done: continue
        if STOP: return
        run_seed=(order_seed+rep) % (2**63-1)
        if decoder.device.type=='cuda': torch.cuda.reset_peak_memory_stats(decoder.device)
        result=decoder.generate(doc['tokens'][:context],max_new_tokens=tokens,
                                gamma=gamma,temperature=1.,seed=run_seed,stop_on_eos=False)
        row=result.record()
        row.update(doc_id=doc['id'],context=context,repetition=rep,gamma=gamma,
                   seed=run_seed,phase=phase,timestamp=stamp(),
                   gpu_peak_allocated_bytes=torch.cuda.max_memory_allocated(decoder.device)
                   if decoder.device.type=='cuda' else None)
        assert row['new_tokens']==tokens
        append(path,row); done.add(key)


def main(args):
    global STOP
    out=Path(args.output); out.mkdir(parents=True,exist_ok=True)
    lock=(out/'runner.lock').open('w')
    try: fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError: raise SystemExit('Another runner owns this output directory')
    def stop(signum,frame):
        global STOP
        STOP=True
        print('Stop requested; finishing current generation and saving metrics.',flush=True)
    signal.signal(signal.SIGTERM,stop); signal.signal(signal.SIGINT,stop)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    decoder=Decoder(dtype=torch.float32)
    env=decoder.metadata()
    env.update(cpu=os.cpu_count(),torch_threads=torch.get_num_threads(),tf32=False)
    corpus=prepare(decoder.tokenizer,out/'corpus.json',args.seed)
    config=dict(hours=args.hours,tokens=args.tokens,repetitions=args.repetitions,
                pilot_documents=args.pilot_documents,seed=args.seed,documents=args.documents,
                min_documents=args.min_documents,max_documents=args.max_documents)
    provenance=dict(config=config,environment=env,code=fingerprint(),dataset_revision=corpus['revision'])
    provenance_path=out/'provenance.json'
    if provenance_path.exists():
        if json.loads(provenance_path.read_text()) != provenance:
            raise SystemExit('Configuration/environment/code changed. Use a new output directory.')
    else: save(provenance_path,provenance)
    print(stamp(),'Validating before timing...',flush=True)
    validation=dict(sampling=validate_sampling(),models=decoder.validate(),timestamp=stamp())
    save(out/'validation.json',validation)
    documents=corpus['documents']
    if len(documents)<args.pilot_documents+3: raise ValueError('Insufficient distinct articles')
    for length in CONTEXTS:
        for gamma in [None,*GAMMAS]:
            if STOP: return
            decoder.generate(documents[0]['tokens'][:length],32,gamma,seed=args.seed,stop_on_eos=False)
    for name in ['pilot.jsonl','metrics.jsonl']: repair_tail(out/name)
    pilotpath=out/'pilot.jsonl'
    pilotrows=load_rows(pilotpath)
    done={(r['doc_id'],r['context'],r['repetition'],r['gamma']) for r in pilotrows}
    for i,doc in enumerate(documents[:args.pilot_documents]):
        run_block(decoder,doc,0,args.tokens,args.seed,pilotpath,'pilot',done)
        print(stamp(),f'Pilot {i+1}/{args.pilot_documents}',flush=True)
        if STOP: return
    pilotrows=load_rows(pilotpath)
    pilotplan=dict(gammas=GAMMAS,contexts=CONTEXTS,repetitions=1,
                   document_ids=[d['id'] for d in documents[:args.pilot_documents]])
    _,_,pilotlogs,_=paired_arrays(pilotrows,pilotplan)
    # Upper 90% confidence bound on pilot SD, normal approximation for planning.
    sigma=pilotlogs.std(0,ddof=1)*math.sqrt((args.pilot_documents-1)/stats.chi2.ppf(.1,args.pilot_documents-1))
    zcrit=stats.norm.ppf(1-.05/(2*12)); zpower=stats.norm.ppf(.8)
    needed=np.ceil(((zcrit+zpower)*sigma/math.log(1.05))**2).astype(int)
    seconds_per_doc=sum(r['seconds'] for r in pilotrows)/args.pilot_documents*args.repetitions
    pilot_seconds=sum(r['seconds'] for r in pilotrows)
    # Reserve 8% for Python/I/O, drift, validation and analysis. Fixed N thereafter.
    available=max(0,args.hours*3600-pilot_seconds-120)*.92
    capacity=max(3,int(available/seconds_per_doc))
    n=args.documents or min(capacity,args.max_documents,len(documents)-args.pilot_documents)
    n=min(n,len(documents)-args.pilot_documents)
    if n<3: raise ValueError('At least three main documents required')
    selected=documents[args.pilot_documents:args.pilot_documents+n]
    plan_path=out/'plan.json'
    plan=dict(gammas=GAMMAS,contexts=CONTEXTS,repetitions=args.repetitions,tokens=args.tokens,
              temperature=1.,stop_on_eos=False,document_ids=[d['id'] for d in selected],
              seed=args.seed,primary_family='8 speedup contrasts + 4 context interactions; two-sided Holm 0.05',
              duration_estimate_hours=(n*seconds_per_doc+pilot_seconds+120)/3600,
              planning=dict(pilot_documents=args.pilot_documents,excluded_from_main=True,
                            target_relative_improvement=.05,power=.8,family_size=12,
                            conservative_required_documents_per_speedup=needed.tolist(),
                            conservative_mde_per_speedup=(np.exp((zcrit+zpower)*sigma/np.sqrt(n))-1).tolist(),
                            meets_min_documents=n>=args.min_documents,
                            meets_5percent_power_all_speedups=bool(n>=max(needed)),
                            caution='Pilot-based approximation, not a guarantee; interactions are not power-targeted.'),
              created=stamp())
    if plan_path.exists():
        plan=json.loads(plan_path.read_text())
        selected=[d for docid in plan['document_ids'] for d in documents if d['id']==docid]
    else: save(plan_path,plan)
    print(json.dumps(plan,indent=2),flush=True)
    if not plan['planning']['meets_5percent_power_all_speedups']:
        print('WARNING: pilot cannot establish 80% power for a 5% effect in every contrast. See MDE in plan.json.',flush=True)
    if not plan['planning']['meets_min_documents']:
        print('WARNING: fewer than requested minimum distinct articles fit in estimated budget.',flush=True)
    if args.calibrate_only:
        print('Calibration complete; run the same command without --calibrate-only to start the fixed plan.',flush=True)
        return
    mainpath=out/'metrics.jsonl'
    rows=load_rows(mainpath)
    done={(r['doc_id'],r['context'],r['repetition'],r['gamma']) for r in rows}
    expected=len(selected)*len(CONTEXTS)*(len(GAMMAS)+1)*args.repetitions
    for rep in range(args.repetitions):
        order=selected.copy(); random.Random(args.seed+rep).shuffle(order)
        for doc in order:
            run_block(decoder,doc,rep,args.tokens,args.seed,mainpath,'main',done)
            append(out/'progress.jsonl',dict(timestamp=stamp(),completed=len(done),expected=expected,gpu=telemetry()))
            print(stamp(),f'{len(done)}/{expected} measurements saved',flush=True)
            if STOP: break
        if STOP: break
    if STOP:
        save(out/'status.json',dict(status='interrupted',completed=len(done),expected=expected,timestamp=stamp()))
        print('Resume with the same command. Main inferential analysis deferred.',flush=True)
        return
    summary=analyze(out,args.resamples)
    save(out/'status.json',dict(status=summary['status'],completed=len(done),expected=expected,timestamp=stamp()))
    print(stamp(),'Finished:',summary['status'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',default='runs/overnight')
    p.add_argument('--calibrate-only',action='store_true',help='Save pilot and fixed plan without starting main experiment')
    p.add_argument('--hours',type=float,default=8.)
    p.add_argument('--tokens',type=int,default=256)
    p.add_argument('--repetitions',type=int,default=3)
    p.add_argument('--pilot-documents',type=int,default=6)
    p.add_argument('--documents',type=int)
    p.add_argument('--min-documents',type=int,default=64)
    p.add_argument('--max-documents',type=int,default=512)
    p.add_argument('--seed',type=int,default=20261119)
    p.add_argument('--resamples',type=int,default=20000)
    a=p.parse_args()
    if a.hours<=0 or a.tokens<1 or a.tokens+max(CONTEXTS)>2048 or a.repetitions<1 or a.pilot_documents<3 or a.resamples<1000 or (a.documents is not None and a.documents<3):
        p.error('Invalid budget, token count, repetitions, pilot, documents or resamples')
    main(a)
