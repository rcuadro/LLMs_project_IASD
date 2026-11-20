"""Frozen schedules, staged execution and strict resumable measurements."""
from datetime import datetime,timezone
import hashlib
import itertools
import math
from pathlib import Path
import random
import signal
import sys
from .config import digest, seed, validate
from .storage import read,save,rows,append,lock


def conditions(c):
    return [dict(tau=None,gamma=None)]+[dict(tau=t,gamma=g) for t,g in itertools.product(c['decoding']['draft_temperatures'],c['decoding']['gammas'])]


def schedule(c,corpus,phase):
    tasks=[]
    for rep in range(c['experiment'][phase+'_repetitions']):
        docs=list(corpus[phase]);random.Random(seed(c['experiment']['master_seed'],'docs',phase,rep)).shuffle(docs)
        for doc in docs:
            methods=conditions(c);random.Random(seed(c['experiment']['master_seed'],'order',phase,rep,doc['id'])).shuffle(methods)
            for method in methods:
                row=dict(phase=phase,doc_id=doc['id'],repetition=rep,config_digest=digest(c),**method)
                row['id']=digest(row);tasks.append(row)
    return tasks


def checked(records,tasks,c,complete=False):
    expected={r['id']:r for r in tasks};seen=set()
    for r in records:
        if r['id'] in seen or r['id'] not in expected: raise ValueError('Duplicate or foreign record')
        if any(r[k]!=v for k,v in expected[r['id']].items()): raise ValueError('Schedule identity mismatch')
        if r['new_tokens']!=c['decoding']['new_tokens'] or not math.isfinite(r['seconds']) or r['seconds']<=0:
            raise ValueError('Invalid timing or output length')
        if len(r['token_ids'])!=r['new_tokens']:raise ValueError('Token count does not match output IDs')
        if not 0<=r['accepted']<=r['verified']<=r['proposed']: raise ValueError('Invalid counters')
        seen.add(r['id'])
    if complete and seen!=set(expected):raise ValueError('Incomplete phase; final analysis refused')
    return seen


def fingerprint():
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(Path(__file__).parent.glob('*.py'))}


def prepare(config,run):
    from huggingface_hub import HfApi
    c=validate(read(config));api=HfApi()
    for role in ['target','draft']:
        c[role]['revision']=api.model_info(c[role]['id'],revision=c[role].get('revision') or 'main').sha
    c['data']['revision']=api.dataset_info(c['data']['id'],revision=c['data'].get('revision') or 'main').sha
    from .models import load,environment
    from .data import prepare as corpus_prepare
    d=load(c);corpus=corpus_prepare(c,d.tokenizer)
    save(run/'resolved_config.json',c);save(run/'corpus.json',corpus)
    save(run/'provenance.json',dict(config_digest=digest(c),corpus_digest=digest(corpus),code=fingerprint(),environment=environment(d)))
    save(run/'schedule.json',{p:schedule(c,corpus,p) for p in ['pilot','calibration','evaluation']})


def execute(command,run,config=None):
    run=Path(run);run.mkdir(parents=True,exist_ok=True)
    with lock(run):
        if command=='prepare':
            if (run/'resolved_config.json').exists():raise ValueError('Run already prepared; choose a new output directory')
            return prepare(config,run)
        c=validate(read(run/'resolved_config.json'));corpus=read(run/'corpus.json');prov=read(run/'provenance.json')
        if prov['config_digest']!=digest(c) or prov['corpus_digest']!=digest(corpus) or prov['code']!=fingerprint():
            raise ValueError('Run config, corpus or source changed; use a new directory')
        tasks=read(run/'schedule.json')
        if tasks!={p:schedule(c,corpus,p) for p in tasks}:raise ValueError('Schedule changed')
        methods=conditions(c)
        if command=='analyze':
            from .analysis import analyze
            checked(rows(run/'calibration.jsonl'),tasks['calibration'],c,True)
            records=rows(run/'evaluation.jsonl');checked(records,tasks['evaluation'],c,True)
            overlap=rows(run/'overlap.jsonl');ids=[(r['phase'],r['doc_id']) for r in overlap]
            expected={(p,a['id']) for p in ['calibration','evaluation'] for a in corpus[p]}
            if len(ids)!=len(set(ids)) or set(ids)!=expected:raise ValueError('Complete overlap diagnostics required')
            return analyze(run,c,corpus,records,methods)
        from .models import load,environment,validate_models
        d=load(c)
        if environment(d)!=prov['environment']:raise ValueError('Execution environment changed; use a new run')
        if command=='validate':
            from .sampling import validate_sampling
            result=dict(sampling=validate_sampling(),models=validate_models(d,c))
            save(run/'validation.json',result);return result
        if not (run/'validation.json').exists():raise ValueError('Run validate first')
        if command=='overlap':
            from .overlap import evaluate
            path=run/'overlap.jsonl';existing=rows(path,True);keys=[(r['phase'],r['doc_id']) for r in existing]
            if len(keys)!=len(set(keys)):raise ValueError('Duplicate overlap records')
            for phase in ['calibration','evaluation']:
                for a in corpus[phase]:
                    if (phase,a['id']) not in keys:append(path,evaluate(d,c,a,phase))
            return
        if command=='profile':
            import torch
            from .measurement import measure
            out=run/'profiles';out.mkdir(exist_ok=True)
            class ProfiledModel:
                def __init__(self,model,name):self.model,self.name,self.config=model,name,model.config
                def __call__(self,*args,**kwargs):
                    with torch.profiler.record_function(self.name):return self.model(*args,**kwargs)
            d.target=ProfiledModel(d.target,'target_forward')
            d.draft=ProfiledModel(d.draft,'draft_forward')
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]+([torch.profiler.ProfilerActivity.CUDA] if d.device.type=='cuda' else [])) as prof:
                measure(d,corpus['pilot'][0]['tokens'],c,methods[-1],123)
            prof.export_chrome_trace(str(out/'trace.json'))
            (out/'operators.txt').write_text(prof.key_averages().table(sort_by='self_cpu_time_total',row_limit=50))
            return
        phase={'calibrate':'calibration','evaluate':'evaluation'}.get(command,command)
        if phase not in tasks:raise ValueError('Unknown stage')
        if phase!='pilot':checked(rows(run/'pilot.jsonl'),tasks['pilot'],c,True)
        if phase=='evaluation':
            calibration=rows(run/'calibration.jsonl');checked(calibration,tasks['calibration'],c,True)
            selection=read(run/'selection.json')
            from .analysis import choose
            expected=choose(calibration,corpus['calibration'],c['experiment']['calibration_repetitions'],methods)
            if any(selection[k]!=v for k,v in expected.items()):raise ValueError('Frozen selection altered')
            if selection['calibration_digest']!=digest(calibration):raise ValueError('Calibration changed')
        from .measurement import measure,warmup
        path=run/(phase+'.jsonl');existing=rows(path,True);done=checked(existing,tasks[phase],c)
        warmup(d,corpus[phase][0]['tokens'],c,methods)
        stopped=False
        def stop(*_):
            nonlocal stopped
            stopped=True
        old={s:signal.signal(s,stop) for s in [signal.SIGINT,signal.SIGTERM]}
        try:
            articles={a['id']:a for a in corpus[phase]}
            for task in tasks[phase]:
                if stopped:break
                if task['id'] in done:continue
                generation_seed=seed(c['experiment']['master_seed'],'generation',phase,task['doc_id'],task['repetition'])
                result=measure(d,articles[task['doc_id']]['tokens'],c,task,generation_seed)
                record=dict(**task,**result,seed=generation_seed,timestamp=datetime.now(timezone.utc).isoformat())
                append(path,record);done.add(task['id'])
                print(f'{phase}: {len(done)}/{len(tasks[phase])}',flush=True)
            save(run/'status.json',dict(phase=phase,status='interrupted' if stopped else 'complete',completed=len(done),expected=len(tasks[phase])))
        finally:
            for s,handler in old.items():signal.signal(s,handler)
        if not stopped and phase=='calibration':
            from .analysis import choose
            records=rows(path);checked(records,tasks[phase],c,True)
            selection=dict(**choose(records,corpus[phase],c['experiment']['calibration_repetitions'],methods),calibration_digest=digest(records))
            if (run/'selection.json').exists() and read(run/'selection.json')!=selection:raise ValueError('Frozen selection changed')
            save(run/'selection.json',selection)
        if not stopped and phase=='pilot':
            records=rows(path);total=sum(r['seconds'] for r in records)
            save(run/'pilot_estimate.json',dict(pilot_seconds=total,estimated_calibration_seconds=total/len(records)*len(tasks['calibration']),estimated_evaluation_seconds=total/len(records)*len(tasks['evaluation']),note='Timing-only estimate; excludes loading, validation, diagnostics and drift'))
