"""Article-clustered paired estimates; no model loading or GPU dependency."""
import numpy as np
from .storage import read, rows, save
from .config import digest


def estimate(values, resamples=20000):
    a=np.asarray(values,float)
    rng=np.random.default_rng(6301)
    boot=np.concatenate([a[rng.integers(len(a),size=(min(200,resamples-i),len(a)))].mean(1)
                         for i in range(0,resamples,200)])
    return dict(ratio=float(np.exp(a.mean())),low=float(np.exp(np.quantile(boot,.025))),high=float(np.exp(np.quantile(boot,.975))))


def paired(records, articles, reps, condition, reference=None):
    index={(r['doc_id'],r['repetition'],r['tau'],r['gamma']):r for r in records}
    ref=reference or dict(tau=None,gamma=None)
    return [np.mean([np.log(index[a['id'],r,ref['tau'],ref['gamma']]['seconds']/
                           index[a['id'],r,condition['tau'],condition['gamma']]['seconds']) for r in range(reps)]) for a in articles]


def choose(records, articles, reps, conditions):
    def key(x):
        score=np.mean(paired(records,articles,reps,x))
        return (-score,x['gamma'],abs(x['tau']-1),x['tau'])
    candidates=[x for x in conditions if x['gamma'] is not None]
    return dict(adjusted=min(candidates,key=key),equal=min([x for x in candidates if x['tau']==1],key=key))


def analyze(run, c, corpus, records, conditions):
    selection=read(run/'selection.json')
    if selection['calibration_digest'] != digest(rows(run/'calibration.jsonl')):
        raise ValueError('Calibration changed after selection')
    calibration=rows(run/'calibration.jsonl')
    expected=choose(calibration,corpus['calibration'],c['experiment']['calibration_repetitions'],conditions)
    if any(selection[k]!=v for k,v in expected.items()):raise ValueError('Frozen selection was altered')
    n=c['experiment']['bootstrap_resamples']; reps=c['experiment']['evaluation_repetitions']
    grid=[dict(**x,**estimate(paired(records,corpus['evaluation'],reps,x),n)) for x in conditions if x['gamma'] is not None]
    direct=estimate(paired(records,corpus['evaluation'],reps,selection['adjusted'],selection['equal']),n)
    summary=dict(status='complete',articles=len(corpus['evaluation']),grid=grid,selection=selection,
                 adjusted_vs_equal=direct,ci='95% pointwise article-cluster bootstrap',timing_scope='prefill+generation; excludes loading, tokenization, decoding, IO and diagnostics')
    save(run/'summary.json',summary)
    import csv
    with (run/'summary.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=grid[0].keys()); w.writeheader();w.writerows(grid)
    from .plotting import plot
    plot(run,c,summary)
    return summary
