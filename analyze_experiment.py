"""Document-level paired inference; repeats are never independent samples."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from scipy import stats


def load_rows(path):
    rows = []
    if Path(path).exists():
        for line in Path(path).read_text().splitlines():
            if line.strip():
                rows.append(json.loads(line))
    return rows


def paired_arrays(rows, plan):
    gs, lengths = plan['gammas'], plan['contexts']
    index = {}
    for r in rows:
        key = (r['doc_id'], r['context'], r['repetition'], r['gamma'])
        if key in index:
            raise ValueError(f'Duplicate measurement: {key}')
        index[key] = r
    complete = []
    for doc in plan['document_ids']:
        if all((doc, length, rep, g) in index for length in lengths
               for rep in range(plan['repetitions']) for g in [None, *gs]):
            complete.append(doc)
    labels = [(length, g) for length in lengths for g in gs]
    log_ratios, tokens = [], []
    for doc in complete:
        lr, tk = [], []
        for length, g in labels:
            lr.append(np.mean([np.log(index[doc, length, rep, None]['seconds'] /
                                      index[doc, length, rep, g]['seconds'])
                               for rep in range(plan['repetitions'])]))
            tk.append(np.mean([index[doc, length, rep, g]['tokens_per_target_call']
                               for rep in range(plan['repetitions'])]))
        log_ratios.append(lr)
        tokens.append(tk)
    return complete, labels, np.array(log_ratios).reshape(-1, len(labels)), np.array(tokens).reshape(-1, len(labels))


def holm(pvalues):
    order = np.argsort(pvalues)
    adjusted = np.empty(len(order))
    running = 0.
    for rank, j in enumerate(order):
        running = max(running, (len(order) - rank) * pvalues[j])
        adjusted[j] = min(1., running)
    return adjusted


def analyze(directory, resamples=20000):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    directory = Path(directory)
    plan = json.loads((directory / 'plan.json').read_text())
    docs, labels, logs, tokens = paired_arrays(load_rows(directory / 'metrics.jsonl'), plan)
    if len(docs) < 3:
        return dict(status='insufficient_complete_documents', complete_documents=len(docs))
    # Eight speedups and four context interactions, all preregistered as one family.
    ng = len(plan['gammas'])
    contrasts = np.column_stack([logs, logs[:, ng:] - logs[:, :ng]])
    m = contrasts.shape[1]
    means = contrasts.mean(0)
    p = np.array([float(stats.ttest_1samp(contrasts[:, j], 0).pvalue)
                  if contrasts[:, j].std() > 0 else (1. if means[j] == 0 else 0.) for j in range(m)])
    adjusted = holm(p)
    rng = np.random.default_rng(6301)
    boot = np.empty((resamples, m))
    boot_tokens = np.empty((resamples, len(labels)))
    for start in range(0, resamples, 200):
        n = min(200, resamples - start)
        ix = rng.integers(0, len(docs), size=(n, len(docs)))
        boot[start:start+n] = contrasts[ix].mean(1)
        boot_tokens[start:start+n] = tokens[ix].mean(1)
    # Bonferroni percentile bootstrap CIs: approximate family coverage >=95%.
    lo, hi = np.quantile(boot, [.05/(2*m), 1-.05/(2*m)], axis=0)
    se = contrasts.std(0, ddof=1) / np.sqrt(len(docs))
    tcrit = stats.t.ppf(1-.05/(2*m), len(docs)-1)
    rows = []
    for j in range(m):
        length, gamma = labels[j] if j < len(labels) else ('256/64', plan['gammas'][j-len(labels)])
        rows.append(dict(kind='speedup' if j < len(labels) else 'context_interaction',
                         context=length, gamma=gamma, documents=len(docs),
                         geometric_ratio=float(np.exp(means[j])),
                         simultaneous_bootstrap_low=float(np.exp(lo[j])),
                         simultaneous_bootstrap_high=float(np.exp(hi[j])),
                         simultaneous_t_low=float(np.exp(means[j]-tcrit*se[j])),
                         simultaneous_t_high=float(np.exp(means[j]+tcrit*se[j])),
                         p_two_sided=float(p[j]), p_holm=float(adjusted[j]),
                         significant_holm=bool(adjusted[j] < .05)))
    full = len(docs) == len(plan['document_ids'])
    summary = dict(status='complete' if full else 'PROVISIONAL_INCOMPLETE',
                   planned_documents=len(plan['document_ids']), complete_documents=len(docs),
                   family_tests=m, contrasts=rows,
                   note='Document clusters; repeats averaged; inference conditional on this corpus/hardware. '
                        'Incomplete runs are descriptive only. No significance-based stopping.')
    (directory / 'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    with (directory / 'summary.csv').open('w') as f:
        writer=csv.DictWriter(f, fieldnames=rows[0].keys()); writer.writeheader(); writer.writerows(rows)
    for kind in ['speedup','tokens']:
        fig, ax = plt.subplots(figsize=(7,4))
        for li, length in enumerate(plan['contexts']):
            sl=slice(li*ng,(li+1)*ng)
            if kind=='speedup':
                y=np.exp(means[sl]); low=np.exp(lo[sl]); high=np.exp(hi[sl])
            else:
                y=tokens[:,sl].mean(0)
                low,high=np.quantile(boot_tokens[:,sl],[.05/(2*len(labels)),1-.05/(2*len(labels))],axis=0)
            # Draw intervals independently: percentile intervals need not contain point estimate.
            ax.plot(plan['gammas'],y,'o-',label=f'{length} tokens de contexto')
            ax.vlines(plan['gammas'],low,high,alpha=.7)
        ax.axhline(1,color='gray',linestyle='--')
        ax.set(xlabel='γ',ylabel='Aceleración (media geométrica)' if kind=='speedup' else 'Tokens / llamada objetivo',
               xticks=plan['gammas'], title=f'{len(docs)} artículos; IC simultáneos bootstrap')
        ax.legend(); fig.tight_layout(); fig.savefig(directory / f'{kind}.png',dpi=160); plt.close(fig)
    return summary


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('directory'); p.add_argument('--resamples',type=int,default=20000)
    a=p.parse_args(); print(json.dumps(analyze(a.directory,a.resamples),indent=2))
