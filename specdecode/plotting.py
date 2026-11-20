"""Two report figures regenerated from saved data."""
import numpy as np
from .storage import rows


def plot(run,c,summary):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out=run/'figures'; out.mkdir(exist_ok=True)
    fig,ax=plt.subplots()
    for tau in c['decoding']['draft_temperatures']:
        points=[r for r in summary['grid'] if r['tau']==tau]
        ax.plot([r['gamma'] for r in points],[r['ratio'] for r in points],'o-',label=f'Draft T={tau}')
        for r in points: ax.vlines(r['gamma'],r['low'],r['high'])
    ax.axhline(1,color='gray',linestyle='--');ax.set(xlabel='Proposal length gamma',ylabel='Geometric paired speedup vs AR',title=f"{summary['articles']} articles; 95% pointwise cluster CIs")
    ax.legend();fig.tight_layout();fig.savefig(out/'speedup.png',dpi=180);plt.close(fig)
    overlap=[r for r in rows(run/'overlap.jsonl') if r['phase']=='evaluation']
    if not overlap: return
    fig,ax=plt.subplots(); temps=c['decoding']['draft_temperatures']; means=[];lo=[];hi=[]
    rng=np.random.default_rng(6302)
    for tau in temps:
        a=np.array([r['overlap'][str(tau)] for r in overlap]);means.append(a.mean())
        b=a[rng.integers(len(a),size=(c['experiment']['bootstrap_resamples'],len(a)))].mean(1)
        lo.append(np.quantile(b,.025));hi.append(np.quantile(b,.975))
    ax.plot(temps,means,'o-');ax.vlines(temps,lo,hi);ax.axvline(1,color='gray',linestyle='--')
    ax.set(xlabel='Draft temperature',ylabel='Mean common-prefix overlap',title='Target histories; 95% article bootstrap CIs')
    fig.tight_layout();fig.savefig(out/'overlap.png',dpi=180);plt.close(fig)
