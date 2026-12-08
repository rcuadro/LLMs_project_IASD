"""Paired document statistics with equal domain weights and stratified bootstrap."""

import math
import numpy as np
from specdecode.storage import save


def interval(values, domains, draws):
    a = np.asarray(values)
    groups = [np.where(np.asarray(domains) == d)[0] for d in ["wiki", "web", "code"]]
    rng = np.random.default_rng(42)
    boot = sum(a[rng.choice(ix, size=(draws, len(ix)))].mean(1) for ix in groups) / 3
    return dict(
        ratio=float(np.exp(np.mean([a[ix].mean() for ix in groups]))),
        low=float(np.exp(np.quantile(boot, 0.025))),
        high=float(np.exp(np.quantile(boot, 0.975))),
    )


def compute(rows, docs, reps, draws):
    from itertools import product

    index = {
        (
            r["doc_id"],
            r["repetition"],
            r["target"],
            r["size"],
            r["draft"],
            r["gamma"],
        ): r
        for r in rows
    }
    domains = [d["domain"] for d in docs]
    curves = []
    logs = {}
    for t, s, d, g in product(["D", "C"], ["150M", "16M"], ["D", "C"], [1, 2, 4, 8]):
        v = np.array(
            [
                np.mean(
                    [
                        math.log(
                            index[x["id"], r, t, None, None, None]["seconds"]
                            / index[x["id"], r, t, s, d, g]["seconds"]
                        )
                        for r in range(reps)
                    ]
                )
                for x in docs
            ]
        )
        logs[t, s, d, g] = v
        curves.append(
            dict(
                target=t,
                size=s,
                draft=d,
                gamma=g,
                **interval(v, domains, draws),
                domains={
                    z: float(np.exp(v[np.array(domains) == z].mean()))
                    for z in set(domains)
                },
            )
        )
    contrasts = {}
    for s in ["150M", "16M"]:
        m = {
            g: (
                logs["D", s, "D", g]
                - logs["D", s, "C", g]
                + logs["C", s, "C", g]
                - logs["C", s, "D", g]
            )
            / 2
            for g in [1, 2, 4, 8]
        }
        contrasts[s] = dict(
            G={str(g): interval(v, domains, draws) for g, v in m.items()},
            J=interval(m[8] - m[1], domains, draws),
        )
    return dict(
        curves=curves,
        affinity=contrasts,
        ci="95% stratified document bootstrap; secondary CIs pointwise",
    )


def report(run, c, corpus, rows, calibration):
    result = compute(
        rows, corpus["evaluation"], c["repetitions"]["evaluation"], c["bootstrap"]
    )
    cal = compute(
        calibration, corpus["calibration"], c["repetitions"]["calibration"], 1000
    )
    selected = {}
    for s in ["150M", "16M"]:
        for t in ["D", "C"]:
            for d in ["D", "C"]:
                winner = max(
                    (
                        x
                        for x in cal["curves"]
                        if x["size"] == s and x["target"] == t and x["draft"] == d
                    ),
                    key=lambda x: (x["ratio"], -x["gamma"]),
                )
                selected[f"{t}/{s}/{d}"] = winner["gamma"]
    if selected != __import__("specdecode.storage", fromlist=["read"]).read(
        run / "selection.json"
    ):
        raise ValueError("Selection changed")
    result.update(
        status="complete", selected_gammas=selected, documents=len(corpus["evaluation"])
    )
    save(run / "summary.json", result)
    import csv

    with (run / "summary.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(["target", "size", "draft", "gamma", "speedup", "low", "high"])
        for x in result["curves"]:
            w.writerow(
                [
                    x[k]
                    for k in [
                        "target",
                        "size",
                        "draft",
                        "gamma",
                        "ratio",
                        "low",
                        "high",
                    ]
                ]
            )
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    for i, s in enumerate(["150M", "16M"]):
        for j, z in enumerate(["wiki", "web", "code"]):
            for t in ["D", "C"]:
                for d in ["D", "C"]:
                    rr = [
                        x
                        for x in result["curves"]
                        if x["size"] == s and x["target"] == t and x["draft"] == d
                    ]
                    axes[i, j].plot(
                        [x["gamma"] for x in rr],
                        [x["domains"][z] for x in rr],
                        "o-",
                        label=t + "/" + d,
                    )
            axes[i, j].axhline(1, color="gray", linestyle="--")
            axes[i, j].set(title=f"{s}: {z}", xlabel="gamma", ylabel="Speedup vs AR")
            axes[i, j].legend()
    fig.tight_layout()
    fig.savefig(run / "speedup.png", dpi=180)
    plt.close(fig)
