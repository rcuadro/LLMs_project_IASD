"""Prespecified crossed corpus contrasts; articles are the sampling units."""

import numpy as np
from specdecode.analysis import estimate
from specdecode.storage import save, read


def contrasts(values):
    # Columns: DD, DC, CD, CC. Positive log contrast favors matching.
    a = np.log(values[:, 1] / values[:, 0])
    b = np.log(values[:, 2] / values[:, 3])
    return a, b, (a + b) / 2


def analyze(run, c, corpus, records, overlap):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    articles = corpus["evaluation"]
    reps = c["experiment"]["evaluation_repetitions"]
    index = {
        (r["doc_id"], r["repetition"], r["target"], r["draft"]): r for r in records
    }
    cells = [("D", "D"), ("D", "C"), ("C", "D"), ("C", "C")]
    times = np.array(
        [
            [
                np.exp(
                    np.mean(
                        [
                            np.log(index[a["id"], r, t, d]["seconds"])
                            for r in range(reps)
                        ]
                    )
                )
                for t, d in cells
            ]
            for a in articles
        ]
    )
    a, b, m = contrasts(times)
    n = c["experiment"]["bootstrap_resamples"]
    effects = dict(D=estimate(a, n), C=estimate(b, n), G=estimate(m, n))
    overlaps = {
        (r["doc_id"], r["target"]): r for r in overlap if r["phase"] == "evaluation"
    }
    betas = np.array(
        [[overlaps[x["id"], t]["overlap"][d] for t, d in cells] for x in articles]
    )
    delta = (betas[:, 0] - betas[:, 1] + betas[:, 3] - betas[:, 2]) / 2
    rng = np.random.default_rng(6301)
    boot = delta[rng.integers(len(delta), size=(n, len(delta)))].mean(1)
    row_deltas = {"D": betas[:, 0] - betas[:, 1], "C": betas[:, 3] - betas[:, 2]}
    overlap_rows = {}
    for key, values in row_deltas.items():
        draws = values[rng.integers(len(values), size=(n, len(values)))].mean(1)
        overlap_rows[key] = dict(
            mean=float(values.mean()),
            low=float(np.quantile(draws, 0.025)),
            high=float(np.quantile(draws, 0.975)),
        )
    summary = dict(
        status="complete",
        articles=len(articles),
        latency_matched_vs_crossed=effects,
        overlap_rows=overlap_rows,
        overlap_matched_difference=dict(
            mean=float(delta.mean()),
            low=float(np.quantile(boot, 0.025)),
            high=float(np.quantile(boot, 0.975)),
        ),
        cells=[],
    )
    speeds = []
    for t, d in cells:
        logs = [
            np.mean(
                [
                    np.log(
                        index[x["id"], r, t, None]["seconds"]
                        / index[x["id"], r, t, d]["seconds"]
                    )
                    for r in range(reps)
                ]
            )
            for x in articles
        ]
        e = estimate(logs, n)
        speeds.append(e["ratio"])
        summary["cells"].append(
            dict(
                target=t,
                draft=d,
                speedup=e,
                overlap=float(betas[:, cells.index((t, d))].mean()),
            )
        )
    summary["peak_allocated_bytes"] = max(
        r.get("peak_allocated_bytes") or 0 for r in records
    )
    quality = read(run / "quality.json")
    summary["draft_quality"] = {
        d: dict(
            mean_article_nll=float(
                np.mean([x["nll"] for x in quality if x["draft"] == d])
            ),
            perplexity=float(
                np.exp(np.mean([x["nll"] for x in quality if x["draft"] == d]))
            ),
        )
        for d in ["D", "C"]
    }
    summary["ci"] = "95% article-cluster bootstrap; secondary intervals pointwise"
    save(run / "summary.json", summary)
    import csv

    with (run / "summary.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(["target", "draft", "speedup", "low", "high", "overlap"])
        for x in summary["cells"]:
            w.writerow([x["target"], x["draft"], *x["speedup"].values(), x["overlap"]])
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, vals, title in zip(
        axes,
        [betas.mean(0), speeds],
        ["Common-prefix overlap", "Speedup vs same-target AR"],
    ):
        v = np.asarray(vals).reshape(2, 2)
        ax.imshow(v)
        ax.set(
            xticks=[0, 1],
            yticks=[0, 1],
            xticklabels=["Dolma", "C4"],
            yticklabels=["Dolma", "C4"],
            xlabel="Draft corpus",
            ylabel="Target corpus",
            title=title,
        )
        for i in range(2):
            for j in range(2):
                ax.text(
                    j,
                    i,
                    f"{v[i,j]:.3f}" + (" *" if i == j else ""),
                    ha="center",
                    color="white",
                )
    fig.suptitle(f"{len(articles)} articles; * matched corpus; gamma=2")
    fig.tight_layout()
    fig.savefig(run / "corpus_cross.png", dpi=180)
    plt.close(fig)
    return summary
