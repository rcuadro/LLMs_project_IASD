"""Short calibration-only screening of two draft sizes; never uses test articles."""

import argparse
import copy
from datetime import datetime, timezone
import hashlib
import math
from pathlib import Path
import random
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import torch
from experiments.datadecide.adapter import load_models
from specdecode.config import digest, seed
from specdecode.decoding import Decoder
from specdecode.measurement import measure
from specdecode.models import environment
from specdecode.sampling import probabilities
from specdecode.storage import append, lock, read, save


def conditions():
    return [
        dict(target=t, size=s, draft=d, gamma=g)
        for t in ["D", "C"]
        for s in ["14M", "16M"]
        for d in ["D", "C"]
        for g in [1, 2, 4, 8]
    ] + [dict(target=t, size=None, draft=None, gamma=None) for t in ["D", "C"]]


def place(decoder, models, target, size=None, draft=None):
    target_key = "target_" + target
    draft_key = "draft" + size[:-1] + "_" + draft if size else target_key
    active = {target_key, draft_key}
    for key, model in models.items():
        if key not in active:
            model.to("cpu")
    if decoder.device.type == "cuda":
        torch.cuda.empty_cache()
    for key in active:
        models[key].to(decoder.device)
    decoder.target, decoder.draft = models[target_key], models[draft_key]
    decoder.sync()


def summarize(rows, docs, repetitions, overlaps):
    import numpy as np
    from specdecode.analysis import estimate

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
    curves = []
    for size in ["14M", "16M"]:
        for target in ["D", "C"]:
            for draft in ["D", "C"]:
                for gamma in [1, 2, 4, 8]:
                    values = [
                        np.mean(
                            [
                                math.log(
                                    index[doc["id"], rep, target, None, None, None][
                                        "seconds"
                                    ]
                                    / index[doc["id"], rep, target, size, draft, gamma][
                                        "seconds"
                                    ]
                                )
                                for rep in range(repetitions)
                            ]
                        )
                        for doc in docs
                    ]
                    curves.append(
                        dict(
                            size=size,
                            target=target,
                            draft=draft,
                            gamma=gamma,
                            **estimate(values, 2000),
                        )
                    )
    choices = {}
    scores = {}
    for size in ["14M", "16M"]:
        selected = [
            max(
                [
                    r
                    for r in curves
                    if r["size"] == size and r["target"] == t and r["draft"] == d
                ],
                key=lambda r: (r["ratio"], -r["gamma"]),
            )
            for t in ["D", "C"]
            for d in ["D", "C"]
        ]
        choices[size] = selected
        scores[size] = math.exp(sum(math.log(x["ratio"]) for x in selected) / 4)
    best = max(scores, key=scores.get)
    candidates = [s for s in scores if scores[s] >= scores[best] / 1.03]
    overlap_means = {
        s: float(
            np.mean(
                [
                    v
                    for row in overlaps
                    for key, v in row["overlap"].items()
                    if key.startswith(s + "_")
                ]
            )
        )
        for s in scores
    }
    winner = max(candidates, key=lambda s: (overlap_means[s], s == "16M"))
    return dict(
        status="complete",
        selected_size=winner,
        calibration_scores=scores,
        overlap_means=overlap_means,
        selected_gammas=choices,
        curves=curves,
        rule="Best balanced calibrated speedup; within 3% choose greater mean overlap, then 16M",
        note="Calibration screening only: selected-gamma scores are optimistically selected on these same six Wikipedia articles; not test evidence or multidomain validation.",
    )


@torch.inference_mode()
def diagnostics(decoder, models, config, docs, run):
    results = []
    for doc in docs:
        for target in ["D", "C"]:
            place(decoder, models, target)
            history = decoder.generate(
                doc["tokens"],
                128,
                seed=seed(8122026, "history", doc["id"], target),
                stop_on_eos=False,
            ).token_ids
            ids = doc["tokens"] + history[:-1]
            inp = torch.tensor([ids], device=decoder.device)
            p_logits = decoder.target(inp).logits[0, 127:].float().cpu()
            row = dict(doc_id=doc["id"], target=target, history=history, overlap={})
            for size in ["14M", "16M"]:
                for draft in ["D", "C"]:
                    place(decoder, models, target, size, draft)
                    q_logits = decoder.draft(inp).logits[0, 127:]
                    total = 0.0
                    for i in range(0, len(q_logits), 16):
                        p = probabilities(p_logits[i : i + 16].to(decoder.device))
                        q = probabilities(q_logits[i : i + 16])
                        total += float(torch.minimum(p, q).sum())
                    row["overlap"][size + "_" + draft] = total / len(q_logits)
            results.append(row)
            append(run / "overlap.jsonl", row)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    parser.add_argument("--source-run", required=True)
    parser.add_argument("--minutes", type=float, default=30)
    args = parser.parse_args()
    run = Path(args.run)
    run.mkdir(parents=True, exist_ok=True)
    if any(p.name not in ["console.log", "supervisor.pid"] for p in run.iterdir()):
        raise ValueError(
            "Output is not empty; use a new directory. No overwrite is allowed."
        )
    started = time.perf_counter()
    with lock(ROOT / "runs"), lock(run):

        def status(state, **extra):
            save(
                run / "status.json",
                dict(
                    status=state,
                    pid=__import__("os").getpid(),
                    timestamp=datetime.now(timezone.utc).isoformat(),
                    **extra,
                ),
            )

        try:
            status("loading")
            source = Path(args.source_run)
            c = copy.deepcopy(read(source / "resolved_config.json"))
            specs = {k: v for k, v in c["models"].items() if k.startswith("target_")}
            from huggingface_hub import HfApi

            api = HfApi()
            for size in ["14M", "16M"]:
                for corpus, recipe in [("D", "dolma1_7"), ("C", "c4")]:
                    repo = "allenai/DataDecide-" + recipe + "-" + size
                    specs["draft" + size[:-1] + "_" + corpus] = dict(
                        id=repo, revision=api.model_info(repo).sha
                    )
            c["models"] = specs
            c["decoding"].update(prompt_tokens=128, new_tokens=128)
            docs = read(source / "corpus.json")["calibration"][:6]
            if len(docs) != 6 or any(len(d["tokens"]) != 128 for d in docs):
                raise ValueError("Need six 128-token calibration articles")
            save(run / "resolved_config.json", c)
            save(run / "corpus.json", docs)
            torch.set_num_threads(4)
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            decoder = Decoder()
            decoder.device = torch.device(c["runtime"]["device"])
            if decoder.device.type != "cuda" or not torch.cuda.is_available():
                raise ValueError("CUDA required; no silent CPU fallback")
            models, decoder.tokenizer = load_models(c)
            paths = [
                Path(__file__),
                ROOT / "experiments/datadecide/adapter.py",
                *sorted((ROOT / "specdecode").glob("*.py")),
            ]
            save(
                run / "provenance.json",
                dict(
                    environment=environment(decoder),
                    source_run=str(source),
                    source={
                        str(p.relative_to(ROOT)): hashlib.sha256(
                            p.read_bytes()
                        ).hexdigest()
                        for p in paths
                    },
                    parameters={
                        k: sum(p.numel() for p in v.model.parameters())
                        for k, v in models.items()
                    },
                ),
            )
            # Validate alignment/cache and the output budget for all eight pairings.
            errors = []
            for target in ["D", "C"]:
                for size in ["14M", "16M"]:
                    for draft in ["D", "C"]:
                        place(decoder, models, target, size, draft)
                        inp = torch.tensor(
                            [docs[0]["tokens"][:8]], device=decoder.device
                        )
                        for model in [decoder.target, decoder.draft]:
                            full = model(inp, use_cache=True)
                            cached = model(
                                inp[:, -1:],
                                past_key_values=model(
                                    inp[:, :-1], use_cache=True
                                ).past_key_values,
                                use_cache=True,
                            )
                            errors.append(
                                float(
                                    (
                                        probabilities(full.logits[0, -1])
                                        - probabilities(cached.logits[0, -1])
                                    )
                                    .abs()
                                    .max()
                                )
                            )
                        for gamma in [1, 2, 4, 8]:
                            assert (
                                len(
                                    decoder.generate(
                                        inp[0].tolist(), 9, gamma, stop_on_eos=False
                                    ).token_ids
                                )
                                == 9
                            )
            if max(errors) > 0.005:
                raise ValueError(f"Alignment error {max(errors)}")
            save(
                run / "validation.json",
                dict(max_probability_error=max(errors), tolerance=0.005),
            )
            reps = None
            rows = []
            total = 408
            for rep in range(2):
                if rep == 1 and reps == 1:
                    break
                for doc_index, doc in enumerate(docs):
                    block_start = time.perf_counter()
                    methods = conditions()
                    random.Random(seed(8122026, "order", doc["id"], rep)).shuffle(
                        methods
                    )
                    for method in methods:
                        place(
                            decoder,
                            models,
                            method["target"],
                            method["size"],
                            method["draft"],
                        )
                        decoder.generate(
                            doc["tokens"], 8, method["gamma"], stop_on_eos=False
                        )
                        generation_seed = seed(
                            8122026, "sample", doc["id"], rep, method["target"]
                        )
                        result = measure(
                            decoder,
                            doc["tokens"],
                            c,
                            dict(gamma=method["gamma"], tau=1.0),
                            generation_seed,
                        )
                        if result["new_tokens"] != 128:
                            raise ValueError("Output length mismatch")
                        row = dict(
                            **method,
                            **result,
                            doc_id=doc["id"],
                            repetition=rep,
                            seed=generation_seed,
                        )
                        row["id"] = digest([doc["id"], rep, method])
                        append(run / "metrics.jsonl", row)
                        rows.append(row)
                        status("benchmark", completed=len(rows), expected=total)
                        print(f"benchmark {len(rows)}/{total}", flush=True)
                    if reps is None:
                        block_time = time.perf_counter() - block_start
                        elapsed = time.perf_counter() - started
                        reps = (
                            2
                            if elapsed + 1.25 * (11 * block_time + 90)
                            <= args.minutes * 60
                            else 1
                        )
                        total = 34 * 6 * reps
                        save(
                            run / "plan.json",
                            dict(
                                repetitions=reps,
                                expected=total,
                                first_block_seconds=block_time,
                                elapsed_seconds=elapsed,
                                planning_minutes=args.minutes,
                                rule="Timing-only choice after first full block; no effect-based stopping; finish selected schedule even if ETA slips.",
                            ),
                        )
            if len(rows) != total or len({r["id"] for r in rows}) != total:
                raise ValueError("Incomplete/duplicate benchmark")
            status("diagnostics", completed=total, expected=total)
            overlap = diagnostics(decoder, models, c, docs, run)
            summary = summarize(rows, docs, reps, overlap)
            save(run / "summary.json", summary)
            status(
                "complete",
                completed=total,
                expected=total,
                selected_size=summary["selected_size"],
                wall_seconds=time.perf_counter() - started,
            )
            print("Selected size:", summary["selected_size"], flush=True)
        except BaseException as e:
            status("failed", error=repr(e))
            raise


if __name__ == "__main__":
    main()
