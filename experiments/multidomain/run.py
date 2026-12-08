"""Smoke-gated full multidomain study. Fixed sample; no time-based cutoff."""

import argparse
import copy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import torch
from experiments.datadecide.adapter import load_models
from experiments.draft_selection.run import place
from experiments.multidomain.decoding import Decoder
from experiments.multidomain.data import prepare
from experiments.multidomain.analysis import compute, report
from specdecode.config import digest, seed
from specdecode.storage import save, read, rows, append
from specdecode.measurement import measure
from specdecode.models import environment


def conditions():
    return [
        dict(target=t, size=s, draft=d, gamma=g)
        for t in ["D", "C"]
        for s in ["150M", "16M"]
        for d in ["D", "C"]
        for g in [1, 2, 4, 8]
    ] + [dict(target=t, size=None, draft=None, gamma=None) for t in ["D", "C"]]


def schedule(c, docs, phase):
    result = []
    for rep in range(c["repetitions"][phase]):
        ordered = sorted(docs, key=lambda d: seed(c["seed"], phase, rep, d["id"]))
        for doc in ordered:
            methods = conditions()
            random.Random(seed(c["seed"], phase, rep, doc["id"], "order")).shuffle(
                methods
            )
            for method in methods:
                x = dict(
                    **method,
                    doc_id=doc["id"],
                    domain=doc["domain"],
                    repetition=rep,
                    phase=phase,
                    config=digest(c),
                )
                x["id"] = digest(x)
                result.append(x)
    return result


def checked(records, tasks, tokens, full=False):
    expected = {x["id"]: x for x in tasks}
    seen = set()
    for r in records:
        if (
            r["id"] in seen
            or r["id"] not in expected
            or any(r[k] != v for k, v in expected[r["id"]].items())
        ):
            raise ValueError("Duplicate or foreign record")
        if (
            len(r["token_ids"]) != tokens
            or not 0 < r["seconds"] < float("inf")
            or not 0 <= r["accepted"] <= r["verified"] <= r["proposed"]
        ):
            raise ValueError("Invalid record")
        seen.add(r["id"])
    if full and seen != set(expected):
        raise ValueError("Incomplete phase")
    return seen


def select(curves):
    return {
        f"{t}/{s}/{d}": max(
            (
                x
                for x in curves
                if x["target"] == t and x["size"] == s and x["draft"] == d
            ),
            key=lambda x: (x["ratio"], -x["gamma"]),
        )["gamma"]
        for t in ["D", "C"]
        for s in ["150M", "16M"]
        for d in ["D", "C"]
    }


def phase(run, c, decoder, models, docs, name, status):
    tasks = schedule(c, docs, name)
    path = run / (name + ".jsonl")
    existing = rows(path, True)
    done = checked(existing, tasks, c["tokens"])
    index = {d["id"]: d for d in docs}
    for task in tasks:
        if task["id"] in done:
            continue
        place(decoder, models, task["target"], task["size"], task["draft"])
        prompt = index[task["doc_id"]]["tokens"]
        decoder.generate(prompt, 8, task["gamma"], stop_on_eos=False)
        sd = seed(
            c["seed"],
            name,
            task["doc_id"],
            task["repetition"],
            task["target"],
            "generation",
        )
        metrics = measure(
            decoder,
            prompt,
            {"decoding": {"new_tokens": c["tokens"], "target_temperature": 1}},
            dict(gamma=task["gamma"], tau=1),
            sd,
        )
        append(
            path,
            dict(
                **task,
                **metrics,
                seed=sd,
                timestamp=datetime.now(timezone.utc).isoformat(),
            ),
        )
        done.add(task["id"])
        status(name, completed=len(done), expected=len(tasks))
        print(f"{name} {len(done)}/{len(tasks)}", flush=True)
    result = rows(path)
    checked(result, tasks, c["tokens"], True)
    return result


@torch.inference_mode()
def validate(decoder, models, doc):
    errors = []
    for t in ["D", "C"]:
        for s in ["150M", "16M"]:
            for d in ["D", "C"]:
                place(decoder, models, t, s, d)
                inp = torch.tensor([doc["tokens"][:8]], device=decoder.device)
                for model in [decoder.target, decoder.draft]:
                    block = model(inp, use_cache=True)
                    cache = model(inp[:, :-1], use_cache=True).past_key_values
                    last = model(inp[:, -1:], past_key_values=cache, use_cache=True)
                    errors.append(
                        float(
                            (
                                block.logits[0, -1].float().softmax(-1)
                                - last.logits[0, -1].float().softmax(-1)
                            )
                            .abs()
                            .max()
                        )
                    )
                assert (
                    len(
                        decoder.generate(
                            inp[0].tolist(), 9, 8, stop_on_eos=False
                        ).token_ids
                    )
                    == 9
                )
    if max(errors) > 0.005:
        raise ValueError(f"Alignment error {max(errors)}")
    return dict(max_error=max(errors), tolerance=0.005)


@torch.inference_mode()
def diagnostics(run, c, decoder, models, docs, name):
    path = run / (name + "_overlap.jsonl")
    old = rows(path, True)
    done = {(x["doc_id"], x["target"]) for x in old}
    if len(done) != len(old):
        raise ValueError("Duplicate diagnostics")
    for doc in docs:
        for t in ["D", "C"]:
            if (doc["id"], t) in done:
                continue
            place(decoder, models, t)
            history = decoder.generate(
                doc["tokens"],
                128,
                seed=seed(c["seed"], "diagnostic", doc["id"], t),
                stop_on_eos=False,
            ).token_ids
            inp = torch.tensor([doc["tokens"] + history[:-1]], device=decoder.device)
            pl = decoder.target(inp).logits[0, 127:].float().cpu()
            values = {}
            for s in ["150M", "16M"]:
                for d in ["D", "C"]:
                    place(decoder, models, t, s, d)
                    ql = decoder.draft(inp).logits[0, 127:]
                    total = 0.0
                    for i in range(0, len(ql), 16):
                        total += float(
                            torch.minimum(
                                pl[i : i + 16].to(decoder.device).softmax(-1),
                                ql[i : i + 16].float().softmax(-1),
                            ).sum()
                        )
                    values[s + "/" + d] = total / len(ql)
            append(
                path,
                dict(
                    doc_id=doc["id"],
                    domain=doc["domain"],
                    target=t,
                    history=history,
                    overlap=values,
                ),
            )
    if len(rows(path)) != 2 * len(docs):
        raise ValueError("Incomplete diagnostics")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--config", required=True)
    a = p.parse_args()
    run = Path(a.run)
    run.mkdir(parents=True, exist_ok=True)
    requested = read(a.config)

    def status(phase, **extra):
        save(
            run / "status.json",
            dict(
                phase=phase, **extra, timestamp=datetime.now(timezone.utc).isoformat()
            ),
        )

    source = {
        str(f.relative_to(ROOT)): hashlib.sha256(f.read_bytes()).hexdigest()
        for folder in [
            "specdecode",
            "experiments/multidomain",
            "experiments/datadecide",
            "experiments/draft_selection",
        ]
        for f in (ROOT / folder).glob("*.py")
    }
    if (run / "provenance.json").exists():
        prov = read(run / "provenance.json")
        if prov["source"] != source or prov["requested"] != requested:
            raise ValueError("Source/config changed")
        c = read(run / "resolved_config.json")
    else:
        c = copy.deepcopy(requested)
        from huggingface_hub import HfApi

        api = HfApi()
        for model in c["models"].values():
            model["revision"] = api.model_info(
                model["id"], revision=model.get("revision") or "main"
            ).sha
        # Resolve dataset commits as well; data adapter receives explicit revisions.
        c["data_revisions"] = {
            repo: api.dataset_info(repo).sha
            for repo in [
                "Salesforce/wikitext",
                "allenai/c4",
                "codeparrot/codeparrot-clean-valid",
            ]
        }
        prov = dict(source=source, requested=requested)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    decoder = Decoder()
    decoder.device = torch.device(c["runtime"]["device"])
    if not torch.cuda.is_available():
        raise ValueError("CUDA required")
    status("loading")
    models, decoder.tokenizer = load_models(c)
    env = environment(decoder)
    if "environment" in prov and prov["environment"] != env:
        raise ValueError("Environment changed")
    prov["environment"] = env
    if (run / "corpus.json").exists():
        corpus = read(run / "corpus.json")
    else:
        status("preparing_data")
        excluded = set()
        for file in (ROOT / "runs").rglob("corpus.json"):
            if file == run / "corpus.json":
                continue
            value = read(file)
            groups = (
                [value]
                if isinstance(value, list)
                else [x for x in value.values() if isinstance(x, list)]
            )
            for group in groups:
                for doc in group:
                    if isinstance(doc, dict) and "id" in doc:
                        excluded.add(doc["id"])
        corpus = prepare(c, decoder.tokenizer, excluded)
        save(run / "corpus.json", corpus)
    if "corpus_hash" in prov and prov["corpus_hash"] != digest(corpus):
        raise ValueError("Corpus changed")
    prov["corpus_hash"] = digest(corpus)
    save(run / "resolved_config.json", c)
    save(run / "provenance.json", prov)
    # Smoke uses pilot documents, never calibration/test, and a separate output directory.
    smoke = run / "smoke"
    smoke.mkdir(exist_ok=True)
    if not (smoke / "complete.json").exists():
        save(smoke / "validation.json", validate(decoder, models, corpus["pilot"][0]))
        sc = copy.deepcopy(c)
        sc["tokens"] = 8
        sc["repetitions"]["smoke"] = 1
        docs = [
            next(d for d in corpus["pilot"] if d["domain"] == z)
            for z in ["wiki", "web", "code"]
        ]
        phase(smoke, sc, decoder, models, docs, "smoke", status)
        save(smoke / "complete.json", dict(status="complete", conditions=102))
    print("SMOKE PASSED; starting full fixed-sample study", flush=True)
    for name in ["pilot", "calibration", "evaluation"]:
        status(name)
        records = phase(run, c, decoder, models, corpus[name], name, status)
        if name == "calibration":
            choices = select(
                compute(records, corpus[name], c["repetitions"][name], 1000)["curves"]
            )
            if (run / "selection.json").exists() and read(
                run / "selection.json"
            ) != choices:
                raise ValueError("Selection changed")
            save(run / "selection.json", choices)
            diagnostics(run, c, decoder, models, corpus[name], name)
            quality = []
            for s in ["150M", "16M"]:
                for d in ["D", "C"]:
                    place(decoder, models, "D", s, d)
                    with torch.inference_mode():
                        for doc in corpus[name]:
                            inp = torch.tensor(
                                [doc["tokens"] + doc["reference"][:-1]],
                                device=decoder.device,
                            )
                            logits = decoder.draft(inp).logits[0, 127:].float()
                            labels = torch.tensor(
                                doc["reference"], device=decoder.device
                            )
                            quality.append(
                                dict(
                                    doc_id=doc["id"],
                                    domain=doc["domain"],
                                    size=s,
                                    draft=d,
                                    nll=float(
                                        torch.nn.functional.cross_entropy(
                                            logits, labels
                                        )
                                    ),
                                )
                            )
            save(run / "quality.json", quality)
    diagnostics(run, c, decoder, models, corpus["evaluation"], "evaluation")
    report(
        run, c, corpus, rows(run / "evaluation.jsonl"), rows(run / "calibration.jsonl")
    )
    status("complete", status="complete")
    return 0


if __name__ == "__main__":
    sys.exit(main())
