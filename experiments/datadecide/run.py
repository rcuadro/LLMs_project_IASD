"""Resumable Dolma/C4 study; no changes to the previous experiment's engine."""

import argparse
import copy
import hashlib
import json
from pathlib import Path
import random
import sys
import time
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import torch
from specdecode.config import digest, seed
from specdecode.storage import save, read, rows, append
from specdecode.decoding import Decoder
from specdecode.sampling import probabilities, validate_sampling
from specdecode.measurement import measure
from specdecode.models import environment
from experiments.datadecide.adapter import load_models
from experiments.datadecide.analysis import analyze


def tasks(c, corpus, phase):
    result = []
    for rep in range(c["experiment"][phase + "_repetitions"]):
        articles = list(corpus[phase])
        random.Random(
            seed(c["experiment"]["master_seed"], phase, rep, "order")
        ).shuffle(articles)
        for article in articles:
            cells = [(t, d) for t in ["D", "C"] for d in [None, "D", "C"]]
            random.Random(
                seed(c["experiment"]["master_seed"], phase, rep, article["id"])
            ).shuffle(cells)
            for t, d in cells:
                x = dict(
                    phase=phase,
                    doc_id=article["id"],
                    repetition=rep,
                    target=t,
                    draft=d,
                    config_digest=digest(c),
                )
                x["id"] = digest(x)
                result.append(x)
    return result


def complete(records, schedule, c, required=False):
    expected = {x["id"]: x for x in schedule}
    seen = set()
    for r in records:
        if (
            r["id"] in seen
            or r["id"] not in expected
            or any(r[k] != v for k, v in expected[r["id"]].items())
        ):
            raise ValueError("Duplicate/foreign measurement")
        if (
            r["new_tokens"] != c["decoding"]["new_tokens"]
            or len(r["token_ids"]) != r["new_tokens"]
            or not 0 < r["seconds"] < float("inf")
        ):
            raise ValueError("Invalid measurement")
        seen.add(r["id"])
    if required and seen != set(expected):
        raise ValueError("Incomplete scheduled phase")
    return seen


@torch.inference_mode()
def diagnostics(decoder, models, c, corpus, run):
    path = run / "overlap.jsonl"
    existing = rows(path, True)
    keys = {(r["phase"], r["doc_id"], r["target"]) for r in existing}
    if len(keys) != len(existing):
        raise ValueError("Duplicate diagnostic")
    for phase in ["calibration", "evaluation"]:
        for article in corpus[phase]:
            prompt = article["tokens"]
            for t in ["D", "C"]:
                if (phase, article["id"], t) in keys:
                    continue
                place(decoder, models, t, None)
                history = decoder.generate(
                    prompt,
                    c["decoding"]["new_tokens"],
                    seed=seed(
                        c["experiment"]["master_seed"],
                        "history",
                        phase,
                        article["id"],
                        t,
                    ),
                    stop_on_eos=False,
                ).token_ids
                # Cache only the small matrix of target logits on CPU. No timed work.
                ids = prompt + history
                ids = ids[:-1]
                inp = torch.tensor([ids], device=decoder.device)
                logits = decoder.target(inp).logits[0, len(prompt) - 1 :].float().cpu()
                values = {}
                for d in ["D", "C"]:
                    place(decoder, models, t, d)
                    q = decoder.draft(inp).logits[0, len(prompt) - 1 :]
                    total = 0.0
                    for i in range(0, len(q), 16):
                        p = probabilities(logits[i : i + 16].to(decoder.device))
                        qp = probabilities(q[i : i + 16])
                        total += float(torch.minimum(p, qp).sum())
                    values[d] = total / len(q)
                append(
                    path,
                    dict(
                        phase=phase,
                        doc_id=article["id"],
                        target=t,
                        history=history,
                        overlap=values,
                    ),
                )


def place(decoder, models, target, draft):
    active = {"target_" + target}
    if draft:
        active.add("draft_" + draft)
    for name, model in models.items():
        if name not in active:
            model.to("cpu")
    if decoder.device.type == "cuda":
        torch.cuda.empty_cache()
    for name in active:
        models[name].to(decoder.device)
    decoder.target = models["target_" + target]
    decoder.draft = models["draft_" + draft] if draft else decoder.target
    decoder.sync()


@torch.inference_mode()
def validate_models(decoder, models, c, corpus):
    errors = []
    for t in ["D", "C"]:
        for d in ["D", "C"]:
            place(decoder, models, t, d)
            ids = torch.tensor(
                [corpus["pilot"][0]["tokens"][:8]], device=decoder.device
            )
            for model in [decoder.target, decoder.draft]:
                block = model(ids, use_cache=True)
                for j in range(ids.shape[1]):
                    one = model(ids[:, : j + 1]).logits[0, -1]
                    errors.append(
                        float(
                            (probabilities(one) - probabilities(block.logits[0, j]))
                            .abs()
                            .max()
                        )
                    )
                cached = model(
                    ids[:, -1:],
                    past_key_values=model(ids[:, :-1], use_cache=True).past_key_values,
                    use_cache=True,
                )
                errors.append(
                    float(
                        (
                            probabilities(cached.logits[0, -1])
                            - probabilities(block.logits[0, -1])
                        )
                        .abs()
                        .max()
                    )
                )
            for n in [1, 2, 9]:
                result = decoder.generate(ids[0].tolist(), n, 2, stop_on_eos=False)
                if len(result.token_ids) != n:
                    raise ValueError("Output budget failure")
    tolerance = 0.005 if c["runtime"]["dtype"] == "float16" else 5e-5
    if max(errors) > tolerance:
        raise ValueError(f"OLMo alignment error {max(errors)}")
    return dict(
        max_error=max(errors), tolerance=tolerance, sampling=validate_sampling()
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    parser.add_argument("--config", required=True)
    a = parser.parse_args()
    run = Path(a.run)
    run.mkdir(parents=True, exist_ok=True)
    if (run / "summary.json").exists() and read(run / "summary.json").get(
        "status"
    ) == "complete":
        raise ValueError(
            "Completed study; use common launcher --force for a new directory"
        )
    requested = read(a.config)
    source = {
        str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
        for folder in ["specdecode", "experiments/datadecide"]
        for p in (ROOT / folder).glob("*.py")
    }
    if (run / "resolved_config.json").exists():
        c = read(run / "resolved_config.json")
        prov = read(run / "provenance.json")
        if prov["requested"] != requested or prov["source"] != source:
            raise ValueError(
                "Configuration/source changed; use --force for a new attempt"
            )
    else:
        from huggingface_hub import HfApi

        api = HfApi()
        c = copy.deepcopy(requested)
        for m in c["models"].values():
            m["revision"] = api.model_info(
                m["id"], revision=m.get("revision") or "main"
            ).sha
        c["data"]["revision"] = api.dataset_info(
            c["data"]["id"], revision=c["data"].get("revision") or "main"
        ).sha
        prov = dict(requested=requested, source=source)
    if (
        c["runtime"]["dtype"] not in ["float16", "float32"]
        or c["decoding"]["gammas"] != [2]
        or c["decoding"]["draft_temperatures"] != [1.0]
        or c["decoding"]["target_temperature"] != 1.0
    ):
        raise ValueError("Corpus cross fixes gamma=2 and temperatures=1")
    if c["runtime"]["device"] == "cpu" and c["runtime"]["dtype"] != "float32":
        raise ValueError("Use FP32 on CPU")
    torch.set_num_threads(c["runtime"]["cpu_threads"])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    decoder = Decoder()
    decoder.device = torch.device(c["runtime"]["device"])
    if decoder.device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable")
    models, decoder.tokenizer = load_models(c)
    env = environment(decoder)
    if "environment" in prov and prov["environment"] != env:
        raise ValueError("Environment changed")
    prov["environment"] = env
    from importlib.metadata import version

    dependencies = {
        name: version(name)
        for name in ["ai2-olmo", "numpy", "datasets", "huggingface-hub"]
    }
    if "dependencies" in prov and prov["dependencies"] != dependencies:
        raise ValueError("Dependencies changed")
    prov["dependencies"] = dependencies
    prov["parameters"] = {
        name: sum(p.numel() for p in m.model.parameters()) for name, m in models.items()
    }
    if (run / "corpus.json").exists():
        corpus = read(run / "corpus.json")
    else:
        from specdecode.data import prepare

        # Keep reference continuation tokens for independent quality diagnostics.
        cc = copy.deepcopy(c)
        cc["decoding"]["prompt_tokens"] *= 2
        corpus = prepare(cc, decoder.tokenizer)
        for phase in ["pilot", "calibration", "evaluation"]:
            for x in corpus[phase]:
                x["reference"] = x["tokens"][c["decoding"]["prompt_tokens"] :]
                x["tokens"] = x["tokens"][: c["decoding"]["prompt_tokens"]]
        save(run / "corpus.json", corpus)
    if "corpus_digest" in prov and prov["corpus_digest"] != digest(corpus):
        raise ValueError("Corpus modified")
    prov["corpus_digest"] = digest(corpus)
    save(run / "resolved_config.json", c)
    save(run / "provenance.json", prov)
    schedule = {p: tasks(c, corpus, p) for p in ["pilot", "calibration", "evaluation"]}
    if (run / "schedule.json").exists() and read(run / "schedule.json") != schedule:
        raise ValueError("Schedule changed")
    save(run / "schedule.json", schedule)
    save(run / "validation.json", validate_models(decoder, models, c, corpus))
    for phase in schedule:
        start = time.perf_counter()
        path = run / (phase + ".jsonl")
        existing = rows(path, True)
        done = complete(existing, schedule[phase], c)
        articles = {x["id"]: x for x in corpus[phase]}
        for task in schedule[phase]:
            if task["id"] in done:
                continue
            place(decoder, models, task["target"], task["draft"])
            prompt = articles[task["doc_id"]]["tokens"]
            gamma = 2 if task["draft"] else None
            decoder.generate(prompt, 8, gamma, stop_on_eos=False)
            generation_seed = seed(
                c["experiment"]["master_seed"],
                phase,
                task["doc_id"],
                task["repetition"],
                task["target"],
            )
            result = measure(
                decoder, prompt, c, dict(gamma=gamma, tau=1.0), generation_seed
            )
            row = dict(
                **task,
                **result,
                seed=generation_seed,
                timestamp=datetime.now(timezone.utc).isoformat(),
            )
            append(path, row)
            done.add(task["id"])
            print(f"{phase} {len(done)}/{len(schedule[phase])}", flush=True)
        complete(rows(path), schedule[phase], c, True)
        save(
            run / "status.json",
            dict(phase=phase, status="complete", completed=len(done)),
        )
        if phase == "pilot":
            save(
                run / "pilot_estimate.json",
                dict(
                    wall_seconds=time.perf_counter() - start,
                    remaining_estimate_seconds=(time.perf_counter() - start)
                    / len(schedule[phase])
                    * (len(schedule["calibration"]) + len(schedule["evaluation"])),
                    note="Includes transfers/warmup; excludes diagnostics",
                ),
            )
    # Separate instrumented trace; never contributes benchmark observations.
    if not (run / "profile.json").exists():
        place(decoder, models, "D", "D")
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU]
            + (
                [torch.profiler.ProfilerActivity.CUDA]
                if decoder.device.type == "cuda"
                else []
            )
        ) as prof:
            decoder.generate(corpus["pilot"][0]["tokens"], 8, 2, stop_on_eos=False)
        prof.export_chrome_trace(str(run / "profile.json"))
    diagnostics(decoder, models, c, corpus, run)
    quality = []
    with torch.inference_mode():
        for d in ["D", "C"]:
            place(decoder, models, "D", d)
            for x in corpus["calibration"]:
                ids = x["tokens"] + x["reference"]
                inp = torch.tensor([ids[:-1]], device=decoder.device)
                logits = decoder.draft(inp).logits[0, len(x["tokens"]) - 1 :].float()
                labels = torch.tensor(x["reference"], device=decoder.device)
                quality.append(
                    dict(
                        draft=d,
                        doc_id=x["id"],
                        nll=float(torch.nn.functional.cross_entropy(logits, labels)),
                    )
                )
    save(run / "quality.json", quality)
    expected = {
        (phase, x["id"], t)
        for phase in ["calibration", "evaluation"]
        for x in corpus[phase]
        for t in ["D", "C"]
    }
    observed = [
        (r["phase"], r["doc_id"], r["target"]) for r in rows(run / "overlap.jsonl")
    ]
    if len(observed) != len(expected) or set(observed) != expected:
        raise ValueError("Incomplete overlap diagnostics")
    analyze(run, c, corpus, rows(run / "evaluation.jsonl"), rows(run / "overlap.jsonl"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
