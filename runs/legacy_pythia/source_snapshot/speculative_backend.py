"""Algorithm 1, Leviathan et al. (2023), for compatible causal LMs.

Environment: torch, transformers==4.44.2, huggingface-hub<1, matplotlib,
numpy, scipy, pyarrow. No training or remote model code is used.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import platform
import time

import torch
from huggingface_hub import HfApi, snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer

TARGET = 'EleutherAI/pythia-410m'
DRAFT = 'EleutherAI/pythia-70m'
ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / 'models'
PROMPTS = (
    'The history of artificial intelligence began',
    'In a small village near the mountains,',
    'A computer program is a sequence of instructions that',
)


def download_models(directory=MODEL_DIR):
    """Download only inference assets; pin both repos to immutable commits."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    manifest_file = directory / 'manifest.json'
    manifest = json.loads(manifest_file.read_text()) if manifest_file.exists() else {}
    for repo in (TARGET, DRAFT):
        revision = manifest.get(repo) or HfApi().model_info(repo).sha
        snapshot_download(repo, revision=revision,
                          local_dir=directory / repo.split('/')[-1],
                          allow_patterns=['config.json', 'model.safetensors',
                                          'tokenizer*',
                                          'special_tokens_map.json', 'added_tokens.json'])
        manifest[repo] = revision
        manifest_file.write_text(json.dumps(manifest, indent=2) + '\n')
    return manifest


def probabilities(logits, temperature=1.0):
    if temperature < 0 or not torch.isfinite(torch.tensor(temperature)):
        raise ValueError('temperature must be finite and >= 0')
    logits = logits.float()
    if temperature == 0:
        return torch.zeros_like(logits).scatter_(-1, logits.argmax(-1, keepdim=True), 1)
    return (logits / temperature).softmax(-1)


def residual(p, q):
    r = (p - q).clamp_min(0)
    mass = r.sum()
    if not torch.isfinite(mass) or mass <= 0:
        raise ArithmeticError('Rejected proposal has no residual probability mass')
    return r / mass


def sample(p, generator):
    return int(torch.multinomial(p, 1, generator=generator).item())


def cache_length(cache):
    return 0 if cache is None else cache[0][0].shape[-2]


def crop(cache, length):
    if cache is None:
        return None
    return tuple(tuple(t[..., :length, :].contiguous() for t in layer) for layer in cache)


@dataclass
class Result:
    token_ids: list[int]
    text: str
    seconds: float
    target_calls: int
    draft_calls: int = 0
    proposed: int = 0
    verified: int = 0
    accepted: int = 0
    rejected_blocks: int = 0
    eos: bool = False

    def record(self):
        r = asdict(self)
        n = len(self.token_ids)
        r.update(new_tokens=n, tokens_per_second=n / self.seconds,
                 tokens_per_target_call=n / self.target_calls if self.target_calls else 0,
                 acceptance=self.accepted / self.verified if self.verified else None)
        return r


class Decoder:
    def __init__(self, directory=MODEL_DIR, device=None, dtype=torch.float32):
        self.directory = Path(directory)
        self.device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
        # FP16 block vs sequential rounding can change greedy argmax near ties.
        # Both models fit in 6 GB in FP32; allow explicit FP16 for timing studies.
        if dtype not in (torch.float32, torch.float16):
            raise ValueError('Supported dtypes: torch.float32 and torch.float16')
        self.tokenizer = AutoTokenizer.from_pretrained(Path(directory) / 'pythia-410m', local_files_only=True)
        draft_tokenizer = AutoTokenizer.from_pretrained(Path(directory) / 'pythia-70m', local_files_only=True)
        if (self.tokenizer.get_vocab() != draft_tokenizer.get_vocab()
                or self.tokenizer.backend_tokenizer.to_str() != draft_tokenizer.backend_tokenizer.to_str()):
            raise ValueError('Models must use identical tokenization')
        def load(name):
            return AutoModelForCausalLM.from_pretrained(
                Path(directory) / name, local_files_only=True, torch_dtype=dtype,
                attn_implementation='eager').eval().to(self.device)
        self.target, self.draft = load('pythia-410m'), load('pythia-70m')
        if self.target.config.vocab_size != self.draft.config.vocab_size:
            raise ValueError('Different output vocabularies')

    def sync(self):
        if self.device.type == 'cuda':
            torch.cuda.synchronize(self.device)

    def metadata(self):
        import transformers
        return dict(target=TARGET, draft=DRAFT, device=str(self.device),
                    gpu=torch.cuda.get_device_name(self.device) if self.device.type == 'cuda' else None,
                    python=platform.python_version(), torch=torch.__version__,
                    transformers=transformers.__version__, dtype=str(next(self.target.parameters()).dtype),
                    revisions=json.loads((self.directory / 'manifest.json').read_text())
                    if (self.directory / 'manifest.json').exists() else None)

    @torch.inference_mode()
    def generate(self, prompt, max_new_tokens=64, gamma=None, temperature=1.0,
                 seed=42, stop_on_eos=True):
        """gamma=None: cached AR baseline; gamma>=1: speculative decoding.

        Timing includes prefill, GPU work, sampling and cache rollback; excludes
        tokenization, loading and text decoding. Batch size is always one.
        """
        if max_new_tokens < 0 or (gamma is not None and (not isinstance(gamma, int) or gamma < 1)):
            raise ValueError('Invalid token budget or gamma')
        probabilities(torch.zeros(1), temperature)  # validate before model execution
        ids = (self.tokenizer.encode(prompt) if isinstance(prompt, str) else list(prompt))
        ids = ids or [self.tokenizer.eos_token_id]
        initial = len(ids)
        if initial + max_new_tokens > min(self.target.config.max_position_embeddings,
                                          self.draft.config.max_position_embeddings):
            raise ValueError('Prompt plus output exceeds context window')
        generator = torch.Generator(device=self.device).manual_seed(seed)
        target_cache = draft_cache = None
        calls = dcalls = proposed = verified = accepted = rejected = 0
        eos = False
        self.sync()
        start = time.perf_counter()
        while len(ids) - initial < max_new_tokens:
            remaining = max_new_tokens - (len(ids) - initial)
            # Reserve one slot for the correction/bonus, including final blocks.
            m = min(gamma or 0, remaining - 1)
            work, qs, guesses = ids.copy(), [], []
            for _ in range(m):
                out = self.draft(torch.tensor([work[cache_length(draft_cache):]], device=self.device),
                                 past_key_values=draft_cache, use_cache=True)
                draft_cache = out.past_key_values
                q = probabilities(out.logits[0, -1], temperature)
                x = sample(q, generator)
                qs.append(q)
                guesses.append(x)
                work.append(x)
                dcalls += 1
            proposed += m
            out = self.target(torch.tensor([work[cache_length(target_cache):]], device=self.device),
                              past_key_values=target_cache, use_cache=True)
            calls += 1
            target_cache = out.past_key_values
            ps = probabilities(out.logits[0, -(m + 1):], temperature)
            committed = []
            for i, x in enumerate(guesses):
                verified += 1
                ratio = torch.minimum(torch.ones((), device=self.device), ps[i, x] / qs[i][x])
                if torch.rand((), device=self.device, generator=generator) < ratio:
                    committed.append(x)
                    accepted += 1
                    if stop_on_eos and x == self.tokenizer.eos_token_id:
                        break
                else:
                    committed.append(sample(residual(ps[i], qs[i]), generator))
                    rejected += 1
                    break
            else:
                committed.append(sample(ps[-1], generator))
            if stop_on_eos and self.tokenizer.eos_token_id in committed:
                committed = committed[:committed.index(self.tokenizer.eos_token_id) + 1]
                eos = True
            ids.extend(committed)
            # Keep only committed context. Feed any missing suffix next iteration.
            target_cache = crop(target_cache, len(ids) - 1)
            draft_cache = crop(draft_cache, len(ids) - 1)
            if eos:
                break
        self.sync()
        elapsed = time.perf_counter() - start
        tokens = ids[initial:]
        return Result(tokens, self.tokenizer.decode(tokens, skip_special_tokens=True),
                      elapsed, calls, dcalls, proposed, verified, accepted, rejected, eos)

    @torch.inference_mode()
    def validate(self):
        """Block alignment and greedy equality with actual pretrained weights."""
        ids = self.tokenizer.encode(PROMPTS[0], return_tensors='pt').to(self.device)
        block = self.target(ids).logits[0].float()
        errors = []
        for i in range(max(0, ids.shape[1] - 4), ids.shape[1]):
            seq = self.target(ids[:, :i + 1]).logits[0, -1].float()
            errors.append(float((seq.softmax(-1) - block[i].softmax(-1)).abs().max()))
        tolerance = 0.005 if next(self.target.parameters()).dtype == torch.float16 else 5e-5
        assert max(errors) < tolerance, errors
        for prompt in PROMPTS:
            for budget in (1, 2, 17):
                ar = self.generate(prompt, budget, temperature=0)
                encoded = self.tokenizer(prompt, return_tensors='pt').to(self.device)
                reference = self.target.generate(**encoded, max_new_tokens=budget,
                                                 do_sample=False, pad_token_id=self.tokenizer.eos_token_id)
                assert ar.token_ids == reference[0, encoded.input_ids.shape[1]:].tolist()
                for gamma in (1, 4, 8):
                    sd = self.generate(prompt, budget, gamma, temperature=0)
                    assert ar.token_ids == sd.token_ids, (
                        f'Greedy mismatch: {prompt!r}, budget={budget}, gamma={gamma}, '
                        f'dtype={next(self.target.parameters()).dtype}. '
                        'Use Decoder(dtype=torch.float32) to reduce rounding differences.',
                        ar.token_ids, sd.token_ids)
        return dict(max_probability_error=max(errors), greedy_equality=True)


def validate_sampling(draws=30000):
    """Exact finite probability accounting plus Monte Carlo rejection sampling."""
    gen = torch.Generator().manual_seed(123)
    fixtures = [([.5, .3, .2], [.6, .1, .3]), ([1., 0., 0.], [0., 1., 0.]),
                ([.5, .5, 0.], [.5, .5, 0.]), ([.2, .3, .5], [0., .6, .4])]
    errors = []
    for pv, qv in fixtures:
        p, q = torch.tensor(pv, dtype=torch.float64), torch.tensor(qv, dtype=torch.float64)
        overlap = torch.minimum(p, q)
        mass = (p - overlap).sum()
        exact = overlap + (mass * residual(p, q) if mass > 0 else 0)
        torch.testing.assert_close(exact, p)
        x = torch.multinomial(q, draws, replacement=True, generator=gen)
        keep = torch.rand(draws, generator=gen) < (p[x] / q[x]).clamp(max=1)
        n = int((~keep).sum())
        if n:
            x[~keep] = torch.multinomial(residual(p, q), n, replacement=True, generator=gen)
        error = float((torch.bincount(x, minlength=3) / draws - p).abs().max())
        assert error < .02, error
        errors.append(error)
    return dict(exact_fixtures=len(fixtures), max_empirical_error=max(errors), draws=draws)


def benchmark(decoder, prompts=PROMPTS, gammas=(1, 2, 4, 8), repetitions=3,
              max_new_tokens=64, temperature=1.0, output=ROOT / 'results.json'):
    """Paired runs, warmup, rotated execution order; fixed token budget (ignore EOS)."""
    for gamma in (None, *gammas):
        decoder.generate(prompts[0], 8, gamma, temperature, stop_on_eos=False)
    rows = []
    for rep in range(repetitions):
        for pi, prompt in enumerate(prompts):
            methods = [None, *gammas]
            shift = (rep + pi) % len(methods)
            for gamma in methods[shift:] + methods[:shift]:
                result = decoder.generate(prompt, max_new_tokens, gamma, temperature,
                                          seed=1000 + rep * len(prompts) + pi, stop_on_eos=False)
                rows.append(dict(prompt_id=pi, prompt=prompt, repetition=rep, gamma=gamma,
                                 **result.record()))
    payload = dict(metadata=decoder.metadata(), config=dict(gammas=list(gammas), repetitions=repetitions,
                   max_new_tokens=max_new_tokens, temperature=temperature, stop_on_eos=False), rows=rows)
    Path(output).write_text(json.dumps(payload, indent=2) + '\n')
    return payload


def plot_results(payload):
    """Two figures, paired speedup and committed tokens per target invocation."""
    import matplotlib.pyplot as plt
    import numpy as np
    rows = payload['rows']
    baselines = {(r['prompt_id'], r['repetition']): r['seconds'] for r in rows if r['gamma'] is None}
    gammas = payload['config']['gammas']
    figures = []
    for metric, ylabel in [('speedup', 'Aceleración respecto a AR'),
                            ('tokens_per_target_call', 'Tokens / llamada al objetivo')]:
        means, deviations = [], []
        for g in gammas:
            vals = [baselines[r['prompt_id'], r['repetition']] / r['seconds']
                    if metric == 'speedup' else r[metric] for r in rows if r['gamma'] == g]
            means.append(np.mean(vals))
            deviations.append(np.std(vals))
        fig, ax = plt.subplots(figsize=(6, 3.5))
        ax.errorbar(gammas, means, yerr=deviations, marker='o', capsize=4)
        ax.axhline(1, color='gray', linestyle='--')
        ax.set(xlabel='γ (tokens propuestos)', ylabel=ylabel, xticks=gammas,
               title='Media ± desviación entre prompts y repeticiones')
        fig.tight_layout()
        figures.append(fig)
    return figures


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['download', 'validate', 'benchmark'])
    parser.add_argument('--tokens', type=int, default=64)
    parser.add_argument('--repetitions', type=int, default=3)
    args = parser.parse_args()
    if args.action == 'download':
        print(json.dumps(download_models(), indent=2))
    elif args.action == 'validate':
        print(validate_sampling())
        print(Decoder().validate())
    else:
        print(benchmark(Decoder(), max_new_tokens=args.tokens,
                        repetitions=args.repetitions)['config'])
