"""Cached AR and Algorithm 1. Each cache covers a prefix of the token buffer.

After rollback the uncached suffix (possibly multiple tokens for the draft) is
consumed next time. Target rows i predict proposal i; the final row is the bonus.
"""

from dataclasses import dataclass, asdict, field
import time
import torch
from specdecode.sampling import probabilities, residual, sample
from specdecode.cache import cache_length, crop


@dataclass
class Result:
    token_ids: list[int]
    seconds: float
    target_calls: int
    draft_calls: int = 0
    proposed: int = 0
    verified: int = 0
    accepted: int = 0
    rejected_blocks: int = 0
    eos: bool = False
    acceptance_histogram: dict = field(default_factory=dict)

    def record(self):
        r = asdict(self)
        n = len(self.token_ids)
        r.update(
            new_tokens=n,
            tokens_per_second=n / self.seconds,
            tokens_per_target_call=n / self.target_calls if self.target_calls else 0,
            acceptance=self.accepted / self.verified if self.verified else None,
        )
        return r


class Decoder:
    def sync(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    @torch.inference_mode()
    def generate(
        self,
        prompt,
        max_new_tokens=64,
        gamma=None,
        temperature=1.0,
        seed=42,
        stop_on_eos=True,
        draft_temperature=1.0,
    ):
        """gamma=None: cached AR baseline; gamma>=1: speculative decoding.

        Timing includes prefill, GPU work, sampling and cache rollback; excludes
        tokenization, loading and text decoding. Batch size is always one.
        """
        if max_new_tokens < 0 or (
            gamma is not None and (not isinstance(gamma, int) or gamma < 1)
        ):
            raise ValueError("Invalid token budget or gamma")
        probabilities(torch.zeros(1), draft_temperature)
        probabilities(torch.zeros(1), temperature)  # validate before model execution
        ids = self.tokenizer.encode(prompt) if isinstance(prompt, str) else list(prompt)
        ids = ids or [self.tokenizer.eos_token_id]
        initial = len(ids)
        if initial + max_new_tokens > min(
            self.target.config.max_position_embeddings,
            self.draft.config.max_position_embeddings,
        ):
            raise ValueError("Prompt plus output exceeds context window")
        generator = torch.Generator(device=self.device).manual_seed(seed)
        target_cache = draft_cache = None
        calls = dcalls = proposed = verified = accepted = rejected = 0
        eos = False
        histogram = {}
        self.sync()
        start = time.perf_counter()
        while len(ids) - initial < max_new_tokens:
            accepted_before = accepted
            remaining = max_new_tokens - (len(ids) - initial)
            # Reserve one slot for the correction/bonus, including final blocks.
            m = min(gamma or 0, remaining - 1)
            work, qs, guesses = ids.copy(), [], []
            for _ in range(m):
                out = self.draft(
                    torch.tensor(
                        [work[cache_length(draft_cache) :]], device=self.device
                    ),
                    past_key_values=draft_cache,
                    use_cache=True,
                )
                draft_cache = out.past_key_values
                q = probabilities(out.logits[0, -1], draft_temperature)
                x = sample(q, generator)
                qs.append(q)
                guesses.append(x)
                work.append(x)
                dcalls += 1
            proposed += m
            out = self.target(
                torch.tensor([work[cache_length(target_cache) :]], device=self.device),
                past_key_values=target_cache,
                use_cache=True,
            )
            calls += 1
            target_cache = out.past_key_values
            ps = probabilities(out.logits[0, -(m + 1) :], temperature)
            committed = []
            for i, x in enumerate(guesses):
                verified += 1
                ratio = torch.minimum(
                    torch.ones((), device=self.device), ps[i, x] / qs[i][x]
                )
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
                committed = committed[
                    : committed.index(self.tokenizer.eos_token_id) + 1
                ]
                eos = True
            ids.extend(committed)
            key = f"{m}:{accepted - accepted_before}"
            histogram[key] = histogram.get(key, 0) + 1
            # Keep only committed context. Feed any missing suffix next iteration.
            target_cache = crop(target_cache, len(ids) - 1)
            draft_cache = crop(draft_cache, len(ids) - 1)
            if eos:
                break
        self.sync()
        elapsed = time.perf_counter() - start
        tokens = ids[initial:]
        return Result(
            tokens,
            elapsed,
            calls,
            dcalls,
            proposed,
            verified,
            accepted,
            rejected,
            eos,
            histogram,
        )
