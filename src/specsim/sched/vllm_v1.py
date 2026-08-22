"""A replica of vLLM V1's single token-budget scheduling loop.

Read against ``vllm/v1/core/sched/scheduler.py`` at the pinned v0.27.1. That file is
~143 KB and this is not a line-by-line reimplementation of it -- see DECISIONS.md D-008
for exactly what is and is not claimed. What is replicated is the loop that determines
*batch composition*, because the batch descriptor is the cost model's input and a
scheduler that composes batches differently from the real engine produces latency errors
that no amount of kernel-level accuracy can recover.

Behaviours modelled:

* **One token budget per step.** V1 does not separate prefill from decode phases; it
  allocates a single ``max_num_batched_tokens`` budget across both, which is what allows
  chunked prefill to ride along with decodes in the same step.
* **Chunked prefill.** A long prompt is split across steps rather than blocking the batch.
* **Continuous batching.** New requests are admitted whenever KV blocks and
  ``max_num_seqs`` allow, not at fixed batch boundaries.
* **Prefix caching.** Block-aligned prefix hits skip their prefill compute entirely.
* **Preemption.** When KV blocks run out the newest sequences are evicted and recomputed
  on resume. Preemptions are counted and surfaced, because they are what explains
  latency cliffs that otherwise look inexplicable.
* **Speculative verification steps.** Decoding sequences contribute ``k+1`` tokens each.

Decode is prioritised over admitting new prefills, matching V1's behaviour: starving
in-flight decodes to start new prompts would trade a good TPOT for a marginally better
TTFT, and vLLM does not do that.
"""

from __future__ import annotations

from dataclasses import dataclass

from specsim.constants import VLLM_BLOCK_SIZE_TOKENS
from specsim.sched.batch import BatchDescriptor, RequestState
from specsim.types import DeployConfig


@dataclass
class SchedulerStats:
    steps: int = 0
    preemptions: int = 0
    prefill_chunks: int = 0
    verify_steps: int = 0
    cached_prefill_tokens: int = 0
    """Prompt tokens skipped thanks to prefix cache hits."""


class VllmV1Scheduler:
    """Batch-composition replica. Holds queue state; performs no timing itself."""

    def __init__(
        self,
        cfg: DeployConfig,
        *,
        total_kv_blocks: int,
        prefix_cache_hit_rate: float = 0.0,
    ) -> None:
        if not 0.0 <= prefix_cache_hit_rate <= 1.0:
            raise ValueError(f"hit rate must be in [0, 1], got {prefix_cache_hit_rate}")
        self.cfg = cfg
        self.total_kv_blocks = total_kv_blocks
        self.prefix_cache_hit_rate = prefix_cache_hit_rate
        self.waiting: list[RequestState] = []
        self.running: list[RequestState] = []
        self.finished: list[RequestState] = []
        self.stats = SchedulerStats()

    # -- KV accounting ------------------------------------------------------------

    def blocks_for(self, tokens: int) -> int:
        return -(-tokens // VLLM_BLOCK_SIZE_TOKENS)

    @property
    def used_blocks(self) -> int:
        return sum(self.blocks_for(r.kv_len) for r in self.running)

    @property
    def free_blocks(self) -> int:
        return self.total_kv_blocks - self.used_blocks

    # -- admission ----------------------------------------------------------------

    def add_request(self, request: RequestState) -> None:
        if self.prefix_cache_hit_rate > 0 and self.cfg.enable_prefix_caching:
            # Prefix hits are block-aligned: a partial block still has to be recomputed,
            # so rounding down rather than taking a raw fraction matters for short prompts.
            hit_blocks = int(
                self.blocks_for(request.prompt_tokens) * self.prefix_cache_hit_rate
            )
            cached = min(
                hit_blocks * VLLM_BLOCK_SIZE_TOKENS,
                max(request.prompt_tokens - 1, 0),
            )
            request.cached_prefix_tokens = cached
            self.stats.cached_prefill_tokens += cached
        self.waiting.append(request)

    def _try_admit(self) -> None:
        """Admit waiting requests while both seats and KV blocks allow."""
        while self.waiting and len(self.running) < self.cfg.max_num_seqs:
            candidate = self.waiting[0]
            needed = self.blocks_for(max(candidate.prompt_tokens, 1))
            if needed > self.free_blocks:
                break
            self.running.append(self.waiting.pop(0))

    def _preempt_if_needed(self) -> None:
        """Evict newest-first when KV blocks are exhausted.

        Evicted work is not lost but must be recomputed on resume, which is why a
        preemption shows up as a latency cliff rather than a gentle slowdown.
        """
        while self.free_blocks < 0 and len(self.running) > 1:
            victim = self.running.pop()
            victim.preemptions += 1
            victim.prefilled_tokens = 0
            victim.cached_prefix_tokens = 0
            self.stats.preemptions += 1
            self.waiting.insert(0, victim)

    # -- the loop -----------------------------------------------------------------

    def step(self) -> BatchDescriptor:
        """Compose the next step's batch under a single token budget."""
        self._try_admit()
        self._preempt_if_needed()

        budget = self.cfg.max_num_batched_tokens
        spec_tokens = self.cfg.tokens_per_seq_per_step

        # Decodes first: each running, already-prefilled sequence contributes k+1 tokens.
        decodes: list[int] = []
        for request in self.running:
            if request.is_prefilling:
                continue
            if budget < spec_tokens:
                break
            decodes.append(request.kv_len)
            budget -= spec_tokens

        # Then chunked prefill fills whatever budget remains.
        chunks: list[tuple[int, int]] = []
        for request in self.running:
            if not request.is_prefilling or budget <= 0:
                continue
            chunk = min(request.prefill_remaining, budget)
            chunks.append((chunk, request.kv_len))
            budget -= chunk
            self.stats.prefill_chunks += 1

        self.stats.steps += 1
        if spec_tokens > 1 and decodes:
            self.stats.verify_steps += 1

        return BatchDescriptor(
            decode_seqs=tuple(decodes),
            prefill_chunks=tuple(chunks),
            num_spec_tokens_per_seq=spec_tokens if decodes else 1,
        )

    def commit(
        self, batch: BatchDescriptor, *, now_s: float, tokens_emitted: float
    ) -> None:
        """Advance request state after a step of duration ending at ``now_s``.

        ``tokens_emitted`` is the expected tokens per decoding sequence this step -- 1 for
        ordinary decode, ``E[tokens](k)`` on a verification step. It is fractional on
        purpose: over many rounds a sequence advances at the expected rate, and modelling
        each round's integer outcome would add variance without changing the mean, at the
        cost of making results irreproducible.
        """
        prefilling = [r for r in self.running if r.is_prefilling]
        for (chunk, _), request in zip(batch.prefill_chunks, prefilling, strict=False):
            request.prefilled_tokens += chunk
            if not request.is_prefilling and request.first_token_s is None:
                request.first_token_s = now_s
                request.generated_tokens = 1
                request.token_times_s.append(now_s)

        if batch.decode_seqs:
            decoding = [r for r in self.running if not r.is_prefilling]
            for request in decoding[: len(batch.decode_seqs)]:
                if request.first_token_s is None:
                    request.first_token_s = now_s
                request.generated_tokens += tokens_emitted
                request.token_times_s.append(now_s)

        still_running: list[RequestState] = []
        for request in self.running:
            if request.is_done:
                request.finish_s = now_s
                self.finished.append(request)
            else:
                still_running.append(request)
        self.running = still_running

    @property
    def has_work(self) -> bool:
        return bool(self.waiting or self.running)
