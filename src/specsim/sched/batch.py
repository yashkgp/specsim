"""What one engine step schedules -- the interface between scheduler and cost model."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class BatchDescriptor:
    """One scheduled step, in exactly the terms the cost model consumes.

    This is deliberately the *only* thing the scheduler hands to the cost model. If the
    scheduler composes a batch differently from real vLLM, the error shows up here and
    propagates directly into latency -- which is why the scheduler is replicated rather
    than approximated (DECISIONS.md D-008).
    """

    decode_seqs: tuple[int, ...] = ()
    """KV length of each decoding sequence."""
    prefill_chunks: tuple[tuple[int, int], ...] = ()
    """``(chunk_tokens, kv_len_before_chunk)`` per prefilling sequence."""
    num_spec_tokens_per_seq: int = 1
    """``k+1`` on a verification step, else 1."""

    @property
    def num_tokens(self) -> int:
        """Total tokens scheduled this step."""
        decode = len(self.decode_seqs) * self.num_spec_tokens_per_seq
        prefill = sum(chunk for chunk, _ in self.prefill_chunks)
        return decode + prefill

    @property
    def sum_kv_len(self) -> int:
        """Total KV read this step, across decodes and prefill chunks."""
        return sum(self.decode_seqs) + sum(kv for _, kv in self.prefill_chunks)

    @property
    def is_empty(self) -> bool:
        return not self.decode_seqs and not self.prefill_chunks

    @property
    def is_spec_verify(self) -> bool:
        return self.num_spec_tokens_per_seq > 1

    @property
    def has_prefill(self) -> bool:
        return bool(self.prefill_chunks)


@dataclass
class RequestState:
    """A request's progress through the engine."""

    request_id: int
    arrival_s: float
    prompt_tokens: int
    output_tokens: int
    """Total tokens this request will generate, from the trace."""

    cached_prefix_tokens: int = 0
    """Prompt tokens served from the prefix cache, skipping their prefill compute."""
    prefilled_tokens: int = 0
    generated_tokens: float = 0.0
    """Fractional on purpose: a verification step advances a sequence by
    ``E[tokens](k)``, which is not an integer. Modelling each round's integer outcome
    would add variance without moving the mean, and would make runs irreproducible.
    """
    first_token_s: float | None = None
    finish_s: float | None = None
    preemptions: int = 0
    token_times_s: list[float] = field(default_factory=list)

    @property
    def prefill_remaining(self) -> int:
        return max(0, self.prompt_tokens - self.cached_prefix_tokens - self.prefilled_tokens)

    @property
    def is_prefilling(self) -> bool:
        return self.prefill_remaining > 0

    @property
    def is_done(self) -> bool:
        return self.generated_tokens >= self.output_tokens

    @property
    def kv_len(self) -> int:
        """Tokens of KV currently held.

        Rounded down from a fractional generated-token count: KV is allocated in whole
        tokens, so a sequence 3.7 tokens into generation holds KV for 3.
        """
        return int(
            self.cached_prefix_tokens + self.prefilled_tokens + self.generated_tokens
        )

    @property
    def ttft_ms(self) -> float | None:
        if self.first_token_s is None:
            return None
        return (self.first_token_s - self.arrival_s) * 1000.0

    @property
    def tpot_ms(self) -> float | None:
        """Mean inter-token latency after the first token."""
        if self.first_token_s is None or self.generated_tokens < 2:
            return None
        assert self.finish_s is not None or self.token_times_s
        last = self.token_times_s[-1] if self.token_times_s else self.first_token_s
        return (last - self.first_token_s) * 1000.0 / (self.generated_tokens - 1)

    @property
    def e2e_ms(self) -> float | None:
        if self.finish_s is None:
            return None
        return (self.finish_s - self.arrival_s) * 1000.0
