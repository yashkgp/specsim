"""Request arrival generation: Poisson at a target QPS, or trace replay."""

from __future__ import annotations

import random

from specsim.sched.batch import RequestState


def poisson_arrivals(
    *,
    qps: float,
    duration_s: float,
    prompt_tokens: int,
    output_tokens: int,
    seed: int = 42,
) -> list[RequestState]:
    """Poisson arrivals at ``qps`` over ``duration_s``, with fixed request shapes.

    Seeded so a recommendation is reproducible. An unseeded simulator that gives a
    different answer each run cannot be used to rank configurations.
    """
    if qps <= 0:
        raise ValueError(f"qps must be positive, got {qps}")
    rng = random.Random(seed)
    out: list[RequestState] = []
    t = 0.0
    rid = 0
    while True:
        t += rng.expovariate(qps)
        if t > duration_s:
            break
        out.append(
            RequestState(
                request_id=rid,
                arrival_s=t,
                prompt_tokens=prompt_tokens,
                output_tokens=output_tokens,
            )
        )
        rid += 1
    return out


def from_shapes(
    shapes: list[tuple[int, int]],
    *,
    qps: float,
    seed: int = 42,
) -> list[RequestState]:
    """Poisson arrivals whose ``(prompt, output)`` shapes are drawn from a real trace.

    Preferred over fixed shapes: request-length variance drives queueing behaviour, and a
    constant-length workload systematically understates tail latency.
    """
    if not shapes:
        raise ValueError("need at least one (prompt, output) shape")
    rng = random.Random(seed)
    out: list[RequestState] = []
    t = 0.0
    for rid in range(len(shapes)):
        t += rng.expovariate(qps)
        prompt, output = shapes[rng.randrange(len(shapes))]
        out.append(
            RequestState(
                request_id=rid,
                arrival_s=t,
                prompt_tokens=prompt,
                output_tokens=output,
            )
        )
    return out
