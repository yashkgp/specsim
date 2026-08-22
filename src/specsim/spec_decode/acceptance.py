"""Per-position acceptance profiles for speculative decoding.

The quantity that matters is the expected number of tokens emitted per verification
round:

    E[tokens](k) = 1 + sum_{i=1..k} prod_{j=1..i} alpha_j

The leading 1 is the bonus token the target always emits. ``alpha_j`` is the
*conditional* probability of accepting draft token ``j`` given that tokens ``1..j-1``
were accepted -- not the marginal probability of position ``j`` being accepted. Papers
usually publish the *cumulative* product, so :meth:`AcceptanceProfile.from_cumulative`
exists to convert; getting this backwards inflates ``E[tokens]`` substantially.

A note on the "geometric assumption is wrong" claim
---------------------------------------------------
It is often said that modelling acceptance as a single scalar ``alpha`` over-estimates
``E[tokens]``, with error compounding in ``k``. That is true **only when the conditional
alphas are decreasing**. It is worth being precise, because for EAGLE-3 they are close to
flat: the published cumulative rates .75/.55/.41 imply conditional alphas of
.750/.733/.745, so the geometric assumption is nearly exact for that proposer. Where it
does bite is n-gram, whose conditional acceptance falls off hard after the first position.

:meth:`AcceptanceProfile.geometric_overshoot` reports the gap rather than asserting it,
and :func:`geometric_bound_holds` is the property our tests check.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum

from specsim.types import Estimate, Fidelity, Provenance

Z_90 = 1.645
"""Two-sided 90% normal quantile, matching the interval convention across specsim."""


class CIMethod(Enum):
    """How to put an interval on a published acceptance rate.

    The choice is not cosmetic. When we have the raw per-position accept/reject counts
    we can form a proper Wilson interval. When all we have is a headline number from a
    paper, sampling error is not the dominant uncertainty anyway -- cross-domain
    variation is far larger (SPEED-Bench: 2.77 mean accepted length overall, but 3.16 on
    code and 3.12 on math) -- so we widen by a cited domain spread and say so.
    """

    WILSON = "wilson"
    """Wilson score interval from per-position sample counts. Preferred."""

    DOMAIN_SPREAD = "domain_spread"
    """Published point estimate, widened by a cited cross-domain spread."""


def wilson_interval(successes: int, n: int, z: float = Z_90) -> tuple[float, float, float]:
    """Wilson score interval for a binomial proportion.

    Returns ``(point, lo, hi)`` where ``point`` is the raw proportion, not the Wilson
    centre -- we want the interval's coverage properties without shifting the estimate
    the caller sees. Preferred over the normal approximation because acceptance rates
    sit near the boundary often enough for Wald intervals to leave [0, 1].
    """
    if n <= 0:
        raise ValueError(f"n must be positive, got {n!r}")
    if not 0 <= successes <= n:
        raise ValueError(f"successes must be in [0, {n}], got {successes!r}")

    p = successes / n
    z2n = z * z / n
    centre = (p + z2n / 2) / (1 + z2n)
    half = (z / (1 + z2n)) * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return p, max(0.0, centre - half), min(1.0, centre + half)


@dataclass(frozen=True)
class AcceptanceProfile:
    """Measured per-position acceptance for one (proposer, target, domain) triple.

    ``alpha[i]`` is the conditional probability of accepting draft token ``i+1`` given
    the first ``i`` were accepted.
    """

    alpha: tuple[float, ...]
    proposer: str
    target_model: str
    domain: str
    """``sharegpt`` | ``code`` | ``math`` | ``cnn`` | ``gsm8k`` | ``custom:<name>``."""
    temperature: float
    sources: tuple[str, ...]
    ci_method: CIMethod = CIMethod.DOMAIN_SPREAD
    n_samples: tuple[int, ...] | None = None
    """Per-position sample counts. Required for :attr:`CIMethod.WILSON`."""
    domain_spread_rel: float = 0.15
    """Relative half-width for :attr:`CIMethod.DOMAIN_SPREAD`. See CITATIONS.md speedbench."""
    draft_model: str | None = None

    def __post_init__(self) -> None:
        if not self.alpha:
            raise ValueError("alpha must have at least one position")
        for i, a in enumerate(self.alpha):
            if not 0.0 <= a <= 1.0:
                raise ValueError(f"alpha[{i}] = {a!r} is not a probability")
        if self.ci_method is CIMethod.WILSON:
            if self.n_samples is None:
                raise ValueError("CIMethod.WILSON requires n_samples")
            if len(self.n_samples) != len(self.alpha):
                raise ValueError(
                    f"n_samples has {len(self.n_samples)} entries but alpha has {len(self.alpha)}"
                )
            if any(n <= 0 for n in self.n_samples):
                raise ValueError("all n_samples entries must be positive")
        if not self.sources:
            raise ValueError("an AcceptanceProfile must cite where its numbers came from")

    @property
    def max_k(self) -> int:
        """Largest draft length this profile can speak to without extrapolating."""
        return len(self.alpha)

    # -- constructors --------------------------------------------------------------

    @classmethod
    def from_cumulative(
        cls,
        cumulative: tuple[float, ...],
        *,
        proposer: str,
        target_model: str,
        domain: str,
        sources: tuple[str, ...],
        temperature: float = 0.0,
        n_samples: tuple[int, ...] | None = None,
        ci_method: CIMethod = CIMethod.DOMAIN_SPREAD,
        domain_spread_rel: float = 0.15,
        draft_model: str | None = None,
    ) -> AcceptanceProfile:
        """Build from published *cumulative* acceptance rates.

        ``cumulative[i]`` is P(position i+1 accepted) = prod_{j<=i+1} alpha_j. This is the
        form papers report, e.g. EAGLE-3's .75/.55/.41 at k=3.

        Cumulative rates must be non-increasing -- they are a product of probabilities,
        so an increase means the input is not actually cumulative (most likely it is
        already conditional, and passing it here would double-convert).
        """
        if not cumulative:
            raise ValueError("cumulative must have at least one position")
        for i in range(1, len(cumulative)):
            if cumulative[i] > cumulative[i - 1] + 1e-12:
                raise ValueError(
                    f"cumulative rates must be non-increasing, but position {i} "
                    f"({cumulative[i]}) exceeds position {i - 1} ({cumulative[i - 1]}). "
                    "These look like conditional alphas, not cumulative rates."
                )

        alpha: list[float] = []
        prev = 1.0
        for c in cumulative:
            if prev <= 0.0:
                # Once the cumulative product hits zero, later conditionals are
                # undefined rather than zero. Truncate instead of inventing a value.
                break
            alpha.append(c / prev)
            prev = c

        return cls(
            alpha=tuple(alpha),
            proposer=proposer,
            target_model=target_model,
            domain=domain,
            temperature=temperature,
            sources=sources,
            ci_method=ci_method,
            n_samples=n_samples,
            domain_spread_rel=domain_spread_rel,
            draft_model=draft_model,
        )

    @classmethod
    def from_counts(
        cls,
        attempts: tuple[int, ...],
        accepts: tuple[int, ...],
        *,
        proposer: str,
        target_model: str,
        domain: str,
        sources: tuple[str, ...],
        temperature: float = 0.0,
        draft_model: str | None = None,
    ) -> AcceptanceProfile:
        """Build from raw per-position accept/attempt counts.

        This is the good path: ``attempts[i]`` is the number of rounds that reached
        position ``i`` at all, so ``accepts[i]/attempts[i]`` is directly the conditional
        alpha, and Wilson intervals are available.
        """
        if len(attempts) != len(accepts):
            raise ValueError("attempts and accepts must have the same length")
        if not attempts:
            raise ValueError("need at least one position")

        alpha: list[float] = []
        n_used: list[int] = []
        for i, (n, s) in enumerate(zip(attempts, accepts, strict=True)):
            if n <= 0:
                # No round ever reached this position; the conditional is unmeasured.
                break
            if s > n:
                raise ValueError(f"position {i}: accepts {s} exceeds attempts {n}")
            alpha.append(s / n)
            n_used.append(n)

        if not alpha:
            raise ValueError("no position had any attempts")

        return cls(
            alpha=tuple(alpha),
            proposer=proposer,
            target_model=target_model,
            domain=domain,
            temperature=temperature,
            sources=sources,
            ci_method=CIMethod.WILSON,
            n_samples=tuple(n_used),
            draft_model=draft_model,
        )

    # -- the core quantity ---------------------------------------------------------

    def cumulative(self, k: int) -> list[float]:
        """Cumulative acceptance ``prod_{j<=i} alpha_j`` for ``i = 1..k``."""
        self._check_k(k)
        out: list[float] = []
        running = 1.0
        for i in range(k):
            running *= self.alpha[i]
            out.append(running)
        return out

    def expected_tokens(self, k: int) -> Estimate:
        """Expected tokens emitted per verification round at draft length ``k``.

        ``E[tokens](k) = 1 + sum_{i=1..k} prod_{j<=i} alpha_j``.

        The leading bonus token is exact -- the target always emits it -- so it carries
        no uncertainty. Each cumulative term's relative uncertainty is the quadrature sum
        of its factors' relative uncertainties, and the terms then sum in quadrature.
        """
        self._check_k(k)
        if k == 0:
            # No speculation: exactly one token per step, with no uncertainty at all.
            return Estimate.exact(1.0)

        per_position = self._per_position_estimates()
        total = Estimate.exact(1.0)
        running = Estimate.exact(1.0)
        for i in range(k):
            running = _mul_estimates(running, per_position[i])
            total = total + running
        return total

    def expected_tokens_geometric(self, k: int) -> float:
        """``E[tokens]`` under the naive constant-alpha assumption, using ``alpha[0]``.

        Reported **only** to quantify how far the naive model is off. Never used as a
        prediction. Equals ``(1 - a^(k+1)) / (1 - a)`` for ``a = alpha[0]``.
        """
        self._check_k(k)
        a = self.alpha[0]
        if math.isclose(a, 1.0):
            return float(k + 1)
        return (1.0 - a ** (k + 1)) / (1.0 - a)

    def geometric_overshoot(self, k: int) -> float:
        """Fractional amount by which the constant-alpha assumption overstates ``E[tokens]``.

        Positive means the naive model is optimistic. Can be slightly negative when the
        conditional alphas *increase* with position, which does happen for some
        proposers on structured text.
        """
        exact = self.expected_tokens(k).mean
        return self.expected_tokens_geometric(k) / exact - 1.0

    def accepted_length(self, k: int) -> Estimate:
        """Alias for :meth:`expected_tokens` -- the literature's name for the same thing.

        Papers report "accepted length" or "tau" including the bonus token, which is what
        :meth:`expected_tokens` computes. Provided so validation code reads naturally
        against the sources it is checking.
        """
        return self.expected_tokens(k)

    # -- internals -----------------------------------------------------------------

    def _check_k(self, k: int) -> None:
        if k < 0:
            raise ValueError(f"k must be non-negative, got {k!r}")
        if k > self.max_k:
            raise ValueError(
                f"profile measured {self.max_k} positions but k={k} was requested. "
                "specsim does not extrapolate acceptance beyond measured positions -- "
                "acceptance decay is exactly what we refuse to guess at."
            )

    def _per_position_estimates(self) -> list[Estimate]:
        """One Estimate per conditional alpha, with method-appropriate intervals."""
        out: list[Estimate] = []
        for i, a in enumerate(self.alpha):
            if self.ci_method is CIMethod.WILSON:
                assert self.n_samples is not None  # guarded in __post_init__
                n = self.n_samples[i]
                _, lo, hi = wilson_interval(round(a * n), n)
                out.append(
                    Estimate(
                        mean=a,
                        lo=lo,
                        hi=hi,
                        fidelity=Fidelity.MEASURED,
                        provenance=Provenance.THIRD_PARTY,
                        sources=self.sources,
                    )
                )
            else:
                half = a * self.domain_spread_rel
                out.append(
                    Estimate(
                        mean=a,
                        lo=max(0.0, a - half),
                        hi=min(1.0, a + half),
                        fidelity=Fidelity.MEASURED,
                        provenance=Provenance.THIRD_PARTY,
                        sources=self.sources,
                    )
                )
        return out


def _mul_estimates(a: Estimate, b: Estimate) -> Estimate:
    """Product of two estimates, relative half-widths in quadrature.

    Lives here rather than on :class:`Estimate` because multiplying two *uncertain*
    quantities is only meaningful for independent factors, and acceptance positions are
    the one place in specsim where we make that assumption deliberately. Elsewhere,
    ``Estimate.__mul__`` scales by a known constant, which is a different operation.
    """
    mean = a.mean * b.mean
    if mean == 0.0:
        return Estimate(
            mean=0.0,
            lo=0.0,
            hi=0.0,
            fidelity=max(a.fidelity, b.fidelity),
            provenance=max(a.provenance, b.provenance),
            sources=tuple(dict.fromkeys((*a.sources, *b.sources))),
        )
    a_rel_lo = a.lo_half_width / max(abs(a.mean), 1e-12)
    a_rel_hi = a.hi_half_width / max(abs(a.mean), 1e-12)
    b_rel_lo = b.lo_half_width / max(abs(b.mean), 1e-12)
    b_rel_hi = b.hi_half_width / max(abs(b.mean), 1e-12)
    return Estimate(
        mean=mean,
        lo=mean - mean * math.sqrt(a_rel_lo**2 + b_rel_lo**2),
        hi=mean + mean * math.sqrt(a_rel_hi**2 + b_rel_hi**2),
        fidelity=max(a.fidelity, b.fidelity),
        provenance=max(a.provenance, b.provenance),
        sources=tuple(dict.fromkeys((*a.sources, *b.sources))),
    )


def geometric_bound_holds(profile: AcceptanceProfile, k: int) -> bool:
    """Whether ``expected_tokens <= expected_tokens_geometric`` at ``k``.

    Guaranteed when the conditional alphas are non-increasing. Exposed as a predicate
    because the *interesting* case is when it fails -- that tells you the proposer's
    acceptance is improving with position, which is worth knowing rather than asserting
    away.
    """
    return profile.expected_tokens(k).mean <= profile.expected_tokens_geometric(k) + 1e-12
