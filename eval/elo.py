"""eval/elo.py — Elo ratings fitted from paired match results.

Win rate answers "is A better than B". It does not answer "how much better",
and it does not compose: A beating B 70% and B beating C 70% tells you
nothing precise about A vs C. Elo does both — one number per bot on a scale
where a 200-point gap means a 76% expected score.

Elo is only defined up to an additive constant, so a rating is meaningless
without an anchor. This module fixes the convention for the project:

    ANCHOR_BOT = "random:default"  ==  ANCHOR_RATING = 1000

Every other rating is that bot's strength relative to uniformly random play.
"1200 Elo" therefore means "scores ~76% against a random-order bot" and,
transitively, whatever the fitted ladder says against the other baselines.

Ratings come from the Bradley-Terry maximum-likelihood fit (the model Elo
is derived from) rather than from sequential Elo updates: MLE uses every
game at once, so the answer doesn't depend on the order games were played
in, and it is the right estimator for a fixed round-robin. Confidence
intervals come from a bootstrap over games.

Usage:

    from eval.elo import fit_elo, records_from_matches
    records = records_from_matches(result.matches)
    table   = fit_elo(records)
    print(table)
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Iterable, Optional, Sequence

import numpy as np

from env.game_state import Team


# ---------------------------------------------------------------------------
# Project-wide anchoring convention
# ---------------------------------------------------------------------------

ANCHOR_BOT: str      = "random:default"
ANCHOR_RATING: float = 1000.0

# Elo's scale constant: a `SCALE`-point gap is a 10:1 odds ratio.
SCALE: float = 400.0

# Weak Gaussian prior on ratings, in Elo points. Without it a bot with a
# 100%-or-0% record has an infinite MLE and the fit runs away. At 1500 the
# prior is negligible for any bot that has actually lost or won a game.
PRIOR_SD: float = 1500.0


# ---------------------------------------------------------------------------
# Records
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class GameRecord:
    """One game. `score_a` is 1.0 win, 0.5 draw, 0.0 loss — from a's side."""
    bot_a:   str
    bot_b:   str
    score_a: float


def records_from_matches(matches: Iterable) -> list[GameRecord]:
    """Convert `MatchResult`s (from `eval.tournament`) into `GameRecord`s.

    Timed-out matches are dropped rather than scored as draws: a timeout is
    a harness failure, and feeding it in as evidence of parity would bias
    every rating toward the middle.
    """
    records: list[GameRecord] = []
    for m in matches:
        if getattr(m, "timed_out", False):
            continue
        if m.blue_bot == m.red_bot:
            continue          # self-play carries no information about strength
        if m.winner is None:
            score = 0.5
        else:
            score = 1.0 if m.winner == Team.BLUE else 0.0
        records.append(GameRecord(m.blue_bot, m.red_bot, score))
    return records


# ---------------------------------------------------------------------------
# Result
# ---------------------------------------------------------------------------

@dataclass
class EloTable:
    ratings:  dict[str, float]
    ci:       dict[str, tuple[float, float]]
    n_games:  dict[str, int]
    anchor:   str   = ANCHOR_BOT
    anchor_rating: float = ANCHOR_RATING

    def ranked(self) -> list[str]:
        return sorted(self.ratings, key=lambda n: -self.ratings[n])

    def __str__(self) -> str:
        width = max((len(n) for n in self.ratings), default=4)
        lines = [f"  {'bot':<{width}}   {'elo':>6}   {'95% CI':>16}   games",
                 f"  {'-' * width}   {'-'*6}   {'-'*16}   -----"]
        for name in self.ranked():
            lo, hi = self.ci[name]
            tag = "  (anchor)" if name == self.anchor else ""
            lines.append(
                f"  {name:<{width}}   {self.ratings[name]:6.0f}   "
                f"[{lo:6.0f}, {hi:6.0f}]   {self.n_games[name]:5d}{tag}"
            )
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Fit
# ---------------------------------------------------------------------------

def expected_score(rating_a: float, rating_b: float) -> float:
    """Elo's expected score for A. 200 points ahead → 0.76."""
    return 1.0 / (1.0 + 10.0 ** ((rating_b - rating_a) / SCALE))


def elo_from_win_rate(win_rate: float) -> float:
    """Rating gap implied by a win rate. Inverse of `expected_score`."""
    win_rate = min(max(win_rate, 1e-9), 1.0 - 1e-9)
    return SCALE * math.log10(win_rate / (1.0 - win_rate))


def _fit_ratings(
    idx_a: np.ndarray, idx_b: np.ndarray, scores: np.ndarray, n_bots: int,
    *, max_iters: int = 200, tol: float = 1e-4, damping: float = 0.9,
) -> np.ndarray:
    """Bradley-Terry MAP fit by damped diagonal Newton, in Elo units.

    d(log-lik)/d(rating_a) is `(ln10 / SCALE) * (score_a - expected_a)`
    summed over a's games — the same quantity sequential Elo uses as its
    update, which is why the two agree in the limit. Dividing by the (always
    negative) diagonal of the Hessian makes the step size independent of how
    many games were played, so a 40-game ladder converges in as many
    iterations as a 4000-game one. Plain gradient ascent does not: its
    effective step scales with the sample size, and short ladders silently
    stop early at ratings that are too flat.
    """
    ratings = np.zeros(n_bots, dtype=np.float64)
    k = math.log(10.0) / SCALE
    prior_k = 1.0 / (PRIOR_SD * PRIOR_SD)

    for _ in range(max_iters):
        diff = ratings[idx_a] - ratings[idx_b]
        exp_a = 1.0 / (1.0 + np.power(10.0, -diff / SCALE))
        resid = scores - exp_a          # gradient signal
        info  = exp_a * (1.0 - exp_a)   # Fisher information per game

        grad = np.zeros(n_bots, dtype=np.float64)
        curv = np.zeros(n_bots, dtype=np.float64)
        np.add.at(grad, idx_a,  k * resid)
        np.add.at(grad, idx_b, -k * resid)
        np.add.at(curv, idx_a, k * k * info)
        np.add.at(curv, idx_b, k * k * info)

        grad -= prior_k * ratings       # keep perfect records finite
        curv += prior_k

        step = damping * grad / curv
        ratings += step
        if np.abs(step).max() < tol:
            break

    return ratings


def _anchor(ratings: np.ndarray, names: Sequence[str],
            anchor: str, anchor_rating: float) -> np.ndarray:
    """Shift the (shift-invariant) rating vector so `anchor` sits on target.

    If the anchor bot didn't play, centre the field on `anchor_rating`
    instead — the ratings are then still internally consistent, but they are
    not comparable with any other run. Callers who care should include the
    anchor bot in the round-robin.
    """
    if anchor in names:
        pos = list(names).index(anchor)
        shifted = ratings + (anchor_rating - ratings[pos])
        # `r + (target - r)` is not exactly `target` in floating point, and an
        # anchor that reads 999.9999999 makes every printed table suspect.
        shifted[pos] = anchor_rating
        return shifted
    return ratings + (anchor_rating - float(ratings.mean()))


def fit_elo(
    records: Sequence[GameRecord],
    *,
    anchor:        str   = ANCHOR_BOT,
    anchor_rating: float = ANCHOR_RATING,
    n_bootstrap:   int   = 400,
    seed:          int   = 0,
) -> EloTable:
    """Fit Elo ratings with bootstrap 95% confidence intervals.

    The bootstrap resamples *games* with replacement and refits, so the
    interval reflects how much the ladder would move on a rerun with the
    same number of games. It does not cover simulator or map bias — those
    are systematic and no amount of resampling reveals them.
    """
    if not records:
        raise ValueError("no game records to fit")

    names = sorted({r.bot_a for r in records} | {r.bot_b for r in records})
    index = {n: i for i, n in enumerate(names)}

    idx_a  = np.array([index[r.bot_a]  for r in records], dtype=np.int64)
    idx_b  = np.array([index[r.bot_b]  for r in records], dtype=np.int64)
    scores = np.array([r.score_a       for r in records], dtype=np.float64)

    point = _anchor(_fit_ratings(idx_a, idx_b, scores, len(names)),
                    names, anchor, anchor_rating)

    n_games: dict[str, int] = {n: 0 for n in names}
    for r in records:
        n_games[r.bot_a] += 1
        n_games[r.bot_b] += 1

    ci: dict[str, tuple[float, float]]
    if n_bootstrap <= 0:
        ci = {n: (point[i], point[i]) for i, n in enumerate(names)}
    else:
        rng = np.random.default_rng(seed)
        n = len(records)
        draws = np.empty((n_bootstrap, len(names)), dtype=np.float64)
        for b in range(n_bootstrap):
            pick = rng.integers(0, n, size=n)
            draws[b] = _anchor(
                _fit_ratings(idx_a[pick], idx_b[pick], scores[pick], len(names)),
                names, anchor, anchor_rating,
            )
        lo = np.percentile(draws,  2.5, axis=0)
        hi = np.percentile(draws, 97.5, axis=0)
        ci = {n: (float(lo[i]), float(hi[i])) for i, n in enumerate(names)}

    return EloTable(
        ratings       = {n: float(point[i]) for i, n in enumerate(names)},
        ci            = ci,
        n_games       = n_games,
        anchor        = anchor,
        anchor_rating = anchor_rating,
    )
