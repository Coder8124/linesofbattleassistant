"""scripts/ladder.py — Round-robin ladder, reported as anchored Elo.

Runs every pair of the given bots against each other, pools all games, and
fits one Elo table (see `eval/elo.py` for the anchoring convention:
`random:default` == 1000).

Example:
    python -m scripts.ladder \\
        --bots random:default,heuristic:passive,heuristic:default \\
        --candidate checkpoint:checkpoints/ppo_final.pt \\
        --games 120 --parallel 8
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path

from eval.bot_registry import resolve_spec
from eval.elo          import ANCHOR_BOT, ANCHOR_RATING, fit_elo, records_from_matches
from eval.tournament   import run_tournament

DEFAULT_BOTS = "random:default,random:seed=7,heuristic:passive,heuristic:default,heuristic:aggressive"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="ladder",
        description="Run a round-robin and report anchored Elo ratings.",
    )
    p.add_argument("--bots", default=DEFAULT_BOTS,
                   help="Comma-separated spec strings forming the ladder.")
    p.add_argument("--candidate", default=None,
                   help="Extra spec string to rate against the ladder.")
    p.add_argument("--games",      type=int,   default=100,
                   help="Games per pair (side-balanced).")
    p.add_argument("--parallel",   type=int,   default=1)
    p.add_argument("--timeout",    type=float, default=120.0)
    p.add_argument("--n-per-team", type=int,   default=6)
    p.add_argument("--max-turns",  type=int,   default=80)
    p.add_argument("--bootstrap",  type=int,   default=400,
                   help="Bootstrap resamples for the CI. 0 disables.")
    p.add_argument("--output", default=None,
                   help="Directory for elo.json. Default: runs/ladders/<utc>/")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    names = [s.strip() for s in args.bots.split(",") if s.strip()]
    if args.candidate:
        names.append(args.candidate.strip())
    if len(names) < 2:
        print("need at least two bots to form a ladder", file=sys.stderr)
        return 2
    if ANCHOR_BOT not in names:
        print(f"[LADDER] warning: anchor {ANCHOR_BOT!r} is not in the ladder — "
              f"ratings will not be comparable across runs", file=sys.stderr)

    specs = {n: resolve_spec(n) for n in names}
    pairs = list(combinations(names, 2))

    print(f"[LADDER] {len(names)} bots, {len(pairs)} pairs, "
          f"{args.games} games/pair = {len(pairs) * args.games} games")

    matches = []
    for a, b in pairs:
        res = run_tournament(
            specs[a], specs[b],
            n_games          = args.games,
            seeds            = list(range(args.games)),
            parallel         = args.parallel,
            timeout_per_game = args.timeout,
            n_per_team       = args.n_per_team,
            max_turns        = args.max_turns,
        )
        matches.extend(res.matches)
        print(f"  {a:42s} {res.win_rate[a]:.3f}  vs  {b}")

    table = fit_elo(records_from_matches(matches), n_bootstrap=args.bootstrap)

    print(f"\n[LADDER] Elo — anchored at {ANCHOR_BOT} = {ANCHOR_RATING:.0f}\n")
    print(table)
    print()

    out = Path(args.output) if args.output else (
        Path("runs") / "ladders" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "elo.json", "w") as f:
        json.dump({
            "anchor":        table.anchor,
            "anchor_rating": table.anchor_rating,
            "games_per_pair": args.games,
            "n_per_team":    args.n_per_team,
            "max_turns":     args.max_turns,
            "ratings":       table.ratings,
            "ci_95":         {k: list(v) for k, v in table.ci.items()},
            "n_games":       table.n_games,
        }, f, indent=2)
    print(f"[LADDER] wrote {out / 'elo.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
