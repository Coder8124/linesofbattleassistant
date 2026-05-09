"""scripts/tournament.py — CLI wrapper around `eval.tournament.run_tournament`.

Example:
    python -m scripts.tournament \\
        --bot-a random:default \\
        --bot-b random:default \\
        --games 200 \\
        --parallel 4 \\
        --output runs/tournaments/random_vs_random/
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

from eval.bot_registry import resolve_spec
from eval.tournament import run_tournament


def _default_output_dir() -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return Path("runs") / "tournaments" / stamp


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="tournament",
        description="Run a paired tournament between two bots.",
    )
    p.add_argument("--bot-a", required=True,
                   help="Spec string, e.g. random:default or checkpoint:path.pt")
    p.add_argument("--bot-b", required=True,
                   help="Spec string for the second bot")
    p.add_argument("--games",       type=int,   default=100)
    p.add_argument("--parallel",    type=int,   default=1)
    p.add_argument("--timeout",     type=float, default=60.0,
                   help="Per-match wall-clock timeout in seconds (only enforced when parallel > 1)")
    p.add_argument("--n-per-team",  type=int,   default=6)
    p.add_argument("--max-turns",   type=int,   default=80)
    p.add_argument("--no-swap-sides", action="store_true",
                   help="Disable side-balancing (debugging only — do not use in real eval)")
    p.add_argument("--maps", default="default",
                   help="Comma-separated map names. Only 'default' is wired today.")
    p.add_argument("--seed-base", type=int, default=0,
                   help="Seeds will be range(seed_base, seed_base + games).")
    p.add_argument("--output", default=None,
                   help="Output directory for matches.jsonl + summary.json. "
                        "Default: runs/tournaments/<utc-timestamp>/")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    bot_a = resolve_spec(args.bot_a)
    bot_b = resolve_spec(args.bot_b)

    output_dir = Path(args.output) if args.output else _default_output_dir()
    seeds = list(range(args.seed_base, args.seed_base + args.games))
    maps  = [m.strip() for m in args.maps.split(",") if m.strip()]

    print(f"[TOURNAMENT] {bot_a.name}  vs  {bot_b.name}")
    print(f"[TOURNAMENT] games={args.games}  parallel={args.parallel}  "
          f"max_turns={args.max_turns}  n_per_team={args.n_per_team}")
    print(f"[TOURNAMENT] output → {output_dir}")

    result = run_tournament(
        bot_a, bot_b,
        n_games          = args.games,
        maps             = maps,
        seeds            = seeds,
        swap_sides       = not args.no_swap_sides,
        parallel         = args.parallel,
        timeout_per_game = args.timeout,
        n_per_team       = args.n_per_team,
        max_turns        = args.max_turns,
        output_dir       = output_dir,
    )

    print()
    for name, wr in result.win_rate.items():
        lo, hi = result.win_rate_ci[name]
        print(f"  {name:40s}  win_rate={wr:.3f}   95% CI=[{lo:.3f}, {hi:.3f}]")

    n_draws    = sum(1 for m in result.matches if m.winner is None and not m.timed_out)
    n_timeouts = sum(1 for m in result.matches if m.timed_out)
    print(f"\n  draws={n_draws}  timeouts={n_timeouts}  matches={len(result.matches)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
