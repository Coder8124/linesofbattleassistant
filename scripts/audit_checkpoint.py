"""scripts/audit_checkpoint.py — CLI wrapper around `eval.legality.audit_*`.

Designed to be run from a training loop after every checkpoint save.
Returns 0 on PASS, 1 on FAIL — wire it as a halt-condition when rates
drop below 80% (almost always a code bug).

Examples:
    python -m scripts.audit_checkpoint --checkpoint checkpoints/ppo_final.pt
    python -m scripts.audit_checkpoint --bot heuristic:default --n-positions 1000
"""
from __future__ import annotations

import argparse
import sys

from eval.bot_registry import resolve_spec
from eval.legality import (
    RandomInitPositions, audit_bot, audit_checkpoint, format_report,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="audit_checkpoint")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--checkpoint",
                   help="Path to .pt file. Audits the LoBNet at that checkpoint.")
    g.add_argument("--bot",
                   help="Spec string (e.g. heuristic:default). Audits any registered bot.")
    p.add_argument("--n-positions", type=int,   default=200)
    p.add_argument("--n-per-team",  type=int,   default=6)
    p.add_argument("--seed-base",   type=int,   default=0)
    p.add_argument("--threshold",   type=float, default=0.99)
    p.add_argument("--temperature", type=float, default=0.1,
                   help="Sampling temperature for checkpoint bots only")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    src = RandomInitPositions(
        n          = args.n_positions,
        seed       = args.seed_base,
        n_per_team = args.n_per_team,
    )

    if args.checkpoint:
        report = audit_checkpoint(
            args.checkpoint,
            position_source = src,
            pass_threshold  = args.threshold,
            temperature     = args.temperature,
        )
    else:
        spec = resolve_spec(args.bot)
        bot  = spec.factory()
        report = audit_bot(
            bot, src,
            pass_threshold = args.threshold,
        )

    print(format_report(report))
    if report.loud_fail:
        print("\n!!! LOUD FAIL — at least one rate below 80% — likely a code bug !!!\n")
        for f in report.failures:
            print(f"   seed={f.position_seed} slot={f.unit_slot} "
                  f"unit={f.unit_type} order={f.decoded_order_type}  "
                  f"{f.failure_kind}: {f.detail}")

    return 0 if report.passed else 1


if __name__ == "__main__":
    sys.exit(main())
