# linesofbattleassistant

assistant to help make best moves, like a chess bot

## V(-1) — baseline bots and a rules-accurate simulator

The pre-neural-network phase (see `heurstics.md`). The bots exist to be beaten:
they give later model versions a fixed, deterministic, interpretable set of
opponents and a performance floor.

```
env/rules.py          all game constants in one fittable place
env/simulator_v2.py   guide-accurate rules (default)
env/simulator.py      legacy simulator, kept for comparison
bots/                 the four baselines + evaluator + personalities
arena.py              match runner, metrics, skill ladder
potency.py            measures whether the action space does anything
scenarios.py          twelve fixed tactical benchmark boards
tests/                106 tests: exit criteria + the guide's rules
```

### Bots

| spec | bot | behaviour |
|---|---|---|
| `random` | Bot 0 | uniformly random legal orders — the lower benchmark |
| `survival` | Bot 1 | random plus threat avoidance and retreat |
| `greedy` | Bot 2 | per-unit candidate scoring, no coordination |
| `coordinated:<variant>` | Bot 3/4 | seven army-level rules; seven personalities |

Personalities live in `bots/variants.yaml`: `default`, `aggressive`,
`defensive`, `artillery_focused`, `cavalry_focused`, `objective_focused`,
`conservative`. The rules never change between them, only the weights.
`coord_scale: 0.0` makes a variant behave exactly like `greedy`, which is the
control case when tuning.

### Usage

```bash
python arena.py --ladder --games 60 --units 5      # round-robin
python arena.py --match greedy coordinated:defensive --games 200
python arena.py --scenarios coordinated:default    # the twelve benchmarks
python arena.py --explain greedy                   # evaluator breakdown
python potency.py --sim v2                         # action-space potency
python arena.py --ladder --sim v1                  # legacy rules
pytest tests/ -q
```

## Why the simulator was rewritten

The legacy simulator resolved damage from proximity regardless of the order
given; order type only applied a 0.60–1.2× multiplier, and `target_idx` was
never read at all. That is fatal for a learning project: the policy head
predicts variables that barely change the outcome, so BC imitates labels that
did not cause the observed damage and RL gets no gradient through the order
head.

`potency.py` measures this directly. It plays a bot against a copy of itself
with **only** the order types scrambled — identical positioning, identical
targets — so any winrate gap is attributable to order choice alone:

```
potency = 2 * (winrate(bot vs scrambled(bot)) - 0.5)
```

| bot | v1 (legacy) | v2 (guide-accurate) |
|---|---|---|
| `greedy` | 0.22 | **0.77** |
| `coordinated:default` | 0.21 | **0.84** |
| `coordinated:aggressive` | 0.18 | **0.91** |

Under v1 most of that 0.2 was just "don't accidentally pick `SEEK`/`SHOOT` and
freeze in place" — not tactical choice at all.

### What v2 models, from `bot_guide.md`

**Orders gate behaviour instead of scaling it.** Walking units do not fire at
all; shooting units do not move; `SEEK` tracks and closes on its target;
`target_idx` selects who actually gets shot, which is what makes focus fire
possible. Walk-vs-run is a modifier on any movement order.

**Stamina** as the third core stat, gating run speed and combat power, drained
by running and terrain. **Organisation** with an org radius that buffs nearby
friendlies and debuffs enemies, with routed units projecting a 4× negative
aura for two turns. **Stacking** penalties — the guide marks "Do Not Stack
Units" ⭐⭐⭐ — reducing firepower, melee and org, and cancelling a run.

**Charge mechanics** on the guide's formula: effective charge resist =
defender resist − attacker penetration, with a ×2 flank bonus, return damage
on a failed charge, a run wind-up, infantry losing charge resistance while
running and cavalry gaining it, and infantry unable to charge cavalry.

**A four-state morale machine** — active → routing → shattered, or routing →
recovering → active. **Line of sight**: terrain and intervening bodies absorb
projectiles, fire is limited to a frontal arc, explosive shells ignore terrain.
**Ammo** for artillery, **elevation** effects, and **objectives** that only
infantry capture, generating VP and ammo regen.

Every one of these is pinned by a test in `tests/test_simulator_v2.py`.

Two bugs were also fixed in the legacy simulator, both already fixed on `main`
as commit `5818650` and undone by the revert at the branch tip:
`_flank_multiplier` gave its 1.8× bonus when the target was facing the
attacker, and VP credited raw HP against a `|ΔVP| >= 10` terminal so games
ended after ~8 turns.

## Ladder

Round-robin under v2, 60 games per pair, 5 units per side, 60-turn cap
(`runs/ladder/v2.json`):

```
 1. coordinated:default             64.1%
 2. coordinated:defensive           63.2%
 3. coordinated:objective_focused   62.2%
 4. coordinated:cavalry_focused     60.6%
 5. coordinated:aggressive          58.0%
 6. coordinated:conservative        57.8%
 7. greedy                          56.0%
 8. coordinated:artillery_focused   55.5%
 9. survival                        14.7%
10. random                           8.0%
```

The ordering heurstics.md expects — `random < survival < greedy <
coordinated` — only appears under v2. Under the legacy rules `survival` ranked
*below* `random`, because `FALLBACK` fired at 0.60× while the enemy kept
shooting at full rate and there was no way to break contact at all.

One honest caveat: head-to-head, `coordinated:default` vs `greedy` is
51.2% [45.0%, 57.3%] over 250 games — a statistical tie. Coordination ranks
higher on the ladder because it beats the weak bots more decisively, not
because it beats greedy. Per heurstics.md §10 and §15 that is where V(-1)
stops; the ladder's job is to be a stable floor, not to be strong.

Rule ablation (each coordination rule zeroed, 200 games vs `greedy`) shows
`support` (+6.2), `objective_hold` (+4.7) and `artillery` (+2.8) carrying the
coordination layer, with `concentration` and `cavalry` roughly neutral.

## Next

The rules constants all live in `env/rules.py` precisely so they can be fitted
rather than guessed — the 7,136 `.npz` samples in `data/datasets/` and the
recordings referenced by `data.md` are the obvious calibration set. Formations
(column/mass/line/square) are the largest mechanic still unmodelled; they would
add a second action head rather than just new constants.
