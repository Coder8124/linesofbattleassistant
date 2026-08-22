# linesofbattleassistant

assistant to help make best moves, like a chess bot

## V(-1) — baseline bots

The pre-neural-network phase (see `heurstics.md`). These bots exist to be
beaten: they give later model versions a fixed, deterministic, interpretable
set of opponents and a performance floor.

```
env/          ported simulator — game state, action space, turn resolution
bots/         the four baselines + evaluator + personalities
arena.py      match runner, metrics, skill ladder
scenarios.py  twelve fixed tactical benchmark boards
tests/        exit criteria as executable checks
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

### Usage

```bash
python arena.py --ladder --games 60 --units 5 --max-turns 60
python arena.py --match greedy coordinated:defensive --games 120
python arena.py --scenarios coordinated:default --games 4
python arena.py --explain greedy          # evaluator breakdown for one turn
pytest tests/ -q
```

```python
from bots.registry import make_bot
from arena import play_match

blue, red = make_bot("coordinated:aggressive"), make_bot("random")
print(play_match(blue, red, seed=0))
```

### Ladder

Round-robin, 60 games per pair, 5 units per side, 60-turn cap
(`runs/ladder/v-1.json`):

```
 1. greedy                          59.4%
 2. coordinated:cavalry_focused     57.6%
 3. coordinated:aggressive          57.4%
 4. coordinated:artillery_focused   55.9%
 5. coordinated:default             55.4%
 6. coordinated:objective_focused   53.0%
 7. coordinated:conservative        51.5%
 8. coordinated:defensive           50.7%
 9. random                          31.5%
10. survival                        27.6%
```

Head-to-head over 400 games: `coordinated:default` vs `greedy` is
51.2% [46.4%, 56.1%] — a statistical tie. The coordination layer does not
measurably beat plain greedy scoring. Per heurstics.md §10 and §15 that is
where V(-1) stops; the ladder's job is to be a stable floor, not to be strong.

### What the baselines revealed about the simulator

Building the bots surfaced four properties worth knowing before training
anything against this engine.

**Two bugs fixed here.** `_flank_multiplier` compared `facing_diff < 60`, so
the 1.8× bonus fired when the target was looking *straight at* the attacker —
the module docstring already said `> 60`. And VP credited raw HP against a
`|ΔVP| >= 10` terminal, ending games after ~8 turns of shooting; it now
credits `damage / MAX_HP`, so one VP is one unit killed and a 5v5 runs to the
turn cap. Both fixes exist on `main` as commit `5818650`, which the branch tip
reverted.

**`SEEK` and `SHOOT` do not move a unit** (`simulator.py:305`). A bot that
issues `SEEK` to close with the enemy stands still forever.

**Damage is automatic.** Ranged and melee damage resolve from proximity
regardless of the order given; the order only applies a multiplier (`shoot`
×1.2, `fire_and_advance` ×0.75, `fallback` ×0.60). Bot skill is therefore
almost entirely positioning, and `MOVE`/`SHOOT` dominate the order set.

**There is no disengagement mechanic**, which is why `survival` ranks last.
`FALLBACK` fires at 0.60× and moves at 0.70× while the enemy keeps shooting at
full rate, so every turn spent retreating is forfeited VP. Retreating is
strictly punished; the survival heuristic is correct as specified in
heurstics.md §5 and counterproductive in this engine.
