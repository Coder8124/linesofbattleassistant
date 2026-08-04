"""
test_smoke.py — Verifies every major component works end-to-end.
No training data or checkpoint needed. Runs in ~30 seconds on M3/M4.

python test_smoke.py
"""
import sys
import traceback

PASS = "[PASS]"
FAIL = "[FAIL]"
SKIP = "[SKIP]"

results: list[tuple[str, str, str]] = []   # (name, status, msg)

# ── Pre-flight: check torch is importable before running any checks ────────
try:
    import torch
except ModuleNotFoundError:
    print("\n" + "!"*60)
    print("  ERROR: PyTorch is not installed.")
    print()
    print("  Install it for Apple Silicon (MPS support):")
    print("    pip install torch torchvision")
    print()
    print("  Then re-run:  python test_smoke.py")
    print("!"*60 + "\n")
    sys.exit(1)

def check(name: str):
    """Context manager for individual checks."""
    class _Ctx:
        def __enter__(self): return self
        def __exit__(self, exc_type, exc_val, tb):
            ok  = exc_type is None
            msg = "" if ok else f"{exc_type.__name__}: {exc_val}"
            status = PASS if ok else FAIL
            results.append((name, status, msg))
            if not ok:
                # Print just the last two frames so output stays readable
                tb_lines = traceback.format_tb(tb)
                for line in tb_lines[-2:]:
                    print("    " + line.strip())
                print(f"    → {exc_type.__name__}: {exc_val}")
            return True   # suppress exception so we continue
    return _Ctx()


# ──────────────────────────────────────────────────────────────────────────
print("\n" + "="*60)
print("  Lines of Battle AI — Smoke Test")
print("="*60 + "\n")

# 1. Imports
with check("imports: config"):
    from config import DEVICE, DTYPE, MODEL_CFG, TRAIN_CFG, DATA_CFG
    print(f"  Device detected: {DEVICE}  dtype: {DTYPE}")

with check("imports: env"):
    from env.game_state import GameState, Unit, Team, TerrainGrid
    from env.action_space import ActionBatch, UnitOrder, random_action, decode_action
    from env.simulator import LoBSimulator

with check("imports: models"):
    from models.lob_net import LoBNet, LoBNetOutput
    from models.encoder import SpatialEncoder, UnitTransformerEncoder

with check("imports: training"):
    from training.mcts import MCTS, MCTSNode
    from training.self_play import SelfPlayTrainer, RolloutBuffer, _shaped_reward
    from training.behavioral_clone import compute_bc_loss

# 2. Game state
with check("GameState: unit feature vector"):
    import numpy as np
    u = Unit(uid=0, team=Team.BLUE, unit_type="line_infantry", x=0.3, y=0.5,
             hp=80.0, org=75.0)
    vec = u.to_feature_vector()
    assert vec.shape == (64,), f"Expected (64,), got {vec.shape}"
    assert 0 <= vec[0] <= 1 and 0 <= vec[1] <= 1

with check("GameState: to_tensors"):
    import numpy as np
    from config import MAX_UNITS, NUM_TERRAIN_CHANNELS, GRID_H, GRID_W
    gs = GameState(units=[
        Unit(uid=0, team=Team.BLUE, unit_type="line_infantry", x=0.2, y=0.5),
        Unit(uid=1, team=Team.BLUE, unit_type="hussars",       x=0.25, y=0.4),
        Unit(uid=2, team=Team.RED,  unit_type="foot_artillery_12lb", x=0.8, y=0.5),
    ])
    tensors = gs.to_tensors()
    assert tensors["terrain_grid"].shape == (NUM_TERRAIN_CHANNELS, GRID_H, GRID_W)
    assert tensors["own_units"].shape    == (MAX_UNITS, 64)
    assert tensors["own_mask"].sum()     == 2   # 2 blue units

with check("ActionBatch: encode/decode"):
    import numpy as np
    from config import MAX_UNITS, GRID_H, GRID_W, MAX_WAYPOINTS, NUM_ORDERS
    order = UnitOrder(unit_uid=0, order_type=0, waypoints=[(10, 5), (20, 15)]*2)
    batch = ActionBatch(orders=[order])
    enc   = batch.to_tensors(n_own=1)
    assert enc["order_types"][0] == 0
    assert enc["waypoint_xy"].shape == (MAX_UNITS, MAX_WAYPOINTS, 2)

with check("random_action"):
    act = random_action([0, 1, 2], n_enemies=3)
    assert len(act.orders) == 3

with check("decode_action: waypoint cell maps to full-grid block center"):
    # Regression test for the WaypointHead resolution mismatch.
    # Logits live at WAYPOINT_GRID resolution; decode_action must rescale
    # the chosen cell to the center of the corresponding full-grid block
    # so the simulator (and replay encoder) see canonical full-grid coords.
    import numpy as np
    from config import (
        MAX_UNITS, MAX_WAYPOINTS, NUM_ORDERS,
        GRID_W, GRID_H, WAYPOINT_GRID_W, WAYPOINT_GRID_H,
    )

    factor_w = GRID_W // WAYPOINT_GRID_W
    factor_h = GRID_H // WAYPOINT_GRID_H

    # Force MOVE (order 0) for every slot so all waypoints get decoded.
    order_logits  = np.zeros((MAX_UNITS, NUM_ORDERS), dtype=np.float32)
    order_logits[:, 0] = 100.0
    target_logits = np.zeros((MAX_UNITS, MAX_UNITS),  dtype=np.float32)
    wp_logits = np.zeros(
        (MAX_UNITS, MAX_WAYPOINTS, WAYPOINT_GRID_H * WAYPOINT_GRID_W),
        dtype=np.float32,
    )

    # Pick a deterministic (wp_row, wp_col) per (slot, wp_i) and spike its logit.
    expected: list[tuple[int, int]] = []
    for slot in range(MAX_UNITS):
        for wp_i in range(MAX_WAYPOINTS):
            wp_col = (slot + wp_i) % WAYPOINT_GRID_W
            wp_row = (slot * 3 + wp_i * 5) % WAYPOINT_GRID_H
            cell   = wp_row * WAYPOINT_GRID_W + wp_col
            wp_logits[slot, wp_i, cell] = 100.0
            expected.append((wp_col * factor_w + factor_w // 2,
                             wp_row * factor_h + factor_h // 2))

    np.random.seed(0)
    action = decode_action(
        order_logits, wp_logits, target_logits,
        unit_uids=list(range(MAX_UNITS)),
        temperature=1e-9,   # effectively greedy
    )

    for slot, order in enumerate(action.orders):
        assert order.order_type == 0
        assert len(order.waypoints) == MAX_WAYPOINTS
        for wp_i, (col, row) in enumerate(order.waypoints):
            exp_col, exp_row = expected[slot * MAX_WAYPOINTS + wp_i]
            assert (col, row) == (exp_col, exp_row), (
                f"slot={slot} wp={wp_i} got=({col},{row}) "
                f"expected=({exp_col},{exp_row})"
            )
            assert 0 <= col < GRID_W and 0 <= row < GRID_H

with check("waypoint encode/decode: clean round-trip on every cell"):
    # Catches the prior off-by-one: encode used /(GRID_W-1) while loss-side
    # decode used *(WAYPOINT_GRID_W-1), so the rightmost/bottommost cells
    # round-tripped to wp_col=14 / wp_row=7 instead of 15 / 8.
    import numpy as np
    from config import (
        MAX_UNITS, MAX_WAYPOINTS,
        GRID_W, GRID_H, WAYPOINT_GRID_W, WAYPOINT_GRID_H,
    )
    factor_w = GRID_W // WAYPOINT_GRID_W
    factor_h = GRID_H // WAYPOINT_GRID_H

    for wp_row in range(WAYPOINT_GRID_H):
        for wp_col in range(WAYPOINT_GRID_W):
            # Center-of-cell full-grid coords (what decode_action emits).
            col = wp_col * factor_w + factor_w // 2
            row = wp_row * factor_h + factor_h // 2

            order = UnitOrder(
                unit_uid=0, order_type=0,
                waypoints=[(col, row)] * MAX_WAYPOINTS,
            )
            enc = ActionBatch(orders=[order]).to_tensors(n_own=1)

            # Mirror the loss-side decoder (floor(norm * WAYPOINT_GRID_*)).
            nx = enc["waypoint_xy"][0, 0, 0]
            ny = enc["waypoint_xy"][0, 0, 1]
            recovered_col = int(np.floor(nx * WAYPOINT_GRID_W))
            recovered_row = int(np.floor(ny * WAYPOINT_GRID_H))
            recovered_col = max(0, min(recovered_col, WAYPOINT_GRID_W - 1))
            recovered_row = max(0, min(recovered_row, WAYPOINT_GRID_H - 1))

            assert (recovered_col, recovered_row) == (wp_col, wp_row), (
                f"round-trip drift: cell=({wp_col},{wp_row}) "
                f"full-grid=({col},{row}) norm=({nx:.4f},{ny:.4f}) "
                f"recovered=({recovered_col},{recovered_row})"
            )

# 3. Simulator
with check("Simulator: random initial state"):
    sim   = LoBSimulator(max_turns=10)
    state = sim.random_initial_state(n_per_team=4)
    assert len(state.units_for(Team.BLUE)) == 4
    assert len(state.units_for(Team.RED))  == 4
    assert not state.is_terminal

with check("Simulator: one step"):
    sim   = LoBSimulator(max_turns=10)
    state = sim.random_initial_state(n_per_team=3)
    ba    = random_action([u.uid for u in state.units_for(Team.BLUE)],
                          n_enemies=3)
    ra    = random_action([u.uid for u in state.units_for(Team.RED)],
                          n_enemies=3)
    next_s = sim.step(state, ba, ra)
    assert next_s.turn == 1

with check("Simulator: full episode (random vs random)"):
    sim   = LoBSimulator(max_turns=15)
    state = sim.random_initial_state(n_per_team=4)
    turns = 0
    while not state.is_terminal:
        ba = random_action([u.uid for u in state.units_for(Team.BLUE)], 4)
        ra = random_action([u.uid for u in state.units_for(Team.RED)],  4)
        state = sim.step(state, ba, ra)
        turns += 1
    assert turns > 0

# 4. Model — forward pass
with check("LoBNet: build + count parameters"):
    import torch
    model = LoBNet(MODEL_CFG)
    n = model.num_parameters
    print(f"  Parameters: {n:,}")
    assert n > 100_000, "Model suspiciously small"

with check("LoBNet: forward pass (CPU)"):
    import torch
    from config import NUM_TERRAIN_CHANNELS, GRID_H, GRID_W, MAX_UNITS, NUM_ORDERS, MAX_WAYPOINTS
    B = 2
    inputs = {
        "terrain_grid": torch.zeros(B, NUM_TERRAIN_CHANNELS, GRID_H, GRID_W),
        "own_units":    torch.zeros(B, MAX_UNITS, 64),
        "enemy_units":  torch.zeros(B, MAX_UNITS, 64),
        "own_mask":     torch.zeros(B, MAX_UNITS, dtype=torch.bool),
        "enemy_mask":   torch.zeros(B, MAX_UNITS, dtype=torch.bool),
        "global_feat":  torch.zeros(B, 8),
    }
    inputs["own_mask"][:, :3]   = True
    inputs["enemy_mask"][:, :2] = True
    model.eval()
    with torch.no_grad():
        out = model(inputs)
    from config import WAYPOINT_GRID_H, WAYPOINT_GRID_W
    assert out.order_logits.shape    == (B, MAX_UNITS, NUM_ORDERS)
    assert out.waypoint_logits.shape == (B, MAX_UNITS, MAX_WAYPOINTS, WAYPOINT_GRID_H * WAYPOINT_GRID_W)
    assert out.target_logits.shape   == (B, MAX_UNITS, MAX_UNITS)
    assert out.value.shape           == (B, 1)

with check("LoBNet: act() from GameState"):
    import torch
    model = LoBNet(MODEL_CFG)
    model.eval()
    state = sim.random_initial_state(n_per_team=3)
    tensors = state.to_tensors()
    uids    = [u.uid for u in state.units_for(Team.BLUE)]
    action  = model.act(tensors, uids, temperature=1.0, device=torch.device("cpu"))
    assert len(action.orders) == len(uids)

with check("LoBNet: MPS forward pass (Apple Silicon)"):
    import torch
    if not torch.backends.mps.is_available():
        print("  (MPS not available — skipping)")
    else:
        mps_model = LoBNet(MODEL_CFG).to("mps")
        mps_inputs = {k: v.to("mps") for k, v in inputs.items()}
        mps_model.eval()
        with torch.no_grad():
            mps_out = mps_model(mps_inputs)
        assert mps_out.value.shape == (B, 1)
        print("  MPS forward pass OK")

# 5. BC loss + single-step training verification (Stage 1 closure)
with check("BC loss + single training step moves weights"):
    import torch
    from config import MAX_UNITS, MAX_WAYPOINTS, GRID_H, GRID_W
    B = 4
    model  = LoBNet(MODEL_CFG)
    inputs = {
        "terrain_grid": torch.zeros(B, NUM_TERRAIN_CHANNELS, GRID_H, GRID_W),
        "own_units":    torch.zeros(B, MAX_UNITS, 64),
        "enemy_units":  torch.zeros(B, MAX_UNITS, 64),
        "own_mask":     torch.ones(B, MAX_UNITS, dtype=torch.bool),
        "enemy_mask":   torch.ones(B, MAX_UNITS, dtype=torch.bool),
        "global_feat":  torch.zeros(B, 8),
    }
    fake_batch = {
        "order_types":   torch.randint(0, 5,  (B, MAX_UNITS)),
        "waypoint_xy":   torch.rand(B, MAX_UNITS, MAX_WAYPOINTS, 2),
        "waypoint_mask": torch.ones(B, MAX_UNITS, MAX_WAYPOINTS, dtype=torch.bool),
        "target_idx":    torch.randint(0, MAX_UNITS, (B, MAX_UNITS)),
        "outcome":       torch.rand(B) * 2 - 1,
    }

    model.train()
    out = model(inputs)
    loss, metrics = compute_bc_loss(out, fake_batch)
    assert loss.item() > 0
    assert "loss/order" in metrics
    assert torch.isfinite(loss).item()

    # Snapshot a representative weight, run one optimiser step, confirm it moved.
    probe_param = next(p for p in model.parameters() if p.requires_grad)
    before = probe_param.detach().clone()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    after = probe_param.detach()
    assert not torch.equal(before, after), "Weights did not move after one optimiser step"

# 6. Rollout buffer
with check("RolloutBuffer: GAE advantages"):
    import numpy as np
    buf = RolloutBuffer(gamma=0.99, lam=0.95)
    dummy_state  = {"terrain_grid": np.zeros((7, 72, 128), dtype="float32"),
                    "own_units": np.zeros((24, 64), dtype="float32"),
                    "enemy_units": np.zeros((24, 64), dtype="float32"),
                    "own_mask": np.zeros(24, dtype=bool),
                    "enemy_mask": np.zeros(24, dtype=bool),
                    "global_feat": np.zeros(8, dtype="float32")}
    dummy_action = {"order_types": np.full(24, -1, "int64"),
                    "waypoint_xy": np.zeros((24, 4, 2), "float32"),
                    "waypoint_mask": np.zeros((24, 4), bool),
                    "target_idx": np.full(24, -1, "int64")}
    for _ in range(16):
        buf.add(dummy_state, dummy_action, log_prob=-1.0, value=0.5,
                reward=0.0, done=False)
    buf.rewards[-1] = 1.0; buf.dones[-1] = True
    adv, ret = buf.compute_advantages()
    assert adv.shape == (16,)
    assert ret[-1] > 0   # terminal return should be positive

# 7. MCTS (light — 5 simulations only)
with check("MCTS: 5 simulations"):
    import torch
    model = LoBNet(MODEL_CFG)
    model.eval()
    sim2  = LoBSimulator(max_turns=10)
    mcts  = MCTS(model=model, simulator=sim2, device=torch.device("cpu"))
    state = sim2.random_initial_state(n_per_team=3)
    bp, rp, val = mcts.search(state, n_simulations=5, n_action_samples=4)
    assert isinstance(val, float)
    # bp may be empty if all 5 sims hit terminal early — that's fine

# 8. Tournament harness (eval/tournament.py)
with check("simulator.random_initial_state is deterministic"):
    # Pre-req for the parallel-tournament determinism check below.
    sim_d = LoBSimulator(max_turns=4)
    s1 = sim_d.random_initial_state(n_per_team=3, map_seed=42)
    s2 = sim_d.random_initial_state(n_per_team=3, map_seed=42)
    s3 = sim_d.random_initial_state(n_per_team=3, map_seed=43)
    types1 = [u.unit_type for u in s1.units]
    types2 = [u.unit_type for u in s2.units]
    types3 = [u.unit_type for u in s3.units]
    assert types1 == types2, f"same seed → different unit types: {types1} vs {types2}"
    assert types1 != types3, "different seed produced identical state — RNG suspiciously not used"

with check("tournament: random vs random ≈ 50% (Wilson CI contains 0.5)"):
    from eval.bot_registry import resolve_spec
    from eval.tournament   import run_tournament
    a = resolve_spec("random:default",   name="rand-A")
    b = resolve_spec("random:seed=12345", name="rand-B")
    res = run_tournament(
        a, b, n_games=30,
        seeds=list(range(30)),
        n_per_team=2, max_turns=6,
        parallel=1,
    )
    wr_a = res.win_rate["rand-A"]
    lo, hi = res.win_rate_ci["rand-A"]
    print(f"  rand-A win_rate={wr_a:.3f}  95% CI=[{lo:.3f}, {hi:.3f}]")
    assert lo <= 0.5 <= hi, f"95% CI [{lo:.3f}, {hi:.3f}] does not contain 0.5"

with check("tournament: side-swap covers each seed from both sides"):
    from eval.bot_registry import resolve_spec
    from eval.tournament   import run_tournament
    a = resolve_spec("random:default",   name="A")
    b = resolve_spec("random:seed=99",   name="B")
    # Repeat each seed so the alternation lands the same seed on both sides.
    res = run_tournament(
        a, b, n_games=4, seeds=[0, 0, 1, 1],
        n_per_team=2, max_turns=4, parallel=1,
    )
    seed_to_a_sides: dict[int, set[str]] = {}
    for m in res.matches:
        side = "BLUE" if m.blue_bot == "A" else "RED"
        seed_to_a_sides.setdefault(m.seed, set()).add(side)
    assert all(s == {"BLUE", "RED"} for s in seed_to_a_sides.values()), \
        f"some seed missed a side: {seed_to_a_sides}"

with check("tournament: parallel=1 == parallel=2 (deterministic)"):
    import multiprocessing
    from eval.bot_registry import resolve_spec
    from eval.tournament   import run_tournament
    # Use fork — the default 'spawn' on macOS re-imports __main__ (this
    # script) in each worker and re-runs every smoke check, which crashes.
    fork_ctx = multiprocessing.get_context("fork")
    a = resolve_spec("random:default",  name="A")
    b = resolve_spec("random:seed=7",   name="B")
    seeds = list(range(8))
    kwargs = dict(n_games=8, seeds=seeds, n_per_team=2, max_turns=4)
    r1 = run_tournament(a, b, parallel=1, **kwargs)
    r2 = run_tournament(a, b, parallel=2, mp_context=fork_ctx, **kwargs)
    keys = ("blue_bot", "red_bot", "winner", "final_vp_blue", "final_vp_red",
            "turns_played", "seed")
    for m1, m2 in zip(r1.matches, r2.matches):
        for k in keys:
            assert getattr(m1, k) == getattr(m2, k), (
                f"parallel mismatch at seed={m1.seed}, key={k}: "
                f"{getattr(m1, k)} vs {getattr(m2, k)}"
            )
    assert r1.win_rate == r2.win_rate

with check("tournament: hung bot triggers per-match timeout"):
    import multiprocessing
    from eval.bot_registry import resolve_spec
    from eval._test_bots   import hanging_bot_spec
    from eval.tournament   import run_tournament
    fork_ctx = multiprocessing.get_context("fork")
    hang = hanging_bot_spec("hang", sleep_seconds=2.0)
    rand = resolve_spec("random:default", name="rand")
    res = run_tournament(
        hang, rand, n_games=2, seeds=[0, 1],
        n_per_team=2, max_turns=2,
        parallel=2, timeout_per_game=0.5,
        mp_context=fork_ctx,
    )
    assert all(m.timed_out for m in res.matches), \
        f"expected all matches timed out, got {[m.timed_out for m in res.matches]}"

# 9. Heuristic baseline (eval/baselines/heuristic_bot.py)
with check("heuristic: deterministic — same seed → identical action trace"):
    from eval.bot_registry import resolve_spec
    from env.game_state    import Team as _T
    sim_h = LoBSimulator(max_turns=4)
    state = sim_h.random_initial_state(n_per_team=4, map_seed=7)
    state.perspective = _T.BLUE

    def _trace(seed):
        bot = resolve_spec("heuristic:default").factory()
        bot.reset(_T.BLUE, seed=seed)
        action = bot.act(state)
        return [(o.unit_uid, o.order_type, tuple(o.waypoints), o.target_idx)
                for o in action.orders]
    assert _trace(0) == _trace(0)
    # Different perspective deliberately picks different orders, so we
    # also verify the trace is independent of `seed` itself (the heuristic
    # is RNG-free) — same trace across two different seeds.
    assert _trace(0) == _trace(123)

with check("VP-from-damage scoring makes games resolve (draws are rare)"):
    # Victory points now accrue from damage dealt (simulator.py). Before that
    # fix vp_blue/vp_red stayed 0.0 forever, so the only win was total
    # annihilation and random-vs-random was ~98% draws — no meaningful signal.
    # With damage scoring the same matchup resolves almost every game.
    from eval.bot_registry import resolve_spec
    from eval.tournament   import run_tournament
    a = resolve_spec("random:seed=1", name="a")
    b = resolve_spec("random:seed=2", name="b")
    res = run_tournament(
        a, b, n_games=40, seeds=list(range(40)),
        n_per_team=4, max_turns=40, parallel=1,
    )
    draws = sum(1 for m in res.matches if m.winner is None and not m.timed_out)
    draw_rate = draws / len(res.matches)
    print(f"  random-vs-random draw_rate={draw_rate:.3f} ({draws}/{len(res.matches)})")
    assert draw_rate < 0.30, f"games still rarely resolve: draw_rate={draw_rate:.3f}"

with check("heuristic:default beats random (CI strictly above 0.5)"):
    # This check used to assert only that the CI was *well-formed*, with a note
    # that the heuristic couldn't beat random and that the sim "rewards chaotic
    # point-blank aggression". That was a symptom, not a property: the flank
    # multiplier's comparison was inverted, so a unit that turned to face the
    # enemy handed the enemy a 1.8x bonus. Any policy that advanced deliberately
    # was punished and flailing was rewarded. With the sign fixed the baseline
    # beats random decisively, so this now asserts superiority.
    from eval.bot_registry import resolve_spec
    from eval.tournament   import run_tournament
    h = resolve_spec("heuristic:default", name="heur")
    r = resolve_spec("random:default",    name="rand")
    res = run_tournament(
        h, r, n_games=60, seeds=list(range(60)),
        n_per_team=4, max_turns=40, parallel=1,
    )
    wr = res.win_rate["heur"]
    lo, hi = res.win_rate_ci["heur"]
    print(f"  heur win_rate={wr:.3f}  95% CI=[{lo:.3f}, {hi:.3f}]")
    assert 0.0 <= lo <= wr <= hi <= 1.0, f"invalid win-rate CI: {lo},{wr},{hi}"
    assert abs(sum(res.win_rate.values()) - 1.0) < 1e-6, "win rates must sum to 1"
    assert lo > 0.5, f"heuristic no longer beats random: CI=[{lo:.3f}, {hi:.3f}]"

with check("simulator: flank bonus fires from the rear, not the front"):
    # Regression for the inverted comparison in `_flank_multiplier`. A target
    # facing east (angle=0) must take the bonus from an attacker behind it and
    # normal damage from one it is looking straight at.
    from env.game_state import Unit, Team
    from env.simulator  import LoBSimulator, FLANK_BONUS
    target = Unit(uid=0, team=Team.RED,  unit_type="line_infantry", x=0.5, y=0.5, angle=0.0)
    front  = Unit(uid=1, team=Team.BLUE, unit_type="line_infantry", x=0.6, y=0.5)
    rear   = Unit(uid=2, team=Team.BLUE, unit_type="line_infantry", x=0.4, y=0.5)
    flank  = Unit(uid=3, team=Team.BLUE, unit_type="line_infantry", x=0.5, y=0.6)
    m_front = LoBSimulator._flank_multiplier(front, target)
    m_rear  = LoBSimulator._flank_multiplier(rear,  target)
    m_flank = LoBSimulator._flank_multiplier(flank, target)
    print(f"  front={m_front}  rear={m_rear}  flank={m_flank}")
    assert m_front == 1.0,         f"head-on attack should not get the bonus (got {m_front})"
    assert m_rear  == FLANK_BONUS, f"rear attack should get the bonus (got {m_rear})"
    assert m_flank == FLANK_BONUS, f"side attack should get the bonus (got {m_flank})"

with check("simulator: VP is denominated in units, not raw HP"):
    # `check_terminal` ends the game at |ΔVP| >= 10. When VP counted raw HP,
    # that fired after ~2 turns of shooting and every match was a coin flip.
    # One full-HP unit destroyed must be worth exactly 1.0 VP.
    from config           import MAX_HP
    from env.action_space import ActionBatch
    from env.game_state   import GameState, Team, TerrainGrid, Unit
    from env.simulator    import LoBSimulator
    victim  = Unit(uid=0, team=Team.RED,  unit_type="militia",      x=0.50, y=0.5, hp=MAX_HP)
    shooter = Unit(uid=1, team=Team.BLUE, unit_type="line_infantry", x=0.51, y=0.5)
    st = GameState(turn=0, terrain=TerrainGrid.empty(),
                   units=[shooter, victim], perspective=Team.BLUE)
    st = LoBSimulator(max_turns=99).step(st, ActionBatch(orders=[]), ActionBatch(orders=[]))
    dealt = MAX_HP - st.units[1].hp
    print(f"  hp dealt={dealt:.2f}  vp_blue={st.vp_blue:.4f}")
    assert dealt > 0.0, "shooter in range should have dealt damage"
    assert abs(st.vp_blue - dealt / MAX_HP) < 1e-9, (
        f"VP must be damage/MAX_HP, got vp={st.vp_blue} for {dealt} HP")

with check("elo: expected_score / elo_from_win_rate agree on the 200-point gap"):
    from eval.elo import elo_from_win_rate, expected_score
    assert abs(expected_score(1200, 1000) - 0.7597) < 1e-3, expected_score(1200, 1000)
    assert abs(expected_score(1000, 1000) - 0.5)    < 1e-9
    for wr in (0.55, 0.6, 0.76, 0.9):
        gap = elo_from_win_rate(wr)
        assert abs(expected_score(1000 + gap, 1000) - wr) < 1e-9, wr

with check("elo: BT fit recovers known ratings and pins the anchor"):
    # Simulate a round-robin straight from the Bradley-Terry model with known
    # ratings, then check the fit inverts it. Guards both the estimator and
    # the anchoring convention (`random:default` == 1000 exactly).
    import numpy as _np
    from eval.elo import ANCHOR_RATING, GameRecord, expected_score, fit_elo
    truth = {"random:default": 1000.0, "mid": 1250.0, "strong": 1500.0}
    rng   = _np.random.default_rng(0)
    names = sorted(truth)
    recs  = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            p = expected_score(truth[a], truth[b])
            recs += [GameRecord(a, b, float(rng.random() < p)) for _ in range(500)]
    tbl = fit_elo(recs, n_bootstrap=0)
    print("  " + "  ".join(f"{n}={tbl.ratings[n]:.0f}" for n in names))
    assert tbl.ratings["random:default"] == ANCHOR_RATING, "anchor must be exact"
    for n in names:
        err = abs(tbl.ratings[n] - truth[n])
        assert err < 60, f"{n}: fitted {tbl.ratings[n]:.0f}, true {truth[n]:.0f}"

with check("elo: step size is scale-free (40-game ladder is not flattened)"):
    # Plain gradient ascent has a step proportional to the sample size, so a
    # short ladder stops early with ratings squashed toward the anchor. The
    # diagonal-Newton step must reach the same answer from 40 games as from
    # 4000 (noisier, but not systematically flatter).
    import numpy as _np
    from eval.elo import GameRecord, fit_elo
    def _spread(n_games):
        recs = ([GameRecord("random:default", "strong", 0.0)] * int(n_games * 0.8)
                + [GameRecord("random:default", "strong", 1.0)] * int(n_games * 0.2))
        t = fit_elo(recs, n_bootstrap=0)
        return t.ratings["strong"] - t.ratings["random:default"]
    small, large = _spread(40), _spread(4000)
    print(f"  gap from 40 games={small:.0f}  from 4000 games={large:.0f}")
    assert abs(small - large) < 15, f"fit is sample-size dependent: {small} vs {large}"

with check("elo: timeouts are dropped, not scored as draws"):
    from eval.elo       import records_from_matches
    from eval.tournament import MatchResult
    from env.game_state  import Team
    ms = [
        MatchResult("a", "b", Team.BLUE, 3.0, 1.0, 40, 0, "default", 0.1),
        MatchResult("a", "b", None,      0.0, 0.0,  0, 1, "default", 0.1, timed_out=True),
        MatchResult("a", "b", None,      2.0, 2.0, 40, 2, "default", 0.1),
    ]
    recs = records_from_matches(ms)
    assert len(recs) == 2, f"timeout should be dropped, got {len(recs)} records"
    assert [r.score_a for r in recs] == [1.0, 0.5]


# 10. Legality auditor (eval/legality.py)
with check("legality: heuristic:default → 100% on all three rates"):
    from eval.bot_registry import resolve_spec
    from eval.legality     import RandomInitPositions, audit_bot
    bot = resolve_spec("heuristic:default").factory()
    src = RandomInitPositions(n=40, seed=0, n_per_team=4)
    rep = audit_bot(bot, src)
    assert rep.passed, (
        f"heuristic failed legality:\n"
        f"  order={rep.order_legality_rate:.3f}  "
        f"waypoint={rep.waypoint_legality_rate:.3f}  "
        f"target={rep.target_legality_rate:.3f}\n"
        f"  first failure: {rep.failures[:1]}"
    )
    assert rep.order_legality_rate == 1.0
    assert rep.waypoint_legality_rate == 1.0
    assert rep.target_legality_rate == 1.0

with check("legality: BrokenBot → fails loudly, low rates"):
    from eval._test_bots import broken_bot_spec
    from eval.legality   import RandomInitPositions, audit_bot
    bot = broken_bot_spec().factory()
    rep = audit_bot(bot, RandomInitPositions(n=10, seed=0, n_per_team=3))
    assert not rep.passed
    assert rep.loud_fail, "BrokenBot should trigger loud-fail (any rate < 80%)"
    # MOVE half (odd slots): out-of-bounds waypoint → 0% waypoint rate.
    # SEEK half (even slots): bogus target_idx → 0% target rate.
    assert rep.waypoint_legality_rate < 0.1, rep.waypoint_legality_rate
    assert rep.target_legality_rate   < 0.1, rep.target_legality_rate
    # The stray waypoints on SEEK orders surface as a failure entry too.
    assert any(f.failure_kind == "waypoints_on_target_order"
               for f in rep.failures)

with check("legality: random-init LoBNet → no crash, rates well-defined"):
    import torch
    from eval.bot_registry import CheckpointBot
    from eval.legality     import RandomInitPositions, audit_bot
    # Use random-init weights via a wrapper that mimics CheckpointBot
    # without actually loading from disk.
    class _RandomInitNetBot(CheckpointBot):
        def __init__(self):
            self._torch = torch
            from config import DEVICE, MODEL_CFG
            from models.lob_net import LoBNet
            self.device = torch.device("cpu")
            self.model  = LoBNet(MODEL_CFG).to(self.device)
            self.model.eval()
            self.temperature = 1.0
            self.perspective = Team.BLUE
    bot = _RandomInitNetBot()
    rep = audit_bot(bot, RandomInitPositions(n=8, seed=0, n_per_team=3))
    # Rates aren't asserted to be high — random weights give nonsense.
    # The check is that we got a finite report without exceptions.
    assert 0.0 <= rep.order_legality_rate    <= 1.0
    assert 0.0 <= rep.waypoint_legality_rate <= 1.0
    assert 0.0 <= rep.target_legality_rate   <= 1.0

with check("legality: audit is deterministic (same input → same report)"):
    from eval.bot_registry import resolve_spec
    from eval.legality     import RandomInitPositions, audit_bot
    bot1 = resolve_spec("heuristic:default").factory()
    bot2 = resolve_spec("heuristic:default").factory()
    src1 = RandomInitPositions(n=20, seed=42, n_per_team=4)
    src2 = RandomInitPositions(n=20, seed=42, n_per_team=4)
    r1 = audit_bot(bot1, src1)
    r2 = audit_bot(bot2, src2)
    assert r1.order_legality_rate    == r2.order_legality_rate
    assert r1.waypoint_legality_rate == r2.waypoint_legality_rate
    assert r1.target_legality_rate   == r2.target_legality_rate
    assert len(r1.failures)          == len(r2.failures)

# ──────────────────────────────────────────────────────────────────────────
print("\n" + "="*60)
print("  Results")
print("="*60)
passed = failed = 0
for name, status, msg in results:
    print(f"  {status}  {name}")
    if msg:
        print(f"         {msg}")
    if status == PASS: passed += 1
    else:              failed += 1

print(f"\n  {passed} passed, {failed} failed")
print("="*60 + "\n")
sys.exit(0 if failed == 0 else 1)
