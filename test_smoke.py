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

# 5. BC loss
with check("BC loss: compute_bc_loss"):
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
    model.train()
    out = model(inputs)
    fake_batch = {
        "order_types":   torch.randint(0, 5,  (B, MAX_UNITS)),
        "waypoint_xy":   torch.rand(B, MAX_UNITS, MAX_WAYPOINTS, 2),
        "waypoint_mask": torch.ones(B, MAX_UNITS, MAX_WAYPOINTS, dtype=torch.bool),
        "target_idx":    torch.randint(0, MAX_UNITS, (B, MAX_UNITS)),
        "outcome":       torch.rand(B) * 2 - 1,
    }
    loss, metrics = compute_bc_loss(out, fake_batch)
    assert loss.item() > 0
    assert "loss/order" in metrics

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
