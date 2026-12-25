# Claude orientation — cards-ai-bot

Goal: train an AI agent to play **Speed Rummy**, a 6-player rummy variant the user's family plays. The game is six rounds with different go-down goals (`RULES.md` §4) and the objective is the lowest total after round 6. The engine plays all six rounds; `fast/`, `expert.py` and `models/selfplay_v1.pt` cover **round 1 only**; `rounds/` covers the whole match.

## Layout

- `RULES.md` — **source of truth** for the game. Match implementation to this doc, not vice versa.
- `rummy_v2/` — clean rewrite. **Edit here.**
- `rummy/`, `gui/` — **legacy 2-player code from 2025. Do not edit.** Kept only as reference until rummy_v2 reaches feature parity, then will be deleted.

## rummy_v2 module map

| Module | Purpose |
| --- | --- |
| `cards.py` | `Card`, `Rank`, `Suit`, wild detection, point values, `build_deck()` (108 cards) |
| `state.py` | `RoundRules` / `ROUNDS` (goals and house rules per round); frozen `GameState` / `PlayerState` / `DownPile`, `Phase` enum, `initial_state()` |
| `actions.py` | Action variants (`DrawDeck`, `DrawDiscard`, `Buy`, `PassBuy`, `GoDown`, `LayOff`, `Discard`), `is_legal`, `legal_actions`, `go_down_options` (any round), `find_any_go_down` (round 1) |
| `match.py` | Full six-round games: running totals, dealer rotation, winner |
| `planner.py` | Simple rule-based player that works in every round; a yardstick, not a strong bot |
| `engine.py` | `apply_action(state, action, rng) -> GameState` — the single transition function |
| `cli.py` | Hot-seat terminal play: `python -m rummy_v2.cli [--seed N]` |
| `random_play.py` | Progress-biased random policy + game runner; used by smoke tests and as a future RL baseline |
| `env.py` | PettingZoo-AEC-style multi-agent env. 244-dim obs, 186-dim action space (no GoDown — auto-applied), per-state action mask, dense rewards. See `ENV_DESIGN.md` for rationale |
| `eval.py` | Eval harness: pits policies against each other in 6-seat games with rotated seats. Built-in baselines: `uniform`, `progress`, `greedy` |
| `expert.py` | Hand-written expert. Chooses its own go-down sets. Rules explained in `STRATEGY.md` |
| `arena.py` | Engine-level match runner (multi-core) for the expert and the `eval.py` baselines: `python -m rummy_v2.arena` |
| `tune.py` | Cross-entropy tuning of the expert's `Weights` |
| `fast/` | Self-play stack: `sim.cpp`/`sim.py` (batched C++ simulator, compiled on first use, checked against `engine.py` in `test_fast_sim.py`), `net.py` (rank-equivariant actor + privileged critic), `selfplay.py` (PPO trainer), `table.py`/`agent.py` (play a trained actor on the Python engine) |
| `rounds/` | Self-play for the **full six-round match**: suit-aware simulator, network (`net.py`), trainer (`train.py`, rewards the change in win chance after each round), `warmstart.py` (copy the planner first) and `agent.py` to compare players. `test_rounds_sim.py` checks the simulator against `engine.py` |
| `models/selfplay_v1.pt` | Strongest player so far. In the arena: `net:rummy_v2/models/selfplay_v1.pt` |
| `policy.py` | `PolicyNet` (MLP with masked-logit policy head + value head) and `make_neural_policy()` adapter into the eval harness |
| `train.py` | PPO trainer with BC warm-start, action mask, vs-fixed-opponent or self-play, GAE, eval-during-training, checkpointing to `runs/<name>/` |
| `tests/` | pytest suites; **357 tests** currently |

## Design rules

- **Immutable state.** `GameState` and friends are frozen dataclasses. Engine returns new states via `dataclasses.replace`; never mutate.
- **Phase machine.** `Phase.AWAITING_DRAW → BUY_CASCADE? → POST_DRAW → (next player or ROUND_OVER)`. See the docstring at the top of `engine.py` for the full diagram.
- **Action mask split.** `legal_actions(state)` returns every legal action *except* `GoDown` (combinatorial). Use `find_any_go_down(hand)` to test go-down feasibility; the env will need its own enumeration when wired up.
- **RNG out of state.** `random.Random` is passed to `apply_action`; only consulted on reshuffle. State remains hashable.
- **Type hints + Python 3.11+.** `from __future__ import annotations`, `slots=True` on dataclasses, written to be `mypy --strict` clean.

## Running things

```bash
python -m pytest rummy_v2/                     # full suite
python -m pytest rummy_v2/tests/test_smoke.py  # invariants on 50 random games
python -m rummy_v2.cli --seed 42               # play hot-seat
```

## Training results so far (2026-05-02)

First trainer run (`runs/run5_bc_lowlr`): BC warm-start (3 epochs on 20k progress-vs-progress transitions) + 100k PPO trainee transitions vs progress, lr=1e-4, entropy_coef=0.05. Final agent eval (3 × 500 games): **~13-14% win rate vs 5 progress** — within noise of (slightly below) the 16.7% symmetric baseline. Avg loser score ~38 (lowest at the table) — agent loses gracefully.

Lessons learned:
- **Pure self-play from random init does not converge** (0-4% win rate, policy collapses to non-terminating loop). Vs-fixed-opponent training is far more stable.
- **BC warm-start is a strong floor** — 3 epochs of supervised cross-entropy on `progress` traces gets the policy to ~16% win rate immediately.
- **PPO can destabilize BC** if LR is too high. lr=1e-4 (vs default 3e-4) keeps BC roughly intact while letting PPO refine.
- **Episode-length truncation** in the rollout (apply natural loser penalty after 800 env steps) is essential; without it, stuck self-play episodes never produce terminal transitions and PPO sees no win signal.

## Hand-written expert (2026-12-25)

`expert` averages ~17.8 points vs ~26.5 for five `structured` bots. The two biggest levers were buying aggressively before going down (~13 points/round) and choosing which sets to lay (~3.6). The env's auto-go-down hides the second one from RL agents, so any future network should get that choice. Measure new players with `arena.py`, not only against `progress`.

## Self-play network (2026-12-25)

`selfplay_v1` (about 94 min on 4 CPU cores, no warm start) averages 21.9 points vs 25.9 for five experts. A 33-minute exploiter (`--opponent`) gained only ~1 point/round against it. What made pure self-play work where earlier runs collapsed, as a bundle (not tested separately):
- ~10k training decisions/s from the C++ simulator instead of ~1k.
- One reward, at the end: opponents' mean points minus own. No shaping.
- A network that shares weights across ranks, and a critic that sees all hands.
- The agent picks its own go-down sets and sees pickup and discard history.

Gotcha: the deck draw can happen inside another player's `PassBuy`, so anything driving a network on `engine.py` must lay off before asking for a move (`agent.net_move` does).

## Six-round self-play (2026-12-25)

Short trials only; the long run waits for the house rules listed under "Assumptions to confirm" in `RULES.md`. All against five planners, where an even share of match wins is 16.7%:
- From scratch, 39 min: 1.7% wins (60 matches). Most round 6 games never finished.
- Copy of the planner, then 36 min of self-play: 20.0% ± 2.8% (200 matches), so about level with the planner.

Lessons:
- The take/buy decision needs the offered card's own vectors. With only averages over ranks and suits, a copy of the planner passed on 80% of the cards it would buy.
- 90% agreement with a teacher can hide this, because most decisions are easy passes. `warmstart.py` prints agreement on takes and buys separately.

## Pending work (next sessions)

- Confirm the house rules, then a long run: `python -m rummy_v2.rounds.warmstart --run start`, then `python -m rummy_v2.rounds.train --run long --start runs/start --critic-first 4 --lr 5e-4 --entropy 0.008 --hours N` (use the same `--width` for both).

- Longer or wider self-play runs; progress was slowing but not clearly finished.
- Look-ahead search with the network as the playout policy.
- `env.py`, `policy.py` and `train.py` are superseded by `fast/`.

## Why this rewrite exists

The legacy `rummy/` code was a 2-player simplification with a sparse-reward, lossy-state-encoding env. The agent never learned. See `git log` and conversation memory for the full diagnosis. **The bottleneck was environment quality, not the model** — that's the lesson driving rummy_v2.
