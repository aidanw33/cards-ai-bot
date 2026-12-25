"""Teach fresh networks to copy the planner, as a starting point for self-play.

    python -m rummy_v2.rounds.warmstart --run my_start --minutes 5
    python -m rummy_v2.rounds.train --run my_run --start runs/my_start --critic-first 5

From scratch, self-play rarely completes three runs in round 6, so it hardly
ever sees what it should learn. The planner does finish every round.
"""

from __future__ import annotations

import argparse
import os
import random
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from rummy_v2.actions import Buy, Discard, DrawDeck, DrawDiscard, PassBuy
from rummy_v2.fast.selfplay import margins
from rummy_v2.planner import planner_action
from rummy_v2.rounds.layout import (
    ACT_BUY,
    ACT_DECK,
    ACT_DISCARD,
    ACT_PASS,
    ACT_SET,
    ACT_TAKE,
    card_id,
)
from rummy_v2.rounds.net import Actor, Critic, Outlook, save_actor
from rummy_v2.rounds.table import RoundTable
from rummy_v2.state import NUM_PLAYERS, ROUNDS

GO_DOWN_TRIES = 12
MAX_DECISIONS = 3000
Batch = dict[str, np.ndarray]


def _go_down_picks(table: RoundTable, rng: random.Random) -> list[int]:
    """The cheapest leftover hand among a few random ways to go down."""
    best: tuple[int, list[int]] | None = None
    for _ in range(GO_DOWN_TRIES):
        picks: list[int] = []
        while len(table.runs) < table.rules.runs or len(table.sets) < table.rules.sets:
            legal = np.flatnonzero(table.mask())
            pick = int(rng.choice([a for a in legal if a >= ACT_SET]))
            picks.append(pick)
            table.pick(pick)
        left = table.points_left()
        table.runs, table.sets = [], []
        if best is None or left < best[0]:
            best = left, picks
    assert best is not None
    return best[1]


def teacher_picks(table: RoundTable, rng: random.Random) -> list[int]:
    """The planner's move as network actions (several when it goes down)."""
    action = planner_action(table.state)
    if isinstance(action, Discard):
        return [ACT_DISCARD + card_id(action.card)]
    for kind, act in ((DrawDeck, ACT_DECK), (DrawDiscard, ACT_TAKE), (Buy, ACT_BUY), (PassBuy, ACT_PASS)):
        if isinstance(action, kind):
            return [act]
    return _go_down_picks(table, rng)


def record_round(seed: int, round_index: int, slip: float) -> Batch | None:
    """One round of planners that sometimes slip, labelled with the move the
    planner wanted. None if it did not finish."""
    rng = random.Random(seed)
    spread = 60 * round_index
    totals = [5 * rng.randint(0, spread // 5) for _ in range(NUM_PLAYERS)]
    table = RoundTable(rng, round_index, totals)
    rows: list[tuple[np.ndarray, np.ndarray, np.ndarray, int, int]] = []
    plan: list[int] = []
    for _ in range(MAX_DECISIONS):
        table.lay_off_all()
        if table.over:
            break
        mask = table.mask()
        legal = np.flatnonzero(mask)
        plan = plan or teacher_picks(table, rng)
        act = plan.pop(0)
        if len(legal) > 1:
            rows.append((table.observe(), table.hidden_hands(), mask, act, table.seat))
            if not table.laying and not plan and rng.random() < slip:
                act = int(rng.choice([a for a in legal if a < ACT_SET]))
        table.play(act)
    if not table.over or not rows:
        return None
    score = np.array([[sum(c.point_value for c in p.hand) for p in table.state.players]])
    margin = margins(score)[0]
    obs, extra, masks, acts, seats = zip(*rows)
    return {
        "obs": np.stack(obs),
        "extra": np.stack(extra),
        "mask": np.stack(masks),
        "act": np.array(acts, dtype=np.int64),
        "ret": margin[list(seats)].astype(np.float32),
    }


def _collect(job: tuple[int, float, float]) -> list[Batch]:
    """Record rounds, equally often of each kind, until the time is up."""
    seed, minutes, slip = job
    until = time.time() + 60 * minutes
    out: list[Batch] = []
    n = 0
    while time.time() < until:
        got = record_round(seed + n, n % len(ROUNDS), slip)
        n += 1
        if got is not None:
            out.append(got)
    return out


def _save(rounds: list[Batch], path: Path) -> None:
    joined = {k: np.concatenate([r[k] for r in rounds]) for k in rounds[0]}
    np.savez(path, ends=np.cumsum([len(r["act"]) for r in rounds]), **joined)  # type: ignore[arg-type]


def _load(path: Path) -> list[Batch]:
    with np.load(path) as data:
        ends = data["ends"]
        split = {k: np.split(data[k], ends[:-1]) for k in data.files if k != "ends"}
    return [{k: v[i] for k, v in split.items()} for i in range(len(ends))]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", required=True)
    ap.add_argument("--minutes", type=float, default=5, help="time spent recording planners")
    ap.add_argument("--data", help="reuse the planner.npz of an earlier run")
    ap.add_argument("--slip", type=float, default=0.05, help="chance of a random move")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--width", type=int, default=96)
    ap.add_argument("--blocks", type=int, default=2)
    ap.add_argument("--points", type=float, default=0.5, help="as in train.py")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    out = Path("runs") / args.run
    out.mkdir(parents=True, exist_ok=True)
    if args.data:
        rounds = _load(Path(args.data))
    else:
        workers = os.cpu_count() or 1
        jobs = [(args.seed + 10**7 * (i + 1), args.minutes, args.slip) for i in range(workers)]
        with ProcessPoolExecutor(workers) as pool:
            rounds = [r for part in pool.map(_collect, jobs) for r in part]
        _save(rounds, out / "planner.npz")
    # Hold out whole rounds: moves of one round are too alike.
    random.Random(args.seed).shuffle(rounds)
    cut = max(1, len(rounds) // 20)

    def join(part: list[Batch]) -> dict[str, torch.Tensor]:
        return {k: torch.from_numpy(np.concatenate([r[k] for r in part])) for k in part[0]}

    test, data = join(rounds[:cut]), join(rounds[cut:])
    print(f"{len(rounds)} rounds, {len(data['act'])} decisions", flush=True)

    actor, critic = Actor(args.width, args.blocks), Critic(args.width, args.blocks)
    params = [*actor.parameters(), *critic.parameters()]
    opt = torch.optim.Adam(params, lr=1e-3)
    batch = 1024
    steps = args.epochs * (len(data["act"]) // batch)
    schedule = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=max(1, steps))
    for epoch in range(args.epochs):
        for idx in torch.split(torch.randperm(len(data["act"])), batch):
            if len(idx) < batch:
                continue
            b = {k: v[idx] for k, v in data.items()}
            with torch.autocast("cpu", dtype=torch.bfloat16):
                lp = actor(b["obs"], b["mask"])
                v = critic(b["obs"], b["extra"])
            loss = -lp.gather(1, b["act"][:, None]).mean()
            loss = loss + 0.5 * (v - args.points * b["ret"]).square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            schedule.step()
        with torch.inference_mode():
            same = (actor(test["obs"], test["mask"]).argmax(-1) == test["act"]).float()
        wanted = {name: same[test["act"] == act].mean() for name, act in (("take", ACT_TAKE), ("buy", ACT_BUY))}
        print(
            f"epoch {epoch + 1}: agrees with the planner on {same.mean():.1%} of held-out moves, "
            + ", ".join(f"{v:.0%} of those to {k}" for k, v in wanted.items()),
            flush=True,
        )

    save_actor(actor, str(out / "actor.pt"))
    networks = {"actor": actor, "critic": critic, "outlook": Outlook()}
    torch.save({k: n.state_dict() for k, n in networks.items()}, out / "state.pt")


if __name__ == "__main__":
    main()
