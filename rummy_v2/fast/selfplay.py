"""PPO self-play on the fast simulator.

    python -m rummy_v2.fast.selfplay --run my_run --hours 2

One actor plays all six seats. Reward is given only at the end of a round:
opponents' average points minus your own, so it matches the real objective
(lowest total wins) with no hand-made bonuses. The critic sees every hand,
which cuts variance; the actor sees only what a player would.

`--start PATH` begins from a saved actor. `--opponent PATH` freezes five seats to
a saved actor and trains only the sixth, which measures how far that actor can
be exploited: watch `learner_margin`, in points per round.

If your allocator returns memory eagerly (Linux), this is ~20% faster with
MALLOC_MMAP_THRESHOLD_=4000000000 MALLOC_TRIM_THRESHOLD_=8000000000 set.

Writes runs/<run>/{actor.pt, state.pt, log.jsonl}. `--resume` continues.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from rummy_v2.fast.net import Actor, Critic, load_actor, save_actor
from rummy_v2.fast.sim import BatchSim
from rummy_v2.state import NUM_PLAYERS

REWARD_SCALE = 30.0  # points per unit of reward


def margins(score: np.ndarray) -> np.ndarray:
    """Opponents' mean points minus own, per seat, scaled."""
    total = score.sum(1, keepdims=True)
    out: np.ndarray = ((total - score) / (NUM_PLAYERS - 1) - score) / REWARD_SCALE
    return out


def advantages(
    seat: np.ndarray, value: np.ndarray, done: np.ndarray, reward: np.ndarray, lam: float
) -> tuple[np.ndarray, np.ndarray]:
    """GAE over each seat's own decisions, with no discounting.

    Arrays are [time, game]; `reward` is [time, game, seat] and only read where
    `done`. Returns advantages and a mask that leaves out each seat's last
    decision when the round was still running, since its outcome is unknown.
    """
    steps, games = seat.shape
    rows = np.arange(games)
    gae = np.zeros((games, NUM_PLAYERS), dtype=np.float32)
    target = np.zeros((games, NUM_PLAYERS), dtype=np.float32)
    known = np.zeros((games, NUM_PLAYERS), dtype=np.bool_)
    adv = np.zeros((steps, games), dtype=np.float32)
    ok = np.zeros((steps, games), dtype=np.bool_)
    for t in range(steps - 1, -1, -1):
        over = done[t] > 0
        gae[over] = 0.0
        target[over] = reward[t][over]
        known[over] = True
        s = seat[t]
        ok[t] = known[rows, s]
        # An unknown next value contributes nothing: start the trace here.
        delta = np.where(ok[t], target[rows, s] - value[t], 0.0)
        adv[t] = delta + lam * gae[rows, s]
        gae[rows, s] = adv[t]
        target[rows, s] = value[t]
        known[rows, s] = True
    return adv, ok


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", required=True)
    ap.add_argument("--hours", type=float, default=2.0)
    ap.add_argument("--games", type=int, default=2048, help="parallel games")
    ap.add_argument("--steps", type=int, default=128, help="decisions per game per update")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--width", type=int, default=64)
    ap.add_argument("--blocks", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--final-lr", type=float, default=1e-4)
    ap.add_argument("--entropy", type=float, default=0.02)
    ap.add_argument("--final-entropy", type=float, default=0.001)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--snapshot-minutes", type=float, default=15)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--start", help="actor file to start from")
    ap.add_argument("--opponent", help="frozen actor for the other five seats")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    out = Path("runs") / args.run
    out.mkdir(parents=True, exist_ok=True)
    actor, critic = Actor(args.width, args.blocks), Critic(args.width, args.blocks)
    if args.start:
        actor = load_actor(args.start).train()
    opponent = load_actor(args.opponent) if args.opponent else None
    params = [*actor.parameters(), *critic.parameters()]
    opt = torch.optim.Adam(params, lr=args.lr, eps=1e-5)
    update, spent = 0, 0.0
    if args.resume:
        saved = torch.load(out / "state.pt", weights_only=True)
        actor.load_state_dict(saved["actor"])
        critic.load_state_dict(saved["critic"])
        opt.load_state_dict(saved["opt"])
        update, spent = saved["update"], saved["spent"]
    sim = BatchSim(args.games, seed=args.seed + 7919 * update)
    T, N = args.steps, args.games
    learner = np.arange(N) % NUM_PLAYERS  # the trained seat when opponents are frozen
    obs = np.zeros((T, *sim.obs.shape), dtype=np.int8)
    extra = np.zeros((T, *sim.extra.shape), dtype=np.int8)
    mask = np.zeros((T, *sim.mask.shape), dtype=np.bool_)
    seat = np.zeros((T, N), dtype=np.int32)
    act = np.zeros((T, N), dtype=np.int64)
    logp = np.zeros((T, N), dtype=np.float32)
    value = np.zeros((T, N), dtype=np.float32)
    done = np.zeros((T, N), dtype=np.uint8)
    reward = np.zeros((T, N, NUM_PLAYERS), dtype=np.float32)
    began, last_snap = time.time(), spent

    def bf16() -> torch.autocast:
        return torch.autocast("cpu", dtype=torch.bfloat16)

    while spent < args.hours * 3600:
        tick = time.time()
        frac = min(1.0, spent / (args.hours * 3600))
        lr = args.lr * (args.final_lr / args.lr) ** frac
        ent_coef = args.entropy * (args.final_entropy / args.entropy) ** frac
        for group in opt.param_groups:
            group["lr"] = lr

        points = finished = truncated = 0
        learner_margin = 0.0
        with torch.inference_mode(), bf16():
            for t in range(T):
                sim.observe()
                obs[t], extra[t], mask[t], seat[t] = sim.obs, sim.extra, sim.mask, sim.seat
                o = torch.from_numpy(obs[t])
                lp = actor(o, torch.from_numpy(mask[t]))
                if opponent is not None:
                    theirs = torch.from_numpy(seat[t] != learner)
                    lp[theirs] = opponent(o[theirs], torch.from_numpy(mask[t])[theirs])
                a = (lp - torch.empty_like(lp).exponential_().log()).argmax(-1)
                act[t] = a.numpy()
                logp[t] = lp.gather(1, a[:, None])[:, 0].numpy()
                value[t] = critic(o, torch.from_numpy(extra[t])).numpy()
                sim.step(act[t])
                done[t] = sim.done
                ended = sim.done > 0
                if ended.any():
                    reward[t][ended] = margins(sim.score[ended])
                    learner_margin += float(
                        reward[t][ended, learner[ended]].sum() * REWARD_SCALE
                    )
                    points += int(sim.score[ended].sum())
                    finished += int(ended.sum())
                    truncated += int((sim.done == 2).sum())
        adv, ok = advantages(seat, value, done, reward, args.lam)
        if opponent is not None:
            ok &= seat == learner
        ret = adv + value
        play_s = time.time() - tick

        pick = np.flatnonzero(ok.ravel())
        flat = {
            "obs": torch.from_numpy(obs.reshape(T * N, -1)),
            "extra": torch.from_numpy(extra.reshape(T * N, -1)),
            "mask": torch.from_numpy(mask.reshape(T * N, -1)),
            "act": torch.from_numpy(act.ravel()),
            "logp": torch.from_numpy(logp.ravel()),
            "adv": torch.from_numpy(adv.ravel()),
            "ret": torch.from_numpy(ret.ravel()),
        }
        stats = []
        for _ in range(args.epochs):
            order = torch.from_numpy(np.random.permutation(pick))
            for idx in torch.split(order, args.batch):
                if len(idx) < args.batch // 2:
                    continue
                b = {k: v[idx] for k, v in flat.items()}
                with bf16():
                    lp = actor(b["obs"], b["mask"])
                    v = critic(b["obs"], b["extra"])
                new = lp.gather(1, b["act"][:, None])[:, 0]
                ratio = (new - b["logp"]).exp()
                a = (b["adv"] - b["adv"].mean()) / (b["adv"].std() + 1e-6)
                pg = -torch.min(ratio * a, ratio.clamp(1 - args.clip, 1 + args.clip) * a).mean()
                ent = -(lp.exp() * lp.clamp_min(-50)).sum(-1).mean()
                vloss = (v - b["ret"]).square().mean()
                loss = pg + 0.5 * vloss - ent_coef * ent
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 0.5)
                opt.step()
                with torch.no_grad():
                    kl = (ratio - 1 - (new - b["logp"])).mean()
                stats.append([ent.item(), vloss.item(), kl.item()])
        update += 1
        took = time.time() - tick
        spent += took
        ent_m, v_m, kl_m = np.mean(stats, axis=0)
        row = {
            "update": update,
            "minutes": round(spent / 60, 2),
            "per_sec": round(T * N / took),
            "play_share": round(play_s / took, 2),
            "avg_points": round(points / max(1, finished) / NUM_PLAYERS, 2),
            "games": finished,
            "truncated": truncated,
            "entropy": round(float(ent_m), 4),
            "value_loss": round(float(v_m), 4),
            "value_explained": round(float(1 - v_m / ret.ravel()[pick].var()), 3),
            "kl": round(float(kl_m), 5),
        }
        if opponent is not None:
            row["learner_margin"] = round(learner_margin / max(1, finished), 2)
        with (out / "log.jsonl").open("a") as f:
            f.write(json.dumps(row) + "\n")
        if update % 10 == 0:
            save_actor(actor, str(out / "actor.pt"))
            tmp = out / "state.tmp"
            torch.save(
                {
                    "actor": actor.state_dict(),
                    "critic": critic.state_dict(),
                    "opt": opt.state_dict(),
                    "update": update,
                    "spent": spent,
                },
                tmp,
            )
            tmp.replace(out / "state.pt")
        if spent - last_snap >= args.snapshot_minutes * 60:
            last_snap = spent
            save_actor(actor, str(out / f"actor_{round(spent / 60):04d}m.pt"))
    save_actor(actor, str(out / "actor.pt"))
    print(f"done: {update} updates in {(time.time() - began) / 60:.0f} min")


if __name__ == "__main__":
    main()
