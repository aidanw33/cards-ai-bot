"""PPO self-play over full six-round matches.

    python -m rummy_v2.rounds.train --run my_run --hours 3

The goal is to win the match: to have the lowest total after round 6. Waiting
six rounds for one win or loss is a very noisy signal, so a small `Outlook`
network learns each seat's chance of winning from the totals between rounds, and
a round is rewarded by how much it moved that chance. Over a match these rewards
add up to exactly the final result. A bonus for the points margin helps early
on and fades to zero by `--points-until` of the run.

Writes runs/<run>/{actor.pt, state.pt, log.jsonl}. `--resume` continues, and
`--start` copies an earlier run's networks (for example after a rule change).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from rummy_v2.fast.selfplay import advantages, margins
from rummy_v2.rounds.net import Actor, Critic, Outlook, save_actor
from rummy_v2.rounds.sim import MatchSim
from rummy_v2.state import NUM_PLAYERS, ROUNDS

WIN_SCALE = 5.0  # reward for a sure win over a sure loss


class OutlookTrainer:
    """Collects totals between rounds and, once a match ends, who won it."""

    def __init__(self, games: int, seed: int, capacity: int = 60_000) -> None:
        self.net = Outlook()
        self.opt = torch.optim.Adam(self.net.parameters(), lr=1e-3)
        self.open: list[list[tuple[np.ndarray, int]]] = [[] for _ in range(games)]
        self.capacity = capacity
        self.totals = np.zeros((0, NUM_PLAYERS), dtype=np.float32)
        self.left = np.zeros(0, dtype=np.int64)
        self.share = np.zeros((0, NUM_PLAYERS), dtype=np.float32)
        self._new: list[tuple[np.ndarray, int, np.ndarray]] = []
        self.rng = np.random.default_rng(seed)

    def value(self, totals: np.ndarray, rounds_left: np.ndarray) -> np.ndarray:
        """Win chance per seat. Everyone is level before round 1."""
        with torch.no_grad():
            out = self.net(
                torch.from_numpy(totals), torch.from_numpy(np.minimum(rounds_left, 5))
            ).numpy()
        out[rounds_left == len(ROUNDS)] = 1 / NUM_PLAYERS
        return np.asarray(out)

    def record(self, game: int, totals: np.ndarray, rounds_left: int) -> None:
        if rounds_left:
            self.open[game].append((totals.astype(np.float32), rounds_left))
            return
        winners = totals == totals.min()
        share = (winners / winners.sum()).astype(np.float32)
        self._new += [(t, left, share) for t, left in self.open[game]]
        self.open[game] = []

    def fit(self, steps: int = 30, batch: int = 1024) -> float:
        if self._new:
            t, left, share = zip(*self._new)
            self.totals = np.concatenate([self.totals, np.stack(t)])[-self.capacity :]
            self.left = np.concatenate([self.left, np.array(left)])[-self.capacity :]
            self.share = np.concatenate([self.share, np.stack(share)])[-self.capacity :]
            self._new = []
        if len(self.left) < batch:
            return float("nan")
        loss = torch.zeros(())
        for _ in range(steps):
            i = self.rng.integers(len(self.left), size=batch)
            logits = self.net.logits(torch.from_numpy(self.totals[i]), torch.from_numpy(self.left[i]))
            loss = -(torch.from_numpy(self.share[i]) * logits.log_softmax(-1)).sum(-1).mean()
            self.opt.zero_grad()
            torch.autograd.backward(loss)
            self.opt.step()
        return loss.item()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", required=True)
    ap.add_argument("--hours", type=float, default=3.0)
    ap.add_argument("--games", type=int, default=2048, help="parallel matches")
    ap.add_argument("--steps", type=int, default=128, help="decisions per match per update")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--width", type=int, default=96)
    ap.add_argument("--blocks", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--final-lr", type=float, default=1e-4)
    ap.add_argument("--entropy", type=float, default=0.02)
    ap.add_argument("--final-entropy", type=float, default=0.001)
    ap.add_argument("--points", type=float, default=0.5, help="weight of the points margin")
    ap.add_argument("--points-until", type=float, default=0.7, help="share of the run")
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--snapshot-minutes", type=float, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--start", help="run directory to copy networks from")
    ap.add_argument("--critic-first", type=int, default=0, help="updates that leave the actor alone")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    out = Path("runs") / args.run
    out.mkdir(parents=True, exist_ok=True)
    actor, critic = Actor(args.width, args.blocks), Critic(args.width, args.blocks)
    outlook = OutlookTrainer(args.games, args.seed)
    params = [*actor.parameters(), *critic.parameters()]
    opt = torch.optim.Adam(params, lr=args.lr, eps=1e-5)
    update, spent = 0, 0.0
    source = out if args.resume else Path(args.start) if args.start else None
    if source is not None:
        saved = torch.load(source / "state.pt", weights_only=True)
        actor.load_state_dict(saved["actor"])
        critic.load_state_dict(saved["critic"])
        outlook.net.load_state_dict(saved["outlook"])
        if args.resume:
            opt.load_state_dict(saved["opt"])
            update, spent = saved["update"], saved["spent"]
    T, N = args.steps, args.games
    sim = MatchSim(N, seed=args.seed + 7919 * update, stagger=True)
    obs = np.zeros((T, *sim.obs.shape), dtype=np.int8)
    extra = np.zeros((T, *sim.extra.shape), dtype=np.int8)
    mask = np.zeros((T, *sim.mask.shape), dtype=np.bool_)
    seat = np.zeros((T, N), dtype=np.int32)
    act = np.zeros((T, N), dtype=np.int64)
    logp = np.zeros((T, N), dtype=np.float32)
    value = np.zeros((T, N), dtype=np.float32)
    done = np.zeros((T, N), dtype=np.uint8)
    reward = np.zeros((T, N, NUM_PLAYERS), dtype=np.float32)
    last_snap = spent

    def bf16() -> torch.autocast:
        return torch.autocast("cpu", dtype=torch.bfloat16)

    def save_state() -> None:
        save_actor(actor, str(out / "actor.pt"))
        tmp = out / "state.tmp"
        torch.save(
            {
                "actor": actor.state_dict(),
                "critic": critic.state_dict(),
                "outlook": outlook.net.state_dict(),
                "opt": opt.state_dict(),
                "update": update,
                "spent": spent,
            },
            tmp,
        )
        tmp.replace(out / "state.pt")

    while spent < args.hours * 3600:
        tick = time.time()
        frac = min(1.0, spent / (args.hours * 3600))
        lr = args.lr * (args.final_lr / args.lr) ** frac
        ent_coef = args.entropy * (args.final_entropy / args.entropy) ** frac
        points_coef = args.points * max(0.0, 1 - frac / args.points_until)
        for group in opt.param_groups:
            group["lr"] = lr

        points = np.zeros(len(ROUNDS))
        ended_rounds = np.zeros(len(ROUNDS), dtype=np.int64)
        truncated = 0
        with torch.inference_mode(), bf16():
            for t in range(T):
                sim.observe()
                obs[t], extra[t], mask[t], seat[t] = sim.obs, sim.extra, sim.mask, sim.seat
                o = torch.from_numpy(obs[t])
                lp = actor(o, torch.from_numpy(mask[t]))
                a = (lp - torch.empty_like(lp).exponential_().log()).argmax(-1)
                act[t] = a.numpy()
                logp[t] = lp.gather(1, a[:, None])[:, 0].numpy()
                value[t] = critic(o, torch.from_numpy(extra[t])).numpy()
                sim.step(act[t])
                done[t] = sim.done
                over = np.flatnonzero(sim.done)
                if not len(over):
                    continue
                score, total = sim.score[over], sim.total[over]
                left = (len(ROUNDS) - 1 - sim.round[over]).astype(np.int64)
                gain = outlook.value(total, left) - outlook.value(total - score, left + 1)
                reward[t][over] = WIN_SCALE * gain + points_coef * margins(score)
                for i, tot, n in zip(over, total, left):
                    outlook.record(int(i), tot, int(n))
                np.add.at(points, sim.round[over], score.mean(1))
                np.add.at(ended_rounds, sim.round[over], 1)
                truncated += int((sim.done == 2).sum())
        adv, ok = advantages(seat, value, done, reward, args.lam)
        ret = adv + value
        outlook_loss = outlook.fit()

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
                loss = 0.5 * vloss
                if update >= args.critic_first:
                    loss = loss + pg - ent_coef * ent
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
        ent_m, v_m, kl_m = np.mean(stats, axis=0) if stats else (np.nan,) * 3
        row = {
            "update": update,
            "minutes": round(spent / 60, 2),
            "per_sec": round(T * N / took),
            "avg_points": [round(float(x), 1) for x in points / np.maximum(1, ended_rounds)],
            "rounds": ended_rounds.tolist(),
            "truncated": truncated,
            "entropy": round(float(ent_m), 4),
            "value_explained": round(float(1 - v_m / ret.ravel()[pick].var()), 3),
            "outlook_loss": round(outlook_loss, 4),
            "kl": round(float(kl_m), 5),
        }
        with (out / "log.jsonl").open("a") as f:
            f.write(json.dumps(row) + "\n")
        if update % 10 == 0:
            save_state()
        if spent - last_snap >= args.snapshot_minutes * 60:
            last_snap = spent
            save_actor(actor, str(out / f"actor_{round(spent / 60):04d}m.pt"))
    save_state()


if __name__ == "__main__":
    main()
