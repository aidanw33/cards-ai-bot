"""Play trained six-round actors on the reference engine and compare players.

    python -m rummy_v2.rounds.agent --players net:runs/my_run/actor.pt,planner,planner,planner,planner,planner --matches 200

Seats rotate every match. Prints average points by round and how often each
player wins the match (lowest total after round 6; ties split).
"""

from __future__ import annotations

import argparse
import math
import os
import random
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import numpy as np
import torch

from rummy_v2.match import MAX_ACTIONS, MatchResult
from rummy_v2.planner import planner_action
from rummy_v2.rounds.net import Actor, load_actor
from rummy_v2.rounds.table import RoundTable
from rummy_v2.state import NUM_PLAYERS, ROUNDS

NET = "net:"


@lru_cache(maxsize=8)
def _actor(path: str) -> Actor:
    torch.set_num_threads(1)
    return load_actor(path)


def net_move(actor: Actor, table: RoundTable) -> None:
    """The actor's favourite move for the player to act, with its lay-offs.
    Going down takes one pick per meld but is one move."""
    # Another player's pass can trigger our draw, so lay-offs may be waiting.
    table.lay_off_all()
    while not table.over:
        mask = table.mask()
        legal = np.flatnonzero(mask)
        act = int(legal[0])
        if len(legal) > 1:
            with torch.inference_mode():
                lp = actor(torch.from_numpy(table.observe())[None], torch.from_numpy(mask)[None])
            act = int(lp[0].argmax())
        table.play(act)
        if not table.laying:
            return


def play(players: list[str], seed: int) -> MatchResult:
    """One match. Player i sits at seat (i + seed) % 6; results are by player."""
    rng = random.Random(seed)
    totals = [0] * NUM_PLAYERS
    rounds = []
    for r in range(len(ROUNDS)):
        table = RoundTable(rng, r, totals)
        for _ in range(MAX_ACTIONS):
            if table.over:
                break
            player = players[(table.seat - seed) % NUM_PLAYERS]
            if player.startswith(NET):
                net_move(_actor(player.removeprefix(NET)), table)
            else:
                table.apply(planner_action(table.state))
        scores = [sum(c.point_value for c in p.hand) for p in table.state.players]
        totals = [a + b for a, b in zip(totals, scores)]
        rounds.append(tuple(scores[(i + seed) % NUM_PLAYERS] for i in range(NUM_PLAYERS)))
    return MatchResult(tuple(rounds))


def _job(job: tuple[list[str], int]) -> MatchResult:
    return play(*job)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--players", required=True, help="six of: planner, net:PATH")
    ap.add_argument("--matches", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    players = args.players.split(",")
    if len(players) != NUM_PLAYERS or any(p != "planner" and not p.startswith(NET) for p in players):
        ap.error("need six players, each `planner` or `net:PATH`")
    jobs = [(players, s) for s in range(args.seed, args.seed + args.matches)]
    with ProcessPoolExecutor(os.cpu_count()) as pool:
        results = list(pool.map(_job, jobs, chunksize=4))
    points = np.array([m.rounds for m in results]).mean(0)
    shares = np.array([m.shares for m in results])
    print(f"{'player':<30}{'match wins':>16}{'total':>8}   points by round")
    for i, name in enumerate(players):
        win, se = shares[:, i].mean(), shares[:, i].std() / math.sqrt(len(results))
        by_round = " ".join(f"{p:5.1f}" for p in points[:, i])
        print(f"{name[-28:]:<30}{win:>9.1%} ±{se:5.1%}{points[:, i].sum():>8.1f}   {by_round}")


if __name__ == "__main__":
    main()
