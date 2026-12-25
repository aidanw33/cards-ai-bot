"""Play policies against each other on the engine itself.

`eval.py` runs through the RL env, which goes down automatically with the first
sets it finds. Here the policy makes every choice, so the expert can pick its
own sets. The older env policies still work and go down as the env would.

    python -m rummy_v2.arena --policies expert,structured,structured,structured,structured,structured --n-games 3000

A trained self-play network is named by its file: `net:runs/selfplay1/actor.pt`.

Seats rotate every game. Games are split over CPU cores.
"""

from __future__ import annotations

import argparse
import math
import os
import random
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Union

from rummy_v2.actions import Action, find_any_go_down
from rummy_v2.env import _decode_action
from rummy_v2.eval import POLICIES
from rummy_v2.expert import Weights, expert_action, view
from rummy_v2.fast.table import Table
from rummy_v2.state import NUM_PLAYERS, GameState, Phase, initial_state

# A seat is played by a named env policy, a network file ("net:PATH"), or the
# expert with given weights.
Player = Union[str, Weights]
MAX_ACTIONS = 5000
NET = "net:"
NAMES = ["expert", "progress", "greedy", "structured"]


@dataclass(frozen=True, slots=True)
class Results:
    """`scores[g][i]` is what `players[i]` scored in game g."""

    scores: list[tuple[int, ...]]
    winners: list[int]
    unfinished: int

    def mean_score(self, i: int) -> float:
        return sum(s[i] for s in self.scores) / len(self.scores)

    def win_rate(self, i: int) -> float:
        return self.winners.count(i) / len(self.scores)

    def margin(self, i: int) -> tuple[float, float]:
        """Mean and standard error of (opponents' average score - own score)."""
        d = [(sum(s) - s[i]) / (len(s) - 1) - s[i] for s in self.scores]
        mean = sum(d) / len(d)
        var = sum((x - mean) ** 2 for x in d) / max(1, len(d) - 1)
        return mean, math.sqrt(var / len(d))

    def match_win_rate(self, i: int, rounds: int = 6) -> float:
        """Share of `rounds`-round matches with the lowest total. Ties split."""
        won, matches = 0.0, 0
        for k in range(0, len(self.scores) - rounds + 1, rounds):
            totals = [sum(col) for col in zip(*self.scores[k : k + rounds])]
            low = min(totals)
            matches += 1
            if totals[i] == low:
                won += 1 / totals.count(low)
        return won / max(1, matches)


def choose(player: Player, state: GameState, rng: random.Random) -> Action:
    if isinstance(player, Weights):
        return expert_action(view(state), player)
    actor = state.players[state.active_player]
    if state.phase is Phase.POST_DRAW and not actor.is_down:
        down = find_any_go_down(actor.hand)
        if down is not None:
            return down
    flat = POLICIES[player](SimpleNamespace(_state=state), rng)  # type: ignore[arg-type]
    action = _decode_action(state, flat)
    assert action is not None
    return action


def play_game(players: list[Player], seed: int, rotation: int) -> GameState | None:
    """One round, or None if it does not finish. Player i sits at seat
    (i + rotation) % 6; seat 0 always starts."""
    deal_rng, policy_rng = random.Random(seed), random.Random(f"policy-{seed}")
    table = Table(deal_rng, initial_state(deal_rng))
    for _ in range(MAX_ACTIONS):
        if table.over:
            return table.state
        player = players[(table.seat - rotation) % NUM_PLAYERS]
        if isinstance(player, str) and player.startswith(NET):
            from rummy_v2.fast.agent import cached_actor, net_move  # needs torch

            net_move(cached_actor(player.removeprefix(NET)), table)
        else:
            table.apply(choose(player, table.state, policy_rng))
    return None


def _chunk(job: tuple[list[Player], int, int]) -> Results:
    players, start, stop = job
    scores, winners, unfinished = [], [], 0
    for seed in range(start, stop):
        r = seed % NUM_PLAYERS
        end = play_game(players, seed, r)
        if end is None:
            unfinished += 1
            continue
        assert end.round_scores is not None and end.round_winner is not None
        scores.append(tuple(end.round_scores[(i + r) % NUM_PLAYERS] for i in range(NUM_PLAYERS)))
        winners.append((end.round_winner - r) % NUM_PLAYERS)
    return Results(scores, winners, unfinished)


def play_many(
    players: list[Player], n_games: int, seed: int = 0, pool: ProcessPoolExecutor | None = None
) -> Results:
    if len(players) != NUM_PLAYERS:
        raise ValueError(f"need {NUM_PLAYERS} players, got {len(players)}")
    workers = os.cpu_count() or 1
    step = max(1, math.ceil(n_games / (workers * 2)))
    jobs = [
        (players, s, min(s + step, seed + n_games))
        for s in range(seed, seed + n_games, step)
    ]
    parts = list(pool.map(_chunk, jobs)) if pool else [_chunk(j) for j in jobs]
    out = Results(
        [s for p in parts for s in p.scores],
        [w for p in parts for w in p.winners],
        sum(p.unfinished for p in parts),
    )
    if not out.scores:
        raise RuntimeError("no game finished")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--policies", default="expert" + ",structured" * 5, help=f"six of {NAMES}")
    ap.add_argument("--n-games", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    names = args.policies.split(",")
    if bad := {n for n in names if n not in NAMES and not n.startswith(NET)}:
        ap.error(f"unknown policies {sorted(bad)}; choose from {NAMES} or net:PATH")
    if len(names) != NUM_PLAYERS:
        ap.error(f"need {NUM_PLAYERS} policies")
    players: list[Player] = [Weights() if n == "expert" else n for n in names]
    with ProcessPoolExecutor() as pool:
        res = play_many(players, args.n_games, args.seed, pool)
    print(f"{len(res.scores)} games finished, {res.unfinished} did not")
    print(f"{'policy':<30}{'avg score':>10}{'went out':>10}{'6-round match wins':>20}")
    for i, name in enumerate(names):
        print(
            f"{name[-28:]:<30}{res.mean_score(i):>10.1f}{res.win_rate(i):>10.1%}"
            f"{res.match_win_rate(i):>20.1%}"
        )


if __name__ == "__main__":
    main()
