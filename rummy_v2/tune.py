"""Tune the expert's weights with the cross-entropy method.

Each generation samples weight vectors around the current mean, plays each on
the same deals, and moves the mean toward the best quarter. Half the games are
against `structured`, half against the expert with the current mean, so the
result has to beat a good version of itself and not just one weak opponent.

    python -m rummy_v2.tune --generations 25

Prints the final `Weights(...)`; paste it into expert.py if it holds up on
fresh deals (the script checks that at the end).
"""

from __future__ import annotations

import argparse
import dataclasses
import random
import statistics
import time
from concurrent.futures import ProcessPoolExecutor

from rummy_v2.arena import Player, play_many
from rummy_v2.expert import Weights

FIELDS = [f.name for f in dataclasses.fields(Weights)]
# Starting search width for each weight.
SPREAD = {
    "pair": 0.4,
    "pair_outs": 0.05,
    "open_card": 0.2,
    "points": 0.01,
    "points_per_down": 0.01,
    "points_when_low": 0.02,
    "buy_margin": 0.3,
    "buy_margin_per_down": 0.15,
}
CHECK_SEED = 50_000_000  # never used while tuning


def advantage(
    player: Player, opponent: Player, n_games: int, seed: int, pool: ProcessPoolExecutor
) -> tuple[float, float]:
    """Points per round by which `player` beats five `opponent`s, and its SE."""
    return play_many([player] + [opponent] * 5, n_games, seed, pool).margin(0)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--generations", type=int, default=25)
    ap.add_argument("--population", type=int, default=24)
    ap.add_argument("--games", type=int, default=600, help="games per candidate")
    ap.add_argument("--check-games", type=int, default=6000)
    ap.add_argument("--width", type=float, default=1.0, help="scales the search width")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    start = Weights()
    mean = {f: getattr(start, f) for f in FIELDS}
    sd = {f: args.width * SPREAD[f] for f in FIELDS}
    seed = 1_000_000 * (args.seed + 1)
    half = args.games // 2
    with ProcessPoolExecutor() as pool:
        for gen in range(args.generations):
            began = time.time()
            current = Weights(**mean)
            scored = []
            for _ in range(args.population):
                cand = {f: rng.gauss(mean[f], sd[f]) for f in FIELDS}
                w = Weights(**cand)
                a, _ = advantage(w, "structured", half, seed, pool)
                b, _ = advantage(w, current, half, seed + half, pool)
                scored.append(((a + b) / 2, cand))
            seed += 2 * half
            scored.sort(key=lambda t: t[0], reverse=True)
            elite = [c for _, c in scored[: args.population // 4]]
            for f in FIELDS:
                vals = [c[f] for c in elite]
                mean[f] = 0.5 * mean[f] + 0.5 * statistics.mean(vals)
                sd[f] = 0.7 * sd[f] + 0.3 * max(statistics.pstdev(vals), 0.1 * SPREAD[f])
            print(
                f"gen {gen:2d}  population mean {statistics.mean(s for s, _ in scored):+.2f}"
                f"  best {scored[0][0]:+.2f}  {time.time() - began:.0f}s  "
                + " ".join(f"{f}={mean[f]:.3f}" for f in FIELDS),
                flush=True,
            )
        tuned = Weights(**{f: round(mean[f], 3) for f in FIELDS})
        print(tuned)
        for name, opp in (("structured", "structured"), ("the starting weights", start)):
            m, se = advantage(tuned, opp, args.check_games, CHECK_SEED, pool)
            print(f"fresh deals vs 5x {name}: {m:+.2f} ± {se:.2f} points per round")


if __name__ == "__main__":
    main()
