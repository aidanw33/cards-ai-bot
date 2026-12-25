"""Play a trained actor on the reference engine, one move at a time."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import torch

from rummy_v2.fast.net import Actor, load_actor
from rummy_v2.fast.table import Table


@lru_cache(maxsize=8)
def cached_actor(path: str) -> Actor:
    """One network per process. Games run in parallel processes, so each uses
    a single thread."""
    torch.set_num_threads(1)
    return load_actor(path)


def log_probs(actor: Actor, table: Table) -> np.ndarray:
    with torch.inference_mode():
        out = actor(
            torch.from_numpy(table.observe())[None], torch.from_numpy(table.mask())[None]
        )
    return np.asarray(out[0].numpy())


def net_move(actor: Actor, table: Table) -> None:
    """Make the actor's favourite move for the player to act, together with any
    lay-offs. Going down takes two picks (one per set) but is one move."""
    # Another player's pass can be what triggers our draw, so lay-offs may be
    # waiting. The network was trained to assume they are already made.
    table.lay_off_all()
    while True:
        legal = np.flatnonzero(table.mask())
        act = int(legal[0]) if len(legal) == 1 else int(log_probs(actor, table).argmax())
        table.play(act)
        if table.pending is None:
            return
