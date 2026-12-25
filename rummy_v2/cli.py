"""Text-mode hot-seat driver for one round of Speed Rummy.

Run as `python -m rummy_v2.cli` (optionally with `--seed N --round 1..6`). The CLI prints
the perspective of whichever player must act next and reads a numeric menu
choice; for actions that need parameters (cards, target piles) it prompts.

This is a play-and-debug tool, not part of the RL training surface.
"""

from __future__ import annotations

import argparse
import random
import sys

from rummy_v2.actions import (
    Action,
    Buy,
    Discard,
    DrawDeck,
    DrawDiscard,
    GoDown,
    LayOff,
    PassBuy,
    go_down_options,
    is_legal,
    pile_accepts,
)
from rummy_v2.cards import Card, Rank, Suit
from rummy_v2.engine import apply_action
from rummy_v2.state import (
    NUM_PLAYERS,
    ROUNDS,
    DownPile,
    GameState,
    Phase,
    initial_state,
)


# --- Card parsing -------------------------------------------------------------


_RANK_BY_CHAR: dict[str, Rank] = {
    "2": Rank.TWO,
    "3": Rank.THREE,
    "4": Rank.FOUR,
    "5": Rank.FIVE,
    "6": Rank.SIX,
    "7": Rank.SEVEN,
    "8": Rank.EIGHT,
    "9": Rank.NINE,
    "T": Rank.TEN,
    "J": Rank.JACK,
    "Q": Rank.QUEEN,
    "K": Rank.KING,
    "A": Rank.ACE,
}
_SUIT_BY_CHAR: dict[str, Suit] = {
    "S": Suit.SPADES,
    "H": Suit.HEARTS,
    "D": Suit.DIAMONDS,
    "C": Suit.CLUBS,
}


def parse_card(s: str) -> Card | None:
    s = s.strip().upper()
    if s in ("JK", "JOKER"):
        return Card(rank=Rank.JOKER, suit=None)
    if len(s) != 2:
        return None
    rank_char, suit_char = s[0], s[1]
    rank = _RANK_BY_CHAR.get(rank_char)
    suit = _SUIT_BY_CHAR.get(suit_char)
    if rank is None or suit is None:
        return None
    return Card(rank=rank, suit=suit)


# --- Rendering ----------------------------------------------------------------


def _format_hand(hand: tuple[Card, ...]) -> str:
    if not hand:
        return "(empty)"
    return " ".join(str(c) for c in sorted(hand, key=_card_sort_key))


def _card_sort_key(c: Card) -> tuple[int, str]:
    return (c.rank.value, c.suit.value if c.suit else "")


def _format_down_pile(pile: DownPile) -> str:
    cards = " ".join(str(c) for c in pile.cards)
    if pile.suit is not None:
        return f"[run {pile.suit.value}: {cards}]"
    return f"[{pile.rank.name[0]}={cards}]"


def _format_player_summary(state: GameState, idx: int, focus: bool) -> str:
    p = state.players[idx]
    marker = "*" if focus else " "
    down_str = (
        " ".join(_format_down_pile(dp) for dp in p.down_piles)
        if p.down_piles
        else "(none)"
    )
    return (
        f"  {marker} P{idx}: hand={len(p.hand):2d} buys={p.buys_used} "
        f"down={down_str}"
    )


def render(state: GameState, viewer: int) -> str:
    """Render the state from `viewer`'s perspective."""
    lines: list[str] = []
    lines.append("=" * 72)
    lines.append(f"Phase: {state.phase.name}    Active: P{state.active_player}")

    for i in range(NUM_PLAYERS):
        lines.append(_format_player_summary(state, i, focus=(i == viewer)))

    top = state.top_discard
    lines.append(
        f"  Discard top: {top}    pile size: {len(state.discard_pile)}    "
        f"draw size: {len(state.draw_pile)}"
    )

    you = state.players[viewer]
    lines.append(f"  YOU (P{viewer}) hand: {_format_hand(you.hand)}")
    if state.phase is Phase.BUY_CASCADE:
        lines.append(f"  Cascade offer: top discard -> P{state.buy_offer_to}")
    lines.append("=" * 72)
    return "\n".join(lines)


# --- Action prompts -----------------------------------------------------------


def _read_choice(prompt: str, n: int) -> int:
    while True:
        raw = input(f"{prompt} [1-{n}, q to quit] > ").strip().lower()
        if raw == "q":
            sys.exit(0)
        if raw.isdigit():
            choice = int(raw)
            if 1 <= choice <= n:
                return choice
        print(f"  invalid; enter 1-{n} or 'q'")


def _read_card_from(hand: tuple[Card, ...], prompt: str) -> Card:
    while True:
        raw = input(f"{prompt} > ").strip()
        card = parse_card(raw)
        if card is None:
            print("  unrecognized card (e.g. KH, 7S, TC, JK)")
            continue
        if card not in hand:
            print(f"  {card} is not in your hand")
            continue
        return card


def _prompt_awaiting_draw(state: GameState) -> Action:
    options: list[tuple[str, Action]] = [("Draw from deck", DrawDeck())]
    if state.top_discard is not None:
        options.append((f"Take {state.top_discard} from discard", DrawDiscard()))

    print()
    print(f"P{state.active_player} - choose draw source:")
    for i, (label, _) in enumerate(options, 1):
        print(f"  [{i}] {label}")
    choice = _read_choice("Select", len(options))
    return options[choice - 1][1]


def _prompt_buy_cascade(state: GameState) -> Action:
    options: list[tuple[str, Action]] = [("Pass", PassBuy())]
    if is_legal(state, Buy()):
        options.append(
            (
                f"Buy {state.top_discard} (+1 penalty card)",
                Buy(),
            )
        )

    print()
    p = state.players[state.buy_offer_to]
    print(
        f"P{state.buy_offer_to} (buys used {p.buys_used}/{state.rules.max_buys}) - "
        f"top of discard: {state.top_discard}"
    )
    for i, (label, _) in enumerate(options, 1):
        print(f"  [{i}] {label}")
    choice = _read_choice("Select", len(options))
    return options[choice - 1][1]


def _prompt_post_draw(state: GameState) -> Action:
    actor = state.players[state.active_player]
    options: list[tuple[str, Action | str]] = []

    if not actor.is_down:
        suggested = next(go_down_options(actor.hand, state.rules), None)
        if suggested is not None:
            text = " + ".join(" ".join(str(c) for c in m) for m in suggested.melds)
            options.append((f"Go down (auto: {text})", suggested))
        size = sum(state.rules.meld_sizes)
        options.append((f"Go down (manual: pick {size} cards)", "MANUAL_GODOWN"))

    if actor.is_down:
        options.append(("Lay off a card on a down pile", "LAYOFF"))

    options.append(("Discard a card", "DISCARD"))

    print()
    print(f"P{state.active_player} - choose action:")
    for i, (label, _) in enumerate(options, 1):
        print(f"  [{i}] {label}")
    choice = _read_choice("Select", len(options))
    selection = options[choice - 1][1]

    if isinstance(selection, str):
        if selection == "MANUAL_GODOWN":
            return _prompt_manual_godown(state)
        if selection == "LAYOFF":
            return _prompt_layoff(state)
        if selection == "DISCARD":
            return _prompt_discard(state)
    return selection  # type: ignore[return-value]


def _prompt_manual_godown(state: GameState) -> Action:
    rules = state.rules
    while True:
        remaining = list(state.players[state.active_player].hand)
        melds: list[tuple[Card, ...]] = []
        for i, size in enumerate(rules.meld_sizes):
            is_run = i >= rules.sets
            print(
                f"Enter run {i - rules.sets + 1}, four cards low to high:"
                if is_run
                else f"Enter set {i + 1}, three cards:"
            )
            meld = _read_cards(tuple(remaining), size)
            for c in meld:
                remaining.remove(c)
            melds.append(meld)
        action = GoDown(melds=tuple(melds))
        if is_legal(state, action):
            return action
        print("  those melds aren't a legal way to go down; try again")


def _read_cards(available: tuple[Card, ...], size: int) -> tuple[Card, ...]:
    while True:
        raw = input("  cards (e.g. 'KH KS JK') > ").strip()
        parts = raw.split()
        if len(parts) != size:
            print(f"  need exactly {size} cards")
            continue
        parsed: list[Card] = []
        bad = False
        for p in parts:
            card = parse_card(p)
            if card is None:
                print(f"  could not parse '{p}'")
                bad = True
                break
            parsed.append(card)
        if bad:
            continue
        # Verify all are present in `available` (multiset check).
        avail = list(available)
        ok = True
        for c in parsed:
            if c in avail:
                avail.remove(c)
            else:
                print(f"  {c} not available")
                ok = False
                break
        if not ok:
            continue
        return tuple(parsed)


def _prompt_layoff(state: GameState) -> Action:
    actor = state.players[state.active_player]
    targets: list[tuple[int, int, DownPile]] = []
    for tp_idx, p in enumerate(state.players):
        for pi, pile in enumerate(p.down_piles):
            targets.append((tp_idx, pi, pile))

    print("Available down piles:")
    for i, (tp, pi, pile) in enumerate(targets, 1):
        print(f"  [{i}] P{tp} pile #{pi}: {_format_down_pile(pile)}")
    pile_choice = _read_choice("Choose target pile", len(targets))
    tp, pi, pile = targets[pile_choice - 1]

    card = _read_card_from(actor.hand, "Card to lay off")
    at_low_end = False
    if pile.is_run:
        ends = [low for low in (True, False) if pile_accepts(pile, card, low, state.rules)]
        if len(ends) == 2:
            at_low_end = _read_choice("Which end? 1 = low, 2 = high", 2) == 1
        elif ends:
            at_low_end = ends[0]
    return LayOff(card=card, target_player=tp, pile_index=pi, at_low_end=at_low_end)


def _prompt_discard(state: GameState) -> Action:
    actor = state.players[state.active_player]
    card = _read_card_from(actor.hand, "Card to discard")
    return Discard(card=card)


# --- Main loop ----------------------------------------------------------------


def play(seed: int, round_number: int = 1) -> None:
    rng = random.Random(seed)
    state = initial_state(rng, rules=ROUNDS[round_number - 1])

    while state.phase is not Phase.ROUND_OVER:
        viewer = state.active_player
        if state.phase is Phase.BUY_CASCADE:
            viewer = state.buy_offer_to
        print(render(state, viewer))

        if state.phase is Phase.AWAITING_DRAW:
            action: Action = _prompt_awaiting_draw(state)
        elif state.phase is Phase.BUY_CASCADE:
            action = _prompt_buy_cascade(state)
        elif state.phase is Phase.POST_DRAW:
            action = _prompt_post_draw(state)
        else:
            raise AssertionError(f"unexpected phase: {state.phase}")

        try:
            state = apply_action(state, action, rng)
        except ValueError as e:
            print(f"  illegal: {e}")

    print()
    print("=" * 72)
    print(f"Round over. Winner: P{state.round_winner}")
    assert state.round_scores is not None
    for i, score in enumerate(state.round_scores):
        marker = " (winner)" if i == state.round_winner else ""
        print(f"  P{i}: {score}{marker}")
    print("=" * 72)


def main() -> None:
    parser = argparse.ArgumentParser(description="Speed Rummy hot-seat CLI")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--round", type=int, default=1, choices=range(1, 7))
    args = parser.parse_args()
    play(args.seed, args.round)


if __name__ == "__main__":
    main()
