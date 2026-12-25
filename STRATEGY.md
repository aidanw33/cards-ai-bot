# How the expert plays round 1

These are the rules behind `rummy_v2/expert.py`, in plain English. The number
after each rule is what it costs per round to break it, playing against five
experts who follow them all (10,000 deals each, give or take about 0.8).

## The rules

1. **Buy cards until you are down (13 points).** This matters more than
   everything else combined. More cards means you go down sooner, and once you
   are down the extras can often be laid off.
   - Card matches a pair you hold: buy about 4 times in 5.
   - Card matches a single card you hold: buy more often than not, a little
     less once several players are down.
   - Card matches nothing: pass about 9 times in 10.
   - Buying every single card is also wrong (2.6 points).
2. **Stop buying once you are down.** Even a card you could lay off comes with
   a penalty card. (About 3 points, measured on an earlier version.)
3. **Choose which sets to lay (3.6 points).** Don't lay the first two you see.
   Lay the two that leave the fewest points in your hand after lay-offs. High
   sets usually go first, and wilds should not be spent on a pair if you have
   two natural sets.
4. **Hold cards that match sets already on the table (2 points).** They lay off
   the moment you go down.
5. **Dump points, faster as danger rises (1.8 points).** Between two equally
   useless cards, throw the expensive one. Care more about this when players
   are down, and most when someone has three cards or fewer.
6. **Count your pairs' chances (1.7 points).** A pair whose other copies are
   already on the table or in the discard pile is nearly worthless. Every rank
   has 8 copies except the 2s, which have only 4 natural (red) ones.
7. **Take the discard only when it beats an average card from the deck.**
   Matching a pair: usually. Matching a single: a bit under half the time.
   Once down, take it only if you can lay it off.

## Results

Fresh deals that were never used for tuning. Lower scores are better.

| Table | Expert's average | Others' average |
| --- | --- | --- |
| Expert vs 5 `structured` (old best) | 17.8 | 26.5 |
| Expert vs 5 `greedy` | 16.9 | 41.7 |
| Expert vs 5 `progress` | 18.4 | 47.2 |
| 3 experts vs 3 `structured` | 19.9 | 29.7 |

With one expert, two `structured`, two `greedy` and one `progress` at the
table, the expert has the lowest total over six rounds 47% of the time (an even
share is 17%). This replays round 1 six times, since later rounds do not exist
in the code yet. The expert goes out first only slightly more than its share
(18%); it wins by being caught with fewer points.

A few games in 10,000 never finish and are left out of the averages.

## Ideas that did not earn their place

- **Not feeding the next player** (avoiding discards they could lay off, or
  ranks they picked up): no measurable difference.
- **Extra credit for spare wilds, or for lone cards with many copies left:** no
  measurable difference.
- **Refusing to be the first to go down while holding dead cards:** gains about
  0.7 points if nobody else does it, but if the whole table does it, the player
  who goes down at once gains 1.2. Left out because it can be exploited. It may
  still be worth a try against people who always go down immediately.

## What the self-play network does differently

`rummy_v2/models/selfplay_v1.pt` learned by playing itself, without seeing the
rules above, and beats them by about 4 points a round. These are its habits
over 4,000 games against copies of itself, next to what the rules would have
done in the same spots. They describe how it plays; we have not measured what
each habit is worth on its own.

- **It always takes a discard that matches a pair.** The rules do so 80-85% of
  the time.
- **It saves its buys.** While nobody is down it almost never buys a card that
  matches nothing (1%; rules 21%), and buys a match for a single card 40% of
  the time (rules 69%).
- **With two wilds in hand it nearly stops buying** (about 9% of the time even
  for a card that matches). It is already close to going down.
- **It sometimes waits to go down.** If someone is already down, it goes down at
  once. If nobody is, it waits about a quarter of the time: rarely with no wilds
  (3%), about half the time with two.
- **It throws red 2s early.** Only four exist, so they rarely become a set. The
  rules keep them because they are cheap.
- **Before going down it often throws ranks that are already on the table**
  (70% of the time it could; rules 24%). This goes against rule 4.

| Table | Network's average | Others' average |
| --- | --- | --- |
| Network vs 5 experts | 21.9 | 25.9 |
| Network vs 5 `structured` | 15.8 | 27.0 |
| Network vs 5 `greedy` | 15.4 | 42.4 |
| Network vs 5 `progress` | 16.5 | 48.1 |
| 3 networks vs 3 experts | 23.5 | 27.5 |

Against five experts it has the lowest total over six rounds 26% of the time (an
even share is 17%). To look for weaknesses we trained a second network for 33
minutes with the single goal of beating five frozen copies of it. That gained
about 1 point a round (26.0 against 26.9), so no large hole turned up, though
longer training could find one.

## Limits

Neither player is a proven optimum. The expert only looks one card
ahead, and both were only tested against other bots, not people. A second tuning
pass of the expert's numbers found nothing better.

## Reproduce

```bash
python -m rummy_v2.arena --policies expert,structured,structured,structured,structured,structured --n-games 10000 --seed 60000000
python -m rummy_v2.arena --policies net:rummy_v2/models/selfplay_v1.pt,expert,expert,expert,expert,expert --n-games 12000 --seed 100000000
python -m rummy_v2.tune --generations 10
python -m rummy_v2.fast.selfplay --run my_run --hours 1.6
```
