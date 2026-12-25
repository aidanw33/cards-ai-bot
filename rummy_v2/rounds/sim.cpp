// Batched simulator for full six-round Speed Rummy games.
//
// The Python engine is the reference; tests/test_rounds_sim.py replays games
// through both. Cards, actions and observations are described in layout.py.
//
// Automated, as in the round-1 simulator: lay-offs (always made, naturals
// first) and decisions with a single legal action. Going down is a choice: the
// player picks runs, then sets, one meld at a time.

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <utility>
#include <vector>

namespace {

constexpr int P = 6, C = 53, DECK = 108, MAX_WILDS = 2, ROUNDS = 6, SET = 3, RUN = 4;
constexpr int A_DECK = 0, A_TAKE = 1, A_BUY = 2, A_PASS = 3, A_DISCARD = 4, A_SET = 57,
              A_RUN = 96, NUM_SETS = 39, NUM_RUNS = 44, NUM_ACTIONS = 140;
constexpr int CARD_F = 15, RANK_PART = 13, GLOBAL_F = 50,
              OBS = C * CARD_F + RANK_PART + GLOBAL_F, EXTRA = C * (P - 1);

enum Phase { DRAW, CASCADE, POST, OVER };

struct Rules { int32_t sets, runs, hand, buys, ace_low, ace_high, must_discard; };

// Card id of `suit` at run position 1..14, where 1 and 14 are both the ace.
int card_at(int suit, int pos) { return 1 + 13 * suit + (pos == 1 ? 12 : pos - 2); }
int rank_of(int c) { return (c - 1) % 13; }  // 0..12 for 2..A
int suit_of(int c) { return (c - 1) / 13; }
int points(int c) {
  if (c == 0) return 20;
  const int r = rank_of(c);
  return r == 12 ? 20 : (r <= 5 ? 5 : 10);
}
int copies(int c) { return c == 0 ? 8 : (rank_of(c) == 0 && (suit_of(c) == 0 || suit_of(c) == 3) ? 0 : 2); }

struct Rng {  // splitmix64
  uint64_t s;
  uint64_t next() {
    uint64_t z = (s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
  }
  int below(int n) { return static_cast<int>((static_cast<__uint128_t>(next()) * n) >> 64); }
};

struct Pile { int8_t is_run, suit, rank, low, high, wilds; };

struct Game {
  // Whole match
  int round;  // 0..5
  int32_t totals[P];
  // This round
  int8_t hand[P][C], known[P][C], tossed[P][C];
  int8_t size[P], buys[P], n_piles[P];
  Pile piles[P][3];
  uint8_t draw[DECK], disc[DECK];
  int n_draw, n_disc, active, offer, phase, steps, discards;
  int need_sets, need_runs, last_set, last_run;  // while laying down
  bool laying, truncated;
  Pile laid[3];
  int n_laid;
};

struct Batch {
  std::vector<Game> games;
  Rules rules[ROUNDS];
  Rng rng;
  bool skip_forced, no_shuffle;
  int max_steps;
};

void shuffle(uint8_t* a, int n, Rng& rng) {
  for (int i = n - 1; i > 0; --i) std::swap(a[i], a[rng.below(i + 1)]);
}

// Starts round g.round. `deck` is in deal order: each seat's hand in turn, the
// starter, then the draw pile bottom to top.
void deal(Game& g, Batch& s, const uint8_t* deck) {
  const int round = g.round;
  int32_t totals[P];
  std::memcpy(totals, g.totals, sizeof totals);
  std::memset(&g, 0, sizeof g);
  g.round = round;
  std::memcpy(g.totals, totals, sizeof totals);
  const Rules& r = s.rules[round];
  int k = 0;
  for (int p = 0; p < P; ++p) {
    for (int i = 0; i < r.hand; ++i) g.hand[p][deck[k++]]++;
    g.size[p] = r.hand;
  }
  g.disc[g.n_disc++] = deck[k++];
  while (k < DECK) g.draw[g.n_draw++] = deck[k++];
  g.phase = DRAW;
  g.active = round % P;  // the deal moves one seat a round
  g.need_sets = r.sets;
  g.need_runs = r.runs;
}

void deal_random(Game& g, Batch& s) {
  uint8_t deck[DECK];
  int n = 0;
  for (int c = 0; c < C; ++c)
    for (int i = 0; i < copies(c); ++i) deck[n++] = c;
  shuffle(deck, DECK, s.rng);
  deal(g, s, deck);
}

void give(Game& g, int p, int c) { g.hand[p][c]++; g.size[p]++; }
void remove(Game& g, int p, int c) {
  g.hand[p][c]--;
  g.size[p]--;
  if (g.known[p][c] > 0) g.known[p][c]--;
}

int take_deck(Game& g, Batch& s) {
  if (g.n_draw == 0) {
    if (g.n_disc == 0) return -1;
    std::memcpy(g.draw, g.disc, g.n_disc);
    g.n_draw = g.n_disc;
    g.n_disc = 0;
    if (!s.no_shuffle) shuffle(g.draw, g.n_draw, s.rng);
  }
  return g.draw[--g.n_draw];
}

void truncate(Game& g) { g.truncated = true; g.phase = OVER; }

bool in_range(const Rules& r, int pos) { return pos >= (r.ace_low ? 1 : 2) && pos <= (r.ace_high ? 14 : 13); }

bool has_at(const int8_t* hand, const Rules& r, int suit, int pos) {
  return in_range(r, pos) && hand[card_at(suit, pos)] > 0;
}

// One natural lay-off, if any. Seats in order, then their piles; on a run the
// low end is tried first.
bool lay_natural(Game& g, const Rules& r) {
  const int p = g.active;
  int8_t* h = g.hand[p];
  for (int o = 0; o < P; ++o)
    for (int k = 0; k < g.n_piles[o]; ++k) {
      Pile& q = g.piles[o][k];
      if (!q.is_run) {
        for (int su = 0; su < 4; ++su) {
          const int c = 1 + 13 * su + q.rank;
          if (h[c]) { remove(g, p, c); return true; }
        }
      } else if (has_at(h, r, q.suit, q.low - 1)) {
        remove(g, p, card_at(q.suit, --q.low));
        return true;
      } else if (has_at(h, r, q.suit, q.high + 1)) {
        remove(g, p, card_at(q.suit, ++q.high));
        return true;
      }
    }
  return false;
}

// One wild lay-off. Prefers a spot that lets a natural card follow it; else the
// first spot found, starting from the player's own piles.
bool lay_wild(Game& g, const Rules& r) {
  const int p = g.active;
  int8_t* h = g.hand[p];
  if (!h[0]) return false;
  Pile* best = nullptr;
  int best_end = 0;  // 0 = set, 1 = high end, -1 = low end
  for (int i = 0; i < P; ++i) {
    const int o = (p + i) % P;
    for (int k = 0; k < g.n_piles[o]; ++k) {
      Pile& q = g.piles[o][k];
      if (q.wilds >= MAX_WILDS) continue;
      if (!q.is_run) {
        if (!best) best = &q, best_end = 0;
        continue;
      }
      for (int end : {1, -1}) {
        const int pos = end > 0 ? q.high + 1 : q.low - 1;
        if (!in_range(r, pos)) continue;
        if (has_at(h, r, q.suit, pos + end)) {
          best = &q, best_end = end;
          goto place;
        }
        if (!best) best = &q, best_end = end;
      }
    }
  }
  if (!best) return false;
place:
  remove(g, p, 0);
  best->wilds++;
  if (best_end > 0) best->high++;
  if (best_end < 0) best->low--;
  return true;
}

void lay_off(Game& g, Batch& s) {
  const Rules& r = s.rules[g.round];
  const int p = g.active;
  if (!g.n_piles[p]) return;
  while (g.size[p] > r.must_discard && (lay_natural(g, r) || lay_wild(g, r))) {}
  if (g.size[p] == 0) g.phase = OVER;
}

void active_draws(Game& g, Batch& s) {
  const int c = take_deck(g, s);
  if (c < 0) return truncate(g);
  give(g, g.active, c);
  g.phase = POST;
  lay_off(g, s);
}

void advance_cascade(Game& g, Batch& s, int after) {
  if (g.n_disc > 0)
    for (int c = (after + 1) % P; c != g.active; c = (c + 1) % P)
      if (g.buys[c] < s.rules[g.round].buys) {
        g.offer = c;
        g.phase = CASCADE;
        return;
      }
  active_draws(g, s);
}

// --- Melds. `take_*` edits a hand and reports whether the meld was there. ---

bool take_run(int8_t* h, const Rules& r, int m, int* used = nullptr) {
  const int suit = m / 11, low = m % 11 + 1;
  if (!in_range(r, low) || !in_range(r, low + RUN - 1)) return false;
  int wilds = 0;
  for (int i = 0; i < RUN; ++i) wilds += h[card_at(suit, low + i)] == 0;
  if (wilds > MAX_WILDS || wilds > h[0]) return false;
  for (int i = 0; i < RUN; ++i) {
    int8_t& n = h[card_at(suit, low + i)];
    if (n) n--;
  }
  h[0] -= wilds;
  if (used) *used = wilds;
  return true;
}

int neighbours(const int8_t* h, int c) {
  const int suit = suit_of(c), rank = rank_of(c);
  int n = 0;
  for (int r = 0; r < 13; ++r) {
    const int o = 1 + 13 * suit + r;
    if (!h[o]) continue;
    // Positions: rank r sits at r + 2, and the ace also at 1.
    int d = std::abs(r - rank);
    if (r == 12 && rank != 12) d = d < rank + 1 ? d : rank + 1;
    if (rank == 12 && r != 12) d = d < r + 1 ? d : r + 1;
    if (d > 0 && d < RUN) n += h[o];
  }
  return n;
}

// Uses the cards with the fewest suited neighbours; ties go to the lowest id.
bool take_set(int8_t* h, int m) {
  const int rank = m / 3, wilds = m % 3;
  int have = 0;
  for (int su = 0; su < 4; ++su) have += h[1 + 13 * su + rank];
  if (have < SET - wilds || h[0] < wilds) return false;
  int score[4];
  for (int su = 0; su < 4; ++su) {
    const int c = 1 + 13 * su + rank;
    score[su] = h[c] ? neighbours(h, c) : 1 << 20;
  }
  for (int i = 0; i < SET - wilds; ++i) {
    int pick = -1;
    for (int su = 0; su < 4; ++su)
      if (h[1 + 13 * su + rank] && (pick < 0 || score[su] < score[pick])) pick = su;
    h[1 + 13 * pick + rank]--;
  }
  h[0] -= wilds;
  return true;
}

bool sets_fit(const int8_t* h, int need, int first) {
  if (need == 0) return true;
  int have[13];
  for (int r = 0; r < 13; ++r) have[r] = h[1 + r] + h[14 + r] + h[27 + r] + h[40 + r];
  for (int m = first; m < NUM_SETS; ++m) {
    const int n = SET - m % 3, w = m % 3;
    if (have[m / 3] < n || h[0] < w) continue;
    if (need == 1) return true;
    // need == 2: suits no longer matter, only counts.
    for (int k = m; k < NUM_SETS; ++k)
      if (have[k / 3] - (k / 3 == m / 3 ? n : 0) >= SET - k % 3 && h[0] - w >= k % 3) return true;
  }
  return false;
}

bool runs_fit(const int8_t* h, const Rules& r, int need, int first, int sets) {
  if (need == 0) return sets_fit(h, sets, 0);
  for (int m = first; m < NUM_RUNS; ++m) {
    int8_t rest[C];
    std::memcpy(rest, h, C);
    if (take_run(rest, r, m) && runs_fit(rest, r, need - 1, m, sets)) return true;
  }
  return false;
}

int legal(const Game& g, const Batch& s, uint8_t* mask) {
  std::memset(mask, 0, NUM_ACTIONS);
  const Rules& r = s.rules[g.round];
  int n = 0;
  auto add = [&](int a) { mask[a] = 1; ++n; };
  if (g.phase == DRAW) {
    add(A_DECK);
    if (g.n_disc) add(A_TAKE);
  } else if (g.phase == CASCADE) {
    add(A_PASS);
    if (g.n_disc && g.buys[g.offer] < r.buys) add(A_BUY);
  } else if (g.phase == POST) {
    const int p = g.active;
    const int8_t* h = g.hand[p];
    if (!g.laying)
      for (int c = 0; c < C; ++c)
        if (h[c]) add(A_DISCARD + c);
    const int cards = r.sets * SET + r.runs * RUN;
    if (g.n_piles[p] || (!g.laying && g.size[p] < cards + r.must_discard)) return n;
    if (g.need_runs) {
      for (int m = g.last_run; m < NUM_RUNS; ++m) {
        int8_t rest[C];
        std::memcpy(rest, h, C);
        if (take_run(rest, r, m) && runs_fit(rest, r, g.need_runs - 1, m, g.need_sets)) add(A_RUN + m);
      }
    } else {
      for (int m = g.last_set; m < NUM_SETS; ++m) {
        int8_t rest[C];
        std::memcpy(rest, h, C);
        if (take_set(rest, m) && sets_fit(rest, g.need_sets - 1, m)) add(A_SET + m);
      }
    }
  }
  return n;
}

// Takes one meld out of the hand. When it is the last one, all go on the table.
void lay_meld(Game& g, Batch& s, int a) {
  const Rules& r = s.rules[g.round];
  const int p = g.active;
  int8_t before[C];
  std::memcpy(before, g.hand[p], C);
  Pile q{};
  if (a >= A_RUN) {
    const int m = a - A_RUN;
    int wilds = 0;
    take_run(g.hand[p], r, m, &wilds);
    q = Pile{1, static_cast<int8_t>(m / 11), 0, static_cast<int8_t>(m % 11 + 1),
             static_cast<int8_t>(m % 11 + RUN), static_cast<int8_t>(wilds)};
    g.need_runs--;
    g.last_run = m;
  } else {
    const int m = a - A_SET;
    take_set(g.hand[p], m);
    q = Pile{0, 0, static_cast<int8_t>(m / 3), 0, 0, static_cast<int8_t>(m % 3)};
    g.need_sets--;
    g.last_set = m;
  }
  for (int c = 0; c < C; ++c)
    for (int i = g.hand[p][c]; i < before[c]; ++i) {
      g.size[p]--;
      if (g.known[p][c] > 0) g.known[p][c]--;
    }
  g.laying = true;
  g.laid[g.n_laid++] = q;
  if (g.need_runs || g.need_sets) return;
  // Sets are listed before runs, as in the engine.
  for (int want = 0; want < 2; ++want)
    for (int i = 0; i < g.n_laid; ++i)
      if (g.laid[i].is_run == want) g.piles[p][g.n_piles[p]++] = g.laid[i];
  g.laying = false;
  g.n_laid = g.last_run = g.last_set = 0;
  g.need_sets = r.sets;
  g.need_runs = r.runs;
  if (g.size[p] == 0) g.phase = OVER;
  else lay_off(g, s);
}

void apply(Game& g, Batch& s, int a) {
  if (++g.steps > s.max_steps) return truncate(g);
  const int p = g.active;
  if (a == A_DECK) {
    advance_cascade(g, s, p);
  } else if (a == A_TAKE) {
    const int c = g.disc[--g.n_disc];
    give(g, p, c);
    g.known[p][c]++;
    g.phase = POST;
    lay_off(g, s);
  } else if (a == A_BUY) {
    const int q = g.offer, c = g.disc[--g.n_disc];
    give(g, q, c);
    g.known[q][c]++;
    const int extra = take_deck(g, s);
    if (extra < 0) return truncate(g);
    give(g, q, extra);
    if (++g.buys[q] >= s.rules[g.round].buys || g.n_disc == 0) advance_cascade(g, s, q);
  } else if (a == A_PASS) {
    advance_cascade(g, s, g.offer);
  } else if (a < A_SET) {
    const int c = a - A_DISCARD;
    remove(g, p, c);
    g.tossed[p][c]++;
    g.disc[g.n_disc++] = c;
    g.discards++;
    if (g.size[p] == 0) {
      g.phase = OVER;
    } else {
      g.active = (p + 1) % P;
      g.phase = DRAW;
    }
  } else {
    lay_meld(g, s, a);
  }
}

void settle(Game& g, Batch& s) {
  uint8_t mask[NUM_ACTIONS];
  while (s.skip_forced && g.phase != OVER && legal(g, s, mask) == 1)
    for (int a = 0; a < NUM_ACTIONS; ++a)
      if (mask[a]) { apply(g, s, a); break; }
}

int seat_to_act(const Game& g) { return g.phase == CASCADE ? g.offer : g.active; }
int clip(int x) { return x < -127 ? -127 : (x > 127 ? 127 : x); }

void encode(const Game& g, const Batch& s, int8_t* obs, int8_t* extra) {
  const Rules& r = s.rules[g.round];
  const int v = seat_to_act(g);
  int unseen[C] = {0};
  for (int i = 0; i < g.n_draw; ++i) unseen[g.draw[i]]++;
  uint8_t can_lay[C] = {0}, set_open[13] = {0};
  int slots = 0, n_down = 0;
  for (int p = 0; p < P; ++p) {
    if (p != v) for (int c = 0; c < C; ++c) unseen[c] += g.hand[p][c];
    n_down += p != v && g.n_piles[p] > 0;
    for (int k = 0; k < g.n_piles[p]; ++k) {
      const Pile& q = g.piles[p][k];
      slots += MAX_WILDS - q.wilds;
      if (!q.is_run) {
        set_open[q.rank] = 1;
        for (int su = 0; su < 4; ++su) can_lay[1 + 13 * su + q.rank] = 1;
      } else {
        if (in_range(r, q.low - 1)) can_lay[card_at(q.suit, q.low - 1)] = 1;
        if (in_range(r, q.high + 1)) can_lay[card_at(q.suit, q.high + 1)] = 1;
      }
    }
  }
  can_lay[0] = slots > 0;
  for (int c : {1, 40}) can_lay[c] = 0;  // black twos do not exist as naturals
  int pts = 0;
  for (int c = 0; c < C; ++c) {
    int8_t* f = obs + c * CARD_F;
    pts += g.hand[v][c] * points(c);
    f[0] = g.hand[v][c];
    f[1] = unseen[c];
    f[2] = g.n_disc > 0 && g.disc[g.n_disc - 1] == c;
    f[3] = g.n_disc > 1 && g.disc[g.n_disc - 2] == c;
    f[4] = can_lay[c];
    for (int i = 1; i < P; ++i) {
      const int o = (v + i) % P;
      f[4 + i] = g.known[o][c];
      f[9 + i] = g.tossed[o][c];
      extra[c * (P - 1) + i - 1] = g.hand[o][c];
    }
  }
  std::memcpy(obs + C * CARD_F, set_open, 13);
  int8_t* f = obs + C * CARD_F + RANK_PART;
  f[0] = g.phase == DRAW;
  f[1] = g.phase == CASCADE;
  f[2] = g.phase == POST && !g.laying;
  f[3] = g.phase == POST && g.laying;
  for (int i = 0; i < ROUNDS; ++i) f[4 + i] = g.round == i;
  const bool mine = g.laying;  // only the active player can be mid-way
  f[10] = mine ? g.need_sets : (g.n_piles[v] ? 0 : r.sets);
  f[11] = mine ? g.need_runs : (g.n_piles[v] ? 0 : r.runs);
  f[12] = g.n_piles[v] > 0;
  f[13] = r.buys - g.buys[v];
  f[14] = g.size[v];
  f[15] = clip(pts / 5);
  f[16] = g.n_draw;
  f[17] = g.n_disc;
  f[18] = g.discards < 120 ? g.discards : 120;
  int low = 127, ahead = 0;
  for (int i = 1; i < P; ++i) {
    const int o = (v + i) % P;
    f[18 + i] = g.size[o];
    f[23 + i] = g.n_piles[o] > 0;
    f[28 + i] = r.buys - g.buys[o];
    f[33 + i] = o == g.active;
    f[38 + i] = clip((g.totals[o] - g.totals[v]) / 5);
    low = low < g.size[o] ? low : g.size[o];
    ahead += g.totals[o] < g.totals[v];
  }
  f[44] = n_down;
  f[45] = low;
  f[46] = v == g.active;
  f[47] = ahead;
  f[48] = slots;
  f[49] = r.must_discard;
}

void new_match(Game& g, Batch& s) {
  std::memset(g.totals, 0, sizeof g.totals);
  g.round = 0;
  deal_random(g, s);
  settle(g, s);
}

}  // namespace

extern "C" {

// `rules` is 6 x 7 int32, one Rules struct per round. With `stagger`, game i
// opens in round i % 6 at level scores, so rounds are mixed from the start.
Batch* rounds_new(int n, uint64_t seed, const int32_t* rules, int skip_forced, int no_shuffle,
                  int max_steps, int stagger) {
  auto* s = new Batch{};
  s->games.resize(n);
  std::memcpy(s->rules, rules, sizeof s->rules);
  s->rng = Rng{seed};
  s->skip_forced = skip_forced;
  s->no_shuffle = no_shuffle;
  s->max_steps = max_steps;
  for (int i = 0; i < n; ++i) {
    Game& g = s->games[i];
    g.round = stagger ? i % ROUNDS : 0;
    deal_random(g, *s);
    settle(g, *s);
  }
  return s;
}

void rounds_free(Batch* s) { delete s; }

void rounds_load(Batch* s, int i, int round, const int32_t* totals, const uint8_t* deck) {
  Game& g = s->games[i];
  g.round = round;
  std::memcpy(g.totals, totals, sizeof g.totals);
  deal(g, *s, deck);
  settle(g, *s);
}

void rounds_observe(Batch* s, int8_t* obs, int8_t* extra, uint8_t* mask, int32_t* seat) {
  const int n = static_cast<int>(s->games.size());
#pragma omp parallel for schedule(static)
  for (int i = 0; i < n; ++i) {
    encode(s->games[i], *s, obs + static_cast<size_t>(i) * OBS, extra + static_cast<size_t>(i) * EXTRA);
    legal(s->games[i], *s, mask + static_cast<size_t>(i) * NUM_ACTIONS);
    seat[i] = seat_to_act(s->games[i]);
  }
}

// done: 0 = running, 1 = round over, 2 = round cut off. For finished rounds,
// `round` is its index, `score` its points and `total` the match totals
// including it. With `proceed`, the next round (or a new match) is dealt.
// Returns the number of illegal actions, which are ignored.
int rounds_step(Batch* s, const int32_t* action, uint8_t* done, int32_t* round, int32_t* score,
                int32_t* total, int proceed) {
  const int n = static_cast<int>(s->games.size());
  int bad = 0;
  for (int i = 0; i < n; ++i) {
    Game& g = s->games[i];
    done[i] = 0;
    if (g.phase == OVER) continue;
    uint8_t mask[NUM_ACTIONS];
    legal(g, *s, mask);
    if (action[i] < 0 || action[i] >= NUM_ACTIONS || !mask[action[i]]) { ++bad; continue; }
    apply(g, *s, action[i]);
    settle(g, *s);
    if (g.phase != OVER) continue;
    done[i] = g.truncated ? 2 : 1;
    round[i] = g.round;
    for (int p = 0; p < P; ++p) {
      int pts = 0;
      for (int c = 0; c < C; ++c) pts += g.hand[p][c] * points(c);
      score[i * P + p] = pts;
      g.totals[p] += pts;
      total[i * P + p] = g.totals[p];
    }
    if (!proceed) continue;
    if (g.round + 1 < ROUNDS) {
      g.round++;
      deal_random(g, *s);
      settle(g, *s);
    } else {
      new_match(g, *s);
    }
  }
  return bad;
}

void rounds_sizes(int32_t* out) {
  out[0] = CARD_F; out[1] = GLOBAL_F; out[2] = OBS; out[3] = EXTRA; out[4] = NUM_ACTIONS;
}

}  // extern "C"
