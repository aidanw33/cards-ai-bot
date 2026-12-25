// Batched Speed Rummy (round 1) simulator for self-play training.
//
// The Python engine (rummy_v2/engine.py) stays the reference implementation;
// tests/test_fast_sim.py replays games through both and compares everything.
//
// Suits never matter in round 1, so a card is just a "bucket": 0 = wild,
// 1..13 = ranks 2..A (the same buckets as rummy_v2.env.card_to_rank_idx).
//
// Two things are automated because the alternative is never better:
//   * lay-offs: a player who is down lays off everything they can, keeping one
//     card for the mandatory discard;
//   * forced decisions (one legal action) are skipped when skip_forced is set.
// Going down is NOT automated: which sets to lay, and whether to, is a choice.

#include <cstdint>
#include <cstring>
#include <utility>
#include <vector>

namespace {

constexpr int P = 6, B = 14, DECK = 108, HAND = 11, MAX_BUYS = 3, MAX_WILDS = 2;

// Actions. Keep in sync with rummy_v2/fast/layout.py.
constexpr int A_DECK = 0, A_TAKE = 1, A_BUY = 2, A_PASS = 3, A_DISCARD = 4,
              A_MELD = 18, NUM_ACTIONS = 57;
// Observation: B tokens of RANK_F features, then GLOBAL_F features. EXTRA is
// the opponents' true hands and is only ever shown to the training critic.
constexpr int RANK_F = 20, GLOBAL_F = 34, OBS = B * RANK_F + GLOBAL_F,
              EXTRA = B * (P - 1);

enum Phase { DRAW, CASCADE, POST, OVER };

int points(int b) { return b == 0 || b == 13 ? 20 : (b <= 6 ? 5 : 10); }
int copies(int b) { return b == 0 ? 8 : (b == 1 ? 4 : 8); }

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

struct Game {
  int8_t hand[P][B], known[P][B], tossed[P][B];
  int8_t size[P], buys[P], pile_rank[P][2], pile_wilds[P][2];
  bool down[P];
  uint8_t draw[DECK], disc[DECK];
  int n_draw, n_disc, active, offer, phase, pending, winner, steps, discards;
  bool truncated;
};

struct Batch {
  std::vector<Game> games;
  Rng rng;
  bool skip_forced, no_shuffle;
  int max_steps;
};

void shuffle(uint8_t* a, int n, Rng& rng) {
  for (int i = n - 1; i > 0; --i) std::swap(a[i], a[rng.below(i + 1)]);
}

// `deck` is in deal order: 11 cards per seat, the starter, then the draw pile
// bottom to top. Seat 0 always starts; callers rotate who sits there.
void deal(Game& g, const uint8_t* deck) {
  std::memset(&g, 0, sizeof g);
  for (int p = 0; p < P; ++p) {
    for (int i = 0; i < HAND; ++i) g.hand[p][deck[p * HAND + i]]++;
    g.size[p] = HAND;
  }
  g.disc[g.n_disc++] = deck[P * HAND];
  for (int i = P * HAND + 1; i < DECK; ++i) g.draw[g.n_draw++] = deck[i];
  g.phase = DRAW;
  g.pending = -1;
  g.winner = -1;
}

void deal_random(Game& g, Rng& rng) {
  uint8_t deck[DECK];
  int n = 0;
  for (int b = 0; b < B; ++b)
    for (int i = 0; i < copies(b); ++i) deck[n++] = b;
  shuffle(deck, DECK, rng);
  deal(g, deck);
}

int8_t less_one(int8_t x) { return x > 0 ? x - 1 : 0; }

void give(Game& g, int p, int b) { g.hand[p][b]++; g.size[p]++; }
void remove(Game& g, int p, int b) {
  g.hand[p][b]--;
  g.size[p]--;
  g.known[p][b] = less_one(g.known[p][b]);
}

// Returns the drawn bucket, or -1 when both piles are empty.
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

void lay_off(Game& g) {
  const int p = g.active;
  if (!g.down[p]) return;
  for (int o = 0; o < P; ++o) {
    if (!g.down[o]) continue;
    for (int k = 0; k < 2; ++k)
      while (g.size[p] >= 2 && g.hand[p][g.pile_rank[o][k]] > 0)
        remove(g, p, g.pile_rank[o][k]);
  }
  for (int i = 0; i < P; ++i) {
    const int o = (p + i) % P;
    if (!g.down[o]) continue;
    for (int k = 0; k < 2; ++k)
      while (g.size[p] >= 2 && g.hand[p][0] > 0 && g.pile_wilds[o][k] < MAX_WILDS) {
        remove(g, p, 0);
        g.pile_wilds[o][k]++;
      }
  }
}

void active_draws(Game& g, Batch& s) {
  const int b = take_deck(g, s);
  if (b < 0) return truncate(g);
  give(g, g.active, b);
  g.phase = POST;
  lay_off(g);
}

void advance_cascade(Game& g, Batch& s, int after) {
  if (g.n_disc > 0)
    for (int c = (after + 1) % P; c != g.active; c = (c + 1) % P)
      if (g.buys[c] < MAX_BUYS) {
        g.offer = c;
        g.phase = CASCADE;
        return;
      }
  active_draws(g, s);
}

// Meld m = (rank - 1) * 3 + wilds, wilds in {0, 1, 2}.
bool meld_fits(const int8_t* hand, int m) {
  const int w = m % 3;
  return hand[m / 3 + 1] >= 3 - w && hand[0] >= w;
}
void take_meld(int8_t* hand, int m, int sign) {
  hand[m / 3 + 1] -= sign * (3 - m % 3);
  hand[0] -= sign * (m % 3);
}

int legal(Game& g, uint8_t* mask) {
  std::memset(mask, 0, NUM_ACTIONS);
  int n = 0;
  auto add = [&](int a) { mask[a] = 1; ++n; };
  if (g.phase == DRAW) {
    add(A_DECK);
    if (g.n_disc) add(A_TAKE);
  } else if (g.phase == CASCADE) {
    add(A_PASS);
    if (g.n_disc && g.buys[g.offer] < MAX_BUYS) add(A_BUY);
  } else if (g.phase == POST) {
    int8_t* h = g.hand[g.active];
    if (g.pending >= 0) {  // second set; ordered so each pair has one spelling
      take_meld(h, g.pending, 1);
      for (int m = g.pending; m < 39; ++m)
        if (meld_fits(h, m)) add(A_MELD + m);
      take_meld(h, g.pending, -1);
      return n;
    }
    for (int b = 0; b < B; ++b)
      if (h[b]) add(A_DISCARD + b);
    if (!g.down[g.active])
      for (int m = 0; m < 39; ++m) {
        if (!meld_fits(h, m)) continue;
        take_meld(h, m, 1);
        bool ok = false;
        for (int k = m; k < 39 && !ok; ++k) ok = meld_fits(h, k);
        take_meld(h, m, -1);
        if (ok) add(A_MELD + m);
      }
  }
  return n;
}

void apply(Game& g, Batch& s, int a) {
  if (++g.steps > s.max_steps) return truncate(g);
  const int p = g.active;
  if (a == A_DECK) {
    advance_cascade(g, s, p);
  } else if (a == A_TAKE) {
    const int b = g.disc[--g.n_disc];
    give(g, p, b);
    g.known[p][b]++;
    g.phase = POST;
    lay_off(g);
  } else if (a == A_BUY) {
    const int q = g.offer, b = g.disc[--g.n_disc];
    give(g, q, b);
    g.known[q][b]++;
    const int extra = take_deck(g, s);
    if (extra < 0) return truncate(g);
    give(g, q, extra);
    if (++g.buys[q] >= MAX_BUYS || g.n_disc == 0) advance_cascade(g, s, q);
  } else if (a == A_PASS) {
    advance_cascade(g, s, g.offer);
  } else if (a < A_MELD) {
    const int b = a - A_DISCARD;
    remove(g, p, b);
    g.tossed[p][b]++;
    g.disc[g.n_disc++] = b;
    g.discards++;
    if (g.size[p] == 0) {
      g.winner = p;
      g.phase = OVER;
    } else {
      g.active = (p + 1) % P;
      g.phase = DRAW;
    }
  } else if (g.pending < 0) {
    g.pending = a - A_MELD;
  } else {
    const int sets[2] = {g.pending, a - A_MELD};
    for (int k = 0; k < 2; ++k) {
      const int r = sets[k] / 3 + 1, w = sets[k] % 3;
      for (int i = 0; i < 3 - w; ++i) remove(g, p, r);
      for (int i = 0; i < w; ++i) remove(g, p, 0);
      g.pile_rank[p][k] = r;
      g.pile_wilds[p][k] = w;
    }
    g.down[p] = true;
    g.pending = -1;
    lay_off(g);
  }
}

void settle(Game& g, Batch& s) {
  uint8_t mask[NUM_ACTIONS];
  while (s.skip_forced && g.phase != OVER && legal(g, mask) == 1)
    for (int a = 0; a < NUM_ACTIONS; ++a)
      if (mask[a]) { apply(g, s, a); break; }
}

int seat_to_act(const Game& g) { return g.phase == CASCADE ? g.offer : g.active; }

void encode(const Game& g, int8_t* obs, int8_t* extra) {
  const int v = seat_to_act(g);
  int seen[B] = {0}, in_disc[B] = {0}, open[B] = {0}, slots = 0;
  for (int i = 0; i < g.n_disc; ++i) in_disc[g.disc[i]]++;
  // Every card that is not in a hand or a pile the viewer can see is unseen;
  // count it directly from the hidden zones.
  for (int i = 0; i < g.n_draw; ++i) seen[g.draw[i]]++;
  for (int p = 0; p < P; ++p) {
    if (p != v) for (int b = 0; b < B; ++b) seen[b] += g.hand[p][b];
    if (g.down[p]) for (int k = 0; k < 2; ++k) {
      open[g.pile_rank[p][k]] = 1;
      slots += MAX_WILDS - g.pile_wilds[p][k];
    }
  }
  open[0] = slots;
  int pts = 0;
  for (int b = 0; b < B; ++b) {
    int8_t* f = obs + b * RANK_F;
    pts += g.hand[v][b] * points(b);
    f[0] = g.hand[v][b];
    f[1] = seen[b];
    f[2] = g.n_disc > 0 && g.disc[g.n_disc - 1] == b;
    f[3] = g.n_disc > 1 && g.disc[g.n_disc - 2] == b;
    f[4] = in_disc[b];
    f[5] = open[b];
    f[6] = points(b) / 5;
    f[7] = copies(b);
    f[8] = b == 0;
    f[9] = g.pending < 0 ? 0 : (b == 0 ? g.pending % 3 : (b == g.pending / 3 + 1 ? 3 - g.pending % 3 : 0));
    for (int i = 1; i < P; ++i) {
      const int o = (v + i) % P;
      f[9 + i] = g.known[o][b];
      f[14 + i] = g.tossed[o][b];
      extra[b * (P - 1) + i - 1] = g.hand[o][b];
    }
  }
  int8_t* f = obs + B * RANK_F;
  f[0] = g.phase == DRAW;
  f[1] = g.phase == CASCADE;
  f[2] = g.phase == POST && g.pending < 0;
  f[3] = g.phase == POST && g.pending >= 0;
  f[4] = g.down[v];
  f[5] = g.buys[v];
  f[6] = g.size[v];
  f[7] = pts / 5;
  f[8] = g.n_draw;
  f[9] = g.n_disc;
  f[10] = g.discards < 120 ? g.discards : 120;
  int n_down = 0;
  for (int i = 1; i < P; ++i) {
    const int o = (v + i) % P;
    f[10 + i] = g.size[o];
    f[15 + i] = g.down[o];
    f[20 + i] = g.buys[o];
    f[25 + i] = o == g.active;
    n_down += g.down[o];
  }
  f[31] = n_down;
  int low = 127;
  for (int i = 1; i < P; ++i) low = low < g.size[(v + i) % P] ? low : g.size[(v + i) % P];
  f[32] = low;
  f[33] = v == g.active;
}

}  // namespace

extern "C" {

Batch* sim_new(int n, uint64_t seed, int skip_forced, int no_shuffle, int max_steps) {
  auto* s = new Batch{std::vector<Game>(n), Rng{seed}, skip_forced != 0, no_shuffle != 0, max_steps};
  for (auto& g : s->games) { deal_random(g, s->rng); settle(g, *s); }
  return s;
}

void sim_free(Batch* s) { delete s; }

void sim_load(Batch* s, int i, const uint8_t* deck) {
  deal(s->games[i], deck);
  settle(s->games[i], *s);
}

void sim_observe(Batch* s, int8_t* obs, int8_t* extra, uint8_t* mask, int32_t* seat) {
  const int n = static_cast<int>(s->games.size());
#pragma omp parallel for schedule(static)
  for (int i = 0; i < n; ++i) {
    encode(s->games[i], obs + static_cast<size_t>(i) * OBS, extra + static_cast<size_t>(i) * EXTRA);
    legal(s->games[i], mask + static_cast<size_t>(i) * NUM_ACTIONS);
    seat[i] = seat_to_act(s->games[i]);
  }
}

// done: 0 = running, 1 = someone went out, 2 = truncated. Finished games
// report final hand points per seat, then are re-dealt if `redeal`.
// Returns the number of illegal actions, which are ignored.
int sim_step(Batch* s, const int32_t* action, uint8_t* done, int32_t* score, int redeal) {
  int bad = 0;
  uint8_t mask[NUM_ACTIONS];
  for (size_t i = 0; i < s->games.size(); ++i) {
    Game& g = s->games[i];
    done[i] = 0;
    if (g.phase == OVER) continue;
    legal(g, mask);
    if (action[i] < 0 || action[i] >= NUM_ACTIONS || !mask[action[i]]) { ++bad; continue; }
    apply(g, *s, action[i]);
    settle(g, *s);
    if (g.phase != OVER) continue;
    done[i] = g.truncated ? 2 : 1;
    for (int p = 0; p < P; ++p) {
      int pts = 0;
      for (int b = 0; b < B; ++b) pts += g.hand[p][b] * points(b);
      score[i * P + p] = pts;
    }
    if (redeal) { deal_random(g, s->rng); settle(g, *s); }
  }
  return bad;
}

void sim_sizes(int32_t* out) {
  out[0] = RANK_F; out[1] = GLOBAL_F; out[2] = OBS; out[3] = EXTRA; out[4] = NUM_ACTIONS;
}

}  // extern "C"
