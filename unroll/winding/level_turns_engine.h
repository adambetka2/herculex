#define JOIN2(a, b) a##b
#define JOIN(a, b) JOIN2(a, b)
#define FN(name) JOIN(name, SUFFIX)

static void FN(spread)(Turns *s, int32_t end, int32_t level, int64_t seeds) {
    const int32_t *to = s->to, *F = s->first;
    int32_t *Q = s->queue, *d = s->d, *H = s->bhead, *X = s->bnext;
#if WIDE
    const __m512i back = _mm512_set1_epi32(TURNS_BACK);
#endif
    for (int32_t lo = 0;; level++) {
        if (seeds) {
            for (int32_t v = H[level], w; v >= 0; v = w) {
                w = X[v];
                seeds--;
                if (d[v] == level)
                    Q[end++] = v;
            }
            H[level] = -1;
        }
        if (lo == end && !seeds)
            break;
        int32_t l = level + 1;
#if WIDE
        const __m512i far = _mm512_set1_epi32(l);
#endif
        for (int32_t hi = end; lo < hi; lo++) {
            int32_t v = Q[lo];
            if (lo + 16 < end) {
                __builtin_prefetch(&F[Q[lo + 16]]);
                const int32_t *z = &to[F[Q[lo + 8]]];
                __builtin_prefetch(z);
                __builtin_prefetch(z + 12);
            }
#if WIDE
            for (int32_t e = F[v], z = F[v + 1]; e < z; e += 16) {
                __mmask16 m = z - e >= 16 ? 0xffff : (__mmask16)((1u << (z - e)) - 1);
                __m512i T = _mm512_maskz_loadu_epi32(m, to + e);
                m = _mm512_mask_test_epi32_mask(m, T, back);
                T = _mm512_srli_epi32(T, 2);
                m = _mm512_mask_cmpgt_epi32_mask(
                    m, _mm512_mask_i32gather_epi32(back, m, T, d, 4), far);
                if (!m)
                    continue;
                int32_t found[16];
                _mm512_storeu_si512(found, _mm512_maskz_compress_epi32(m, T));
                for (int i = 0, c = __builtin_popcount(m); i < c; i++) {
                    int32_t w = found[i], o = d[w], ok = o > l;
                    Q[end] = w;
                    end += ok;
                    d[w] = ok ? l : o;
                }
            }
#else
            for (int32_t e = F[v]; e < F[v + 1]; e++) {
                int32_t w = to[e] >> 2, o = d[w], ok = (to[e] & TURNS_BACK) & (o > l);
                Q[end] = w;
                end += ok;
                d[w] = ok ? l : o;
            }
#endif
        }
    }
}

static void FN(look)(Turns *s) {
    double t0 = turns_clock();
    int32_t n = s->n, *Q = s->queue, *d = s->d, end = 0;
    for (int32_t i = 0; i < n; i++)
        d[i] = n;
    for (int32_t i = 0; i < n; i++)
        if (s->ex[i] < 0) {
            d[i] = 0;
            Q[end++] = i;
        }
    FN(spread)(s, end, 0, 0);
    s->looks++;
    s->t[0] += turns_clock() - t0;
}

static void FN(flow)(Turns *s) {
    int32_t *to = s->to, *cap = s->cap, *d = s->d, *cnt = s->count, *Q = s->ring;
    const int32_t *F = s->first, *sis = s->sis;
    int32_t n = s->n;
    int64_t *ex = s->ex;
    uint8_t *in = s->in;
    double limit = (double)F[n] / s->relook;
#if WIDE
    const __m512i there = _mm512_set1_epi32(TURNS_THERE), none = _mm512_set1_epi32(INT32_MAX);
#endif
    for (int again = 1; again;) {
        if (!s->fresh)
            FN(look)(s);
        s->fresh = 0;
        double t0 = turns_clock();
        int64_t work = 0;
        int32_t head = 0, tail = 0, held = 0;
        again = 0;
        memset(cnt, 0, ((size_t)n + 1) * sizeof(*cnt));
        for (int32_t i = 0; i < n; i++) {
            cnt[d[i]]++;
            in[i] = 0;
            if (ex[i] > 0 && d[i] < n) {
                Q[tail++] = i;
                held++;
                in[i] = 1;
            }
        }
        while (held) {
            int32_t u = Q[head];
            if (++head > n)
                head = 0;
            held--;
            in[u] = 0;
            if (held > 8 && head + 8 <= n) {
                int32_t a = Q[head + 7], b = F[Q[head + 3]];
                __builtin_prefetch(&F[a]);
                __builtin_prefetch(&ex[a]);
                __builtin_prefetch(&to[b]);
                __builtin_prefetch(&to[b + 12]);
                __builtin_prefetch(&cap[b]);
                __builtin_prefetch(&sis[b]);
            }
            int32_t du = d[u], at = F[u], deg = F[u + 1] - at;
            if (du >= n)
                continue;
            int64_t have = ex[u];
#define PUSH(i, spent)                                                                             \
    {                                                                                              \
        int32_t e_ = at + (i), v = to[e_] >> 2, c = cap[e_], b = sis[e_];                          \
        int32_t f = have < c ? (int32_t)have : c;                                                  \
        cap[e_] = c - f;                                                                           \
        cap[b] += f;                                                                               \
        to[e_] = v * 4 | (c > f ? TURNS_THERE : 0) | TURNS_BACK;                                   \
        to[b] = u * 4 | (c > f ? TURNS_BACK : 0) | TURNS_THERE;                                    \
        if (c == f) {                                                                              \
            spent;                                                                                 \
        }                                                                                          \
        int64_t was = ex[v];                                                                       \
        have -= f;                                                                                 \
        ex[v] = was + f;                                                                           \
        s->pushes++;                                                                               \
        if (was < 0)                                                                               \
            s->excess -= -was < f ? -was : f;                                                      \
        int add = (was + f > 0) & !in[v];                                                          \
        Q[tail] = v;                                                                               \
        in[v] |= (uint8_t)add;                                                                     \
        held += add;                                                                               \
        tail += add;                                                                               \
        if (tail > n)                                                                              \
            tail = 0;                                                                              \
    }

#define CLIMB(low)                                                                                 \
    {                                                                                              \
        work += deg + 12;                                                                          \
        s->climbs++;                                                                               \
        if (!--cnt[du]) {                                                                          \
            for (int32_t i = 0; i < n; i++)                                                        \
                if (d[i] > du)                                                                     \
                    d[i] = n;                                                                      \
            d[u] = n;                                                                              \
            s->gaps++;                                                                             \
            break;                                                                                 \
        }                                                                                          \
        cnt[low]++;                                                                                \
        du = d[u] = low;                                                                           \
        if (du >= n)                                                                               \
            break;                                                                                 \
    }
#if WIDE
            if (deg <= 16) {
                __mmask16 m = (__mmask16)((1u << deg) - 1);
                __m512i T = _mm512_maskz_loadu_epi32(m, to + at);
                m = _mm512_mask_test_epi32_mask(m, T, there);
                __m512i L = _mm512_mask_i32gather_epi32(none, m, _mm512_srli_epi32(T, 2), d, 4);
                for (;;) {
                    for (__mmask16 a = _mm512_cmpeq_epi32_mask(L, _mm512_set1_epi32(du - 1));
                         a && have; a &= (__mmask16)(a - 1)) {
                        int i = __builtin_ctz(a);
                        PUSH(i, m &= (__mmask16) ~(1u << i))
                    }
                    if (!have)
                        break;
                    L = _mm512_mask_mov_epi32(none, m, L);
                    int32_t low = _mm512_reduce_min_epi32(L);
                    low = low >= n ? n : low + 1;
                    CLIMB(low)
                }
            } else
#endif
            {
                int32_t *L = s->local;
                for (int32_t i = 0; i < deg; i++)
                    L[i] = (to[at + i] & TURNS_THERE) ? d[to[at + i] >> 2] : INT32_MAX;
                for (;;) {
                    for (int32_t i = 0; i < deg && have; i++)
                        if (L[i] == du - 1)
                            PUSH(i, L[i] = INT32_MAX)
                    if (!have)
                        break;
                    int32_t low = INT32_MAX;
                    for (int32_t i = 0; i < deg; i++)
                        low = L[i] < low ? L[i] : low;
                    low = low >= n ? n : low + 1;
                    CLIMB(low)
                }
            }
            ex[u] = have;
            if ((double)work > limit) {
                again = 1;
                break;
            }
        }
        s->t[1] += turns_clock() - t0;
    }
}

#ifdef _OPENMP

static void FN(spread_team)(Turns *s, TurnsTeam *team, int me) {
    const int32_t *to = s->to, *F = s->first;
    int32_t *Q = s->queue, *d = s->d, *mine = team->found[me];
#if WIDE
    const __m512i back = _mm512_set1_epi32(TURNS_BACK);
#endif
    for (;;) {
        if (me == 0) {
            while (team->hi > team->lo && team->hi - team->lo < 256) {
                int32_t l = ++team->level, end = team->hi;
                for (int32_t at = team->lo; at < team->hi; at++)
                    for (int32_t v = Q[at], e = F[v]; e < F[v + 1]; e++) {
                        int32_t w = to[e] >> 2, o = d[w], ok = (to[e] & TURNS_BACK) & (o > l);
                        Q[end] = w;
                        end += ok;
                        d[w] = ok ? l : o;
                    }
                team->lo = team->hi;
                team->hi = end;
            }
            team->level++;
            team->next = team->lo;
        }
        turns_meet(team);
        int32_t hi = team->hi, l = team->level, got = 0;
        if (team->lo == hi)
            return;
#if WIDE
        const __m512i far = _mm512_set1_epi32(l);
#endif
        for (;;) {
            int32_t a = __atomic_fetch_add(&team->next, 128, __ATOMIC_RELAXED),
                    b = a + 128 < hi ? a + 128 : hi;
            if (a >= hi)
                break;
            for (; a < b; a++) {
                int32_t v = Q[a];
                if (a + 16 < hi) {
                    __builtin_prefetch(&F[Q[a + 16]]);
                    const int32_t *z = &to[F[Q[a + 8]]];
                    __builtin_prefetch(z);
                    __builtin_prefetch(z + 12);
                }
#if WIDE
                for (int32_t e = F[v], z = F[v + 1]; e < z; e += 16) {
                    __mmask16 m = z - e >= 16 ? 0xffff : (__mmask16)((1u << (z - e)) - 1);
                    __m512i T = _mm512_maskz_loadu_epi32(m, to + e);
                    m = _mm512_mask_test_epi32_mask(m, T, back);
                    T = _mm512_srli_epi32(T, 2);
                    m = _mm512_mask_cmpgt_epi32_mask(
                        m, _mm512_mask_i32gather_epi32(back, m, T, d, 4), far);
                    if (!m)
                        continue;
                    int32_t found[16];
                    _mm512_storeu_si512(found, _mm512_maskz_compress_epi32(m, T));
                    for (int i = 0, c = __builtin_popcount(m); i < c; i++)
                        if (__atomic_exchange_n(&d[found[i]], l, __ATOMIC_RELAXED) > l)
                            mine[got++] = found[i];
                }
#else
                for (int32_t e = F[v]; e < F[v + 1]; e++) {
                    int32_t w = to[e] >> 2;
                    if ((to[e] & TURNS_BACK) && __atomic_load_n(&d[w], __ATOMIC_RELAXED) > l &&
                        __atomic_exchange_n(&d[w], l, __ATOMIC_RELAXED) > l)
                        mine[got++] = w;
                }
#endif
            }
        }
        team->got[me * 16] = got;
        turns_meet(team);
        int32_t at = hi;
        for (int i = 0; i < me; i++)
            at += team->got[i * 16];
        memcpy(Q + at, mine, (size_t)got * 4);
        turns_meet(team);
        if (me == 0) {
            team->lo = hi;
            for (int i = 0; i < team->size; i++)
                hi += team->got[i * 16];
            team->hi = hi;
        }
        turns_meet(team);
    }
}

static void FN(block)(Turns *s, TurnsTeam *team, int me, int32_t b, int64_t quota) {
    int32_t *to = s->to, *cap = s->cap, *d = s->d, *St = team->start, *Q = s->ring;
    const int32_t *F = s->first, *sis = s->sis;
    int64_t *ex = s->ex, work = 0, gone = 0, pushes = 0, climbs = 0;
    uint8_t *in = s->in;
    int32_t n = s->n, lo = St[b], hi = St[b + 1], room = hi - lo, head = 0, held = team->held[b];
    for (int32_t i = 0; i < team->left[b]; i++)
        Q[lo + held++] = team->from_left[lo + i];
    for (int32_t i = 0; i < team->right[b]; i++)
        Q[lo + held++] = team->from_right[lo + i];
    team->left[b] = team->right[b] = 0;
#if WIDE
    const __m512i there = _mm512_set1_epi32(TURNS_THERE), none = _mm512_set1_epi32(INT32_MAX);
#endif
    int32_t tail = held == room ? 0 : held;
    while (held && work < quota) {
        int32_t u = Q[lo + head];
        if (++head == room)
            head = 0;
        held--;
        in[u] = 0;
        if (held > 8 && head + 8 <= room) {
            int32_t a = Q[lo + head + 7], c = F[Q[lo + head + 3]];
            __builtin_prefetch(&F[a]);
            __builtin_prefetch(&ex[a]);
            __builtin_prefetch(&to[c]);
            __builtin_prefetch(&to[c + 12]);
            __builtin_prefetch(&cap[c]);
            __builtin_prefetch(&sis[c]);
        }
        int32_t du = d[u], at = F[u], deg = F[u + 1] - at;
        if (du >= n)
            continue;
        int64_t have = ex[u];
#define PUSH_B(i, spent)                                                                           \
    {                                                                                              \
        int32_t e_ = at + (i), v = to[e_] >> 2, c = cap[e_], g = sis[e_];                          \
        int32_t f = have < c ? (int32_t)have : c;                                                  \
        cap[e_] = c - f;                                                                           \
        cap[g] += f;                                                                               \
        to[e_] = v * 4 | (c > f ? TURNS_THERE : 0) | TURNS_BACK;                                   \
        to[g] = u * 4 | (c > f ? TURNS_BACK : 0) | TURNS_THERE;                                    \
        if (c == f) {                                                                              \
            spent;                                                                                 \
        }                                                                                          \
        int64_t was = ex[v];                                                                       \
        have -= f;                                                                                 \
        ex[v] = was + f;                                                                           \
        pushes++;                                                                                  \
        if (was < 0)                                                                               \
            gone += -was < f ? -was : f;                                                           \
        if (was + f > 0 && !in[v]) {                                                               \
            in[v] = 1;                                                                             \
            if (v < lo)                                                                            \
                team->from_right[St[b - 1] + team->right[b - 1]++] = v;                            \
            else if (v >= hi)                                                                      \
                team->from_left[hi + team->left[b + 1]++] = v;                                     \
            else {                                                                                 \
                Q[lo + tail] = v;                                                                  \
                held++;                                                                            \
                if (++tail == room)                                                                \
                    tail = 0;                                                                      \
            }                                                                                      \
        }                                                                                          \
    }
#define CLIMB_B(low)                                                                               \
    {                                                                                              \
        work += deg + 12;                                                                          \
        climbs++;                                                                                  \
        du = d[u] = low;                                                                           \
        if (du >= n)                                                                               \
            break;                                                                                 \
    }
#if WIDE
        if (deg <= 16) {
            __mmask16 m = (__mmask16)((1u << deg) - 1);
            __m512i T = _mm512_maskz_loadu_epi32(m, to + at);
            m = _mm512_mask_test_epi32_mask(m, T, there);
            __m512i L = _mm512_mask_i32gather_epi32(none, m, _mm512_srli_epi32(T, 2), d, 4);
            for (;;) {
                for (__mmask16 a = _mm512_cmpeq_epi32_mask(L, _mm512_set1_epi32(du - 1)); a && have;
                     a &= (__mmask16)(a - 1)) {
                    int i = __builtin_ctz(a);
                    PUSH_B(i, m &= (__mmask16) ~(1u << i))
                }
                if (!have)
                    break;
                L = _mm512_mask_mov_epi32(none, m, L);
                int32_t low = _mm512_reduce_min_epi32(L);
                low = low >= n ? n : low + 1;
                CLIMB_B(low)
            }
        } else
#endif
        {
            int32_t *L = team->local[me];
            for (int32_t i = 0; i < deg; i++)
                L[i] = (to[at + i] & TURNS_THERE) ? d[to[at + i] >> 2] : INT32_MAX;
            for (;;) {
                for (int32_t i = 0; i < deg && have; i++)
                    if (L[i] == du - 1)
                        PUSH_B(i, L[i] = INT32_MAX)
                if (!have)
                    break;
                int32_t low = INT32_MAX;
                for (int32_t i = 0; i < deg; i++)
                    low = L[i] < low ? L[i] : low;
                low = low >= n ? n : low + 1;
                CLIMB_B(low)
            }
        }
        ex[u] = have;
    }
    if (head) {
        int32_t *t = team->found[me];
        for (int32_t i = 0; i < held; i++) {
            t[i] = Q[lo + head];
            if (++head == room)
                head = 0;
        }
        memcpy(Q + lo, t, (size_t)held * 4);
    }
    team->held[b] = held;
    team->work[me * 8] += work;
    team->gone[me * 8] += gone;
    team->pushes[me * 8] += pushes;
    team->climbs[me * 8] += climbs;
}

static void FN(flow_team)(Turns *s) {
    TurnsTeam *team = s->team;
    int32_t n = s->n, B = team->blocks;
    double limit = (double)s->first[n] / s->relook;
#pragma omp parallel num_threads(team->size)
    {
        int me = omp_get_thread_num();
#pragma omp single
        team->size = omp_get_num_threads();
        for (;;) {
            if (me == 0) {
                double t0 = turns_clock();
                team->clock = t0;
                if (!s->fresh) {
                    int32_t end = 0;
                    for (int32_t i = 0; i < n; i++)
                        s->d[i] = n;
                    for (int32_t i = 0; i < n; i++)
                        if (s->ex[i] < 0) {
                            s->d[i] = 0;
                            s->queue[end++] = i;
                        }
                    team->lo = 0;
                    team->hi = end;
                    team->level = 0;
                    s->looks++;
                } else
                    team->lo = team->hi = 0;
                s->fresh = 0;
            }
            turns_meet(team);
            FN(spread_team)(s, team, me);
            if (me == 0) {
                s->t[0] += turns_clock() - team->clock;
                team->clock = turns_clock();
                team->next = 0;
            }
            turns_meet(team);
            for (int32_t b; (b = __atomic_fetch_add(&team->next, 1, __ATOMIC_RELAXED)) < B;) {
                int32_t held = 0;
                for (int32_t i = team->start[b]; i < team->start[b + 1]; i++) {
                    s->in[i] = 0;
                    if (s->ex[i] > 0 && s->d[i] < n) {
                        s->ring[team->start[b] + held++] = i;
                        s->in[i] = 1;
                    }
                }
                team->held[b] = held;
                team->left[b] = team->right[b] = 0;
            }
            team->work[me * 8] = 0;
            turns_meet(team);
            for (;;) {
                for (int odd = 0; odd < 2; odd++) {
                    if (me == 0)
                        team->next = odd;
                    turns_meet(team);
                    for (int32_t b; (b = __atomic_fetch_add(&team->next, 2, __ATOMIC_RELAXED)) < B;)
                        if (team->held[b] || team->left[b] || team->right[b])
                            FN(block)(s, team, me, b, (int64_t)(limit / 8) + 1000);
                    turns_meet(team);
                }
                if (me == 0) {
                    int64_t work = 0;
                    int waits = 0;
                    for (int i = 0; i < team->size; i++)
                        work += team->work[i * 8];
                    for (int32_t b = 0; b < B; b++)
                        waits |= team->held[b] || team->left[b] || team->right[b];
                    team->say = !waits ? 2 : (double)work > limit ? 1 : 0;
                }
                turns_meet(team);
                if (team->say)
                    break;
            }
            int say = team->say;
            if (me == 0)
                s->t[1] += turns_clock() - team->clock;
            turns_meet(team);
            if (say == 2)
                break;
        }
    }
    for (int i = 0; i < team->size; i++) {
        s->excess -= team->gone[i * 8];
        s->pushes += team->pushes[i * 8];
        s->climbs += team->climbs[i * 8];
        team->gone[i * 8] = team->pushes[i * 8] = team->climbs[i * 8] = 0;
    }
}
#undef PUSH_B
#undef CLIMB_B
#endif

static inline int32_t FN(reach)(
    const Turns *s, int32_t v, int32_t flag, int32_t value, int32_t *Q, int32_t end) {
    const int32_t *to = s->to, *F = s->first;
    int32_t *mk = s->mark;
#if WIDE
    const __m512i f = _mm512_set1_epi32(flag);
    for (int32_t e = F[v], z = F[v + 1]; e < z; e += 16) {
        __mmask16 m = z - e >= 16 ? 0xffff : (__mmask16)((1u << (z - e)) - 1);
        __m512i T = _mm512_maskz_loadu_epi32(m, to + e);
        m = _mm512_mask_test_epi32_mask(m, T, f);
        T = _mm512_srli_epi32(T, 2);
        __m512i M = _mm512_mask_i32gather_epi32(f, m, T, mk, 4);
        m = _mm512_mask_testn_epi32_mask(m, M, M);
        if (!m)
            continue;
        int32_t found[16];
        _mm512_storeu_si512(found, _mm512_maskz_compress_epi32(m, T));
        for (int i = 0, c = __builtin_popcount(m); i < c; i++) {
            int32_t w = found[i], ok = !mk[w];
            Q[end] = w;
            end += ok;
            mk[w] = ok ? value : mk[w];
        }
    }
#else
    for (int32_t e = F[v]; e < F[v + 1]; e++) {
        int32_t w = to[e] >> 2, o = mk[w], ok = ((to[e] & flag) != 0) & !o;
        Q[end] = w;
        end += ok;
        mk[w] = ok ? value : o;
    }
#endif
    return end;
}

static int FN(sides)(Turns *s, int want) {
    double t0 = turns_clock();
    const int32_t *F = s->first, *to = s->to;
    int32_t n = s->n, *mk = s->mark, *P = s->queue, *Q = s->ring, pe = 0, pa = 0, qe = 0, qa = 0,
            side = want;
    const int32_t *size = s->size;
    int64_t ps = 0, qs = 0;
    memset(mk, 0, (size_t)n * sizeof(*mk));
    if (want != 1)
        for (int32_t i = 0; i < n; i++)
            if (s->ex[i] > 0) {
                mk[i] = 1;
                P[pe++] = i;
                ps += size[i];
            }
    if (want != 0)
        for (int32_t i = 0; i < n; i++)
            if (s->ex[i] < 0) {
                mk[i] = -1;
                Q[qe++] = i;
                qs += size[i];
            }
#define AHEAD(q, at, end)                                                                          \
    if ((at) + 16 < (end)) {                                                                       \
        __builtin_prefetch(&F[(q)[(at) + 16]]);                                                    \
        __builtin_prefetch(&to[F[(q)[(at) + 8]]]);                                                 \
        __builtin_prefetch(&to[F[(q)[(at) + 8]] + 12]);                                            \
    }
    for (;;) {
        if (want != 1) {
            for (int32_t stop = want ? pa + 256 : n; pa < pe && pa < stop; pa++) {
                AHEAD(P, pa, pe) int32_t old = pe;
                pe = FN(reach)(s, P[pa], TURNS_THERE, 1, P, pe);
                for (; old < pe; old++)
                    ps += size[P[old]];
            }
            if (pa == pe && (want == 0 || qs >= ps)) {
                side = 0;
                break;
            }
        }
        if (want != 0) {
            for (int32_t stop = want == 2 ? qa + 256 : n; qa < qe && qa < stop; qa++) {
                AHEAD(Q, qa, qe) int32_t old = qe;
                qe = FN(reach)(s, Q[qa], TURNS_BACK, mk[Q[qa]] - 1, Q, qe);
                for (; old < qe; old++)
                    qs += size[Q[old]];
            }
            if (qa == qe && (want == 1 || ps > qs)) {
                side = 1;
                break;
            }
        }
    }
    s->sizes[0] = pe;
    s->sizes[1] = qe;
    int64_t wrong = 0;
    if (side == 0)
        for (int32_t i = 0; i < pe; i++)
            wrong += s->ex[P[i]] < 0;
    else
        for (int32_t i = 0; i < qe; i++) {
            wrong += s->ex[Q[i]] > 0;
            s->d[Q[i]] = -1 - mk[Q[i]];
        }
    s->t[2] += turns_clock() - t0;
    return wrong ? -1 : side;
}

static int64_t FN(shift)(Turns *s, int down, int32_t step, int unit) {
    double t0 = turns_clock();
    const int32_t *to = s->to, *F = s->first, *mk = s->mark;
    int32_t *d = s->d, *H = s->bhead, *X = s->bnext, *B = s->border;
    int32_t n = s->n, sign = down ? -1 : 1, jump = unit ? INT32_MAX : 1, low = n;
    int64_t borders = 0, seeds = 0, moved = 0;
    int inside = 2 * s->sizes[down] <= n;
#define MOVES(v) (down ? mk[v] < 0 : mk[v] > 0)
    for (int32_t i = 0; i < n; i++) {
        if (MOVES(i) != inside)
            continue;
#if WIDE
        for (int32_t e = F[i], z = F[i + 1]; e < z; e += 16) {
            __mmask16 m = z - e >= 16 ? 0xffff : (__mmask16)((1u << (z - e)) - 1);
            const __m512i zero = _mm512_setzero_si512();
            __m512i M = _mm512_mask_i32gather_epi32(
                zero, m, _mm512_srli_epi32(_mm512_maskz_loadu_epi32(m, to + e), 2), mk, 4);
            __mmask16 in = down ? _mm512_mask_cmplt_epi32_mask(m, M, zero)
                                : _mm512_mask_cmpgt_epi32_mask(m, M, zero);
            for (m = inside ? (__mmask16)(m & ~in) : in; m; m &= (__mmask16)(m - 1))
                B[borders++] = e + __builtin_ctz(m);
        }
#else
        for (int32_t e = F[i]; e < F[i + 1]; e++) {
            B[borders] = e;
            borders += MOVES(to[e] >> 2) != inside;
        }
#endif
    }
#define EACH_BORDER(...)                                                                           \
    for (int64_t c = 0; c < borders; c++) {                                                        \
        int32_t e = B[c], t = s->term[e], fwd = t >= 0;                                            \
        if (!fwd)                                                                                  \
            t = ~t;                                                                                \
        int64_t r = (int64_t)s->x[s->q[t]] - s->x[s->p[t]] - s->k[t];                              \
        int32_t by1 = fwd != inside ? sign : -sign;                                                \
        __VA_ARGS__                                                                                \
    }
    if (unit) {
        EACH_BORDER({
            int64_t a = r < 0 ? -r : r;
            if (r && (r > 0) != (by1 > 0) && a < jump)
                jump = (int32_t)a;
        })
        if (jump == INT32_MAX)
            return -1;
    }
    int64_t by = (int64_t)jump * step;

    for (int32_t i = 0; i < n; i++)
        d[i] = MOVES(i) != down ? n : d[i];
    EACH_BORDER({
        int64_t u = s->up[t], w = s->dn[t], a = r + by1 * by, c1 = turn_cost(a, u, w);
        int64_t lo = c1 - turn_cost(a - step, u, w), hi = turn_cost(a + step, u, w) - c1;
        int32_t f = fwd ? e : s->sis[e], g = inside != down ? e : s->sis[e];
        int64_t phi = turn_cost(r, u, w) - turn_cost(r - step, u, w) + s->cap[f];
        if (phi < lo || phi > hi)
            return -2;
        turns_set_arc(s, f, (int32_t)(phi - lo), (int32_t)(hi - phi));
        if (to[g] & TURNS_THERE) {
            int32_t far = d[to[g] >> 2], from = to[s->sis[g]] >> 2;
            if (far + 1 < d[from]) {
                d[from] = far + 1;
                X[from] = -2;
                B[seeds++] = from;
                if (far + 1 < low)
                    low = far + 1;
            }
        }
    })
    int64_t hung = 0;
    for (int64_t c = 0; c < seeds; c++) {
        int32_t v = B[c];
        if (X[v] == -2) {
            X[v] = H[d[v]];
            H[d[v]] = v;
            hung++;
        }
    }
    if (hung)
        FN(spread)(s, 0, low, hung);
    s->fresh = 1;
    int32_t add = (int32_t)(sign * by);
    for (int32_t i = 0; i < n; i++) {
        int32_t in = MOVES(i);
        s->x[i] += in ? add : 0;
        moved += in ? s->size[i] : 0;
    }
    s->t[3] += turns_clock() - t0;
    return moved * jump;
}

#ifdef _OPENMP
#define FLOW(s)                                                                                    \
    {                                                                                              \
        if ((s)->team)                                                                             \
            FN(flow_team)(s);                                                                      \
        else                                                                                       \
            FN(flow)(s);                                                                           \
    }
#else
#define FLOW(s) FN(flow)(s)
#endif

static int64_t FN(series)(Turns *s, int32_t first_step, int64_t *moved) {
    int64_t cuts = 0, by;
    int32_t before = 0;
    for (int32_t step = first_step; step >= 2; step /= 2) {
        turns_level(s, step, before);
        before = step;
        for (int down = 0; s->excess; down = !down) {
            FLOW(s);
            if (!s->excess)
                break;
            cuts++;
            if (FN(sides)(s, down) < 0)
                return 0;
            by = FN(shift)(s, down, step, 0);
            if (by < 0)
                return 0;
            *moved += by;
        }
        cuts += 2;
    }
    turns_level(s, 1, before);
    for (;;) {
        if (s->excess)
            FLOW(s);
        cuts++;
        if (!s->excess)
            return cuts;
        int down = FN(sides)(s, 2);
        if (down < 0)
            return 0;
        by = FN(shift)(s, down, 1, 1);
        if (by == -1)
            return cuts;
        if (by < 0)
            return 0;
        *moved += by;
    }
}
#undef FN
#undef JOIN
#undef JOIN2
#undef PUSH
#undef CLIMB
#undef AHEAD
#undef MOVES
#undef EACH_BORDER
#undef FLOW
