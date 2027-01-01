#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <time.h>
#if defined(__x86_64__) && defined(__GNUC__) && !defined(__clang__)
#include <immintrin.h>
#define HAVE_WIDE 1
#endif

enum { TURNS_MOST = 1 << 24 };
enum { TURNS_THERE = 2, TURNS_BACK = 1 };

typedef struct {
    int size, places, say;
    int32_t blocks, *start, *held, *left, *right, *from_left, *from_right, **found, **local, *got;
    int32_t lo, hi, level, next;
    int64_t *work, *gone, *pushes, *climbs;
    double clock;
    int waiting, turn;
} TurnsTeam;

typedef struct {
    TurnsTeam *team;
    int32_t n, m;
    const int32_t *k, *up, *dn, *size;
    int32_t *first, *to, *sis, *cap, *term;
    int32_t *p, *q, *x, *arc_of, *d, *mark, *count, *ring, *queue, *bhead, *bnext, *local, *border;
    int64_t *ex, excess, sizes[2], pushes, climbs, looks, gaps;
    uint8_t *in;
    int fresh;
    double relook, t[5];
} Turns;

#ifdef _OPENMP
#include <omp.h>
#include <sched.h>
static void turns_meet(TurnsTeam *t) {
    int turn = __atomic_load_n(&t->turn, __ATOMIC_RELAXED);
    if (__atomic_add_fetch(&t->waiting, 1, __ATOMIC_ACQ_REL) == t->size) {
        __atomic_store_n(&t->waiting, 0, __ATOMIC_RELAXED);
        __atomic_store_n(&t->turn, turn + 1, __ATOMIC_RELEASE);
        return;
    }
    for (int spins = 0; __atomic_load_n(&t->turn, __ATOMIC_ACQUIRE) == turn; spins++)
        if (spins > 20000)
            sched_yield();
#if defined(__x86_64__)
        else
            __builtin_ia32_pause();
#endif
}
#endif

static double turns_clock(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec;
}
static inline int64_t turn_cost(int64_t r, int64_t up, int64_t dn) {
    return r >= 0 ? up * r : -dn * r;
}

static inline void turns_set_arc(Turns *s, int32_t e, int32_t there, int32_t back) {
    int32_t b = s->sis[e], *to = s->to;
    s->cap[e] = there;
    s->cap[b] = back;
    to[e] = (to[e] & ~3) | (there > 0 ? TURNS_THERE : 0) | (back > 0 ? TURNS_BACK : 0);
    to[b] = (to[b] & ~3) | (there > 0 ? TURNS_BACK : 0) | (back > 0 ? TURNS_THERE : 0);
}

static void turns_level(Turns *s, int32_t step, int32_t before) {
    double t0 = turns_clock();
    const int32_t *x = s->x;
    memset(s->ex, 0, (size_t)s->n * sizeof(*s->ex));
    for (int32_t t = 0; t < s->m; t++) {
        int32_t e = s->arc_of[t], p = s->p[t], q = s->q[t];
        int64_t r = (int64_t)x[q] - x[p] - s->k[t], u = s->up[t], d = s->dn[t],
                c = turn_cost(r, u, d);
        int64_t lo = c - turn_cost(r - step, u, d), hi = turn_cost(r + step, u, d) - c, phi = 0;
        if (before)
            phi = (c - turn_cost(r - before, u, d) + s->cap[e]) * step / before;
        if (phi < lo)
            phi = lo;
        if (phi > hi)
            phi = hi;
        turns_set_arc(s, e, (int32_t)(phi - lo), (int32_t)(hi - phi));
        s->ex[p] += phi;
        s->ex[q] -= phi;
    }
    s->excess = 0;
    s->fresh = 0;
    for (int32_t v = 0; v < s->n; v++)
        if (s->ex[v] > 0)
            s->excess += s->ex[v];
    s->t[4] += turns_clock() - t0;
}

static int turns_proven(Turns *s) {
    memset(s->ex, 0, (size_t)s->n * sizeof(*s->ex));
    for (int32_t t = 0; t < s->m; t++) {
        int32_t e = s->arc_of[t], p = s->p[t], q = s->q[t], a = s->cap[e], b = s->cap[s->sis[e]];
        int64_t r = (int64_t)s->x[q] - s->x[p] - s->k[t],
                phi = r > 0 ? s->up[t]
            : r < 0         ? -(int64_t)s->dn[t]
                            : (int64_t)a - s->dn[t];
        if (r == 0 && (a < 0 || b < 0 || (int64_t)a + b != (int64_t)s->up[t] + s->dn[t]))
            return 0;
        s->ex[p] += phi;
        s->ex[q] -= phi;
    }
    for (int32_t v = 0; v < s->n; v++)
        if (s->ex[v])
            return 0;
    return 1;
}

#define SUFFIX _plain
#define WIDE 0
#include "level_turns_engine.h"
#undef SUFFIX
#undef WIDE
#ifdef HAVE_WIDE
#pragma GCC push_options
#pragma GCC target("avx512f,avx512vl,avx512bw,avx512dq,bmi,popcnt,lzcnt")
#define SUFFIX _wide
#define WIDE 1
#include "level_turns_engine.h"
#undef SUFFIX
#undef WIDE
#pragma GCC pop_options
#endif

typedef struct {
    int32_t n, m, *p, *q, *k, *up, *dn, *size, *x, *group, *offset;
} TurnsSmall;
typedef struct {
    int32_t q, k, up, dn;
} TurnsTerm;

static void turns_small_free(TurnsSmall *z) {
    free(z->p);
    free(z->q);
    free(z->k);
    free(z->up);
    free(z->dn);
    free(z->size);
    free(z->x);
    free(z->group);
    free(z->offset);
}

static int32_t turns_find(int32_t *parent, int32_t i) {
    while (parent[i] != i)
        i = parent[i] = parent[parent[i]];
    return i;
}

static int turns_term_order(const void *a, const void *b) {
    const TurnsTerm *s = a, *t = b;
    return s->q != t->q ? (s->q > t->q) - (s->q < t->q) : (s->k > t->k) - (s->k < t->k);
}

static int turns_tie(TurnsSmall *z, int32_t *tied) {
    int32_t n = z->n, m = z->m, groups = 0;
    int64_t *all = calloc((size_t)n + 1, sizeof(*all));
    int32_t *parent = malloc(((size_t)n + 1) * 4), *start = calloc((size_t)n + 2, 4);
    TurnsTerm *list = malloc(((size_t)m + 1) * sizeof(*list));
    int ready = all && parent && start && list;
    if (!ready)
        goto done;
    for (int32_t t = 0; t < m; t++) {
        int32_t most = z->up[t] > z->dn[t] ? z->up[t] : z->dn[t];
        all[z->p[t]] += most;
        all[z->q[t]] += most;
    }
    for (int32_t i = 0; i < n; i++)
        parent[i] = i;
    for (int32_t t = 0; t < m; t++) {
        int32_t p = z->p[t], q = z->q[t], u = z->up[t], d = z->dn[t];
        if ((int64_t)z->x[q] - z->x[p] != z->k[t] || p == q)
            continue;
        int64_t least = u < d ? u : d, most = u > d ? u : d;
        if (least > all[p] - most || least > all[q] - most)
            parent[turns_find(parent, p)] = turns_find(parent, q);
    }

    for (int32_t i = 0; i < n; i++)
        turns_find(parent, i);
    for (int32_t i = 0; i < n; i++)
        while (parent[parent[i]] != parent[i])
            parent[i] = parent[parent[i]];
    int32_t *number = (int32_t *)all;
    for (int32_t i = 0; i < n; i++)
        if (parent[i] == i)
            number[i] = groups++;
    int32_t *off = number + n;
    for (int32_t i = 0; i < n; i++)
        off[i] = z->x[i] - z->x[parent[i]];
    for (int32_t i = 0; i < *tied; i++) {
        int32_t g = z->group[i];
        z->offset[i] += off[g];
        z->group[i] = number[parent[g]];
    }
    for (int32_t t = 0; t < m; t++) {
        int32_t p = z->p[t], q = z->q[t];
        z->k[t] += off[p] - off[q];
        p = z->p[t] = number[parent[p]];
        q = z->q[t] = number[parent[q]];
        if (p > q) {
            int32_t h = z->up[t];
            z->p[t] = q;
            z->q[t] = p;
            z->k[t] = -z->k[t];
            z->up[t] = z->dn[t];
            z->dn[t] = h;
        }
        if (p != q)
            start[z->p[t] + 2]++;
    }
    for (int32_t i = 0; i < groups; i++)
        start[i + 2] += start[i + 1];
    for (int32_t t = 0; t < m; t++)
        if (z->p[t] != z->q[t])
            list[start[z->p[t] + 1]++] = (TurnsTerm){z->q[t], z->k[t], z->up[t], z->dn[t]};
    z->m = 0;
    for (int32_t i = 0; i < groups; i++) {
        int32_t from = start[i], to = start[i + 1];
        if (to - from > 24)
            qsort(list + from, (size_t)(to - from), sizeof(*list), turns_term_order);
        else
            for (int32_t a = from + 1; a < to; a++) {
                TurnsTerm h = list[a];
                int32_t b = a;
                for (; b > from && turns_term_order(&list[b - 1], &h) > 0; b--)
                    list[b] = list[b - 1];
                list[b] = h;
            }
        for (int32_t a = from; a < to; a++) {
            int32_t l = z->m - 1;
            if (a > from && z->q[l] == list[a].q && z->k[l] == list[a].k &&
                z->up[l] <= TURNS_MOST - list[a].up && z->dn[l] <= TURNS_MOST - list[a].dn) {
                z->up[l] += list[a].up;
                z->dn[l] += list[a].dn;
                continue;
            }
            l = z->m++;
            z->p[l] = i;
            z->q[l] = list[a].q;
            z->k[l] = list[a].k;
            z->up[l] = list[a].up;
            z->dn[l] = list[a].dn;
        }
    }
    for (int32_t i = 0; i < n; i++)
        start[i] = 0;
    for (int32_t i = 0; i < n; i++)
        start[number[parent[i]]] += z->size[i];
    memcpy(z->size, start, (size_t)groups * 4);
    for (int32_t i = 0; i < n; i++)
        if (parent[i] == i)
            start[number[i]] = z->x[i];
    memcpy(z->x, start, (size_t)groups * 4);
    z->n = groups;
done:
    free(all);
    free(parent);
    free(start);
    free(list);
    return ready;
}

#ifdef _OPENMP
static void turns_team_close(TurnsTeam *t) {
    if (!t)
        return;
    for (int i = 0; i < t->places; i++) {
        if (t->found)
            free(t->found[i]);
        if (t->local)
            free(t->local[i]);
    }
    free(t->held);
    free(t->left);
    free(t->right);
    free(t->from_left);
    free(t->from_right);
    free(t->found);
    free(t->local);
    free(t->got);
    free(t->work);
    free(t->gone);
    free(t->pushes);
    free(t->climbs);
    free(t);
}

static TurnsTeam *turns_team_open(
    int size, int32_t n, int32_t most, int32_t blocks, int32_t *start) {
    TurnsTeam *t = calloc(1, sizeof(*t));
    if (!t)
        return NULL;
    size_t N = (size_t)n + 1, B = (size_t)blocks + 2, P = (size_t)size * 8;
    t->size = t->places = size;
    t->blocks = blocks;
    t->start = start;
    t->held = calloc(B, 4);
    t->left = calloc(B, 4);
    t->right = calloc(B, 4);
    t->from_left = malloc(N * 4);
    t->from_right = malloc(N * 4);
    t->got = calloc(P * 2, 4);
    t->found = calloc((size_t)size, sizeof(*t->found));
    t->local = calloc((size_t)size, sizeof(*t->local));
    t->work = calloc(P, 8);
    t->gone = calloc(P, 8);
    t->pushes = calloc(P, 8);
    t->climbs = calloc(P, 8);
    int ready = t->held && t->left && t->right && t->from_left && t->from_right && t->got &&
        t->found && t->local && t->work && t->gone && t->pushes && t->climbs;
    for (int i = 0; ready && i < size; i++)
        ready = (t->found[i] = malloc(N * 4)) && (t->local[i] = malloc(((size_t)most + 1) * 4));
    if (ready)
        return t;
    turns_team_close(t);
    return NULL;
}
#endif

static int64_t turns_solve(int32_t n, int32_t m, const int32_t *p, const int32_t *q,
    const int32_t *k, const int32_t *up, const int32_t *dn, const int32_t *weight, int32_t *x,
    int32_t first_step, int64_t *log) {
    Turns turns = {.n = n, .m = m, .k = k, .up = up, .dn = dn}, *s = &turns;
    const char *set = getenv("HX_TURNS_RELOOK");
    s->relook = set ? atof(set) : 3;
    if (!(s->relook >= 0.01 && s->relook <= 1e6))
        s->relook = 3;
    size_t N = (size_t)n + 2, A = 2 * (size_t)m + 16, M = (size_t)m;
    int32_t *blocks = NULL;
    TurnsTeam *team = NULL;
    int32_t *f0 = calloc(N, 4), *near = malloc(A * 4), *name = malloc(N * 4), *next = malloc(N * 4);
    int32_t *sized = NULL;
    int32_t **own[] = {&s->first, &s->to, &s->sis, &s->cap, &s->term, &s->border, &s->p, &s->q,
        &s->arc_of, &s->x, &s->d, &s->mark, &s->count, &s->ring, &s->queue, &s->bhead, &s->bnext,
        &s->local, &sized};
    size_t size[] = {N, A, A, A, A, A, M, M, M, N, N, N, N, N, N, N, N, 0, N};
    int ready = f0 && near && name && next;
    int32_t most = 0;
    int64_t cuts = -1, moved = 0;
    if (ready) {
        for (int32_t t = 0; t < m; t++)
            f0[p[t] + 1]++, f0[q[t] + 1]++;
        for (int32_t i = 0; i < n; i++) {
            if (f0[i + 1] > most)
                most = f0[i + 1];
            f0[i + 1] += f0[i];
        }
    }
    size[17] = (size_t)most + 1;
    for (int i = 0; i < 19; i++)
        ready = ready && (*own[i] = malloc(size[i] * 4));
    s->ex = malloc(N * 8);
    s->in = calloc(N, 1);
    if (!ready || !s->ex || !s->in)
        goto done;
    int threads = getenv("HX_TURNS_THREADS") ? atoi(getenv("HX_TURNS_THREADS")) : 1;
    int32_t layers = 0, many = 0, wide = n / 40 + 1;
    blocks = calloc(44, 4);
    if (!blocks)
        goto done;
    memcpy(next, f0, N * 4);
    for (int32_t t = 0; t < m; t++)
        near[next[p[t]]++] = q[t], near[next[q[t]]++] = p[t];
    for (int32_t i = 0; i < n; i++)
        name[i] = -1;
    for (int32_t r = 0, end = 0, at; r < n; r++) {
        if (name[r] >= 0)
            continue;
        int32_t stop = end + 1;
        for (at = end, name[r] = end, next[end++] = r; at < end; at++) {
            if (at == stop) {
                stop = end;
                if (++layers >= 2 && at - blocks[many] >= wide) {
                    blocks[++many] = at;
                    layers = 0;
                }
            }
            for (int32_t e = f0[next[at]]; e < f0[next[at] + 1]; e++)
                if (name[near[e]] < 0) {
                    name[near[e]] = end;
                    next[end++] = near[e];
                }
        }
        layers++;
    }
    blocks[++many] = n;
    memset(s->first, 0, N * 4);
    memset(s->bhead, -1, N * 4);
    memset(s->bnext, -1, N * 4);
    for (int32_t i = 0; i < n; i++)
        s->first[name[i] + 1] = f0[i + 1] - f0[i], s->x[name[i]] = x[i], sized[name[i]] = weight[i];
    s->size = sized;
    for (int32_t i = 0; i < n; i++)
        s->first[i + 1] += s->first[i];
    memcpy(next, s->first, N * 4);
    for (int32_t t = 0; t < m; t++) {
        int32_t a = s->p[t] = name[p[t]], b = s->q[t] = name[q[t]], e = next[a]++, f = next[b]++;
        s->to[e] = b * 4;
        s->to[f] = a * 4;
        s->sis[e] = f;
        s->sis[f] = e;
        s->term[e] = t;
        s->term[f] = ~t;
        s->arc_of[t] = e;
    }
#ifdef _OPENMP
    if (threads > 1 && many > 2 && !omp_in_parallel())
        s->team = team = turns_team_open(threads > 64 ? 64 : threads, n, most, many, blocks);
#else
    (void)threads;
#endif
#ifdef HAVE_WIDE
    if (__builtin_cpu_supports("avx512dq") && __builtin_cpu_supports("avx512vl") &&
        __builtin_cpu_supports("avx512bw") && !getenv("HX_TURNS_PLAIN"))
        cuts = series_wide(s, first_step, &moved);
    else
#endif
        cuts = series_plain(s, first_step, &moved);
    if (cuts <= 0 || !turns_proven(s)) {
        cuts = -2;
        goto done;
    }
    for (int32_t i = 0; i < n; i++)
        x[i] = s->x[name[i]];
    log[0] = cuts;
    log[1] = moved;
    if (getenv("HX_TURNS_TIMES"))
        fprintf(stderr,
            "turns: look %.2f flow %.2f sides %.2f shift %.2f level %.2f s, %lld looks, %lld "
            "climbs, %lld pushes, %lld gaps\n",
            s->t[0], s->t[1], s->t[2], s->t[3], s->t[4], (long long)s->looks, (long long)s->climbs,
            (long long)s->pushes, (long long)s->gaps);
done:
    for (int i = 0; i < 19; i++)
        free(*own[i]);
#ifdef _OPENMP
    turns_team_close(team);
#endif
    free(blocks);
    free(f0);
    free(near);
    free(name);
    free(next);
    free(s->ex);
    free(s->in);
    return cuts;
}

static int64_t hx_turns_minimize(int64_t count, int64_t terms, const int32_t *p, const int32_t *q,
    const int32_t *k, const int32_t *up, const int32_t *dn, int32_t *x, int32_t first_step,
    int64_t *log) {
    if (count < 1 || count >= INT32_MAX / 8 || terms < 1 || terms >= INT32_MAX / 4 ||
        first_step > 32)
        return -1;
    for (int64_t t = 0; t < terms; t++)
        if (p[t] < 0 || p[t] >= count || q[t] < 0 || q[t] >= count || up[t] < 1 || dn[t] < 1 ||
            up[t] > TURNS_MOST || dn[t] > TURNS_MOST)
            return -1;
    double t0 = turns_clock();
    size_t n = (size_t)count + 1, m = (size_t)terms;
    const char *set = getenv("HX_TURNS_SHRINK");
    int rounds = set ? atoi(set) : 2;
    int32_t tied = (int32_t)count;
    TurnsSmall z = {.n = tied, .m = (int32_t)terms};
    int32_t **own[] = {&z.p, &z.q, &z.k, &z.up, &z.dn, &z.size, &z.x, &z.group, &z.offset};
    const int32_t *from[] = {p, q, k, up, dn, NULL, x, NULL, NULL};
    int ready = 1;
    for (int i = 0; i < 9; i++) {
        size_t many = i < 5 ? m : n;
        ready = (*own[i] = malloc(many * 4)) && ready;
        if (ready && from[i])
            memcpy(*own[i], from[i], (i < 5 ? m : n - 1) * 4);
    }
    int64_t cuts = -1;
    if (ready) {
        int32_t kept = 0;
        for (int32_t t = 0; t < z.m; t++)
            if (z.p[t] != z.q[t]) {
                z.p[kept] = z.p[t];
                z.q[kept] = z.q[t];
                z.k[kept] = z.k[t];
                z.up[kept] = z.up[t];
                z.dn[kept++] = z.dn[t];
            }
        z.m = kept;
        for (int32_t i = 0; i < tied; i++)
            z.size[i] = 1, z.group[i] = i, z.offset[i] = 0;
        for (int r = 0, before = z.n; ready && r < rounds && (!r || before - z.n > before / 200);
             r++) {
            before = z.n;
            ready = turns_tie(&z, &tied);
        }
    }
    double t1 = turns_clock();
    if (ready)
        cuts = turns_solve(z.n, z.m, z.p, z.q, z.k, z.up, z.dn, z.size, z.x, first_step, log);
    if (cuts > 0) {
        for (int32_t i = 0; i < tied; i++)
            x[i] = z.x[z.group[i]] + z.offset[i];
        log[2] = 0;
        for (int64_t t = 0; t < terms; t++)
            log[2] += turn_cost((int64_t)x[q[t]] - x[p[t]] - k[t], up[t], dn[t]);
        if (getenv("HX_TURNS_TIMES"))
            fprintf(stderr,
                "turns: %lld patches, %lld terms, tied to %d and %d in %.2f s, solved in %.2f s\n",
                (long long)count, (long long)terms, z.n, z.m, t1 - t0, turns_clock() - t1);
    }
    turns_small_free(&z);
    return cuts;
}
