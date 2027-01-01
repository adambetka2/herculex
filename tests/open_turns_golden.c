#include "../unroll/winding/level_solver.c"
#include <stdio.h>

static uint64_t rng_state = 0x9e3779b97f4a7c15ULL;

static int32_t rng_range(int32_t lo, int32_t hi) {
    uint64_t z = next_random(&rng_state);
    uint64_t span = (uint64_t)((int64_t)hi - lo + 1);
    return (int32_t)(lo + (int64_t)(z % span));
}

static int check_bounds_eq(const char *name, int64_t n, const int32_t *lo, const int32_t *hi,
    const int32_t *exp_lo, const int32_t *exp_hi) {
    for (int64_t i = 0; i < n; i++) {
        if (lo[i] != exp_lo[i] || hi[i] != exp_hi[i]) {
            fprintf(stderr, "%s: v=%lld got [%d,%d] expected [%d,%d]\n", name, (long long)i, lo[i],
                hi[i], exp_lo[i], exp_hi[i]);
            return 0;
        }
    }
    return 1;
}

static int brute_verify(const char *name, int32_t n, int32_t m, const int32_t *p, const int32_t *q,
    const int32_t *k, const int32_t *up, const int32_t *dn, const int32_t *x, int32_t root,
    int32_t span, const int32_t *got_lo, const int32_t *got_hi) {
    int32_t cur[8];
    int32_t blo[8];
    int32_t bhi[8];
    int64_t best = hx_lnat_energy(m, p, q, k, up, dn, x);
    for (int32_t i = 0; i < n; i++) {
        cur[i] = x[root] - span;
        blo[i] = INT32_MAX;
        bhi[i] = INT32_MIN;
    }
    cur[root] = x[root];
    for (;;) {
        int64_t e = hx_lnat_energy(m, p, q, k, up, dn, cur);
        if (e < best) {
            fprintf(stderr, "%s: brute found lower energy %lld < %lld\n", name, (long long)e,
                (long long)best);
            return 0;
        }
        if (e == best) {
            for (int32_t i = 0; i < n; i++) {
                if (cur[i] < blo[i]) {
                    blo[i] = cur[i];
                }
                if (cur[i] > bhi[i]) {
                    bhi[i] = cur[i];
                }
            }
        }
        int32_t idx = 0;
        while (idx < n) {
            if (idx == root) {
                idx++;
                continue;
            }
            cur[idx]++;
            if (cur[idx] <= x[root] + span) {
                break;
            }
            cur[idx] = x[root] - span;
            idx++;
        }
        if (idx == n) {
            break;
        }
    }
    return check_bounds_eq(name, n, got_lo, got_hi, blo, bhi);
}

static int test_unique(void) {
    int32_t p[] = {0, 1, 0};
    int32_t q[] = {1, 2, 2};
    int32_t k[] = {1, 2, 3};
    int32_t up[] = {3, 4, 2};
    int32_t dn[] = {3, 4, 2};
    int32_t sizes[] = {10, 5, 2};
    int32_t x[] = {0, 1, 3};
    int32_t lo[3], hi[3];
    int64_t open = hx_level_open_turns(3, 3, p, q, k, up, dn, x, 3, sizes, -1, lo, hi);
    int32_t exp[] = {0, 1, 3};
    return open == 0 && check_bounds_eq("unique", 3, lo, hi, exp, exp) &&
        hx_lnat_energy(3, p, q, k, up, dn, lo) == hx_lnat_energy(3, p, q, k, up, dn, x) &&
        hx_lnat_energy(3, p, q, k, up, dn, hi) == hx_lnat_energy(3, p, q, k, up, dn, x);
}

static int test_tied_triangle(void) {
    int32_t p[] = {0, 1, 0};
    int32_t q[] = {1, 2, 2};
    int32_t k[] = {0, 0, 1};
    int32_t up[] = {1, 1, 1};
    int32_t dn[] = {1, 1, 1};
    int32_t sizes[] = {20, 5, 5};
    int32_t xs[3][3] = {{0, 0, 0}, {0, 0, 1}, {0, 1, 1}};
    int32_t exp_lo[] = {0, 0, 0};
    int32_t exp_hi[] = {0, 1, 1};
    for (int i = 0; i < 3; i++) {
        int32_t lo[3], hi[3], snap[3];
        memcpy(snap, xs[i], sizeof(snap));
        int64_t open = hx_level_open_turns(3, 3, p, q, k, up, dn, xs[i], 3, sizes, -1, lo, hi);
        if (open != 2 || memcmp(snap, xs[i], sizeof(snap)) != 0 ||
            !check_bounds_eq("tied_tri", 3, lo, hi, exp_lo, exp_hi) ||
            !brute_verify("tied_tri_brute", 3, 3, p, q, k, up, dn, xs[i], 0, 4, lo, hi)) {
            return 0;
        }
        int64_t ex = hx_lnat_energy(3, p, q, k, up, dn, xs[i]);
        if (hx_lnat_energy(3, p, q, k, up, dn, lo) != ex ||
            hx_lnat_energy(3, p, q, k, up, dn, hi) != ex) {
            return 0;
        }
    }
    int32_t k2[] = {0, 0, 2};
    int32_t x2[] = {0, 1, 2};
    int32_t lo2[3], hi2[3];
    int32_t exp_hi2[] = {0, 2, 2};
    int64_t open2 = hx_level_open_turns(3, 3, p, q, k2, up, dn, x2, 3, sizes, -1, lo2, hi2);
    return open2 == 2 && check_bounds_eq("tied_k2", 3, lo2, hi2, exp_lo, exp_hi2) &&
        brute_verify("tied_k2_brute", 3, 3, p, q, k2, up, dn, x2, 0, 4, lo2, hi2);
}

static int test_multi_component(void) {
    int32_t p[] = {0, 1, 0, 3, 4, 3};
    int32_t q[] = {1, 2, 2, 4, 5, 5};
    int32_t k[] = {0, 0, 1, 0, 0, 2};
    int32_t up[] = {1, 1, 1, 2, 2, 2};
    int32_t dn[] = {1, 1, 1, 2, 2, 2};
    int32_t sizes[] = {1, 100, 10, 5, 6, 50};
    int32_t x[] = {10, 10, 11, 20, 20, 22};
    int32_t lo[6], hi[6];
    int64_t open = hx_level_open_turns(6, 6, p, q, k, up, dn, x, 6, sizes, -1, lo, hi);
    int32_t exp_lo[] = {9, 10, 10, 20, 20, 22};
    int32_t exp_hi[] = {10, 10, 11, 22, 22, 22};
    int64_t ex = hx_lnat_energy(6, p, q, k, up, dn, x);
    return open == 4 && check_bounds_eq("multi_comp", 6, lo, hi, exp_lo, exp_hi) &&
        hx_lnat_energy(6, p, q, k, up, dn, lo) == ex &&
        hx_lnat_energy(6, p, q, k, up, dn, hi) == ex;
}

static int test_anchored(void) {
    int32_t p[] = {0, 1, 0, 0};
    int32_t q[] = {1, 2, 2, 3};
    int32_t k[] = {0, 0, 1, 0};
    int32_t up[] = {1, 1, 1, 5};
    int32_t dn[] = {1, 1, 1, 5};
    int32_t sizes[] = {1, 500, 500};
    int32_t x[] = {7, 7, 8, 7};
    int32_t lo[4], hi[4];
    int64_t open = hx_level_open_turns(4, 4, p, q, k, up, dn, x, 3, sizes, 3, lo, hi);
    int32_t exp_lo[] = {7, 7, 7, 7};
    int32_t exp_hi[] = {7, 8, 8, 7};
    if (open != 2 || !check_bounds_eq("anchored_main", 4, lo, hi, exp_lo, exp_hi)) {
        return 0;
    }

    int32_t mp[] = {0, 1, 0, 1};
    int32_t mq[] = {2, 3, 1, 2};
    int32_t mk[] = {0, 0, 0, 0};
    int32_t mup[] = {5, 1, 1, 1};
    int32_t mdn[] = {5, 1, 1, 1};
    int32_t msizes[] = {10, 10};
    int32_t mx[] = {0, 0, 0, 0};
    int32_t mlo[4], mhi[4];
    int64_t mopen = hx_level_open_turns(4, 4, mp, mq, mk, mup, mdn, mx, 2, msizes, 2, mlo, mhi);
    if (mopen < 0 ||
        !brute_verify("anchored_two_grounds", 4, 4, mp, mq, mk, mup, mdn, mx, 2, 3, mlo, mhi)) {
        return 0;
    }

    int32_t sp[] = {0, 1};
    int32_t sq[] = {2, 3};
    int32_t sk[] = {3, -4};
    int32_t sup[] = {5, 5};
    int32_t sdn[] = {5, 5};
    int32_t sx[] = {-3, 4, 0, 0};
    int32_t slo[4], shi[4];
    int64_t sopen = hx_level_open_turns(4, 2, sp, sq, sk, sup, sdn, sx, 2, msizes, 2, slo, shi);
    return sopen == 0 && check_bounds_eq("anchored_sep", 4, slo, shi, sx, sx);
}

static int test_unbounded_and_degenerate(void) {
    int32_t p[] = {0, 1};
    int32_t q[] = {1, 2};
    int32_t k[] = {0, 0};
    int32_t up[] = {0, 1};
    int32_t dn[] = {1, 0};
    int32_t sizes[] = {10, 5, 1};
    int32_t x[] = {0, 0, 0};
    int32_t lo[3], hi[3];
    int32_t exp_lo[] = {0, 0, INT32_MIN};
    int32_t exp_hi[] = {0, INT32_MAX, INT32_MAX};
    int64_t open = hx_level_open_turns(3, 2, p, q, k, up, dn, x, 3, sizes, -1, lo, hi);
    if (open != 2 || !check_bounds_eq("unbounded_hinge", 3, lo, hi, exp_lo, exp_hi)) {
        return 0;
    }

    int32_t dp[] = {0, 0, 1};
    int32_t dq[] = {0, 1, 2};
    int32_t dk[] = {5, 0, 0};
    int32_t dup[] = {3, 0, 2};
    int32_t ddn[] = {3, 0, 2};
    int32_t dx[] = {4, 9, 9};
    int32_t dlo[3], dhi[3];
    int64_t dopen = hx_level_open_turns(3, 3, dp, dq, dk, dup, ddn, dx, 3, sizes, -1, dlo, dhi);
    if (dopen != 0 || !check_bounds_eq("degenerate_zero", 3, dlo, dhi, dx, dx)) {
        return 0;
    }

    int32_t ip[] = {0};
    int32_t iq[] = {0};
    int32_t ik[] = {0};
    int32_t iup[] = {1};
    int32_t idn[] = {1};
    int32_t ix[] = {5};
    int32_t ilo[1], ihi[1];
    if (hx_level_open_turns(1, 0, ip, iq, ik, iup, idn, ix, 1, sizes, -1, ilo, ihi) != 0 ||
        ilo[0] != 5 || ihi[0] != 5) {
        return 0;
    }

    int32_t bad_p[] = {0};
    int32_t bad_q[] = {1};
    int32_t bad_k[] = {0};
    int32_t bad_u[] = {2};
    int32_t bad_d[] = {2};
    int32_t bad_x[] = {0, 1};
    int32_t bad_lo[2], bad_hi[2];
    return hx_level_open_turns(
               2, 1, bad_p, bad_q, bad_k, bad_u, bad_d, bad_x, 2, sizes, -1, bad_lo, bad_hi) == -1;
}

static int check_pin_tight(int32_t n, int32_t m, const int32_t *p, const int32_t *q,
    const int32_t *k, const int32_t *up, const int32_t *dn, const int32_t *x, int32_t root,
    int32_t v, int32_t target, int64_t opt_energy) {
    int32_t pp[64], qq[64], kk[64], uu[64], dd[64], tx[16];
    int64_t pin = 1000000;
    for (int32_t i = 0; i < m; i++) {
        pp[i] = p[i];
        qq[i] = q[i];
        kk[i] = k[i];
        uu[i] = up[i];
        dd[i] = dn[i];
    }
    pp[m] = root;
    qq[m] = v;
    kk[m] = target - x[root];
    uu[m] = (int32_t)pin;
    dd[m] = (int32_t)pin;
    memcpy(tx, x, (size_t)n * sizeof(*tx));
    int64_t log[3] = {0};
    if (hx_level_minimize(n, m + 1, pp, qq, kk, uu, dd, tx, 8, log) < 0) {
        return 0;
    }
    int64_t base_e = hx_lnat_energy(m, p, q, k, up, dn, tx);
    return tx[v] - tx[root] == target - x[root] && base_e > opt_energy;
}

static int test_random_fuzz(void) {
    for (int trial = 0; trial < 80; trial++) {
        int32_t n = rng_range(4, 8);
        int32_t m = rng_range(n, 20);
        int32_t p[64], q[64], k[64], up[64], dn[64], x[16], lo[16], hi[16], sizes[16];
        int32_t parent[16];
        for (int32_t i = 0; i < n; i++) {
            x[i] = 0;
            sizes[i] = rng_range(1, 50);
            parent[i] = i;
        }
        for (int32_t t = 0; t < m; t++) {
            int32_t a = rng_range(0, n - 2);
            int32_t b = rng_range(a + 1, n - 1);
            if (trial % 2 == 0) {
                p[t] = a;
                q[t] = b;
            } else {
                p[t] = rng_range(0, 1) ? a : b;
                q[t] = p[t] == a ? b : a;
            }
            k[t] = rng_range(-3, 3);
            up[t] = rng_range(1, 4);
            dn[t] = rng_range(1, 4);
            int32_t ra = find(parent, p[t]), rb = find(parent, q[t]);
            if (ra != rb) {
                parent[ra] = rb;
            }
        }
        int64_t log[3] = {0};
        if (hx_level_minimize(n, m, p, q, k, up, dn, x, 8, log) < 0) {
            return 0;
        }
        int32_t snap[16];
        memcpy(snap, x, (size_t)n * sizeof(*snap));
        int64_t open = hx_level_open_turns(n, m, p, q, k, up, dn, x, n, sizes, -1, lo, hi);
        if (open < 0 || memcmp(snap, x, (size_t)n * sizeof(*snap)) != 0) {
            fprintf(stderr, "fuzz %d: open_turns failed\n", trial);
            return 0;
        }
        int64_t ex = hx_lnat_energy(m, p, q, k, up, dn, x);
        if (hx_lnat_energy(m, p, q, k, up, dn, lo) != ex ||
            hx_lnat_energy(m, p, q, k, up, dn, hi) != ex) {
            fprintf(stderr, "fuzz %d: energy mismatch\n", trial);
            return 0;
        }
        int32_t comp_root[16];
        for (int32_t i = 0; i < n; i++) {
            comp_root[i] = -1;
        }
        for (int32_t i = 0; i < n; i++) {
            int32_t c = find(parent, i);
            if (ot_better_root(i, comp_root[c], n, sizes, -1)) {
                comp_root[c] = i;
            }
        }
        for (int32_t i = 0; i < n; i++) {
            if (lo[i] > x[i] || x[i] > hi[i]) {
                fprintf(stderr, "fuzz %d: x outside [lo, hi]\n", trial);
                return 0;
            }
            int32_t r = comp_root[find(parent, i)];
            if (i == r) {
                if (lo[i] != x[i] || hi[i] != x[i]) {
                    fprintf(stderr, "fuzz %d: root not fixed\n", trial);
                    return 0;
                }
                continue;
            }
            if (!check_pin_tight(n, m, p, q, k, up, dn, x, r, i, lo[i] - 1, ex) ||
                !check_pin_tight(n, m, p, q, k, up, dn, x, r, i, hi[i] + 1, ex)) {
                fprintf(stderr, "fuzz %d: bound not tight at v=%d\n", trial, i);
                return 0;
            }
        }
    }
    return 1;
}

static int test_parallel_and_cycle(void) {
    int32_t p[] = {0, 0, 1, 2, 0};
    int32_t q[] = {1, 1, 2, 3, 3};
    int32_t k[] = {0, 2, 0, 0, 2};
    int32_t up[] = {2, 2, 1, 1, 1};
    int32_t dn[] = {2, 2, 1, 1, 1};
    int32_t sizes[] = {10, 5, 5, 5};
    int32_t x[4] = {0};
    int64_t log[3] = {0};
    if (hx_level_minimize(4, 5, p, q, k, up, dn, x, 8, log) < 0) {
        return 0;
    }
    int32_t lo[4], hi[4];
    if (hx_level_open_turns(4, 5, p, q, k, up, dn, x, 4, sizes, -1, lo, hi) < 0) {
        return 0;
    }
    return brute_verify("parallel_cycle", 4, 5, p, q, k, up, dn, x, 0, 4, lo, hi);
}

int main(void) {
    if (!test_unique() || !test_tied_triangle() || !test_multi_component() || !test_anchored() ||
        !test_unbounded_and_degenerate() || !test_parallel_and_cycle() || !test_random_fuzz()) {
        return 1;
    }
    puts("open_turns_golden: passed");
    return 0;
}
