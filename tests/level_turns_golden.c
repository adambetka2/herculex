#include "../unroll/winding/level_solver.c"
#include <stdio.h>

static uint64_t state = 1;

static int32_t pick(int32_t n) { return (int32_t)((next_random(&state) >> 33) % (uint64_t)n); }

int main(void) {
    static const char *const ways[][2] = {{"HX_TURNS_RELOOK", "3"}, {"HX_TURNS_PLAIN", "1"},
        {"HX_TURNS_SHRINK", "0"}, {"HX_TURNS_RELOOK", "0.3"}, {"HX_TURNS_THREADS", "3"}};
    for (int puzzle = 0; puzzle < 150; puzzle++) {
        int32_t n = 2 + pick(puzzle % 3 ? 900 : 40), m = n * (1 + pick(5)), side = 1,
                spread = 1 + pick(12);
        while (side * side < n)
            side++;
        int32_t *data = calloc((size_t)5 * m + 2 * n, sizeof(int32_t));
        if (!data)
            return 1;
        int32_t *p = data, *q = p + m, *k = q + m, *up = k + m, *dn = up + m, *old = dn + m,
                *new = old + n;
        for (int32_t t = 0; t < m; t++) {
            p[t] = pick(n);
            q[t] = (p[t] + (pick(6) ? 1 + pick(2) * (side - 1) : 1 + pick(n - 1))) % n;
            k[t] = pick(5) ? (q[t] / side - p[t] / side) * spread / side : pick(5) - 2;
            up[t] = 1 + pick(200);
            dn[t] = pick(2) ? up[t] : 1 + pick(200);
        }
        int32_t step = 1 << pick(6);
        int64_t a[3], b[3];
        setenv("HX_TURNS_OLD", "1", 1);
        int64_t first = hx_level_minimize(n, m, p, q, k, up, dn, old, step, a);
        unsetenv("HX_TURNS_OLD");
        for (size_t w = 0; w < sizeof(ways) / sizeof(*ways); w++) {
            memset(new, 0, (size_t)n * sizeof(*new));
            setenv(ways[w][0], ways[w][1], 1);
            int64_t second = hx_turns_minimize(n, m, p, q, k, up, dn, new, step, b);
            unsetenv(ways[w][0]);
            if (first < 0 || first != second || memcmp(a, b, sizeof(a)) != 0 ||
                memcmp(old, new, (size_t)n * sizeof(*new)) != 0) {
                fprintf(stderr, "puzzle %d, %s=%s: not the same turns\n", puzzle, ways[w][0],
                    ways[w][1]);
                return 1;
            }
        }
        free(data);
    }
    return 0;
}
