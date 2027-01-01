#ifndef HX_PSORT_H
#define HX_PSORT_H
#ifdef _OPENMP
#include <omp.h>
#endif
#include <stdlib.h>
#include <string.h>
typedef int (*HxCompare)(const void *, const void *);

static size_t hx_lower(const char *b, size_t n, size_t size, const char *key, HxCompare cmp) {
    size_t lo = 0, hi = n;
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2;
        if (cmp(b + mid * size, key) < 0)
            lo = mid + 1;
        else
            hi = mid;
    }
    return lo;
}

#define HX_MERGE(S)                                                                                \
    while (na && nb) {                                                                             \
        if (cmp(a, b) <= 0) {                                                                      \
            memcpy(out, a, (S));                                                                   \
            a += (S);                                                                              \
            na--;                                                                                  \
        } else {                                                                                   \
            memcpy(out, b, (S));                                                                   \
            b += (S);                                                                              \
            nb--;                                                                                  \
        }                                                                                          \
        out += (S);                                                                                \
    }

static inline __attribute__((always_inline)) void hx_merge(
    const char *a, size_t na, const char *b, size_t nb, char *out, size_t size, HxCompare cmp) {
    if (size == 4) {
        HX_MERGE(4)
    } else if (size == 8) {
        HX_MERGE(8)
    } else if (size == 16) {
        HX_MERGE(16)
    } else {
        HX_MERGE(size)
    }
    memcpy(out, a, na * size);
    memcpy(out + na * size, b, nb * size);
}

static inline __attribute__((always_inline)) void hx_psort(
    void *base, size_t n, size_t size, HxCompare cmp) {
#ifdef _OPENMP
    int threads = omp_get_max_threads(), parts = 1;
#else
    int threads = 1, parts = 1;
#endif
    while (parts < threads)
        parts *= 2;
    char *from = base, *to = n < 65536 || parts < 2 ? NULL : malloc(n * size);
    if (!to) {
        qsort(base, n, size, cmp);
        return;
    }
#define HX_CUT(i) (n * (size_t)(i) / (size_t)parts)
#pragma omp parallel for schedule(dynamic, 1)
    for (int i = 0; i < parts; i++)
        qsort(from + HX_CUT(i) * size, HX_CUT(i + 1) - HX_CUT(i), size, cmp);
    for (int wide = 1; wide < parts; wide *= 2) {
        int pieces = 2 * wide;
#pragma omp parallel for collapse(2) schedule(dynamic, 1)
        for (int i = 0; i < parts; i += 2 * wide)
            for (int s = 0; s < pieces; s++) {
                size_t lo = HX_CUT(i), mid = HX_CUT(i + wide), hi = HX_CUT(i + 2 * wide);
                const char *a = from + lo * size, *b = from + mid * size;
                size_t na = mid - lo, nb = hi - mid, a0 = na * (size_t)s / pieces,
                       a1 = na * (size_t)(s + 1) / pieces;
                size_t b0 = s ? hx_lower(b, nb, size, a + a0 * size, cmp) : 0;
                size_t b1 = s + 1 < pieces ? hx_lower(b, nb, size, a + a1 * size, cmp) : nb;
                hx_merge(a + a0 * size, a1 - a0, b + b0 * size, b1 - b0, to + (lo + a0 + b0) * size,
                    size, cmp);
            }
        char *t = from;
        from = to;
        to = t;
    }
    if (from != (char *)base) {
#pragma omp parallel for
        for (int i = 0; i < parts; i++)
            memcpy((char *)base + HX_CUT(i) * size, from + HX_CUT(i) * size,
                (HX_CUT(i + 1) - HX_CUT(i)) * size);
        to = from;
    }
    free(to);
#undef HX_CUT
}
#endif
