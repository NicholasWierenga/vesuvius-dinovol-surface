/* Optional CPU accelerators for sparsebank.py. No file or network access.
 * Build locally with normal IEEE floating point rules, never fast-math.
 * ABI v1: array dimensions and dtypes are checked by the Python caller. */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#define API __declspec(dllexport)
#else
#define API
#endif

enum { D = 480, K = 8, CACHE = 8192, MAX_N = 1048576, MAX_V = 131072 };

typedef struct {
    int32_t ids[K];
    double gram[K][K];
    int ready;
} Block;

API int dinovol_sparse_abi(void) { return 1; }

/* Use exact integer dot products. Every partial sum fits int32. */
static void fill(Block *b, const int32_t *ids, const int8_t *q, const float *scale)
{
    for (int i = 0; i < K; ++i) {
        const int8_t *a = q + D * ids[i];
        for (int j = 0; j <= i; ++j) {
            const int8_t *c = q + D * ids[j];
            int32_t s = 0;
            for (int k = 0; k < D; ++k) {
                s += (int32_t)a[k] * (int32_t)c[k];
            }
            const double value = (double)s * scale[ids[i]] * scale[ids[j]];
            b->gram[i][j] = value;
            b->gram[j][i] = value;
        }
    }
    memcpy(b->ids, ids, sizeof b->ids);
    b->ready = 1;
}

/* Input: int32[N,8] ids, float32[N,8] weights, int8[V,480] q,
 * float32[V] sanitized scales, float64[V] decoded vertex lengths.
 * Output: float32[N] inverse norms (NaN for invalid or uncertain rows)
 * and uint8[N] uncertainty flags. The caller handles flagged rows. */
API int dinovol_sparse_prepare_v1(
    int32_t n, int32_t v, const int32_t *ids, const float *weights,
    const int8_t *q, const float *scale, const double *lengths,
    float *inv, uint8_t *redo, double eps, double ratio)
{
    if (n < 1 || n > MAX_N || v < 1 || v > MAX_V) return -1;
    Block *cache = calloc(CACHE, sizeof(Block));
    if (!cache) return -2;
    for (int32_t r = 0; r < n; ++r) {
        inv[r] = NAN;
        redo[r] = 0;
        int32_t ix[K];
        double w[K], upper = 0.0;
        int valid = 1;
        for (int i = 0; i < K; ++i) {
            const int32_t id = ids[K*r+i];
            if (id < 0 || id >= v) {
                free(cache);
                return -1;
            }
            ix[i] = id;
            w[i] = weights[K*r+i];
            const double length = lengths[id];
            if (!isfinite(w[i]) || w[i] < 0.0 || (w[i] > 0.0 && length <= 0.0))
                valid = 0;
            upper += w[i] * length;
        }
        if (!valid || upper == 0.0) continue;
        /* Direct mapped, bounded even if every stencil differs. Check all
         * eight ids on every hit. A collision only causes recomputation. */
        Block *b = cache + (ix[0] % CACHE);
        if (!b->ready || memcmp(b->ids, ix, sizeof ix)) {
            fill(b, ix, q, scale);
        }
        double n2 = 0.0;
        for (int i = 0; i < K; ++i) {
            double t = 0.0;
            for (int j = 0; j < K; ++j) t += b->gram[i][j] * w[j];
            n2 += t * w[i];
        }
        const double bound = upper * ratio;
        if (n2 <= bound * bound || n2 <= 4.0 * eps * eps || upper > 1e35) {
            redo[r] = 1;
        } else {
            inv[r] = (float)(1.0 / sqrt(n2));
        }
    }
    free(cache);
    return 0;
}

/* Single-click projection of int8[V,480] onto float64[1,480].
 * Accumulate in double, round once to float32[V,1]. */
API int dinovol_sparse_project_v1(
    int32_t v, const int8_t *q, const double *unit, float *out)
{
    if (v < 1 || v > MAX_V) return -1;
    enum { LANES = 32 };
    _Static_assert(D % LANES == 0, "projection lanes must cover D");
    for (int i = 0; i < v; ++i) {
        double acc[LANES] = {0};
        for (int j = 0; j < D; j += LANES) {
            for (int k = 0; k < LANES; ++k)
                acc[k] += q[i*D+j+k] * unit[j+k];
        }
        double value = 0.0;
        for (int k = 0; k < LANES; ++k) value += acc[k];
        out[i] = (float)value;
    }
    return 0;
}
