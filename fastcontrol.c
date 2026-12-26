/* Streaming reference for 480-D row norms, no Gram matrix or field tensor.
 * Compile with ordinary IEEE semantics. The Python caller owns all buffers. */
#include <stdint.h>
#include <math.h>

#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API
#endif

enum { D = 480, LANES = 32, MAX_N = 1048576, MAX_V = 131072 };
_Static_assert(D % LANES == 0, "lanes must divide the channel count");

API int dinovol_fastcontrol_norms_v1(
    int32_t n, int32_t v, const int32_t *ids, const float *weights,
    const float *vertices, const uint8_t *ok, float *restrict lengths)
{
    if (n < 0 || n > MAX_N || v <= 0 || v > MAX_V) return -1;
    if (n && (!ids || !weights || !vertices || !ok || !lengths)) return -1;
    for (int r = 0; r < n; ++r) {
        const int32_t *ix = ids + 8 * r;
        for (int j = 0; j < 8; ++j)
            if ((uint32_t)ix[j] >= (uint32_t)v) return -1;
        if (!ok[r]) {
            lengths[r] = 0.0f;
            continue;
        }
        const float *w = weights + 8 * r;
        const float *a = vertices + D * ix[0], *b = vertices + D * ix[1];
        const float *c = vertices + D * ix[2], *d = vertices + D * ix[3];
        const float *e = vertices + D * ix[4], *f = vertices + D * ix[5];
        const float *g = vertices + D * ix[6], *h = vertices + D * ix[7];
        float sums[LANES] = {0};
        for (int base = 0; base < D; base += LANES) {
            for (int t = 0; t < LANES; ++t) {
                const int k = base + t;
                const float ab = a[k]*w[0] + b[k]*w[1];
                const float cd = c[k]*w[2] + d[k]*w[3];
                const float ef = e[k]*w[4] + f[k]*w[5];
                const float gh = g[k]*w[6] + h[k]*w[7];
                const float x = (ab + cd) + (ef + gh);
                sums[t] += x * x;
            }
        }
        double total = 0;
        for (int t = 0; t < LANES; ++t) total += sums[t];
        lengths[r] = (float)sqrt(total);
    }
    return 0;
}
