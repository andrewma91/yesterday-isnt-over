#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef double real;
static uint64_t s[4];

static uint64_t rotate(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }

static void seed(uint64_t x) {
    for (int j = 0; j < 4; j++) {
        x += 0x9e3779b97f4a7c15ULL;
        uint64_t z = x;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        s[j] = z ^ (z >> 31);
    }
}

static real draw(void) {
    uint64_t u = rotate(5 * s[1], 7) * 9;
    uint64_t t = s[1] << 17;
    s[2] ^= s[0];
    s[3] ^= s[1];
    s[1] ^= s[2];
    s[0] ^= s[3];
    s[2] ^= t;
    s[3] = rotate(s[3], 45);
    return (u >> 11) * 0x1p-53;
}

static void fail(const char *msg) {
    fprintf(stderr, "%s\n", msg);
    exit(1);
}

static real width(real q, int f) {
    if (f == 0) return 1 - 1.25 * q + q * q / 4;
    if (f == 1) return (exp(-2 * q) - exp(-2)) / (1 - exp(-2));
    if (f == 2) return (1 - q) * (1 - q) * (1 - q);
    return (1 - q) / (1 + 3 * q);
}

static int W, k, n, d, H, *top, *step;
static real a;

static int start(int i) { return (n - 1 - i) * (d + 1) + (d + 1) / 2; }

typedef struct {
    int lo, hi;
} Range;

// Only heights in [lo, hi) can reach a remaining endpoint.
static void back(real *restrict out, const real *v, int c, int m, const Range *bounds) {
    int jump = step[c];
    int lo = bounds[c].lo * m, hi = bounds[c].hi * m;
    int offset = jump * m;
    if (lo) memset(out, 0, lo * sizeof(real));
    if (hi < top[c] * m) memset(out + hi, 0, (top[c] * m - hi) * sizeof(real));

    if (lo < (bounds[c + 1].lo + jump) * m) {
        for (int j = lo; j < lo + m; j++)
            out[j] = a * v[j - offset + m];
        lo += m;
    }
    if (hi == (bounds[c + 1].hi + jump) * m && hi > lo) {
        hi -= m;
        for (int j = hi; j < hi + m; j++)
            out[j] = (1 - a) * v[j - offset];
    }
    for (int j = lo; j < hi; j++) {
        real left = (1 - a) * v[j - offset];
        out[j] = left + a * v[j - offset + m];
    }
}

// basis changes cancel in the ratio of the determinants
static void orthogonalize(real *u, int count, int stride, int gap, int height) {
    for (int i = 0; i < count; i++) {
        real *x = u + i * gap;
        for (int pass = 0; pass < 2; pass++) {
            for (int j = 0; j < i; j++) {
                real *v = u + j * gap;
                real dot = 0;
                for (int r = 0; r < height * stride; r += stride)
                    dot += x[r] * v[r];
                for (int r = 0; r < height * stride; r += stride)
                    x[r] -= dot * v[r];
            }
            real norm = 0;
            for (int r = 0; r < height * stride; r += stride)
                norm += x[r] * x[r];
            if (!(norm > 0)) fail("singular frame");
            real scale = 1 / sqrt(norm);
            for (int r = 0; r < height * stride; r += stride)
                x[r] *= scale;
        }
    }
}

// both first rows use the same cofactors, a null vector of the lower rows
static void normal(const real *rows, int m, real *v) {
    real b[32][32];
    int p[32];
    for (int i = 0; i < m; i++) {
        p[i] = i;
        if (i < m - 1) memcpy(b[i], rows + i * m, m * sizeof(real));
    }
    for (int i = 0; i < m - 1; i++) {
        for (int j = i + 1; j < m; j++) {
            if (fabs(b[i][p[i]]) >= fabs(b[i][p[j]])) continue;
            int tmp = p[i];
            p[i] = p[j];
            p[j] = tmp;
        }
        if (!b[i][p[i]]) fail("zero pivot");
        for (int j = i + 1; j < m - 1; j++) {
            real r = b[j][p[i]] / b[i][p[i]];
            for (int t = i + 1; t < m; t++)
                b[j][p[t]] -= r * b[i][p[t]];
        }
    }
    v[p[m - 1]] = 1;
    for (int i = m - 2; i >= 0; i--) {
        real z = 0;
        for (int j = i + 1; j < m; j++)
            z -= b[i][p[j]] * v[p[j]];
        v[p[i]] = z / b[i][p[i]];
    }
}

static real request(real *rows, real *v, int c, int y, int m) {
    real w[32], mass[2] = {0, 0};
    normal(rows, m, w);
    for (int b = 0; b < 2; b++) {
        int r = y + b - step[c];
        if (r < 0 || r >= top[c + 1]) continue;
        for (int j = 0; j < m; j++)
            mass[b] += w[j] * v[r * m + j];
        mass[b] *= b ? a : 1 - a;
    }
    real q = mass[1] / (mass[0] + mass[1]);
    if (!(q >= -1e-7 && q <= 1 + 1e-7)) fail("unstable determinant");
    return fmax(0, fmin(q, 1));
}

static void move(real *u, real *row, real *v, int jump, int y, int next, int m) {
    if (jump) {
        for (int r = 0; r < y; r++)
            u[r] = a * u[r] + (1 - a) * u[r + 1];
    } else {
        for (int r = y; r > 0; r--)
            u[r] = (1 - a) * u[r] + a * u[r - 1];
        u[0] *= 1 - a;
    }
    for (int j = 0; j < m; j++)
        row[j] -= u[next] * v[next * m + j];
    for (int r = next; r <= y; r++)
        u[r] = 0;
}

static real *alloc(size_t frames) {
    real *buf = calloc(frames * H * n, sizeof(real));
    if (!buf) fail("allocation failed");
    return buf;
}

static void random64(uint64_t x, int length) {
    uint64_t state[312];
    for (int i = 0; i < 312; i++) {
        state[i] = x;
        x = 6364136223846793005ULL * (x ^ (x >> 62)) + i + 1;
    }
    for (int j = 0; j < length; j++) {
        int i = j % 312;
        uint64_t mask = 0x7fffffff;
        uint64_t u = (state[i] & ~mask) | (state[(i + 1) % 312] & mask);
        x = state[(i + 156) % 312] ^ (u >> 1);
        if (u & 1) x ^= 0xb5026f5aa96619e9ULL;
        state[i] = x;
        x ^= (x >> 29) & 0x5555555555555555ULL;
        x ^= (x << 17) & 0x71d67fffeda60000ULL;
        x ^= (x << 37) & 0xfff7eee000000000ULL;
        x ^= x >> 43;
        fwrite(&x, sizeof(x), 1, stdout);
    }
}

static int *tree, *history, live, peak, missed;
static real *scores, *obs, total, adjusted;

static FILE *audit;

static int issue(real q, int i) {
    if (!i) {
        if (fread(obs, 4 * sizeof(real), W, stdin) != (size_t)W) fail("short stream");
        memset(tree, 0, (W + 1) * sizeof(int));
    }
    if (live - history[i] == k) q = 0;
    int t = i + 1, index = (int)obs[4 * i];
    real center = obs[4 * i + 1], score = obs[4 * i + 2], coin = obs[4 * i + 3];
    if (index < 1 || index > W || !(q >= 0 && q <= 1)) fail("bad rank or risk");
    real r = t * (1 - q), frac = r - floor(r);
    int z = (int)r + (coin < frac), bit = z == 0;
    real width = z == t;
    real cut = width;
    if (z && z < t) {
        // ranks are compressed offline, but only past scores enter this tree
        int pos = 0;
        for (int step = W; step; step /= 2) {
            int p = pos + step;
            if (p <= W && tree[p] < z) {
                z -= tree[p];
                pos = p;
            }
        }
        if (pos >= W) fail("missing cutoff");
        cut = scores[pos + 1];
        bit = index > pos + 1;
        width = center < 0 ? cut : fmin(1, center + cut) - fmax(0, center - cut);
    }
    if (audit) {
        real record[] = {q, cut, width};
        if (fwrite(record, sizeof(real), 3, audit) != 3) fail("audit write failed");
    }
    scores[index] = score;
    for (int j = index; j <= W; j += j & -j)
        tree[j]++;
    live += bit - history[i];
    history[i] = bit;
    if (live > k) fail("quota violation");
    if (live > peak) peak = live;
    missed += bit;
    total += width;
    real v = (q * (1 - q) + frac * (1 - frac) / t) / (t + 1);
    adjusted += 1.125 * (.25 - bit) + .25 * ((q - .25) * (q - .25) + v);
    return bit;
}

static void group(int f, int trace) {
    int block = 4 * (d + 1) * (d + 1);
    if (block > 16384) block = 16384;
    if (block > W) block = W;
    int chunk = (int)ceil(sqrt(block));
    int len = (W + block - 1) / block;
    real *saved = alloc(len + 1), *mid = alloc(chunk + 1), *buf = alloc(chunk + 1);
    real *u = alloc(1), rows[32 * 32];
    int *path = calloc(W + 1, sizeof(int));
    Range *bounds = calloc(W + 1, sizeof(Range));
    if (!path || !bounds) fail("allocation failed");
    for (int c = 0; c <= W; c++)
        top[c] = H;
    real slope[] = {1.25 - a / 2, 2 * exp(-2 * a) / (1 - exp(-2)), 3 * (1 - a) * (1 - a),
                    4 / pow(1 + 3 * a, 2)};
    real loss = 0, longest = 0;
    int full = 0;
    clock_t begin = clock();
    for (int i = 0; i < n; i++) {
        int m = n - i, size = m * H, y = start(i);
        path[0] = y;
        bounds[W] = (Range){start(n - 1), y + 1};
        for (int c = W - 1; c >= 0; c--) {
            int lo = bounds[c + 1].lo + step[c] - 1;
            int hi = bounds[c + 1].hi + step[c];
            bounds[c] = (Range){lo > 0 ? lo : 0, hi < top[c] ? hi : top[c]};
        }
        real *end = saved + (size_t)len * size;
        memset(end, 0, size * sizeof(real));
        memset(u, 0, size * sizeof(real));
        for (int j = 0; j < m; j++) {
            end[start(i + j) * m + j] = 1;
            if (j) u[(j - 1) * H + start(i + j)] = 1;
        }

        clock_t t = clock();
        real *cur = end;
        for (int c = W - 1; c >= block; c--) {
            real *out = buf + (c % 2) * size;
            back(out, cur, c, m, bounds);
            cur = out;
            if (c % block == 0) {
                orthogonalize(cur, m, m, 1, top[c]);
                memcpy(saved + (size_t)(c / block) * size, cur, size * sizeof(real));
            }
        }
        longest = fmax(longest, (real)(clock() - t) / CLOCKS_PER_SEC);

        for (int b = 0; b < len; b++) {
            int lo = b * block, hi = lo + block < W ? lo + block : W;
            int parts = (hi - lo + chunk - 1) / chunk;
            cur = saved + (size_t)(b + 1) * size;
            memcpy(mid + parts * size, cur, size * sizeof(real));
            for (int c = hi - 1; c >= lo + chunk; c--) {
                real *out = buf + (c % 2) * size;
                back(out, cur, c, m, bounds);
                cur = out;
                if ((c - lo) % chunk == 0)
                    memcpy(mid + (c - lo) / chunk * size, cur, size * sizeof(real));
            }
            if (b) orthogonalize(u, m - 1, 1, H, y);
            for (int j = 0; j < parts; j++) {
                int l = lo + j * chunk, r = l + chunk < hi ? l + chunk : hi;
                memcpy(buf + (r - l) * size, mid + (j + 1) * size, size * sizeof(real));
                for (int c = r - 1; c >= l; c--)
                    back(buf + (c - l) * size, buf + (c - l + 1) * size, c, m, bounds);

                memset(rows, 0, sizeof(real) * m * (m - 1));
                int high = y < bounds[l].hi ? y : bounds[l].hi;
                for (int p = 0; p < m - 1; p++)
                    for (int z = bounds[l].lo; z < high; z++)
                        for (int h = 0; h < m; h++)
                            rows[p * m + h] += u[p * H + z] * buf[z * m + h];

                for (int c = l; c < r; c++) {
                    real *v = buf + (c - l + 1) * size;
                    real q = request(rows, v, c, y, m);
                    int bit = obs ? issue(q, c) : draw() < q;
                    int next = y + bit - step[c];
                    if (next < 0 || next >= top[c + 1]) fail("wall crossed");
                    if (trace) printf("%.17g %d %d\n", q, bit, next);
                    full += q == 0;
                    loss += width(q, f) - width(a, f) + slope[f] * (q - a);
                    for (int p = 0; p < m - 1; p++)
                        move(u + p * H, rows + p * m, v, step[c], y, next, m);
                    path[c + 1] = y = next;
                }
            }
        }
        if (y != start(i)) fail("endpoint missed");
        memcpy(top, path, (W + 1) * sizeof(int));
    }
    real cost = (slope[f] * d + loss / n) / cbrt(W);
    if (!trace && !obs)
        printf("%.12g %d %.8g %.8g\n", cost, full, (real)(clock() - begin) / CLOCKS_PER_SEC,
               longest);
    free(u);
    free(saved);
    free(buf);
    free(mid);
    free(bounds);
    free(path);
}

static void aci(real eta, real target, int blocks) {
    int *bits = calloc(W, sizeof(int));
    if (!bits || blocks < 20 || blocks % 20) fail("use a multiple of 20 blocks");
    real q = a, sum[20] = {0};
    int live = 0;
    for (int b = -20; b < blocks; b++) {
        for (int t = 0; t < W; t++) {
            live -= bits[t];
            real u = draw();
            real issued = live == k ? 0 : fmin(1, fmax(0, q));
            bits[t] = u < issued;
            live += bits[t];
            if (b >= 0) sum[b / (blocks / 20)] += 1.125 * (a - bits[t]) + pow(issued - a, 2) / 4;
            q += eta * (target - (u < q));
        }
    }
    for (int i = 0; i < 20; i++)
        printf("%.12g\n", sum[i] / cbrt(W) / (blocks / 20));
    free(bits);
}

typedef struct {
    real mass, cost;
} State;

typedef struct {
    int lo, hi;
    real center;
} Band;

static Band limits(int B, int b, int r, int wide) {
    real slope = (real)(k - d) / W;
    real shape = wide ? fmin(1, 2 * d * slope) : 1;
    real w = sqrt(d * d + shape * fmin(r, W - r) / B);
    real center = slope * r + (.5 * (B - 1) - b) * (w - d);
    real radius = (wide ? .3 : .125) * w + 1e-10;
    int l = fmax(0, ceil(center - radius));
    int h = fmin(fmin(r, k), floor(center + radius));
    if (l > h) fail("empty band");
    return (Band){l, h, center};
}

static void bands(int B, int wide) {
    k = W / 4;
    d = wide || B > 8 ? B : 8;
    if (B < 2 || B > 128 || d >= k) fail("bad band");
    State *a = calloc(k + 2, sizeof(State)), *z = calloc(k + 2, sizeof(State));
    if (!a || !z) fail("allocation failed");
    for (int b = 0; b < B; b++) {
        Band next = limits(B, b, W, wide);
        for (int m = next.lo; m <= next.hi; m++)
            a[m] = (State){1, 1.125 * (k - m)};
        real logp = 0;
        for (int r = W - 1; r >= 0; r--) {
            Band cur = limits(B, b, r, wide);
            real p = next.center - cur.center, scale = 0;
            if (p <= 0 || p >= 1) fail("bad proposal");
            if (b && cur.hi + limits(B, b - 1, W, wide).hi - limits(B, b - 1, r, wide).lo > k)
                fail("unsafe crossing");
            for (int m = cur.lo; m <= cur.hi; m++) {
                State left = a[m], right = a[m + 1];
                real u = m >= next.lo && m <= next.hi ? (1 - p) * left.mass : 0;
                real v = m + 1 >= next.lo && m + 1 <= next.hi ? p * right.mass : 0;
                real q = u + v ? v / (u + v) : 0;
                z[m].mass = u + v;
                z[m].cost = (1 - q) * left.cost + q * right.cost + .25 * (q - .25) * (q - .25);
                scale = fmax(scale, u + v);
            }
            if (scale <= 0) fail("no continuation");
            logp += log(scale);
            for (int m = cur.lo; m <= cur.hi; m++)
                z[m].mass /= scale;
            State *tmp = a;
            a = z;
            z = tmp;
            next = cur;
        }
        if (a[0].mass <= 0) fail("unreachable band");
        printf("%.14g %.14g\n", a[0].cost / cbrt(W), logp);
    }
    free(a);
    free(z);
}

static void play(int mode, int start_d, int fit_d, int blocks) {
    if (W != 65536 || k < 1 || k >= W || blocks < 2 || (blocks - 2) % 16) fail("bad deployment");
    tree = calloc(W + 1, sizeof(int));
    history = calloc(W, sizeof(int));
    scores = calloc(W + 1, sizeof(real));
    obs = calloc(4 * W, sizeof(real));
    if (!tree || !history || !scores || !obs) fail("allocation failed");

    if (mode == 0) {
        int join = 2 * ((start_d < fit_d ? start_d : fit_d) / 2);
        int reserve = start_d > fit_d ? start_d : fit_d;
        if (reserve > k || start_d < 1 || fit_d < 1 || reserve > 256) fail("bad reserve");
        for (int b = 0; b < blocks; b += n) {
            n = b < 2 ? 1 : 16;
            d = b == 0 ? start_d : (b == 1 ? join : fit_d);
            H = n * (d + 1);
            int m = k - (b == 1 ? reserve : d);
            for (int64_t i = 0; i < W; i++)
                step[i] = (i + 1) * m / W - i * m / W;
            group(0, 0);
        }
    } else {
        real *q = calloc(k + 1, sizeof(real));
        if (!q || fread(q, sizeof(real), k + 1, stdin) != (size_t)(k + 1)) fail("missing baseline");
        int remaining = start_d;
        for (int b = 0; b < blocks; b++) {
            for (int i = 0; i < W; i++) {
                int bridge = !b && mode == 1;
                real v = bridge ? (real)remaining / (W - i) : q[live - history[i]];
                int bit = issue(v, i);
                if (bridge) remaining -= bit;
            }
        }
        free(q);
    }
    printf("%.15g %.15g %d %d\n", total / W / blocks, adjusted / cbrt(W) / blocks, missed, peak);
    free(tree);
    free(history);
    free(scores);
    free(obs);
}

int main(int argc, char **argv) {
    if (argc == 4 && !strcmp(argv[1], "rng")) {
        random64(strtoull(argv[2], NULL, 10), atoi(argv[3]));
        return 0;
    }
    if (argc == 9 && !strcmp(argv[1], "play")) {
        audit = fopen(argv[8], "wb");
        if (!audit) fail("cannot open audit file");
    } else if (argc != 8) fail("use: sim curve W k n d first groups (negative groups for trace)");
    W = atoi(argv[2]);
    if (W < 2 || W > 2000000) fail("bad window");
    if (!strcmp(argv[1], "bands")) {
        bands(atoi(argv[3]), atoi(argv[4]));
        return 0;
    }
    if (!strcmp(argv[1], "aci")) {
        k = W / 4;
        a = .25;
        seed(strtoull(argv[6], NULL, 10));
        aci(atof(argv[3]), atof(argv[4]), atoi(argv[5]));
        return 0;
    }
    if (!strcmp(argv[1], "play")) {
        k = atoi(argv[3]);
        a = (real)k / W;
        top = calloc(W + 1, sizeof(int));
        step = calloc(W, sizeof(int));
        if (!top || !step) fail("allocation failed");
        play(atoi(argv[4]), atoi(argv[5]), atoi(argv[6]), atoi(argv[7]));
        if (audit && fclose(audit)) fail("audit close failed");
        free(top);
        free(step);
        return 0;
    }
    int f = atoi(argv[1]);
    k = atoi(argv[3]);
    n = atoi(argv[4]);
    d = atoi(argv[5]);
    int first = atoi(argv[6]), groups = atoi(argv[7]);
    if (k == W && groups >= 0) fail("edge case only supported for traces");
    if (f < 0 || f > 3 || k <= 0 || k > W || n < 1 || n > 32 || d < 0 || d > k || d > 256)
        fail("bad parameters");
    H = n * (d + 1);
    a = k == W ? .5 : (real)k / W;
    top = calloc(W + 1, sizeof(int));
    step = calloc(W, sizeof(int));
    if (!top || !step) fail("allocation failed");
    for (int64_t i = 0; i < W; i++)
        step[i] = (i + 1) * (k - d) / W - i * (k - d) / W;
    // older finite runs used one continuous stream per batch
    if (first < 0) seed(-first);
    for (int i = 0; i < abs(groups); i++) {
        if (first >= 0) seed(20270000ULL + 1000003ULL * f + 7919ULL * W + 104729ULL * (first + i));
        group(f, groups < 0);
        fflush(stdout);
    }
    free(top);
    free(step);
    return 0;
}
