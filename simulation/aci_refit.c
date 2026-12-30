#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint64_t state[4] = {1234567, 987654321, 5555, 777};
static uint64_t counter;

static uint64_t rotate(uint64_t x, int bits) { return (x << bits) | (x >> (64 - bits)); }

static double evaluation_draw(void) {
    uint64_t value = rotate(5 * state[1], 7) * 9;
    uint64_t shift = state[1] << 17;
    state[2] ^= state[0];
    state[3] ^= state[1];
    state[1] ^= state[2];
    state[0] ^= state[3];
    state[2] ^= shift;
    state[3] = rotate(state[3], 45);
    return (value >> 11) * 0x1.0p-53;
}

static double tuning_draw(void) {
    counter += 0x9e3779b97f4a7c15ULL;
    uint64_t x = counter;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return ((x ^ (x >> 31)) >> 11) * 0x1.0p-53;
}

typedef struct {
    double step, target, mean, se;
    int peak;
} Result;

static Result simulate(int window, long rounds, double step, double target, int seed) {
    unsigned char *miss = calloc(window, 1);
    if (!miss) exit(1);
    counter = seed * 7919 + 13;
    double q = .25, sum = 0, square = 0, cost = 0;
    int live = 0, pos = 0, peak = 0;
    long batch = rounds / 20;
    for (long t = -20L * window; t < rounds; t++) {
        live -= miss[pos];
        double u = seed ? tuning_draw() : evaluation_draw();
        double issued = live == window / 4 ? 0 : (q < 0 ? 0 : (q > 1 ? 1 : q));
        int bit = u < issued;
        miss[pos] = bit;
        live += bit;
        if (live > peak) peak = live;
        if (++pos == window) pos = 0;
        q += step * (target - (u < q));
        if (t < 0) continue;
        cost += 1.125 * (.25 - bit) + (issued - .25) * (issued - .25) / 4;
        if ((t + 1) % batch == 0) {
            double value = cost / batch * pow(window, 2. / 3);
            sum += value;
            square += value * value;
            cost = 0;
        }
    }
    free(miss);
    double mean = sum / 20;
    return (Result){step, target, mean, sqrt(fmax(0, square / 20 - mean * mean) / 19), peak};
}

int main(int argc, char **argv) {
    if (argc != 2) return 1;
    int window = atoi(argv[1]);
    if (window < 256 || window > 1048576 || window % 4) return 1;
    double scale = cbrt(window);
    long steps = 20 * ceil(fmax(2097152, 64. * window) / 20);
    long blocks = 20 * ceil(fmax(134217728. / window, 640) / 20);
    Result best = {.mean = INFINITY};
    double log_step = 0, offset = 0;
    puts("seed,step,target,mean,se,peak");
    for (int seed = 5; seed <= 6; seed++) {
        double left = seed == 5 ? -3 : log_step - .4;
        double bottom = seed == 5 ? -4 : offset - .4;
        int side = seed == 5 ? 13 : 5;
        double delta = seed == 5 ? .5 : .2;
        double x = left;
        for (int i = 0; i < side; i++, x += delta) {
            double y = bottom;
            for (int j = 0; j < side; j++, y += delta) {
                double step = exp(x) / (scale * scale);
                Result trial = simulate(window, steps, step, .25 - y * scale / window, seed);
                printf("%d,%.17g,%.17g,%.17g,%.17g,%d\n", seed, step, trial.target, trial.mean,
                       trial.se, trial.peak);
                if (trial.mean < best.mean) {
                    best = trial;
                    log_step = x;
                    offset = y;
                }
            }
        }
    }
    Result test = simulate(window, blocks * window, best.step, best.target, 0);
    printf("0,%.17g,%.17g,%.17g,%.17g,%d\n", test.step, test.target, test.mean, test.se, test.peak);
    return test.peak > window / 4;
}
