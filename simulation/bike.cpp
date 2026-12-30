// Evaluate the empirical score law exactly up to floating point, including t=1.
// Build the terminal expected-width vector by binomial jumps. Integrate a
// local quadratic on the same fixed band, keeping both tails and endpoints.
// Descend t by deleting one exchangeable score. Never materialize W^2 arrays.
#include <algorithm>
#include <cassert>
#include <cmath>
#include <stdexcept>
#include <string>
#include <fstream>
#include <vector>
#include <sstream>
#include <iomanip>

using namespace std;
using Vec = vector<double>;
constexpr int W = 65536, M = 5120, N = 24, R = 192;
constexpr double a = 6554. / W, h = a / 2;
constexpr double lower = 1 - a - h, upper = 1 - a + h;
struct Pair {
    double real, proxy;
};
Vec centers, radii, g;
double step(double q) {
    if (q == 0) return 1000;
    if (q == 1) return 0;
    return g[max(1, int(ceil((1 - q) * M))) - 1];
}
// Binomial pmf, normalized using ratios from a mode. At most (n+1)*1e-28
// in unnormalized weight can be omitted from the two monotone tails.
void jump(int n, double x, double scale, Vec &d) {
    if (!scale) return;
    assert(x > 0 && x < 1);
    int m = int((n + 1) * x);
    Vec p;
    p.reserve(4096);
    double y = x / (1 - x), v = 1, tot = 1;
    int lo = m, hi = m;
    while (lo > 0 && v > 1e-28) {
        v *= lo / ((n - lo + 1) * y);
        p.push_back(v);
        tot += v;
        --lo;
    }
    reverse(p.begin(), p.end());
    p.push_back(1);
    v = 1;
    while (hi < n && v > 1e-28) {
        v *= (n - hi) * y / (hi + 1);
        p.push_back(v);
        tot += v;
        ++hi;
    }
    scale /= tot;
    for (int j = lo; j <= hi; j++)
        d[j] += scale * p[j - lo];
}
// For Z ~ Beta(j,W-j), E[Z^m I(lower<Z<upper)] follows by shifting j to j+m.
Vec inside(int m) {
    int n = W - 1 + m;
    Vec d(n + 1, 0), z(W + 1);
    jump(n, lower, 1, d);
    jump(n, upper, -1, d);
    double acc = 0;
    for (int j = 1; j <= n; j++) {
        acc += d[j - 1];
        if (j > m && j < W + m) {
            int i = j - m;
            double f = 1;
            for (int k = 0; k < m; k++)
                f *= double(i + k) / (W + k);
            z[i] = acc * f;
        }
    }
    return z;
}
double A, B, C;
double parabola(double q) { return A + B * (q - a) + C * (q - a) * (q - a); }
vector<Pair> terminal() {
    Vec d(W), outer(W);
    for (int i = 1; i < M; i++) {
        double x = double(i) / M;
        jump(W - 1, x, g[i] - g[i - 1], d);
        if (x < lower || x > upper) jump(W - 1, x, g[i] - g[i - 1], outer);
    }
    assert(lower * M != floor(lower * M) && upper * M != floor(upper * M));
    jump(W - 1, lower, -step(1 - lower), outer);
    jump(W - 1, upper, step(1 - upper), outer);
    auto z0 = inside(0), z1 = inside(1), z2 = inside(2);
    double b = 1 - a;
    vector<Pair> r(W + 1);
    double sum = g[0], out = g[0];
    r[0] = {0, 0};
    r[W] = {1000, 1000};
    for (int j = 1; j < W; j++) {
        sum += d[j - 1];
        out += outer[j - 1];
        r[j] = {sum, out + parabola(1) * z0[j] - (B + 2 * b * C) * z1[j] + C * z2[j]};
        assert(sum >= r[j - 1].real && sum <= 1000 && r[j].proxy > 0 && r[j].proxy < 1000);
    }
    return r;
}
inline Pair blend(const Pair &x, const Pair &y, double f) {
    return {x.real + f * (y.real - x.real), x.proxy + f * (y.proxy - x.proxy)};
}
void load_bank() {
    ifstream in("data/bike.csv");
    string line;
    getline(in, line);
    while (getline(in, line)) {
        replace(line.begin(), line.end(), ',', ' ');
        istringstream row(line);
        double center, score;
        if (!(row >> center >> score)) throw runtime_error("invalid Bike row");
        centers.push_back(center);
        radii.push_back(score);
    }
    if (radii.size() != M) throw runtime_error("wrong Bike bank size");
    sort(radii.begin(), radii.end());
    for (double radius : radii) {
        double width = 0;
        for (double x : centers)
            width += min(x, radius) + min(1 - x, radius);
        g.push_back(1000 * width / M);
    }
    A = step(a);
    B = (step(a + h) - step(a - h)) / (2 * h);
    C = (step(a + h) + step(a - h) - 2 * A) / (2 * h * h);
}

int main(int argc, char **argv) {
    if (argc != 3) return 1;
    load_bank();
    string folder = argv[1];
    int streams = stoi(argv[2]);
    if (streams < 1 || streams > N) return 1;
    vector<ifstream> files(streams);
    for (int i = 0; i < streams; i++) {
        files[i].open(folder + "/" + to_string(i) + ".bin", ios::binary);
        if (!files[i]) throw runtime_error("missing stream");
    }
    const Vec edges = {0,    .025, .05,  .075, .085, .09,  .095, .0975, .1, .1025,
                       .105, .11,  .115, .125, .15,  .175, .2,   .25,   .5, 1};
    const int bins = edges.size() + 1;
    vector<Pair> totals(3 * streams), bands(bins);
    vector<long long> mass(2 * bins);
    auto ranks = terminal();
    vector<Pair> next(W + 1);
    constexpr int tile = 512;
    Vec requests(tile * R * streams);
    for (int t = W; t > 0; --t) {
        if (t % tile == 0) {
            for (int row = 0; row < R * streams; row++) {
                auto &file = files[row / R];
                file.seekg(((row % R) * W + t - tile) * sizeof(double));
                file.read(reinterpret_cast<char *>(&requests[row * tile]), tile * sizeof(double));
                if (!file) throw runtime_error("incomplete stream");
            }
        }
        auto at = [&](double q) {
            double x = t * (1 - q);
            int j = int(x);
            return j == t ? ranks[t] : blend(ranks[j], ranks[j + 1], x - j);
        };
        double base = at(a).real;
        for (int row = 0; row < R * streams; row++) {
            double q = requests[row * tile + (t - 1) % tile];
            if (!(q >= 0 && q <= 1)) throw runtime_error("invalid request");
            Pair value = at(q);
            auto &total = totals[row / 64];
            total.real += value.real;
            total.proxy += value.proxy;
            int policy = (row % R) / 64;
            if (policy == 2) continue;
            int bin =
                q == 1 ? bins - 1 : lower_bound(edges.begin(), edges.end(), q) - edges.begin();
            mass[policy * bins + bin]++;
            int sign = policy == 0 ? 1 : -1;
            bands[bin].real += sign * (value.real - base);
            bands[bin].proxy += sign * (value.proxy - base);
        }
        if (t > 1) {
            next[0] = {0, 0};
            next[t - 1] = {1000, 1000};
            for (int j = 1; j < t - 1; j++)
                next[j] = blend(ranks[j], ranks[j + 1], double(j) / (t - 1));
            ranks.swap(next);
        }
    }
    double rounds = 64. * W;
    ofstream audit(folder + "/expected.csv"), hist(folder + "/bands.csv");
    audit << setprecision(17) << "expected,local\n";
    for (auto total : totals)
        audit << total.real / rounds << ',' << total.proxy / rounds << '\n';
    hist << setprecision(17) << "hi,tail_mass,count_mass,expected_diff,local_diff\n";
    double n = streams * rounds;
    for (int j = 0; j < bins; j++) {
        hist << (j == bins - 1 ? 1 : edges[j]) << ',' << mass[j] / n << ',' << mass[j + bins] / n
             << ',' << bands[j].real / n << ',' << bands[j].proxy / n << '\n';
    }
    return !audit || !hist;
}
