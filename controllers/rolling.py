from fractions import Fraction
from math import isqrt


def det(rows):
    a = [list(row) for row in rows]
    n = len(a)
    sign = prev = 1
    for i in range(n - 1):
        if not a[i][i]:
            j = next((j for j in range(i + 1, n) if a[j][i]), None)
            if j is None:
                return 0
            a[i], a[j] = a[j], a[i]
            sign = -sign

        p = a[i][i]
        for row in a[i + 1 :]:
            for j in range(i + 1, n):
                row[j] = (p * row[j] - row[i] * a[i][j]) // prev
        prev = p
    return sign * a[-1][-1] if n else 1


def starts(n, d):
    return [i * (d + 1) + (d + 1) // 2 for i in reversed(range(n))]


def back(v, step, top):
    h = len(v)
    zero = (0,) * len(v[0])
    a = [zero] + v + [zero]
    u = [tuple(x + y for x, y in zip(a[i], a[i + 1])) for i in range(1 - step, top + 1 - step)]
    return u + [zero] * (h - top)


def requests(W, k, n, d):
    if not (0 <= d <= k <= W and W > 0 and n >= 1):
        raise ValueError('bad window or reserve')
    h = n * (d + 1)
    roof = [h] * (W + 1)
    step = [(i + 1) * (k - d) // W - i * (k - d) // W for i in range(W)]
    size = isqrt(W)
    z = starts(n, d)

    for i, y in enumerate(z):
        # v[r] counts suffixes from height r to every remaining endpoint
        v = [tuple(int(r == b) for b in z[i:]) for r in range(h)]
        saved = {W: v}
        for c in reversed(range(W)):
            v = back(v, step[c], roof[c])
            if c % size == 0:
                saved[c] = v
        rows = [list(v[r]) for r in z[i + 1 :]]
        total = det([v[y]] + rows)
        front = [[int(r == b) for r in range(h)] for b in z[i + 1 :]]
        path = [y]
        for lo in range(0, W, size):
            hi = min(W, lo + size)
            stack = [saved.pop(hi)]
            for c in range(hi - 1, lo, -1):
                stack.append(back(stack[-1], step[c], roof[c]))

            for c in range(lo, hi):
                v = stack.pop()
                base = y - step[c]
                one = det([v[base + 1]] + rows) if base + 1 < roof[c + 1] else 0
                if not 0 <= one <= total or not total:
                    raise ArithmeticError('invalid path count')
                bit = yield Fraction(one, total)
                if bit not in (0, 1) or (bit and not one) or (not bit and one == total):
                    raise ValueError('impossible continuation')
                total = one if bit else total - one
                y = base + bit
                path.append(y)

                # paths through the new vertex no longer belong to a lower row
                for j, u in enumerate(front):
                    padded = [0] + u + [0]
                    t = step[c]
                    nxt = [a + b for a, b in zip(padded[t:], padded[t + 1 :])]
                    if nxt[y]:
                        rows[j] = [a - nxt[y] * b for a, b in zip(rows[j], v[y])]
                    front[j] = nxt[:y] + [0] * (h - y)
        if y != z[i]:
            raise ArithmeticError('wrong endpoint')
        roof = path


def completions(W, k, n, d, prefix=()):
    if len(prefix) > n * W or any(b not in (0, 1) for b in prefix):
        return 0
    h = n * (d + 1)
    z = starts(n, d)
    roof = [h] * (W + 1)
    i, r = divmod(len(prefix), W)
    for j in range(i + (r > 0)):
        y = z[j]
        for c in range(1 + (r if j == i else W)):
            if c:
                y += prefix[j * W + c - 1] - int(c * (k - d) // W > (c - 1) * (k - d) // W)
            if not 0 <= y < roof[c]:
                return 0
            roof[c] = y + int(j == i and c == r)
        if j < i and y != z[j]:
            return 0
    if i == n:
        return 1

    rows = []
    for j in range(i, n):
        left = r if j == i else 0
        start = y if left else z[j]
        v = [int(u == start) for u in range(h)]
        for c in range(left + 1, W + 1):
            prev = [0] + v + [0]
            step = int(c * (k - d) // W > (c - 1) * (k - d) // W)
            v = [a + b for a, b in zip(prev[step:], prev[step + 1 :])]
            v[roof[c] :] = [0] * (h - roof[c])
        rows.append([v[u] for u in z[i:]])
    return det(rows)
