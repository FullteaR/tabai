P = (1 << 64) - (1 << 32) + 1
TILE = 1024


def powers(base, m):
    out, value = [], 1
    for _ in range(m):
        out.append(value)
        value = value * base % P
    return out


def table(n, root):
    log_n = n.bit_length() - 1
    split = (log_n + 1) // 2
    return (powers(pow(root, n // min(n, TILE), P), TILE // 2) + powers(root, 1 << split)
            + powers(pow(root, 1 << split, P), 1 << (log_n - split)))


def bitrev(r, row):
    return int(format(row, f"0{r}b")[::-1], 2) if r else 0


def chunks16(limbs):
    return [half for limb in limbs for half in (limb & 0xFFFF, limb >> 16)]


def load(a, source, n):
    if source is None:
        return list(a[:n])
    chunks = chunks16(source)[:n]
    return chunks + [0] * (n - len(chunks))


def _twiddles(n, w, h):
    return powers(pow(w, n // (2 * h), P), h)


def dif_stage(x, n, w, d):
    h = 1 << d
    t = _twiddles(n, w, h)
    out = list(x)
    for start in range(0, len(x), 2 * h):
        for j in range(h):
            u, v = x[start + j], x[start + j + h]
            out[start + j] = (u + v) % P
            out[start + j + h] = (u - v) * t[j] % P
    return out


def dit_stage(x, n, w, d):
    h = 1 << d
    t = _twiddles(n, w, h)
    out = list(x)
    for start in range(0, len(x), 2 * h):
        for j in range(h):
            u, v = x[start + j], x[start + j + h] * t[j] % P
            out[start + j] = (u + v) % P
            out[start + j + h] = (u - v) % P
    return out


def dif_stages(x, n, w, ds):
    for d in ds:
        x = dif_stage(x, n, w, d)
    return x


def dit_stages(x, n, w, ds):
    for d in ds:
        x = dit_stage(x, n, w, d)
    return x


def log2(n):
    return n.bit_length() - 1


def pointwise(f, factor, scale):
    return [u * v % P * scale % P for u, v in zip(f, factor)]


def forward(x, n, root):
    return dif_stages(x, n, root, reversed(range(log2(n))))


def multiply(x, n, root, root_inverse, b, scale):
    f = forward(x, n, root)
    return dit_stages(pointwise(f, f if b is None else b, scale), n, root_inverse, range(log2(n)))


def tile(x, size, root, root_inverse, mode, b, scale):
    f = dif_stages(x, size, root, reversed(range(log2(size))))
    if mode == 0:
        return f
    return dit_stages(pointwise(f, b if mode == 1 else f, scale), size, root_inverse, range(log2(size)))


def columns(x, n, root, log_s, r, inverse):
    if inverse:
        return dit_stages(x, n, root, [log_s + m for m in range(r)])
    return dif_stages(x, n, root, [log_s + m for m in reversed(range(r))])


def twist(v, root, column, row, r, shift):
    e = (column * bitrev(r, row)) << shift
    return v if e == 0 else v * pow(root, e, P) % P


def shard_twiddles(base, offset, n):
    return [pow(base, offset + i, P) for i in range(n)]


def shard_stage(inverse, upper, a, partner, w):
    u, v = (partner, a) if upper else (a, partner)
    if inverse:
        t = v * w % P
        return (u - t) % P if upper else (u + t) % P
    return (u - v) * w % P if upper else (u + v) % P


def gather_inverse(lower, upper, w):
    t = upper * w % P
    return (lower + t) % P, (lower - t) % P


def convolve(x, y):
    out = [0] * (len(x) + len(y) - 1)
    for i, u in enumerate(x):
        if u:
            for j, v in enumerate(y):
                out[i + j] += u * v
    return out


def lower(half, t):
    return 2 * (t - t % half) + t % half


def butterfly(half, t):
    return [lower(half, t), lower(half, t) + half]


def strided(size, stride, t):
    return [x for x in range(size) if x % stride == t]


def tile_threads(tile):
    return max(1, tile // 2)


def tile_phases(s, mode):
    threads = tile_threads(1 << s)
    each = [strided(1 << s, threads, t) for t in range(threads)]
    dif = [[butterfly(1 << h, t) for t in range(threads)] for h in reversed(range(s))]
    dit = [[butterfly(1 << h, t) for t in range(threads)] for h in range(s)]
    return [each] + dif + ([] if mode == 0 else [each] + dit) + [each]


def column_phases(r, inverse):
    each = [strided(1024, 512, t) for t in range(512)]
    stages = range(r) if inverse else reversed(range(r))
    return [each] + [[butterfly(1 << (m + 10 - r), t) for t in range(512)] for m in stages] + [each]


def mixed(c, g, r, high, row, first, low):
    return low + (1 << c) * (first + (1 << g) * (row + (1 << r) * high))


def column_index(log_s, r, block, x):
    c, g = 10 - r, log_s - (10 - r)
    return mixed(c, g, r, block >> g, x >> c, block & ((1 << g) - 1), x & ((1 << c) - 1))


def tile_block(s, block):
    return [x + (1 << s) * block for x in range(1 << s)]
