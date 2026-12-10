B = 1 << 32
BLOCK = 256


def carry_state(s):
    return 2 if s > B - 1 else (1 if s == B - 1 else 0)


def sub_state(x, y):
    return 2 if x < y else (1 if x == y else 0)


def combine(x, y):
    return x if y == 1 else y


def fold(st, states):
    for s in states:
        st = combine(st, s)
    return st


def resolved(s):
    return 0 if s == 1 else s


def look_back(states):
    incoming, published, st = [], [], 1
    for s in states:
        incoming.append(resolved(st))
        published.append(incoming[-1] if s == 1 else s)
        st = combine(st, s)
    return incoming, published


def limb_index(block, overlap, t):
    return block * (BLOCK - overlap) + t - overlap


def chain_result(is_sub, limbs, states):
    out, st = [], 1
    for limb, s in zip(limbs, states):
        out.append((limb + (B - 1 if is_sub else 1)) % B if st == 2 else limb)
        st = combine(st, s)
    return out


def carry_out(states):
    return fold(1, states) == 2
