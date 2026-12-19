import cupy as cp

from .columns import Offset
from .utils import complement, gpu_to_int, int_to_gpu

# Small dividends do not use the GPU: the Newton steps' launches take longer than a
# host division including both transfers.
_DIV_NEWTON_THRESHOLD_LIMBS = 1280

# Not a one-limb seed: host division at this size is cheaper than the Newton steps it
# replaces.
_DIV_SEED_BITS = 8192

# Not more blocks: past this many, the work a block saves stays below its launches.
_DIV_MAX_BLOCKS = 16
# Not 0: a block's launches and GPU->CPU syncs take about as long as this much
# transform work.
_DIV_BLOCK_WORK = 10_000_000

# Not the shorter length from which Barrett's products go cyclic: products here first
# complement or pad an operand, and below this length those launches outweigh the
# shorter transform.
_DIV_CYCLIC_MIN_TRANSFORM = 1 << 18


class Divider:
    def __init__(self, adder, multiplier, chain, trimmer, comparator, reciprocal):
        self._adder = adder
        self._multiplier = multiplier
        self._chain = chain
        self._trimmer = trimmer
        self._comparator = comparator
        self._reciprocal = reciprocal

    def divmod(self, a, b):
        b, b_bits = self._trimmer.trim_with_bit_length(b)
        if b_bits == 0:
            raise ZeroDivisionError("division by zero")
        a, a_bits = self._trimmer.trim_with_bit_length(a)
        if a_bits < b_bits:
            return int_to_gpu(0), a
        if len(a) <= _DIV_NEWTON_THRESHOLD_LIMBS:
            q, r = divmod(gpu_to_int(a), gpu_to_int(b))
            return int_to_gpu(q), int_to_gpu(r)
        if a_bits == b_bits:
            if self._comparator.compare(a, b) < 0:
                return int_to_gpu(0), a
            return int_to_gpu(1), self._adder.sub_trimmed(a, b)[0]
        return self._divmod_newton(a, b, b_bits, self._blocks(len(a), len(b)))

    # Not one estimate of the whole quotient: see _blocks.  Every block divides some
    # c < B^(p_limbs - 1) by b, as FixedDivisor allows.  The first c is the top
    # len(b) + s limbs of a.  Each later one is r B^t plus the next t <= s limbs of a,
    # with r < b, so c < b B^t <= B^(len(b) + s) and its quotient is below B^t.  The
    # blocks reach the bottom of a: len(b) + s + (blocks - 1) s >= len(a).
    def _divmod_newton(self, a, b, b_bits, blocks):
        s = -(-(len(a) - len(b)) // blocks)
        p_limbs = len(b) + s + 1
        x = self._reciprocal.compute(b, b_bits, 32 * p_limbs)
        divisor = FixedDivisor(self._adder, self._multiplier, self._chain, self._trimmer,
                               self._comparator, b, x, p_limbs)
        low = len(a) - len(b) - s
        q, r = divisor.divmod(a[low:])
        if low == 0:
            return q, r
        quotient = cp.zeros(low + len(q), dtype=cp.uint32)
        quotient[low:] = q
        while low:
            t = min(low, s)
            c = cp.zeros(t + len(b), dtype=cp.uint32)
            c[:t] = a[low - t:low]
            c[t:t + len(r)] = r
            low -= t
            q, r = divisor.divmod(c)
            quotient[low:low + len(q)] = q
        return quotient, r

    # Not one block: a reciprocal as precise as the whole quotient takes the longest
    # Newton step, and its product with a is twice as long as that of a block.  Not a
    # fixed number of blocks: transform lengths round up to powers of two, so the best
    # number moves with the sizes.  Not timed at run time: a sweep takes far longer than
    # the division.  Not the exact work of the Newton steps: each takes about half of
    # the next one's, so twice the last is close.
    @staticmethod
    def _blocks(n_a, n_b):
        work = lambda n: (1 << (2 * n - 2).bit_length()) * (2 * n - 2).bit_length()
        best, best_cost = 1, None
        for blocks in range(1, _DIV_MAX_BLOCKS + 1):
            # Not every count up to _DIV_MAX_BLOCKS: a count costs at least blocks *
            # _DIV_BLOCK_WORK, so none from the first that reaches the best can beat it.
            if best_cost is not None and blocks * _DIV_BLOCK_WORK >= best_cost:
                break
            s = -(-(n_a - n_b) // blocks)
            y = s // 2 + 1
            t = min(n_b, s) + 1
            newton = 2 * (min(work(min(y, t) + t), work(max(y, t))) + work(y + min(y, n_b) + 1))
            block = work(2 * s + 4) + min(work(min(s, n_b) + n_b + 1), work(max(s, n_b) + 1))
            cost = 3 * newton + (2 * blocks + 1) * block + blocks * _DIV_BLOCK_WORK
            if best_cost is None or cost < best_cost:
                best, best_cost = blocks, cost
        return best


class FixedDivisor:
    # Not a correction loop after the estimate.  x is low by less than 4 and
    # c < 2^(p-32); the dropped limbs of c are worth less than 2^-32.  So
    # c/b - 2^-29 - 1 < q <= c/b: q is exact or 1 too low, and below B^q_limbs.
    def __init__(self, adder, multiplier, chain, trimmer, comparator, b, x, p_limbs):
        self._adder = adder
        self._chain = chain
        self._trimmer = trimmer
        self._comparator = comparator
        self._b = b
        self._drop = max(0, len(b) - 2)
        self._start = p_limbs - self._drop
        q_limbs = p_limbs - len(b)
        self._mul_reciprocal = multiplier.by_fixed(
            x, p_limbs - 1 - self._drop, self._start + q_limbs)
        # Not c - q*b at full width: 0 <= c - q*b < 2b.  Not -b in the product mod B^n_r:
        # making it takes two launches, more than the one subtraction of a single block.
        # Not always mod B^n_r: mod B^w - 1, with w >= q_limbs and w >= n_r, c - q*b is
        # c + q*(B^w - 1 - b), whose transform has half the length.  It is below
        # 2b < 2^(32 n_r - 31) <= (B - 1) B^(w - 1), and c has fewer than
        # q_limbs + n_r <= 2w limbs.
        n_r = len(b) + 1
        cyclic = multiplier.cyclic_width(min(q_limbs, n_r), len(b), max(q_limbs, n_r),
                                         _DIV_CYCLIC_MIN_TRANSFORM)
        if cyclic is None:
            mul_b = multiplier.by_fixed(b, min(q_limbs, n_r), n_r)
            self._remainder = lambda q, c: adder.sub(c[:n_r], mul_b(q[:n_r]))
        else:
            mul_minus_b = multiplier.by_fixed_cyclic(complement(b, cyclic), cyclic)
            self._remainder = lambda q, c: mul_minus_b(q, Offset(c))

    def divmod(self, c):
        product = self._mul_reciprocal(c[self._drop:])
        q, _ = self._trimmer.cut(product[self._start:],
                                 self._chain.last_nonzero(product) - self._start)
        r, _ = self._chain.trim(self._remainder(q, c))
        if len(r) >= len(self._b) and self._comparator.compare(r, self._b) >= 0:
            r, _ = self._adder.sub_trimmed(r, self._b)
            # Not a stored 1: its transfer would cost every division, this branch few.
            q, _ = self._adder.add_trimmed(q, int_to_gpu(1))
        return q, r


class NewtonReciprocal:
    def __init__(self, multiplier):
        self._multiplier = multiplier

    # Not the exact floor(2^p / b): that needs a verifying product and a GPU->CPU sync.
    # 0.5 <= 2^p/b - x < 4 is enough for the caller.  Proof, for a trimmed b of b_bits
    # bits, p % 32 == 0 and p >= b_bits + 32:
    #
    # Write r(e) = 2^e / b and q(e) = e - b_bits, so 2^q < r(e) <= 2^(q+1).  A step takes
    # y ~ r(e) to z ~ r(E) by z = 2^(E-e) * y * (1 + D/2^e) with D = 2^e - b*y.
    # Invariant: 0.5 <= r(e) - y < 4.  D is therefore positive and has a known width.
    # Per step, in units of the last place of z:
    #   * Newton's own error is below 0.5, because q(E) <= 2 q(e) - 5;
    #   * dropping low limbs of b raises z by at most 0.5;
    #   * dropping low limbs of D lowers z by less than 0.5;
    #   * the final floor and the explicit "- 1" lower it by less than 2.
    # The "- 1" outweighs the only upward error, which restores the invariant.
    def compute(self, b, b_bits, p):
        e, *targets = self._exponents(b_bits, p)
        y = self._seed(b, b_bits, e)
        # Not one complement per step: its launches cost as much as a small step.
        if targets:
            complement_b = complement(b, len(b) + 1)
        for e_next in targets:
            y = self._step(complement_b, b_bits, y, e, e_next)
            e = e_next
        return y

    # Not chosen upwards from the seed: rounding up to whole limbs would then outrun
    # the precision reached so far.
    @staticmethod
    def _exponents(b_bits, p):
        exponents = [p]
        while exponents[-1] - b_bits > _DIV_SEED_BITS:
            q_prev = (exponents[-1] - b_bits + 6) // 2
            exponents.append((b_bits + q_prev + 31) // 32 * 32)
        return exponents[::-1]

    @staticmethod
    def _seed(b, b_bits, e):
        k = max(0, len(b) - ((e - b_bits + 2 + 31) // 32 + 1))
        # Not rounded down when cut: the seed would exceed 2^e / b.
        b_top = gpu_to_int(b[k:]) + (1 if k else 0)
        return int_to_gpu((1 << (e - 32 * k)) // b_top - 1)

    def _step(self, complement_b, b_bits, y, e, e_next):
        mul = self._multiplier.mul
        guard = 2
        q, q_next = e - b_bits, e_next - b_bits
        k = max(0, (b_bits - 1 - q_next - guard) // 32)
        bt_bits = b_bits - 32 * k
        width = (bt_bits + 3 + 31) // 32
        d = self._difference(complement_b[k:], bt_bits, y, e - 32 * k, width)
        j = max(0, (q + bt_bits - q_next - guard) // 32)
        # Not z = y * 2^(e_next - e) + correction itself: dropping limbs of b may have
        # pushed it above 2^e_next / b, hence the "- 1".
        start = (2 * e - e_next) // 32 - j - k
        z = mul(y, d[j:], start + q_next // 32 + 1,
                Offset(y, shift=start + (e_next - e) // 32, minus_at=start))
        return z[start:]

    # Not 2^e - b*y at full width, for the bt_bits-bit b that _step keeps: the
    # difference D fits in the low width limbs of -(b*y).  Not b*y and a negation, which
    # would be another launch: -b = ~b + 1, so -(b*y) = ~b*y + y, where complement_b is
    # ~b with a limb of ones on top.  Not always mod B^width: 0 < D < 2^(bt_bits + 3) by
    # the invariant of _step, so mod B^w - 1, with 32 w >= bt_bits + 4 and w >= len(y),
    # D = 2^(e mod 32 w) + y (B^w - 1 - b) is below (B - 1) B^(w - 1), and its transform
    # has half the length.  b has at most w limbs, so the first w limbs of complement_b,
    # padded with ones, are B^w - 1 - b.
    def _difference(self, complement_b, bt_bits, y, e, width):
        cyclic = self._multiplier.cyclic_width(width, min(len(y), width),
                                               max((bt_bits + 35) // 32, len(y)),
                                               _DIV_CYCLIC_MIN_TRANSFORM)
        if cyclic is None:
            return self._multiplier.mul(complement_b, y, width, Offset(y))
        padded = cp.full(cyclic, 0xFFFFFFFF, dtype=cp.uint32)
        padded[:min(len(complement_b), cyclic)] = complement_b[:cyclic]
        bit = e % (32 * cyclic)
        power = int_to_gpu(1 << bit % 32)
        return self._multiplier.mul_cyclic(padded, y, cyclic,
                                           Offset(power, shift=bit // 32))[:width]
