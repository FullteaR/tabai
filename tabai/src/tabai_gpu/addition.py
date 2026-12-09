import cupy as cp

from .carry import CHAIN, CHAIN_PARAMS

_addsub_kernel = cp.RawKernel(CHAIN + r'''
extern "C" __global__
void addsub(const unsigned int* a, int len_a, const unsigned int* b, int len_b,
            int is_sub,''' + CHAIN_PARAMS + r''')
{
    int block = take_block(ticket);
    int idx = limb_index(block, 0);
    unsigned int av = (idx < len_a) ? a[idx] : 0u;
    unsigned int bv = (idx < len_b) ? b[idx] : 0u;
    unsigned int limb = is_sub ? av - bv : av + bv;
    int state = is_sub ? (av < bv ? 2 : (av == bv ? 1 : 0))
                       : carry_state((unsigned long long)av + bv);
    resolve_carries(block, 0, limb, state, is_sub, result, n, status, epoch, report);
}
''', 'addsub')


class Adder:
    def __init__(self, chain):
        self._chain = chain

    def add(self, a, b):
        return self._addsub(a, b, max(len(a), len(b)) + 1, 0)

    def sub(self, a, b):
        return self._addsub(a, b, max(len(a), len(b)), 1)

    def _addsub(self, a, b, n, is_sub):
        return self._chain.launch(_addsub_kernel, cp.empty(n, dtype=cp.uint32),
                                  a, len(a), b, len(b), is_sub)

    # add and sub do not trim by themselves: that needs a GPU->CPU sync.
    def add_trimmed(self, a, b):
        return self._chain.trim(self.add(a, b))

    def sub_trimmed(self, a, b):
        return self._chain.trim(self.sub(a, b))

    # Returns |a - b|, whether it is zero and whether a < b, for trimmed operands.
    # Not a comparison first: the borrow tells the order, and the guess is often right.
    def difference_trimmed(self, a, b):
        if len(a) >= len(b):
            result = self.sub(a, b)
            if not self._chain.borrowed():
                return (*self._chain.trim(result), False)
        return (*self.sub_trimmed(b, a), True)
