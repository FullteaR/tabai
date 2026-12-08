# Not a float64 FFT: rounding would force narrower chunks as the operands grow.
# Not Montgomery or Barrett reduction: 2^64 = 2^32 - 1 and 2^96 = -1 (mod P) reduce a
# 128-bit product with one multiplication.
P = (1 << 64) - (1 << 32) + 1
PRIMITIVE_ROOT = 7

PREAMBLE = r'''
#define GL_P   18446744069414584321ULL
#define GL_EPS 0xFFFFFFFFULL

__device__ __forceinline__ unsigned long long gl_reduce128(
        unsigned long long hi, unsigned long long lo)
{
    unsigned long long h0 = hi & GL_EPS;
    unsigned long long h1 = hi >> 32;
    unsigned long long t  = lo - h1;
    if (lo < h1) t -= GL_EPS;
    unsigned long long u = h0 * GL_EPS;
    unsigned long long r = t + u;
    if (r < t) r += GL_EPS;
    if (r >= GL_P) r -= GL_P;
    return r;
}

__device__ __forceinline__ unsigned long long gl_mulmod(
        unsigned long long a, unsigned long long b)
{
    return gl_reduce128(__umul64hi(a, b), a * b);
}

__device__ __forceinline__ unsigned long long gl_addmod(
        unsigned long long a, unsigned long long b)
{
    unsigned long long s = a + b;
    if (s < a) s += GL_EPS;
    if (s >= GL_P) s -= GL_P;
    return s;
}

__device__ __forceinline__ unsigned long long gl_submod(
        unsigned long long a, unsigned long long b)
{
    unsigned long long s = a - b;
    if (a < b) s -= GL_EPS;
    return s;
}
'''


def root_of_unity(n, inverse=False):
    root = pow(PRIMITIVE_ROOT, (P - 1) // n, P)
    return pow(root, -1, P) if inverse else root
