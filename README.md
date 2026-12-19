# tabai

GPU-accelerated arbitrary-precision integers for Python.

[日本語](README_ja.md)

## Install

Requires an NVIDIA GPU.

```bash
# CUDA 13: tabai[cuda13]; CuPy already installed: tabai
pip install "tabai[cuda12] @ git+https://github.com/FullteaR/tabai.git"
```

```bash
# Docker
git clone https://github.com/FullteaR/tabai.git
cd tabai
docker compose up -d --build
docker compose exec tabai bash
```

## Usage

```python
from tabai_gpu import TabaiInt, gcd, is_coprime

a = TabaiInt((1 << 4096) - 1)
b = TabaiInt((1 << 2048) + 1)

product = a * b
print(product.to_cpu())          # back to a Python int

total = a + b
diff = b - a                     # negative values work too
big = a ** 3

q, r = divmod(a, b)
assert q * b + r == a
assert divmod(TabaiInt(-7), 3) == (-3, 2)   # same as Python

mixed = 2 * a + 1                # Python ints are accepted directly
assert mixed > a
assert abs(-a) == a

g = gcd(TabaiInt(-84), 30)       # a TabaiInt with its own GPU buffer
assert g == 6
assert is_coprime(g, 35)         # a bool, with no GPU result buffer
assert not is_coprime(g, 15)
assert gcd(g, 0) == 6

# Fermat primality test
p = 2**11213 - 1
assert pow(TabaiInt(3), p - 1, p) == 1
```

Both `gcd` and `is_coprime` accept `TabaiInt` or `int` in either position.
The GCD is nonnegative and `gcd(0, 0)` is zero. For two large `TabaiInt` values
of very different lengths, the functions may first take a remainder on the GPU.
Both finish with `math.gcd` on the CPU.

```python
# Multiple GPUs
from tabai_gpu import TabaiInt, multi_gpu

a = TabaiInt((1 << 200_000_000) - 1)
b = TabaiInt((1 << 200_000_000) + 7)

# products below min_bits stay on one GPU (default: 64_000_000)
with multi_gpu([0, 1], min_bits=10_000_000):
    product = a * b
```

## Performance

Tesla T4, in ms.

| | Bits | tabai | GMP |
| --- | ---: | ---: | ---: |
| `a + b` | 100,000,000 | 0.40 | 6.7 |
| `a * b` | 1,000,000 | 0.23 | 3.2 |
| `a * b` | 100,000,000 | 30 | 837 |
| `divmod(a, b)` | 100,000,000 / 50,000,000 | 32 | 832 |

## Tests and benchmarks

```bash
# tests
pytest tests

# model checking and proofs, on the host without a GPU
docker compose run --rm verify

# with a GPU run of tests
pytest tests --junitxml=gpu.xml
docker compose run --rm verify sh verification/verify.sh gpu.xml

# all operations: one GPU, GMP and Python int
python benchmarks/benchmark.py --gpu-mode single --backends tabai gmpy2 python \
    --bits 1000000 --pow-exponents 3

# multiplication: one GPU and two GPUs
python benchmarks/bench_mul.py --gpu-mode both --devices 0 1 --backends tabai --bits 100000000

# selected operations, saved as JSON
python benchmarks/benchmark.py --operations mul div powmod --bits 100000 1000000 \
    --warmup 2 --repeat 7 --timeout 60 --output result.json

# all options
python benchmarks/benchmark.py --help
```

## License

[MIT](LICENSE)
