# tabai

Arbitrary-precision integers on the GPU, for Python.

[日本語](README_ja.md)

## Install

Requires an NVIDIA GPU and Docker.

```bash
git clone https://github.com/FullteaR/tabai.git
cd tabai
docker compose up -d --build
docker compose exec tabai bash
```

## Usage

```python
from tabai_gpu import TabaiInt, multi_gpu

a = TabaiInt(3**100000)
b = TabaiInt(7**50000)

a + b, a - b, a * b, a ** 3
a // b, a % b, divmod(a, b)
pow(a, 65537, b)
a < b, a == b, -a, abs(a)
a + 1                  # mixes with int

(a * b).to_cpu()       # back to int

with multi_gpu([0, 1]):
    a * b
```

## Performance

Tesla T4, in ms.

| | Bits | tabai | GMP |
| --- | ---: | ---: | ---: |
| `a + b` | 100,000,000 | 0.40 | 6.7 |
| `a * b` | 1,000,000 | 0.20 | 3.2 |
| `a * b` | 100,000,000 | 30 | 837 |
| `divmod(a, b)` | 100,000,000 / 50,000,000 | 71 | 832 |

## Tests and benchmarks

```bash
pytest tests
python benchmarks/benchmark.py --help
```

## License

[MIT](LICENSE)
