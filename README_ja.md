# tabai

GPU で動く Python の多倍長整数ライブラリ。

[English](README.md)

## インストール

NVIDIA GPU と Docker が必要です。

```bash
git clone https://github.com/FullteaR/tabai.git
cd tabai
docker compose up -d --build
docker compose exec tabai bash
```

## 使い方

```python
from tabai_gpu import TabaiInt, multi_gpu

a = TabaiInt(3**100000)
b = TabaiInt(7**50000)

a + b, a - b, a * b, a ** 3
a // b, a % b, divmod(a, b)
pow(a, 65537, b)
a < b, a == b, -a, abs(a)
a + 1                  # int と混ぜて使える

(a * b).to_cpu()       # int に戻す

with multi_gpu([0, 1]):
    a * b
```

## 性能

Tesla T4、単位は ms。

| | bit 数 | tabai | GMP |
| --- | ---: | ---: | ---: |
| `a + b` | 100,000,000 | 0.40 | 6.7 |
| `a * b` | 1,000,000 | 0.20 | 3.2 |
| `a * b` | 100,000,000 | 30 | 837 |
| `divmod(a, b)` | 100,000,000 / 50,000,000 | 71 | 832 |

## テストとベンチマーク

```bash
pytest tests
python benchmarks/benchmark.py --help
```

## ライセンス

[MIT](LICENSE)
