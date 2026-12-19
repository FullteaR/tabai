# tabai

GPU で動く Python の多倍長整数ライブラリ。

[English](README.md)

## インストール

NVIDIA GPU が必要です。

```bash
# CUDA 13 なら tabai[cuda13]、CuPy が入っていれば tabai
pip install "tabai[cuda12] @ git+https://github.com/FullteaR/tabai.git"
```

```bash
# Docker
git clone https://github.com/FullteaR/tabai.git
cd tabai
docker compose up -d --build
docker compose exec tabai bash
```

## 使い方

```python
from tabai_gpu import TabaiInt, gcd, is_coprime

a = TabaiInt((1 << 4096) - 1)
b = TabaiInt((1 << 2048) + 1)

product = a * b
print(product.to_cpu())          # Python の int に戻す

total = a + b
diff = b - a                     # 負の数も扱える
big = a ** 3

q, r = divmod(a, b)
assert q * b + r == a
assert divmod(TabaiInt(-7), 3) == (-3, 2)   # Python と同じ結果

mixed = 2 * a + 1                # Python の int をそのまま渡せる
assert mixed > a
assert abs(-a) == a

g = gcd(TabaiInt(-84), 30)       # 入力と独立した GPU メモリに最大公約数を返す
assert g == 6
assert is_coprime(g, 35)         # 結果用の GPU 配列を作らず bool を返す
assert not is_coprime(g, 15)
assert gcd(g, 0) == 6

# フェルマーテスト（素数判定）
p = 2**11213 - 1
assert pow(TabaiInt(3), p - 1, p) == 1
```

`gcd` と `is_coprime` はどちらの引数にも `TabaiInt` と `int` を使えます。
最大公約数は常に非負で、`gcd(0, 0)` は 0 です。桁数の差が大きい多倍長の
`TabaiInt` 同士では GPU で先に剰余を取る場合があり、最終計算には CPU の
`math.gcd` を使います。

```python
# 複数 GPU
from tabai_gpu import TabaiInt, multi_gpu

a = TabaiInt((1 << 200_000_000) - 1)
b = TabaiInt((1 << 200_000_000) + 7)

# min_bits 未満の乗算は 1 GPU で計算する（既定値は 64_000_000）
with multi_gpu([0, 1], min_bits=10_000_000):
    product = a * b
```

## 性能

Tesla T4、単位は ms。

| | bit 数 | tabai | GMP |
| --- | ---: | ---: | ---: |
| `a + b` | 100,000,000 | 0.40 | 6.7 |
| `a * b` | 1,000,000 | 0.23 | 3.2 |
| `a * b` | 100,000,000 | 30 | 837 |
| `divmod(a, b)` | 100,000,000 / 50,000,000 | 32 | 832 |

## テストとベンチマーク

```bash
# テスト
pytest tests

# モデル検査と証明 (ホストで実行、GPU 不要)
docker compose run --rm verify

# GPU でのテスト結果も含める
pytest tests --junitxml=gpu.xml
docker compose run --rm verify sh verification/verify.sh gpu.xml

# 全演算を 1 GPU・GMP・Python int で比較
python benchmarks/benchmark.py --gpu-mode single --backends tabai gmpy2 python \
    --bits 1000000 --pow-exponents 3

# 乗算を 1 GPU と 2 GPU で比較
python benchmarks/bench_mul.py --gpu-mode both --devices 0 1 --backends tabai --bits 100000000

# 演算を選んで JSON に保存
python benchmarks/benchmark.py --operations mul div powmod --bits 100000 1000000 \
    --warmup 2 --repeat 7 --timeout 60 --output result.json

# 全オプション
python benchmarks/benchmark.py --help
```

## ライセンス

[MIT](LICENSE)
