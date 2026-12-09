# CLAUDE.md

If you see the diffs between actual code v.s. document or markdown, then always trust the code.
Explain the diff to human, and update the document. Truth of source is code.
Also, historical notes about the performance can't reflect the current performance. Don't trust them.

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

`tabai` is a GPU-accelerated arbitrary-precision integer library for Python. It implements big integer arithmetic using CUDA kernels via CuPy, with `TabaiInt` as the public-facing Python class.

See [README.md](README.md) for supported operations, usage, environment requirements, and benchmark interpretation. The benchmarks compare against Python `int` and `gmpy2.mpz`; GPU acceleration is not a speed guarantee for every input size.

## Development Environment

All development happens inside a Docker container with GPU access. The container mounts `./tabai` as `/mnt` and sets `PYTHONPATH` to `/mnt/src`.

```bash
# Build and start the container
docker compose up -d

# Attach to the running container
docker compose exec tabai bash

# Inside the container — run all tests
pytest tests/

# Run a specific test file
pytest tests/test_tabai_int.py

# Run a single test
pytest tests/test_tabai_int.py::test_add_basic

# Run the full benchmark suite (all operations)
python benchmarks/benchmark.py

# Run a single operation's benchmark
python benchmarks/bench_add.py   # also: bench_sub, bench_mul, bench_div, bench_pow
```

The benchmark entry points share `runner.py` (CLI, sequential spawned backend workers,
per-stage timeouts, output) and `common.py` (deterministic cases, lazy backend adapters,
timing, CPU-reference checks). Every script supports `--gpu-mode single|multi|both`,
`--devices`, `--backends`, `--bits`, and the same timing/output flags. See
[docs/benchmarks.md](docs/benchmarks.md). Direct scripts and `python -m benchmarks.*`
are supported. Add operations to `common.OPERATIONS` / `OP_FUNCTIONS`, input generation,
and `runner.cases_for`; the small entry scripts only select defaults.

Keep CUDA imports/initialization inside GPU backend workers. Generate each case from
its own seed so every backend gets the same input, and keep preparation/verification
outside the timing interval. Never relabel arbitrary exceptions as timeouts. A failed
worker must be stopped before another backend or retry starts. Benchmark regression
tests are in `tests/test_benchmarks.py` and can run without CUDA.

## Architecture

### Layer 1 — GPU engine (`tabai/src/tabai_gpu/core.py` and the modules it assembles)

`GPUBigInt` only wires the parts together and delegates. Each part has one role, owns its own buffers, and sits next to the CUDA kernels it launches:

| Module | Classes | Role |
| --- | --- | --- |
| `addition.py` | `Adder` | add / sub |
| `carry.py` | `CarryChain` | CUDA code that resolves carries inside the kernel that computes the limbs; end and borrow of the result |
| `columns.py` | `ColumnReducer`, `Offset` | NTT column sums -> limbs; value added to a product in the same launch |
| `multiplication.py` | `Multiplier`, `SchoolbookMultiplier`, `NTTMultiplier` | dispatch and the two algorithms |
| `ntt.py`, `goldilocks.py` | `NTT` | transforms, twiddle tables; field arithmetic |
| `division.py` | `Divider`, `NewtonReciprocal` | divmod |
| `power.py` | `sliding_window`, `Exponentiator` | sliding-window scan, pow |
| `modular.py` | `ModularExponentiator`, `BarrettResidues` | three-argument pow; products modulo a fixed `m` |
| `limbs.py` | `Trimmer`, `Comparator` | leading zeros, comparison |
| `runtime.py` | `Scratch` | kernel launch helper, growing buffers |

Big integers are represented as little-endian arrays of `uint32` limbs on the GPU. Key design choices:

- **Add/Sub**: one launch. A block of 256 threads scans its own carry states, publishes the block's state in `CarryChain`'s `status` buffer and looks back over the blocks before it (decoupled look-back). Blocks number themselves with an atomic ticket, so a block only waits for blocks that are already running; a launch-specific epoch makes clearing `status` unnecessary. Every kernel that emits limbs includes this code (`CHAIN`).
- **Mul**: operands with little work (`la*lb ≤ _MUL_SCHOOLBOOK_MAX_WORK`) or one short side (`min(la, lb) ≤ _MUL_SCHOOLBOOK_MAX_SHORT`) use an all-GPU schoolbook kernel (`schoolbook_mul` — 32-bit limbs, 96-bit column sums, carries included: one launch). Larger operands use an **NTT** (number-theoretic transform) over the Goldilocks prime `p = 2^64 − 2^32 + 1`: `uint16` chunks, DIF forward / DIT inverse butterflies (no bit-reversal pass). Both NTT kernels work on 1024 coefficients in shared memory: `ntt_tile` runs the 10 local forward stages and, for a product, the pointwise multiplication and the 10 local inverse stages in the same launch; `ntt_columns` runs up to `_NTT_COLUMN_STAGES` wider stages per pass. The first pass reads the operand itself. Twiddles come from small two-level tables of O(√n) entries per size, not an n/2-entry table. All arithmetic is mod `p` (128→64 bit reduction via `2^64 ≡ 2^32−1`, `2^96 ≡ −1`), so the convolution is **exact within the transform-length bound below** — no float rounding. Squaring (`a is b`) runs a single forward transform. `ColumnReducer` rewrites the column sums as the sum of two limb arrays and resolves the carries in one launch. `mul(a, b, n_limbs, offset)` returns `(a*b + offset) mod 2^(32 n_limbs)`; an `Offset` (`addend * B^shift - B^minus_at`) replaces a separate add or subtract launch. Zero GPU→CPU syncs.
- **Div/Mod**: dividends up to `_DIV_NEWTON_THRESHOLD_LIMBS` limbs are divided on the host with Python `int`. Above that, `NewtonReciprocal` approximates `2^p / b` from below (error < 4 units, proof in its comment): a host-computed seed of at most `_DIV_SEED_BITS` bits, then Newton steps that double the precision using truncated operands and no syncs, two products per step and nothing else. `Divider` uses one spare limb of precision, so the quotient estimate is exact or 1 too low.
- **Modular pow**: moduli up to `_MODPOW_HOST_MAX_LIMBS` limbs use Python `pow` on the host. Above that, `BarrettResidues` computes the reciprocal once and keeps residues below `(1 + 2^-29) m` instead of `m` (proof in its comment), so no step syncs; one comparison at the end gives the canonical result. `Multiplier.by_fixed` keeps the NTT of the modulus and of its reciprocal, so a step takes six transforms, not eight. The subtraction `a - q m` is the offset of the product `q (-m)`: a step is three products.
- **Compare**: parallel `atomicMax` encodes the highest differing index and which side is larger into a single `uint64`.

### Layer 2 — Python integer wrapper (`tabai/src/tabai_gpu/tabai_int.py`)

`TabaiInt` wraps `GPUBigInt` and adds sign tracking (`_sign = ±1`). `_get_engine()` lazily reuses a `GPUBigInt` per Python thread, CUDA device and stream (threads share CuPy's default stream, so they must not share scratch). Scalar constants also belong to each engine. Binary operators accept Python `int` through the `_with_tabai_operand` decorator.

### Layer 3 — Utilities (`tabai/src/tabai_gpu/utils.py`)

`int_to_gpu` / `gpu_to_int`: convert between Python `int` and `uint32` CuPy arrays using little-endian byte representation.

### Public API (`tabai/src/tabai_gpu/__init__.py`)

`TabaiInt` and the `multi_gpu(devices, min_bits=64_000_000, transfer="auto")` context manager are exported. See [docs/multi-gpu.md](docs/multi-gpu.md) for the sharded DIF/DIT algorithm, ownership/synchronization rules, and physical two-GPU validation commands.

## Key Constraints

- `sliding_window` is left-to-right, for any `mul` (window size `k` scales 1→8 with exponent bit length; precomputes odd powers of the base). The exponent is scanned on CPU. `Exponentiator` runs it on `Multiplier.mul`: each product is cut to a host-computed bound on its limb count; without that, unused top limbs double with every squaring. Negative exponents raise `ValueError`.
- `__divmod__` adjusts quotient/remainder to match Python's floor-division semantics (the quotient rounds toward negative infinity; a nonzero remainder has the divisor's sign).
- NTT multiplication is exact: the kernels take signed 32-bit lengths, so `NTTMultiplier` raises `ValueError` for transform lengths of 2^31 or more, which also keeps every column sum below `p`. The distributed path checks its own bounds in `_layout`. GPU memory is also a practical limit.
- Thread/device/stream-local engines allocate GPU arrays lazily and reuse mutable scratch buffers and cached NTT tables. There is no library-wide CPU-only fallback. `to_cpu()` transfers the value to the host; `repr()` does so only up to 2048 bits and otherwise reads the first and last limbs.
- The public wrapper does not implement true division, bitwise/shift operators, or `__int__`; use `to_cpu()` for conversion.
- `Trimmer.trim` uses `atomicMax` to find the last non-zero limb (top block first, full scan only if that is all zero) — always trim after any operation that may leave leading zero limbs. The public add/sub/mul paths skip that launch: the carry chain already reports the last non-zero limb of the top two blocks (`CarryChain.trim`), and whether a subtraction borrowed, which replaces a comparison in `Adder.difference_trimmed`. These reports describe the engine's latest limb-producing launch only. Trimming copies a small result out of a large buffer so the buffer can be freed.

## Distributed multiplication

`multiplication._sharded_convolver` is a `ContextVar` set by `multi_gpu`. `Multiplier.mul` keeps schoolbook dispatch first, then delegates the convolution of eligible NTT products to that `_ShardedConvolver`; `transfer.DeviceCopier` does all copies between devices; internal pow/division products follow the same route. The executor partitions contiguous NTT coefficient intervals over a power-of-two number of devices, exchanges partner snapshots for cross-rank stages, and gathers coefficients to the primary engine's existing carry pipeline. Rank streams/buffers are independent. P2P copies use explicit streams; unavailable links use reusable pinned host staging, pipelined in 2 MiB chunks for large contiguous copies. The primary device, input arrays, and calling engine must agree.

Do not treat logical ranks on one device as evidence of physical multi-GPU correctness or performance. `pytest tests/test_multi_gpu.py --require-multi-gpu -q` requires at least two visible CUDA devices; `benchmarks/bench_multi_gpu.py` compares identical inputs in fresh processes and records transfer counts and timing. The default 64 Mbit threshold was chosen after measuring two RTX 3090s with host staging: below it transfer overhead outweighed the saved computation. It remains configurable for other topologies. Two-device host-staged execution is validated; physical P2P and four-device execution are not validated on this VM.

For two ranks, when an operand fits entirely in the lower input half, `_distribute_lower_half` distributes the uint16 input and constructs `u` / `u*w` directly, avoiding a uint64 exchange of zero padding. `_invert_two` gathers only the upper rank and fuses the last inverse butterfly into the primary column buffer. Longer asymmetric operands use the generic forward exchange; more than two ranks use generic forward/inverse exchange. CPU staging buffers cannot be overwritten or grown until their previous upload event completes. Dedicated download streams overlap subsequent D2H chunks with prior H2D uploads; each source chunk must be complete before upload. Drain download and rank streams on failure/close. After the cross-rank stages each rank runs the same fused `NTT.multiply` as a single GPU.

See [docs/performance.md](docs/performance.md) for the 2026-09-10 profile and verified before/after measurements. The original 64 Mbit distribution threshold remains configurable and is not a speed guarantee after kernel changes.
