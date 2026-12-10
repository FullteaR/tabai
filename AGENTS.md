# AGENTS.md

- All logic must be verified and proven. Every Python function and CUDA function in `tabai/src/tabai_gpu` needs a theorem in `tabai/verification/lean`, in the namespace `Tabai.Impl.<module>.<qualified name>`.
- A theorem rests on code only through axioms named `Tested.<test file>.<test>`, each backed by that pytest test. No `sorry`.
- Concurrent behavior (streams, events, blocks of a kernel) is model-checked with TLA+ on traces of the real code.
- `docker compose run --rm verify` must pass and report 100% coverage.
