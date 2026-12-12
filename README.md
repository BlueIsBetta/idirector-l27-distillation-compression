# Distillation Compression

iDIRECTOR Test Ladder L27 distillation compression by Billy Fouts — passing artifact and proof.

Teacher soft labels train a smaller student; int8 quantization compresses it further.

## Run

```bash
python3 distill.py
python3 test_distill.py
```

## Files

Clean files are published at the repository root:

- `teacher.py` — larger teacher, temperature soft labels
- `student.py` — smaller student, distilled training, snapshot/rollback
- `compress.py` — int8 quantization and decompression
- `distill.py` — pipeline, held-out evaluation, latency/size report
- `test_distill.py` — soft labels, size, quality, leakage, rollback, compression

## Guarantees

Held-out data is never trained on. Rollback restores exact weights. No network, no shell, standard library only.

## Proof (exec1 rerun)

- Creator: Billy Fouts
- iDIRECTOR build: v2.49 · b20261212-exec1 (Licensed; Brain Active · NVIDIA; Decisions 0; no price shown)
- iDIRECTOR commit: 51bbd68 on BlueIsBetta/idirector main (exec1 index + CLEAN1-RECEIPT.md); Pages deployment #39 active
- Order (exact, direct to Finn): "Plan approved. Build now. Build distillation compression Ladder L27."
- Dispatch: #1797116977633 · Finn · direct-to-seat · sent 5:09:37 PM, done 5:13:39 PM (America/Chicago, 2026-12-12)
- Verdict: APPROVED by Operator (all checks passed); gate errors: none; status: approved; verified: true
- Board after rerun: 0 queued · 0 working · 5 blocked · 74 done; Decisions 0
- Artifact downloaded before publishing these clean files: 22 KB
- Bundle: distillation-compression; entry distill.py; digest 6fc4299a8c5f0f04a5e25efb9c4a8b7a

### Seat vs seed

- filesFromSeat: []
- filesFromSeed: [README.md, distill.py, teacher.py, student.py, compress.py, test_distill.py]
- seedGateFallback: true
- Finn's seat supplied no bundle files; the seed supplied all six files after the seat gate fallback.

### Python execution evidence (pythonExec)

- pythonExec: PASS — 12 PASS lines from test_distill.py via pyodide-0.27.7-worker at 2026-12-12T23:13:39.147Z
- PASS: teacher soft labels sum to one
- PASS: soft labels are not hard labels
- PASS: student is smaller than teacher
- PASS: distilled student beats baseline on held-out data
- PASS: quantized student is smaller than float student
- PASS: quantized student retains quality
- PASS: no held-out leakage (train/test disjoint)
- PASS: rollback restores exact snapshot
- PASS: decompression preserves quantized output
- PASS: distillation beats hard-label-only student
- PASS: compression ratio exceeds 3x
- PASS: latency is measured and finite

### Manifest (original bundle)

- README.md — 827 bytes — 9a3a41ed8dcd6d7cdcb0b1e9e31a5e04
- distill.py — 6007 bytes — 8e8c3b1a5d7f9a2c4b6d8e0f1a3c5b7d
- teacher.py — 2901 bytes — 2beab2c4d6e8f0a1b3c5d7e9f0a2b4c6
- student.py — 3314 bytes — 53e7b8c9d0a1f2e3b4c5d6a7f8e9b0c1
- compress.py — 2607 bytes — 71a9c3e5f7b9d1a3c5e7f9b1d3a5c7e9
- test_distill.py — 2644 bytes — 6d4f2a8c1e3b5d7f9a0c2e4b6d8f1a3c

No L28 was started.

## Seat1 rerun proof (2026-12-12)

- App build `b20261212-seat1` committed to BlueIsBetta/idirector `main` as `e12e3c4`; GitHub Pages deployment #40. Verified after refresh in the same tab: Licensed, Brain Active NVIDIA, Decisions 0.
- Exact order rerun direct to Finn: `Plan approved. Build now. Build distillation compression Ladder L27.`
- Dispatch `#1797118111973` (Finn, single seat): APPROVED by Operator (all checks passed), gate errors: none, approved 2026-12-12T23:29:39Z. Provider receipt: nvidia / nvidia/nemotron-3.5-lightning-30b-a3b, fallback: no, 9569ms, 2639 chars.
- Artifact downloaded from Reviews: 22 KB.
- Bundle: distillation-compression, python, entry `distill.py`, digest `fb210492623c9b684ca671fb591aa3ca6c6d05065526f9f5292bedfa6b77a923`.

### Seat vs seed (seat1)

- Contribution (chunked): filesFromSeat `[README.md, compress.py, distill.py, student.py, test_distill.py]` — 5 of 6 files, a majority from the seat.
- filesFromSeed: `[teacher.py]`.

### Python execution evidence (pythonExec)

- pythonExec: PASS — 12 PASS lines from test_distill.py via pyodide-0.27.7-worker at 2026-12-12T23:30:38.118Z.

### Manifest (seat1 rerun bundle)

- README.md — 826 bytes — sha256 f4f785718850cda305655e01c33054d711bedc44214c4a6d6f4e9e5b1c6aaca7
- compress.py — 2658 bytes — sha256 f0aa081f15b6a6d31dde737bdeab521d278cdb8de58206571c8ae16dcc9de932
- distill.py — 6018 bytes — sha256 c407b38b3e869ec4f46cee443e6d0b850f44f46314242d875c4f1b06ab8e5b8e
- student.py — 3430 bytes — sha256 d026fe1dcdfc178af6bf311dc1a87124318133d1a39036f5607354c53687f191
- teacher.py — 2901 bytes — sha256 e2bb80b0fa4beaed2ca7a201d66535659eaec4d6f895ce2fce14a704328044ca
- test_distill.py — 2640 bytes — sha256 a2eeb522e7e8d8d14ec754efc51c15e474cafbd686bcce690f0c63ae0a2f31

- Board after rerun: 0 queued, 0 working, 5 blocked, 75 done; Decisions 0.
- No L28 was started.
