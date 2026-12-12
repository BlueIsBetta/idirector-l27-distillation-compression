# Distillation Compression

iDIRECTOR Test Ladder L27 distillation compression by Billy Fouts — passing artifact and proof.

Teacher soft labels train a smaller student; int8 quantization compresses it further.

## Run

```bash
python3 distill.py
python3 test_distill.py
```

## Files

- `teacher.py` — larger teacher, temperature soft labels
- `student.py` — smaller student, distilled training, snapshot/rollback
- `compress.py` — int8 quantization and decompression
- `distill.py` — pipeline, held-out evaluation, latency/size report
- `test_distill.py` — soft labels, size, quality, leakage, rollback, compression

## Guarantees

Held-out data is never trained on. Rollback restores exact weights. No network, no shell, standard library only.

## Proof

- Creator: Billy Fouts
- iDIRECTOR build: v2.49 · b20261212-l27
- iDIRECTOR source commit: aeb8ea4 (Update index.html, 2026-12-12)
- Order: Plan approved. Build now. Build distillation compression Ladder L27.
- Dispatch: Finn #1797115608137, direct, Engine: nvidia · nvidia/nemotron-3.5-lightning-30b-a3b
- Board after run: 0 queued · 0 working · 73 done; Decisions waiting: 0; Licensed · Studio & Command
- Verdict: APPROVED by Operator (all checks passed)
- Bundle: distillation-compression, entry distill.py, digest 13756d14eda6b4d312bf08a972bfd9022f99987a6c5bb243fbae36a0e66a3a56
- Artifact downloaded from iDIRECTOR Reviews (20 KB) before publishing these clean files.
- Evidence: Teacher soft labels and smaller student; held-out quality retention, no leakage, latency/size improvement, exact rollback, no shell/network; test_distill.py PASS lines + ALL TESTS RAN CLEAN; distill files complete, no truncated/non-ASCII tail, pipeline complete; every JS/JSON/inline script parses.
- Manifest (original bundle): README.md 826 bytes, compress.py 2607, distill.py 6018, student.py 3314, teacher.py 2901, test_distill.py 2640.
