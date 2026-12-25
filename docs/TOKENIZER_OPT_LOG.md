# Tokenizer Optimization Log (`looped_50k`, vocab=50,304)

## Environment & Sample Notes
- **Hardware:** 16 CPU cores; `tokenizers==0.23.3`, `tiktoken==0.14.0`, `datasets==5.2.0`
- **Local ablation training sample (`data/tokenizer_opt/train/`, gitignored):**
  - `fineweb_edu` (`HuggingFaceFW/fineweb-edu:sample-10BT@train`, `text`): 40,003,376 B (8,479 docs)
  - `code` (`bigcode/the-stack-smol-xl@train`, round-robin `data/python`, `data/c`, `data/rust`, `content`): 25,001,661 B (2,311 docs) *(Note: `bigcode/starcoderdata` in `configs/data_pilot_mix.yaml` is gated and requires `HF_TOKEN`; `bigcode/the-stack-smol-xl` is the ungated substitute for local ablations.)*
  - `finemath` (`HuggingFaceTB/finemath:finemath-3plus@train`, `text`): 20,003,186 B (3,180 docs)
  - `openr1_math` (`open-r1/OpenR1-Math-220k:default@train`, `format: openr1_math`): 8,007,408 B (453 docs)
- **Held-out eval slices (`data/tokenizer_opt/eval_slices/`, strictly disjoint, collected after train docs):**
  - `english_prose`: 2,001,846 B (359 docs, 1.30% digits) — weight `0.55`
  - `code`: 2,030,864 B (200 docs, 1.73% digits) — weight `0.25`
  - `latex_math`: 2,023,379 B (326 docs, 8.68% digits) — weight `0.15`
  - `reasoning_traces`: 2,002,079 B (120 docs, 6.89% digits) — weight `0.05`
- **Fixed ablation budget:** `vocab_size=50304`, `max_bytes=60,000,000`, `seed=42`.
- **Locked special tokens:** `<|endoftext|>=0`, `<|pad|>=1`, `<|im_start|>=2`, `<|im_end|>=3`, `<|think|>=4`, `<|/think|>=5`.

## Stage 1 & Stage 2 Ablation Table (Raw `bytes_per_token`)

| Iter | Name | Mix | Change | Prose B/tok (Δ vs gpt2) | Code B/tok (Δ vs gpt2) | Math B/tok (Δ vs gpt2) | Think B/tok (Δ vs gpt2) | Weighted B/tok (Δ) | Weighted tok/w | Digit Purity | Ind4/8 | Core Op (std/ctx) | LaTeX (std/inl) | Hygiene | Decision |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: | :---: | --- |
| ref | `gpt2` | n/a | Reference (50,257) | 4.614 (+0.0%) | 2.303 (+0.0%) | 3.189 (+0.0%) | 2.903 (+0.0%) | 3.737 (+0.0%) | 2.322 | 6.2% (6/96) | 4 / 8 | 1.38 / 1.20 | 2.25 / 2.25 | RT OK | REF |
| ref | `cl100k_base` | n/a | Reference (100,277) | 4.689 (+1.6%) | 4.052 (+75.9%) | 3.358 (+5.3%) | 2.992 (+3.1%) | 4.245 (+13.6%) | 1.772 | 14.6% (14/96) | 1 / 1 | 1.00 / 1.00 | 2.00 / 2.00 | RT OK | REF |
| 0 | `baseline` | 55/25/15/5 | Original `train_tokenizer.py` (`min_freq=2`, `max_tok_len=None`) | 4.420 (-4.2%) | 3.885 (+68.7%) | 3.012 (-5.6%) | 2.918 (+0.5%) | 4.000 (+7.0%) | 1.879 | 100.0% (96/96) | 1 / 1 | 1.00 / 1.00 | 1.00 / 2.00 | 50,304; sp OK; 256/256; 0 dup/miss; RT OK (2 re-enc diff) | BASELINE |
| 1a | `abl1a_ops` | 55/25/15/5 | Stage 2.1a: Isolate `CODE_OPS_PATTERN` with negative lookahead | 4.419 (-4.2%) | 3.874 (+68.2%) | 3.010 (-5.6%) | 2.918 (+0.5%) | 3.997 (+6.9%) | 1.881 | 100.0% (96/96) | 1 / 1 | 1.00 / 1.00 | 1.00 / 2.00 | OK (2 re-enc diff) | KEEP (operator isolation: `fn()->`, `::`, `!=`, `<=` fixed) |
| 1b | `abl1b_ops_nl` | 55/25/15/5 | Stage 2.1b: `abl1a_ops` + strict `[\r\n]+` (no `[\r\n]*` on punct) | 4.366 (-5.4%) | 3.592 (+56.0%) | 2.970 (-6.9%) | 2.860 (-1.5%) | 3.888 (+4.0%) | 1.953 | 100.0% (96/96) | 1 / 1 | 1.00 / 1.00 | 1.00 / 2.00 | OK (0 re-enc diff) | LOSS (reverted; broke `:\n`, `;\n`, `.\n`) |
| 1c | `abl1c_ops_clean_nl` | 55/25/15/5 | Stage 2.1c: Keep `[\r\n]*` on punct, `\s*[\r\n]+` → `[\r\n]+` | 4.419 (-4.2%) | 3.875 (+68.2%) | 3.010 (-5.6%) | 2.918 (+0.5%) | 3.997 (+6.9%) | 1.881 | 100.0% (96/96) | 1 / 1 | 1.00 / 1.00 | 1.00 / 2.00 | OK (0 re-enc diff) | KEEP (0 cross-NL indent diffs, same B/tok) |
| 2 | **`abl2_latex`** | **55/25/15/5** | **Stage 2.2: `abl1c` + `\\\\`, ` ?\\[A-Za-z]{2,}`, `\\[ntr](?![A-Za-z])`, excl `\` from word prefix & punct lookahead** | **4.419 (-4.2%)** | **3.874 (+68.2%)** | **3.013 (-5.5%)** | **2.930 (+0.9%)** | **3.997 (+7.0%)** | **1.881** | **100.0% (96/96)** | **1 / 1** | **1.00 / 1.00** | **1.00 / 1.00** | **OK (9 valid `\x` prefix merge diffs)** | **WINNER (inline LaTeX `2.00→1.00`, pure LaTeX `103→94` vs gpt2 `104`, think `+0.4%`, Esc RT OK)** |
| 3a | `abl3a_mf5` | 55/25/15/5 | Stage 2.3a: `min_frequency=5` | 4.419 (-4.2%) | 3.874 (+68.2%) | 3.013 (-5.5%) | 2.930 (+0.9%) | 3.997 (+7.0%) | 1.881 | 100.0% (96/96) | 1 / 1 | 1.00 / 1.00 | 1.00 / 1.00 | OK (9 diff) | TIE (identical to `mf=2`; top 50,042 merges all freq > 10) |
| 3a | `abl3a_mf10` | 55/25/15/5 | Stage 2.3a: `min_frequency=10` | 4.419 (-4.2%) | 3.874 (+68.2%) | 3.013 (-5.5%) | 2.930 (+0.9%) | 3.997 (+7.0%) | 1.881 | 100.0% (96/96) | 1 / 1 | 1.00 / 1.00 | 1.00 / 1.00 | OK (9 diff) | TIE (keep default `min_frequency=2`) |
| 3b | `abl3b_mtl16` | 55/25/15/5 | Stage 2.3b: `max_token_length=16` | 4.419 (-4.2%) | 3.834 (+66.5%) | 3.006 (-5.7%) | 2.930 (+0.9%) | 3.986 (+6.7%) | 1.889 | 100.0% (96/96) | 1 / 1 | 1.00 / 1.00 | 1.00 / 1.00 | OK (9 diff) | LOSS (reverted; blocked long indents/code merges) |
| 3b | `abl3b_mtl32` | 55/25/15/5 | Stage 2.3b: `max_token_length=32` | 4.419 (-4.2%) | 3.871 (+68.1%) | 3.012 (-5.6%) | 2.930 (+0.9%) | 3.997 (+6.9%) | 1.881 | 100.0% (96/96) | 1 / 1 | 1.00 / 1.00 | 1.00 / 1.00 | OK (9 diff) | LOSS (reverted; keep `max_token_length=None`) |
| 3c | `abl3c_mix45` | 45/30/20/5 | Stage 2.3c: Oversample code/math | 4.384 (-5.0%) | 3.892 (+69.0%) | 3.014 (-5.5%) | 2.929 (+0.9%) | 3.983 (+6.6%) | 1.883 | 100.0% (96/96) | 1 / 1 | 1.00 / 1.00 | 1.00 / 1.00 | OK (9 diff) | LOSS (reverted; prose `-0.035`, weighted `-0.014` for `+0.001` math) |
| 3c | `abl3c_mix40` | 40/30/25/5 | Stage 2.3c: Heavy code/math oversample | 4.369 (-5.3%) | 3.896 (+69.2%) | 3.019 (-5.3%) | 2.930 (+0.9%) | 3.977 (+6.4%) | 1.885 | 100.0% (96/96) | 1 / 1 | 1.00 / 1.00 | 1.00 / 1.00 | OK (9 diff) | LOSS (reverted; prose `-0.050`, weighted `-0.020`) |
| 4a | `abl2b_space_word` | 55/25/15/5 | Stage 2.4a: ` ?\p{L}+` (reclaim `punct_plus_word`) | 4.412 (-4.4%) | 3.478 (+51.0%) | 2.992 (-6.2%) | 2.902 (-0.0%) | 3.890 (+4.1%) | 1.967 | 100.0% (96/96) | 1 / 1 | 1.00 / 1.00 | 1.00 / 1.00 | OK (7 diff) | LOSS (reverted; broke `self.`, `(x`, `-based` merges) |
| 4b | `abl2c_codedot_word` | 55/25/15/5 | Stage 2.4b: `[ _.]?\p{L}+` | 4.399 (-4.7%) | 3.775 (+63.9%) | 2.994 (-6.1%) | 2.903 (+0.0%) | 3.958 (+5.9%) | 1.905 | 100.0% (96/96) | 1 / 1 | 1.00 / 1.00 | 1.00 / 1.00 | OK (8 diff) | LOSS (reverted; strictly below `abl2_latex` on all domains) |

## Non-Digit Compression & Digit-Purity Tax Analysis
Because the tokenizer enforces **100% single-digit purity** (`\p{N}`), multi-digit numbers in `fineweb_edu` (1.30% digits), `finemath` (8.68% digits), and `openr1_math` (6.89% digits) cost 1 token per digit, whereas `gpt2` and `cl100k_base` merge multi-digit numbers into 1–3 digit tokens.

Isolating non-digit bytes per non-digit token (`non_digit_bytes_per_token`) reveals true BPE/regex quality:

| Tokenizer | Vocab | Prose ND B/tok (Δ vs gpt2) | Code ND B/tok (Δ vs gpt2) | Math ND B/tok (Δ vs gpt2) | Think ND B/tok (Δ vs gpt2) | Pure-LaTeX Display tok |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline` | 50,304 | 4.628 (-1.1%) | 4.093 (+76.5%) | 3.724 (+8.8%) | 3.401 (+7.5%) | 103 |
| **`abl2_latex` (Winner)** | **50,304** | **4.627 (-1.1%)** | **4.081 (+75.9%)** | **3.725 (+8.8%)** | **3.418 (+8.1%)** | **94** |
| `gpt2` | 50,257 | 4.681 (+0.0%) | 2.320 (+0.0%) | 3.424 (+0.0%) | 3.163 (+0.0%) | 104 |
| `cl100k_base` | 100,277 | 4.781 (+2.1%) | 4.164 (+79.5%) | 3.622 (+5.8%) | 3.291 (+4.0%) | 98 |

Measured baseline single-digit token tax vs `gpt2`:
- `english_prose`: `+14,275` extra digit tokens (`+3.29%` tax; non-digit diff is only `+1.14%` even at 60 MB vs WebText)
- `code`: `+13,672` extra digit tokens (`+1.55%` tax; non-digit tokens are `-43.33%`)
- `latex_math` (`finemath`): `+80,808` extra digit tokens (`+12.74%` tax; non-digit tokens are `-8.05%`)
- `reasoning_traces` (`openr1_math`): `+37,578` extra digit tokens (`+5.45%` tax; non-digit tokens are `-7.00%`)

Key takeaway: At 50,304 vocab size, **`abl2_latex` beats 100k-vocab `cl100k_base`** on non-digit math (`3.725` vs `3.622`), non-digit reasoning (`3.418` vs `3.291`), pure-LaTeX display length (`94` vs `98` tokens; `10` fewer than `gpt2`), and inline LaTeX macros (`1.00/1.00` vs `2.00/2.00`).

## Stage 3: Rust `encode_batch()` Throughput Benchmark & Bit-Exact Parity

### Pure Encoding Microbenchmark (`1,005` held-out docs, `8.06 MB`, 16 CPU cores)
| Backend / Tokenizer | Single-doc (`encode`) | Batched (`encode_batch`, bs=1024) | Speedup |
| --- | ---: | ---: | ---: |
| `abl2_latex` (`hf:`) | 2.593 s (`3.11 MB/s`, `899,370 tok/s`) | **0.493 s (`16.33 MB/s`, `4,726,250 tok/s`)** | **5.26x** |
| `gpt2` (`tiktoken`) | 0.436 s (`18.50 MB/s`, `6,059,237 tok/s`) | **0.109 s (`74.08 MB/s`, `24,268,340 tok/s`)** | **4.01x** |

### End-to-End `scripts/prepare_data.py` Benchmark (`8,000,356` tokens, `3,043` docs, 4 domains, 5 shards)
| Flag | Wall Time | Throughput | Shards | Bit-Exact Parity |
| --- | ---: | ---: | ---: | :---: |
| `--encode-batch-size 1` | 11.031 s | `725,259 tok/s` (~`2.90 MB/s`) | 4 train + 1 val | Reference |
| `--encode-batch-size 1024` | **4.310 s** | **`1,856,393 tok/s` (~`7.42 MB/s`)** | 4 train + 1 val | **PASS (SHA-256 identical on all 5 `.bin` + `meta.json`)** |

**End-to-end `prepare_data.py` speedup:** **`2.56x`** (including JSONL parsing, mixing, process startup, and disk writes).

Verified SHA-256 digests (`stage3_bs1` == `stage3_bs1024`):
- `train_0000.bin`: `e779ac4e0d0902aa...`
- `train_0001.bin`: `4b32b913714ae588...`
- `train_0002.bin`: `86130c4e5b9e32d5...`
- `train_0003.bin`: `3fe09e061013fd33...`
- `val_0000.bin`: `958f571229c7ae00...`
