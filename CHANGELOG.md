# Changelog

Branch `rdna` has no releases: it is upstream master plus the fork's carried
work, moved forward in maintenance rounds. Changes are grouped by date, newest
first. The measurements behind each decision are in the README section of the
same round.

## 2026-12-06

- Base moved to upstream master `7258196b` (998 commits): **Qwen4-35B-A3B** (`qwen4exp`, #33626), DFlash2
  and LiliCorr speculative drafting, an `F8_E4M3` matmul path, the K-quant mat-vec hoist, tiled
  `concat_transpose`, `topk_radix_select`, and a flash-attention verify-token fold that is on by default.
- Dropped because upstream replaced them: adaptive MTP draft depth (`draft-mtp-adaptive`,
  `--spec-draft-adaptive`), the coopmat1 flash-attention patches, the fork's concat-transpose and top-k
  kernels, the server's hybrid-checkpoint changes.
- Parked: jina-embeddings-v5-omni image/audio in mtmd (needs a re-port onto upstream's `mtmd-model.cpp`).
- Speed unchanged on Qwen3.8-27B ROCmFP4-FAST (76.1 / 106.8 t/s against 77.2 / 108.5, within noise);
  greedy output moves with the new base.

## 2026-10-31

- Base moved to upstream master `0138937e` (144 commits): RMS norm with
  subgroup reductions (#29882), the batched tensor copy API (#30881), KV
  rotation constants on the GPU (#31073), the `F8_E4M3` type, and #30283 (the
  coopmat1 int8 A-prefetch clamp this branch carried) is upstream now.
- Greedy output changes through #29882 (norm reduction order; wikitext KL
  divergence 2.1e-3 on ROCmFP4-FAST, perplexity unchanged).
- Speed unchanged on Qwen3.8-27B ROCmFP4-FAST and Qwen3.5-9B; Qwen3.6-35B-A3B
  +4 % decode from better draft acceptance on the new greedy text.
- Tried and not taken: #31415, #31149, #30146 (new head) neutral; #31323
  -1.9 % prefill on a 7900 XTX; #27973 parked.

## 2026-10-25

- Base moved to upstream master `fa3645fe` (103 commits): small-tile matmul
  warp layout (#30106), src1 precision in the Vulkan matmuls (#30656),
  `MUL_MAT_ID` index -1 (#26631), the server entrypoint refactor (#31113).
- #30190 (coopmat1 flash-attention verify-token fold, `GGML_VK_FA_QTOK_FOLD`)
  re-merged at its new head: the fold now works for any GQA ratio that fits
  the tile. Still +3.4 % decode at 32k context on Qwen3.8-27B with MTP.
- Tried and not taken: #30280 (split-K for large tiles: +4.2 % prefill but a
  wikitext KL divergence of 2.7e-3 on ROCmFP4), #31022, #31045 and #29882
  (no gain on these cards).
- Speed unchanged on Qwen3.8-27B ROCmFP4-FAST, Qwen3.6-35B-A3B and Qwen3.5-9B;
  greedy output byte-identical.

## 2026-10-20

- Base moved to upstream master `52ffa027` (224 commits). Relevant here: the
  Qwen3.5-family delta-net output reshape is upstream now (#30823), matmul
  dispatches split at the device's workgroup-count limit (#29533), packed f16
  FMA in the scalar matmul (#29877), an AMD scratch copy of strided f16/bf16 KV
  for long prefills (#27703), upstream's AVX2 Q2_0 dot product (replaces the
  fork's), `--spec-draft-n-ubatch`, and the Qwen-VL image resize fix in mtmd.
- **Fix: ROCmFP4 MMQ shaders build again** on the new base: their A loader
  takes the in-bounds flag #29533 introduced and zero-fills past the end.
- Re-merged at their new heads: #27210 (plain `draft-mtp` no longer aborts
  when `--spec-draft-n-max` is below the adaptive floor; fewer recurrent-state
  snapshot copies) and unslothai#95 (penalty sampler out-of-bounds read).
- Speed unchanged on Qwen3.8-27B ROCmFP4-FAST, Qwen3.6-35B-A3B and Qwen3.5-4B;
  output byte-identical except one Qwen3.5-4B prompt that flips at a near-tie
  token.

## 2026-10-12

- **Q2_0 on x86 CPUs with AVX2 but no VNNI** (Zen 2/3, Intel before Alder
  Lake): an AVX2 `ggml_vec_dot_q2_0_q8_0`. Upstream has SIMD for Q2_0 only on
  ARM (and an open PR for VNNI), so these CPUs ran the scalar loop. The dot
  product is ~10x faster (4.7 vs 46 cycles per 32 values, `test-quantize-perf`)
  and passes `test-quantize-fns` with the same error as the scalar code.
  End to end, Qwen3.8-Flash-Next Q2_0 with every expert on the CPU decodes at
  16-17 t/s instead of 6.7 (Ryzen 9 5950X). With the MoE expert cache on the
  GPU nothing changes: the cache already serves ~95 % of the experts.
- **MoE cache: no longer capped at 4 GiB per bank on Vulkan.** A cache bank
  that the device refuses is now split across two groups of layers (each with
  its own banks and LRU), recursively, instead of losing the slots. On a 24 GB
  card this lets the cache grow from ~12 to ~13.7 GB (+5-8 % decode on
  Qwen3.8-Flash-Next), at the price of nearly all of the VRAM.

## 2026-10-11

- Base moved to upstream master `966baae7` (88 commits). New: the MoE expert
  cache, `--moe-cache-mib N` (#29887): experts kept in RAM with `--cpu-moe` /
  `--n-cpu-moe` get an LRU cache of N MiB on the GPU. On Qwen3.6-35B-A3B with
  every expert in RAM it takes decode from 23 to 56 t/s on a 7900 XTX.
- **Fix: a large `--moe-cache-mib` no longer aborts on Vulkan.** Each cache bank
  is a single tensor, and above 4 GiB (RADV's storage buffer limit) the
  scheduler stopped with "pre-allocated tensor ... cannot run the operation".
  The cache is now capped at the largest bank the device accepts, and a warning
  says so. Upstream has the same crash.
- **Optional flash-attention verify fold for speculative decoding**
  (`GGML_VK_FA_QTOK_FOLD=1`, upstream WIP PR #30190): coopmat1 FA handles two
  verify tokens and their GQA heads (ratio 6, e.g. Qwen3.8-27B) in one row
  tile. Off by default and byte-identical when off. On, MTP decode on
  Qwen3.8-27B is flat up to 16k context and 26 % faster at 100k.
- Upstream PR #30146 (small-N split-K for RDNA3/4) was tried and not taken: it
  costs Qwen3.8-27B MTP decode 8 %.
- Speed flat and greedy output byte-identical on the three reference models.

## 2026-10-10

- coopmat1 int8 MMQ shader: a k step past `end_k` now writes a zero A scale
  to shared memory, as the B side already did. The clamp alone was not enough:
  it re-reads a block of the same row, and an inf scale in that block still
  turned the row into NaN. Same change as upstream PR #30283 after review,
  with its regression test (`test_mul_mat_row_inf`, 4 cases). Prefill about
  0.6 % slower than the clamp alone on a dense Q4_K model, decode flat.

## 2026-10-07

- **Renamed** from llama.cpp-rdna3 to llama.cpp-rdna, default branch `rdna3` →
  `rdna`. The scope is unchanged: RDNA3 and RDNA3.5 (gfx1100, gfx1101, gfx1151).
- Base moved to upstream master `36a73916` (41 commits), mainly for
  EmbeddingGemma 2 (#30054).
- Upstream #30049 (AMD iGPU reads of uncached host-visible memory): the fork's
  own UMA readback guard is kept instead. It covers every UMA device and still
  reads ≤ 64 KiB directly.
- #27332's new head (32-token density gate on NVIDIA) not re-merged; the fork's
  `device->uma` narrowing is unchanged.
- Speed flat and greedy output byte-identical on the three reference models;
  the −1.75 % 32k prefill on gfx1101 noted on 2026-10-05 is gone.

## 2026-10-06

- **jina-embeddings-v5-omni** (small and nano): text, image and audio
  embeddings at torch parity (cos ≥ 0.998 image, ≥ 0.999 audio). Ported from
  jina-ai's `feat-v5-omni` branch where upstream does not already have it:
  - Qwen2.5-Omni chunked audio encoder (`n_window` attention), gated on
    `clip.audio.n_window`; variable-length input; audio markers taken from the
    vocab;
  - image min/max pixels from the mmproj without padding after the resize,
    gated on `clip.vision.image_{min,max}_pixels`;
  - Qwen wrapper tokens missing from a text vocab are dropped, not BPE-split.
- New `scripts/merge-mmproj.py`: combines a vision and an audio mmproj into
  one mixed-modality file that upstream already loads (instead of jina's
  multi-`--mmproj`).
- Send audio at 16 kHz; video goes through upstream's ffmpeg path (cos 0.94).

## 2026-10-05

- Base moved to upstream master `e117148a` (259 commits).
- **qwen4exp is upstream's again, byte for byte.** Dropped as superseded:
  #28243 (MTP head; upstream #29761), #28213 (gather-based QSA decode), #28699
  (pooled-key cache), the on-disk n-gram/PLE reader and MTP-draft tensor
  borrowing. The `--ngram-on-disk` / `--model-ple` flags and
  `gguf_extract_ple.py` / `gguf_split_ple_heads.py` are gone.
- Rejection sampling for temperature > 0 drafts replaced by upstream's
  (#27694); adaptive draft depth (`--spec-draft-adaptive`,
  `draft-mtp-adaptive`) and #28333's MTP carrier zeroing re-ported onto it.
- **jina-reranker-v3 / v3.5** on `/v1/rerank`: RANK pooling through the
  projector and the cosine of the document and query marker states;
  `convert_hf_to_gguf.py` converts `JinaForRanking` checkpoints. Merged #26286
  (Qwen3 sliding-window attention pattern), which the model needs.
- #29019 (batch order for layer inputs) arrives with master and no longer
  costs MoE decode.

## 2026-09-24

- Base moved to upstream master `8212c780`.
- **#27952 (int8 coopmat1 MMQ for RDNA3) is upstream now.** The fork keeps
  only what upstream lacks: the A-side `end_k` prefetch clamp (a k-step past a
  row end could read a NaN scale), the per-type cm1 gate and the
  `GGML_VK_NO_CM1_MMQ` opt-out.
- New heads merged for #28956, #28927 and #28243.
- #28943 (HIP masked-KV-tile skip) reverted: closed upstream, and HIP code
  this Vulkan tree never builds.
- Rejected after measurement: #29182 (MoE-aware `mul_mat_id` tiles, −12 % MoE
  prefill on a discrete card) and #29280 (descriptor-set reuse, neutral).

## 2026-09-20

- Documentation links follow the llama-swap-rdna repository rename.

## 2026-09-19

- Merged after measurement on a 7900 XTX:
  - #27183: a lost Vulkan device fails the request instead of aborting the
    process;
  - #28873: `PARTIAL_ONLY` honoured in KV-cache state write/read, 2.1 GB less
    resident with 64 context checkpoints on a 27B model.
- #27332 (density gate for `MUL_MAT_VEC_ID` without coopmat2) narrowed to
  integrated GPUs: as written it cost 47 % of MoE decode on a discrete card.
- #29019 merged and reverted the same day: 57 % of MoE decode on a discrete
  card (returned in its merged form on 2026-10-05).
- Also merged: #28243 (Qwen3.8-Flash-Next MTP draft head), #28699 (QSA pooled-key
  cache), #27210 (`draft-mtp-adaptive`), unslothai#137 (batched readahead for
  lazily read gather tables), unslothai#95 (penalties indexed by token id).
- qwen4exp fixes: per-head PLE layout and the on-disk n-gram reader restored;
  an MTP draft whose hc head uses the trunk tensor names loads; the graph is
  expanded after the recurrent layer, not before it.
- coopmat1 int8 MMQ shader: the A prefetch is clamped to `end_k`.
- `GGML_VK_NO_CM1_MMQ` guidance corrected: the cm1 MMQ path is a prefill win on
  models without an MTP draft and a decode loss on models with one.

## 2026-09-18

- **Fork created** on LaurentZuijdwijk/llama.cpp `11bfe8a6` (upstream
  2026-08-30): the ROCmFPx weight formats (`Q4_0_ROCMFP4*`,
  `Q2/Q3/Q6/Q8_0_ROCMFPX`), the batch-3..8 mat-vec path,
  `--spec-draft-adaptive` and the RADV coopmat LDS pad gate.
- Carried patches, each kept only after a benchmark:
  - three coopmat1 flash-attention patches by Nathan Wilson (P-fragment load
    hoisted out of the hsv_tile loop, query-major Psh store, pinned 32-wide
    subgroup);
  - `server: keep speculative checkpoints on device` (Gaetan Puleo);
  - opt-in KV-cache row padding, `LLAMA_KV_ROW_PAD`, off by default.
- Tried and parked: FA MMQ fp32 narrowing (neutral). Rejected: full checkpoints
  for MTP rollback (−23 % prose decode and a changed greedy output).
- **Re-ported onto upstream master in four measured steps:** to 2026-09-09; through
  #25773 (spec-constant matmul, with the ROCmFPx types re-expressed in
  upstream's per-type registration); to 2026-09-17; and through the Vulkan
  source split (#28732) to `44be98f0`. Result against the base: prefill +6 % at
  32k, decode within −2 % (the cost of upstream #28068, the gated-delta-net L2
  norm fix; perplexity unchanged).
- The carried swiglu-fusion patch dropped, superseded by upstream #27220. The fork's
  `GGML_VK_DENSE_WAVE32` and `GGML_VK_MMID_WG256/WAVE32` knobs went with
  the re-port.
- Restored `ggml_vk_wait_for_fence`, lost in the step-4 conflict resolution:
  `libggml-vulkan.so` failed to `dlopen` and ggml silently fell back to the CPU.
  The README now asks for an `ldd -r` check and a `--list-devices` check in any
  build pipeline.
- Phase 2, upstream PRs on the fork: #27952 (int8 coopmat1 MMQ, with a
  per-type gate and the `GGML_VK_NO_CM1_MMQ` opt-out), #25666 (no MMVQ on
  speculative-decode steps), #28213, #28333, #25592 (checkpoints for
  hybrid/recurrent models), #28265 (Qwen3.5 delta-net output projection),
  #28876 (RANK pooling batch splitting), #28901, #28927, #28943, #28956.
