# Qwen3.8-27B + DFlash 2 + SGLang on DGX Spark

Reproducible DGX Spark recipe for serving `Qwen3.8-27B` with the
[`z-lab/Qwen3.8-27B-DFlash2`](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2)
block-diffusion drafter behind an OpenAI-compatible SGLang endpoint.

Two profiles ship here. NVFP4 is the fast one; BF16 is the reference control
used to verify that speculation is not changing what the model produces.

| Profile | Target | Weights | Purpose |
|---|---|---:|---|
| `config/nvfp4.env` | [`RadixArk/Qwen3.8-27B-NVFP4`](https://huggingface.co/RadixArk/Qwen3.8-27B-NVFP4) | 21.3 GB | production |
| `config/default.env` | [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B) | 52.3 GB | BF16 control |

## Measured throughput

DGX Spark (GB10, 128 GB unified memory), concurrency 1–4, 512-token completions,
loopback on the serving host, authoritative `usage.completion_tokens`, median of
2 repeats. Measured with
[local-llm-benchmark](https://github.com/wongsunday/local-llm-benchmark).

### NVFP4 + DFlash 2, thinking off

| Workload | Concurrency | Per-stream tok/s | Aggregate tok/s | TTFT |
|---|---:|---:|---:|---:|
| code | 1 | 52.89 | 52.89 | 207 ms |
| code | 2 | 52.98 | 105.32 | 600 ms |
| code | 4 | 43.03 | 123.16 | 259 ms |
| prose | 1 | 22.75 | 22.75 | 203 ms |
| prose | 2 | 20.75 | 40.39 | 219 ms |
| prose | 4 | 19.59 | 74.61 | 232 ms |

Per-stream code throughput holds flat through concurrency 2 and only degrades at
4, so a single stream does not saturate the box. Aggregate peaks at 123 tok/s on
code and 75 tok/s on prose.

### Why there is no single number

Decode throughput here is `acceptance_length / pass_time`. Pass time is roughly
constant because the drafter always proposes a block of 8, so the rate is set by
how predictable the output is — which is a property of the workload, not of any
tuning. Two things move it more than any flag in this repo:

- **Workload.** Code accepts roughly twice as well as prose. Same server, same
  settings, 2.3x apart.
- **Thinking mode.** Qwen3.8 defaults `enable_thinking=true`. Reasoning tokens
  accept poorly: code measures 44.11 tok/s with thinking on versus 52.89 with it
  off. The nvfp4 profile turns it off; callers can opt back in per request.

Quote a rate only with its workload and thinking state attached.

### BF16 reference points

Same harness, built-in prompt mix, 256-token completions, thinking on:

| Config | Decode | TTFT |
|---|---:|---:|
| BF16, no speculation | 4.584 tok/s | 802 ms |
| BF16 + DFlash 2 | 11.615 tok/s | 505 ms |

The BF16 baseline sits at about 88% of GB10's ~273 GB/s memory bandwidth, so
non-speculative BF16 has essentially no tuning headroom left. Everything past
that comes from speculation and from moving fewer weight bytes per pass.

## Requirements

- DGX Spark or another GB10 host, 128 GB unified memory
- Docker with the NVIDIA container runtime
- ~25 GB disk for NVFP4, or ~56 GB for BF16
- Optional `HF_TOKEN` in `~/.bashrc` to avoid anonymous rate limits

**SGLang must be at least `1cf2b8c`.** The NVFP4 checkpoint quantizes `lm_head`
to 4 bits, and the DFlash 2 selector could not project through a quantized head
until [PR #35462](https://github.com/sgl-project/sglang/pull/35462) merged via
[#35496](https://github.com/sgl-project/sglang/pull/35496) on 2026-08-20. Earlier
pins fail at draft-graph capture. `prepare.sh` builds a local derivative of the
pinned ARM64/CUDA 13 base at that commit; the base's CUDA/PyTorch/FlashInfer
stack is reused as-is.

## Quick start

```bash
set -a; . config/nvfp4.env; set +a

./prepare.sh          # build the pinned SGLang image
./download.sh         # fetch target + draft, resumable
./start.sh            # serve on :8888
./smoke.sh            # API, reasoning, DFlash metrics
```

`prepare.sh` and `download.sh` are resumable and safe to run while another model
is still being served; only `start.sh` needs the memory. Use `tmux` for long
preparation runs.

For the BF16 control, skip the `set -a` line and use the defaults.

## Benchmarking

```bash
python3 /path/to/local-llm-benchmark/bench_vllm_quick.py \
  --base-url http://127.0.0.1:8888/v1 \
  --model qwen38-27b-nvfp4-dflash2 \
  --max-tokens 512 --concurrency 1 2 4 --repeats 3 --require-usage \
  --prompts-file prompts/code.json
```

`prompts/code.json` and `prompts/prose.json` are the two reference workloads
above. The resolved prompt set is recorded in the result JSON, so a stored rate
always carries the workload that produced it.

To A/B against the control, change only `MODE`:

```bash
MODE=baseline ./start.sh && ./benchmark.sh && ./stop.sh
MODE=dflash   ./start.sh && ./benchmark.sh
```

## Output equivalence

DFlash 2 verification is designed to preserve the target distribution. This
checks that in practice, on greedy prompts:

```bash
MODE=baseline ./start.sh
./equivalence.py capture results/baseline.json
./stop.sh

MODE=dflash ./start.sh
./equivalence.py compare results/baseline.json
```

BF16 + DFlash 2 passes byte-for-byte. **NVFP4 will not** — W4A4 changes the
arithmetic, so treat that comparison as a quality judgement rather than a
pass/fail gate.

## Memory

`--max-total-tokens` is, per SGLang's own help, "automatically calculated based
on the memory usage fraction" when unset. Left alone it grows the KV pool to fill
`MEM_FRACTION_STATIC`, which on a 128 GB box means ~61 GB of KV provisioned for
`MAX_RUNNING_REQUESTS x CONTEXT_LENGTH` — four concurrent full-context requests.

The nvfp4 profile caps it at one full-context stream:

| | Uncapped | `MAX_TOTAL_TOKENS=262144` |
|---|---:|---:|
| KV cache | 61.2 GB | 13.0 GB |
| System memory used | 112.3 GB | 64.6 GB |
| Prose throughput | 22.76 tok/s | 22.80 tok/s |

47.7 GB reclaimed at no measurable throughput cost. KV runs ~49.6 KB/token here,
counting both the FP8 full-attention pool and the bf16 linear-layer pool. Raise
`MAX_TOTAL_TOKENS` if you actually serve concurrent long-context streams; note
that at exactly `CONTEXT_LENGTH` a single maximal request leaves no slack for the
reserved decode tokens or the prefix cache.

Do not raise `MEM_FRACTION_STATIC` above 0.90 on GB10 — 0.95 is reported to cause
hardware resets during draft-graph capture.

## Defaults worth tuning one at a time

| Setting | nvfp4 | Reason |
|---|---|---|
| `DTYPE` | `auto` | precision comes from `quantization_config` |
| `CONTEXT_LENGTH` | `262144` | native; no YaRN extension |
| `MEM_FRACTION_STATIC` | `0.90` | 0.95 resets the hardware |
| `MAX_TOTAL_TOKENS` | `262144` | one full-context stream |
| `MAX_RUNNING_REQUESTS` | `4` | initial concurrency cap |
| `DFLASH_BLOCK_SIZE` | `8` | matches the pinned draft config |
| attention backend | `triton` | conservative GB10-compatible default |
| prefill CUDA graphs | disabled | avoids a ~15 min first-boot capture |

The attention backend and prefill CUDA graphs are the two largest untested
levers. Prefill measured ~1,200 tok/s on a 39.6k-token prompt, which is slow and
independent of the decode numbers above, since those use short prompts.

## Credits

The NVFP4 target, the `mem-fraction-static 0.90` limit, and the
`mamba-radix-cache-strategy extra_buffer` requirement all come from
[MiaAI-Lab/Qwen3.8-27B-SGLang-DGX-Spark](https://github.com/MiaAI-Lab/Qwen3.8-27B-SGLang-DGX-Spark),
which serves the same checkpoint with a different design point — no KV cap, sized
for concurrent million-token contexts.

- [DFlash 2 announcement](https://inco.ai/blog/dflash2/)
- [DFlash reference repository](https://github.com/z-lab/dflash)

## License

MIT. See [LICENSE](LICENSE).
