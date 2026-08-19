# Qwen3.8-27B BF16 + DFlash 2 + SGLang on DGX Spark

Reproducible DGX Spark recipe for serving the original-precision
`Qwen/Qwen3.8-27B` checkpoint with `z-lab/Qwen3.8-27B-DFlash2` through an
OpenAI-compatible SGLang endpoint.

## Why this exact stack

- The target is the official BF16 checkpoint (`dtype: bfloat16`), pinned at
  `1d4bf0f...`; its weight files total about 55.6 GB.
- The DFlash 2 draft is also BF16, pinned at `50307d4...`; its weights total
  about 3.85 GB and its config declares block size 8, five draft layers,
  grouped convolution, and the new candidate selector.
- SGLang DFlash 2 support merged on 2026-08-19 in commit `c14312a...`.
- The newest published ARM64/CUDA 13 image at research time was built one day
  earlier at `c0b6474b...`. `Dockerfile` therefore makes a small local
  derivative: it reuses that pinned CUDA/PyTorch/FlashInfer stack and advances
  the editable SGLang checkout to the exact DFlash 2 merge.
- The still-open quantized-LM-head follow-up is not required here. That is why
  this recipe uses BF16 rather than the incompatible NVFP4 target from the
  earlier experiment.

The published H200 and Mac figures are evidence for the method, not a DGX Spark
speed promise. BF16 moves substantially more target weights per verification
pass than FP8/NVFP4, so the Spark result must be measured directly.

## Prepare without interrupting another server

Both steps are resumable and can run while another model service is still up:

```bash
./prepare.sh
./download.sh
```

For a long preparation on the Spark, use a named session:

```bash
tmux new-session -s qwen38-dflash2
./prepare.sh 2>&1 | tee .prepare.log
./download.sh 2>&1 | tee .download.log
```

Attach later with `tmux attach -t qwen38-dflash2`.

## Activate

BF16 target + draft needs the majority of the Spark's unified memory. Stop any
other GPU inference service before launch, then:

```bash
./start.sh
./smoke.sh
```

The default endpoint is `http://127.0.0.1:8888/v1` and the served model name is
`qwen38-27b-bf16-dflash2`. Machine-local overrides belong in ignored `.env`:

```bash
cp .env.example .env
```

`start.sh` never places an HF token value in Docker arguments. It passes only
the environment variable name when a token is already present.

## Prove the useful claims

### 1. API, reasoning, and DFlash metrics

```bash
./smoke.sh
docker logs qwen3.8-27b-bf16-dflash2-sglang | grep -Ei 'dflash|accept'
```

### 2. BF16 baseline versus DFlash 2 throughput

The included benchmark wrapper runs on the serving host, so timings exclude
LAN transport. It uses the sibling `local-llm-benchmark` harness and requires
authoritative `usage.completion_tokens`:

```bash
MAX_TOKENS=1024 CONCURRENCY='1 2 4' REPEATS=3 ./benchmark.sh
```

For a fair A/B, keep every setting constant and change only `MODE`:

```bash
MODE=baseline ./start.sh
./benchmark.sh
./stop.sh

MODE=dflash ./start.sh
./benchmark.sh
```

Raw benchmark JSON remains under the benchmark repository's ignored `results/`
directory. Record execution location, model revisions, SGLang commit, mode,
context length, and concurrency with any reported number.

### 3. Deterministic output equivalence

Capture the non-speculative BF16 target, restart with DFlash 2, and compare the
same greedy prompts:

```bash
mkdir -p results
MODE=baseline ./start.sh
./equivalence.py capture results/baseline.json
./stop.sh

MODE=dflash ./start.sh
./equivalence.py compare results/baseline.json
```

This is a practical regression check. “Lossless” means DFlash verification
preserves the target distribution; it does not mean two independently sampled
temperature-positive requests must be text-identical.

## Initial DGX Spark validation (2026-08-19)

The pinned recipe was run on a 128 GB DGX Spark with its host-local loopback
endpoint. These are narrow operational A/B results, not universal model scores:

| Mode | Decode rate | TTFT | Completion evidence |
|---|---:|---:|---|
| BF16 baseline | 4.584 tok/s | 802 ms | 256 authoritative usage tokens |
| BF16 + DFlash 2 | 11.615 tok/s | 505 ms | 256 authoritative usage tokens |

That initial one-repeat, concurrency-1 result is a 2.534x speedup. A separate
three-prompt greedy comparison passed byte-for-byte output equivalence. The
DFlash smoke request reported a 3.775-token mean acceptance length; acceptance
varies by prompt and should be recorded alongside throughput.

Startup also confirmed the full runtime contract: the target loaded as BF16
(52.27 GB), the draft loaded as `DFlash2DraftModel` (3.64 GB), block size 8 and
five draft layers were active, fused KV materialization was enabled, native
262,144-token context was exposed, and `/v1/models` returned HTTP 200.

## Defaults worth tuning one at a time

| Setting | Default | Reason |
|---|---:|---|
| `DTYPE` | `bfloat16` | Original published target precision |
| `CONTEXT_LENGTH` | `262144` | Native Qwen3.8 context; no YaRN extension |
| `MEM_FRACTION_STATIC` | `0.80` | Conservative first boot on 128 GB unified memory |
| `MAX_RUNNING_REQUESTS` | `4` | Practical initial concurrency cap |
| `DFLASH_BLOCK_SIZE` | `8` | Matches the pinned draft config |
| target/draft attention | `triton` | Conservative GB10-compatible first boot |
| prefill CUDA graphs | disabled | Avoids a 58-shape, roughly 15-minute Spark first-boot capture; decode graphs remain enabled |
| `MODE` | `dflash` | Production candidate; `baseline` is the control |

After the first clean run, test only one change at a time: attention backend,
static memory fraction, CUDA graph shape, then concurrency. Keep startup health,
TTFT, per-stream decode rate, aggregate rate, acceptance length, completion
status, and output-equivalence results together.

## Stop and inspect

```bash
./stop.sh
docker logs qwen3.8-27b-bf16-dflash2-sglang
```

Stopping leaves the container available for post-mortem logs. A later start
archives its logs to `.last-container.log` before replacing the stopped
container.

## Primary references

- [DFlash 2 announcement](https://inco.ai/blog/dflash2/)
- [DFlash reference repository](https://github.com/z-lab/dflash)
- [SGLang DFlash 2 merge](https://github.com/sgl-project/sglang/pull/35371)
- [SGLang quantized-head follow-up](https://github.com/sgl-project/sglang/pull/35462)
- [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B)
- [Qwen3.8-27B-DFlash2](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2)
