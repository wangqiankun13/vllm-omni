# Qwen-Image-2.1-Turbo performance evidence

Supporting data for [vllm-project/vllm-omni#12277](https://github.com/vllm-project/vllm-omni/pull/12277), head [`5718ca05ec`](https://github.com/wangqiankun13/vllm-omni/commit/5718ca05ec332a590a8d4ec810a1bd9b11abd9e4). The implementation branch is separate. Each experiment used a single scheduler-allocated NVIDIA L20X. Compare variants within each experiment because the physical GPU and host load can differ across experiments.

**3,600 timed requests, all successful.** The 10 runs also produced 640 fixed-input outputs outside the timed windows. Open the [per-run results](runs/), [paired outputs](outputs.md), [edit reference](https://github.com/wangqiankun13/vllm-omni/blob/cad7d7659d8184b47227f7fa24d73084acb0cc02/benchmark-results/qwen21-turbo-20261211/reference.png), [requests and seeds](inputs/requests.json), [commands](commands.json), [source and runtime identifiers](experiment.json) or [full metrics](summary.json).

**C · Direct comparison.** 0.8686 → 0.8835 images/s (+1.71%). One GPU, two rounds per variant in base, head, head, base order. All current-head changes are enabled together. All 1,440 timed requests succeeded. For round 2 base generation at C8, memory and isolation sampling had gaps of 7.5 s and 10.2 s respectively. Request timings were complete.

**A · RoPE only.** 0.8525 → 0.8709 images/s (+2.16%). Two rounds in base, RoPE, RoPE, base order. The second generation C8 baseline was slow. Individual generation C8 gains ranged from 0.77% to 7.06%. All requests from both rounds are included.

**B · QKV removal.** 0.9058 → 0.8935 images/s (-1.35%) when removing the custom kernel. The current head ran first, then the previous revision with the kernel. One pair only. The text and postprocessing code are identical for these runs.

## Results by run

Each workload cell links to the benchmark client’s `result.json` with the tokenizer path normalized and gives images/s. The final columns show pooled throughput across all four workloads and the highest sampled device memory during the timed windows. Rows are in execution order within each experiment.

| Run and quality record | Generate C1 | Edit C1 | Generate C8 | Edit C8 | All, img/s | Peak GiB |
|---|---:|---:|---:|---:|---:|---:|
| [A/base-1](runs/A/base-1/quality.json) | [0.9610](runs/A/base-1/t2i_c1/result.json) | [0.7224](runs/A/base-1/edit_c1/result.json) | [1.0001](runs/A/base-1/t2i_c8/result.json) | [0.7650](runs/A/base-1/edit_c8/result.json) | 0.8620 | 35.14 |
| [A/rope-1](runs/A/rope-1/quality.json) | [0.9800](runs/A/rope-1/t2i_c1/result.json) | [0.7281](runs/A/rope-1/edit_c1/result.json) | [1.0077](runs/A/rope-1/t2i_c8/result.json) | [0.7741](runs/A/rope-1/edit_c8/result.json) | 0.8710 | 35.15 |
| [A/rope-2](runs/A/rope-2/quality.json) | [0.9801](runs/A/rope-2/t2i_c1/result.json) | [0.7303](runs/A/rope-2/edit_c1/result.json) | [1.0181](runs/A/rope-2/t2i_c8/result.json) | [0.7676](runs/A/rope-2/edit_c8/result.json) | 0.8709 | 35.15 |
| [A/base-2](runs/A/base-2/quality.json) | [0.9535](runs/A/base-2/t2i_c1/result.json) | [0.7100](runs/A/base-2/edit_c1/result.json) | [0.9509](runs/A/base-2/t2i_c8/result.json) | [0.7637](runs/A/base-2/edit_c8/result.json) | 0.8433 | 35.14 |
| [B/head](runs/B/head/quality.json) | [1.0131](runs/B/head/t2i_c1/result.json) | [0.7479](runs/B/head/edit_c1/result.json) | [1.0401](runs/B/head/t2i_c8/result.json) | [0.7898](runs/B/head/edit_c8/result.json) | 0.8935 | 35.15 |
| [B/previous](runs/B/previous/quality.json) | [1.0320](runs/B/previous/t2i_c1/result.json) | [0.7565](runs/B/previous/edit_c1/result.json) | [1.0555](runs/B/previous/t2i_c8/result.json) | [0.7998](runs/B/previous/edit_c8/result.json) | 0.9058 | 35.15 |
| [C/base-1](runs/C/base-1/quality.json) | [0.9599](runs/C/base-1/t2i_c1/result.json) | [0.7175](runs/C/base-1/edit_c1/result.json) | [1.0113](runs/C/base-1/t2i_c8/result.json) | [0.7704](runs/C/base-1/edit_c8/result.json) | 0.8683 | 35.14 |
| [C/head-1](runs/C/head-1/quality.json) | [1.0032](runs/C/head-1/t2i_c1/result.json) | [0.7429](runs/C/head-1/edit_c1/result.json) | [1.0249](runs/C/head-1/t2i_c8/result.json) | [0.7818](runs/C/head-1/edit_c8/result.json) | 0.8832 | 35.15 |
| [C/head-2](runs/C/head-2/quality.json) | [0.9985](runs/C/head-2/t2i_c1/result.json) | [0.7447](runs/C/head-2/edit_c1/result.json) | [1.0266](runs/C/head-2/t2i_c8/result.json) | [0.7819](runs/C/head-2/edit_c8/result.json) | 0.8837 | 35.15 |
| [C/base-2](runs/C/base-2/quality.json) | [0.9702](runs/C/base-2/t2i_c1/result.json) | [0.7267](runs/C/base-2/edit_c1/result.json) | [1.0097](runs/C/base-2/t2i_c8/result.json) | [0.7704](runs/C/base-2/edit_c8/result.json) | 0.8689 | 35.14 |

### Merge base to current head · C/base → C/head

| Workload | Requests per side | Images/s | Change | Mean E2E ms | p95 E2E ms |
|---|---:|---:|---:|---:|---:|
| Generate C1 | 40 | 0.9651 → 1.0009 | +3.71% | 1027.4 → 991.6 | 1048.3 → 1005.5 |
| Edit C1 | 40 | 0.7221 → 0.7438 | +3.00% | 1374.9 → 1335.2 | 1380.4 → 1345.1 |
| Generate C8 | 320 | 1.0105 → 1.0258 | +1.51% | 7735.3 → 7621.4 | 7932.6 → 7818.8 |
| Edit C8 | 320 | 0.7704 → 0.7819 | +1.49% | 10148.6 → 9999.8 | 10412.6 → 10251.9 |

### RoPE only · A/base → A/rope

| Workload | Requests per side | Images/s | Change | Mean E2E ms | p95 E2E ms |
|---|---:|---:|---:|---:|---:|
| Generate C1 | 40 | 0.9572 → 0.9801 | +2.39% | 1036.1 → 1012.5 | 1046.8 → 1031.9 |
| Edit C1 | 40 | 0.7161 → 0.7292 | +1.82% | 1387.4 → 1361.9 | 1403.1 → 1371.4 |
| Generate C8 | 320 | 0.9749 → 1.0129 | +3.90% | 8022.5 → 7718.2 | 9085.7 → 8090.1 |
| Edit C8 | 320 | 0.7644 → 0.7709 | +0.85% | 10228.7 → 10143.0 | 10515.5 → 10486.9 |

### QKV removal · B/previous → B/head

| Workload | Requests per side | Images/s | Change | Mean E2E ms | p95 E2E ms |
|---|---:|---:|---:|---:|---:|
| Generate C1 | 20 | 1.0320 → 1.0131 | -1.83% | 960.8 → 979.1 | 970.8 → 988.7 |
| Edit C1 | 20 | 0.7565 → 0.7479 | -1.14% | 1313.0 → 1327.6 | 1320.1 → 1335.6 |
| Generate C8 | 160 | 1.0555 → 1.0401 | -1.47% | 7405.5 → 7516.7 | 7609.6 → 7707.7 |
| Edit C8 | 160 | 0.7998 → 0.7898 | -1.25% | 9775.8 → 9899.1 | 10008.4 → 10143.8 |

## What ran

- Merge base [`85d5d3107e`](https://github.com/wangqiankun13/vllm-omni/commit/85d5d3107ee2c1395e6e82d971fb652511b2637b) and current head [`5718ca05ec`](https://github.com/wangqiankun13/vllm-omni/commit/5718ca05ec332a590a8d4ec810a1bd9b11abd9e4). The previous PR revision [`9afc45c137`](https://github.com/wangqiankun13/vllm-omni/commit/9afc45c137a526bc3c5aae114cf62947b17d8f29) includes the removed kernel. The RoPE-only control combines the merge-base pipeline with the current transformer. The file digests and revisions are in [experiment.json](experiment.json).
- One L20X per experiment, SM90, 143771 MiB, driver 570.133.20, CUDA 13.2, PyTorch 2.14.0+cu132, vLLM 0.35.0, Transformers 5.22.0, Diffusers 0.42.1, Triton 3.8.0, fa3-fwd 0.0.3. Local package metadata emitted a vLLM-Omni version warning. Source identity was checked from imports and file snapshots.
- Offline [checkpoint](https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo/tree/fc13ba1986fcb905854dc8de2f52eee395f49b5b) at `fc13ba1986fcb905854dc8de2f52eee395f49b5b`. Revision from cached download metadata. Config digests were checked, while weight contents were not rehashed. BF16, native eight steps, CFG 1, 1024×1024.
- [CI case](inputs/ci-config.json) with one execution slot, default regional compilation, disabled decode CUDA graph, channels_last VAE decoder and FLASH_ATTN. Hardware targets and thresholds in that configuration describe CI. Local runs did not evaluate the H100 gate.
- Client concurrency 1 and 8. Random prompts of 8 tokens, dataset seed 0, one random 1024×1024 image per edit. Each workload has 8 warmups and 20 timed requests at C1 or 160 at C8. Startup and fixed-input checks are excluded. Timings include queueing.

## How to verify

From this directory, run `python verify.py` with Python 3.10+ to check [SHA256SUMS](SHA256SUMS), compare the two sets of per-request hashes and recompute latency, throughput and sampled memory. The default check requires only the standard library.

To verify the actual image bytes and decoded pixels as well, install Pillow and use a Git checkout that contains the [public image commit](https://github.com/wangqiankun13/vllm-omni/tree/cad7d7659d8184b47227f7fa24d73084acb0cc02/benchmark-results/qwen21-turbo-20261211). The following commands run from the evidence directory inside a checkout of this fork. The verifier reads the image commit with `git show` and runs on CPU.

```sh
git fetch --depth=1 https://github.com/wangqiankun13/vllm-omni.git cad7d7659d8184b47227f7fa24d73084acb0cc02
python verify.py --media-repo .
```

Each case contains a result.json from the benchmark client. Only the local tokenizer path was replaced with `gpt2`. Numeric fields, individual request latencies and stage metrics are unchanged. The samples.csv files contain the raw NVML samples within each window.json interval. Each starts at benchmark end minus duration. Time columns use Unix seconds. NVML reports device-wide memory including allocator reservations. A sampled peak may miss short spikes.

Throughput is total completed requests divided by total elapsed benchmark seconds. Mean and p95 pool individual requests with linear percentile interpolation. Shared host, unlocked clocks. Neither images/s nor latency includes server startup.

## Fixed-input checks

Each run uses 16 separate fixed requests, a serial repeat and 32 requests at mixed C8. CPU generator seeds 42–57 cover eight generations and eight edits with a shared reference. These requests are distinct from the random timing workload. Each [run](runs/) contains a quality.json mapping every request to its original PNG and the SHA256 digests of both the file and decoded RGBA pixels. Each output was compared byte for byte to the corresponding PNG from the earlier public run. All 640 outputs map to 16 unique files. Their public links and both hashes appear in the [image manifest](inputs/public-images.json).

The [paired output index](outputs.md) links each public PNG, the exact request including the prompt, and the quality manifests. Both rounds of C matched on all 64 pairs each, for 128/128 PNG byte matches and 128/128 RGBA pixel matches. Exact matches on these inputs do not establish semantic quality or bitwise equivalence on other architectures, model variants or compilers.

## Exclusions

A prior baseline in A encountered 12 HTTP 500s during server shutdown. The whole attempt was excluded before restarting A. A later baseline attempted after both runs in B was interrupted by an unrelated GPU process. The process appeared 323 seconds after the second included run finished. The entire interrupted baseline was excluded. No slow requests were dropped from any included run.

## Reproduction

The [commands](commands.json) preserve the argument vectors with local paths and ports parameterized. Set MODEL_PATH and GPT2_PATH to the offline checkpoints and PORT to an available port. Run the server at the specified revision on an allocated GPU. For the RoPE-only control use the transformer from the current head in an otherwise unchanged merge-base tree. Launch the client cases from another shell, in listed order, setting a fresh RESULT_DIR per case. Use a fresh server per run. The public request JSON files linked in [the index](outputs.md) include the prompt and every request parameter. Fixed generation inputs use /v1/images/generations with a JSON body. For /v1/images/edits send the request fields as form values and the reference PNG as image[].
