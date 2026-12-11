# Qwen-Image-2.1-Turbo configuration comparison

Evidence for [vllm-project/vllm-omni#12036](https://github.com/vllm-project/vllm-omni/pull/12036), collected after submitting the two source commits on 2026-12-11. This evidence lives on a separate fork branch; the implementation PR contains only the CI configuration and recipe.

## Pinned configurations and environment

- Main configuration: `da386ddd4ff305a6338dbe070acd82c567bf4268`.
- Core configuration (tiling and stage profiler disabled): `cfe63d3c8acc04c9900fbb3fca1b8404f8174cfe`.
- Full configuration (also decoder channels-last and explicit FLASH_ATTN): `56ed6808cd852b6339e24f057b19977b20acc9a7`.
- All three use identical runtime source at `56ed6808cd852b6339e24f057b19977b20acc9a7`. The two commits only modify configuration/documentation; configurations were loaded with `git show <revision>:tests/dfx/perf/tests/test_qwen_image_21_turbo_vllm_omni.json`.
- One scheduler-allocated NVIDIA L20X per round, with all three configurations within that round using the same physical GPU. Round 1 used GPU 0; round 2 used GPU 3. Hardware reports SM90 (9.0), 143771 MiB; driver 570.133.20. This is **not an H100 CI baseline calibration**. No foreign GPU compute processes were observed during the retained runs. Host CPU resources were shared and clocks were not pinned.
- vLLM 0.35.0 (`g4cc0dd4cb`), PyTorch 2.14.0+cu132, CUDA 13.2 compatibility libraries, cuDNN 9.25.1, Diffusers 0.42.1, Transformers 5.22.0, FlashInfer 0.7.6.post1, Triton 3.8.0. Actual runtime probes, hardware versions and model config hashes are included in JSON files.
- Weight download metadata records Hugging Face revision `fc13ba1986fcb905854dc8de2f52eee395f49b5b`; all four safetensors files have recorded download ETags and local sizes in `model-identity.json`. These ETags come from the existing download metadata; the 32 GB of weight bytes were not rehashed during timed runs.
- `runtime-env.json` records allowlisted variables from the live benchmark server, including CUDA compatibility `LD_LIBRARY_PATH` and cuDNN `LD_PRELOAD`. These private libraries were used identically in all groups. A stock Python environment without those compatible runtime libraries is not this measured environment.
- `fa3-fwd==0.0.3` was supplied identically to **all** profiles. CUDA CI already installs it via the dev extra. The PR pins an existing selection and does not introduce a new FA3 kernel or dispatch implementation. Loaded FA3 libraries are recorded per server. Opt-in experiment hooks were inactive.
- The editable Omni package emitted a stale version-metadata warning; the actual source commit is recorded above and source diffs were empty throughout. No package changes were made between comparison groups.

## Workload and method

1024×1024, native eight-step Turbo schedule, CFG 1.0, one output per request, BF16. All profiles use the same model weights and benchmark dataset seed 0; the separate quality requests use explicit seeds 42–57. Benchmark prompt generation uses the same local `gpt2` tokenizer snapshot `607a30d783dfa663caf39e06633721c8d4cfcd7e`. Single execution slot, decode CUDA Graph disabled, default regional/dynamic compilation. Balanced comparison order: main → core → head → head → core → main. Each server ran text-to-image C1, editing C1, text-to-image C8, editing C8. Each case had exactly 8 warmups, then 20 measured requests for C1 or 160 for C8. Endpoint generation readiness checks were disabled by the CLI default (`ready_check_timeout_sec=0`); health polling did not generate images.

All **2,160/2,160 timed requests succeeded**, with 1,048,576 pixels/image, zero failed requests and no observed OOM. The 192 warmup requests and 384 separate fixed-sample quality requests are excluded from latency/throughput. Throughput is total completed requests divided by total measured duration across the two rounds. Mean E2EL combines all raw request latencies; C8 includes queue waiting with the retained single execution slot. It is not single-image GPU execution time.

The original core round-2 attempt was automatically aborted when the isolation monitor observed a foreign process during server startup. It had no timed or quality results and is fully excluded. The four earlier completed runs ended before the incident (the latest by 52.686 seconds); an independent review checked their timestamped lease/process samples and approved only those named windows. The exception is bound to their source SHA, start/end timestamps and the original monitor log hash in `isolation-review.json`; the original failure record/log remain preserved locally. After waiting for the first GPU, the entire second round (head/core/main) was requeued on the next available single GPU to keep every within-round comparison on one physical card. The earlier additional head repeat on GPU 0 is preserved in `extra-head-repeat/` as stability evidence, excluded from the balanced aggregate. It adds 360 successful timed requests and 64 quality images (48/48 internal repeat checks and 16/16 equality against the first head run), for 2,520 successful timed requests overall. Sampling cannot prove continuous exclusivity between observations.

A later core startup on GPU 3 also exited before readiness, through vLLM's SIGINT/SIGTERM shutdown handler, with no timed or quality results. Its signal sender could not be determined; the logs showed no model exception or OOM, and GPU isolation checks stayed clean. That startup is also preserved/excluded. The remaining core/main runs were requeued on GPU 3. The harness permits a limited retry only for this pre-readiness signal-shutdown pattern; it does not retry or discard completed measurements automatically. All startup exclusions are recorded in `exclusions.json`.

## Performance

| Case | Main ms | Tiling/profiler off ms | Full candidate ms | Main img/s | Core img/s | Head img/s | Head vs main | Head vs core |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Text-to-image C1 | 1243.9 | 1045.1 | 1025.3 | 0.7990 | 0.9499 | 0.9677 | +21.11% | +1.87% |
| Editing C1 | 1615.9 | 1389.0 | 1376.4 | 0.6156 | 0.7155 | 0.7217 | +17.24% | +0.86% |
| Text-to-image C8 | 9500.5 | 7974.3 | 7754.7 | 0.8229 | 0.9803 | 1.0079 | +22.48% | +2.82% |
| Editing C8 | 12211.4 | 10371.8 | 10204.1 | 0.6404 | 0.7535 | 0.7662 | +19.65% | +1.69% |

![Measured throughput](figures/throughput.png)

| Profile / case | Round 1 img/s | Round 2 img/s |
|---|---:|---:|
| base / Text-to-image C1 | 0.8125 | 0.7859 |
| base / Editing C1 | 0.6220 | 0.6093 |
| base / Text-to-image C8 | 0.8342 | 0.8119 |
| base / Editing C8 | 0.6501 | 0.6309 |
| core / Text-to-image C1 | 0.9591 | 0.9410 |
| core / Editing C1 | 0.7232 | 0.7080 |
| core / Text-to-image C8 | 0.9954 | 0.9656 |
| core / Editing C8 | 0.7607 | 0.7464 |
| head / Text-to-image C1 | 0.9867 | 0.9494 |
| head / Editing C1 | 0.7362 | 0.7077 |
| head / Text-to-image C8 | 1.0264 | 0.9902 |
| head / Editing C8 | 0.7769 | 0.7558 |

The aggregate above combines equal request counts per profile across both rounds. The following within-round ratios show whether the gain reproduces on each allocation; no speed difference between cards is attributed to the configuration change.

| Case | Round 1 core vs main | Round 1 head vs main | Round 2 core vs main | Round 2 head vs main |
|---|---:|---:|---:|---:|
| Text-to-image C1 | +18.04% | +21.44% | +19.73% | +20.80% |
| Editing C1 | +16.26% | +18.36% | +16.21% | +16.16% |
| Text-to-image C8 | +19.33% | +23.03% | +18.93% | +21.95% |
| Editing C8 | +17.00% | +19.49% | +18.31% | +19.80% |

The second commit's Editing C1 throughput changes versus core are +1.80% and -0.05% in the two rounds. The second round is effectively flat (mean E2EL is about 1.403 s for both); these runs do not establish a consistent additional Editing C1 throughput benefit from that commit. The larger main-to-core change and memory tradeoff should be assessed separately. Shared host resources and unpinned clocks limit attribution of tiny differences.

![Within-round throughput gain](figures/paired-gains.png)

## Memory

| Profile | Measured-case peak GiB | Whole-job peak GiB |
|---|---:|---:|
| base | 35.233 | 36.047 |
| core | 37.558 | 37.558 |
| head | 35.140 | 35.140 |

These are sampled NVML device-used-memory peaks at 200 ms intervals, not exact tensor allocation maxima. Measurement windows exclude warmups; whole-job peaks include server startup, warmups, measured requests and quality checks. Per-case and per-job values are also in `performance-summary.json`. Main retains memory after earlier cases, so case ordering matters. No claims are made for other resolutions, GPU capacities or concurrent execution slots.

## Numerical consistency and generated-image review

Each of six comparison servers produced 16 fixed samples (8 text-to-image and 8 edits; seeds 42–57), 16 serial repeats, and 32 mixed C8 requests. **288/288 within-run repeat/concurrent comparisons were RGBA pixel-exact**. **48/48 cross-round comparisons were RGBA pixel-exact**. This is observed repeatability for these tested allocations, not a general guarantee across devices or versions.

The three configurations are **not pixel-identical** to each other. Second-round outputs are identical to their first-round counterparts, so the table below shows the first-round paired comparisons. Per-sample second-round and cross-round metrics are included in `quality-summary.json`.

| Comparison | Kind | Mean RGB SSIM | Min RGB SSIM | Max alpha abs (0–255) | Pixel-exact |
|---|---|---:|---:|---:|---:|
| R1 core vs main | t2i | 0.997363 | 0.996113 | 16 | 0/8 |
| R1 core vs main | edit | 0.990497 | 0.976231 | 8 | 0/8 |
| R1 head vs main | t2i | 0.997343 | 0.996104 | 17 | 0/8 |
| R1 head vs main | edit | 0.990575 | 0.976299 | 8 | 0/8 |
| R1 head vs core | t2i | 0.999263 | 0.999058 | 3 | 0/8 |
| R1 head vs core | edit | 0.998864 | 0.998806 | 1 | 0/8 |

Most numerical difference versus main appears when tiling is removed; the extra decoder channels-last change is smaller. The grouped commits do not isolate the individual speed contribution of tiling vs profiler, or of explicit backend selection vs channels-last. Tiled/full VAE and floating-point channels-last operations may differ numerically. SSIM is an output similarity measure, **not a semantic quality gate**; main images are generated references, not ground truth.

Visual inspection of the 16 paired examples and native worst-difference examples found no obvious new missing objects or major composition defects. Texture, boundary, lighting and shadow differences remain visible on close inspection. The lowest-SSIM edit is sample 15 (seed 57), adding a soft shadow. Production quality acceptance remains for the model owner. These eight edit prompts use one reference image and do not cover all editing scenarios.

[Samples 0–3](figures/paired-images-1.png) · [Samples 4–7](figures/paired-images-2.png) · [Samples 8–11](figures/paired-images-3.png) · [Samples 12–15](figures/paired-images-4.png)

The unmodified first-round 1024×1024 RGBA outputs are in `images/base`, `images/core`, and `images/head`. All 384 request-result records, including repeat hashes, are in the six `runs/*/quality-results.json` files. Repeated image files are omitted from this public bundle; they were verified against the native local artifacts during independent review. Exact request payloads, prompts, reference input, and source configuration flags are included.

## Reproduction and other checks

On a provisioned H100, check out one configuration revision at a time and run the existing CI benchmark with the same model available:

```bash
unset DIFFUSION_ATTENTION_BACKEND
pytest -sv tests/dfx/perf/scripts/run_benchmark.py --assert-baseline \
  --test-config-file tests/dfx/perf/tests/test_qwen_image_21_turbo_vllm_omni.json \
  -m 'full_model and diffusion and cuda and H100 and cards_1' --run-level full_model
```

This reproduces the repository CI workload. This local comparison instead replayed its server/request configuration with the recorded benchmark CLI commands and used local model/tokenizer caches. The actual per-case command arrays and per-run server commands are in `runs/`; `<REPO>`, `<MODEL_DIR>` and `<ARTIFACT_DIR>` replace machine-specific paths. The `server-command.json` command array and `ci-config.json` are authoritative; legacy unused experiment CLI defaults in its `options` field do not override them.

Applicable pre-commit hooks and the configuration scope check passed. Existing CPU FlashAttention selection tests: **15 passed, 84 deselected**. Non-Turbo and Ascend configurations, all request workloads and existing H100 thresholds remain unchanged.

GitHub's pre-commit, Build Wheel, CodeQL and Read the Docs checks also succeeded for the candidate; their status is recorded in `github-checks.json`. Those checks do not establish H100 GPU performance or semantic image quality.

This run did not execute SGLang, a standard H100 CI job, a larger image/workload matrix, or a formal Turbo semantic quality suite. It therefore establishes a local improvement over identically provisioned main, not SGLang parity or unconditional quality acceptance.

Raw per-request metrics, timestamps, memory samples and per-profile flags are included. `SHA256SUMS` covers this evidence bundle. Numeric data are unchanged; local filesystem paths and the GPU UUID are removed or replaced for publication.
