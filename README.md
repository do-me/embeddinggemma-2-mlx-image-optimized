# embeddinggemma-2-mlx-image-optimized

Native MLX image and multimodal inference for [EmbeddingGemma 2](https://huggingface.co/google/embeddinggemma-2) on Apple Silicon.
Disclaimer: purely vibe-coded with Neon but benchmarked. 

## Which model should I use?

**For a new photo search index on an M3 Max, start with dense BF16, 140 soft tokens and 768 dimensions.** For sustained bulk indexing, use the [100-token GPU and Neural Engine pipeline](#gpu-and-neural-engine-pipeline-at-100-tokens). It reached 60.94 images/s with the included bridge checkpoint. Recall@1 fell by 0.22 and 0.40 percentage points versus **dense 100**. For short jobs, use the [same checkpoint on MLX](#learned-residual-at-100-tokens) to skip Core ML setup.

![Speed versus quality on the M3 Max. Dense 280 has the best recall, Dense 140 is the general-purpose choice, and only Bridge 576 on the GPU and Neural Engine exceeds 60 images/s while losing less than one point in both retrieval directions.](results/speed_quality.svg)

**Higher means better retrieval. Farther right means faster indexing.** Each point shows the worse of the two Recall@1 changes from dense 100 on Flickr8k. The circled bridge lost 0.22 and 0.40 points, so it sits at −0.40. GPU-only Combined 544 sits exactly at −1.00 and misses the strict cutoff. Dense 49 falls below the chart at −5.20 points.

All configurations use the [same BF16 base model](https://huggingface.co/mlx-community/embeddinggemma-2-bf16). Dense labels give the soft-token budget. The other approaches use 100 soft tokens. Numbers such as 576 and 544 give the patch count retained inside the vision encoder.

| Use case | Recommended configuration | Images/s | Text → image R@1 | Image → text R@1 |
|---|---|---:|---:|---:|
| Highest measured Flickr8k recall, fine details, existing 280-token indexes | [Dense 280](#flickr8k-retrieval-and-throughput), the image API default | 9.84 | 81.88% | 91.30% |
| General photo search and mixed collections | [Dense 140](#content-adaptive-patch-reduction-on-m3-max) | 23.73 | 80.60% | 91.00% |
| Reference for the 100-token optimizations | [Dense 100](#gpu-and-neural-engine-pipeline-at-100-tokens) | 35.70 | 79.28% | 90.50% |
| Faster bulk indexing without extra weights | [100 with 20% patch reduction](#content-adaptive-patch-reduction-on-m3-max), after block 2 | 41.34 | 78.74% | 90.40% |
| Short batches or MLX-only deployment | [Bridge 576 on GPU](#gpu-and-neural-engine-pipeline-at-100-tokens) | 53.70 | 78.90% | 90.40% |
| Sustained indexing with the included weights and both accelerators | [100 with pipelined bridge](#gpu-and-neural-engine-pipeline-at-100-tokens), 576 patches | 60.94 | 79.06% | 90.10% |
| MLX-only indexing near 60 images/s with a one-time fit | [Combined 544 on GPU](#combining-width-pruning-and-block-replacement) | 60.37 | 78.36% | 89.50% |
| Faster indexing with both accelerators and a larger image → text loss | [Narrow 576](#how-much-faster-can-pruning-go), experimental | 64.53 | 78.44% | 89.10% |
| Highest measured throughput with a one-time fit | [Combined 544 on both accelerators](#how-much-faster-can-pruning-go), experimental | 69.05 | 78.22% | 89.60% |
| Higher throughput without selector weights, larger recall loss acceptable | [100 with heuristic selection](#fast-100-token-indexing-on-m3-max), 544 patches | 53.54 | 77.62% | 89.60% |
| Rough first pass where missed matches are cheap | [Dense 49](#flickr8k-retrieval-and-throughput), experimental | 64.48 | 74.66% | 85.30% |

The [chart](plot_tradeoff.py) and table use separate M3 Max runs on the same 1,000 Flickr8k test images and 5,000 captions with raw cosine, 8 workers and 768 dimensions. Dense 280 and 49 use a single pass. Dense 140 and 20% reduction use a warm pass. Those four used batch size 8. The rest use three-pass medians at batch size 16. Rates exclude model setup. Use the linked paired comparisons for speedups and uncertainty.

### Other constraints

- **LiteRT deployment** — [Use Metal for image throughput](#google-litert-on-apple-silicon). MLX was fastest overall on the M3 Max.
- **Small text, documents or tiny objects** — Start at dense 280 and compare 560 on your own queries. Flickr8k measures photo retrieval. It does not establish OCR accuracy. The fast selectors favor central content.
- **Several views per item** — Start with [native multiview encoding](#quickstart) at 140 per view for a joint vector. For four compass views, also test averaging four 70-token embeddings and normalizing the result. See the [outdoor evaluation](#representation-quality-mrl--zero-shot-retrieval-findings).
- **Limited index storage** — Keep BF16 and set `truncate_dim=256` for both images and text. This cuts float32 vector storage from 3,072 to 1,024 bytes before index overhead. Validate the recall tradeoff before truncating.
- **Limited model memory** — Try `mlx-community/embeddinggemma-2-8bit` with dense inference. The 128 GB M3 Max has ample room for BF16. The fixed patch limits require BF16.
- **Reproducing the research** — Use `flickr8k-gram.safetensors` to isolate the learned selector. Use `flickr8k-reconstructed.safetensors` to add the projector update and `flickr8k-bridge.safetensors` to also replace vision block 3.

## Quickstart

Run from the checkout on Apple Silicon. Install with `uv sync` and run your Python file with `uv run python search.py`. The first run downloads the model. The optional selector paths below are relative to the checkout.

```python
from pathlib import Path
from fast_eg2_mlx import FastEmbeddingGemma2

paths = sorted(Path("photos").glob("*.jpg"))
if not paths:
    raise SystemExit("Add JPEG files to photos/ first")

runner = FastEmbeddingGemma2()
images = runner.encode_images(paths, max_soft_tokens=140, batch_size=8, num_workers=8)
queries = runner.encode_texts(["a dog jumping into water"], prompt_name="SearchQuery")
scores = queries @ images.T
print(paths[scores[0].argmax()])
```

The runner accepts paths, JPEG bytes and PIL images. Keep image inputs unprompted and put `SearchQuery` on the text side. Both encoders return normalized vectors. The dot product above works for a single query. Reserve `row_zscore_similarity` for a bank of multiple prompts because one prompt has zero within-row variance.

For one vector per group of related images, pass a list of groups. Each group in this example contains a ground photo and an aerial photo of the same location.

```python
groups = [["site1-ground.jpg", "site1-aerial.jpg"], ["site2-ground.jpg", "site2-aerial.jpg"]]
joint = runner.encode_multiview_groups(
    groups, view_labels=["Ground view", "Aerial view"], max_soft_tokens=140, batch_size=8
)
```

Record the model, token budget, selector, output dimension and prompt with each index. Before switching an existing index, compare both configurations on representative queries.

## M3 Max tuning

### JPEG throughput at fixed resolution

| Token budget | Original img/s | Optimized img/s | Gain | Mean cosine vs original |
|---:|---:|---:|---:|---:|
| 70 | 33.49 | 48.72 | +45.5% | 0.99984 |
| 140 | 18.64 | 22.97 | +23.2% | 0.99995 |

Medians of three warm runs, batch 8, 8 workers, MLX 0.33.0, mlx-vlm 0.8.5. Each run decoded and resized 96 JPEGs from paths, including output normalization. We resized eight macOS sample pictures to 4032 × 3024, saved them at JPEG quality 94 and repeated the list twelve times. This exercises the decoder on large files with a warm filesystem cache. Mixed aspect ratios, cold compilation and long jobs with existing chunk prefetch can yield different gains. [Raw runs](results/m3_max_fusion.json).

The runner now submits each full aspect bucket immediately while worker threads continue decoding. It preserves the input order and flushes partial batches periodically. The old pipeline waited for a whole chunk before submitting any work. Dense BF16 vision layers also use one packed QKV projection and a Metal kernel that combines head RMS normalization with axial rotation. The packed weights add about 54 MiB. Reduction order changes BF16 rounding. Pass `fuse_vision=False` for the previous math. Quantized vision projections and `use_fast_rms_norm=False` use the reference path.

## GPU and Neural Engine pipeline at 100 tokens

**All three passes exceeded 60 images/s.** Overlapping batches increased throughput by 13.5% over running the same bridge on MLX alone and by 70.7% over dense 100. Scheduling the two devices serially was slower than using just the GPU. Its embeddings were identical to the overlapping run.

| 100-token path | Passes in images/s | Median | Text → image R@1 | Image → text R@1 | Change vs dense in points |
|---|---|---:|---:|---:|---:|
| Dense, MLX | 34.976 / 35.701 / 35.712 | 35.701 | 79.28% | 90.50% | — |
| Bridge 576, MLX | 52.678 / 53.698 / 53.729 | 53.698 | 78.90% | 90.40% | −0.38 / −0.10 |
| Bridge 576, serial MLX and Core ML | 40.998 | — | 79.06% | 90.10% | −0.22 / −0.40 |
| **Bridge 576, overlapping batches** | 60.293 / 61.546 / 60.935 | **60.935** | **79.06%** | **90.10%** | **−0.22 / −0.40** |

The [paired benchmark](results/pipeline_flickr8k.json) used all 1,000 Flickr8k test images and all 5,000 SearchQuery captions on a 128 GB M3 Max with macOS 27.2.1, MLX 0.33.0 and Core ML Tools 9.0. We timed in-memory JPEG decoding through normalized output with batch size 16 and 8 workers. The middle pass ran in reverse order. The three timed passes gave identical vectors for each configuration. We excluded loading, setup, caption encoding and search. Adding the measured 2.78 seconds of pipeline setup to the first pass gives 51.65 images/s for a one-off 1,000-image job.

Retrieval used raw cosine with no calibration or reranking. Against dense 100, the net change was 11 fewer correct caption queries and 4 fewer correct image queries. Paired 95% bootstrap intervals were −1.14 to +0.72 points and −2.00 to +1.20 points. Both allow losses above one point on other samples. We evaluated several configurations on this split. Validate on independent photos before relying on a strict bound.

The [pipeline](ane_pipeline.py) keeps two image batches in flight. While Core ML runs a feed-forward layer for one batch, MLX can process the other batch on the GPU. Each batch resumes on the GPU with its own Core ML output. Attention, patch selection, pooling and the language tower stay on MLX. A single image has no second batch to overlap.

The default uses the checked-in [bridge](selectors/flickr8k-bridge.safetensors), 576 retained patches and the feed-forward layers of vision blocks 5, 7, 9, 11, 13 and 15. The [native bridge](ane_bridge.m) passes FP16 activations to Core ML and supplies [output buffers](https://developer.apple.com/documentation/coreml/mlpredictionoptions/outputbackings) directly. Core ML [excludes the GPU](https://developer.apple.com/documentation/coreml/mlcomputeunits/cpuandneuralengine). Setup checks that the compute plan prefers the Neural Engine for the offloaded operations. CPU fallback remains possible. The plan and queue counts do not measure simultaneous hardware utilization.

All six layers preferred the Neural Engine for all five compute operations each. Every image used all six layers. Of 6,000 Core ML predictions per pass, 5,958 ran with another GPU batch submitted. Mean embedding cosine to the GPU-only bridge was 0.99984. The small numerical differences come from changing the compute path, and persist when we disable overlap.

### Run the pipeline

Use the checkout on Apple Silicon with Xcode Command Line Tools installed. Create the pipeline once per indexing job to amortize conversion and compilation. The example uses the standard image delimiters and returns 768-dimensional unit vectors in input order.

```python
from ane_pipeline import ImagePipeline
from compress_vision import load_bridge

with ImagePipeline(load_bridge()) as pipeline:
    vectors = pipeline.encode_images(paths, batch_size=16, num_workers=8)
    print(pipeline.stats)
```

Run the example with `uv run --with coremltools==9.0 python index.py`. If an aspect ratio prevents reduction to the fixed patch count, that batch stays on MLX and contributes to `gpu_only_images`. Use `overlap=False` for the serial control. The default `FastEmbeddingGemma2` API has no Core ML dependency.

To repeat the comparison, use [the full Flickr8k test file](#reproduce) and run from the checkout. Add `--blocks` followed by increasing one-based block numbers to change the split.

```bash
uv run --extra retrieval --with coremltools==9.0 python benchmark_pipeline.py test.parquet \
    --passes 3 --serial
```

### How much faster can pruning go?

The [initial sweep](results/pipeline_sweep_flickr8k.json) peaked at **69.05 images/s** with [Combined 544](#combining-width-pruning-and-block-replacement) and five offloaded layers. We rechecked all 1,000 images with the released code. The 544-patch vectors and all caption vectors matched exactly. The dense reference changed slightly from 79.26% / 90.40% to 79.28% / 90.50%. At 78.22% / 89.60%, Combined 544 missed the strict target against both references. Its losses against the released dense encoder were 1.06 / 0.90 points. To repeat it, add `--widths build/width/hybrid.safetensors --patches 544 --magnitude-aware --blocks 7 9 11 13 15` to the benchmark command.

The [narrower 576-patch model](results/pipeline_front_flickr8k.json) reached 64.53 images/s with the six Core ML layers used by Bridge 576. Its Recall@1 was 78.44% / 89.10%, down 0.84 / 1.40 points from dense 100. The GPU-only version already lost 0.80 / 1.30 points at 57.43 images/s. Most of the loss came from pruning. On the development split the overlapping version lost just 0.22 / 0.20 points, which illustrates the uncertainty across splits.

The `front` plan removes 1,024 feed-forward channels per block in the first six blocks while keeping all attention heads. As with the hybrid plan, loading the bridge skips the original block 3. To reproduce this experiment, [download training shard 0](#fit-once-and-reuse) for the one-time projection fit.

```bash
uv run --extra retrieval python compress_vision.py train0.parquet \
    --plan front --output build/width/front.safetensors
uv run --extra retrieval --with coremltools==9.0 python benchmark_pipeline.py test.parquet \
    --widths build/width/front.safetensors --passes 3 --serial
```

## Combining width pruning and block replacement

The bridge and [hybrid width pruning](#structured-vision-pruning-at-100-tokens) can run together. Block 3 uses its learned residual, so the two projections fitted for that block are skipped. The other narrowed blocks retain their fitted weights. All configurations below process the same images at 100 tokens and use raw cosine against the same 5,000 text vectors.

| 100-token path | Passes in images/s | Median | Text → image R@1 | Image → text R@1 | Change vs dense in points |
|---|---|---:|---:|---:|---:|
| Dense | 34.438 / 35.124 / 35.117 | 35.117 | 79.28% | 90.50% | — |
| Bridge 576 | 51.902 / 52.896 / 52.858 | 52.858 | 78.90% | 90.40% | −0.38 / −0.10 |
| Combined 576 | 56.276 / 57.485 / 57.510 | 57.485 | 78.64% | 89.00% | −0.64 / −1.50 |
| Combined 544, magnitude-aware | 58.901 / 60.430 / 60.365 | 60.365 | 78.36% | 89.50% | −0.92 / −1.00 |
| Combined 512 | 61.924 / 63.427 / 63.003 | 63.003 | 77.20% | 89.00% | −2.08 / −1.50 |

**Use Bridge 576 when both observed losses must stay below one point.** Combined 544 was 14.2% faster than Bridge 576 and 71.9% faster than dense. It missed the strict target by one correct image-to-text retrieval. The paired 95% intervals for Combined 544 versus dense were −1.94 to +0.10 points for text → image and −2.50 to +0.60 points for image → text. The 60 images/s figure is a median. The first pass was slower.

The 544-patch variant also changes the Metal matcher. Cosine treats two parallel patch vectors as interchangeable even if their lengths differ substantially. The new score `2 × dot(x, y) / (‖x‖² + ‖y‖²)` favors similar lengths too. It reuses the same three reductions. The learned score and center weighting stay unchanged. Speed comes from carrying fewer patches through the tower. On development images, changing the score at 544 patches moved text → image R@1 from 77.92% to 77.96% and image → text from 88.50% to 89.20%. Penalizing matches across pooling cells traded 0.20 points in one direction for 0.20 in the other, so we left it out.

We also tried restoring detail at 512 patches. On 1,536 training images we fit a correction from the first-block features lost when a patch is replaced, pooled over 3×3 cells, plus final student features. The development result was 77.50% / 87.30% at 61.47 images/s. Refitting just the final projection reached 77.54% / 87.30% at 62.90 images/s. Neither restored enough recall to justify shipping the correction.

At 544 patches, refitting the projector with ridge multipliers 0.3 and 1.0 gave 77.86% / 88.50% and 78.14% / 88.70% on development images. Both reduced mean Recall@1 compared with the existing projector (77.96% / 89.20%), so we kept the existing weights.

[Full test and development results](results/combined_flickr8k.json) include paired bootstrap intervals. The test ran three passes on the M3 Max with batch 16 and 8 workers. Order reversed on pass two. We timed in-memory JPEGs through normalized output and scored first-pass vectors on 1,000 images. Treat sub-point differences cautiously given repeated testing on Flickr8k.

### Run the combined model

[Fit the hybrid weights once](#fit-once-and-reuse) or reuse an existing hybrid file. The examples below use the same BF16 base and the bridge checkpoint in this checkout.

```python
from compress_vision import load_bridge

runner = load_bridge("build/width/hybrid.safetensors", patch_limit=544, magnitude_aware=True)
vectors = runner.encode_images(paths, max_soft_tokens=100, batch_size=16, num_workers=8)
```

The benchmark accepts the saved file directly.

```bash
uv run --extra retrieval python benchmark_width.py test.parquet \
    --bridge-weights build/width/hybrid.safetensors --passes 3
```

## Learned residual at 100 tokens

**For bulk photo indexing on the M3 Max, use the [bridge checkpoint](selectors/flickr8k-bridge.safetensors).** It includes the reconstructed patch selector, its fitted image projector and a BF16 matrix that replaces the third vision block. Load it directly from the checkout. No fitting, captions, score calibration or reranking are required at inference.

```python
from fast_eg2_mlx import FastEmbeddingGemma2

runner = FastEmbeddingGemma2(
    fast_patch_limit=576,
    reduction_layer=1,
    patch_selector="selectors/flickr8k-bridge.safetensors",
)
images = runner.encode_images(paths, max_soft_tokens=100, batch_size=16, num_workers=8)
queries = runner.encode_texts(["a dog jumping into water"], prompt_name="SearchQuery")
scores = queries @ images.T
```

| 100 tokens | Three passes in images/s | Median | Text → image R@1 | Image → text R@1 |
|---|---|---:|---:|---:|
| Dense | 35.080 / 35.710 / 35.738 | 35.710 | 79.28% | 90.50% |
| Reconstructed 576 | 50.260 / 51.215 / 51.169 | 51.169 | 78.32% | 89.60% |
| Bridge 576 | 52.778 / 53.800 / 53.782 | 53.782 | 78.90% | 90.40% |

Bridge was 50.6% faster than dense 100 and 5.1% faster than reconstructed. Recall@1 changed by -0.38 and -0.10 percentage points relative to dense 100. The paired 95% intervals were -1.30 to +0.56 and -1.70 to +1.40 points. The measured losses are under one point in both directions. The intervals still allow larger losses.

### How the replacement works

The third block normally computes attention and a gated feed-forward network over the retained patches. We replace it with a single residual update, `h + RMSNorm(h) @ W`, with no learned normalization scale. This preserves the patch count and the 768-dimensional output. The other 15 blocks are unchanged.

For each candidate block we fit a 768 × 768 matrix to predict the change in patch features. We used the first 256 images from Flickr8k training shard 0 and a ridge penalty of 0.005 times the mean diagonal of the normalized inputs' Gram matrix. We ranked blocks 2–16 by cosine similarity to the reconstructed encoder on 64 development images. Block 3 ranked first. On the full development split its replacement gave 78.64% / 89.10% R@1, compared with 78.50% / 88.60% for reconstructed and 78.80% / 89.30% for dense.

The [paired test results](results/bridge_flickr8k.json) cover 1,000 in-memory JPEGs and 5,000 SearchQuery captions with raw cosine. Each pass timed JPEG decoding through normalized output. The second pass reversed the model order. The result keys `reference_576` and `learned_576` denote reconstructed and bridge respectively. The original patch heuristic and several variants have been evaluated on this test split. Validate on independent photos before assuming the same gain.

### Reproduce or refit

Run from the checkout with the [Flickr8k files](#reproduce). The second command is optional and fits only the new residual using the existing reconstructed checkpoint.

```bash
uv run --extra retrieval python benchmark_adaptive.py test.parquet \
    --fast-limits 576 --batch-size 16 --passes 3 \
    --selector selectors/flickr8k-bridge.safetensors \
    --reference-selector selectors/flickr8k-reconstructed.safetensors
uv run --extra retrieval python fit_bridge.py train0.parquet --output build/bridge.safetensors
```

## Google LiteRT on Apple Silicon

[Google's desktop release](https://developers.googleblog.com/run-gemma-4-faster-on-desktop-with-new-litert-accelerators/) compares CoreAI with LiteRT Metal on an M4 Pro summarizing a 16,000-token document using Gemma 4 E2B. We tested the [EmbeddingGemma 2 740M packages](https://huggingface.co/litert-community/embeddinggemma-2-740m-litert-lm) on the 128 GB M3 Max running macOS 27.2.1, using the [CoreAI quickstart](https://developers.google.com/edge/litert/next/litert_lm_npu).

**Keep MLX for image indexing on this Mac.** It processed the test set 1.90× as fast as LiteRT Metal and 4.87× as fast as LiteRT CoreAI. If your application requires LiteRT, choose Metal for this workload.

| Image encoder, 140 tokens | Seconds for 1,000 images | Images/s | Text → image R@1 | Image → text R@1 | Mean cosine to MLX images |
|---|---:|---:|---:|---:|---:|
| MLX BF16 dense | 41.89 | 23.87 | 80.62% | 91.00% | 1.0000 |
| LiteRT Metal | 79.70 | 12.55 | 79.76% | 89.90% | 0.9841 |
| LiteRT CoreAI (NPU requested) | 204.06 | 4.90 | 76.72% | 88.20% | 0.9606 |

[Full results](results/litert_flickr8k.json) include paired intervals, engine initialization, first-image latency, model hashes and Recall@5/10. Initializing the CoreAI engine took 10.90 seconds with caches from an earlier smoke test. An exploratory 64-image CoreAI run with the per-request budget lowered to 100 reached 5.19 images/s. That setting limits the resize step within the loaded 140-token graph. It was not a full retrieval run.

This measures **switching the image encoder** in an MLX search system. The same 5,000 BF16 MLX SearchQuery vectors were used for all 1,000 Flickr8k test images. Scores are raw cosine with 768 dimensions. The numbers do not assess LiteRT's text encoder, power consumption or battery life.

Each rate covers one pass at a 140-token maximum after a separate one-image warmup. Timing runs from in-memory JPEGs to normalized vectors, including decode, resizing, inference and conversion to NumPy. We passed batches of 16 to each API. LiteRT used its built-in preprocessor and MLX used 8 workers. The packages differ in weights, preprocessing and how they execute batches. Requesting a batch of 16 does not imply a native batch-16 graph. The NPU log confirmed Apple CoreAI dispatch for vision and encoder signatures. It also reported CPU delegates and “Failed to import MPS module”. We did not independently verify which chip ran each operation.

### Running both engines at once

We also split the full test set between two warm processes. MLX used reconstructed 576 at 100 tokens. CoreAI used the 100-token resize limit. We assigned the same 80 random images to CoreAI on each mixed pass and the remaining 920 to MLX. The mixed passes reached 31.52 and 31.49 images/s, including synchronization and joining the vectors. The two MLX-only passes bracketing them reached 50.59 and 51.18 images/s. Mixed Recall@1 was 78.04% / 89.60%, versus 78.32% / 89.60% for MLX alone. Both engines slowed down when run concurrently. We recommend keeping this workload on MLX.

### Can MLX and the Neural Engine work together?

Yes. The [LiteRT-LM CoreAI backend requests the Neural Engine](https://github.com/google-ai-edge/LiteRT-LM/blob/main/runtime/executor/litert_compiled_model_executor_utils.cc#L1515-L1531), but [Apple allows fallback for incompatible operations](https://developer.apple.com/documentation/coreai/specializationoptions/preferredcomputeunitkind). We checked the LiteRT process itself while MLX was idle. In a warm run over the first 16 test images repeated three times at 100 tokens, its Metal queues accumulated about 7.57 seconds of GPU time during 9.22 seconds of inference. The 140-token check added 5.48 seconds during 6.59 seconds. Two idle checks added zero. This confirms GPU work in the NPU configuration. The counters cannot attribute individual operators or separate the effects of GPU contention, memory bandwidth and power limits.

For a control we gave Core ML a separate job with [GPU execution excluded](https://developer.apple.com/documentation/coreml/mlcomputeunits/cpuandneuralengine). We used the real feed-forward weights from vision block 9 and synthetic FP16 inputs with 576 tokens. Following [Apple's transformer guidance](https://machinelearning.apple.com/research/neural-engine-transformers), the layer uses channels-first tensors and 1×1 convolutions. Core ML preferred the Neural Engine for all five compute operations. The process counters showed no Metal queues for the Core ML worker.

| Workload | Solo runs | Concurrent runs |
|---|---:|---:|
| MLX Bridge 576, first 512 development images | 51.66 / 52.76 images/s | 52.72 / 52.69 images/s |
| Core ML single feed-forward layer | 685 / 683 calls/s | 533 / 514 calls/s |

The MLX outputs were identical. The Core ML layer slowed down during overlap while MLX maintained its throughput. This synthetic control produced no extra image embeddings. The [full image pipeline](#gpu-and-neural-engine-pipeline-at-100-tokens) measures the end-to-end gain with real activations and includes synchronization and tensor transfers.

[Raw counters and repeat runs](results/device_overlap.json) include the per-process [AGX counters](https://github.com/Acelogic/macgtop/blob/main/docs/GPU_MONITORING_RESEARCH.md). These are macOS implementation details. An empty list means no matching counter was found. A summed counter delta measures queue time and should not be read as a percentage of model operators.

### Reproduce the LiteRT comparison

Use a separate environment for the nightly packages. We tested Python 3.13. The MLX command writes a caption gallery from the test parquet. Use the same parquet in the same row order for all runs. The models require about 1 GB of disk space together, before caches.

```bash
curl -fL https://huggingface.co/api/datasets/intro/flickr8k/parquet/default/test/0.parquet -o test.parquet
uv run --extra retrieval python benchmark_litert.py test.parquet queries.npy --backend MLX
uv venv --python 3.13 .venv-litert
uv pip install --python .venv-litert/bin/python --prerelease=allow -r requirements-litert.txt
base=https://huggingface.co/litert-community/embeddinggemma-2-740m-litert-lm/resolve/8e39b14c46793eb93dbcda2aa21c6c7bf9779689
curl -fL "$base/embeddinggemma-2-740m_coreai.litertlm" -o coreai.litertlm
curl -fL "$base/embeddinggemma-2-740m.litertlm" -o metal.litertlm
.venv-litert/bin/python benchmark_litert.py coreai.litertlm test.parquet queries.npy --backend NPU
.venv-litert/bin/python benchmark_litert.py metal.litertlm test.parquet queries.npy --backend GPU
```

To repeat the hardware checks after installing LiteRT, run the following from the checkout. The Core ML worker runs in a separate Python environment. The MLX process exports just three weight tensors to a temporary directory for the worker.

```bash
.venv-litert/bin/python benchmark_devices.py test.parquet --litert-model coreai.litertlm
uv venv --python 3.13 .venv-coreml
uv pip install --python .venv-coreml/bin/python -r requirements-coreml.txt
curl -fL https://huggingface.co/api/datasets/intro/flickr8k/parquet/default/dev/0.parquet -o dev.parquet
uv run --extra retrieval python benchmark_devices.py dev.parquet --coreml-python .venv-coreml/bin/python
```

## Structured vision pruning at 100 tokens

**For the one-point target, prefer the [bridge checkpoint](#learned-residual-at-100-tokens).** Hybrid was 9.8% faster than reconstructed and 57.2% faster than dense, at an additional cost of 0.28 and 0.10 percentage points of Recall@1 relative to reconstructed. No calibration or reranking was used.

| 100-token path | Median images/s over 3 passes | Text → image R@1 | Image → text R@1 | Change vs dense in points, same order |
|---|---:|---:|---:|---:|
| Dense | 35.504 | 79.28% | 90.50% | — |
| Reconstructed 576 | 50.825 | 78.32% | 89.60% | −0.96 / −0.90 |
| Tapered | 53.875 | 77.98% | 89.50% | −1.30 / −1.00 |
| Hybrid | 55.803 | 78.04% | 89.50% | −1.24 / −1.00 |
| Uniform | 56.370 | 77.86% | 88.50% | −1.42 / −2.00 |

The reconstructed path cleared both targets in this run. Earlier measurements straddled 50 images/s. Its paired 95% recall intervals relative to dense were −1.86 to −0.06 and −2.20 to +0.50 points, so losses over one point remain plausible.

Each variant starts with the same reconstructed 576-patch checkpoint. The feed-forward layers normally have 3,072 internal channels. **Tapered** removes 512 channels from blocks 1–6 and 128 from blocks 7–16. **Hybrid** removes 1,024 channels in blocks 1–6, 768 in block 16, and two of twelve attention heads in blocks 1–3. **Uniform** removes 512 channels in all 16 blocks. All keep 768-dimensional output vectors and use the original text encoder.

To decide what to remove, we measured the inputs to the attention and feed-forward output projections on the first 384 images of Flickr8k training shard 0. The fitting script estimates the output error of removing each channel or complete head, then refits the retained weights jointly with ridge regression. This uses smaller dense matrix multiplies. We adapted the [least-squares recovery idea from recent FFN pruning research](https://arxiv.org/abs/2612.05711) to gated vision layers and grouped attention heads.

[Full results](results/width_flickr8k.json) include one-pass development screens, test rates, preparation times and paired intervals. The test comparison used the 128 GB M3 Max, BF16, batch 16 and 8 workers. Each pass timed 1,000 in-memory JPEGs through normalized output. Model loading, fitting, caption encoding and ranking were excluded. Pass two reversed the order. Scores use first-pass raw cosine against all 5,000 SearchQuery captions. The original patch heuristic used this test split during development, so small differences deserve validation on an independent collection.

### Fit once and reuse

Run from the checkout. The training shard is only needed to fit the widths. The example saves the fitted projections and channel indices under `build/width`.

```bash
base=https://huggingface.co/api/datasets/intro/flickr8k/parquet/default
curl -fL "$base/train/0.parquet" -o train0.parquet
uv run --extra retrieval python compress_vision.py train0.parquet \
    --plan hybrid --output build/width/hybrid.safetensors
```

Later jobs only need the cached file, the checkout with the reconstructed selector and the MLX base model.

```python
from compress_vision import load_compressed

runner = load_compressed("build/width/hybrid.safetensors")
vectors = runner.encode_images(paths, max_soft_tokens=100, batch_size=16, num_workers=8)
```

To reproduce the paired comparison, run the following after downloading the training shard. Add `--save-dir build/width` to cache all three variants, replacing files with matching names.

```bash
curl -fL "$base/test/0.parquet" -o test.parquet
uv run --extra retrieval python benchmark_width.py train0.parquet test.parquet \
    --plans tapered hybrid uniform --passes 3
```

### Other approaches screened

- **Depth reduction.** Inspired by [ViT depth pruning](https://arxiv.org/abs/2610.15005), we fit linear residuals on 256 training images. On the 1,000-image development split, replacing blocks 3 and 4 reached 56.22 images/s with 77.54% / 88.70% R@1. Skipping those blocks outright gave 56.74 images/s and only 63.48% / 72.60%. Replacing just block 3 looked more promising at 53.30 images/s and 78.64% / 89.10%. These development scores are separate from the test table.
- **Faster matrix products.** We tried one Strassen–Winograd step with custom Metal packing and unpacking, motivated by [DropKS](https://arxiv.org/abs/2612.03052). This was a standalone BF16 microbenchmark using 9,216 rows. Median time for the 768 → 3,072 projection increased from 3.440 to 3.510 ms. The reverse projection tied at about 3.46 ms. Relative error against FP32 increased roughly 4.6×. We kept MLX matrix multiplication.

## Reconstructing dense vision features at 100 tokens

**Raw Recall@1 fell 0.96 points for text → image and 0.90 points for image → text.** The 100-token path kept 576 patches after block one. It reached a median of 49.994 images/s (+45.0%) in a three-way comparison on the 128 GB M3 Max, just below 50.

| 100-token path | Passes in images/s | Median | Text → image R@1 | Image → text R@1 | Text → image R@5 | Image → text R@5 |
|---|---|---:|---:|---:|---:|---:|
| Dense | 34.728 / 34.491 / 33.750 | 34.491 | 79.28% | 90.50% | 94.70% | 98.80% |
| Heuristic 576 | 49.993 / 49.199 / 49.472 | 49.472 | 78.10% | 89.60% | 94.42% | 98.70% |
| Distilled 576 + fitted projector | 49.994 / 50.900 / 49.487 | 49.994 | 78.32% | 89.60% | 94.80% | 98.40% |

A separate five-pass run of this checkpoint alone gave **50.085 images/s median** (49.770, 50.519, 50.220, 49.377, 50.085) and 49.991 images/s overall, including the first pass. All five passes gave identical recall. Throughput varies with load and compilation.

Each pass encodes all 1,000 test JPEGs from memory through normalized output with batch size 16 and 8 workers. The three-way comparison reverses order on pass two. The 5,000 SearchQuery captions are scored by raw cosine, without calibration or reranking. Timing excludes model and Parquet loading, caption encoding and search. Paired 95% intervals for the Recall@1 changes were −1.86 to −0.06 and −2.20 to +0.50 points. These observations cannot establish a sub-point loss on other data.

```python
from fast_eg2_mlx import FastEmbeddingGemma2

runner = FastEmbeddingGemma2(
    fast_patch_limit=576,
    reduction_layer=1,
    patch_selector="selectors/flickr8k-reconstructed.safetensors",
    selector_mix=0.25,
)
vectors = runner.encode_images(paths, max_soft_tokens=100, batch_size=16, num_workers=8)
```

This optional checkpoint combines the selector below with a learned update to the image projector. It uses no captions during training. We took the first complete batches covering at least 2,600 training images after excluding every twentieth batch, giving 2,610 images. Each output cell provides a pair of normalized 768-dimensional features from the reduced and dense towers. With sparse features X and dense targets Y, ridge regression fits X·A to Y−X. We scale the penalty by the mean diagonal of XᵀX. The runner adds the corresponding projection update once before compiling inference. The text encoder, scoring function and number of inference layers stay unchanged.

We compared three fits on the 1,000-image development split and selected the best average Recall@1. A relative penalty of 0.2 with the full update reached 78.50% text → image and 88.60% image → text, versus 78.80% and 89.30% dense. [Full test and development results](results/reconstruction_flickr8k.json) include timings, paired intervals and the other fits. The original heuristic was explored on this same test set. Check the tradeoff on an independent collection, especially for off-center subjects or OCR.

The approach draws on [reconstruction distillation for token reduction](https://arxiv.org/abs/2612.19728) and [Nemotron 3.5 Embed's frozen language backbone and projector training](https://arxiv.org/html/2612.02850v1). The closed-form fit and local patch objective here are specific to this experiment.

Run from the checkout with the Parquet files downloaded as described below. The second command is only for refitting.

```bash
uv run --extra retrieval python benchmark_adaptive.py test.parquet --fast-limits 576 --selector selectors/flickr8k-reconstructed.safetensors --passes 3 --batch-size 16
uv run --extra retrieval python fit_projector.py train0.parquet train1.parquet --selector selectors/flickr8k-gram.safetensors --output new-reconstructed.safetensors
```

## Distilled patch selection at 100 tokens

**Experimental.** The learned selector reached 50.91 images/s but missed a strict one-point Recall@1 limit in both directions. It recovered one additional text query out of 5,000 versus the heuristic and lost one image query out of 1,000. The heuristic requires no additional weights and remains the simpler choice.

| 100-token path | Median img/s | Text → image R@1 | Image → text R@1 | Text → image R@5 | Image → text R@5 |
|---|---:|---:|---:|---:|---:|
| Dense | 35.50 | 79.28% | 90.50% | 94.70% | 98.80% |
| Heuristic 576 | 50.48 | 78.10% | 89.60% | 94.42% | 98.70% |
| Distilled 576 | 50.91 | 78.12% | 89.50% | 94.40% | 98.20% |

[Full results](results/selector_flickr8k.json) cover 1,000 test images and all 5,000 captions on the 128 GB M3 Max. Three passes timed JPEG bytes in memory through normalized output, with order reversed on pass two. The learned path ran at 49.93, 50.91 and 51.00 images/s. Treat small speed differences between selectors as timing noise. Recall uses first-pass raw cosine with no calibration or reranking. The learned path's paired 95% intervals were −2.06 to −0.28 and −2.40 to +0.40 points relative to dense.

Use the optional selector from the checkout with BF16 weights and Metal. Text-only inference is unchanged.

```python
from fast_eg2_mlx import FastEmbeddingGemma2

runner = FastEmbeddingGemma2(
    fast_patch_limit=576,
    reduction_layer=1,
    patch_selector="selectors/flickr8k-gram.safetensors",
    selector_mix=0.25,
)
vectors = runner.encode_images(paths, max_soft_tokens=100, batch_size=16, num_workers=8)
```

A 106,496-parameter network maps each first-block patch from 768 to 128 to 64 features with a SiLU activation. It predicts the dense encoder's average neighboring patch similarity at blocks 8 and 16. Block 8 features are centered across the image to remove a large common component. We train on horizontal and vertical pairs only. This local version of the Gram matrix objective was inspired by [DINOv3](https://arxiv.org/abs/2508.10104). The Metal matcher combines the learned cosine (25%) with the original first-block cosine (75%) before the existing center preference. The mixture affects both the selected patches and which neighbor represents a removed patch.

The training command below uses only the Flickr8k training split. Every twentieth batch was held out to monitor error, leaving 5,684 training rows and 316 monitoring rows. We found 5,999 distinct JPEG byte strings among the 6,000 rows and no identical bytes across splits. No captions or retrieval scores enter the loss. Five epochs of AdamW reduced monitoring MSE from 0.04178 after epoch one to 0.03355 after epoch five. The script keeps first-block inputs and targets in memory, about 8 GB plus the model and workspace.

We selected the mix on all 1,000 development images and 5,000 captions. At 576 patches the 0%, 25%, 50% and 100% learned mixes gave text → image R@1 of 77.26%, 77.68%, 77.56% and 76.72%, and image → text R@1 of 88.10%, 88.20%, 88.10% and 87.80%. Dense scored 78.80% and 89.30%. The previous experiments had already used the test split to develop the heuristic. Validate on new domains before indexing.

### Reproduce

From the checkout, benchmark the supplied checkpoint with the same test split used below. Leave out the training commands unless retraining.

```bash
base=https://huggingface.co/api/datasets/intro/flickr8k/parquet/default
curl -fL "$base/test/0.parquet" -o test.parquet
uv run --extra retrieval python benchmark_adaptive.py test.parquet --fast-limits 576 --selector selectors/flickr8k-gram.safetensors --selector-mix 0.25 --passes 3 --batch-size 16

curl -fL "$base/train/0.parquet" -o train0.parquet
curl -fL "$base/train/1.parquet" -o train1.parquet
uv run --extra retrieval python train_selector.py train0.parquet train1.parquet --output new-selector.safetensors
```

## Fast 100-token indexing on M3 Max

The highest-recall setting above 50 images/s in the three-pass sweep kept **576 internal patches** after the first vision block. It processed **50.97 images/s** at the median (+43.4%). Raw cosine Recall@1 fell **1.18 percentage points** for text → image and **0.90** for image → text. For a strict one-point limit in both directions, the earlier 20% reduction below remains the more conservative choice.

| Patch target | Pass 1 / 2 / 3 img/s | Median img/s | Text → image R@1 | Image → text R@1 | Text → image R@5 | Image → text R@5 |
|---:|---:|---:|---:|---:|---:|---:|
| Dense | 34.82 / 35.58 / 35.54 | 35.54 | 79.28% | 90.50% | 94.70% | 98.80% |
| 576 | 49.62 / 50.97 / 50.99 | 50.97 | 78.10% | 89.60% | 94.42% | 98.70% |
| 560 | 50.89 / 51.52 / 51.84 | 51.52 | 77.82% | 89.50% | 94.42% | 98.50% |
| 544 | 52.46 / 53.54 / 53.54 | 53.54 | 77.62% | 89.60% | 94.06% | 98.50% |

```python
from fast_eg2_mlx import FastEmbeddingGemma2

runner = FastEmbeddingGemma2(fast_patch_limit=576, reduction_layer=1)
vectors = runner.encode_images(paths, max_soft_tokens=100, batch_size=16, num_workers=8)
```

This opt-in path requires dense BF16 weights and Metal. It keeps the original aspect buckets and 100-soft-token budget. The checkerboard protects at least half the patches. Smaller grids keep all patches when the target exceeds the grid size. Routing favors the center by adding a quarter of the squared distance from the center in unit image coordinates to the removal score. This can hurt peripheral details. The retained patches carry the attention mass of their neighbors.

Three more Metal kernels fuse restoration with 3×3 pooling, GELU with the gate product, and language head normalization with rotary position encoding. Image inference also packs the language QKV projections. This adds weight memory and changes BF16 rounding. Text-only encoding and default image settings stay unchanged.

[Full results and paired intervals](results/fast_metal_flickr8k.json) cover 1,000 JPEGs and 5,000 SearchQuery captions from the Flickr8k test split on a 128 GB M3 Max. Each pass timed JPEG bytes in memory through normalized vectors, including decoding, resize and any compilation. Model startup, Parquet loading, caption encoding and ranking were excluded. Pass two reversed the order. Recall uses first-pass embeddings. At 576, paired 95% intervals for the Recall@1 changes were −2.06 to −0.28 and −2.40 to +0.60 points, respectively. These are exploratory results because the same split informed tuning.

### What else we tested

Using attention keys or values for routing dropped text → image R@1 to 76.20% or 77.02%. Inspired by [RAPID](https://arxiv.org/abs/2606.08156), we also tested two-stage reductions. Our version reused the first ranking, since the vision tower has no classification token for RAPID's late importance score. Keeping 640 patches and reducing to 512 after block eight reached 77.52% with pruning and 77.62% with mean merging. Neither improved on 576 throughout the remaining blocks. The results file includes the full-split, single-pass experiments separately.

### Optional scoring correction

With the optional training caption bank described below, subtracting both image and caption biases gave 78.84% and 91.40% at 576. Dense with the same correction reached 80.06% and 92.70%. Calibration helps absolute recall but leaves a gap of 1.22 and 1.30 points on equal terms. Image bias computation took about 40 ms per 1,000 images with the bank already encoded.

For text-to-image alone, subtracting just the per-image bias gives the same ordering for each text query. This reached 78.84% versus the uncalibrated dense 79.28%, a 0.44-point loss. Per-image bias leaves image-to-text ordering unchanged at 89.60%. This comparison changes the scoring method. In a separate three-pass repeat timing both image encoding and per-image bias computation, throughput was 49.59, 50.73 and 50.40 images/s (median **50.40**). The 6,000 training captions were encoded once in advance. Store one float32 offset alongside each image vector.

```python
from retrieval import query_bank_bias

bank = runner.encode_texts(training_queries, prompt_name="SearchQuery", batch_size=64)
image_bias = query_bank_bias(vectors, bank)
queries = runner.encode_texts(search_terms, prompt_name="SearchQuery")
scores = queries @ vectors.T - image_bias
```

Use the test Parquet and optional training CSV from the reproduction instructions below. Omit `--train-csv train.csv` for raw cosine alone.

```bash
uv run --extra retrieval python benchmark_adaptive.py test.parquet --passes 3 --fast-limits 576 560 544 --batch-size 16 --train-csv train.csv
```

## Content-adaptive patch reduction on M3 Max

For bulk indexing, use **100 tokens with 20% patch reduction** when a small recall tradeoff is acceptable. On the full Flickr8k test split, warm throughput increased from 34.93 to 41.34 images/s (+18.3%). Text-to-image Recall@1 fell 0.56 percentage points and image-to-text fell 0.10. Removing 25% instead cost 1.30 points on image-to-text.

For **140 tokens with 25% reduction**, warm throughput increased from 23.73 to 30.68 images/s (+29.3%). Recall@1 fell 0.98 and 0.50 points respectively. In this fractional sweep it was the only setting with both a warm gain of at least 20% and observed losses of at most one point in both directions. The 95% paired intervals for the changes were −1.66 to −0.26 and −1.60 to +0.60 points. The true loss could exceed one point. If changing resolution is an option, dense 100 also deserves consideration. It was faster than adaptive 140 on the warm pass and trailed it by just 0.32 points on text-to-image with equal image-to-text R@1.

```python
from fast_eg2_mlx import FastEmbeddingGemma2

runner = FastEmbeddingGemma2(patch_reduction=0.20, reduction_layer=2)
vectors = runner.encode_images(paths, max_soft_tokens=100, batch_size=8, num_workers=8)
```

All figures below use BF16 on a 128 GiB M3 Max with MLX 0.33.0 and mlx-vlm 0.8.5. Pass 2 is the better estimate for sustained throughput. The first 100-token dense run was slower than the second and inflates the median gain for that budget.


| Budget | Patches removed | Pass 1 img/s | Pass 2 img/s | Median gain | Text → image R@1 | Image → text R@1 | Text → image R@5 | Image → text R@5 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 100 | 0% | 27.80 | 34.93 | — | 79.30% | 90.50% | 94.76% | 98.80% |
| 100 | 20% | 39.98 | 41.34 | +29.6% | 78.74% | 90.40% | 94.66% | 98.60% |
| 100 | 25% | 42.07 | 43.22 | +36.0% | 78.60% | 89.20% | 94.28% | 98.30% |
| 140 | 0% | 23.71 | 23.73 | — | 80.60% | 91.00% | 95.30% | 98.50% |
| 140 | 20% | 28.71 | 28.63 | +20.9% | 79.50% | 91.30% | 95.20% | 98.60% |
| 140 | 25% | 30.12 | 30.68 | +28.2% | 79.62% | 90.50% | 94.88% | 98.60% |

### How the adaptive path works

After two of the sixteen vision blocks, one color of a checkerboard stays fixed. A Metal SIMD group compares each patch of the other color against its valid left, right, upper and lower neighbors, using cosine similarity over the 768 BF16 features with FP32 accumulation. The kernel returns the best score and neighbor. MLX sorts these scores per image, drops the most redundant patches and gathers the surviving features and their original 2D rotary positions. Every image in a batch keeps the same number of patches, but the locations depend on the image.

Each retained patch stands in for itself and any neighbors assigned to it. Adding the log of this count to its attention scores gives it the weight of repeated identical keys. This approximation cannot recover distinct features at the removed positions. After the final vision block, the runner scatters the representative features back to their original grid locations by indexing, then performs the usual 3×3 spatial pooling. The language model sees the same sequence length and the output remains 768-dimensional.

Use `patch_reduction=0.0` for the default dense path. The adaptive path requires Metal and accepts fractions up to 0.5. `reduction_layer` controls how many complete vision blocks precede pruning. Treat high fractions, different layers, OCR, small-object retrieval and other datasets as separate validation cases.

### Reproduce the comparison

Use the [Flickr8k test split](https://huggingface.co/datasets/intro/flickr8k) and run from the checkout.

```bash
curl -fL https://huggingface.co/api/datasets/intro/flickr8k/parquet/default/test/0.parquet -o test.parquet
uv run --extra retrieval python benchmark_adaptive.py test.parquet --passes 2
uv run python -m unittest -v
```

[Raw rates, recall, paired intervals and exploratory runs](results/adaptive_flickr8k.json). Every timed pass encodes all 1,000 JPEGs from memory with batch size 8 and 8 workers. Rates include decoding, resizing, bucket compilation and normalization. Model startup, Parquet loading, caption encoding and ranking are excluded. The first pass runs dense, 20%, 25%. The second reverses that order with warmed shape caches. Median gains compare the two rates for each setting with the two dense rates at the same budget. Two passes capture order effects only roughly.

Retrieval uses the first pass, raw cosine, 5,000 SearchQuery captions and five correct captions per image. No calibration or reranking is applied. Paired 95% intervals resample 1,000 image groups with replacement 2,000 times, holding the gallery fixed. The same test set helped select the reduction settings, so these results are exploratory. Verify on a separate domain before changing a production index.

## Flickr8k retrieval and throughput

**Use 140 tokens for a high-quality index and 100 for faster bulk ingestion.** The 100-token setting is experimental. It indexed the same images 2.99× as fast as 280, with a 2.58 percentage point drop in text-to-image Recall@1 and a 0.8 point drop in image-to-text Recall@1. For fine text, unusual crops or new domains, measure on your own queries before reducing resolution.

| Budget | Images/s | Text → image R@1 | Text → image R@5 | Image → text R@1 | Calibrated text → image R@1 |
|---:|---:|---:|---:|---:|---:|
| 280 | 9.84 | 81.88% | 95.72% | 91.3% | 82.48% |
| 140 | 21.43 | 80.60% | 95.30% | 91.0% | 80.88% |
| 100 | 29.39 | 79.30% | 94.76% | 90.5% | 80.14% |
| 70 | 46.37 | 76.08% | 93.52% | 87.7% | 77.16% |
| 49 | 64.48 | 74.66% | 92.74% | 85.3% | 75.38% |

One timed pass per budget over all 1,000 [Flickr8k test images](https://huggingface.co/datasets/intro/flickr8k) on an M3 Max 128 GiB, MLX 0.33.0, mlx-vlm 0.8.5, BF16, 768 dimensions, batch 8, 8 workers. Timing includes decoding JPEG bytes already in memory, resizing, bucket compilation and encoding. It excludes Parquet loading, text encoding, calibration and search. Budget order was 70, 140, 100, 49, 280. Queries are the 5,000 captions with SearchQuery. Each image has five correct captions. Scores use raw cosine except in the final column.

[Detailed results](results/flickr8k_m3_max.json) include paired bootstrap intervals for differences from raw 280, resampling images with all five captions and keeping the gallery fixed. The 140-token text-to-image R@1 difference was −1.28 points (95% interval −2.14 to −0.32). The image-to-text difference was −0.3 points (−1.7 to +1.0). Calibration and reranking settings were explored on this benchmark, so those results need independent validation.

### Optional calibration and reranking

Following [nearest neighbor normalization](https://arxiv.org/abs/2410.24114), subtract a fraction of each image's mean similarity to its ten nearest independent training queries. We used the first caption from each of 6,000 training images and a weight of 0.25. Cache one float32 per image. Computing the penalties for 1,000 images took about 40 ms with precomputed training vectors. Use representative training queries from the target domain. This changes image ranking for text queries and leaves the stored embeddings intact.

A second option is to rerank only close calls. The following example assumes at least five indexed images and normalized vectors. Use a vector index to get the candidate IDs and scores for large collections.

```python
import numpy as np
from retrieval import query_bank_bias, refine_top1

images = runner.encode_images(paths, max_soft_tokens=100, batch_size=8)
bank = runner.encode_texts(training_queries, prompt_name="SearchQuery")
bias = query_bank_bias(images, bank)

queries = runner.encode_texts(search_terms, prompt_name="SearchQuery")
scores = queries @ images.T - bias
ids = np.argsort(-scores, axis=1)[:, :5]
shortlist = np.take_along_axis(scores, ids, axis=1)

def encode_candidates(indices):
    return runner.encode_images([paths[i] for i in indices], max_soft_tokens=280, batch_size=8)

winners = refine_top1(queries, ids, shortlist, encode_candidates, bank=bank)
```

With a margin below 0.02 between the first two calibrated scores, the callback re-encodes the five candidates at 280 tokens. The helper deduplicates IDs within a batch. For repeated searches, cache high-resolution vectors across batches. On the full test split starting at 100 tokens, 1,702 of 5,000 queries triggered refinement. The live run re-encoded 961 distinct images in 96.14 seconds and reached 82.46% text-to-image R@1. The precomputed simulation reached 82.40%. Batch composition can affect BF16 rounding. Including the 34.03 s first pass, the live run cost more than a single 101.64 s pass at 280. Use this option for sparse searches with access to originals. For a heavily queried collection, prefer one calibrated 280-token pass (82.48%).

### Reproduction

```bash
curl -fL https://huggingface.co/api/datasets/intro/flickr8k/parquet/default/test/0.parquet -o test.parquet
curl -fL https://huggingface.co/datasets/intro/flickr8k/resolve/main/train/metadata.csv -o train.csv
uv run --extra retrieval python benchmark_retrieval.py test.parquet --train-csv train.csv
```

The benchmark uses precomputed 280-token vectors to simulate reranking and reports how many distinct images would require the second pass. The separate live check above uses the original JPEGs.

### Kernel and patch reduction experiments

We tested a second Metal kernel that combined post-branch RMSNorm, residual addition and the next RMSNorm. Warm GPU medians on an 8-image 4:3 batch were 52.08 vs 52.07 images/s at 70 tokens and 23.91 vs 23.92 at 140. The difference did not justify the added kernel.

Inspired by [MaMe and MaRe](https://arxiv.org/abs/2604.13432), we also tested fixed spatial reductions inside each 3×3 pooling cell. Our local approximations differ from the full algorithm. We kept the original axial positions of representative patches. On the first 128 images and 640 captions, 140-token text-to-image R@1 was 93.75% before reduction. Replacing nine patches with four area-weighted averages after eight blocks reached 88.44% and increased warm GPU throughput from 23.92 to 32.30 images/s. Keeping four corners after four blocks reached 85.16% and 39.06 images/s. The screen uses a smaller gallery than the table above. Neither variant is enabled.

### Earlier 43-image check

The following small retrieval check used 43 square macOS user pictures converted to JPEG. Each filename stem was a candidate label encoded with `SearchQuery`. Counts are top-1 matches under raw cosine. The rates below isolate fusion and resolution changes **before** the streaming change. All runs used the same batch size and workers as above.

| Budget | Warm img/s | Image → label | Label → image | Mean cosine vs original 280 |
|---:|---:|---:|---:|---:|
| 280 original | 9.98 | 40 | 40 | 0.99999 |
| 280 fused | 10.50 | 40 | 40 | 0.99997 |
| 196 fused | 13.89 | 38 | 41 | 0.99183 |
| 140 fused | 25.47 | 39 | 40 | 0.98304 |
| 100 fused | 30.78 | 39 | 40 | 0.97939 |
| 70 fused | 50.68 | 38 | 40 | 0.96889 |
| 49 fused | 60.19 | 37 | 40 | 0.95619 |

The native runner accepts integer budgets from 49 through 1120. Values outside the standard 70, 140, 280, 560 and 1120 presets are experimental. Pixel dimensions still round down to multiples of 48. Smaller budgets trade detail for speed, especially on text and small objects. The 43-image check is too small to establish general recall. Earlier published results below describe the original implementation.

Run the end-to-end benchmark on a representative directory. It warms each geometry and reports three rates plus cosine against unfused BF16 at the same budget and at 280.

```bash
uv run python benchmark_stream.py /path/to/images --tokens 70 100 140 280
uv run python -m unittest -v
```

### Reproduce the speed and fidelity benchmark

```bash
uv run --extra bench python benchmark.py --msts 70,140,280 --batch-sizes 1,4,8,16,32
```

---

## Architecture & Roofline Analysis

`google/embeddinggemma-2` pairs a Gemma-4 NaViT-style aspect-ratio-preserving Vision Transformer with a 24-layer bidirectional Gemma-4 text encoder (plus a ~300M audio tower that is unused for vision/text):

| Component | Exact Dimensions | Role |
|---|---|---|
| Vision Tower (`gemma4_vision`) | 16 layers, `d=768`, 12 heads (`head_dim=64`), FFN `3072`, `16×16` patches, `3×3` spatial avg pool, axial 2D RoPE (`θ=100`), `10240`-slot 2D pos table | Encodes variable aspect-ratio images to `N_soft ∈ {70, 140, 280, 560, 1120}` tokens |
| Bidirectional Text Backbone | 24 layers, `d=512`, GQA `4Q/2KV` (`head_dim=256`), FFN `2048`, sliding window `512`, per-layer input embeddings (`d=512`), vocab `262,144` | Jointly contextualizes `[<bos>, <boi>, vis_tokens, <eoi>, <eos>]` + mean pool → `768d` MRL |
| Audio Tower | ~300M params (`audio_config`) | Dropped via `audio_config=None` (`1.48 GB → 0.878 GB` weights, `-41%` RAM) |

### Why Vision Dominates Runtime

For a standard 4:3 photo resized at each `max_soft_tokens` budget:

| `max_soft_tokens` | Resized `(H, W)` | Patches (`16×16`) | Soft Tokens (`3×3` pool) | Bottleneck Regime (M3 Max, 40-core GPU) |
|---:|---:|---:|---:|---|
| `70` | `336 × 432` | `567` | `63` | Launch + CPU JPEG decode overhead (GPU `49.4 img/s`, E2E `35.3 img/s`) |
| `140` | `480 × 624` | `1,170` | `130` | Balanced ViT compute + SDPA (`22.8 img/s` GPU, `14.4 img/s` cold E2E) |
| `280` | `672 × 912` | `2,394` | `266` | **Compute-bound** in 16-layer ViT (`O(N²)` SDPA + 2,394-token FFN; `9.3 img/s`) |
| `560` | `960 × 1296` | `4,860` | `540` | Heavily ViT quadratic SDPA bound (`3.7 img/s`, `2.7×` slower than `280`) |

---

## Original MLX optimizations

Profiling `mlx-vlm==0.8.5` (`mlx==0.32.5`) on Apple M3 Max identified 7 severe bottlenecks that `fast_eg2_mlx.py` eliminates while maintaining high cosine similarity to PyTorch BF16:

1. **Selective modality loading (`audio_config=None`)**: Prevents loading the unused ~300M audio tower, cutting loaded model footprint from `~1.48 GB` to `0.878 GB` (`BF16`) / `0.624 GB` (`8bit`).
2. **O(1) 2D positional embedding table lookup**: Stock `mlx-vlm` computes `one_hot(pos, 10240) @ position_embedding_table`, allocating a **`6.6 GB` temporary tensor at `B=32, mst=280`**. Direct gather (`pos_table[0, pos_x] + pos_table[1, pos_y]`) produces the exact same tensor in O(1) memory (`< 5 MB`).
3. **Exact aspect-ratio bucketing by `(target_h, target_w)` with zero padding patches**: Grouping images by identical resized `(H, W)` removes all padding patches, enabling `attn_mask=None` in all 16 ViT layers and all 24 LM layers (when `L ≤ 512`). Eliminates the `406 MB` `[B, 1, 2520, 2520]` mask read `16×/batch` (`6.5 GB` DRAM traffic per batch) and enables the unmasked Metal Flash SDPA kernel.
4. **Exact `3×3` reshape-mean spatial pooling**: Replaces stock `mlx-vlm`'s `90 MB` float32 `one_hot` einsum pooling with `h.reshape(B, pH//3, 3, pW//3, 3, D).astype(mx.float32).mean(axis=(2, 4))`.
5. **Cached 2D axial RoPE per `(pH, pW)` bucket**: Precomputes `cos_x, sin_x, cos_y, sin_y` once per grid shape instead of recomputing trigonometric frequencies `32×` per batch (`Q` and `K` across 16 layers).
6. **Direct `uint8` H2D transfer + `mx.fast.rms_norm` + zero `.item()` syncs**: Transfers `(B, H, W, 3)` as `uint8` (`4×` less host-to-GPU memory than `float32`), normalizes `2/255 * x - 1` on GPU in `bfloat16`, routes ViT Q/K/V norms through fused Metal `mx.fast.rms_norm`, and removes per-image `.item()` CPU/GPU stalls.
7. **Per-bucket `mx.compile()` + 1-deep `mx.async_eval` + double-buffered prefetch**: Compiles the full Vision + Language forward pass per `(pH, pW, prefix, suffix)` signature, overlaps CPU `ThreadPoolExecutor` JPEG decode/resize of chunk `k+1` with Metal execution of chunk `k`, and schedules batch `t+1` via `mx.async_eval` before synchronizing batch `t`. Multi-view sequences (`encode_multiview_groups`) bucket identical shape tuples and flatten `B × n_views` into one GPU vision pass.

---

## Original M3 Max benchmarks

Environment: **Apple M3 Max (40-core GPU, 128 GB Unified Memory)**, `mlx==0.32.5`, `mlx-vlm==0.8.5`, `transformers==5.27.1`, `torch==2.16.0`, `numpy==2.5.5`, `Pillow==13.0.0`. Full raw JSON in [`results/m3_max_benchmark.json`](results/m3_max_benchmark.json).

### 1. Numerical Fidelity (16 Diverse Real Images, `mst=280`)

| Configuration | Active Weights | vs PyTorch BF16 (`mean_cos` / `min_cos` / `max_abs`) | vs Stock MLX BF16 (`mean_cos` / `min_cos`) |
|---|---:|---|---|
| Stock `mlx-vlm` BF16 | `0.878 GB` | `0.99994` / `0.99981` / `0.0024` | `1.00000` / `1.00000` |
| **Fast MLX BF16 (uncompiled, fp32 norm)** | `0.878 GB` | `0.99983` / `0.99933` / `0.0050` | `0.99983` / `0.99933` |
| **Fast MLX BF16 (compiled + fast RMSNorm)** | `0.878 GB` | **`0.99983` / `0.99924` / `0.0061`** | `0.99981` / `0.99923` |
| Fast MLX `8bit` (compiled) | `0.624 GB` | `0.99976` / `0.99927` / `0.0064` | `0.99975` / `0.99924` |
| Fast MLX `mxfp8` (compiled) | `0.615 GB` | `0.99905` / `0.99843` / `0.0097` | `0.99904` / `0.99842` |
| Fast MLX `8bit` text + `8bit` vision | `0.485 GB` | `0.99970` / `0.99934` / `0.0049` | `0.99969` / `0.99930` |
| Fast MLX `4bit` (compiled) | `0.488 GB` | `0.98650` / `0.97924` / `0.0262` | `0.98646` / `0.97937` |
| Interleaved `text + <\|image\|>` vs stock | `0.878 GB` | — | `0.99957` / `0.99957` |
| 4-View interleaved (`N/E/S/W`) vs stock | `0.878 GB` | — | `0.99921` / `0.99921` |

Cross-budget embedding cosine vs `mst=280` (same BF16 compiled model): `mst=70` → `mean_cos 0.9551` (`min 0.9317`); `mst=140` → `mean_cos 0.9708` (`min 0.9096`); `mst=560` → `mean_cos 0.9790` (`min 0.9521`).

### 2. Throughput (`img/s`) and Peak Metal Memory (`GB`)

#### `max_soft_tokens = 280` (`672×912`, `2,394` patches → `266` soft tokens)

| Runner | `B=1` | `B=4` | `B=8` | `B=16` | `B=32` | Peak RAM @ `B=32` |
|---|---:|---:|---:|---:|---:|---:|
| PyTorch MPS BF16 | `6.83` | `6.92` | `6.73` | `5.93` | — | — |
| Stock `mlx-vlm` BF16 | `7.09` | `7.32` | `7.19` | `6.60` | `5.52` | `13.79 GB` |
| Fast MLX BF16 (uncompiled) | `8.00` | `7.93` | — | `7.98` | `7.87` | `4.15 GB` |
| **Fast MLX BF16 (compiled)** | `8.89` | `9.05` | `8.88` | `8.77` | `8.89` (`9.33` @ `B=2`) | **`3.47 GB` (4.0× less)** |
| **Fast MLX `8bit` (compiled)** | `8.85` | — | `9.18` | `8.98` | `9.09` | **`3.20 GB`** |
| Fast MLX `mxfp8` (compiled) | `8.96` | — | `9.18` | `9.01` | `9.16` | `3.20 GB` |
| Fast MLX `4bit` (compiled) | `9.01` | — | — | `9.68` | `9.18` | `3.05 GB` |
| Fast MLX `8bit` text + `8bit` vision | `8.42` | — | `8.32` | `8.16` | `8.18` | `3.07 GB` |

#### `max_soft_tokens ∈ {70, 140, 560}` (Fast MLX Compiled vs Stock `mlx-vlm`)

| Runner | Budget | `B=1` | `B=4` | `B=8` | `B=16` | `B=32` | `B=64` | Peak RAM @ `B=32` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Stock `mlx-vlm` BF16 | `140` | `13.80` | `15.46` | `15.30` | `14.30` | `13.28` | — | `7.45 GB` |
| **Fast MLX BF16** | **`140`** | `18.25` | `21.47` | **`22.43`** | `21.55` | `21.64` | `22.05` | **`2.29 GB` (3.3× less)** |
| **Fast MLX `8bit`** | **`140`** | `19.02` | — | `22.41` | **`22.77`** | `21.65` | — | **`2.03 GB`** |
| Fast MLX `mxfp8` | `140` | `18.86` | — | `22.45` | `22.24` | `21.50` | — | `2.02 GB` |
| Fast MLX `8bit` + `8bit` vis | `140` | `18.24` | — | `20.22` | `19.72` | `19.10` | — | `1.89 GB` |
| **Fast MLX BF16** | **`70`** | `32.41` | `44.67` | `48.32` | **`49.39`** | `47.42` | `48.97` | **`1.94 GB`** |
| Fast MLX BF16 | `560` | `3.71` | `3.66` | `3.54` | `3.38` | `3.40` | — | `6.15 GB` |

**Key hardware finding on vision quantization:** Quantizing the 16-layer vision tower to 8-bit (`8bit_text_AND_8bit_vision`) is **~10% slower** (`8.18 vs 9.09 img/s` at `mst=280`, `19.72 vs 22.77 img/s` at `mst=140`). Because `2,394` patches make the ViT compute-bound rather than memory-bandwidth-bound, weight dequantization adds ALU overhead without relieving a bandwidth bottleneck. Keep the vision tower in BF16; optionally use `mlx-community/embeddinggemma-2-8bit` (which quantizes the text backbone while leaving the vision tower in BF16) to save `~250 MB` RAM at identical speed and `0.99976` cosine fidelity.

### 3. End-to-End Streaming JPEG Throughput & Scaling

256 real heterogeneous-aspect JPEGs decoded from disk + bicubic-resized + bucketed + encoded (`Fast MLX BF16`):

| Setting | E2E Throughput | Peak RAM | Projected Time for 1M Images | Projected Time for 8.4M Images |
|---|---:|---:|---:|---:|
| `mst=280, B=32` | `9.52 img/s` | `3.44 GB` | `29.2 h` | `245.1 h` |
| `mst=140, B=32` | `14.37 img/s` | `2.32 GB` | `19.3 h` | `162.4 h` |
| `mst=70, B=64` | `35.32 img/s` | `2.29 GB` | `7.9 h` | `66.1 h` |
| Text-only (`B=64`) | `561.8 texts/s` | — | `0.49 h` | — |

At `mst=70`, E2E (`35.32 img/s`) lags steady-state GPU (`49.39 img/s`) by **28.5%** due to Python PIL JPEG decode + bicubic resize + cold bucket `mx.compile` on 256 mixed-aspect images.

---

## Representation Quality, MRL, & Zero-Shot Retrieval Findings

Measured on `n=1,500` multi-platform outdoor European scenes (55 multi-label classes, 7 platforms) and `n=510` paired ground + 0.2 m aerial scenes:

| Variant | `mst` | Dim | 55-Class Linear Probe (ROC / PR / Rare PR) | Zero-Shot Row-Z (ROC / PR / P@20) | Caption `T→I R@1` |
|---|---:|---:|---|---|---:|
| `EG2-BF16` | `560` | `768` | `0.9306 / 0.6598 / 0.6073` | `0.8910 / 0.5553 / 0.6203` | `94.1%` |
| **`EG2-BF16`** | **`280`** | **`768`** | **`0.9284 / 0.6550 / 0.5952`** | **`0.8888 / 0.5546 / 0.6314`** | **`95.0%`** |
| `EG2-8bit` | `280` | `768` | `0.9284 / 0.6548 / 0.5948` | — | — |
| `EG2-BF16 MRL` | `280` | `512` | `0.9274 / 0.6514 / 0.5930` | `0.8871 / 0.5453 / 0.6153` | `93.8%` |
| **`EG2-BF16 MRL`** | **`280`** | **`256`** | **`0.9229 / 0.6344 / 0.5807`** | **`0.8821 / 0.5293 / 0.6059`** | **`92.6%`** |
| `EG2-BF16 MRL` | `280` | `128` | `0.9083 / 0.5701 / 0.5014` | `0.8492 / 0.4407 / 0.5110` | `87.8%` |
| **`EG2-BF16`** | **`140`** | **`768`** | **`0.9191 / 0.6300 / 0.5700`** | **`0.8816 / 0.5393 / 0.6153`** | **`91.2%`** |
| `EG2-BF16` | `70` | `768` | `0.9045 / 0.5853 / 0.5281` | `0.8739 / 0.5172 / 0.6034` | `89.5%` |
| Baseline: `SigLIP2-B384` | — | `768` | `0.9100 / 0.6109 / 0.5587` | `0.8392 / 0.4634 / 0.4983` | `58.8%` |
| Baseline: `SigLIP2-SO400M` | — | `1152` | `0.9208 / 0.6388 / 0.5905` | `0.8673 / 0.4827 / 0.5432` | `76.4%` |

### Critical Retrieval Finding: Hubness Row-Wise Z-Scoring & Bare Image Encoding

- **Row-wise z-scoring (`row_zscore_similarity`)**: Unlike SigLIP2's sigmoid-calibrated cosine space, EmbeddingGemma-2 uses bidirectional softmax InfoNCE, producing per-image similarity offsets across a prompt bank. Raw column sorting yields only `0.3187` Macro PR-AUC; subtracting each image's mean and dividing by its std across prompts jumps zero-shot Macro PR-AUC **`+23.6 pp` (`0.3187 → 0.5546`)**, beating row-z-scored `SigLIP2-SO400M` (`0.4827`) at every token budget (`70/140/280/560`).
- **Do NOT prepend text prefixes to indexed images**: Disentangled prefix ablations showed bare `<|image|>` embeddings (`0.5546` zero-shot PR, `0.6550` probe PR) beat every tested interleaved image prefix (`Document`, `SearchQuery`, `Classification`, domain prefixes: `0.508–0.532` zero-shot PR, `0.594–0.629` probe PR). Keep task prefixes on the text query side (`prompt_name="SearchQuery"`).
- **Native multi-image fusion**: Encoding `(ground photo + 0.2 m aerial tile)` jointly in a single `768d` pass (`mst=140`) reached `0.8708` 50 km spatial-CV ROC-AUC vs `0.8727` for `1536d` post-hoc concatenation (half the storage). On 4-view `N/E/S/W` field points (`n=1,198`), `4×70t` mean-pooled (`280` total tokens, `0.9090` 200 km / `0.9083` LOCO) outperformed single-view `1×280t` (`0.8821 / 0.8816`) at the exact same token budget.

---

## Additional experiments

FP16 vision and packing the MLP gate and up projections showed no consistent advantage in local trials. Merging nine nearby patches into three after four layers reached 20.52 img/s at 280 on the sample pictures but reduced top-1 image-to-label matches from 40 to 35. These experiments are excluded from the runtime.

## References

### Models, data and retrieval

- [EmbeddingGemma 2](https://huggingface.co/google/embeddinggemma-2) — Google’s model card documents the encoder and retrieval prompts.
- MLX checkpoints ([BF16](https://huggingface.co/mlx-community/embeddinggemma-2-bf16), [8-bit](https://huggingface.co/mlx-community/embeddinggemma-2-8bit), [MXFP8](https://huggingface.co/mlx-community/embeddinggemma-2-mxfp8), [4-bit](https://huggingface.co/mlx-community/embeddinggemma-2-4bit)) — We compared embedding fidelity, speed and memory across four weight formats.
- [Flickr8k](https://huggingface.co/datasets/intro/flickr8k) — The training split supplied fitting data and the test split supplied 1,000 images and 5,000 captions.
- [SigLIP 2](https://arxiv.org/abs/2502.14786) — We used two variants as baselines for outdoor scene retrieval.
- [Matryoshka Representation Learning](https://arxiv.org/abs/2205.13147) — We tested shorter embedding prefixes to reduce index size.
- [Nearest Neighbor Normalization Improves Multimodal Retrieval](https://arxiv.org/abs/2410.24114) — This inspired the optional query-bank correction for images that rank highly across unrelated queries.

### Token reduction, distillation and pruning

- [Token Merging (ToMe)](https://arxiv.org/abs/2210.09461) — Our local matcher uses proportional attention to account for the patches each representative replaces.
- [MaMe & MaRe](https://arxiv.org/abs/2604.13432) — We tested merging and restoring patches within each 3×3 pooling cell.
- [RAPID](https://arxiv.org/abs/2606.08156) — We tested reducing the patch count twice during encoding.
- [DINOv3](https://arxiv.org/abs/2508.10104) — Gram anchoring inspired the selector’s objective of matching neighboring patch similarities.
- [Collaborative Token Reduction with Reconstruction Distillation](https://arxiv.org/abs/2612.19728) — We trained the reduced encoder to recover dense visual features.
- [Nemotron 3.5 Embed and Rerank](https://arxiv.org/abs/2612.02850) — We refit the image projector while keeping the language model frozen.
- [Retraining-Free Depth Pruning of Vision Transformers](https://arxiv.org/abs/2610.15005) — This motivated replacing vision block 3 with a learned residual.
- [Remove, Compensate, Fold or Factorize?](https://arxiv.org/abs/2612.05711) — We adapted least-squares recovery to prune feed-forward channels and attention heads.
- [DropKS](https://arxiv.org/abs/2612.03052) — Strassen–Winograd multiplication showed no speedup over MLX in our tests.

### Inference on Apple Silicon

- [MLX](https://github.com/ml-explore/mlx) and [MLX-VLM](https://github.com/Neywa-Labs/mlx-vlm) — These provide the GPU runtime, model loader and stock inference baseline.
- [PyTorch MPS](https://docs.pytorch.org/docs/stable/notes/mps.html) and [Transformers](https://github.com/huggingface/transformers) — The original benchmarks used PyTorch BF16 as the numerical reference.
- [MLX compilation](https://ml-explore.github.io/mlx/build/html/usage/compile.html) and [custom Metal kernels](https://ml-explore.github.io/mlx/build/html/dev/custom_metal_kernels.html) — We compile by image shape and fuse patch matching, pooling and transformer operations.
- [FlashAttention](https://arxiv.org/abs/2205.14135) — Grouping images by shape lets MLX run attention without padding masks.
- [RMSNorm](https://arxiv.org/abs/1910.07467) and [rotary position embeddings](https://arxiv.org/abs/2104.09864) — One Metal kernel normalizes attention heads and applies cached two-dimensional rotations.
- [Deploying Transformers on the Apple Neural Engine](https://machinelearning.apple.com/research/neural-engine-transformers) — We use channels-first tensors and 1×1 convolutions for offloaded feed-forward layers.
- [Core ML Tools](https://github.com/apple/coremltools), [compute units](https://developer.apple.com/documentation/coreml/mlcomputeunits/cpuandneuralengine) and [output buffers](https://developer.apple.com/documentation/coreml/mlpredictionoptions/outputbackings) — We convert selected layers, exclude the GPU and pass FP16 buffers directly.
- [Google’s LiteRT accelerators](https://developers.googleblog.com/run-gemma-4-faster-on-desktop-with-new-litert-accelerators/), [quickstart](https://developers.google.com/edge/litert/next/litert_lm_npu) and [EmbeddingGemma 2 packages](https://huggingface.co/litert-community/embeddinggemma-2-740m-litert-lm) — We compared LiteRT Metal and CoreAI with MLX.
- [LiteRT-LM backend](https://github.com/google-ai-edge/LiteRT-LM/blob/main/runtime/executor/litert_compiled_model_executor_utils.cc#L1515-L1531) and [CoreAI device preferences](https://developer.apple.com/documentation/coreai/specializationoptions/preferredcomputeunitkind) — Requesting the Neural Engine still permits fallback.
- [macgtop GPU monitoring](https://github.com/Acelogic/macgtop/blob/main/docs/GPU_MONITORING_RESEARCH.md) — We used per-process Metal counters to check GPU activity during accelerator tests.
