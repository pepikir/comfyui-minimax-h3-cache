# ComfyUI MiniMax H3 — conditioning & latent disk cache

Lossless speedup for MiniMax H3 on cards that can't hold the text encoder and the DiT at
the same time. Encode the prompt once, then sample as many seeds as you like without the
15.7 GB text encoder ever loading again.

**Measured: 950 s → 96 s per additional seed** on a 24 GB card (864×480, 124 frames, 20
steps). Output is bit-identical to an uncached run — verified PSNR ∞ against the same
prompt and seed, not an approximation like EasyCache or Spectrum.

> **Update 2026-08-11:** a **step-distill Turbo LoRA** now exists for H3 and it is a bigger
> lever than anything else here — a 5 s 720p clip went **11.7 min → 4.52 min** on the same
> 24 GB card. It applies cleanly to the quantized `int8_convrot` checkpoint (208/208
> modules). See [Update 2026-08-11](#update-2026-08-11--a-step-distill-lora-now-exists-and-it-reframes-everything-below)
> for the full stack, the 10/6/4-step ladder, storage measurements, and five measured dead ends.

---

## The problem

On a 24 GB GPU with 32 GB of system RAM, MiniMax H3 spends roughly **80% of its wall clock
not sampling**. A typical 5-second clip breaks down as:

| Stage | Time | Share |
|---|---:|---:|
| Text encoder load (Qwen3-VL-32B, 15.7 GB) | ~121 s | 13% |
| Text encoding | ~206 s | 22% |
| DiT stage (21 GB) | ~226 s | 24% |
| **Sampling (20 steps)** | **~199 s** | **21%** |
| VAE decode | ~123 s | 13% |
| Misc | ~75 s | 8% |

The cause is a hard memory constraint: the 15.7 GB encoder and the 21 GB DiT cannot both
live in 32 GB of RAM, so ComfyUI has to run with `--cache-none` — and that forces a full
reload of everything on *every single run*, even when only the seed changed.

Sampling itself is already close to the hardware limit (within ~1.5× of the measured
GEMM + attention floor), so optimizing the sampler is not where the time is.

## The fix

Split generation into phases so the encoder and the DiT never need to coexist:

```
phase 1  encode   CLIPLoader → MiniMaxH3ImageToVideo → H3SaveConditioning
phase 2  sample   H3LoadConditioning + UNETLoader → sampler → H3SaveLatentAV
phase 3  decode   H3LoadLatentAV + VAELoader → VAEDecode → video
```

Phase 2 contains no `CLIPLoader`, so the text encoder is never loaded — the ~330 s of load
plus encode simply disappears from every repeat run. Phase 3 is split out because the 5 GB
video VAE would otherwise evict the 21 GB DiT and force a reload.

Conditioning files are ~1.6 MB, latents ~5.8 MB. Both land in `output/h3_cache/`.

## Install

```bash
cd ComfyUI/custom_nodes
git clone <this-repo> h3_cond_cache
```

Restart ComfyUI. Four nodes appear under `minimax/cache`:
`H3SaveConditioning`, `H3LoadConditioning`, `H3SaveLatentAV`, `H3LoadLatentAV`.

## Results

Per additional seed of the same prompt, 864×480, 124 frames, 20 steps, RTX 3090:

| Step | Per seed | vs baseline | Lossless |
|---|---:|---:|:--:|
| Baseline (full reload each run) | 950 s | 1.0× | — |
| Conditioning cached to disk | 352 s | 2.7× | yes |
| + model & VAE kept resident | 204 s | 4.7× | yes |
| + SageAttention | 155 s | 6.1× | no |
| + EasyCache | 96 s | 9.9× | no — [and worse than it sounds](#easycache-skips-the-steps-it-cannot-see) |

The first clip of a *new* prompt still pays the encode, so it sees ~2.2× rather than 9.9×.

## Two flags that are not the same thing

`--cache-none` and `--disable-smart-memory` get quoted together in H3 setup guides, but they
control unrelated things:

| Flag | Controls |
|---|---|
| `--cache-none` | the **node output** cache (system RAM) |
| `--disable-smart-memory` | **model residency** (VRAM) |

- `--cache-none` is **load-bearing** for a single-graph H3 workflow. Without it the cached
  conditioning keeps the text encoder alive in RAM while the DiT also stages — ~35 GB against
  32 GB, and the OOM killer takes the process out mid-sample.
- But `--cache-none` also **re-executes `UNETLoader` on every prompt**, so the DiT reloads
  from disk each run (~105 s model init on a seed change vs ~17 s when cached).

In a phase-2 graph with no `CLIPLoader`, you can safely drop **both** — nothing is left to
blow up RAM, and the DiT plus VAE stay resident. That alone took decode from 67 s to 24 s.

## Related findings

**SageAttention is clean on H3 on Ampere up to ~56k tokens — both routes.** There are open
reports that H3 produces pure noise under SageAttention
([ComfyUI #15263](https://github.com/Comfy-Org/ComfyUI/issues/15263)). That does **not**
reproduce here — but see [the sequence-length
caveat](#the-sequence-length-caveat-my-original-claim-was-underspecified) before reading
this as "sage is fine." Same prompt and seed, measured:

| path | s/it | PSNR vs no-sage | output |
|---|---:|---:|---|
| no sage | 9.00 | — | reference |
| `Patch Sage Attention KJ` (`auto`) | 6.57 | 32.01 dB | clean |
| core `--use-sage-attention` | 6.50 | 30.30 dB | clean |

Zero `using pytorch attention instead` fallbacks either way, so sage was genuinely active.
**~1.37× on sampling, whichever route you take.**

Note the two paths *do* differ in source — core `attention_sage` hardcodes `smooth_k=False`
while the KJNodes wrapper doesn't pass it and gets the library default `True` — but that is
not the cause. Measured identical relative error (0.0129) either way on H3-shaped tensors.

The likely explanation for the noise reports is architecture or version: `sageattention`
1.0.6 on sm_86 uses the Triton INT8-QK / FP16-PV kernels, whereas sm_89+ and Blackwell with
sageattention 2.x dispatch to FP8-PV CUDA kernels — a different kernel that Ampere never
reaches. If you're on Ada or Blackwell, your mileage may genuinely differ.

### The sequence-length caveat: my original claim was underspecified

Added 2026-08-07. **[@AI4VFX](https://github.com/Comfy-Org/ComfyUI/issues/15263), who filed
the issue, pushed back on this and was right.** My table above was measured at 864×480 /
124 frames. Counting tokens the way the model sees them —
`ceil(frames/4) * (W/32) * (H/32)`, from the VAE's 16×/4× compression and the DiT's (1,2,2)
patchify — that is **12,555 tokens**. The noise they reported appears at **185,640**.

So "Ampere is fine" and "short sequences are fine" were *the same experiment* in my data.
My result could not distinguish them, and the original wording did not say so.

| run | arch | tokens | result |
|---|---|---:|---|
| 864×480 / 124 f — the table above | Ampere sm_86 | 12,555 | clean |
| 1280×736 / 124 f | Ampere sm_86 | 28,520 | clean |
| **1280×736 / 243 f** | **Ampere sm_86** | **56,120** | **clean** |
| 1920×1088 / 124 f | Blackwell sm_120 | 63,240 | clean |
| 1216×704 / 736 f | Blackwell sm_120 | 153,824 | clean |
| **1920×1088 / 362 f** | **Blackwell sm_120** | **185,640** | **noise** |

Note the 1216×704 / 736 f row: 6× the frames of the row above it and still clean, so it is
not frame count on its own.

**What I can now claim:** clean on Ampere up to **56,120 tokens**, verified. Above that,
untested — not proven fine.

**The test that would settle it is not reachable at H3's own limits.** At the model's canvas
cap (768·1344 pixels) and the top of its trained frame range (362), the maximum is
**91,728 tokens** at 1344×768 — 49% of the failure point. Hitting ~184k at 1280×736 needs
roughly 800 frames (33 s), more than 2× beyond the trained range. Reproducing it means going
*above* `MAX_PIXELS`, i.e. running their exact 1920×1088 / 362 f. So a single run at sane
settings cannot separate "Ampere kernels are fine" from "short sequences are fine" — on
either side.

Their evidence carries its own confound, which they volunteered: the noisy graph also had a
`PathchSageAttentionKJ` node forced to `sageattn_qk_int8_pv_fp8_cuda++` rather than `auto`,
while their later clean runs used the plain global flag. Long sequence and forced FP8-PV
kernel are still two live suspects, narrowed but not separated.

Their config for the record: RTX PRO 6000 Blackwell 96 GB (sm_120), sageattention
`2.2.0+cu130torch2.9.0andhigher.post4`, **bf16** checkpoint and bf16 text encoder — a
different architecture, sage major version *and* checkpoint from mine.

**Accelerator comparison**, same seed, model resident:

| Config | s/it | 20 steps | Speedup |
|---|---:|---:|---:|
| baseline | 9.00 | 180 s | 1.00× |
| Spectrum | 6.72 | 134 s | 1.34× |
| SageAttention | 6.57 | 131 s | 1.37× |
| Sage + Spectrum | 5.06 | 101 s | 1.78× |
| EasyCache | 4.98 | 99 s | 1.81× |
| **Sage + EasyCache** | **3.63** | **72 s** | **2.48×** |

Those are speed only. **Read the next section before taking the EasyCache row.**

## Update 2026-08-11 — a step-distill LoRA now exists, and it reframes everything below

When this repo was written, H3 shipped **guidance**-distilled only and there was no
step-distill LoRA. There is now, and it is the single biggest lever on this hardware —
bigger than every cache trick in this README combined.

Measured on the same box (RTX 3090, sm_86, 24 GB, 31 GB system RAM), 1280×736,
124 frames (5.17 s), seed 101:

| stack | encode | sample | decode | total |
|---|---:|---:|---:|---:|
| 20 steps, no sage, models on HDD | 90.3 s | ~37 min* | ~81 s | ~40 min* |
| 20 steps, sage, HDD (previous best) | 87.1 s | 534.2 s | 81.1 s | **11.7 min** |
| **10 steps, full stack, models on NVMe** | **25.0 s** | **186.1 s** | **60.0 s** | **4.52 min** |

\* projected from a measured 111.7 s/it; that run was aborted after step 1.

**The full stack, in graph order:**

```
UNETLoader → LoraLoaderModelOnly → MiniMaxH3SigmaShift → SpectrumApplyMiniMaxH3
           → EasyCache → {BasicScheduler, BasicGuider}      (--use-sage-attention global)
```

| piece | setting | note |
|---|---|---|
| Turbo LoRA | `minimax_h3_turbo_v4_step600_ema_pruned_comfyui`, strength 1.0 | 20 → 10 steps |
| sampler / scheduler | **euler / beta** | the LoRA is distilled for these, not `res_multistep/simple` |
| `MiniMaxH3SigmaShift` | video 12.0, audio 5.0 | **not optional** — wrong audio scheduling blows the audio out |
| Spectrum | warmup 3, degree 2, window 2.0, flex 3.0, tail 1 | stock warmup 5 forecasts only ~2 of 10 steps |
| EasyCache | threshold 0.2 | but see the `end_percent 0.70` section below |

### The LoRA does apply to the quantized `int8_convrot` checkpoint

This was the thing most likely to fail silently. drbaph's `*_pruned_comfyui` conversions
carry `target_adaln_input_dimension: 8` (against 2688 in the source) specifically for the
pruned ComfyUI checkpoint. Verified two ways: **208 / 208** LoRA target modules match DiT
keys by safetensors header, and ComfyUI logs `208 patches attached` at load.

**If that line ever reads `0 patches attached`, the LoRA is doing nothing** and you are
running an undistilled model at 10 steps. Check it before trusting a fast run.

### 10 steps is the floor — 6 clips the audio, 4 disables Spectrum

Controlled ladder: same seed, same cached conditioning and init latent, only step count varied.

| steps | sample | decode | transformer calls | bitrate | audio peak |
|---|---:|---:|---|---:|---:|
| **10** | 186.1 s | 60.0 s | 7 actual + 3 forecast | 2.12 Mbps | −2.1 dB |
| 6 | 143.4 s | 55.0 s | 5 actual + 1 forecast | 2.89 Mbps | **−0.0 dB** |
| 4 | 110.5 s | 50.0 s | **4 actual + 0 forecast** | 2.28 Mbps | −3.7 dB |

Two independent reasons to stop at 10:

1. **6 steps clips the audio at digital full scale** (−0.0 dB peak). 4 steps did *not*
   clip, so this is a schedule interaction rather than a monotonic cliff — measure it, do
   not assume. `ffmpeg -i clip.mp4 -af volumedetect -f null /dev/null`.
2. **Below 6 steps any forecast/cache accelerator is dead weight.** With `warmup_steps 3`
   and `tail_actual_steps 1`, a 4-step schedule is entirely warmup plus tail — the runtime
   logs `actual_steps=4 forecast_steps=0`. You pay the wrapper for zero skips.

Solving across the three runs: **~23.5 s per actual transformer call, 16–37 s DiT staging.**

### Storage: the earlier "moving the model off the HDD is not worth it" conclusion was about the wrong disk

Measured with `dd iflag=direct` on the real checkpoints:

| device | read | 20 GB DiT |
|---|---:|---:|
| NVMe (Samsung 970 EVO) | **1.8 GB/s** | ~11 s |
| SATA SSD (Kingston A400, DRAM-less) | 412 MB/s | ~49 s |
| HDD RAID1 (2× IronWolf 8TB) | 227 MB/s | ~88 s |

The SATA SSD really is only 1.8× the HDD, which is why moving there saves almost nothing.
The **NVMe is 7.9×**, and that is a different answer: **encode dropped 90.3 s → 25.0 s (3.6×)**
because the 15 GB text encoder is re-read every run (`--cache-none` is load-bearing at 31 GB
of RAM — see below). Working set to move is **40 GB**, not the full 85 GB: the `fl2va` DiT,
the `nvfp4_awq` encoder and the two VAEs. `ref2va` and the `int8_convrot` encoder can stay
on spinning disk.

### Measured dead ends — so you do not spend a night on them

| lever | verdict |
|---|---|
| **480p render + RealESRGAN ×4 → 720p** | **13% SLOWER.** Sample 186.1 → 75.4 s (−110.7 s), but decode+upscale 60.0 → 205.1 s (+145 s). Rendering at 480p and *keeping* it 480p is ~2×; upscaling back gives the saving away |
| **SageAttention 2.x** | No Linux wheel exists (PyPI tops out at 1.0.6; woct0rdho's prebuilts are all `win_amd64`). And it would not help: 2.x's speed is the **FP8-PV kernel, sm_89+**; sm_86 falls back to the same INT8-QK/FP16-PV algorithm 1.0.6 already runs |
| **Sol-Attn** | Every packaged build gates at **SM89**. The 3090 is SM86 |
| **ClipProj encoder swap** | Retired by the NVMe move — encode is now 25 s of 271 s |
| **FP8-mixed video VAE** | Only cuts VAE *load*, ~2 s off NVMe |

## EasyCache skips the steps it cannot see

Added 2026-08-07, after EasyCache turned out to be the dominant source of artifacts in a
10-shot film rendered with this cache.

`EasyCacheNode.execute` builds its holder with `subsample_factor=8` — **hardcoded in
`comfy_extras/nodes_easycache.py`, not exposed as an input**. The skip decision compares
consecutive latents *after* an 8× spatial subsample. At 1280×736 the latent is 46×80, so it
judges "did anything change?" from a **5×10 grid**. It is blind to high-frequency detail by
construction.

Late in sampling, the changes *are* high-frequency — that is the refinement phase. The
estimator sees a near-static coarse grid, concludes nothing is happening, and skips. Then
`apply_cache_diff` substitutes a **stale residual** from an earlier step. Reused stale
high-frequency residual is simply wrong detail, and it looks like crosshatch weave plus
saturated chroma blobs on fine texture.

Where the skips land gives it away. Defaults (`0.2 / 0.15 / 0.95`), 1280×736, 124 frames,
20 steps: skipped steps **9, 11, 13, 15, 16, 18, 19** — all in the 45–95% band, none before
step 9.

### Fix: cap `end_percent` at 0.70

Same seed, same conditioning, one variable, 1280×736 / 124 frames / 20 steps:

| `reuse_threshold` | `end_percent` | skips | sampling | h264 bitrate |
|---:|---:|---:|---:|---:|
| 0.2 | 0.95 *(default)* | 7 | 369.8 s | **1.80 Mbps** |
| **0.2** | **0.70** | 3 | 467.5 s | **1.387 Mbps** |
| 0.05 | 0.95 | **0** | 529.5 s | 1.391 Mbps |
| — *(no EasyCache)* | — | — | 534.2 s | 1.391 Mbps |

Bitrate at fixed CRF is a decent proxy for injected grain: higher means the encoder is
spending bits on high-frequency content that was not there before.

Killing only the four *late* skips removed **all** the measurable grain — 1.387 vs the clean
1.391 Mbps — and the result is visually indistinguishable from running without EasyCache.
The three mid-phase skips cost nothing.

On a real i2v shot conditioned on a very detailed still, re-rendering with **only**
`end_percent 0.95 → 0.70` changed took frame 0 from **22.01 → 27.14 dB PSNR** against its
source image (SSIM 0.665 → 0.846), and dropped bitrate 6.81 → 2.53 Mbps. The weave and
chroma blobs disappeared entirely.

### Do not lower `reuse_threshold` instead

It reads like the obvious quality knob and it is not. At **0.05 the cumulative rate never
drops below it, so nothing is skipped at all** — the output was bit-identical to running
without the node (PSNR = ∞), for no time saved. In practice this parameter is closer to
all-or-nothing than to a quality/speed dial.

### The honest cost

EasyCache's speed comes *primarily from the harmful late skips*. Capping at 0.70 keeps only
about **31%** of its speedup (1.14× versus no cache, not 1.44×). On a 9-minute render that
is roughly a minute. Disabling it outright is a defensible choice; SageAttention, by
contrast, cost only ~+0.16 Mbps of grain for its 1.41×, so it is the far better trade.

### Two caveats

- **Engagement is content-dependent, not resolution-gated.** An earlier note of mine claimed
  EasyCache "does not engage at 720p" based on one prompt where all 20 steps ran. On other
  prompts at the same resolution it skips 7 of 20. The threshold is crossed based on how fast
  the latent is moving, so **read the step trace rather than assuming**.
- The step trace only survives if you redirect ComfyUI's stdout to a file yourself;
  `user/comfyui_*.log` keeps `\r` progress bars and preserves only a handful of markers.
  `verbose=True` on the node logs every skip decision.

The deeper fix would be exposing `subsample_factor` so the estimator can see what it is
judging. That means a custom node wrapping `EasyCacheHolder` rather than editing ComfyUI
core, which an update would clobber. Not attempted here.

**If your box has 8 GB of swap, grow it.** The OOM killer fires when memory *and* swap are
both low. Loading a 21 GB model pushes idle pages to swap and fills 8 GB within minutes,
which leaves that condition permanently satisfied — after which any dip in free RAM kills
the largest process, i.e. the model you're loading. It presents as a job dying with no CUDA
OOM and no traceback, just a dropped connection. Draining swap buys minutes; growing the
swapfile fixes it.

**The 4-bit checkpoint is genuinely fast on Ampere.** `int8_convrot` is really W4A4 and does
hit int4 tensor cores — measured 305–380 TFLOP/s versus 72 for bf16 on the same GEMM shapes.
It is not being silently dequantized.

## Caveats

- Nodes use `torch.save`/pickle, because conditioning and latents are nested Python
  structures rather than flat tensor maps. Local cache of your own generations; don't load
  files from untrusted sources.
- ComfyUI-LTXVideo ships generic conditioning save/load nodes, but they persist only the
  tensor and attention mask. H3 attaches `minimax_keyframes` (holding VAE-encoded keyframe
  latents) for i2v/flf2v, which those nodes drop silently — an i2v run would quietly become
  t2v. These nodes round-trip the whole object.
- Benchmarks are from one machine and one prompt. Your loading times will differ with disk
  and page-cache state; a warm cache cut the encode phase from ~327 s to 88 s here, so
  compare like with like.
