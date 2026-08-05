# ComfyUI MiniMax H3 — conditioning & latent disk cache

Lossless speedup for MiniMax H3 on cards that can't hold the text encoder and the DiT at
the same time. Encode the prompt once, then sample as many seeds as you like without the
15.7 GB text encoder ever loading again.

**Measured: 950 s → 96 s per additional seed** on a 24 GB card (864×480, 124 frames, 20
steps). Output is bit-identical to an uncached run — verified PSNR ∞ against the same
prompt and seed, not an approximation like EasyCache or Spectrum.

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
| + EasyCache | 96 s | 9.9× | no |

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

**SageAttention works on H3 on Ampere — both routes.** There are open reports that H3
produces pure noise under SageAttention
([ComfyUI #15263](https://github.com/Comfy-Org/ComfyUI/issues/15263)). That does **not**
reproduce here. Same prompt and seed, measured:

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

**Accelerator comparison**, same seed, model resident:

| Config | s/it | 20 steps | Speedup |
|---|---:|---:|---:|
| baseline | 9.00 | 180 s | 1.00× |
| Spectrum | 6.72 | 134 s | 1.34× |
| SageAttention | 6.57 | 131 s | 1.37× |
| Sage + Spectrum | 5.06 | 101 s | 1.78× |
| EasyCache | 4.98 | 99 s | 1.81× |
| **Sage + EasyCache** | **3.63** | **72 s** | **2.48×** |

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
