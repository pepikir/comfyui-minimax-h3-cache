"""Disk cache for MiniMax H3 conditioning and AV latents -- three-phase generation.

WHY. On this box (RTX 3090 24 GB / 32 GB RAM) a full H3 run is ~950 s, but only
~200 s of that is sampling. The rest is paid re-loading things that did not
change:

    text encoder load   ~121 s     Qwen3-VL-32B, 15.7 GB
    text encode         ~206 s
    DiT stage           ~226 s     20.97 GB (~90 s disk at 232 MB/s + ~136 s
                                   quantized-tensor construction)
    sampling            ~199 s     <- the only part that depends on the seed
    VAE decode          ~123 s

The encoder (15.7 GB) and the DiT (21 GB) cannot both live in 32 GB of RAM, so
ComfyUI must run with --cache-none or the OOM killer takes it out mid-sample. That is what
forces the reload every single run.

Splitting the work into three graphs sidesteps the whole problem:

    phase 1  encode   CLIPLoader -> MiniMaxH3ImageToVideo -> H3SaveConditioning
    phase 2  sample   H3LoadConditioning + UNETLoader -> sampler -> H3SaveLatentAV
    phase 3  decode   H3LoadLatentAV + VAELoader -> VAEDecode -> video

Phase 2 has no CLIPLoader, so the text encoder is never loaded and the DiT can
stay resident in VRAM across seeds (run that instance WITHOUT
--disable-smart-memory). Phase 3 is split out because the 5 GB video VAE would
otherwise evict the 21 GB DiT from the 24 GB card and force a reload.

Cost per extra seed becomes sampling + decode (~320 s) instead of ~950 s.

# ponytail: torch.save/pickle rather than safetensors -- the payloads are nested
# python structures (conditioning is list[list[tensor, dict]] with dicts holding
# tensors; the latent holds a NestedTensor), not flat tensor maps. Local cache of
# self-generated data. Use a typed serializer if these ever move between hosts.
"""
import os
import torch
import folder_paths
from comfy.nested_tensor import NestedTensor

CACHE_DIR = os.path.join(folder_paths.get_output_directory(), "h3_cache")


def _files(suffix):
    if not os.path.isdir(CACHE_DIR):
        return []
    return sorted(f for f in os.listdir(CACHE_DIR) if f.endswith(suffix))


def _path(name):
    return os.path.join(CACHE_DIR, name)


def _save(obj, filename, suffix):
    os.makedirs(CACHE_DIR, exist_ok=True)
    safe = "".join(c for c in filename if c.isalnum() or c in "_-.") or "h3"
    path = _path(f"{safe}{suffix}")
    torch.save(obj, path)
    return path, os.path.getsize(path) / (1024 * 1024)


class H3SaveConditioning:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "conditioning": ("CONDITIONING",),
            "filename": ("STRING", {"default": "h3"}),
        }}

    RETURN_TYPES = ()
    FUNCTION = "save"
    OUTPUT_NODE = True
    CATEGORY = "minimax/cache"

    def save(self, conditioning, filename):
        # to CPU so the file loads regardless of device state in a later process
        cpu = [[t.cpu() if torch.is_tensor(t) else t,
                {k: (v.cpu() if torch.is_tensor(v) else v) for k, v in d.items()}]
               for t, d in conditioning]
        path, mb = _save(cpu, filename, ".cond.pt")
        return {"ui": {"text": [f"saved {os.path.basename(path)} ({mb:.1f} MB)"]}}


class H3LoadConditioning:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"file_name": (_files(".cond.pt") or [""],)}}

    RETURN_TYPES = ("CONDITIONING",)
    FUNCTION = "load"
    CATEGORY = "minimax/cache"

    @classmethod
    def IS_CHANGED(cls, file_name):
        p = _path(file_name)
        return os.path.getmtime(p) if os.path.exists(p) else float("nan")

    @classmethod
    def VALIDATE_INPUTS(cls, file_name):
        if not file_name:
            return "No cached conditioning. Run the encode phase first."
        if not os.path.exists(_path(file_name)):
            return f"Not found: {file_name}"
        return True

    def load(self, file_name):
        return (torch.load(_path(file_name), map_location="cpu", weights_only=False),)


class H3SaveLatentAV:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "samples": ("LATENT",),
            "filename": ("STRING", {"default": "h3"}),
        }}

    RETURN_TYPES = ()
    FUNCTION = "save"
    OUTPUT_NODE = True
    CATEGORY = "minimax/cache"

    def save(self, samples, filename):
        out = {}
        for k, v in samples.items():
            if isinstance(v, NestedTensor):
                # marker + plain tensor list, so the file holds no custom classes
                out[k] = {"__nested__": [t.cpu() for t in v.tensors]}
            elif torch.is_tensor(v):
                out[k] = v.cpu()
            else:
                out[k] = v
        path, mb = _save(out, filename, ".lat.pt")
        return {"ui": {"text": [f"saved {os.path.basename(path)} ({mb:.1f} MB)"]}}


class H3LoadLatentAV:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"file_name": (_files(".lat.pt") or [""],)}}

    RETURN_TYPES = ("LATENT",)
    FUNCTION = "load"
    CATEGORY = "minimax/cache"

    @classmethod
    def IS_CHANGED(cls, file_name):
        p = _path(file_name)
        return os.path.getmtime(p) if os.path.exists(p) else float("nan")

    @classmethod
    def VALIDATE_INPUTS(cls, file_name):
        if not file_name:
            return "No cached latent. Run the sample phase first."
        if not os.path.exists(_path(file_name)):
            return f"Not found: {file_name}"
        return True

    def load(self, file_name):
        raw = torch.load(_path(file_name), map_location="cpu", weights_only=False)
        out = {}
        for k, v in raw.items():
            if isinstance(v, dict) and "__nested__" in v:
                out[k] = NestedTensor(v["__nested__"])
            else:
                out[k] = v
        return (out,)


NODE_CLASS_MAPPINGS = {
    "H3SaveConditioning": H3SaveConditioning,
    "H3LoadConditioning": H3LoadConditioning,
    "H3SaveLatentAV": H3SaveLatentAV,
    "H3LoadLatentAV": H3LoadLatentAV,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "H3SaveConditioning": "MiniMax H3 Save Conditioning",
    "H3LoadConditioning": "MiniMax H3 Load Conditioning",
    "H3SaveLatentAV": "MiniMax H3 Save AV Latent",
    "H3LoadLatentAV": "MiniMax H3 Load AV Latent",
}
