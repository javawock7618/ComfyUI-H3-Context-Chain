"""ComfyUI-H3-Context-Chain (Ref2VA All-in-One).

Automatically calculates the exact number of static-standard context windows
matching ComfyUI's native MiniMaxH3ContextWindows node (17k + 5 frame grid,
5k + 2 latent_t), encodes Ref2VA references once, combines per-window
conditionings (Global Prompt + Window[i] Prompt) for use with
`split_conds_to_windows=True`, and outputs aligned `context_length` and
`context_overlap` INTs for direct wiring into MiniMaxH3ContextWindows.
"""

from collections import OrderedDict
import copy
import gc
import hashlib
import inspect
import json
import logging
import math
import os
import re
import asyncio
import base64
import fractions
import io
import queue
import threading
import shutil
import subprocess
import tempfile
import time
import wave
import weakref
import torch

import nodes
import node_helpers
import comfy.model_management
import comfy.nested_tensor
import comfy.utils
import comfy.audio
import comfy.context_windows

try:
    import folder_paths
except Exception:
    folder_paths = None

try:
    from server import PromptServer
    from aiohttp import web as _aiohttp_web
except Exception:
    PromptServer = None
    _aiohttp_web = None


_REFINE_MAX_SHIFT = 5.0


def _send_h3cc_progress(node_id, stage: str, progress: float, active_window: int = -1, total_windows: int = 0):
    if PromptServer is None or getattr(PromptServer, "instance", None) is None:
        return
    try:
        PromptServer.instance.send_sync(
            "h3cc_progress",
            {
                "node_id": str(node_id) if node_id is not None else "",
                "stage": str(stage),
                "progress": float(max(0.0, min(1.0, progress))),
                "active_window": int(active_window),
                "total_windows": int(total_windows),
            },
        )
    except Exception:
        pass


def _send_h3cc_resume_updated(node_id, meta):
    if PromptServer is None or getattr(PromptServer, "instance", None) is None:
        return
    try:
        PromptServer.instance.send_sync(
            "h3cc_resume_updated",
            {
                "node_id": str(node_id) if node_id is not None else "",
                "exists": bool(meta is not None),
                "meta": meta,
            },
        )
    except Exception:
        pass

try:
    from comfy_extras.nodes_minimax_h3 import (
        CANVAS_MULTIPLE,
        REF_IMAGE_SHORT_EDGE,
        FPS,
        AUDIO_LATENT_FPS,
        align_frame_count,
        video_latent_t,
        temporal_shape,
        adapt_canvas,
        _resize,
        _encode_ref_audio,
        _empty_av_latent,
    )
except Exception:
    # Safe fallbacks mirroring comfy_extras/nodes_minimax_h3.py
    CANVAS_MULTIPLE = 32
    BASE_SHORT_EDGE = 768
    MAX_PIXELS = 768 * 1344
    REF_IMAGE_SHORT_EDGE = 2048
    FPS = 24
    AUDIO_LATENT_FPS = 40

    def align_frame_count(n):
        n = max(5, int(n))
        while n % 17 != 5:
            n += 1
        return n

    def video_latent_t(frame_count):
        return 2 if frame_count <= 5 else ((frame_count - 5) // 17) * 5 + 2

    def temporal_shape(length):
        frame_count = align_frame_count(max(5, length))
        duration = frame_count / FPS
        return frame_count, video_latent_t(frame_count), round(duration * AUDIO_LATENT_FPS)

    def adapt_canvas(width, height):
        ratio = width / height
        if ratio >= 1.0:
            nom_w, nom_h = BASE_SHORT_EDGE * ratio, BASE_SHORT_EDGE
        else:
            nom_w, nom_h = BASE_SHORT_EDGE, BASE_SHORT_EDGE / ratio
        if nom_w * nom_h > MAX_PIXELS:
            s = math.sqrt(MAX_PIXELS / (nom_w * nom_h))
            nom_w, nom_h = nom_w * s, nom_h * s
        return (
            max(CANVAS_MULTIPLE, round(nom_w / CANVAS_MULTIPLE) * CANVAS_MULTIPLE),
            max(CANVAS_MULTIPLE, round(nom_h / CANVAS_MULTIPLE) * CANVAS_MULTIPLE),
        )

    def _resize(image, width, height, crop):
        samples = image[..., :3].movedim(-1, 1)
        samples = comfy.utils.common_upscale(samples, width, height, "lanczos", crop)
        return samples.movedim(1, -1)

    def _encode_ref_audio(audio_vae, audio):
        waveform = audio["waveform"]
        sr = audio["sample_rate"]
        vae_sr = getattr(audio_vae, "audio_sample_rate", 32000)
        if sr != vae_sr:
            waveform = comfy.audio.resample(waveform, sr, vae_sr)
        z = audio_vae.encode(waveform[:1].movedim(1, -1))
        return z, z.shape[-1]

    def _empty_av_latent(width, height, length, batch_size=1):
        frame_count, latent_t, audio_t = temporal_shape(length)
        video = torch.zeros(
            [batch_size, 24, latent_t, height // 16, width // 16],
            device=comfy.model_management.intermediate_device(),
        )
        audio = torch.zeros(
            [batch_size, 32, 2, audio_t],
            device=comfy.model_management.intermediate_device(),
        )
        return {"samples": comfy.nested_tensor.NestedTensor((video, audio))}, frame_count


def compute_h3_static_windows(total_frames: int, context_length: int, context_overlap: int):
    """Mirror MiniMaxH3ContextWindowsNode + STATIC_STANDARD window layout."""
    aligned_total = align_frame_count(max(5, int(total_frames)))
    total_lat = video_latent_t(aligned_total)

    aligned_ctx_len = align_frame_count(max(22, int(context_length)))
    aligned_ctx_ov = align_frame_count(max(5, int(context_overlap)))

    # Clamp overlap to at most context_length - 17 (matches ctx_len_lat - 5)
    max_ov_frames = max(5, aligned_ctx_len - 17)
    if aligned_ctx_ov > max_ov_frames:
        aligned_ctx_ov = max_ov_frames

    ctx_len_lat = video_latent_t(aligned_ctx_len)
    ctx_ov_lat = max(0, min(video_latent_t(aligned_ctx_ov), ctx_len_lat - 5))

    if total_lat <= ctx_len_lat:
        windows = [(0, total_lat)]
    else:
        delta = max(1, ctx_len_lat - ctx_ov_lat)
        windows = []
        for start_idx in range(0, total_lat, delta):
            ending = start_idx + ctx_len_lat
            if ending >= total_lat:
                final_delta = ending - total_lat
                final_start_idx = max(0, start_idx - final_delta)
                windows.append((final_start_idx, min(total_lat, final_start_idx + ctx_len_lat)))
                break
            windows.append((start_idx, ending))

    return {
        "aligned_total": aligned_total,
        "total_lat": total_lat,
        "aligned_ctx_len": aligned_ctx_len,
        "aligned_ctx_ov": aligned_ctx_ov,
        "ctx_len_lat": ctx_len_lat,
        "ctx_ov_lat": ctx_ov_lat,
        "windows": windows,
    }


def _join_prompts(global_prompt: str, window_prompt: str, mode: str) -> str:
    g = (global_prompt or "").strip()
    w = (window_prompt or "").strip()
    if g and w:
        if mode == "window_then_global":
            return f"{w}\n{g}"
        return f"{g}\n{w}"
    return w or g


class _H3ContextOptionalDict(dict):
    """Allow dynamic auto-grow inputs (prompt_1..9, ref_image_1..9, ref_video_1..3, etc.) in ComfyUI validation."""

    def _dynamic_spec(self, key: str):
        k = str(key or "")
        for prefix, typ, max_n in (
            ("prompt_", "STRING", 9),
            ("ref_image_", "IMAGE", 9),
            ("ref_video_", "IMAGE", 3),
            ("ref_video_audio_", "AUDIO", 3),
            ("ref_audio_", "AUDIO", 3),
        ):
            if k.startswith(prefix):
                suffix = k[len(prefix):]
                if suffix.isdigit():
                    num = int(suffix)
                    if 1 <= num <= max_n:
                        if typ == "STRING":
                            return (typ, {"forceInput": True})
                        return (typ,)
        return None

    def __contains__(self, key):
        if super().__contains__(key):
            return True
        return self._dynamic_spec(key) is not None

    def __getitem__(self, key):
        if super().__contains__(key):
            return super().__getitem__(key)
        spec = self._dynamic_spec(key)
        if spec is not None:
            return spec
        raise KeyError(key)

    def get(self, key, default=None):
        if key in self:
            return self[key]
        return default


def _make_basic_guider(model, conditioning):
    """Create a BasicGuider-compatible guider (CFG=1.0, positive only)."""
    try:
        from comfy_extras.nodes_custom_sampler import Guider_Basic
        g = Guider_Basic(model)
        g.set_conds(conditioning)
        return g
    except Exception:
        import comfy.samplers
        g = comfy.samplers.CFGGuider(model)
        g.set_conds(conditioning, None)
        g.set_cfg(1.0)
        return g


def _prepare_window_noise(noise_obj, win_samples, seed: int):
    """Generate noise for a single window (supports both NestedTensor AV and plain video tensor)."""
    import comfy.sample
    if isinstance(win_samples, comfy.nested_tensor.NestedTensor):
        tensors = win_samples.unbind()
        noises = tuple(comfy.sample.prepare_noise(t, seed) for t in tensors)
        return comfy.nested_tensor.NestedTensor(noises)
    return comfy.sample.prepare_noise(win_samples, seed)




def _prepare_driven_audio_latent(vae_audio, audio_dict, target_audio_t: int, device=None):
    """Encode a driven AUDIO input with vae_audio and align temporal length to target_audio_t (40Hz tokens)."""
    if audio_dict is None:
        return None
    if vae_audio is None:
        raise ValueError("vae_audio is required when ref_audio_1 mode is set to 'driven'.")

    z, _ = _encode_ref_audio(vae_audio, audio_dict)
    if not isinstance(z, torch.Tensor):
        raise RuntimeError("vae_audio.encode did not return a tensor.")

    if device is not None:
        z = z.to(device=device)

    cur_t = int(z.shape[-1])
    tgt_t = int(target_audio_t)
    if tgt_t > 0 and cur_t != tgt_t:
        if cur_t > tgt_t:
            z = z[..., :tgt_t]
        else:
            pad_t = tgt_t - cur_t
            if cur_t > 0:
                last_tok = z[..., -1:].expand(*z.shape[:-1], pad_t)
                z = torch.cat([z, last_tok], dim=-1)
            else:
                z = torch.zeros((*z.shape[:-1], tgt_t), dtype=z.dtype, device=z.device)
    return z


def _call_comfy_node(node_name: str, **kwargs):
    """Invoke a registered ComfyUI node (supports both V3 execute() and V1 FUNCTION)."""
    cls = nodes.NODE_CLASS_MAPPINGS.get(node_name)
    if cls is None:
        raise RuntimeError(f"Required ComfyUI node '{node_name}' is not registered.")
    if hasattr(cls, "execute") and callable(getattr(cls, "execute")):
        res = cls.execute(**kwargs)
        if hasattr(res, "args"):
            return res.args
        return res
    inst = cls()
    fn = getattr(inst, getattr(cls, "FUNCTION", "execute"))
    return fn(**kwargs)


def _calculate_sigmas(model, scheduler: str, steps: int, denoise: float = 1.0):
    """Mirror ComfyUI BasicScheduler sigma calculation."""
    import comfy.samplers
    ms = model.get_model_object("model_sampling")
    steps = max(1, int(steps))
    denoise = float(max(0.0, min(1.0, denoise)))
    if denoise <= 0.0:
        return torch.FloatTensor([])
    if denoise >= 1.0:
        return comfy.samplers.calculate_sigmas(ms, scheduler, steps).cpu()
    total_steps = max(steps, int(steps / denoise))
    sigmas = comfy.samplers.calculate_sigmas(ms, scheduler, total_steps).cpu()
    return sigmas[-(steps + 1):]


def _clamp_h3_refine_shift(model, max_shift: float = _REFINE_MAX_SHIFT):
    """Automatically clamp high video sigma shift (e.g. 12.0 used for Pass 1 full generation)
    down to a refine-safe value on a cloned model for low-denoise Pass 2 refinement so background
    details are not excessively re-noised/redrawn across windows. Does not mutate upstream model."""
    ms = None
    try:
        if hasattr(model, "get_model_object"):
            ms = model.get_model_object("model_sampling")
    except Exception:
        ms = None
    if ms is None:
        ms = getattr(getattr(model, "model", None), "model_sampling", None)

    cur_shift = getattr(ms, "shift", None)
    if cur_shift is None:
        return model, None, None
    try:
        cur_shift_f = float(cur_shift)
    except Exception:
        return model, None, None

    if cur_shift_f <= float(max_shift) + 1e-6:
        return model, cur_shift_f, cur_shift_f

    cur_audio_shift = getattr(ms, "audio_shift", 3.0)
    try:
        cur_audio_shift_f = float(cur_audio_shift) if cur_audio_shift is not None else 3.0
    except Exception:
        cur_audio_shift_f = 3.0

    # Prefer ComfyUI's native MiniMaxH3SigmaShift node when available
    if "MiniMaxH3SigmaShift" in getattr(nodes, "NODE_CLASS_MAPPINGS", {}):
        try:
            res = _call_comfy_node(
                "MiniMaxH3SigmaShift",
                model=model,
                shift_video=float(max_shift),
                shift_audio=cur_audio_shift_f,
            )
            shifted = res[0] if isinstance(res, (list, tuple)) and len(res) > 0 else res
            chk_ms = shifted.get_model_object("model_sampling") if hasattr(shifted, "get_model_object") else None
            chk_sh = getattr(chk_ms, "shift", None)
            if chk_sh is not None and float(chk_sh) <= float(max_shift) + 1e-4:
                return shifted, float(chk_sh), cur_shift_f
            logging.info("[H3-Context-Chain] MiniMaxH3SigmaShift did not lower shift (%s); patching model_sampling directly.", chk_sh)
        except Exception as exc:
            logging.info("[H3-Context-Chain] MiniMaxH3SigmaShift fallback (%s); patching model_sampling directly.", exc)

    # Direct safe fallback: clone model and patch a deep-copied model_sampling
    try:
        m = model.clone()
        ms_copy = copy.deepcopy(ms)
        if hasattr(ms_copy, "set_parameters"):
            try:
                sig = inspect.signature(ms_copy.set_parameters)
                kw = {"shift": float(max_shift)}
                if "audio_shift" in sig.parameters:
                    kw["audio_shift"] = cur_audio_shift_f
                ms_copy.set_parameters(**kw)
            except Exception:
                ms_copy.shift = float(max_shift)
        else:
            ms_copy.shift = float(max_shift)
        m.add_object_patch("model_sampling", ms_copy)
        return m, float(max_shift), cur_shift_f
    except Exception as exc:
        logging.warning("[H3-Context-Chain] Auto shift clamp skipped: %s", exc)
        return model, cur_shift_f, cur_shift_f


def _sanitize_audio(audio_dict):
    """Ensure decoded audio waveform contains no NaN/Inf so AAC encoding never fails."""
    if not isinstance(audio_dict, dict) or "waveform" not in audio_dict:
        return audio_dict
    wf = audio_dict["waveform"]
    if isinstance(wf, torch.Tensor):
        if not torch.isfinite(wf).all():
            logging.warning("[H3-Context-Chain] Non-finite values detected in decoded audio; sanitizing for AAC.")
            wf = torch.nan_to_num(wf, nan=0.0, posinf=0.0, neginf=0.0)
        wf = wf.clamp(-1.0, 1.0)
        out = dict(audio_dict)
        out["waveform"] = wf
        return out
    return audio_dict


# Cross-run CPU LRU caches (zero GPU VRAM retention):
# - _H3CC_REF_CACHE: shared Ref2VA (ref_items + ref_blocks), prompt-independent
# - _H3CC_WIN_COND_CACHE: per-window CLIP conditioning (minimax_refs stripped for tiny footprint)
# - _H3CC_OPSD_WIN_CACHE: per-window CodecOPSD conditioning
_H3CC_REF_CACHE = OrderedDict()
_H3CC_REF_CACHE_MAX = 2
_H3CC_WIN_COND_CACHE = OrderedDict()
_H3CC_WIN_COND_CACHE_MAX = 32
_H3CC_OPSD_WIN_CACHE = OrderedDict()
_H3CC_OPSD_WIN_CACHE_MAX = 16
_H3CC_DRIVEN_AUDIO_CACHE = OrderedDict()
_H3CC_DRIVEN_AUDIO_CACHE_MAX = 2


def _fingerprint_tensor(t) -> str:
    """Fast, deterministic content fingerprint for an IMAGE/AUDIO tensor (<0.2ms)."""
    if t is None or not isinstance(t, torch.Tensor):
        return "none"
    h = hashlib.blake2b(digest_size=16)
    h.update(f"{tuple(t.shape)}|{t.dtype}".encode("utf-8"))
    numel = int(t.numel())
    if numel > 0:
        flat = t.detach().reshape(-1)
        step = max(1, numel // 64)
        sample = flat[::step][:64].to(device="cpu", dtype=torch.float32).contiguous()
        h.update(sample.numpy().tobytes())
        # Also include last element so tail edits are detected
        tail = flat[-1:].to(device="cpu", dtype=torch.float32).contiguous()
        h.update(tail.numpy().tobytes())
    return h.hexdigest()


def _fingerprint_audio(audio_dict) -> str:
    if not isinstance(audio_dict, dict):
        return "none"
    sr = int(audio_dict.get("sample_rate", 0) or 0)
    return f"{sr}:{_fingerprint_tensor(audio_dict.get('waveform'))}"


def _move_structure_to_cpu(obj, _memo=None):
    """Recursively detach and move tensors to CPU with reference deduplication so shared
    minimax_refs across windows are not duplicated in RAM or disk cache."""
    if _memo is None:
        _memo = {}
    if isinstance(obj, torch.Tensor):
        oid = id(obj)
        if oid not in _memo:
            _memo[oid] = obj.detach().to("cpu")
        return _memo[oid]
    if isinstance(obj, comfy.nested_tensor.NestedTensor):
        oid = id(obj)
        if oid not in _memo:
            _memo[oid] = comfy.nested_tensor.NestedTensor(tuple(_move_structure_to_cpu(x, _memo) for x in obj.unbind()))
        return _memo[oid]
    if isinstance(obj, dict):
        return {k: _move_structure_to_cpu(v, _memo) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_move_structure_to_cpu(v, _memo) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_move_structure_to_cpu(v, _memo) for v in obj)
    return obj


def _clone_cond_list(cond_list):
    """Return a shallow-copied CONDITIONING list safe for downstream dict mutation."""
    return [[t, d.copy() if isinstance(d, dict) else d] for t, d in cond_list]


def _lru_put(cache: OrderedDict, key, value, max_size: int):
    if key in cache:
        cache.move_to_end(key)
    cache[key] = value
    while len(cache) > max_size:
        cache.popitem(last=False)


def _get_total_vram_gb() -> float:
    try:
        if torch.cuda.is_available():
            dev = comfy.model_management.get_torch_device()
            return float(torch.cuda.get_device_properties(dev).total_memory) / float(1024 ** 3)
    except Exception:
        pass
    return 0.0


def _get_free_vram_gb() -> float:
    try:
        dev = comfy.model_management.get_torch_device()
        if hasattr(dev, "type") and dev.type == "cuda":
            return float(comfy.model_management.get_free_memory(dev)) / float(1024 ** 3)
    except Exception:
        pass
    return 0.0


def _calc_pass2_vram_cap_frames(up_w: int, up_h: int, strip_refs_pass2: bool = True) -> int:
    """Return recommended max Pass 2 window length in frames for <=25GB GPUs (0 = no cap).
    When strip_refs_pass2=True (no heavy Ref2VA tokens), 24GB GPUs handle 5s (124f) FHD in 1 window."""
    vram_gb = _get_total_vram_gb()
    if vram_gb <= 0.0 or vram_gb > 25.0:
        return 0
    mp = (float(up_w) * float(up_h)) / 1_000_000.0
    if strip_refs_pass2:
        if vram_gb <= 18.0:
            if mp >= 1.80:
                return 90
            if mp >= 1.20:
                return 107
        else:
            if mp >= 1.80:
                return 124
            if mp >= 1.20:
                return 141
    else:
        if vram_gb <= 18.0:
            if mp >= 1.80:
                return 73
            if mp >= 1.20:
                return 90
        else:
            if mp >= 1.80:
                return 90
            if mp >= 1.20:
                return 107
    return 0


def _calc_pass2_guard_overlap(ctx_len_frames: int, orig_ov_frames: int) -> int:
    """Compute a safe H3-grid overlap when Pass 2 VRAM guard shrinks or enables windowing.
    Caps overlap to ~1/3 of ctx_len (e.g. 73f->22f, 90f->22f, 107f->39f, 124f->39f)
    so stride stays >= 15-20 latents and prevents excessive window fragmentation."""
    aligned_len = align_frame_count(max(22, int(ctx_len_frames)))
    k_len = max(1, (aligned_len - 5) // 17)
    max_ov_k = max(1, k_len // 3)
    if max_ov_k >= k_len:
        max_ov_k = max(0, k_len - 1)
    max_ov_frames = max_ov_k * 17 + 5
    return min(align_frame_count(max(5, int(orig_ov_frames))), max_ov_frames)


def _maybe_soft_empty_cache(force: bool = False, min_free_gb: float = 2.5):
    """Flush CUDA allocator cache only when forced or when free VRAM drops below threshold."""
    if force:
        comfy.model_management.soft_empty_cache()
        return
    try:
        dev = comfy.model_management.get_torch_device()
        if hasattr(dev, "type") and dev.type == "cuda":
            free_bytes = comfy.model_management.get_free_memory(dev)
            if free_bytes >= int(min_free_gb * (1024 ** 3)):
                return
    except Exception:
        pass
    comfy.model_management.soft_empty_cache()


def _describe_loaded_models() -> str:
    try:
        loaded = getattr(comfy.model_management, "current_loaded_models", None)
        if not isinstance(loaded, list) or not loaded:
            return "none"
        names = []
        for lm in loaded:
            m = getattr(lm, "model", None)
            inner = getattr(m, "model", None) if m is not None else None
            cname = type(inner).__name__ if inner is not None else type(m).__name__
            names.append(cname)
        return ",".join(names)
    except Exception:
        return "unknown"


def _unload_other_models(keep_models, phase_label: str, min_free_gb: float = 0.0):
    """Surgically unload every model in current_loaded_models EXCEPT keep_models.
    Guarantees Qwen3-VL / VAE are evicted from VRAM & pinned RAM before Pass 1 even on 24GB/32GB GPUs,
    while preserving the target DiT model if it is already resident in VRAM."""
    if min_free_gb > 0.0:
        free_gb = _get_free_vram_gb()
        if free_gb >= min_free_gb:
            logging.debug(
                "[H3-Context-Chain] Kept models warm at phase boundary (%s, free=%.1fGB >= %.1fGB).",
                phase_label, free_gb, min_free_gb,
            )
            return
    keep_ids = set()
    for km in (keep_models or ()):
        if km is None:
            continue
        keep_ids.add(id(km))
        inner = getattr(km, "model", None)
        if inner is not None:
            keep_ids.add(id(inner))
        patcher = getattr(km, "patcher", None)
        if patcher is not None:
            keep_ids.add(id(patcher))
            p_inner = getattr(patcher, "model", None)
            if p_inner is not None:
                keep_ids.add(id(p_inner))

    unloaded_names = []
    try:
        loaded = getattr(comfy.model_management, "current_loaded_models", None)
        if isinstance(loaded, list):
            for idx in range(len(loaded) - 1, -1, -1):
                lm = loaded[idx]
                lm_m = getattr(lm, "model", None)
                lm_inner = getattr(lm_m, "model", None) if lm_m is not None else None
                if (lm_m is not None and id(lm_m) in keep_ids) or (lm_inner is not None and id(lm_inner) in keep_ids):
                    continue
                cname = type(lm_inner).__name__ if lm_inner is not None else type(lm_m).__name__
                try:
                    if hasattr(lm, "model_unload") and callable(lm.model_unload):
                        lm.model_unload()
                except Exception:
                    pass
                try:
                    loaded.pop(idx)
                except Exception:
                    pass
                unloaded_names.append(cname)
        elif not keep_ids:
            unload_fn = getattr(comfy.model_management, "unload_all_models", None)
            if callable(unload_fn):
                unload_fn()
                unloaded_names.append("all")
    except Exception as e:
        logging.debug("[H3-Context-Chain] Selective model unload fallback (%s): %s", phase_label, e)
        try:
            unload_fn = getattr(comfy.model_management, "unload_all_models", None)
            if callable(unload_fn):
                unload_fn()
                unloaded_names.append("all")
        except Exception:
            pass
    if unloaded_names:
        logging.info(
            "[H3-Context-Chain] Unloaded non-target models at %s: [%s]",
            phase_label, ", ".join(unloaded_names),
        )
        gc.collect()
        _maybe_soft_empty_cache(force=True)


def _check_interrupted():
    """Abort promptly if the user requested an interrupt in ComfyUI."""
    fn = getattr(comfy.model_management, "throw_exception_if_processing_interrupted", None)
    if callable(fn):
        fn()


def _is_interrupt_exc(exc: BaseException) -> bool:
    """Return True if exc is ComfyUI's InterruptProcessingException."""
    int_cls = getattr(comfy.model_management, "InterruptProcessingException", None)
    if isinstance(int_cls, type) and isinstance(exc, int_cls):
        return True
    return type(exc).__name__ == "InterruptProcessingException"


def _is_processing_interrupted() -> bool:
    """Return True if ComfyUI currently has an interrupt pending."""
    fn = getattr(comfy.model_management, "processing_interrupted", None)
    if callable(fn):
        try:
            return bool(fn())
        except Exception:
            return False
    return bool(getattr(comfy.model_management, "interrupt_processing", False))


def _release_cloned_patcher(patcher, orig_model=None, unload: bool = True):
    """Break circular wrapper/context_handler references on a temporary cloned ModelPatcher.
    When unload=False (e.g. Pass 1 -> Pass 2 transition on the same base model), keeps the
    underlying DiT weights hot in VRAM so Pass 2 reuses them in 0ms with zero CPU<->GPU reload."""
    if patcher is None or patcher is orig_model:
        return
    if unload:
        try:
            loaded = getattr(comfy.model_management, "current_loaded_models", None)
            if isinstance(loaded, list):
                for idx in range(len(loaded) - 1, -1, -1):
                    lm = loaded[idx]
                    lm_model = getattr(lm, "model", None)
                    if lm_model is patcher and lm_model is not orig_model:
                        try:
                            if hasattr(lm, "model_unload") and callable(lm.model_unload):
                                lm.model_unload()
                        except Exception:
                            pass
                        try:
                            loaded.pop(idx)
                        except Exception:
                            pass
        except Exception:
            pass
    try:
        orig_opts = getattr(orig_model, "model_options", None) if orig_model is not None else None
        orig_t_opts = orig_opts.get("transformer_options") if isinstance(orig_opts, dict) else None
        orig_t_wrappers = orig_t_opts.get("wrappers") if isinstance(orig_t_opts, dict) else None
        orig_t_callbacks = orig_t_opts.get("callbacks") if isinstance(orig_t_opts, dict) else None
        orig_wrappers = getattr(orig_model, "wrappers", None) if orig_model is not None else None
        orig_callbacks = getattr(orig_model, "callbacks", None) if orig_model is not None else None

        opts = getattr(patcher, "model_options", None)
        if isinstance(opts, dict) and opts is not orig_opts:
            opts.pop("context_handler", None)
            t_opts = opts.get("transformer_options")
            if isinstance(t_opts, dict) and t_opts is not orig_t_opts:
                wrappers = t_opts.get("wrappers")
                if isinstance(wrappers, dict) and wrappers is not orig_t_wrappers:
                    wrappers.clear()
                callbacks = t_opts.get("callbacks")
                if isinstance(callbacks, dict) and callbacks is not orig_t_callbacks:
                    callbacks.clear()
        if hasattr(patcher, "wrappers") and isinstance(patcher.wrappers, dict) and patcher.wrappers is not orig_wrappers:
            patcher.wrappers.clear()
        if hasattr(patcher, "callbacks") and isinstance(patcher.callbacks, dict) and patcher.callbacks is not orig_callbacks:
            patcher.callbacks.clear()
    except Exception:
        pass


def _reset_step_cache_options(patcher):
    """Clear per-run step-cache states (e.g., EasyCache / Spectrum / TeaCache) between CCW windows."""
    if patcher is None:
        return
    try:
        opts = getattr(patcher, "model_options", None)
        if not isinstance(opts, dict):
            return
        t_opts = opts.get("transformer_options")
        if not isinstance(t_opts, dict):
            return
        for k in list(t_opts.keys()):
            kl = str(k).lower()
            if any(tok in kl for tok in ("easycache", "spectrum", "teacache", "cache_state", "first_block_cache")):
                v = t_opts.get(k)
                if hasattr(v, "reset") and callable(v.reset):
                    try:
                        v.reset()
                    except Exception:
                        pass
                elif isinstance(v, dict):
                    for sk in ("step", "current_step", "prev_input", "prev_output", "residual", "cache", "history", "buffer"):
                        v.pop(sk, None)
    except Exception:
        pass


_H3CC_DISK_CACHE_LIMITS = {
    "refs_": 6,
    "win_": 32,
    "opsd_": 16,
    "": 8,
}


def _get_persistent_cache_root() -> str:
    """Return persistent ComfyUI/user/h3cc_cache root (survives server crashes, PC reboots,
    and ComfyUI startup cleanup_temp()). Never writes inside ComfyUI/temp or the git repo."""
    user_dir = None
    if folder_paths is not None:
        if hasattr(folder_paths, "get_user_directory"):
            try:
                user_dir = folder_paths.get_user_directory()
            except Exception:
                user_dir = None
        if not user_dir:
            base_p = getattr(folder_paths, "base_path", None)
            if isinstance(base_p, str) and base_p.strip():
                user_dir = os.path.join(base_p, "user")
    if not user_dir:
        user_dir = os.path.join(os.path.expanduser("~"), ".cache", "comfyui_user")
    root = os.path.join(user_dir, "h3cc_cache")
    os.makedirs(root, exist_ok=True)
    return root


def _get_ephemeral_temp_dir(subdir: str) -> str:
    """Return ComfyUI/temp/<subdir> for ephemeral spill files auto-cleaned on ComfyUI restart."""
    base = None
    if folder_paths is not None and hasattr(folder_paths, "get_temp_directory"):
        try:
            base = folder_paths.get_temp_directory()
        except Exception:
            base = None
    if not base:
        base = tempfile.gettempdir()
    d = os.path.join(base, subdir)
    os.makedirs(d, exist_ok=True)
    return d


def _atomic_torch_save(obj, target_path: str):
    """Power-loss-safe atomic torch.save (write temp -> flush -> fsync -> os.replace)."""
    tmp_path = f"{target_path}.tmp.{os.getpid()}"
    try:
        with open(tmp_path, "wb") as f:
            torch.save(obj, f)
            f.flush()
            try:
                os.fsync(f.fileno())
            except OSError:
                pass
        os.replace(tmp_path, target_path)
    except Exception:
        try:
            if os.path.isfile(tmp_path):
                os.remove(tmp_path)
        except Exception:
            pass
        raise


def _atomic_json_save(data, target_path: str):
    """Power-loss-safe atomic JSON save (write temp -> flush -> fsync -> os.replace)."""
    tmp_path = f"{target_path}.tmp.{os.getpid()}"
    try:
        with open(tmp_path, "w", encoding="utf-8", newline="\n") as f:
            json.dump(data, f, ensure_ascii=False)
            f.flush()
            try:
                os.fsync(f.fileno())
            except OSError:
                pass
        os.replace(tmp_path, target_path)
    except Exception:
        try:
            if os.path.isfile(tmp_path):
                os.remove(tmp_path)
        except Exception:
            pass
        raise


def _cleanup_orphaned_tmp_files(directory: str, max_age_sec: float = 300.0):
    """Remove stale *.tmp.<pid> files left behind by sudden power loss or hard crash."""
    cur_suffix = f".tmp.{os.getpid()}"
    now = time.time()
    try:
        for fn in os.listdir(directory):
            if ".tmp." not in fn or fn.endswith(cur_suffix):
                continue
            fp = os.path.join(directory, fn)
            try:
                if os.path.isfile(fp) and (now - os.path.getmtime(fp)) >= max_age_sec:
                    os.remove(fp)
            except Exception:
                pass
    except Exception:
        pass


def _get_disk_cache_dir() -> str:
    d = os.path.join(_get_persistent_cache_root(), "cond_cache")
    os.makedirs(d, exist_ok=True)
    return d


def _make_stable_disk_key(parts) -> str:
    h = hashlib.sha256()
    h.update(json.dumps(parts, ensure_ascii=False, sort_keys=True, default=str).encode("utf-8"))
    return h.hexdigest()[:32]


def _disk_cache_get(stable_key: str, prefix: str = "", expected_type=list):
    try:
        p = os.path.join(_get_disk_cache_dir(), f"{prefix}{stable_key}.pt")
        if not os.path.isfile(p) or os.path.getsize(p) == 0:
            return None
        try:
            os.utime(p, None)
        except Exception:
            pass
        try:
            data = torch.load(p, map_location="cpu", weights_only=False)
        except TypeError:
            data = torch.load(p, map_location="cpu")
        if expected_type is None or isinstance(data, expected_type):
            if not isinstance(data, list) or len(data) > 0:
                return data
    except Exception as e:
        logging.warning("[H3-Context-Chain] Disk conditioning cache read failed (%s%s: %s); recomputing.", prefix, stable_key[:8], e)
    return None


def _disk_cache_put(stable_key: str, obj_cpu, prefix: str = ""):
    try:
        d = _get_disk_cache_dir()
        target = os.path.join(d, f"{prefix}{stable_key}.pt")
        _atomic_torch_save(obj_cpu, target)
        _cleanup_orphaned_tmp_files(d)
        # Enforce per-prefix LRU file count cap
        max_files = int(_H3CC_DISK_CACHE_LIMITS.get(prefix, 16))
        entries = []
        for fn in os.listdir(d):
            if not fn.endswith(".pt"):
                continue
            if prefix:
                if not fn.startswith(prefix):
                    continue
            else:
                if fn.startswith(("refs_", "win_", "opsd_")):
                    continue
            fp = os.path.join(d, fn)
            try:
                entries.append((os.path.getmtime(fp), fp))
            except Exception:
                pass
        entries.sort(key=lambda x: x[0], reverse=True)
        for _, old_fp in entries[max_files:]:
            try:
                os.remove(old_fp)
            except Exception:
                pass
    except Exception as e:
        logging.warning("[H3-Context-Chain] Disk conditioning cache write skipped: %s", e)


# =========================================================================
# Window-Level Resume Checkpoint Storage (user/h3cc_cache/resume, fsync+atomic)
# =========================================================================

def _get_resume_dir() -> str:
    d = os.path.join(_get_persistent_cache_root(), "resume")
    os.makedirs(d, exist_ok=True)
    return d


def _sanitize_resume_node_id(node_id) -> str:
    s = str(node_id if node_id is not None else "").strip()
    if not s:
        return "default"
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", s)
    return cleaned[:64] or "default"


def _resume_paths(node_id):
    d = _get_resume_dir()
    key = _sanitize_resume_node_id(node_id)
    return (
        os.path.join(d, f"ckpt_{key}.pt"),
        os.path.join(d, f"ckpt_{key}.meta.json"),
    )


def _sanitize_preview_scope(scope) -> str:
    s = str(scope if scope is not None else "latest").strip().lower()
    if s in ("all", "full", "-1"):
        return "all"
    m = re.match(r"^w?(\d+)$", s)
    if m:
        idx = max(1, int(m.group(1)))
        return f"w{idx}"
    return "latest"


def _resume_preview_paths(node_id, scope: str = "all"):
    d = _get_resume_dir()
    key = _sanitize_resume_node_id(node_id)
    sc = _sanitize_preview_scope(scope)
    if sc == "latest":
        sc = "all"
    return (
        os.path.join(d, f"preview_{key}_{sc}.mp4"),
        os.path.join(d, f"preview_{key}_{sc}.json"),
    )


def _live_preview_mp4_path(node_id, seq: int):
    # Keep >6MB live preview spill files in ComfyUI/temp so they auto-clean on restart
    d = _get_ephemeral_temp_dir("h3cc_live_preview")
    key = _sanitize_resume_node_id(node_id)
    return os.path.join(d, f"live_{key}_{int(seq)}.mp4")


def _cleanup_old_live_previews(node_id, keep_seq: int = -1):
    d = _get_ephemeral_temp_dir("h3cc_live_preview")
    key = _sanitize_resume_node_id(node_id)
    prefix = f"live_{key}_"
    keep_name = f"live_{key}_{int(keep_seq)}.mp4" if keep_seq >= 0 else None
    try:
        for fn in os.listdir(d):
            if fn.startswith(prefix) and fn.endswith(".mp4") and fn != keep_name:
                try:
                    os.remove(os.path.join(d, fn))
                except Exception:
                    pass
    except Exception:
        pass


def _read_resume_meta(node_id):
    pt_path, meta_path = _resume_paths(node_id)
    if not os.path.isfile(pt_path) or not os.path.isfile(meta_path):
        return None
    try:
        if os.path.getsize(pt_path) == 0 or os.path.getsize(meta_path) == 0:
            return None
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        if isinstance(meta, dict):
            return meta
    except Exception:
        pass
    return None


def _save_resume_checkpoint(node_id, payload: dict, meta: dict):
    pt_path, meta_path = _resume_paths(node_id)
    try:
        _atomic_torch_save(payload, pt_path)
        meta_out = dict(meta)
        meta_out["updated_at"] = round(time.time(), 3)
        _atomic_json_save(meta_out, meta_path)
        _cleanup_orphaned_tmp_files(os.path.dirname(pt_path))
        _send_h3cc_resume_updated(node_id, meta_out)
        return meta_out
    except Exception as e:
        logging.warning("[H3-Context-Chain] Resume checkpoint save skipped: %s", e)
        return None


def _load_resume_checkpoint(node_id):
    pt_path, _ = _resume_paths(node_id)
    if not os.path.isfile(pt_path) or os.path.getsize(pt_path) == 0:
        return None
    try:
        try:
            data = torch.load(pt_path, map_location="cpu", weights_only=False)
        except TypeError:
            data = torch.load(pt_path, map_location="cpu")
        if isinstance(data, dict) and data.get("version") == 1:
            return data
    except Exception as e:
        logging.warning("[H3-Context-Chain] Resume checkpoint read failed (%s); starting fresh.", e)
    return None


def _clear_resume_checkpoint(node_id, notify: bool = True):
    pt_path, meta_path = _resume_paths(node_id)
    removed = False
    for fp in (pt_path, meta_path):
        try:
            if os.path.isfile(fp):
                os.remove(fp)
                removed = True
        except Exception:
            pass
    d = _get_resume_dir()
    key = _sanitize_resume_node_id(node_id)
    prev_prefix = f"preview_{key}"
    ckpt_tmp_prefix = f"ckpt_{key}."
    try:
        for fn in os.listdir(d):
            if (
                (fn.startswith(prev_prefix) and (fn.endswith(".mp4") or fn.endswith(".json")))
                or (fn.startswith(ckpt_tmp_prefix) and ".tmp." in fn)
            ):
                try:
                    os.remove(os.path.join(d, fn))
                    removed = True
                except Exception:
                    pass
    except Exception:
        pass
    if notify:
        _send_h3cc_resume_updated(node_id, None)
    return removed


# Weak references to the most recently used Audio VAE (zero VRAM retention / GC-safe)
_H3CC_AUDIO_VAE_REFS = {}


def _remember_audio_vae(node_id, vae_audio):
    if vae_audio is None:
        return
    try:
        ref = weakref.ref(vae_audio)
        _H3CC_AUDIO_VAE_REFS[_sanitize_resume_node_id(node_id)] = ref
        _H3CC_AUDIO_VAE_REFS["_last"] = ref
    except TypeError:
        pass


def _get_remembered_audio_vae(node_id):
    for k in (_sanitize_resume_node_id(node_id), "_last"):
        ref = _H3CC_AUDIO_VAE_REFS.get(k)
        if ref is not None:
            obj = ref()
            if obj is not None:
                return obj
    return None


def _find_taeh3_path():
    """Locate taeh3.safetensors / taeh3_decoder.safetensors in ComfyUI models/vae_approx."""
    if folder_paths is None or not hasattr(folder_paths, "get_filename_list"):
        return None
    try:
        names = list(folder_paths.get_filename_list("vae_approx") or [])
    except Exception:
        return None
    cands = [n for n in names if "taeh3" in str(n).lower()]
    if not cands:
        return None
    cands.sort(key=lambda s: (0 if str(s).lower().endswith("taeh3.safetensors") else 1, len(str(s)), str(s).lower()))
    for name in cands:
        try:
            fp = folder_paths.get_full_path("vae_approx", name)
            if fp and os.path.isfile(fp):
                return fp
        except Exception:
            pass
    return None


def _h3_latent_frame_repeats(n_lat: int):
    """Temporal expansion matching MiniMax-H3's 5-latent -> 17-frame (5k+2 -> 17k+5) grid."""
    pattern = (1, 4, 4, 4, 4)
    return [pattern[i % 5] for i in range(max(0, int(n_lat)))]


def _resize_frames_u8_for_preview(frames_u8, max_side: int = 640):
    """Resize [T, H, W, 3] uint8 frames to even dimensions with long edge <= max_side."""
    import numpy as np
    if not isinstance(frames_u8, np.ndarray) or frames_u8.ndim != 4 or frames_u8.shape[0] == 0:
        return frames_u8
    t, h, w, _ = frames_u8.shape
    long_side = max(h, w)
    if long_side <= max_side and (h % 2 == 0) and (w % 2 == 0):
        return frames_u8
    scale = min(1.0, float(max_side) / float(max(1, long_side)))
    nw = max(16, int(round(w * scale / 2.0)) * 2)
    nh = max(16, int(round(h * scale / 2.0)) * 2)
    if nw == w and nh == h:
        return frames_u8
    # Stream resize in 64-frame chunks via PyTorch bilinear
    out = np.empty((t, nh, nw, 3), dtype=np.uint8)
    with torch.inference_mode():
        for pos in range(0, t, 64):
            end = min(t, pos + 64)
            sub = torch.from_numpy(frames_u8[pos:end]).permute(0, 3, 1, 2).float()
            sub = torch.nn.functional.interpolate(sub, size=(nh, nw), mode="bilinear", align_corners=False)
            out[pos:end] = sub.clamp_(0.0, 255.0).round_().to(torch.uint8).permute(0, 2, 3, 1).numpy()
    return out


class _Clamp3(torch.nn.Module):
    def forward(self, x):
        return torch.tanh(x / 3.0) * 3.0


class _FlatTinyBlock(torch.nn.Module):
    """Residual block for 2D flat TAESD-style tiny VAEs (e.g. 96-wide 4-upsample 2D taeh3)."""

    def __init__(self, n_in: int, n_out: int):
        super().__init__()
        self.conv = torch.nn.Sequential(
            torch.nn.Conv2d(n_in, n_out, 3, padding=1),
            torch.nn.ReLU(),
            torch.nn.Conv2d(n_out, n_out, 3, padding=1),
            torch.nn.ReLU(),
            torch.nn.Conv2d(n_out, n_out, 3, padding=1),
        )
        self.skip = torch.nn.Conv2d(n_in, n_out, 1, bias=False) if n_in != n_out else torch.nn.Identity()
        self.fuse = torch.nn.ReLU()

    def forward(self, x):
        return self.fuse(self.conv(x) + self.skip(x))


def _strip_common_sd_prefix(sd: dict):
    """Strip common 'taesd_decoder.' / 'decoder.' / 'first_stage_model.' / 'taehv.' wrapper prefix."""
    keys = [str(k) for k in sd.keys()]
    if not keys:
        return sd, ""
    for pref in ("first_stage_model.", "taehv.", "taesd_decoder.", "decoder."):
        if all(k.startswith(pref) for k in keys):
            return {k[len(pref):]: v for k, v in sd.items()}, pref
    return sd, ""


def _build_flat_tiny_vae_decoder(sd: dict):
    """Reconstruct an arbitrary-width / arbitrary-upsample flat TAESD-style decoder from numeric module keys
    (mirrors KJNodes tiny_vae.py TinyVAEDecoder; supports 96-wide 4-upsample 2D taeh3)."""
    stripped, _ = _strip_common_sd_prefix(sd)
    # Keep only numeric-indexed keys (e.g. "1.weight", "3.conv.0.weight")
    indexed = {}
    for k, v in stripped.items():
        head = k.split(".", 1)[0]
        if head.isdigit():
            indexed[k] = v
    if not indexed:
        return None, 0

    nums = sorted({int(k.split(".", 1)[0]) for k in indexed.keys()})
    max_idx = nums[-1]
    lat_ch = 0
    layers = {}
    for idx in nums:
        c0_k = f"{idx}.conv.0.weight"
        w_k = f"{idx}.weight"
        b_k = f"{idx}.bias"
        if c0_k in indexed:
            w0 = indexed[c0_k]
            n_out, n_in = int(w0.shape[0]), int(w0.shape[1])
            layers[idx] = _FlatTinyBlock(n_in, n_out)
        elif w_k in indexed:
            w = indexed[w_k]
            if w.ndim != 4:
                return None, 0
            n_out, n_in, kh, kw = [int(x) for x in w.shape]
            if lat_ch == 0:
                lat_ch = n_in
            layers[idx] = torch.nn.Conv2d(n_in, n_out, (kh, kw), padding=(kh // 2, kw // 2), bias=(b_k in indexed))

    if not layers:
        return None, 0

    seq = []
    for i in range(max_idx + 1):
        if i in layers:
            seq.append(layers[i])
        elif i == 0:
            seq.append(_Clamp3())
        else:
            nxt = layers.get(i + 1)
            if isinstance(nxt, torch.nn.Conv2d) and nxt.bias is None:
                seq.append(torch.nn.Upsample(scale_factor=2))
            else:
                seq.append(torch.nn.ReLU())

    model = torch.nn.Sequential(*seq)
    model.load_state_dict(indexed, strict=True)
    return model, lat_ch


class _H3TinyVAEDecoder:
    """KJNodes tiny_vae.py parity loader for taeh3.safetensors (supports BOTH temporal TAEHV with
    patch_size=2 patching AND 2D 96-wide 4-upsample flat TAESD, with zero comfy.sd.VAE DiT eviction)."""

    def __init__(self, taeh3_path: str, expected_channels: int = 24):
        self.kind = None
        self.model = None
        self.latent_channels = int(expected_channels)
        self.patch_size = 1
        self.device = comfy.model_management.get_torch_device()
        use_bf16 = hasattr(self.device, "type") and self.device.type == "cuda" and torch.cuda.is_bf16_supported()
        self.dtype = torch.bfloat16 if use_bf16 else torch.float32

        sd = comfy.utils.load_torch_file(taeh3_path, safe_load=True)
        # Strip optional outer wrapper like 'first_stage_model.' or 'taehv.' while preserving 'decoder.'
        if sd and all(str(k).startswith("first_stage_model.") for k in sd.keys()):
            sd = {str(k)[len("first_stage_model."):]: v for k, v in sd.items()}
        elif sd and all(str(k).startswith("taehv.") for k in sd.keys()):
            sd = {str(k)[len("taehv."):]: v for k, v in sd.items()}

        # Path A: Temporal TAEHV (madebyollin/taehv: decoder.1.weight + decoder.22.bias)
        if "decoder.1.weight" in sd and "decoder.22.bias" in sd:
            from comfy.taesd.taehv import TAEHV, conv as _taehv_conv
            lat_ch = int(sd["decoder.1.weight"].shape[1])
            out_ch = int(sd["decoder.22.bias"].shape[0])
            patch_sz = max(1, int(round((out_ch / 3.0) ** 0.5)))

            init_sig = inspect.signature(TAEHV.__init__).parameters
            kw = {}
            if "latent_channels" in init_sig:
                kw["latent_channels"] = lat_ch
            if "patch_size" in init_sig:
                kw["patch_size"] = patch_sz
            if "parallel" in init_sig:
                kw["parallel"] = False
            if "latent_format" in init_sig:
                kw["latent_format"] = None
            if "show_progress_bar" in init_sig:
                kw["show_progress_bar"] = False
            tae = TAEHV(**kw)

            # Critical fix matching KJNodes tiny_vae.py: ComfyUI core TAEHV derives patch_size from
            # channel count and defaults to patch_size=1 for H3's 24 channels, leaving decoder[-1] at 3ch
            # instead of 12ch (3 * 2^2), which silently breaks load_state_dict(strict=False) -> all-black output!
            tae.patch_size = patch_sz
            if hasattr(tae, "encoder") and len(tae.encoder) > 0 and hasattr(tae.encoder[0], "out_channels"):
                if int(tae.encoder[0].in_channels) != 3 * patch_sz * patch_sz:
                    tae.encoder[0] = _taehv_conv(3 * patch_sz * patch_sz, int(tae.encoder[0].out_channels))
            if hasattr(tae, "decoder") and len(tae.decoder) > 0 and hasattr(tae.decoder[-1], "in_channels"):
                if int(tae.decoder[-1].out_channels) != out_ch:
                    tae.decoder[-1] = _taehv_conv(int(tae.decoder[-1].in_channels), out_ch)

            incompat = tae.load_state_dict(sd, strict=False)
            missing_dec = [k for k in (getattr(incompat, "missing_keys", None) or []) if str(k).startswith("decoder.")]
            if missing_dec:
                raise RuntimeError(f"TAEHV decoder keys missing after patch_size={patch_sz} patch: {missing_dec[:4]}")

            # Keep weights on CPU until decode so DiT never loses VRAM between steps
            tae.eval().to(device="cpu", dtype=self.dtype)
            self.model = tae
            self.kind = "taehv"
            self.latent_channels = lat_ch
            self.patch_size = patch_sz
            logging.info(
                "[H3-Context-Chain] Loaded TAEH3 (TAEHV, lat_ch=%d, patch_size=%d, target=%s, dtype=%s).",
                lat_ch, patch_sz, self.device, self.dtype,
            )
            del sd
            return

        # Path B: 2D flat TAESD-style tiny decoder (e.g. 96-wide 4-upsample 2D taeh3)
        flat_model, flat_ch = _build_flat_tiny_vae_decoder(sd)
        if flat_model is not None:
            flat_model.eval().to(device="cpu", dtype=self.dtype)
            self.model = flat_model
            self.kind = "flat2d"
            self.latent_channels = flat_ch or int(expected_channels)
            logging.info(
                "[H3-Context-Chain] Loaded TAEH3 (2D Flat TinyVAE, lat_ch=%d, target=%s, dtype=%s).",
                self.latent_channels, self.device, self.dtype,
            )
            del sd
            return

        sample_keys = sorted(list(sd.keys()))[:6]
        del sd
        raise RuntimeError(f"Unrecognized TAEH3 checkpoint layout (sample keys={sample_keys})")

    def decode_video_to_u8(
        self,
        x_ncthw: torch.Tensor,
        max_side: int = 1024,
        max_out_frames: int = 64,
        offload_after: bool = True,
        max_lat_budget: int = -1,
    ):
        """Decode [1, C, T_lat, H, W] -> [T_out, H', W', 3] uint8 numpy array.
        Uses small temporal chunks + GPU resize + ComfyUI malloc_graph tracking + immediate CPU offload
        so peak VRAM stays <250MB and DiT weights are never pushed into Shared GPU Memory."""
        import numpy as np
        if self.model is None or x_ncthw.ndim != 5 or int(x_ncthw.shape[2]) == 0:
            return None

        prefetch_mod = getattr(comfy, "model_prefetch", None)
        compiled_graph = False
        if (
            prefetch_mod is not None
            and hasattr(self.device, "type")
            and self.device.type == "cuda"
            and hasattr(prefetch_mod, "malloc_graph_enabled")
            and prefetch_mod.malloc_graph_enabled(self.device)
        ):
            try:
                prefetch_mod.malloc_graph_begin(self.device)
                compiled_graph = True
            except Exception:
                compiled_graph = False

        try:
            self.model.to(device=self.device, dtype=self.dtype)
            with torch.inference_mode():
                if self.kind == "taehv":
                    # TAEHV.decode_video expects [B, T, C, H, W] (NTCHW).
                    # For live preview (max_out_frames > 0), subsample latent tokens BEFORE GPU decode
                    # and use small chunks (3 latents at >=1.2MP FHD, 6 at SD) -> ~40ms & <150MB peak VRAM!
                    t_lat_orig = int(x_ncthw.shape[2])
                    x_work = x_ncthw[:1]
                    if max_out_frames > 0:
                        eff_lat_budget = (
                            max(6, min(12, int(max_out_frames)))
                            if int(max_lat_budget) < 0
                            else int(max_lat_budget)
                        )
                        if eff_lat_budget > 0 and t_lat_orig > eff_lat_budget:
                            picks_lat = np.linspace(0, t_lat_orig - 1, eff_lat_budget).round().astype(int).tolist()
                            x_work = x_work[:, :, picks_lat]
                    t_lat = int(x_work.shape[2])
                    lh, lw = int(x_work.shape[-2]), int(x_work.shape[-1])
                    px_mp = float(lh * 16 * lw * 16) / 1_000_000.0
                    chunk_lat = 3 if px_mp >= 1.20 else 6

                    use_decode_video = hasattr(self.model, "decode_video") and callable(self.model.decode_video)
                    kw = {}
                    if use_decode_video:
                        sig = inspect.signature(self.model.decode_video).parameters
                        if "parallel" in sig:
                            kw["parallel"] = False
                        if "show_progress_bar" in sig:
                            kw["show_progress_bar"] = False

                    chunks_u8 = []
                    for pos in range(0, t_lat, chunk_lat):
                        end = min(t_lat, pos + chunk_lat)
                        ctx_start = max(0, pos - 1) if pos > 0 else 0
                        x_sub = x_work[:, :, ctx_start:end].movedim(1, 2).contiguous().to(
                            device=self.device, dtype=self.dtype
                        )
                        out_sub = self.model.decode_video(x_sub, **kw) if use_decode_video else self.model.decode(x_sub)
                        del x_sub
                        sub_u8 = _normalize_taeh3_output_to_u8(out_sub, max_side=max_side, max_out_frames=0)
                        del out_sub
                        if sub_u8 is None or sub_u8.shape[0] == 0:
                            return None
                        if ctx_start < pos:
                            ctx_len = int(end - ctx_start)
                            trim_f = max(1, int(round(sub_u8.shape[0] / float(max(1, ctx_len)))))
                            if sub_u8.shape[0] > trim_f:
                                sub_u8 = sub_u8[trim_f:]
                        chunks_u8.append(sub_u8)

                    if not chunks_u8:
                        return None
                    frames = np.concatenate(chunks_u8, axis=0) if len(chunks_u8) > 1 else chunks_u8[0]
                    if max_out_frames > 0 and frames.shape[0] > max_out_frames:
                        picks = np.linspace(0, frames.shape[0] - 1, max_out_frames).round().astype(int).tolist()
                        frames = np.ascontiguousarray(frames[picks])
                    return frames

                # flat2d: subsample BEFORE GPU upload, decode in small 4-frame chunks
                t_lat = int(x_ncthw.shape[2])
                if max_out_frames > 0 and t_lat > max_out_frames:
                    picks = np.linspace(0, t_lat - 1, max_out_frames).round().astype(int).tolist()
                    x_sel = x_ncthw[0, :, picks]  # [C, T_sel, H, W]
                else:
                    x_sel = x_ncthw[0]  # [C, T_lat, H, W]
                x_tchw = x_sel.movedim(0, 1).contiguous()  # [T, C, H, W]
                chunks = []
                for pos in range(0, int(x_tchw.shape[0]), 4):
                    sub = x_tchw[pos : pos + 4].to(device=self.device, dtype=self.dtype)
                    dec = self.model(sub)  # [chunk, 3, H*16, W*16] in [0, 1]
                    del sub
                    chunks.append(_tensor_tchw_to_u8_resized(dec, max_side=max_side))
                    del dec
                if not chunks:
                    return None
                frames = np.concatenate(chunks, axis=0) if len(chunks) > 1 else chunks[0]
                if int(frames[0].max()) < 4 and int(frames[-1].max()) < 4 and int(frames.max()) < 4:
                    logging.warning("[H3-Context-Chain] TAEH3 (2D) decoded black frames; falling back.")
                    return None
                return frames
        finally:
            if offload_after and self.model is not None:
                try:
                    self.model.to("cpu")
                except Exception:
                    pass
            if compiled_graph:
                try:
                    prefetch_mod.malloc_graph_end()
                except Exception:
                    pass

    def close(self):
        if self.model is not None:
            try:
                self.model.to("cpu")
            except Exception:
                pass
            del self.model
            self.model = None


def _tensor_tchw_to_u8_resized(t_tchw: torch.Tensor, max_side: int = 1024, shift_from_neg1: bool = False):
    """Fast sync-free GPU/CPU 32-frame chunked resize + [0,1]->uint8 + NHWC numpy conversion."""
    import numpy as np
    t, _, h, w = [int(x) for x in t_tchw.shape]
    long_side = max(h, w)
    if max_side > 0 and long_side > max_side:
        scale = float(max_side) / float(long_side)
        nw = max(16, int(round(w * scale / 2.0)) * 2)
        nh = max(16, int(round(h * scale / 2.0)) * 2)
    else:
        nw = max(2, w & ~1)
        nh = max(2, h & ~1)
    need_resize = (nw != w) or (nh != h)

    out_np = np.empty((t, nh, nw, 3), dtype=np.uint8)
    chunk_sz = 32
    with torch.inference_mode():
        for pos in range(0, t, chunk_sz):
            end = min(t, pos + chunk_sz)
            sub = t_tchw[pos:end].detach().to(dtype=torch.float32, copy=True)
            torch.nan_to_num_(sub, nan=0.0, posinf=1.0, neginf=0.0)
            if shift_from_neg1:
                sub.add_(1.0).mul_(0.5)
            if need_resize:
                sub = torch.nn.functional.interpolate(
                    sub, size=(nh, nw), mode="bilinear", align_corners=False, antialias=True
                )
            sub.clamp_(0.0, 1.0).mul_(255.0).round_()
            out_np[pos:end] = sub.to(torch.uint8).permute(0, 2, 3, 1).contiguous().cpu().numpy()
            del sub
    return out_np


def _normalize_taeh3_output_to_u8(out: torch.Tensor, max_side: int = 1024, max_out_frames: int = 0):
    """Convert TAEH3 decoded tensor (on GPU or CPU) to [T, H, W, 3] uint8 with zero full-clip float32 copies."""
    import numpy as np
    if not isinstance(out, torch.Tensor) or out.numel() == 0:
        return None
    t = out
    if t.ndim == 5:
        if t.shape[1] == 3 and t.shape[-1] != 3:
            # [B, 3, T, H, W] -> [T, 3, H, W]
            t = t[0].permute(1, 0, 2, 3)
        elif t.shape[2] == 3 and t.shape[-1] != 3:
            # [B, T, 3, H, W] -> [T, 3, H, W]
            t = t[0]
        elif t.shape[-1] == 3:
            # [B, T, H, W, 3] -> [T, 3, H, W]
            t = t[0].permute(0, 3, 1, 2)
        else:
            t = t[0]
    elif t.ndim == 4:
        if t.shape[-1] == 3 and t.shape[1] != 3:
            t = t.permute(0, 3, 1, 2)
    if t.ndim != 4 or int(t.shape[0]) == 0 or int(t.shape[1]) != 3:
        return None

    n_tot = int(t.shape[0])
    if max_out_frames > 0 and n_tot > max_out_frames:
        picks = np.linspace(0, n_tot - 1, max_out_frames).round().astype(int).tolist()
        t = t[picks]
        n_tot = int(t.shape[0])

    # Probe range on at most 4 evenly-spaced frames (avoids full-clip GPU scans & copies!)
    with torch.inference_mode():
        probe_idx = sorted({0, n_tot // 3, (2 * n_tot) // 3, n_tot - 1})
        sample = t[probe_idx].detach().to(dtype=torch.float32, copy=True)
        torch.nan_to_num_(sample, nan=0.0, posinf=1.0, neginf=0.0)
        vmin = float(sample.min().item())
        vmax = float(sample.max().item())
        del sample
        if vmax - vmin < 1e-4 and vmax < 0.02:
            full_max = float(t.detach().max().item())
            if not math.isfinite(full_max) or full_max < 0.02:
                logging.warning("[H3-Context-Chain] TAEH3 decoded flat/black output (min=%.4f, max=%.4f); falling back.", vmin, vmax)
                return None
            vmax = full_max
        shift_neg1 = (vmin < -0.4 and vmax <= 1.25)
        frames = _tensor_tchw_to_u8_resized(t, max_side=max_side, shift_from_neg1=shift_neg1)

    if int(frames[0].max()) < 4 and int(frames[-1].max()) < 4 and int(frames.max()) < 4:
        logging.warning("[H3-Context-Chain] TAEH3 uint8 frames are all black; falling back.")
        return None
    return frames


def _decode_video_with_taeh3(v_lat_cpu: torch.Tensor, taeh3_path: str, max_side: int = 1024):
    """Decode [1, 24, T_lat, H, W] video latent using TAEH3 tiny autoencoder (low VRAM, fast)."""
    dec = None
    try:
        dec = _H3TinyVAEDecoder(taeh3_path, expected_channels=int(v_lat_cpu.shape[1]))
        return dec.decode_video_to_u8(v_lat_cpu, max_side=max_side, max_out_frames=0)
    except Exception as e:
        logging.warning("[H3-Context-Chain] TAEH3 decode failed (%s); falling back to Latent2RGB.", e)
        return None
    finally:
        if dec is not None:
            dec.close()
        gc.collect()
        _maybe_soft_empty_cache(force=False)


def _decode_video_latent2rgb(v_lat_cpu: torch.Tensor, max_side: int = 1024, latent_format=None, max_out_frames: int = 0):
    """Instant, zero-VRAM Latent2RGB preview projection for [1, C, T_lat, H, W]."""
    import numpy as np
    with torch.inference_mode():
        x0 = v_lat_cpu[:1].detach().to(device="cpu", dtype=torch.float32)
        lf = latent_format
        if lf is None:
            try:
                from comfy import latent_formats as _comfy_lf
                lf = _comfy_lf.MiniMaxH3Video()
            except Exception:
                lf = None

        if lf is not None:
            reshape_fn = getattr(lf, "latent_rgb_factors_reshape", None)
            if callable(reshape_fn):
                try:
                    x0 = reshape_fn(x0)
                except Exception:
                    pass

        lat = x0[0]  # [C, T, H, W]
        c, t_lat, lh, lw = lat.shape
        factors = None
        bias = None
        if lf is not None:
            raw_f = getattr(lf, "latent_rgb_factors", None)
            raw_b = getattr(lf, "latent_rgb_factors_bias", None)
            if raw_f is not None:
                factors = torch.tensor(raw_f, dtype=torch.float32)
            if raw_b is not None:
                bias = torch.tensor(raw_b, dtype=torch.float32)

        if factors is None or factors.shape[0] != c:
            g = torch.Generator().manual_seed(42)
            factors = torch.randn((c, 3), generator=g, dtype=torch.float32) * (1.0 / max(1.0, math.sqrt(float(c))))
            bias = None

        rgb = torch.einsum("cthw,ck->thwk", lat, factors)
        if bias is not None and bias.numel() == 3:
            rgb = rgb + bias.view(1, 1, 1, 3)
        rgb = ((rgb + 1.0) * 0.5).clamp_(0.0, 1.0)

        tgt_w = lw * 16
        tgt_h = lh * 16
        scale = min(1.0, float(max_side) / float(max(1, tgt_w, tgt_h)))
        nw = max(16, int(round(tgt_w * scale / 2.0)) * 2)
        nh = max(16, int(round(tgt_h * scale / 2.0)) * 2)
        rgb_up = torch.nn.functional.interpolate(
            rgb.permute(0, 3, 1, 2), size=(nh, nw), mode="bilinear", align_corners=False
        ).permute(0, 2, 3, 1)
        lat_u8 = rgb_up.clamp_(0.0, 1.0).mul_(255.0).round_().to(torch.uint8).numpy()

        if max_out_frames > 0:
            if t_lat > max_out_frames:
                picks = np.linspace(0, t_lat - 1, max_out_frames).round().astype(int).tolist()
                return lat_u8[picks]
            return lat_u8

        reps = _h3_latent_frame_repeats(t_lat)
        total_f = sum(reps)
        out = np.empty((total_f, nh, nw, 3), dtype=np.uint8)
        cursor = 0
        for idx, r in enumerate(reps):
            out[cursor : cursor + r] = lat_u8[idx]
            cursor += r
        return out


def _decode_resume_audio_preview(a_lat_cpu, node_id):
    """Decode completed Pass 1 audio latent using the remembered Audio VAE weakref (if alive)."""
    if not isinstance(a_lat_cpu, torch.Tensor) or a_lat_cpu.numel() == 0:
        return None
    vae_audio = _get_remembered_audio_vae(node_id)
    if vae_audio is None:
        return None
    try:
        with torch.inference_mode():
            if "VAEDecodeAudio" in getattr(nodes, "NODE_CLASS_MAPPINGS", {}):
                (audio_out,) = _call_comfy_node("VAEDecodeAudio", samples={"samples": a_lat_cpu}, vae=vae_audio)
            else:
                wf = vae_audio.decode(a_lat_cpu)
                sr = int(getattr(vae_audio, "audio_sample_rate_output", None) or getattr(vae_audio, "audio_sample_rate", 32000) or 32000)
                audio_out = wf if isinstance(wf, dict) else {"waveform": wf, "sample_rate": sr}
        return _sanitize_audio(audio_out)
    except Exception as e:
        logging.warning("[H3-Context-Chain] Resume preview audio decode skipped: %s", e)
        return None


def _audio_dict_to_stereo_np(audio_dict):
    """Convert ComfyUI AUDIO dict or (np_array, sr) tuple into ([2, L] float32 contiguous, sr)."""
    import numpy as np
    if audio_dict is None:
        return None, 32000
    if isinstance(audio_dict, tuple) and len(audio_dict) == 2 and isinstance(audio_dict[0], np.ndarray):
        arr, sr = audio_dict
        if arr.ndim == 1:
            arr = np.stack([arr, arr], axis=0)
        elif arr.shape[0] == 1:
            arr = np.repeat(arr, 2, axis=0)
        elif arr.shape[0] > 2:
            arr = arr[:2]
        if arr.shape[-1] > 0 and int(sr) > 0:
            return np.ascontiguousarray(np.clip(arr, -1.0, 1.0), dtype=np.float32), int(sr)
        return None, 32000
    if isinstance(audio_dict, dict) and isinstance(audio_dict.get("waveform"), torch.Tensor):
        wf = audio_dict["waveform"].detach().to(device="cpu", dtype=torch.float32)
        if wf.ndim == 3:
            wf = wf[0]
        elif wf.ndim == 1:
            wf = wf.unsqueeze(0)
        if wf.shape[0] == 1:
            wf = wf.repeat(2, 1)
        elif wf.shape[0] > 2:
            wf = wf[:2]
        aud_sr = int(audio_dict.get("sample_rate", 32000) or 32000)
        if wf.shape[-1] > 0 and aud_sr > 0:
            return np.ascontiguousarray(wf.clamp(-1.0, 1.0).numpy(), dtype=np.float32), aud_sr
    return None, 32000


def _mux_aac_pyav(container, av, astream, aud_np, aud_sr: int):
    """Mux [2, L] float32 audio into an open PyAV MP4 container (KJ single-frame + chunked fallback)."""
    import numpy as np
    try:
        af = av.AudioFrame.from_ndarray(np.ascontiguousarray(aud_np, dtype=np.float32), format="fltp", layout="stereo")
        af.sample_rate = int(aud_sr)
        af.pts = 0
        for pkt in astream.encode(af):
            container.mux(pkt)
        for pkt in astream.encode(None):
            container.mux(pkt)
        return
    except Exception:
        pass
    chunk_s = 4096
    total_s = int(aud_np.shape[1])
    pts = 0
    for pos in range(0, total_s, chunk_s):
        seg = np.ascontiguousarray(aud_np[:, pos : pos + chunk_s], dtype=np.float32)
        af = av.AudioFrame.from_ndarray(seg, format="fltp", layout="stereo")
        af.sample_rate = int(aud_sr)
        af.pts = pts
        pts += seg.shape[1]
        for pkt in astream.encode(af):
            container.mux(pkt)
    for pkt in astream.encode(None):
        container.mux(pkt)


def _encode_preview_mp4_bytes(frames_u8, fps, audio_dict=None, crf: str = "25", cancel_fn=None):
    """Encode [T, H, W, 3] uint8 frames + optional audio into an in-memory fragmented H.264+AAC MP4.
    Matches KJNodes preview_override_node.py: zero disk I/O, instant browser decode, exact A/V sync."""
    import numpy as np
    if not isinstance(frames_u8, np.ndarray) or frames_u8.ndim != 4 or frames_u8.shape[0] == 0:
        return None, False, float(FPS)
    t, h, w, _ = frames_u8.shape
    out_w, out_h = int(w) & ~1, int(h) & ~1
    if out_w < 2 or out_h < 2:
        return None, False, float(FPS)
    if out_w != w or out_h != h:
        frames_u8 = frames_u8[:, :out_h, :out_w, :]

    aud_np, aud_sr = _audio_dict_to_stereo_np(audio_dict)
    has_audio = False

    if aud_np is not None and t > 1:
        fps_rate = fractions.Fraction(int(t) * int(aud_sr), int(aud_np.shape[1])).limit_denominator(1000)
        if fps_rate <= 0:
            fps_rate = fractions.Fraction(max(1, int(round(float(fps)))), 1)
    elif isinstance(fps, fractions.Fraction):
        fps_rate = fps
    else:
        fps_rate = fractions.Fraction(max(1, int(round(float(fps)))), 1)

    try:
        import av
        buf = io.BytesIO()
        try:
            container = av.open(
                buf,
                mode="w",
                format="mp4",
                options={"movflags": "frag_keyframe+empty_moov+default_base_moof"},
            )
        except TypeError:
            container = av.open(buf, mode="w", format="mp4")
        try:
            vstream = container.add_stream("libx264", rate=fps_rate)
            vstream.width = out_w
            vstream.height = out_h
            vstream.pix_fmt = "yuv420p"
            vstream.options = {"preset": "ultrafast", "tune": "zerolatency", "crf": str(crf), "threads": "1"}

            astream = None
            if aud_np is not None:
                try:
                    astream = container.add_stream("aac", rate=int(aud_sr), layout="stereo")
                    has_audio = True
                except TypeError:
                    try:
                        astream = container.add_stream("aac", rate=int(aud_sr))
                        astream.layout = "stereo"
                        has_audio = True
                    except Exception:
                        astream = None
                        has_audio = False
                except Exception:
                    astream = None
                    has_audio = False

            if frames_u8.dtype != np.uint8 or not frames_u8.flags["C_CONTIGUOUS"]:
                frames_u8 = np.ascontiguousarray(frames_u8, dtype=np.uint8)
            for i in range(t):
                if (i & 7) == 0 and callable(cancel_fn) and cancel_fn():
                    return None, False, float(fps_rate)
                rgb = frames_u8[i]
                vf = av.VideoFrame.from_ndarray(rgb, format="rgb24")
                if hasattr(vf, "reformat"):
                    vf = vf.reformat(format="yuv420p")
                vf.pts = i
                for pkt in vstream.encode(vf):
                    container.mux(pkt)
            for pkt in vstream.encode(None):
                container.mux(pkt)

            if astream is not None and aud_np is not None:
                _mux_aac_pyav(container, av, astream, aud_np, aud_sr)
        finally:
            container.close()
        raw = buf.getvalue()
        if raw:
            return raw, has_audio, float(fps_rate)
    except Exception as e:
        logging.info("[H3-Context-Chain] PyAV in-memory preview mux fallback (%s).", e)
    return None, False, float(fps_rate)


def _write_preview_mp4(frames_u8, fps: float, audio_dict, out_path: str):
    """Mux [T, H, W, 3] uint8 frames + optional audio_dict into an H.264 MP4 file."""
    import numpy as np
    t, h, w, _ = frames_u8.shape
    tmp_mp4 = f"{out_path}.tmp.{os.getpid()}.mp4"

    mp4_bytes, has_audio, _ = _encode_preview_mp4_bytes(frames_u8, fps, audio_dict=audio_dict, crf="23")
    if mp4_bytes:
        with open(tmp_mp4, "wb") as f:
            f.write(mp4_bytes)
        os.replace(tmp_mp4, out_path)
        return True, has_audio

    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError("Neither PyAV (av) nor ffmpeg is available to encode preview MP4.")

    aud_np, aud_sr = _audio_dict_to_stereo_np(audio_dict)
    has_audio = False
    tmp_wav = None
    try:
        cmd = [
            ffmpeg_bin, "-y", "-hide_banner", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(int(round(fps))),
            "-i", "pipe:0",
        ]
        if aud_np is not None:
            tmp_wav = f"{out_path}.tmp.{os.getpid()}.wav"
            pcm16 = (np.clip(aud_np.T, -1.0, 1.0) * 32767.0).astype("<i2")
            with wave.open(tmp_wav, "wb") as wf_out:
                wf_out.setnchannels(2)
                wf_out.setsampwidth(2)
                wf_out.setframerate(aud_sr)
                wf_out.writeframes(pcm16.tobytes())
            cmd.extend(["-i", tmp_wav])
            has_audio = True
        cmd.extend(["-c:v", "libx264", "-preset", "ultrafast", "-tune", "zerolatency", "-crf", "23", "-pix_fmt", "yuv420p", "-threads", "4"])
        if has_audio:
            cmd.extend(["-c:a", "aac", "-b:a", "128k", "-shortest"])
        cmd.extend(["-movflags", "+faststart", tmp_mp4])

        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        try:
            for pos in range(0, t, 32):
                proc.stdin.write(frames_u8[pos : pos + 32].tobytes())
            proc.stdin.close()
        except Exception:
            pass
        _, err = proc.communicate(timeout=120)
        if proc.returncode != 0:
            raise RuntimeError(f"ffmpeg failed ({proc.returncode}): {err.decode('utf-8', 'ignore')[:200]}")
        os.replace(tmp_mp4, out_path)
        return True, has_audio
    finally:
        for tp in (tmp_mp4, tmp_wav):
            if tp and os.path.isfile(tp):
                try:
                    os.remove(tp)
                except Exception:
                    pass


def _calc_audio_range_for_lat_window(s_lat: int, e_lat: int, total_lat: int, total_aud: int):
    if total_aud <= 0 or e_lat <= s_lat:
        return 0, 0
    s_blk = int(s_lat) // 5
    e_blk = max(0, (int(e_lat) - 2) // 5)
    s_frame = s_blk * 17
    e_frame = e_blk * 17 + 5
    s_aud = min(int(total_aud), max(0, int(round(s_frame * AUDIO_LATENT_FPS / FPS))))
    if int(e_lat) >= int(total_lat):
        e_aud = int(total_aud)
    else:
        e_aud = min(int(total_aud), max(s_aud + 1, int(round(e_frame * AUDIO_LATENT_FPS / FPS))))
    return s_aud, e_aud


def _build_resume_preview_sync(node_id, scope: str = "latest"):
    """Build (or return cached) preview MP4 from saved resume checkpoint.
    Supports per-window preview ('w1', 'w2', ..., 'latest') as well as full completed ('all')."""
    meta = _read_resume_meta(node_id)
    if meta is None:
        return {"ok": False, "error": "No saved resume checkpoint found."}

    ckpt = _load_resume_checkpoint(node_id)
    if ckpt is None:
        return {"ok": False, "error": "Failed to read saved resume checkpoint."}

    stage = str(ckpt.get("stage", ""))
    total_lat = int(ckpt.get("total_lat", 0) or 0)
    is_p2 = stage == "pass2_ccw" and isinstance(ckpt.get("p2_out_v"), torch.Tensor)

    if is_p2:
        v_full = ckpt["p2_out_v"]
        win_list = [tuple(x) for x in (ckpt.get("p2_windows") or [])]
        completed_cnt = int(ckpt.get("p2_completed", 0) or 0)
        done_lat = int(ckpt.get("p2_prev_e_lat", 0) or v_full.shape[2])
        pass_tag = "P2"
    elif isinstance(ckpt.get("p1_out_v"), torch.Tensor):
        v_full = ckpt["p1_out_v"]
        win_list = [tuple(x) for x in (ckpt.get("p1_windows") or [])]
        if stage == "pass1_done":
            completed_cnt = len(win_list) if win_list else int(ckpt.get("p1_completed", 1) or 1)
            done_lat = int(v_full.shape[2])
        else:
            completed_cnt = int(ckpt.get("p1_completed", 0) or 0)
            done_lat = int(ckpt.get("p1_prev_e_lat", 0) or v_full.shape[2])
        pass_tag = "P1"
    else:
        return {"ok": False, "error": "Checkpoint contains no video latent."}

    total_wins = max(1, len(win_list))
    completed_cnt = max(1, min(total_wins, completed_cnt if completed_cnt > 0 else 1))
    done_lat = max(1, min(int(v_full.shape[2]), done_lat))

    req_scope = _sanitize_preview_scope(scope)
    if req_scope == "latest":
        eff_scope = f"w{completed_cnt}" if win_list else "all"
    elif req_scope.startswith("w"):
        w_num = max(1, min(completed_cnt, int(req_scope[1:])))
        eff_scope = f"w{w_num}" if win_list else "all"
    else:
        eff_scope = "all"

    prev_mp4, prev_meta_path = _resume_preview_paths(node_id, eff_scope)
    ckpt_ts = meta.get("updated_at")
    has_audio_vae = _get_remembered_audio_vae(node_id) is not None
    taeh3_path = _find_taeh3_path()

    if os.path.isfile(prev_mp4) and os.path.isfile(prev_meta_path):
        try:
            with open(prev_meta_path, "r", encoding="utf-8") as f:
                cached = json.load(f)
            if (
                cached.get("updated_at") == ckpt_ts
                and cached.get("scope") == eff_scope
                and int(cached.get("format_rev", 0)) >= 4
                and bool(cached.get("has_audio")) == bool(has_audio_vae and cached.get("audio_present", True))
                and bool(cached.get("used_taeh3")) == bool(taeh3_path is not None)
            ):
                del ckpt, v_full
                return cached
        except Exception:
            pass

    if eff_scope.startswith("w") and win_list:
        w_idx = max(0, min(completed_cnt - 1, int(eff_scope[1:]) - 1))
        s_lat, e_lat = int(win_list[w_idx][0]), int(win_list[w_idx][1])
        s_lat = max(0, min(int(v_full.shape[2]) - 1, s_lat))
        e_lat = max(s_lat + 1, min(done_lat, int(v_full.shape[2]), e_lat))
        stage_label = f"{pass_tag} W{w_idx + 1}/{total_wins}"
    else:
        w_idx = -1
        s_lat, e_lat = 0, done_lat
        stage_label = f"{pass_tag} All (W1–W{completed_cnt}/{total_wins})"

    v_slice = v_full[:, :, s_lat:e_lat].detach().to("cpu")

    frames_u8 = None
    decoder_label = "Latent2RGB"
    used_taeh3 = False
    if taeh3_path is not None:
        try:
            frames_u8 = _decode_video_with_taeh3(v_slice, taeh3_path, max_side=1024)
            if frames_u8 is not None and frames_u8.shape[0] > 0:
                decoder_label = "TAEH3"
                used_taeh3 = True
        except Exception as e:
            logging.warning("[H3-Context-Chain] TAEH3 preview decode failed (%s); falling back to Latent2RGB.", e)
            frames_u8 = None

    if frames_u8 is None or frames_u8.shape[0] == 0:
        frames_u8 = _decode_video_latent2rgb(v_slice, max_side=1024)
        decoder_label = "Latent2RGB"
        used_taeh3 = False

    a_full = ckpt.get("p1_out_a")
    audio_present = isinstance(a_full, torch.Tensor) and a_full.numel() > 0
    audio_dict = None
    if audio_present:
        total_aud = int(a_full.shape[-1])
        ref_total_lat = total_lat or int(v_full.shape[2])
        if eff_scope.startswith("w"):
            s_aud, e_aud = _calc_audio_range_for_lat_window(s_lat, e_lat, ref_total_lat, total_aud)
        else:
            s_aud = 0
            if stage == "pass1_ccw":
                e_aud = int(ckpt.get("p1_prev_e_aud", 0) or _calc_audio_end_for_lat(done_lat, ref_total_lat, total_aud))
            else:
                e_aud = _calc_audio_end_for_lat(done_lat, ref_total_lat, total_aud)
            e_aud = max(1, min(total_aud, e_aud))
        if e_aud > s_aud:
            a_slice = a_full[:, :, :, s_aud:e_aud].detach().to("cpu")
            audio_dict = _decode_resume_audio_preview(a_slice, node_id)
            del a_slice

    del ckpt, v_full, v_slice
    gc.collect()

    ok_mux, has_audio = _write_preview_mp4(frames_u8, float(FPS), audio_dict, prev_mp4)
    n_frames = int(frames_u8.shape[0])
    pv_h, pv_w = int(frames_u8.shape[1]), int(frames_u8.shape[2])
    del frames_u8, audio_dict
    gc.collect()

    result = {
        "ok": bool(ok_mux),
        "format_rev": 4,
        "updated_at": ckpt_ts,
        "scope": eff_scope,
        "window_index": int(w_idx),
        "completed_windows": int(completed_cnt),
        "total_windows": int(total_wins),
        "pass_tag": pass_tag,
        "video_decoder": decoder_label,
        "used_taeh3": bool(used_taeh3),
        "has_audio": bool(has_audio),
        "audio_present": bool(audio_present),
        "frames": n_frames,
        "fps": float(FPS),
        "duration_sec": round(n_frames / float(FPS), 2),
        "width": pv_w,
        "height": pv_h,
        "stage_label": stage_label,
    }
    try:
        with open(prev_meta_path, "w", encoding="utf-8", newline="\n") as f:
            json.dump(result, f, ensure_ascii=False)
    except Exception:
        pass
    return result


_H3CC_LIVE_SEQ = 0
_H3CC_LIVE_PREVIEW_ENABLED = {}
_H3CC_LIVE_PREVIEW_FPS_MODE = {}


def _set_live_preview_enabled(node_id, enabled: bool):
    key = _sanitize_resume_node_id(node_id)
    _H3CC_LIVE_PREVIEW_ENABLED[key] = bool(enabled)


def _init_live_preview_enabled_default(node_id, default_enabled: bool):
    key = _sanitize_resume_node_id(node_id)
    if key not in _H3CC_LIVE_PREVIEW_ENABLED:
        _H3CC_LIVE_PREVIEW_ENABLED[key] = bool(default_enabled)


def _is_live_preview_enabled(node_id, default: bool = True) -> bool:
    if node_id is None:
        return False
    key = _sanitize_resume_node_id(node_id)
    return bool(_H3CC_LIVE_PREVIEW_ENABLED.get(key, default))


def _normalize_live_preview_fps_mode(mode) -> str:
    s = str(mode if mode is not None else "fast").strip().lower()
    return "12fps" if s in ("12fps", "12", "smooth", "true", "1") else "fast"


def _set_live_preview_fps_mode(node_id, mode):
    key = _sanitize_resume_node_id(node_id)
    _H3CC_LIVE_PREVIEW_FPS_MODE[key] = _normalize_live_preview_fps_mode(mode)


def _get_live_preview_fps_mode(node_id, default: str = "fast") -> str:
    if node_id is None:
        return _normalize_live_preview_fps_mode(default)
    key = _sanitize_resume_node_id(node_id)
    return _H3CC_LIVE_PREVIEW_FPS_MODE.get(key, _normalize_live_preview_fps_mode(default))


def _next_live_preview_seq() -> int:
    global _H3CC_LIVE_SEQ
    _H3CC_LIVE_SEQ += 1
    return _H3CC_LIVE_SEQ


def _suppressed_native_preview_image(self_, preview_format, x0):
    return None


class _SuppressNativePreview:
    """Suppress ComfyUI & custom-node LatentPreviewer.decode_latent_to_preview_image while our
    built-in loop preview is active (exact same mechanism as KJNodes preview_override_node.py)."""

    def __init__(self):
        self._prev = []

    def __enter__(self):
        try:
            import latent_preview as _lp
            base = getattr(_lp, "LatentPreviewer", None)
            if base is not None:
                targets = [base]
                stack = list(base.__subclasses__())
                while stack:
                    cls = stack.pop()
                    targets.append(cls)
                    stack.extend(cls.__subclasses__())
                for cls in targets:
                    if "decode_latent_to_preview_image" in cls.__dict__:
                        self._prev.append((cls, cls.__dict__["decode_latent_to_preview_image"]))
                        cls.decode_latent_to_preview_image = _suppressed_native_preview_image
        except Exception:
            pass
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        for cls, prev_fn in self._prev:
            try:
                cls.decode_latent_to_preview_image = prev_fn
            except Exception:
                pass
        self._prev.clear()
        return False


class _H3CCAsyncPreviewEncoder:
    """Latest-wins background encoder thread: drops stale queued steps so the GPU sampler never stalls,
    and cleanly absorbs ComfyUI InterruptProcessingException (BaseException) on queue cancellation."""

    _STOP = object()

    def __init__(self):
        self.q = queue.Queue(maxsize=1)
        self._cancelled = threading.Event()
        self.thread = threading.Thread(target=self._run, name="h3cc_preview_encoder", daemon=True)
        self.thread.start()

    def is_cancelled(self) -> bool:
        return self._cancelled.is_set() or _is_processing_interrupted()

    def submit(self, fn) -> bool:
        if self.is_cancelled():
            return False
        try:
            self.q.get_nowait()
        except queue.Empty:
            pass
        try:
            self.q.put_nowait(fn)
            return True
        except queue.Full:
            return False

    def _run(self):
        while True:
            item = self.q.get()
            if item is self._STOP:
                return
            if self.is_cancelled():
                continue
            try:
                item()
            except BaseException as e:
                if _is_interrupt_exc(e):
                    continue
                if isinstance(e, Exception):
                    logging.warning("[H3-Context-Chain] Async preview encoder error: %s", e)
                else:
                    raise

    def shutdown(self, drain_timeout: float = 1.5):
        if _is_processing_interrupted():
            self._cancelled.set()
            drain_timeout = min(drain_timeout, 0.25)
            try:
                self.q.get_nowait()
            except queue.Empty:
                pass
        try:
            self.q.put(self._STOP, timeout=drain_timeout)
        except queue.Full:
            try:
                self.q.get_nowait()
                self.q.put_nowait(self._STOP)
            except Exception:
                pass
        self.thread.join(timeout=drain_timeout)


def _normalize_packed_x0_video(x0, latent_shapes):
    """Unpack video latent [B, C, T, H, W] from NestedTensor or ComfyUI 3D packed [B, 1, N] tensor."""
    if isinstance(x0, comfy.nested_tensor.NestedTensor):
        parts = x0.unbind()
        return parts[0] if len(parts) > 0 else None
    if isinstance(x0, (list, tuple)) and len(x0) > 0:
        return x0[0]
    if isinstance(x0, torch.Tensor):
        if x0.ndim == 5:
            return x0
        if latent_shapes and len(latent_shapes) > 0:
            target = latent_shapes[0]
            if x0.ndim == 3 and len(target) >= 3:
                cut = 1
                for d in target[1:]:
                    cut *= int(d)
                if int(x0.shape[-1]) >= cut:
                    return x0[:, :, :cut].reshape([int(x0.shape[0])] + [int(d) for d in target[1:]])
            unpack_fn = getattr(comfy.utils, "unpack_latents", None)
            if callable(unpack_fn):
                try:
                    unpacked = unpack_fn(x0, latent_shapes)
                    if isinstance(unpacked, (list, tuple)) and len(unpacked) > 0:
                        return unpacked[0]
                except Exception:
                    pass
    return None


def _extract_packed_x0_audio(x0, latent_shapes):
    """Unpack audio latent [B, 32, 2, T_a] from NestedTensor or ComfyUI 3D packed [B, 1, N] tensor."""
    if isinstance(x0, comfy.nested_tensor.NestedTensor):
        parts = x0.unbind()
        return parts[1] if len(parts) > 1 else None
    if isinstance(x0, (list, tuple)) and len(x0) > 1:
        return x0[1]
    if isinstance(x0, torch.Tensor) and x0.ndim == 3 and latent_shapes and len(latent_shapes) >= 2:
        unpack_fn = getattr(comfy.utils, "unpack_latents", None)
        if callable(unpack_fn):
            try:
                return unpack_fn(x0, latent_shapes)[-1]
            except Exception:
                pass
        try:
            v_cut = 1
            for d in latent_shapes[0][1:]:
                v_cut *= int(d)
            a_shape = [int(x0.shape[0])] + [int(d) for d in latent_shapes[-1][1:]]
            a_cut = 1
            for d in a_shape[1:]:
                a_cut *= int(d)
            if int(x0.shape[-1]) >= v_cut + a_cut:
                return x0[:, :, v_cut : v_cut + a_cut].reshape(a_shape)
        except Exception:
            pass
    return None


def _send_h3cc_live_preview(
    node_id,
    seq: int,
    step: int,
    total_steps: int,
    decoder: str,
    has_audio: bool,
    frames: int,
    fps: float,
    duration_sec: float,
    elapsed_ms: int,
    label: str = "",
    video_b64: str = "",
):
    if PromptServer is None or getattr(PromptServer, "instance", None) is None:
        return
    try:
        payload = {
            "node_id": str(node_id) if node_id is not None else "",
            "seq": int(seq),
            "step": int(step),
            "total_steps": int(total_steps),
            "decoder": str(decoder),
            "has_audio": bool(has_audio),
            "frames": int(frames),
            "fps": float(fps),
            "duration_sec": float(duration_sec),
            "elapsed_ms": int(elapsed_ms),
            "label": str(label),
            "mime": "video/mp4",
        }
        if video_b64:
            payload["video_b64"] = video_b64
        client_id = getattr(PromptServer.instance, "client_id", None)
        if client_id is not None:
            PromptServer.instance.send_sync("h3cc_live_preview", payload, client_id)
        else:
            PromptServer.instance.send_sync("h3cc_live_preview", payload)
    except Exception:
        pass


def _get_audio_vae_device(vae_audio):
    """Inspect vae_audio.first_stage_model device without triggering any model load."""
    fsm = getattr(vae_audio, "first_stage_model", None)
    if fsm is not None and hasattr(fsm, "parameters"):
        try:
            p = next(fsm.parameters(), None)
            if p is not None:
                return p.device
        except Exception:
            pass
    return torch.device("cpu")


def _decode_audio_vae_non_evicting(
    vae_audio,
    a_latent: torch.Tensor,
    audio_scale: float = 1.0,
    prefer_gpu: bool = True,
    allow_cpu_fallback: bool = False,
):
    """Decode audio latent [1, 32, 2, T_a] -> (stereo float32 np [2, L], sample_rate) WITHOUT calling
    comfy.model_management.load_models_gpu (so MiniMax-H3 DiT is NEVER evicted from VRAM).
    Temporarily runs the lightweight Audio VAE on GPU (~10ms) inside malloc_graph and restores its
    original device immediately — avoiding 100%-CPU Conv1d contention with Dynamic VRAM streaming."""
    if _is_processing_interrupted():
        return None
    if vae_audio is None or not isinstance(a_latent, torch.Tensor) or a_latent.numel() == 0:
        return None
    aud_sr = int(
        getattr(vae_audio, "audio_sample_rate_output", None)
        or getattr(vae_audio, "audio_sample_rate", 32000)
        or 32000
    )
    if aud_sr <= 0:
        return None

    fsm = getattr(vae_audio, "first_stage_model", None)
    if fsm is not None and hasattr(fsm, "decode") and hasattr(vae_audio, "process_output"):
        first_p = next(fsm.parameters(), None)
        orig_dev = first_p.device if first_p is not None else torch.device("cpu")
        p_dtype = first_p.dtype if first_p is not None else torch.float32
        gpu_dev = comfy.model_management.get_torch_device() if prefer_gpu else orig_dev
        use_gpu = hasattr(gpu_dev, "type") and gpu_dev.type == "cuda"
        run_dev = gpu_dev if use_gpu else orig_dev

        if not use_gpu and not allow_cpu_fallback:
            return None

        moved_to_gpu = False
        compiled_graph = False
        prefetch_mod = getattr(comfy, "model_prefetch", None)
        if (
            use_gpu
            and prefetch_mod is not None
            and hasattr(prefetch_mod, "malloc_graph_enabled")
            and prefetch_mod.malloc_graph_enabled(gpu_dev)
        ):
            try:
                prefetch_mod.malloc_graph_begin(gpu_dev)
                compiled_graph = True
            except Exception:
                compiled_graph = False

        try:
            if run_dev != orig_dev:
                fsm.to(device=run_dev)
                moved_to_gpu = True
            with torch.inference_mode():
                z = (a_latent[:1].detach() / float(audio_scale)).to(device=run_dev, dtype=p_dtype)
                wave = vae_audio.process_output(fsm.decode(z))
                wave = wave[:1].float().cpu()
                del z
                if not torch.isfinite(wave).all():
                    wave = torch.nan_to_num(wave, nan=0.0, posinf=0.0, neginf=0.0)
                std = torch.std(wave, dim=[1, 2], keepdim=True) * 5.0
                std[std < 1.0] = 1.0
                arr = (wave / std)[0].clamp_(-1.0, 1.0).numpy()
            return (arr, aud_sr)
        except BaseException as e:
            if _is_interrupt_exc(e):
                return None
            if isinstance(e, Exception):
                logging.debug("[H3-Context-Chain] Direct non-evicting audio decode skipped (%s).", e)
                return None
            raise
        finally:
            if moved_to_gpu:
                try:
                    fsm.to(device=orig_dev)
                except Exception:
                    pass
            if compiled_graph:
                try:
                    prefetch_mod.malloc_graph_end()
                except Exception:
                    pass

    if _is_processing_interrupted() or not allow_cpu_fallback:
        return None

    # Lightweight fallback for stub/custom VAEs without first_stage_model (tests/CPU-only setups)
    try:
        a_cpu = (a_latent[:1].detach() / float(audio_scale)).to(device="cpu")
        with torch.inference_mode():
            wf = vae_audio.decode(a_cpu)
            audio_out = wf if isinstance(wf, dict) else {"waveform": wf, "sample_rate": aud_sr}
        arr, sr = _audio_dict_to_stereo_np(_sanitize_audio(audio_out))
        return (arr, sr) if arr is not None else None
    except BaseException as e:
        if _is_interrupt_exc(e) or isinstance(e, Exception):
            return None
        raise


class _H3CCLivePreviewSession:
    """KJNodes preview_override_node.py parity per-step looping video + audio previewer:
    - Hooks WrappersMP.OUTER_SAMPLE for exact latent_shapes
    - Uses patched TAEHV (patch_size=2) / 2D Flat TinyVAE at up to 1024px (no comfy.sd.VAE DiT eviction)
    - Supports zero-overhead Hide/Show toggling mid-sampling (takes effect on the very next step)
    - Supports Pass 2 cached Pass-1 audio slicing (perfect audio in Latent Upscale preview with 0ms decode)."""

    WRAPPER_KEY = "h3cc_builtin_live_preview"

    def __init__(
        self,
        node_id,
        vae_audio=None,
        max_side: int = 512,
        max_lat_frames: int = 0,
        max_out_frames: int = 24,
        fixed_audio_latent=None,
        fixed_raw_audio=None,
    ):
        self.node_id = node_id
        self.vae_audio = vae_audio
        self.max_side = int(max_side)
        self.max_lat_frames = int(max_lat_frames)
        self.max_out_frames = int(max_out_frames)
        self._fixed_audio_latent = fixed_audio_latent
        self._fixed_raw_audio = fixed_raw_audio
        self._fixed_audio_cache = None  # (stereo_np, sr)
        self._fixed_audio_tried = False
        self._tae = None
        self._tae_tried = False
        self._tae_failed = False
        self._audio_live_failed = False
        self.sync_cb_ms_total = 0.0
        self.sync_cb_steps = 0
        if node_id is not None:
            _cleanup_old_live_previews(node_id, keep_seq=-1)

    def _ensure_tae(self, lat_ch: int):
        if self._tae_tried:
            return self._tae
        self._tae_tried = True
        taeh3_path = _find_taeh3_path()
        if not taeh3_path:
            return None
        try:
            self._tae = _H3TinyVAEDecoder(taeh3_path, expected_channels=lat_ch)
            return self._tae
        except Exception as e:
            logging.warning("[H3-Context-Chain] Live preview TAEH3 load skipped (%s); using Latent2RGB.", e)
            self._tae_failed = True
            return None

    def _resolve_live_frame_budget(self, used_lat: int):
        """Return (max_out_frames, max_lat_budget) for the active preview FPS mode.
        - 'fast' (default): 24f output / 12-latent cap (~4.6fps on 5s, ~40-60ms, lowest overhead)
        - '12fps': ~12fps smooth output (up to 120f / 72 contiguous latents in small VRAM-safe chunks)."""
        fps_mode = _get_live_preview_fps_mode(self.node_id, default="fast")
        if fps_mode == "12fps":
            clip_frames = max(1, sum(_h3_latent_frame_repeats(used_lat)))
            clip_sec = float(clip_frames) / float(FPS)
            target_frames = max(24, min(clip_frames, 120, int(round(clip_sec * 12.0))))
            return target_frames, 72
        return int(self.max_out_frames), 12

    def _decode_video_clip(self, x0_v: torch.Tensor, latent_format=None):
        """Decode [B, C, T_lat, H, W] -> ([T_out, H', W', 3] uint8, decoder_name, used_lat, full_lat)."""
        t_lat = int(x0_v.shape[2])
        use_t = min(t_lat, self.max_lat_frames) if self.max_lat_frames > 0 else t_lat
        v_slice = x0_v[:1, :, :use_t].detach()
        eff_max_out, eff_lat_budget = self._resolve_live_frame_budget(use_t)

        if not self._tae_failed:
            tae = self._ensure_tae(int(v_slice.shape[1]))
            if tae is not None:
                try:
                    frames = tae.decode_video_to_u8(
                        v_slice,
                        max_side=self.max_side,
                        max_out_frames=eff_max_out,
                        offload_after=True,
                        max_lat_budget=eff_lat_budget,
                    )
                    if frames is not None and frames.shape[0] > 0:
                        return frames, "TAEH3", use_t, t_lat
                except Exception as e:
                    logging.warning("[H3-Context-Chain] Live preview TAEH3 decode failed (%s); switching to Latent2RGB.", e)
                self._tae_failed = True
                self.close()
                gc.collect()
                _maybe_soft_empty_cache(force=True)

        v_cpu = v_slice.to(device="cpu", dtype=torch.float32)
        frames = _decode_video_latent2rgb(
            v_cpu,
            max_side=self.max_side,
            latent_format=latent_format,
            max_out_frames=eff_max_out,
        )
        return frames, "Latent2RGB", use_t, t_lat

    def _ensure_fixed_audio_full(self):
        """Lazily decode Pass-1/driven full audio once for Pass 2 preview (0ms per step, zero DiT eviction)."""
        if self._fixed_audio_tried:
            return self._fixed_audio_cache
        self._fixed_audio_tried = True
        if self._fixed_raw_audio is not None:
            arr, sr = _audio_dict_to_stereo_np(_sanitize_audio(self._fixed_raw_audio))
            if arr is not None:
                self._fixed_audio_cache = (arr, sr)
                return self._fixed_audio_cache
        if isinstance(self._fixed_audio_latent, torch.Tensor) and self.vae_audio is not None and not self._audio_live_failed:
            res = _decode_audio_vae_non_evicting(
                self.vae_audio,
                self._fixed_audio_latent,
                audio_scale=1.0,
                prefer_gpu=True,
                allow_cpu_fallback=(not torch.cuda.is_available()),
            )
            if res is not None:
                self._fixed_audio_cache = res
                return self._fixed_audio_cache
            self._audio_live_failed = True
        return None

    def _get_fixed_audio_window(self, window_frac, used_lat: int, full_lat: int):
        full_aud = self._ensure_fixed_audio_full()
        if full_aud is None:
            return None
        arr, sr = full_aud
        tot_s = int(arr.shape[1])
        if tot_s <= 0:
            return None
        f0, f1 = window_frac if window_frac is not None else (0.0, 1.0)
        f0 = max(0.0, min(1.0, float(f0)))
        f1 = max(f0, min(1.0, float(f1)))
        if used_lat < full_lat and full_lat > 0:
            f1 = f0 + (f1 - f0) * (float(used_lat) / float(full_lat))
        s0 = int(round(f0 * tot_s))
        s1 = max(s0 + max(1, sr // 10), int(round(f1 * tot_s)))
        s1 = min(tot_s, s1)
        if s1 <= s0:
            return None
        return (arr[:, s0:s1], sr)

    def make_outer_sample_wrapper(self, label: str = "", window_frac=None):
        session = self

        def _wrapper(
            executor,
            noise,
            latent_image,
            sampler,
            sigmas,
            denoise_mask=None,
            callback=None,
            disable_pbar=False,
            seed=None,
            **kwargs,
        ):
            latent_shapes = kwargs.get("latent_shapes", None)
            guider = getattr(executor, "class_obj", None)
            model_patcher = getattr(guider, "model_patcher", None)
            latent_format = getattr(getattr(model_patcher, "model", None), "latent_format", None)
            total_steps_hint = max(1, int(sigmas.shape[-1]) - 1) if isinstance(sigmas, torch.Tensor) and sigmas.numel() > 1 else 1

            pbar = None
            try:
                pbar = comfy.utils.ProgressBar(total_steps_hint)
            except Exception:
                pbar = None

            # Read audio_scale cheaply (no model load)
            audio_scale = 1.0
            if model_patcher is not None:
                try:
                    ms = model_patcher.get_model_object("model_sampling")
                    sc = getattr(ms, "audio_scale", None)
                    if sc is not None and float(sc) > 0:
                        audio_scale = float(sc)
                except Exception:
                    audio_scale = 1.0

            # Lazy resources: allocated ONLY when live preview is enabled (0 overhead when hidden!)
            lazy = {"encoder": None, "logged_active": False}

            def _cb(step, x0, x, total_steps):
                if pbar is not None:
                    try:
                        pbar.update_absolute(int(step) + 1, int(total_steps) if total_steps else total_steps_hint, None)
                    except Exception:
                        pass
                if session.node_id is None or x0 is None:
                    return
                # Dynamic Hide/Show & interrupt gate: zero overhead when hidden or interrupted;
                # if Shown mid-sampling, resumes automatically on the very next step!
                if _is_processing_interrupted() or not _is_live_preview_enabled(session.node_id, default=True):
                    return

                t0 = time.perf_counter()
                try:
                    v_lat = _normalize_packed_x0_video(x0, latent_shapes)
                    if not isinstance(v_lat, torch.Tensor) or v_lat.ndim != 5 or v_lat.shape[2] == 0:
                        if int(step) == 0:
                            logging.warning(
                                "[H3-Context-Chain] Live preview skipped: unexpected x0 type=%s shape=%s (latent_shapes=%s)",
                                type(x0).__name__,
                                tuple(x0.shape) if isinstance(x0, torch.Tensor) else None,
                                latent_shapes,
                            )
                        return

                    frames_u8, dec_name, used_lat, full_lat = session._decode_video_clip(v_lat, latent_format=latent_format)
                    if frames_u8 is None or frames_u8.shape[0] == 0:
                        return

                    # Audio: Always decode via fast non-evicting GPU path (~10ms, immediate CPU restore,
                    # zero CPU/RAM contention with Dynamic VRAM). Never run heavy Audio VAE Conv1d on CPU!
                    fixed_aud = None
                    if session._fixed_raw_audio is not None or session._fixed_audio_latent is not None:
                        fixed_aud = session._get_fixed_audio_window(window_frac, used_lat, full_lat)
                    elif session.vae_audio is not None and not session._audio_live_failed:
                        a_lat = _extract_packed_x0_audio(x0, latent_shapes)
                        if isinstance(a_lat, torch.Tensor) and a_lat.numel() > 0:
                            a_sub = a_lat[:1].detach()
                            if used_lat < full_lat and full_lat > 0:
                                tot_a = int(a_sub.shape[-1])
                                cut_a = max(1, min(tot_a, int(round(tot_a * (float(used_lat) / float(full_lat))))))
                                a_sub = a_sub[..., :cut_a]
                            fixed_aud = _decode_audio_vae_non_evicting(
                                session.vae_audio,
                                a_sub,
                                audio_scale=audio_scale,
                                prefer_gpu=True,
                                allow_cpu_fallback=(not torch.cuda.is_available()),
                            )
                            if fixed_aud is None and torch.cuda.is_available():
                                session._audio_live_failed = True

                    sync_ms = (time.perf_counter() - t0) * 1000.0
                    session.sync_cb_ms_total += sync_ms
                    session.sync_cb_steps += 1

                    if lazy["encoder"] is None:
                        lazy["encoder"] = _H3CCAsyncPreviewEncoder()

                    step_num = int(step) + 1
                    tot_num = int(total_steps) if total_steps else total_steps_hint

                    enc_ref = lazy["encoder"]
                    expected_clip_frames = max(1, sum(_h3_latent_frame_repeats(used_lat)))
                    expected_clip_sec = float(expected_clip_frames) / float(FPS)

                    def _encode_and_push(
                        frames_u8=frames_u8,
                        dec_name=dec_name,
                        fixed_aud=fixed_aud,
                        step_num=step_num,
                        tot_num=tot_num,
                        t0=t0,
                        sync_ms=sync_ms,
                        enc_ref=enc_ref,
                        expected_clip_sec=expected_clip_sec,
                    ):
                        if enc_ref.is_cancelled() or not _is_live_preview_enabled(session.node_id, default=True):
                            return
                        audio_payload = fixed_aud
                        n_frames = int(frames_u8.shape[0])
                        fallback_fps = (
                            fractions.Fraction(n_frames, 1) / fractions.Fraction(expected_clip_sec).limit_denominator(1000)
                            if expected_clip_sec > 0.0 and abs(n_frames / expected_clip_sec - float(FPS)) > 1.5
                            else float(FPS)
                        )
                        mp4_bytes, has_audio, eff_fps = _encode_preview_mp4_bytes(
                            frames_u8,
                            fallback_fps,
                            audio_dict=audio_payload,
                            crf="28",
                            cancel_fn=enc_ref.is_cancelled,
                        )
                        if not mp4_bytes or enc_ref.is_cancelled() or not _is_live_preview_enabled(session.node_id, default=True):
                            return
                        seq = _next_live_preview_seq()
                        # Keep instant zero-disk WebSocket base64 up to 6MB; spill very long uncapped clips
                        # to /h3_context_chain/live_preview_file so WS frame limits are never exceeded.
                        b64 = ""
                        if len(mp4_bytes) <= 6 * 1024 * 1024:
                            b64 = base64.b64encode(mp4_bytes).decode("ascii")
                        else:
                            try:
                                mp4_fp = _live_preview_mp4_path(session.node_id, seq)
                                tmp_fp = f"{mp4_fp}.tmp.{os.getpid()}"
                                with open(tmp_fp, "wb") as f:
                                    f.write(mp4_bytes)
                                os.replace(tmp_fp, mp4_fp)
                                _cleanup_old_live_previews(session.node_id, keep_seq=seq)
                            except Exception:
                                b64 = base64.b64encode(mp4_bytes).decode("ascii")
                        elapsed_ms = int(round((time.perf_counter() - t0) * 1000.0))
                        if not lazy["logged_active"]:
                            lazy["logged_active"] = True
                            pv_h, pv_w = int(frames_u8.shape[1]), int(frames_u8.shape[2])
                            logging.info(
                                "[H3-Context-Chain] Live preview active (%s): %s%s, %dx%d, %df @ %.1ffps, sync=%dms total=%dms",
                                label or "Sampling",
                                dec_name,
                                " + Audio" if has_audio else "",
                                pv_w,
                                pv_h,
                                n_frames,
                                eff_fps,
                                int(round(sync_ms)),
                                elapsed_ms,
                            )
                        _send_h3cc_live_preview(
                            session.node_id,
                            seq=seq,
                            step=step_num,
                            total_steps=tot_num,
                            decoder=dec_name,
                            has_audio=bool(has_audio),
                            frames=n_frames,
                            fps=float(eff_fps),
                            duration_sec=round(n_frames / max(1.0, float(eff_fps)), 2),
                            elapsed_ms=elapsed_ms,
                            label=label,
                            video_b64=b64,
                        )

                    lazy["encoder"].submit(_encode_and_push)
                except BaseException as e:
                    if _is_interrupt_exc(e):
                        raise
                    if isinstance(e, Exception):
                        logging.warning("[H3-Context-Chain] Live preview step failed: %s", e)
                    else:
                        raise

            with _SuppressNativePreview():
                try:
                    return executor(
                        noise,
                        latent_image,
                        sampler,
                        sigmas,
                        denoise_mask=denoise_mask,
                        callback=_cb,
                        disable_pbar=disable_pbar,
                        seed=seed,
                        **kwargs,
                    )
                finally:
                    if lazy["encoder"] is not None:
                        lazy["encoder"].shutdown(drain_timeout=0.25)

        return _wrapper

    def attach(self, model_patcher, label: str = "", window_frac=None):
        from comfy.patcher_extension import WrappersMP
        if hasattr(model_patcher, "remove_wrappers_with_key"):
            model_patcher.remove_wrappers_with_key(WrappersMP.OUTER_SAMPLE, self.WRAPPER_KEY)
        if hasattr(model_patcher, "add_wrapper_with_key"):
            model_patcher.add_wrapper_with_key(
                WrappersMP.OUTER_SAMPLE,
                self.WRAPPER_KEY,
                self.make_outer_sample_wrapper(label=label, window_frac=window_frac),
            )

    def detach(self, model_patcher):
        try:
            from comfy.patcher_extension import WrappersMP
            if hasattr(model_patcher, "remove_wrappers_with_key"):
                model_patcher.remove_wrappers_with_key(WrappersMP.OUTER_SAMPLE, self.WRAPPER_KEY)
        except Exception:
            pass

    def close(self):
        if self._tae is not None:
            try:
                self._tae.close()
            except Exception:
                pass
            self._tae = None
            _maybe_soft_empty_cache(force=False)


def _calc_audio_end_for_lat(e_lat: int, total_lat: int, total_aud: int) -> int:
    if total_aud <= 0 or e_lat <= 0:
        return 0
    if e_lat >= total_lat:
        return int(total_aud)
    e_blk = max(0, (int(e_lat) - 2) // 5)
    e_frame = e_blk * 17 + 5
    return min(int(total_aud), max(1, int(round(e_frame * AUDIO_LATENT_FPS / FPS))))


def _strip_minimax_refs(cond_list):
    """Return a copy of CONDITIONING with 'minimax_refs' removed (for optional lighter Pass 2)."""
    out = []
    for item in cond_list:
        if isinstance(item, (list, tuple)) and len(item) >= 2 and isinstance(item[1], dict):
            new_d = {k: v for k, v in item[1].items() if k != "minimax_refs"}
            out.append([item[0], new_d])
        else:
            out.append(item)
    return out


# =========================================================================
# Optional CodecOPSD Bridge (zero bundled code — dynamic lookup only)
# =========================================================================

def _find_codecopsd_nodes():
    """Dynamically locate official ComfyUI-CodecOPSD Ref2VA nodes (ignoring FastSaveVideo & Image nodes)."""
    mappings = getattr(nodes, "NODE_CLASS_MAPPINGS", {}) or {}
    disp = getattr(nodes, "NODE_DISPLAY_NAME_MAPPINGS", {}) or {}
    cond_key = "CodecOPSDRef2VAEncode" if "CodecOPSDRef2VAEncode" in mappings else None
    lora_key = "CodecOPSDLoRA" if "CodecOPSDLoRA" in mappings else None
    if cond_key and lora_key:
        return cond_key, lora_key

    for k in mappings.keys():
        kl = str(k).lower()
        dl = str(disp.get(k, "")).lower()
        if "codecopsd" not in kl and "codecopsd" not in dl:
            continue
        # Skip Save Video (fast) and MiniMax-H3-Image nodes bundled in newer CodecOPSD releases
        if any(skip in kl or skip in dl for skip in ("save", "image")):
            continue
        if "lora" in kl or "lora" in dl:
            lora_key = lora_key or k
        elif any(tok in kl or tok in dl for tok in ("ref2va", "reference to video", "encode")):
            cond_key = cond_key or k
    return cond_key, lora_key


def _codecopsd_lora_sort_key(name: str):
    """Prioritize CodecOPSD Ref2VA LoRAs (newest version such as v1.5 first)."""
    sl = str(name or "").lower()
    is_opsd = "codecopsd" in sl
    is_img = "image" in sl and "ref2va" not in sl and "video" not in sl
    is_ref2va = is_opsd and not is_img
    # Extract semantic version tuple (e.g. v1.5 -> (1, 5)) so v1.5 sorts ahead of v1.0 / unversioned
    import re as _re
    m = _re.search(r"v(\d+)(?:\.(\d+))?", sl)
    ver_rank = (-int(m.group(1)), -int(m.group(2) or 0)) if m else (0, 0)
    tier = 0 if is_ref2va else (1 if is_opsd else 2)
    return (tier, ver_rank, sl)


def _get_available_loras():
    if folder_paths is not None and hasattr(folder_paths, "get_filename_list"):
        try:
            loras = list(folder_paths.get_filename_list("loras") or [])
            loras.sort(key=_codecopsd_lora_sort_key)
            return loras
        except Exception:
            pass
    return []


def _extract_input_defaults(cls):
    """Read input names, defaults, V3 Autogrow prefixes, and combo options from INPUT_TYPES() or define_schema()."""
    defaults = {}
    all_keys = set()
    autogrow_prefixes = {}
    combo_options = {}
    # 1. ComfyUI V3 io.ComfyNode schema
    try:
        if hasattr(cls, "define_schema") and callable(cls.define_schema):
            schema = cls.define_schema()
            inputs = getattr(schema, "inputs", None) or []
            for inp in inputs:
                k = getattr(inp, "id", None) or getattr(inp, "name", None)
                if not k:
                    continue
                all_keys.add(k)
                if hasattr(inp, "default") and getattr(inp, "default") is not None:
                    defaults[k] = getattr(inp, "default")
                opts = getattr(inp, "options", None)
                if isinstance(opts, (list, tuple)) and len(opts) > 0:
                    combo_options[k] = list(opts)
                tpl = getattr(inp, "template", None)
                if tpl is not None:
                    pref = getattr(tpl, "prefix", None)
                    if isinstance(pref, str) and pref:
                        autogrow_prefixes[k] = pref
    except Exception:
        pass
    # 2. ComfyUI V1 INPUT_TYPES()
    try:
        if hasattr(cls, "INPUT_TYPES") and callable(cls.INPUT_TYPES):
            spec = cls.INPUT_TYPES()
            if isinstance(spec, dict):
                for section in ("required", "optional"):
                    sec = spec.get(section)
                    if not isinstance(sec, dict):
                        continue
                    for k, v in sec.items():
                        all_keys.add(k)
                        if isinstance(v, (list, tuple)) and len(v) >= 1:
                            if len(v) >= 2 and isinstance(v[1], dict) and "default" in v[1]:
                                defaults[k] = v[1]["default"]
                            if isinstance(v[0], (list, tuple)) and len(v[0]) > 0:
                                combo_options[k] = list(v[0])
                                if k not in defaults:
                                    defaults[k] = v[0][0]
    except Exception:
        pass
    return all_keys, defaults, autogrow_prefixes, combo_options


def _invoke_node_flex(node_name: str, candidate_kwargs: dict):
    """Invoke a third-party ComfyUI node flexibly by matching its V3 schema / INPUT_TYPES / signature."""
    cls = nodes.NODE_CLASS_MAPPINGS.get(node_name)
    if cls is None:
        raise RuntimeError(f"ComfyUI node '{node_name}' is not registered.")
    all_keys, defaults, _, _ = _extract_input_defaults(cls)

    if hasattr(cls, "execute") and callable(getattr(cls, "execute")):
        fn = cls.execute
        is_v3 = True
    else:
        inst = cls()
        fn = getattr(inst, getattr(cls, "FUNCTION", "execute"))
        is_v3 = False

    sig_params = set()
    accepts_varkw = False
    try:
        sig = inspect.signature(fn)
        for pname, p in sig.parameters.items():
            if p.kind == inspect.Parameter.VAR_KEYWORD:
                accepts_varkw = True
            elif pname != "cls" and pname != "self":
                sig_params.add(pname)
    except Exception:
        pass

    # Prefer explicit signature/schema keys; only fall back to varkw when no explicit keys match
    known_keys = all_keys | sig_params
    call_kw = {}
    for k, dv in defaults.items():
        if accepts_varkw or not sig_params or k in sig_params:
            call_kw[k] = dv
    for k, v in candidate_kwargs.items():
        if v is None:
            continue
        if (k in sig_params) or (k in all_keys and (accepts_varkw or not sig_params)):
            call_kw[k] = v
        elif not known_keys and accepts_varkw:
            call_kw[k] = v

    res = fn(**call_kw)
    if is_v3 and hasattr(res, "args"):
        return res.args
    return res


def _apply_codecopsd_lora_patch(model, lora_name: str):
    """Apply official CodecOPSD LoRA node to a model for Pass 1."""
    _, lora_key = _find_codecopsd_nodes()
    if not lora_key:
        raise RuntimeError("Official ComfyUI-CodecOPSD LoRA node is not installed.")
    lora_sel = str(lora_name or "").strip()
    if not lora_sel:
        loras = _get_available_loras()
        opsd = [x for x in loras if _codecopsd_lora_sort_key(x)[0] == 0]
        if not opsd:
            opsd = [x for x in loras if "codecopsd" in str(x).lower()]
        if opsd:
            lora_sel = opsd[0]
        else:
            raise ValueError("No CodecOPSD LoRA selected or found in models/loras.")

    cands = {
        "model": model,
        "lora_name": lora_sel,
        "lora": lora_sel,
        "lora_path": lora_sel,
        "strength": 1.0,
        "strength_model": 1.0,
        "lora_scope": "auto",
    }
    res = _invoke_node_flex(lora_key, cands)
    logging.info("[H3-Context-Chain] Applied CodecOPSD LoRA '%s' (lora_scope=auto).", lora_sel)
    if isinstance(res, (list, tuple)) and len(res) > 0:
        return res[0]
    return res


def _encode_window_with_codecopsd(
    cond_key: str,
    clip,
    vae_video,
    vae_audio,
    prompt: str,
    width: int,
    height: int,
    frame_count: int,
    ref_image_size: str,
    ref_images: list,
    ref_videos: list,
    ref_video_audios: list,
    ref_audios: list,
):
    """Invoke official MiniMax H3 Reference to Video with CodecOPSD node for one prompt.
    Supports both ComfyUI V3 io.Autogrow dict inputs (ref_images={'ref_image_0': ...}) and V1 flat inputs."""
    cls = nodes.NODE_CLASS_MAPPINGS.get(cond_key)
    all_keys, _, ag_prefixes, combo_options = _extract_input_defaults(cls)
    fn = getattr(cls, "execute", None) if (cls is not None and callable(getattr(cls, "execute", None))) else None
    sig_names = set()
    if fn is not None:
        try:
            sig_names = set(inspect.signature(fn).parameters.keys())
        except Exception:
            sig_names = set()
    known = all_keys | sig_names

    uses_autogrow_dicts = any(k in known for k in ("ref_images", "ref_videos", "ref_video_audios", "ref_audios"))

    cands = {
        "clip": clip,
        "vae": vae_video,
        "vae_video": vae_video,
        "video_vae": vae_video,
        "audio_vae": vae_audio,
        "vae_audio": vae_audio,
        "prompt": prompt,
        "text": prompt,
        "width": int(width),
        "height": int(height),
        "length": int(frame_count),
        "frame_count": int(frame_count),
        "num_frames": int(frame_count),
        "ref_image_size": str(ref_image_size),
    }

    # Map ref_image_size ('max' / 'match') to CodecOPSD V1.5+ 'picture_size' combo when present
    pic_opts = combo_options.get("picture_size") or []
    if pic_opts:
        if str(ref_image_size) == "match":
            official_opt = next((o for o in pic_opts if "official" in str(o).lower()), None)
            cands["picture_size"] = official_opt if official_opt is not None else pic_opts[0]
        else:
            cands["picture_size"] = pic_opts[0]

    if uses_autogrow_dicts:
        # ComfyUI V3 Autogrow expects dicts keyed by f"{prefix}{idx}" (e.g. ref_image_0, ref_video_0, ...)
        img_pref = ag_prefixes.get("ref_images", "ref_image_")
        vid_pref = ag_prefixes.get("ref_videos", "ref_video_")
        vaud_pref = ag_prefixes.get("ref_video_audios", "ref_video_audio_")
        aud_pref = ag_prefixes.get("ref_audios", "ref_audio_")

        cands["ref_images"] = {f"{img_pref}{i}": img for i, img in enumerate(ref_images)}
        cands["ref_videos"] = {f"{vid_pref}{i}": vid for i, vid in enumerate(ref_videos)}
        cands["ref_video_audios"] = {
            f"{vaud_pref}{i}": va for i, va in enumerate(ref_video_audios) if va is not None
        }
        cands["ref_audios"] = {f"{aud_pref}{i}": aud for i, aud in enumerate(ref_audios)}
    else:
        zero_based = any(k in known for k in ("ref_image_0", "ref_video_0", "ref_audio_0"))
        offset = 0 if zero_based else 1
        for i, img in enumerate(ref_images):
            cands[f"ref_image_{i + offset}"] = img
        for i, vid in enumerate(ref_videos):
            cands[f"ref_video_{i + offset}"] = vid
        for i, va in enumerate(ref_video_audios):
            if va is not None:
                cands[f"ref_video_audio_{i + offset}"] = va
        for i, aud in enumerate(ref_audios):
            cands[f"ref_audio_{i + offset}"] = aud

    res = _invoke_node_flex(cond_key, cands)
    cond_out = res[0] if isinstance(res, (list, tuple)) and len(res) > 0 else res

    # Verify references actually reached the conditioning
    total_refs = len(ref_images) + len(ref_videos) + len(ref_audios)
    if total_refs > 0 and isinstance(cond_out, (list, tuple)):
        has_refs = any(
            isinstance(item, (list, tuple))
            and len(item) >= 2
            and isinstance(item[1], dict)
            and bool(item[1].get("minimax_refs"))
            for item in cond_out
        )
        if not has_refs:
            logging.warning(
                "[H3-Context-Chain] CodecOPSD conditioning returned no 'minimax_refs' despite %d reference input(s) (autogrow=%s, keys=%s).",
                total_refs,
                uses_autogrow_dicts,
                sorted(known),
            )
        else:
            logging.info(
                "[H3-Context-Chain] CodecOPSD encoded refs OK (images=%d, videos=%d, audios=%d, autogrow=%s).",
                len(ref_images),
                len(ref_videos),
                len(ref_audios),
                uses_autogrow_dicts,
            )
    return cond_out


def _register_h3cc_routes():
    if PromptServer is None or _aiohttp_web is None:
        return
    srv = getattr(PromptServer, "instance", None)
    if srv is None or getattr(srv, "routes", None) is None:
        return
    routes = srv.routes
    if getattr(routes, "__h3cc_routes_registered", False):
        return

    @routes.get("/h3_context_chain/codecopsd_status")
    async def h3cc_codecopsd_status(request):
        cond_key, lora_key = _find_codecopsd_nodes()
        loras = _get_available_loras()
        default_lora = ""
        for item in loras:
            if _codecopsd_lora_sort_key(item)[0] == 0:
                default_lora = str(item)
                break
        if not default_lora:
            for item in loras:
                if "codecopsd" in str(item).lower():
                    default_lora = str(item)
                    break
        return _aiohttp_web.json_response({
            "available": bool(cond_key and lora_key),
            "cond_node": cond_key or "",
            "lora_node": lora_key or "",
            "loras": loras,
            "default_lora": default_lora,
        })

    @routes.get("/h3_context_chain/resume_status")
    async def h3cc_resume_status(request):
        nid = request.rel_url.query.get("node_id", "")
        meta = _read_resume_meta(nid)
        return _aiohttp_web.json_response({
            "exists": bool(meta is not None),
            "meta": meta,
        })

    @routes.post("/h3_context_chain/resume_clear")
    async def h3cc_resume_clear(request):
        try:
            body = await request.json()
        except Exception:
            body = {}
        nid = body.get("node_id", "") if isinstance(body, dict) else ""
        removed = _clear_resume_checkpoint(nid, notify=True)
        return _aiohttp_web.json_response({"ok": True, "removed": bool(removed)})

    @routes.post("/h3_context_chain/resume_preview")
    async def h3cc_resume_preview(request):
        try:
            body = await request.json()
        except Exception:
            body = {}
        nid = body.get("node_id", "") if isinstance(body, dict) else ""
        scope = body.get("scope", "latest") if isinstance(body, dict) else "latest"
        try:
            res = await asyncio.to_thread(_build_resume_preview_sync, nid, scope)
            status = 200 if res.get("ok") else 400
            return _aiohttp_web.json_response(res, status=status)
        except Exception as e:
            logging.exception("[H3-Context-Chain] Resume preview failed: %s", e)
            return _aiohttp_web.json_response({"ok": False, "error": str(e)}, status=500)

    @routes.get("/h3_context_chain/resume_preview_file")
    async def h3cc_resume_preview_file(request):
        nid = request.rel_url.query.get("node_id", "")
        scope = request.rel_url.query.get("scope", "all")
        prev_mp4, _ = _resume_preview_paths(nid, scope)
        if not os.path.isfile(prev_mp4):
            return _aiohttp_web.Response(status=404, text="Preview file not found")
        return _aiohttp_web.FileResponse(
            prev_mp4,
            headers={"Cache-Control": "no-store, no-cache, must-revalidate"},
        )

    @routes.get("/h3_context_chain/live_preview_file")
    async def h3cc_live_preview_file(request):
        nid = request.rel_url.query.get("node_id", "")
        seq_str = request.rel_url.query.get("seq", "0")
        try:
            seq_val = int(seq_str)
        except Exception:
            seq_val = 0
        mp4_path = _live_preview_mp4_path(nid, seq_val)
        if not os.path.isfile(mp4_path):
            return _aiohttp_web.Response(status=404, text="Live preview file not found")
        return _aiohttp_web.FileResponse(
            mp4_path,
            headers={"Cache-Control": "no-store, no-cache, must-revalidate"},
        )

    @routes.post("/h3_context_chain/preview_state")
    async def h3cc_preview_state(request):
        try:
            body = await request.json()
        except Exception:
            body = {}
        nid = body.get("node_id", "") if isinstance(body, dict) else ""
        enabled = bool(body.get("enabled", True)) if isinstance(body, dict) else True
        _set_live_preview_enabled(nid, enabled)
        if isinstance(body, dict) and "fps_mode" in body:
            _set_live_preview_fps_mode(nid, body.get("fps_mode"))
        return _aiohttp_web.json_response({
            "ok": True,
            "enabled": enabled,
            "fps_mode": _get_live_preview_fps_mode(nid),
        })

    routes.__h3cc_routes_registered = True


_register_h3cc_routes()


def _trim_or_pad_audio_waveform(audio_dict, target_sec: float):
    """Return a clean, length-aligned AUDIO dict from raw driven input (skips Audio VAE decode)."""
    if not isinstance(audio_dict, dict) or "waveform" not in audio_dict:
        return None
    wf = audio_dict["waveform"]
    if not isinstance(wf, torch.Tensor):
        return None
    sr = int(audio_dict.get("sample_rate", 32000) or 32000)
    if wf.ndim == 2:
        wf = wf.unsqueeze(0)
    elif wf.ndim == 1:
        wf = wf.unsqueeze(0).unsqueeze(0)
    wf = wf[:1].detach().to(device="cpu", dtype=torch.float32)
    tgt_samples = max(1, int(round(float(target_sec) * sr)))
    cur_samples = int(wf.shape[-1])
    if cur_samples > tgt_samples:
        wf = wf[..., :tgt_samples].contiguous()
    elif cur_samples < tgt_samples:
        pad = torch.zeros((wf.shape[0], wf.shape[1], tgt_samples - cur_samples), dtype=wf.dtype, device=wf.device)
        wf = torch.cat([wf, pad], dim=-1)
    return _sanitize_audio({"waveform": wf, "sample_rate": sr})


def _make_silent_audio(target_sec: float, sample_rate: int = 32000):
    """Fallback silent stereo AUDIO dict when a video-only latent has no audio component."""
    tgt_samples = max(1, int(round(float(target_sec) * sample_rate)))
    return {"waveform": torch.zeros((1, 2, tgt_samples), dtype=torch.float32), "sample_rate": int(sample_rate)}


def _select_ccw_cond_index(
    win_idx: int,
    num_windows: int,
    num_conds: int,
    s_lat: int,
    e_lat: int,
    total_lat: int,
    cond_windows=None,
) -> int:
    """Map a CCW window to the best-aligned conditioning index using temporal center matching
    (aligns to Pass 1 window centers when provided, or native center-ratio region splitting otherwise)."""
    if num_conds <= 1:
        return 0
    if num_conds == num_windows:
        return min(num_conds - 1, max(0, int(win_idx)))
    win_center = 0.5 * (float(s_lat) + float(e_lat))
    if cond_windows and len(cond_windows) == num_conds:
        best_idx = 0
        best_dist = float("inf")
        for ci, (cs, ce) in enumerate(cond_windows):
            c_center = 0.5 * (float(cs) + float(ce))
            dist = abs(win_center - c_center)
            if dist < best_dist:
                best_dist = dist
                best_idx = ci
        return best_idx
    center_ratio = win_center / float(max(1, int(total_lat)))
    return min(num_conds - 1, max(0, int(center_ratio * num_conds)))


def _run_chained_ccw_pass(
    model,
    conditioning,
    latent_image,
    base_seed: int,
    sampler,
    sigmas,
    context_length: int,
    context_overlap: int,
    anchor_strength: float = 1.0,
    audio_anchor_strength: float = 1.0,
    audio_crossfade: int = 2,
    seed_offset_per_window: bool = True,
    unique_id=None,
    stage_prefix: str = "Sampling",
    prog_start: float = 0.20,
    prog_end: float = 0.58,
    driven_audio_mode: bool = False,
    driven_audio_strength: float = 1.0,
    cond_windows=None,
    resume_start_idx: int = 0,
    resume_init_v=None,
    resume_init_a=None,
    on_window_done=None,
    vae_audio=None,
    preview_fixed_audio_latent=None,
    preview_fixed_raw_audio=None,
    keep_model_loaded: bool = False,
):
    """Sequential Chained Context Windows pass (no video overlap averaging, 1-window VRAM)."""
    import comfy.sample
    try:
        import latent_preview
    except Exception:
        latent_preview = None

    m = model.clone()
    _clear_context_wrappers(m)

    raw_samples = latent_image["samples"]
    is_av = isinstance(raw_samples, comfy.nested_tensor.NestedTensor)
    if is_av:
        full_v, full_a = raw_samples.unbind()
    else:
        full_v, full_a = raw_samples, None

    total_lat = int(full_v.shape[2])
    total_aud = int(full_a.shape[-1]) if full_a is not None else 0

    k_blocks = max(0, (total_lat - 2) // 5)
    est_total_frames = k_blocks * 17 + 5

    info = compute_h3_static_windows(est_total_frames, context_length, context_overlap)
    windows = info["windows"]
    num_windows = len(windows)

    start_win = max(0, min(int(resume_start_idx or 0), num_windows))
    if start_win > 0 and isinstance(resume_init_v, torch.Tensor) and tuple(resume_init_v.shape) == tuple(full_v.shape):
        out_v = resume_init_v.detach().to(device="cpu", dtype=full_v.dtype, copy=True)
    else:
        start_win = 0
        out_v = full_v.detach().to("cpu", copy=True)

    if is_av and full_a is not None:
        if start_win > 0 and isinstance(resume_init_a, torch.Tensor) and tuple(resume_init_a.shape) == tuple(full_a.shape):
            out_a = resume_init_a.detach().to(device="cpu", dtype=full_a.dtype, copy=True)
        else:
            out_a = full_a.detach().to("cpu", copy=True)
    else:
        out_a = None

    num_conds = len(conditioning) if isinstance(conditioning, (list, tuple)) else 0
    v_mask_val = float(max(0.0, min(1.0, 1.0 - float(anchor_strength))))
    a_mask_val = float(max(0.0, min(1.0, 1.0 - float(audio_anchor_strength))))

    if start_win > 0:
        prev_e_lat = int(windows[start_win - 1][1])
        prev_e_aud = _calc_audio_end_for_lat(prev_e_lat, total_lat, total_aud) if is_av else 0
        logging.info(
            "[H3-Context-Chain] %s RESUME from W%d/%d (skipped W1..W%d, prev_e_lat=%d, prev_e_aud=%d)",
            stage_prefix, start_win + 1, num_windows, start_win, prev_e_lat, prev_e_aud,
        )
    else:
        prev_e_lat = 0
        prev_e_aud = 0
    dev = comfy.model_management.intermediate_device()
    live_prev = _H3CCLivePreviewSession(
        unique_id,
        vae_audio=vae_audio,
        fixed_audio_latent=preview_fixed_audio_latent,
        fixed_raw_audio=preview_fixed_raw_audio,
    ) if unique_id is not None else None

    try:
        for i, (s_lat, e_lat) in enumerate(windows):
            if i < start_win:
                continue
            _check_interrupted()
            s_blk = s_lat // 5
            e_blk = max(0, (e_lat - 2) // 5)
            s_frame = s_blk * 17
            e_frame = e_blk * 17 + 5

            if is_av and total_aud > 0:
                s_aud = min(total_aud, max(0, int(round(s_frame * AUDIO_LATENT_FPS / FPS))))
                if e_lat >= total_lat:
                    e_aud = total_aud
                else:
                    e_aud = min(total_aud, max(s_aud + 1, int(round(e_frame * AUDIO_LATENT_FPS / FPS))))
            else:
                s_aud, e_aud = 0, 0

            win_v = full_v[:, :, s_lat:e_lat].detach().to(dev, copy=True)
            win_a = full_a[:, :, :, s_aud:e_aud].detach().to(dev, copy=True) if is_av else None

            ov_lat = max(0, prev_e_lat - s_lat) if i > 0 else 0
            ov_aud = max(0, prev_e_aud - s_aud) if (i > 0 and is_av) else 0

            noise_mask = None
            driven_a_mask_val = float(max(0.0, min(1.0, 1.0 - float(driven_audio_strength))))
            if i > 0 and ov_lat > 0:
                win_v[:, :, :ov_lat] = out_v[:, :, s_lat:prev_e_lat].to(device=dev, dtype=win_v.dtype)
                v_mask = torch.ones((win_v.shape[0], 1, win_v.shape[2], 1, 1), dtype=torch.float32, device=dev)
                v_mask[:, :, :ov_lat] = v_mask_val

                if is_av and win_a is not None:
                    base_a_val = driven_a_mask_val if driven_audio_mode else 1.0
                    a_mask = torch.full((win_a.shape[0], 1, 1, win_a.shape[-1]), base_a_val, dtype=torch.float32, device=dev)
                    if ov_aud > 0:
                        win_a[:, :, :, :ov_aud] = out_a[:, :, :, s_aud:prev_e_aud].to(device=dev, dtype=win_a.dtype)
                        a_mask[:, :, :, :ov_aud] = min(a_mask_val, base_a_val)
                    noise_mask = comfy.nested_tensor.NestedTensor((v_mask, a_mask))
                else:
                    noise_mask = v_mask
            elif driven_audio_mode and is_av and win_a is not None:
                v_mask = torch.ones((win_v.shape[0], 1, win_v.shape[2], 1, 1), dtype=torch.float32, device=dev)
                a_mask = torch.full((win_a.shape[0], 1, 1, win_a.shape[-1]), driven_a_mask_val, dtype=torch.float32, device=dev)
                noise_mask = comfy.nested_tensor.NestedTensor((v_mask, a_mask))

            win_samples = comfy.nested_tensor.NestedTensor((win_v, win_a)) if is_av else win_v

            if num_conds == 0:
                win_cond = conditioning
            else:
                c_idx = _select_ccw_cond_index(
                    win_idx=i,
                    num_windows=num_windows,
                    num_conds=num_conds,
                    s_lat=s_lat,
                    e_lat=e_lat,
                    total_lat=total_lat,
                    cond_windows=cond_windows,
                )
                win_cond = [conditioning[c_idx]]

            _reset_step_cache_options(m)
            guider = _make_basic_guider(m, win_cond)
            win_seed = int(base_seed) + (i if seed_offset_per_window else 0)
            win_samples = comfy.sample.fix_empty_latent_channels(guider.model_patcher, win_samples, noise_mask)
            win_noise = _prepare_window_noise(None, win_samples, win_seed)

            p_ratio = prog_start + (prog_end - prog_start) * (i / max(1, num_windows))
            _send_h3cc_progress(unique_id, f"{stage_prefix} W{i + 1}/{num_windows}", p_ratio, i, num_windows)

            n_steps_hint = max(1, int(sigmas.shape[-1]) - 1)
            if live_prev is not None:
                w_frac = (
                    (float(s_aud) / float(total_aud), float(e_aud) / float(total_aud))
                    if (is_av and total_aud > 0)
                    else (float(s_lat) / float(max(1, total_lat)), float(e_lat) / float(max(1, total_lat)))
                )
                live_prev.attach(guider.model_patcher, label=f"{stage_prefix} W{i + 1}/{num_windows}", window_frac=w_frac)
                callback = None
            else:
                callback = latent_preview.prepare_callback(guider.model_patcher, n_steps_hint) if latent_preview is not None else None

            logging.info(
                "[H3-Context-Chain] %s W%d/%d | lat [%d:%d] (ov=%d) | aud [%d:%d] (ov=%d) | seed=%d",
                stage_prefix,
                i + 1,
                num_windows,
                s_lat,
                e_lat,
                ov_lat,
                s_aud,
                e_aud,
                ov_aud,
                win_seed,
            )

            res = guider.sample(
                win_noise,
                win_samples,
                sampler,
                sigmas,
                denoise_mask=noise_mask,
                callback=callback,
                disable_pbar=False,
                seed=win_seed,
            )

            if is_av and isinstance(res, comfy.nested_tensor.NestedTensor):
                res_v, res_a = res.unbind()
            else:
                res_v, res_a = res, None

            res_v_cpu = res_v.detach().to("cpu")
            res_a_cpu = res_a.detach().to("cpu") if res_a is not None else None

            if i == 0:
                v_len = min(e_lat - s_lat, int(res_v_cpu.shape[2]))
                if v_len > 0:
                    out_v[:, :, s_lat : s_lat + v_len] = res_v_cpu[:, :, :v_len]
                if is_av and out_a is not None and res_a_cpu is not None:
                    a_len = min(e_aud - s_aud, int(res_a_cpu.shape[-1]))
                    if a_len > 0:
                        out_a[:, :, :, s_aud : s_aud + a_len] = res_a_cpu[:, :, :, :a_len]
            else:
                v_new = min(e_lat - prev_e_lat, max(0, int(res_v_cpu.shape[2]) - ov_lat))
                if v_new > 0:
                    out_v[:, :, prev_e_lat : prev_e_lat + v_new] = res_v_cpu[:, :, ov_lat : ov_lat + v_new]
                if is_av and out_a is not None and res_a_cpu is not None:
                    res_a_len = int(res_a_cpu.shape[-1])
                    cf = min(int(audio_crossfade), ov_aud, prev_e_aud - s_aud, prev_e_aud, res_a_len)
                    if cf > 0 and ov_aud >= cf:
                        w_fade = torch.linspace(0.0, 1.0, steps=cf + 2, dtype=torch.float32)[1:-1].view(1, 1, 1, cf)
                        old_tail = out_a[:, :, :, prev_e_aud - cf : prev_e_aud].to(torch.float32)
                        new_tail = res_a_cpu[:, :, :, ov_aud - cf : ov_aud].to(torch.float32)
                        blended = (old_tail * (1.0 - w_fade) + new_tail * w_fade).to(out_a.dtype)
                        out_a[:, :, :, prev_e_aud - cf : prev_e_aud] = blended
                    a_new = min(e_aud - prev_e_aud, max(0, res_a_len - ov_aud))
                    if a_new > 0:
                        out_a[:, :, :, prev_e_aud : prev_e_aud + a_new] = res_a_cpu[:, :, :, ov_aud : ov_aud + a_new]

            prev_e_lat = e_lat
            prev_e_aud = e_aud

            del res, res_v, res_a, win_samples, win_v, win_a, win_noise, noise_mask, guider
            if callable(on_window_done):
                try:
                    on_window_done(i + 1, num_windows, out_v, out_a, prev_e_lat, prev_e_aud)
                except Exception as cb_err:
                    logging.warning("[H3-Context-Chain] Resume checkpoint callback warning: %s", cb_err)
            _maybe_soft_empty_cache(force=False)
    finally:
        if live_prev is not None:
            live_prev.close()
        _release_cloned_patcher(m, model, unload=not keep_model_loaded)
        del m

    out_nested = comfy.nested_tensor.NestedTensor((out_v, out_a)) if is_av else out_v
    out_latent = latent_image.copy()
    out_latent["samples"] = out_nested
    out_latent.pop("noise_mask", None)
    return out_latent


def _extract_av_latent_shapes(samples):
    if isinstance(samples, comfy.nested_tensor.NestedTensor):
        return [tuple(t.shape) for t in samples.unbind() if isinstance(t, torch.Tensor)]
    if isinstance(samples, torch.Tensor):
        return [tuple(samples.shape)]
    return None


def _clear_context_wrappers(m):
    """Remove native context_handler, Standalone CCW wrapper, and upstream preview-override
    OUTER_SAMPLE wrappers (e.g. ModelPreviewOverrideKJ) from the cloned model so our built-in
    looping video+audio preview callback runs uninterrupted without duplicate native previews."""
    m.model_options.pop("context_handler", None)
    try:
        from comfy.patcher_extension import WrappersMP
        if hasattr(m, "remove_wrappers_with_key"):
            m.remove_wrappers_with_key(WrappersMP.OUTER_SAMPLE, "h3_context_chain_ccw")
            m.remove_wrappers_with_key(WrappersMP.OUTER_SAMPLE, _H3CCLivePreviewSession.WRAPPER_KEY)
    except Exception:
        pass
    try:
        t_opts = m.model_options.get("transformer_options") if isinstance(getattr(m, "model_options", None), dict) else None
        for container in (
            t_opts.get("wrappers") if isinstance(t_opts, dict) else None,
            getattr(m, "wrappers", None),
        ):
            if not isinstance(container, dict):
                continue
            for wtype_dict in container.values():
                if not isinstance(wtype_dict, dict):
                    continue
                for wkey in list(wtype_dict.keys()):
                    kl = str(wkey).lower()
                    vals = wtype_dict.get(wkey)
                    val_list = vals if isinstance(vals, (list, tuple)) else [vals]
                    is_prev_override = ("preview" in kl) or any(
                        "preview_override" in str(getattr(fn, "__module__", "")).lower()
                        or "preview_override" in str(getattr(type(fn), "__module__", "")).lower()
                        or "previewoverride" in str(getattr(type(fn), "__name__", "")).lower()
                        for fn in val_list
                        if fn is not None
                    )
                    if is_prev_override:
                        wtype_dict.pop(wkey, None)
                        logging.info("[H3-Context-Chain] Detached upstream preview-override wrapper '%s' on cloned model (using built-in loop preview).", wkey)
    except Exception:
        pass


def _align_av_samples_device(samples, device=None):
    """Ensure NestedTensor((video, audio)) components reside on the exact same device before pack_latents()."""
    if isinstance(samples, comfy.nested_tensor.NestedTensor):
        v, a = samples.unbind()
        tgt_dev = device if device is not None else comfy.model_management.intermediate_device()
        v2 = v.to(device=tgt_dev) if isinstance(v, torch.Tensor) else v
        a2 = a.to(device=tgt_dev) if isinstance(a, torch.Tensor) else a
        return comfy.nested_tensor.NestedTensor((v2, a2))
    if isinstance(samples, torch.Tensor) and device is not None:
        return samples.to(device=device)
    return samples


def _run_native_cw_pass(
    model,
    conditioning,
    latent_image,
    base_seed: int,
    sampler,
    sigmas,
    ctx_len_lat: int,
    ctx_ov_lat: int,
    fuse_method: str,
    freenoise: bool,
    driven_audio_mode: bool = False,
    driven_audio_strength: float = 1.0,
    unique_id=None,
    stage_label: str = "Sampling",
    vae_audio=None,
    preview_fixed_audio_latent=None,
    preview_fixed_raw_audio=None,
    keep_model_loaded: bool = False,
):
    """Standard ComfyUI native Context Windows sampling pass."""
    import comfy.sample
    try:
        import latent_preview
    except Exception:
        latent_preview = None

    m = model.clone()
    _clear_context_wrappers(m)
    _reset_step_cache_options(m)
    m.model_options["context_handler"] = comfy.context_windows.IndexListContextHandler(
        context_schedule=comfy.context_windows.get_matching_context_schedule(
            comfy.context_windows.ContextSchedules.STATIC_STANDARD
        ),
        fuse_method=comfy.context_windows.get_matching_fuse_method(fuse_method),
        context_length=ctx_len_lat,
        context_overlap=ctx_ov_lat,
        context_stride=1,
        closed_loop=False,
        dim=2,
        freenoise=bool(freenoise),
        cond_retain_index_list=[],
        split_conds_to_windows=bool(isinstance(conditioning, (list, tuple)) and len(conditioning) > 1),
        latent_retain_index_list=[],
        causal_window_fix=False,
    )
    comfy.context_windows.create_prepare_sampling_wrapper(m)
    if bool(freenoise):
        comfy.context_windows.create_sampler_sample_wrapper(m)

    guider = _make_basic_guider(m, conditioning)
    dev = comfy.model_management.intermediate_device()
    aligned_samples = _align_av_samples_device(latent_image["samples"], device=dev)
    denoise_mask = None
    if driven_audio_mode and isinstance(aligned_samples, comfy.nested_tensor.NestedTensor):
        v_s, a_s = aligned_samples.unbind()
        v_m = torch.ones((v_s.shape[0], 1, v_s.shape[2], 1, 1), dtype=torch.float32, device=dev)
        a_m_val = float(max(0.0, min(1.0, 1.0 - float(driven_audio_strength))))
        a_m = torch.full((a_s.shape[0], 1, 1, a_s.shape[-1]), a_m_val, dtype=torch.float32, device=dev)
        denoise_mask = comfy.nested_tensor.NestedTensor((v_m, a_m))

    samples = comfy.sample.fix_empty_latent_channels(guider.model_patcher, aligned_samples, denoise_mask)
    noise = _prepare_window_noise(None, samples, int(base_seed))

    n_steps_hint = max(1, int(sigmas.shape[-1]) - 1)
    live_prev = _H3CCLivePreviewSession(
        unique_id,
        vae_audio=vae_audio,
        fixed_audio_latent=preview_fixed_audio_latent,
        fixed_raw_audio=preview_fixed_raw_audio,
    ) if unique_id is not None else None
    if live_prev is not None:
        live_prev.attach(guider.model_patcher, label=stage_label)
        callback = None
    else:
        callback = latent_preview.prepare_callback(guider.model_patcher, n_steps_hint) if latent_preview is not None else None

    try:
        res = guider.sample(
            noise,
            samples,
            sampler,
            sigmas,
            denoise_mask=denoise_mask,
            callback=callback,
            disable_pbar=False,
            seed=int(base_seed),
        )
    finally:
        if live_prev is not None:
            live_prev.close()
        _release_cloned_patcher(m, model, unload=not keep_model_loaded)
        del guider, m
    out_latent = latent_image.copy()
    out_latent["samples"] = res
    out_latent.pop("noise_mask", None)
    return out_latent




def _run_single_pass(
    model,
    conditioning,
    latent_image,
    base_seed: int,
    sampler,
    sigmas,
    driven_audio_mode: bool = False,
    driven_audio_strength: float = 1.0,
    unique_id=None,
    stage_label: str = "Sampling",
    vae_audio=None,
    preview_fixed_audio_latent=None,
    preview_fixed_raw_audio=None,
    keep_model_loaded: bool = False,
):
    """Single full-length sampling pass with no Context Windows / CCW splitting."""
    import comfy.sample
    try:
        import latent_preview
    except Exception:
        latent_preview = None

    m = model.clone()
    _clear_context_wrappers(m)
    _reset_step_cache_options(m)

    guider = _make_basic_guider(m, conditioning)
    dev = comfy.model_management.intermediate_device()
    aligned_samples = _align_av_samples_device(latent_image["samples"], device=dev)
    denoise_mask = None
    if driven_audio_mode and isinstance(aligned_samples, comfy.nested_tensor.NestedTensor):
        v_s, a_s = aligned_samples.unbind()
        v_m = torch.ones((v_s.shape[0], 1, v_s.shape[2], 1, 1), dtype=torch.float32, device=dev)
        a_m_val = float(max(0.0, min(1.0, 1.0 - float(driven_audio_strength))))
        a_m = torch.full((a_s.shape[0], 1, 1, a_s.shape[-1]), a_m_val, dtype=torch.float32, device=dev)
        denoise_mask = comfy.nested_tensor.NestedTensor((v_m, a_m))

    samples = comfy.sample.fix_empty_latent_channels(guider.model_patcher, aligned_samples, denoise_mask)
    noise = _prepare_window_noise(None, samples, int(base_seed))

    n_steps_hint = max(1, int(sigmas.shape[-1]) - 1)
    live_prev = _H3CCLivePreviewSession(
        unique_id,
        vae_audio=vae_audio,
        fixed_audio_latent=preview_fixed_audio_latent,
        fixed_raw_audio=preview_fixed_raw_audio,
    ) if unique_id is not None else None
    if live_prev is not None:
        live_prev.attach(guider.model_patcher, label=stage_label)
        callback = None
    else:
        callback = latent_preview.prepare_callback(guider.model_patcher, n_steps_hint) if latent_preview is not None else None

    logging.info("[H3-Context-Chain] Single pass (fuse_method=none) | seed=%d", int(base_seed))
    try:
        res = guider.sample(
            noise,
            samples,
            sampler,
            sigmas,
            denoise_mask=denoise_mask,
            callback=callback,
            disable_pbar=False,
            seed=int(base_seed),
        )
    finally:
        if live_prev is not None:
            live_prev.close()
        _release_cloned_patcher(m, model, unload=not keep_model_loaded)
        del guider, m
    out_latent = latent_image.copy()
    out_latent["samples"] = res
    out_latent.pop("noise_mask", None)
    return out_latent


class ComfyUIH3ContextChain:
    """All-in-One MiniMax H3 Context Conditioning + Chained CCW Sampler + Latent Upscale + Deflicker."""

    @classmethod
    def INPUT_TYPES(cls):
        import comfy.samplers
        samplers = list(getattr(comfy.samplers.KSampler, "SAMPLERS", ["res_multistep", "euler"]))
        schedulers = list(getattr(comfy.samplers.KSampler, "SCHEDULERS", ["simple", "normal"]))
        fuse_list = ["chained-ccw", "none"] + list(
            getattr(comfy.context_windows.ContextFuseMethods, "LIST_STATIC", ["pyramid", "overlap-linear", "flat", "relative"])
        )
        p2_fuse_list = ["same"] + fuse_list
        return {
            "required": {
                "model": ("MODEL", {"tooltip": "MiniMax H3 Ref2VA model."}),
                "clip": ("CLIP",),
                "vae_video": ("VAE", {"tooltip": "MiniMax H3 Video VAE (used for Ref2VA encoding and final video decoding)."}),
                "vae_audio": ("VAE", {"tooltip": "MiniMax H3 Audio VAE (used for Ref2VA audio encoding and 1st-pass audio decoding)."}),
                "duration_sec": ("FLOAT", {
                    "default": 15.0,
                    "min": 0.2,
                    "max": 150.0,
                    "step": 0.1,
                    "tooltip": "Target video duration in seconds (24 fps, snapped up to H3's 17k+5 frame grid).",
                }),
                "width": ("INT", {
                    "default": 864,
                    "min": 32,
                    "max": nodes.MAX_RESOLUTION,
                    "step": 32,
                }),
                "height": ("INT", {
                    "default": 480,
                    "min": 32,
                    "max": nodes.MAX_RESOLUTION,
                    "step": 32,
                }),
                "context_length": ("INT", {
                    "default": 124,
                    "min": 22,
                    "max": nodes.MAX_RESOLUTION,
                    "step": 17,
                }),
                "context_overlap": ("INT", {
                    "default": 39,
                    "min": 5,
                    "max": nodes.MAX_RESOLUTION,
                    "step": 17,
                }),
                "ref_image_size": (["match", "max"], {"default": "max"}),
                "prompt_join_mode": (["global_then_window", "window_then_global"], {"default": "global_then_window"}),
                "fuse_method": (fuse_list, {"default": "chained-ccw"}),
                "freenoise": ("BOOLEAN", {"default": False}),
                "sampler_name": (samplers, {"default": "res_multistep" if "res_multistep" in samplers else samplers[0]}),
                "scheduler": (schedulers, {"default": "simple" if "simple" in schedulers else schedulers[0]}),
                "steps": ("INT", {"default": 8, "min": 1, "max": 100, "step": 1}),
                "noise_seed": ("INT", {"default": 0, "min": 0, "max": 0xFFFFFFFFFFFFFFFF}),
                "anchor_strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05}),
                "audio_anchor_strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05}),
                "audio_crossfade": ("INT", {"default": 2, "min": 0, "max": 16, "step": 1}),
                "seed_offset_per_window": ("BOOLEAN", {"default": True}),
                "enable_latent_upscale": ("BOOLEAN", {"default": True}),
                "upscale_scale": ("FLOAT", {"default": 1.5, "min": 1.0, "max": 4.0, "step": 0.1}),
                "upscale_steps": ("INT", {"default": 3, "min": 1, "max": 50, "step": 1}),
                "upscale_denoise": ("FLOAT", {"default": 0.30, "min": 0.05, "max": 1.0, "step": 0.05}),
                "enable_tiled_decode": ("BOOLEAN", {"default": False}),
                "enable_deflicker": ("BOOLEAN", {"default": True}),
                "deflicker_strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05}),
                "deflicker_direction": (["bidirectional", "forward", "backward"], {"default": "bidirectional"}),
                "deflicker_threshold": ("FLOAT", {"default": 0.10, "min": 0.0, "max": 1.0, "step": 0.01}),
                "prompts_state": ("STRING", {
                    "default": '{"global":"","windows":[""],"slotsCollapsed":false}',
                    "multiline": False,
                }),
                "audio_mode": (["reference", "driven"], {
                    "default": "reference",
                    "tooltip": "When ref_audio_1 is connected: 'reference' passes audio as Ref2VA conditioning; 'driven' encodes audio via vae_audio into the initial AV audio latent.",
                }),
                "audio_driven_strength": ("FLOAT", {
                    "default": 1.0,
                    "min": 0.0,
                    "max": 1.0,
                    "step": 0.05,
                    "tooltip": "In 'driven' mode, controls how much initial audio latent is retained vs. noised (1.0 = full driven audio latent; 0.0 = pure noise).",
                }),
                "upscale_fuse_method": (p2_fuse_list, {
                    "default": "same",
                    "tooltip": "Pass 2 (Latent Upscale) context window mode. 'same' follows fuse_method; select 'chained-ccw' or 'pyramid' (FreeNoise OFF) for seam-free static backgrounds.",
                }),
                "strip_refs_pass2": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Remove minimax_refs from Pass 2 (Latent Upscale) conditioning to speed up high-res refinement and lower VRAM. Safe at low denoise (0.25-0.35); turn OFF for high denoise.",
                }),
                "enable_disk_cache": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Persist Conditioning & Ref2VA cache to ComfyUI/user/h3cc_cache/cond_cache so re-runs after restarts or crashes skip CLIP/VAE encoding.",
                }),
                "enable_codecopsd": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Optional bridge to official ComfyUI-CodecOPSD (if installed) for faster Ref2VA Pass 1 denoising via codec-guided reference token pruning.",
                }),
                "codecopsd_lora": ("STRING", {
                    "default": "",
                    "multiline": False,
                    "tooltip": "CodecOPSD LoRA filename (e.g. codecopsd_minimax_h3_ref2va_v1.5.safetensors) used when enable_codecopsd is ON (lora_scope=auto).",
                }),
            },
            "optional": _H3ContextOptionalDict({
                "latent_upscale_model": ("LATENT_UPSCALE_MODEL", {"tooltip": "Optional MiniMax H3 3D Latent Upscaler model. Skipped when unconnected."}),
                "optical_flow_model": ("OPTICAL_FLOW", {"tooltip": "Optional Optical Flow model for VideoDeflicker. Skipped when unconnected."}),
                "width_in": ("INT", {"forceInput": True}),
                "height_in": ("INT", {"forceInput": True}),
                "duration_in": ("FLOAT", {"forceInput": True}),
                "ctx_len_in": ("INT", {"forceInput": True}),
                "overlap_in": ("INT", {"forceInput": True}),
                "prompt_global": ("STRING", {"forceInput": True}),
                "prompt_1": ("STRING", {"forceInput": True}),
                "ref_image_1": ("IMAGE",),
                "ref_video_1": ("IMAGE",),
                "ref_video_audio_1": ("AUDIO",),
                "ref_audio_1": ("AUDIO",),
            }),
            "hidden": {
                "unique_id": "UNIQUE_ID",
            },
        }

    @classmethod
    def VALIDATE_INPUTS(cls, **kwargs):
        return True

    @classmethod
    def IS_CHANGED(cls, prompts_state="{}", fuse_method="chained-ccw", unique_id=None, **kwargs):
        if str(fuse_method) != "chained-ccw":
            return ""
        try:
            parsed = json.loads(prompts_state) if isinstance(prompts_state, str) and prompts_state.strip() else {}
            if isinstance(parsed, dict) and bool(parsed.get("resumeEnabled", False)):
                meta = _read_resume_meta(unique_id)
                return f"resume:{parsed.get('resumeFrom', 'auto')}:{meta.get('updated_at', time.time()) if meta else time.time()}"
        except Exception:
            pass
        return ""

    RETURN_TYPES = ("IMAGE", "AUDIO", "FLOAT")
    RETURN_NAMES = ("image", "audio", "fps")
    FUNCTION = "execute"
    CATEGORY = "model/conditioning/minimax"
    DESCRIPTION = (
        "All-in-One MiniMax H3 Ref2VA node with Context Windows (Chained CCW & Native), "
        "built-in Sampler, Latent Upscale (with clean 1st-pass audio isolation), VAE Decode, and VideoDeflicker."
    )

    def execute(
        self,
        model,
        clip,
        vae_video,
        vae_audio,
        duration_sec,
        width,
        height,
        context_length,
        context_overlap,
        ref_image_size="max",
        audio_mode="reference",
        audio_driven_strength=1.0,
        prompt_join_mode="global_then_window",
        fuse_method="chained-ccw",
        freenoise=False,
        sampler_name="res_multistep",
        scheduler="simple",
        steps=8,
        noise_seed=0,
        anchor_strength=1.0,
        audio_anchor_strength=1.0,
        audio_crossfade=2,
        seed_offset_per_window=True,
        enable_latent_upscale=True,
        upscale_scale=1.5,
        upscale_steps=3,
        upscale_denoise=0.30,
        upscale_fuse_method="same",
        strip_refs_pass2=True,
        enable_disk_cache=True,
        enable_codecopsd=False,
        codecopsd_lora="",
        enable_tiled_decode=False,
        enable_deflicker=True,
        deflicker_strength=1.0,
        deflicker_direction="bidirectional",
        deflicker_threshold=0.10,
        prompts_state="{}",
        latent_upscale_model=None,
        optical_flow_model=None,
        width_in=None,
        height_in=None,
        duration_in=None,
        ctx_len_in=None,
        overlap_in=None,
        prompt_global=None,
        unique_id=None,
        **kwargs,
    ):
        import comfy.samplers

        _t_run_start = time.perf_counter()
        _phase_times = {}

        # Remember Audio VAE via weakref so Resume Preview can decode completed audio without pinning VRAM
        _remember_audio_vae(unique_id, vae_audio)

        # 1. Resolve geometry & context schedule
        eff_width = int(width_in) if width_in is not None and int(width_in) > 0 else int(width)
        eff_height = int(height_in) if height_in is not None and int(height_in) > 0 else int(height)
        w_px = max(CANVAS_MULTIPLE, round(eff_width / CANVAS_MULTIPLE) * CANVAS_MULTIPLE)
        h_px = max(CANVAS_MULTIPLE, round(eff_height / CANVAS_MULTIPLE) * CANVAS_MULTIPLE)

        from_duration_in = duration_in is not None and float(duration_in) > 0
        eff_duration_sec = float(duration_in) if from_duration_in else float(duration_sec)
        raw_frames = max(5, int(round(eff_duration_sec * FPS)))

        from_ctx_len_in = ctx_len_in is not None and int(ctx_len_in) > 0
        from_overlap_in = overlap_in is not None and int(overlap_in) > 0
        eff_ctx_len = int(ctx_len_in) if from_ctx_len_in else int(context_length)
        eff_ctx_ov = int(overlap_in) if from_overlap_in else int(context_overlap)

        info = compute_h3_static_windows(raw_frames, eff_ctx_len, eff_ctx_ov)
        aligned_frames = info["aligned_total"]
        aligned_ctx_len = info["aligned_ctx_len"]
        aligned_ctx_ov = info["aligned_ctx_ov"]
        ctx_len_lat = info["ctx_len_lat"]
        ctx_ov_lat = info["ctx_ov_lat"]
        use_none = str(fuse_method) == "none"
        windows = [(0, info["total_lat"])] if use_none else info["windows"]
        num_windows = len(windows)

        # 2. Conditioning stage (0% -> 20%)
        _check_interrupted()
        _send_h3cc_progress(unique_id, "Conditioning...", 0.04, -1, num_windows)
        latent, frame_count = _empty_av_latent(w_px, h_px, aligned_frames)

        global_prompt = ""
        window_prompts = []
        resume_enabled = False
        resume_from = "auto"
        try:
            parsed = json.loads(prompts_state) if isinstance(prompts_state, str) and prompts_state.strip() else {}
            if isinstance(parsed, dict):
                global_prompt = str(parsed.get("global", "") or "")
                raw_w = parsed.get("windows", [])
                if isinstance(raw_w, list):
                    window_prompts = [str(x or "") for x in raw_w]
                resume_enabled = bool(parsed.get("resumeEnabled", False))
                rf = str(parsed.get("resumeFrom", "auto") or "auto").strip()
                if rf:
                    resume_from = rf
                if "previewOpen" in parsed and unique_id is not None:
                    _init_live_preview_enabled_default(unique_id, bool(parsed.get("previewOpen", True)))
        except Exception:
            global_prompt = ""
            window_prompts = []
            resume_enabled = False
            resume_from = "auto"

        # Load & validate optional Resume checkpoint (Pass 1 chained-ccw only, toggle-gated)
        use_ccw = str(fuse_method) == "chained-ccw"
        resume_ckpt = None
        if resume_enabled and use_ccw:
            cand_ckpt = _load_resume_checkpoint(unique_id)
            if cand_ckpt is not None:
                if (
                    int(cand_ckpt.get("w_px", -1)) == int(w_px)
                    and int(cand_ckpt.get("h_px", -1)) == int(h_px)
                    and int(cand_ckpt.get("aligned_frames", -1)) == int(aligned_frames)
                    and int(cand_ckpt.get("total_lat", -1)) == int(info["total_lat"])
                ):
                    resume_ckpt = cand_ckpt
                    logging.info(
                        "[H3-Context-Chain] Resume checkpoint loaded (stage=%s, from=%s, p1=%s/%s, p2=%s/%s).",
                        resume_ckpt.get("stage"),
                        resume_from,
                        resume_ckpt.get("p1_completed"),
                        len(resume_ckpt.get("p1_windows") or []),
                        resume_ckpt.get("p2_completed", 0),
                        len(resume_ckpt.get("p2_windows") or []),
                    )
                else:
                    logging.warning(
                        "[H3-Context-Chain] Resume checkpoint geometry mismatch (saved %sx%s %sf vs current %sx%s %sf); starting fresh.",
                        cand_ckpt.get("w_px"), cand_ckpt.get("h_px"), cand_ckpt.get("aligned_frames"),
                        w_px, h_px, aligned_frames,
                    )
            else:
                logging.info("[H3-Context-Chain] Resume enabled but no checkpoint found; starting fresh.")

        if prompt_global is not None:
            global_prompt = str(prompt_global)

        # Resolve per-window prompts up front so we can check the cross-run CPU LRU cache
        resolved_prompts = []
        for i in range(num_windows):
            ext_p = kwargs.get(f"prompt_{i + 1}")
            w_text = str(ext_p) if ext_p is not None else (window_prompts[i] if i < len(window_prompts) else "")
            resolved_prompts.append(_join_prompts(global_prompt, w_text, prompt_join_mode))

        # Ensure HTTP status route is registered once PromptServer is ready
        _register_h3cc_routes()

        # Check optional CodecOPSD availability when requested (V1.5 supports lora_scope='all', allowed in all fuse modes)
        use_opsd = False
        opsd_cond_key = None
        if bool(enable_codecopsd):
            opsd_cond_key, opsd_lora_key = _find_codecopsd_nodes()
            if opsd_cond_key and opsd_lora_key:
                use_opsd = True
                if str(fuse_method) == "chained-ccw":
                    logging.info(
                        "[H3-Context-Chain] CodecOPSD enabled with chained-ccw (V1.5 LoRA recommended; disable if image-only reference drift occurs)."
                    )
            else:
                logging.warning(
                    "[H3-Context-Chain] enable_codecopsd=True but official ComfyUI-CodecOPSD Ref2VA nodes were not found; falling back to standard Ref2VA."
                )

        # Pre-resolve Pass 1 & Pass 2 resume targets BEFORE conditioning so completed windows are skipped
        do_upscale = bool(enable_latent_upscale) and (latent_upscale_model is not None)
        skip_pass1 = False
        p1_resume_idx = 0
        p1_resume_v = None
        p1_resume_a = None
        if resume_ckpt is not None:
            ck_stage = str(resume_ckpt.get("stage", ""))
            ck_p1_wins = [tuple(x) for x in (resume_ckpt.get("p1_windows") or [])]
            ck_p1_done = int(resume_ckpt.get("p1_completed", 0) or 0)
            ck_p1_v = resume_ckpt.get("p1_out_v")
            ck_p1_a = resume_ckpt.get("p1_out_a")

            if resume_from == "pass2" and ck_stage in ("pass1_done", "pass2_ccw") and isinstance(ck_p1_v, torch.Tensor):
                skip_pass1 = True
            elif resume_from == "auto" and ck_stage in ("pass1_done", "pass2_ccw") and isinstance(ck_p1_v, torch.Tensor):
                skip_pass1 = True
            elif use_ccw and ck_p1_wins == list(windows) and isinstance(ck_p1_v, torch.Tensor):
                if resume_from == "auto":
                    if 0 < ck_p1_done < num_windows:
                        p1_resume_idx = ck_p1_done
                        p1_resume_v = ck_p1_v
                        p1_resume_a = ck_p1_a
                elif resume_from.startswith("p1_w"):
                    try:
                        req_w = int(resume_from[4:])
                    except Exception:
                        req_w = 1
                    # 1-indexed window k means W1..W{k-1} are kept, resume from index k-1
                    if 2 <= req_w <= min(num_windows, ck_p1_done + 1):
                        p1_resume_idx = req_w - 1
                        p1_resume_v = ck_p1_v
                        p1_resume_a = ck_p1_a

        def _compute_pass2_plan(opsd_active: bool):
            up_w_v = max(CANVAS_MULTIPLE, round((w_px * float(upscale_scale)) / CANVAS_MULTIPLE) * CANVAS_MULTIPLE)
            up_h_v = max(CANVAS_MULTIPLE, round((h_px * float(upscale_scale)) / CANVAS_MULTIPLE) * CANVAS_MULTIPLE)
            raw_f = str(upscale_fuse_method or "same").strip()
            p2_f = str(fuse_method) if raw_f in ("", "same", "None") else raw_f
            p2_cl = aligned_ctx_len
            p2_co = aligned_ctx_ov
            p2_cl_lat = ctx_len_lat
            p2_co_lat = ctx_ov_lat
            eff_strip = bool(strip_refs_pass2) or opsd_active
            vram_cap = _calc_pass2_vram_cap_frames(up_w_v, up_h_v, strip_refs_pass2=eff_strip)
            guard_note = None
            if vram_cap > 0 and aligned_frames > vram_cap:
                if p2_f == "none" and raw_f in ("", "same", "None"):
                    p2_f = "chained-ccw"
                    p2_cl = vram_cap
                    p2_co = _calc_pass2_guard_overlap(p2_cl, aligned_ctx_ov)
                    guard_note = ("switch", p2_cl, aligned_ctx_ov, p2_co)
                elif p2_f != "none" and p2_cl > vram_cap:
                    p2_cl = vram_cap
                    p2_co = _calc_pass2_guard_overlap(p2_cl, aligned_ctx_ov)
                    guard_note = ("cap", p2_cl, aligned_ctx_ov, p2_co)
                p2_inf = compute_h3_static_windows(aligned_frames, p2_cl, p2_co)
                p2_cl = p2_inf["aligned_ctx_len"]
                p2_co = p2_inf["aligned_ctx_ov"]
                p2_cl_lat = p2_inf["ctx_len_lat"]
                p2_co_lat = p2_inf["ctx_ov_lat"]
                p2_wins = p2_inf["windows"]
            else:
                p2_wins = info["windows"]
            p2_un = p2_f == "none"
            p2_uc = p2_f == "chained-ccw"
            p2_nw = 1 if p2_un else len(p2_wins)
            p2_ri = 0
            p2_rv = None
            if (
                skip_pass1
                and resume_ckpt is not None
                and resume_from == "auto"
                and p2_uc
                and str(resume_ckpt.get("stage", "")) == "pass2_ccw"
                and int(resume_ckpt.get("up_w", -1)) == int(up_w_v)
                and int(resume_ckpt.get("up_h", -1)) == int(up_h_v)
                and [tuple(x) for x in (resume_ckpt.get("p2_windows") or [])] == list(p2_wins)
                and isinstance(resume_ckpt.get("p2_out_v"), torch.Tensor)
            ):
                ck_p2_done = int(resume_ckpt.get("p2_completed", 0) or 0)
                if 0 < ck_p2_done < p2_nw:
                    p2_ri = ck_p2_done
                    p2_rv = resume_ckpt["p2_out_v"]
            return {
                "up_w": up_w_v,
                "up_h": up_h_v,
                "p2_fuse": p2_f,
                "p2_ctx_len": p2_cl,
                "p2_ctx_ov": p2_co,
                "p2_ctx_len_lat": p2_cl_lat,
                "p2_ctx_ov_lat": p2_co_lat,
                "p2_windows": p2_wins,
                "p2_use_none": p2_un,
                "p2_use_ccw": p2_uc,
                "p2_num_windows": p2_nw,
                "p2_resume_idx": p2_ri,
                "p2_resume_v": p2_rv,
                "guard_note": guard_note,
            }

        def _compute_needed_cond_indices(p2_plan_dict):
            if skip_pass1:
                if not do_upscale:
                    return set(), False
                need_refs_p2 = not (bool(strip_refs_pass2) or use_opsd)
                if p2_plan_dict["p2_use_ccw"]:
                    p2_wins = p2_plan_dict["p2_windows"]
                    p2_nw = p2_plan_dict["p2_num_windows"]
                    p2_ri = p2_plan_dict["p2_resume_idx"]
                    needed = set()
                    for j in range(p2_ri, p2_nw):
                        s_l, e_l = p2_wins[j]
                        c_idx = _select_ccw_cond_index(
                            win_idx=j,
                            num_windows=p2_nw,
                            num_conds=num_windows,
                            s_lat=s_l,
                            e_lat=e_l,
                            total_lat=info["total_lat"],
                            cond_windows=windows,
                        )
                        needed.add(c_idx)
                    return needed, need_refs_p2
                return set(range(num_windows)), need_refs_p2
            if use_ccw and p1_resume_idx > 0 and not do_upscale:
                return set(range(p1_resume_idx, num_windows)), True
            return set(range(num_windows)), True

        p2_plan = _compute_pass2_plan(use_opsd) if do_upscale else None
        needed_cond_indices, need_ref_blocks = _compute_needed_cond_indices(p2_plan)
        if len(needed_cond_indices) < num_windows:
            logging.info(
                "[H3-Context-Chain] Resume conditioning skip active: encoding only %d/%d window(s) (needed=%s, need_refs=%s).",
                len(needed_cond_indices),
                num_windows,
                sorted(i + 1 for i in needed_cond_indices),
                need_ref_blocks,
            )

        # Handle Audio-Driven (ref_audio_1) with CPU LRU cache (skipped when Pass 1 is skipped via Resume)
        driven_audio_lat = None
        driven_raw_audio = None
        use_driven_audio = False
        ref_audio_1 = kwargs.get("ref_audio_1")
        if ref_audio_1 is not None and str(audio_mode) == "driven":
            use_driven_audio = True
            driven_raw_audio = ref_audio_1
            if not skip_pass1:
                init_v, init_a = latent["samples"].unbind()
                tgt_aud_t = int(init_a.shape[-1])
                aud_cache_key = (id(vae_audio), _fingerprint_audio(ref_audio_1), tgt_aud_t)
                cached_aud_lat = _H3CC_DRIVEN_AUDIO_CACHE.get(aud_cache_key)
                if cached_aud_lat is not None:
                    _H3CC_DRIVEN_AUDIO_CACHE.move_to_end(aud_cache_key)
                    enc_a = cached_aud_lat.to(device=init_a.device, dtype=init_a.dtype)
                    logging.info("[H3-Context-Chain] Driven audio latent cache HIT (target_t=%d)", tgt_aud_t)
                else:
                    enc_a = _prepare_driven_audio_latent(vae_audio, ref_audio_1, tgt_aud_t, device=init_a.device)
                    _lru_put(_H3CC_DRIVEN_AUDIO_CACHE, aud_cache_key, enc_a.detach().to("cpu"), _H3CC_DRIVEN_AUDIO_CACHE_MAX)
                driven_audio_lat = enc_a.to(device=init_a.device, dtype=init_a.dtype)
                strength_a = float(max(0.0, min(1.0, float(audio_driven_strength))))
                latent["samples"] = comfy.nested_tensor.NestedTensor((init_v, driven_audio_lat))
                logging.info(
                    "[H3-Context-Chain] Audio mode=driven (ref_audio_1): audio latent shape=%s (target_t=%d, strength=%.2f)",
                    tuple(driven_audio_lat.shape),
                    tgt_aud_t,
                    strength_a,
                )

        # Build content-addressed fingerprints for per-window & shared Ref2VA caching
        has_ref_image = any(kwargs.get(f"ref_image_{idx}") is not None for idx in range(1, 10))
        has_ref_video = any(kwargs.get(f"ref_video_{idx}") is not None for idx in range(1, 4))
        has_ref_audio = any(
            kwargs.get(f"ref_audio_{idx}") is not None and not (idx == 1 and use_driven_audio)
            for idx in range(1, 4)
        )
        has_any_ref = has_ref_image or has_ref_video or has_ref_audio
        img_fps = tuple(_fingerprint_tensor(kwargs.get(f"ref_image_{idx}")) for idx in range(1, 10))
        vid_fps = tuple(
            (_fingerprint_tensor(kwargs.get(f"ref_video_{idx}")), _fingerprint_audio(kwargs.get(f"ref_video_audio_{idx}")))
            for idx in range(1, 4)
        )
        aud_fps = tuple(
            "driven" if (idx == 1 and use_driven_audio) else _fingerprint_audio(kwargs.get(f"ref_audio_{idx}"))
            for idx in range(1, 4)
        )

        # Shared Ref2VA signature (prompt-independent so editing one window's prompt never re-encodes refs!)
        std_ref_sig_ram = (
            str(ref_image_size),
            (w_px, h_px) if ref_image_size == "match" else None,
            frame_count if has_ref_video else None,
            str(audio_mode),
            img_fps,
            vid_fps,
            aud_fps,
        )
        std_ref_sig_disk = [
            "v037_ref",
            str(ref_image_size),
            [w_px, h_px] if ref_image_size == "match" else None,
            int(frame_count) if has_ref_video else None,
            str(audio_mode),
            list(img_fps),
            [list(x) for x in vid_fps],
            list(aud_fps),
        ]
        opsd_ref_sig_ram = (
            str(ref_image_size),
            (w_px, h_px),
            frame_count,
            str(audio_mode),
            img_fps,
            vid_fps,
            aud_fps,
        )
        opsd_ref_sig_disk = [
            "v037_opsd",
            str(ref_image_size),
            [w_px, h_px],
            int(frame_count),
            str(audio_mode),
            list(img_fps),
            [list(x) for x in vid_fps],
            list(aud_fps),
        ]

        ran_conditioning_encode = False
        combined_cond = [] if not needed_cond_indices else None
        if combined_cond is not None:
            _send_h3cc_progress(unique_id, "Conditioning (resume skipped)", 0.20, -1, num_windows)

        # --- Path A: Optional CodecOPSD (per-window RAM + Disk LRU cache, skipping completed resume windows) ---
        if combined_cond is None and use_opsd:
            opsd_imgs = None
            opsd_vids = None
            opsd_vauds = None
            opsd_auds = None
            opsd_per_win = [None] * num_windows
            opsd_ram_hits = 0
            opsd_disk_hits = 0
            opsd_encoded = 0
            opsd_resume_skipped = 0
            try:
                for i, full_prompt in enumerate(resolved_prompts):
                    _check_interrupted()
                    if i not in needed_cond_indices:
                        opsd_resume_skipped += 1
                        continue
                    w_ram_key = (id(clip), id(vae_video), id(vae_audio), opsd_ref_sig_ram, full_prompt)
                    w_disk_key = _make_stable_disk_key([opsd_ref_sig_disk, full_prompt]) if bool(enable_disk_cache) else None

                    cached_w = _H3CC_OPSD_WIN_CACHE.get(w_ram_key)
                    if cached_w is not None:
                        _H3CC_OPSD_WIN_CACHE.move_to_end(w_ram_key)
                        opsd_per_win[i] = cached_w
                        opsd_ram_hits += 1
                    elif w_disk_key is not None and (disk_w := _disk_cache_get(w_disk_key, prefix="opsd_", expected_type=list)) is not None:
                        _lru_put(_H3CC_OPSD_WIN_CACHE, w_ram_key, disk_w, _H3CC_OPSD_WIN_CACHE_MAX)
                        opsd_per_win[i] = disk_w
                        opsd_disk_hits += 1
                    else:
                        if opsd_imgs is None:
                            opsd_imgs = [kwargs.get(f"ref_image_{idx}") for idx in range(1, 10) if kwargs.get(f"ref_image_{idx}") is not None]
                            opsd_vids = []
                            opsd_vauds = []
                            for idx in range(1, 4):
                                vf = kwargs.get(f"ref_video_{idx}")
                                if vf is not None:
                                    opsd_vids.append(vf)
                                    opsd_vauds.append(kwargs.get(f"ref_video_audio_{idx}"))
                            opsd_auds = [
                                kwargs.get(f"ref_audio_{idx}")
                                for idx in range(1, 4)
                                if kwargs.get(f"ref_audio_{idx}") is not None and not (idx == 1 and use_driven_audio)
                            ]
                        ran_conditioning_encode = True
                        opsd_encoded += 1
                        _send_h3cc_progress(unique_id, f"CodecOPSD Cond W{i + 1}/{num_windows}", 0.06 + 0.14 * (i / max(1, num_windows)), i, num_windows)
                        cond_raw = _encode_window_with_codecopsd(
                            opsd_cond_key,
                            clip=clip,
                            vae_video=vae_video,
                            vae_audio=vae_audio,
                            prompt=full_prompt,
                            width=w_px,
                            height=h_px,
                            frame_count=frame_count,
                            ref_image_size=ref_image_size,
                            ref_images=opsd_imgs,
                            ref_videos=opsd_vids,
                            ref_video_audios=opsd_vauds,
                            ref_audios=opsd_auds,
                        )
                        cond_cpu = _move_structure_to_cpu(cond_raw)
                        _lru_put(_H3CC_OPSD_WIN_CACHE, w_ram_key, cond_cpu, _H3CC_OPSD_WIN_CACHE_MAX)
                        if w_disk_key is not None:
                            _disk_cache_put(w_disk_key, cond_cpu, prefix="opsd_")
                        opsd_per_win[i] = cond_cpu

                first_opsd = next((c for c in opsd_per_win if c is not None), None)
                opsd_combined = []
                if first_opsd is not None:
                    for i in range(num_windows):
                        src_c = opsd_per_win[i] if opsd_per_win[i] is not None else first_opsd
                        opsd_combined.extend(_clone_cond_list(src_c))
                combined_cond = opsd_combined
                total_hits = opsd_ram_hits + opsd_disk_hits
                if opsd_encoded == 0:
                    tag = "disk cache" if opsd_disk_hits > 0 and opsd_ram_hits == 0 else "cached"
                    _send_h3cc_progress(unique_id, f"CodecOPSD Cond ({tag})", 0.20, -1, num_windows)
                logging.info(
                    "[H3-Context-Chain] CodecOPSD per-window cache: %d/%d needed windows cached (ram=%d, disk=%d, encoded=%d, resume_skipped=%d).",
                    total_hits, len(needed_cond_indices), opsd_ram_hits, opsd_disk_hits, opsd_encoded, opsd_resume_skipped,
                )
            except BaseException as e:
                if _is_interrupt_exc(e):
                    raise
                if not isinstance(e, Exception):
                    raise
                logging.warning("[H3-Context-Chain] CodecOPSD conditioning failed (%s); falling back to standard Ref2VA.", e)
                use_opsd = False
                if do_upscale:
                    p2_plan = _compute_pass2_plan(False)
                    needed_cond_indices, need_ref_blocks = _compute_needed_cond_indices(p2_plan)
                combined_cond = [] if not needed_cond_indices else None

        # --- Path B: Standard Ref2VA (2-tier cache: shared Ref2VA + per-window CLIP conditioning) ---
        if combined_cond is None:
            # Step B1: Check per-window CLIP cache first (lightweight, minimax_refs stripped), skipping completed resume windows
            win_conds_resolved = [None] * num_windows
            win_ram_keys = [None] * num_windows
            win_disk_keys = [None] * num_windows
            win_ram_hits = 0
            win_disk_hits = 0
            win_resume_skipped = 0
            missing_indices = []

            for i, full_prompt in enumerate(resolved_prompts):
                if i not in needed_cond_indices:
                    win_resume_skipped += 1
                    continue
                w_ram_key = (id(clip), std_ref_sig_ram, full_prompt)
                w_disk_key = _make_stable_disk_key([std_ref_sig_disk, full_prompt]) if bool(enable_disk_cache) else None
                win_ram_keys[i] = w_ram_key
                win_disk_keys[i] = w_disk_key

                cached_w = _H3CC_WIN_COND_CACHE.get(w_ram_key)
                if cached_w is not None:
                    _H3CC_WIN_COND_CACHE.move_to_end(w_ram_key)
                    win_conds_resolved[i] = cached_w
                    win_ram_hits += 1
                elif w_disk_key is not None and (disk_w := _disk_cache_get(w_disk_key, prefix="win_", expected_type=list)) is not None:
                    _lru_put(_H3CC_WIN_COND_CACHE, w_ram_key, disk_w, _H3CC_WIN_COND_CACHE_MAX)
                    win_conds_resolved[i] = disk_w
                    win_disk_hits += 1
                else:
                    missing_indices.append(i)

            # Step B2: Resolve shared Ref2VA (ref_items + ref_blocks) from cache or encode once.
            # Disk cache stores ONLY compact `ref_blocks` latents (10-100x smaller & faster I/O);
            # `ref_items` (pixel frames for Qwen3-VL) stay in RAM and rebuild cheaply only if needed after restart.
            def _build_qwen_ref_items_only():
                items = []
                for idx in range(1, 10):
                    img = kwargs.get(f"ref_image_{idx}")
                    if img is None:
                        continue
                    _check_interrupted()
                    ih = max(1, int(img.shape[1]))
                    iw = max(1, int(img.shape[2]))
                    scale = (
                        min(1.0, math.sqrt((w_px * h_px) / float(iw * ih)))
                        if ref_image_size == "match"
                        else min(1.0, REF_IMAGE_SHORT_EDGE / float(min(iw, ih)))
                    )
                    tw = max(CANVAS_MULTIPLE, round(iw * scale / CANVAS_MULTIPLE) * CANVAS_MULTIPLE)
                    th = max(CANVAS_MULTIPLE, round(ih * scale / CANVAS_MULTIPLE) * CANVAS_MULTIPLE)
                    items.append({"type": "image", "data": _resize(img[:1], tw, th, "disabled")})
                for idx in range(1, 4):
                    video_frames = kwargs.get(f"ref_video_{idx}")
                    soundtrack = kwargs.get(f"ref_video_audio_{idx}")
                    if video_frames is None:
                        continue
                    _check_interrupted()
                    n_in = min(int(video_frames.shape[0]), int(frame_count))
                    if n_in < 5:
                        raise ValueError("MiniMax H3 reference videos need at least 5 frames (~0.2s at 24 fps)")
                    while n_in % 17 != 5:
                        n_in -= 1
                    vh = max(1, int(video_frames.shape[1]))
                    vw = max(1, int(video_frames.shape[2]))
                    cw, ch = adapt_canvas(vw, vh)
                    if vw * vh < cw * ch:
                        cw = max(CANVAS_MULTIPLE, round(vw / CANVAS_MULTIPLE) * CANVAS_MULTIPLE)
                        ch = max(CANVAS_MULTIPLE, round(vh / CANVAS_MULTIPLE) * CANVAS_MULTIPLE)
                    if soundtrack is not None:
                        items.append({"type": "audio"})
                    sample_idx = list(range(0, n_in, FPS // 2))
                    sampled_src = video_frames[sample_idx]
                    qwen_frames = (
                        sampled_src.clone()
                        if (vh == ch and vw == cw and sampled_src.shape[-1] == 3)
                        else _resize(sampled_src, cw, ch, "disabled")
                    )
                    items.append({
                        "type": "video",
                        "data": qwen_frames,
                        "timestamps": [i / 2.0 for i in range(len(sample_idx))],
                    })
                for idx in range(1, 4):
                    audio = kwargs.get(f"ref_audio_{idx}")
                    if audio is None or (idx == 1 and use_driven_audio):
                        continue
                    items.append({"type": "audio"})
                return items

            ref_items = []
            ref_blocks = []
            ref_cache_src = "none"
            if has_any_ref and not need_ref_blocks:
                # Pass 2 resume with strip_refs_pass2=True: skip VAE ref_blocks encoding completely;
                # only build lightweight pixel ref_items for Qwen3-VL if any needed window missed CLIP cache.
                if missing_indices:
                    ref_items = _move_structure_to_cpu(_build_qwen_ref_items_only())
                    ref_cache_src = "qwen_only"
                else:
                    ref_cache_src = "skipped"
            elif has_any_ref:
                ref_ram_key = (id(vae_video), id(vae_audio), std_ref_sig_ram)
                ref_disk_key = _make_stable_disk_key(std_ref_sig_disk) if bool(enable_disk_cache) else None

                cached_ref = _H3CC_REF_CACHE.get(ref_ram_key)
                if cached_ref is not None:
                    _H3CC_REF_CACHE.move_to_end(ref_ram_key)
                    ref_blocks = cached_ref.get("ref_blocks", [])
                    ref_items = cached_ref.get("ref_items")
                    if missing_indices and ref_items is None:
                        ref_items = _move_structure_to_cpu(_build_qwen_ref_items_only())
                        cached_ref["ref_items"] = ref_items
                    elif ref_items is None:
                        ref_items = []
                    ref_cache_src = "ram"
                elif ref_disk_key is not None and (disk_ref := _disk_cache_get(ref_disk_key, prefix="refs_", expected_type=dict)) is not None:
                    ref_blocks = disk_ref.get("ref_blocks", [])
                    disk_items = disk_ref.get("ref_items")
                    if missing_indices and disk_items is None:
                        ref_items = _move_structure_to_cpu(_build_qwen_ref_items_only())
                    else:
                        ref_items = disk_items if isinstance(disk_items, list) else []
                    _lru_put(
                        _H3CC_REF_CACHE,
                        ref_ram_key,
                        {"ref_items": ref_items if (missing_indices or disk_items is not None) else None, "ref_blocks": ref_blocks},
                        _H3CC_REF_CACHE_MAX,
                    )
                    ref_cache_src = "disk"
                else:
                    ran_conditioning_encode = True
                    ref_cache_src = "encoded"
                    _send_h3cc_progress(unique_id, "Encoding Ref2VA...", 0.05, -1, num_windows)

                    for idx in range(1, 10):
                        img = kwargs.get(f"ref_image_{idx}")
                        if img is None:
                            continue
                        _check_interrupted()
                        ih = max(1, int(img.shape[1]))
                        iw = max(1, int(img.shape[2]))
                        if ref_image_size == "match":
                            scale = min(1.0, math.sqrt((w_px * h_px) / float(iw * ih)))
                        else:
                            scale = min(1.0, REF_IMAGE_SHORT_EDGE / float(min(iw, ih)))
                        tw = max(CANVAS_MULTIPLE, round(iw * scale / CANVAS_MULTIPLE) * CANVAS_MULTIPLE)
                        th = max(CANVAS_MULTIPLE, round(ih * scale / CANVAS_MULTIPLE) * CANVAS_MULTIPLE)
                        resized = _resize(img[:1], tw, th, "disabled")
                        ref_items.append({"type": "image", "data": resized})
                        if vae_video is not None:
                            z = vae_video.encode(resized)
                            ref_blocks.append({
                                "kind": "image",
                                "latent_h": th // 16,
                                "latent_w": tw // 16,
                                "latent": z,
                            })

                    for idx in range(1, 4):
                        video_frames = kwargs.get(f"ref_video_{idx}")
                        soundtrack = kwargs.get(f"ref_video_audio_{idx}")
                        if video_frames is None:
                            continue
                        _check_interrupted()
                        # Slice to frame_count & 17k+5 grid BEFORE Lanczos resizing (avoids resizing discarded frames)
                        n_in = min(int(video_frames.shape[0]), int(frame_count))
                        if n_in < 5:
                            raise ValueError("MiniMax H3 reference videos need at least 5 frames (~0.2s at 24 fps)")
                        while n_in % 17 != 5:
                            n_in -= 1
                        trimmed_video = video_frames[:n_in]
                        vh = max(1, int(trimmed_video.shape[1]))
                        vw = max(1, int(trimmed_video.shape[2]))
                        cw, ch = adapt_canvas(vw, vh)
                        if vw * vh < cw * ch:
                            cw = max(CANVAS_MULTIPLE, round(vw / CANVAS_MULTIPLE) * CANVAS_MULTIPLE)
                            ch = max(CANVAS_MULTIPLE, round(vh / CANVAS_MULTIPLE) * CANVAS_MULTIPLE)
                        # Resize in 64-frame chunks into a single preallocated buffer to avoid full-clip RAM spikes
                        if vh == ch and vw == cw and trimmed_video.shape[-1] == 3:
                            frames = trimmed_video
                        elif n_in <= 64:
                            frames = _resize(trimmed_video, cw, ch, "disabled")
                        else:
                            frames = torch.empty((n_in, ch, cw, 3), dtype=trimmed_video.dtype, device=trimmed_video.device)
                            for r_pos in range(0, n_in, 64):
                                r_end = min(n_in, r_pos + 64)
                                frames[r_pos:r_end].copy_(_resize(trimmed_video[r_pos:r_end], cw, ch, "disabled"))
                        if soundtrack is not None:
                            ref_items.append({"type": "audio"})
                        sample_idx = list(range(0, frames.shape[0], FPS // 2))
                        qwen_frames = frames[sample_idx].clone()
                        ref_items.append({
                            "type": "video",
                            "data": qwen_frames,
                            "timestamps": [i / 2.0 for i in range(len(sample_idx))],
                        })
                        if vae_video is None:
                            del frames, trimmed_video
                            continue
                        z = vae_video.encode(frames)
                        del frames, trimmed_video
                        gc.collect()
                        audio_latent, ref_audio_t = (None, 0)
                        if soundtrack is not None and vae_audio is not None:
                            audio_latent, ref_audio_t = _encode_ref_audio(vae_audio, soundtrack)
                        ref_blocks.append({
                            "kind": "video_audio" if ref_audio_t else "video",
                            "latent_t": z.shape[2],
                            "latent_h": ch // 16,
                            "latent_w": cw // 16,
                            "ref_audio_t": ref_audio_t,
                            "latent": z,
                            "audio_latent": audio_latent,
                        })

                    for idx in range(1, 4):
                        audio = kwargs.get(f"ref_audio_{idx}")
                        if audio is None or (idx == 1 and use_driven_audio):
                            continue
                        _check_interrupted()
                        ref_items.append({"type": "audio"})
                        if vae_audio is not None:
                            audio_latent, ref_audio_t = _encode_ref_audio(vae_audio, audio)
                            ref_blocks.append({
                                "kind": "audio",
                                "ref_audio_t": ref_audio_t,
                                "audio_latent": audio_latent,
                            })

                    ref_blocks_cpu = _move_structure_to_cpu(ref_blocks)
                    ref_items_cpu = _move_structure_to_cpu(ref_items)
                    _lru_put(_H3CC_REF_CACHE, ref_ram_key, {"ref_items": ref_items_cpu, "ref_blocks": ref_blocks_cpu}, _H3CC_REF_CACHE_MAX)
                    if ref_disk_key is not None:
                        # Persist only lightweight ref_blocks latents to disk (10-100x smaller & faster)
                        _disk_cache_put(ref_disk_key, {"ref_blocks": ref_blocks_cpu}, prefix="refs_")
                    ref_items = ref_items_cpu
                    ref_blocks = ref_blocks_cpu

            # Step B3: Encode ONLY cache-missed windows via CLIP (deduplicating identical prompts)
            win_encoded = 0
            if missing_indices:
                ran_conditioning_encode = True
                miss_total = len(missing_indices)
                for m_pos, i in enumerate(missing_indices):
                    _check_interrupted()
                    full_prompt = resolved_prompts[i]
                    w_ram_key = win_ram_keys[i]
                    # Check RAM cache again in case an earlier missing window had the exact same prompt
                    cached_dup = _H3CC_WIN_COND_CACHE.get(w_ram_key)
                    if cached_dup is not None:
                        win_conds_resolved[i] = cached_dup
                        win_ram_hits += 1
                        continue
                    _send_h3cc_progress(
                        unique_id,
                        f"Conditioning W{i + 1}/{num_windows}" + (f" ({num_windows - miss_total} cached)" if miss_total < num_windows else ""),
                        0.06 + 0.14 * (m_pos / max(1, miss_total)),
                        i,
                        num_windows,
                    )
                    tokens = clip.tokenize(full_prompt, minimax_ref_items=ref_items)
                    cond_text_only = clip.encode_from_tokens_scheduled(tokens)
                    cond_text_cpu = _move_structure_to_cpu(_strip_minimax_refs(cond_text_only))
                    _lru_put(_H3CC_WIN_COND_CACHE, w_ram_key, cond_text_cpu, _H3CC_WIN_COND_CACHE_MAX)
                    if win_disk_keys[i] is not None:
                        _disk_cache_put(win_disk_keys[i], cond_text_cpu, prefix="win_")
                    win_conds_resolved[i] = cond_text_cpu
                    win_encoded += 1

            # Step B4: Assemble full combined_cond with shared ref_blocks (zero duplication in RAM)
            first_valid_win = next((c for c in win_conds_resolved if c is not None), None)
            combined_cond = []
            if first_valid_win is not None:
                for i in range(num_windows):
                    src_c = win_conds_resolved[i] if win_conds_resolved[i] is not None else first_valid_win
                    cond_i = _clone_cond_list(src_c)
                    if ref_blocks:
                        cond_i = node_helpers.conditioning_set_values(cond_i, {"minimax_refs": ref_blocks})
                    combined_cond.extend(cond_i)

            total_win_hits = win_ram_hits + win_disk_hits
            if not ran_conditioning_encode:
                tag = "disk cache" if (win_disk_hits > 0 or ref_cache_src == "disk") and win_ram_hits == 0 else "cached"
                _send_h3cc_progress(unique_id, f"Conditioning ({tag})", 0.20, -1, num_windows)
            logging.info(
                "[H3-Context-Chain] Per-window conditioning cache: %d/%d needed windows cached (ram=%d, disk=%d, encoded=%d, resume_skipped=%d) | refs=%s.",
                total_win_hits, len(needed_cond_indices), win_ram_hits, win_disk_hits, win_encoded, win_resume_skipped, ref_cache_src,
            )

        _phase_times["cond"] = time.perf_counter() - _t_run_start

        # Always evict Qwen3-VL / VAE after conditioning encode (even on 24GB/32GB GPUs) so DiT gets 100% VRAM
        # without Dynamic VRAM spilling DiT blocks to System RAM; keep DiT warm if already loaded.
        if ran_conditioning_encode:
            _unload_other_models([model], "Conditioning -> Pass 1", min_free_gb=0.0)

        # Log concise Pass 1 diagnostic state (VRAM, loaded models, ref shapes, CodecOPSD, live preview)
        try:
            ref_desc = []
            if isinstance(combined_cond, list) and combined_cond:
                rbs = combined_cond[0][1].get("minimax_refs") if isinstance(combined_cond[0][1], dict) else None
                for rb in (rbs or []):
                    if isinstance(rb, dict):
                        rk = rb.get("kind", "?")
                        if "latent_w" in rb and "latent_h" in rb:
                            rt = f"x{rb['latent_t']}t" if "latent_t" in rb else ""
                            ref_desc.append(f"{rk}:{rb['latent_w']*16}x{rb['latent_h']*16}{rt}")
                        else:
                            ref_desc.append(str(rk))
            logging.info(
                "[H3-Context-Chain] Pass 1 ready: %dx%d %df (%dW, steps=%d, ref_size=%s, refs=[%s], opsd=%s, live_prev=%s) | VRAM %.1f/%.1fGB | loaded=[%s]",
                w_px, h_px, aligned_frames, num_windows, int(steps), str(ref_image_size),
                ", ".join(ref_desc) if ref_desc else "none",
                bool(use_opsd),
                _is_live_preview_enabled(unique_id, default=True),
                _get_free_vram_gb(), _get_total_vram_gb(),
                _describe_loaded_models(),
            )
        except Exception:
            pass

        # 3. Pass 1 Sampling (20% -> 58%)
        _t_p1_start = time.perf_counter()
        _check_interrupted()
        sampler = comfy.samplers.sampler_object(sampler_name)

        if skip_pass1:
            _send_h3cc_progress(unique_id, "Resumed (Pass 1 skipped)", 0.58, -1, num_windows)
            logging.info("[H3-Context-Chain] Resume: skipped Pass 1 using saved checkpoint (stage=%s).", resume_ckpt.get("stage"))
            p1_v = resume_ckpt["p1_out_v"].detach().to(device=comfy.model_management.intermediate_device(), copy=True)
            p1_a_cpu = (
                resume_ckpt["p1_out_a"].detach().to("cpu", copy=True)
                if isinstance(resume_ckpt.get("p1_out_a"), torch.Tensor)
                else None
            )
            del latent
        else:
            p1_model = model
            if use_opsd:
                try:
                    p1_model = _apply_codecopsd_lora_patch(model, codecopsd_lora)
                    logging.info("[H3-Context-Chain] Applied optional CodecOPSD LoRA patch for Pass 1.")
                except Exception as e:
                    if _is_interrupt_exc(e):
                        raise
                    logging.warning("[H3-Context-Chain] CodecOPSD LoRA patch failed (%s); running Pass 1 with base model.", e)
                    p1_model = model

            sigmas_p1 = _calculate_sigmas(p1_model, scheduler, int(steps), 1.0)

            def _on_p1_ccw_win_done(done_cnt, total_cnt, cur_out_v, cur_out_a, cur_e_lat, cur_e_aud):
                if total_cnt <= 1 and not do_upscale:
                    return
                is_done = done_cnt >= total_cnt
                st_name = "pass1_done" if is_done else "pass1_ccw"
                meta = {
                    "stage": st_name,
                    "w_px": int(w_px),
                    "h_px": int(h_px),
                    "aligned_frames": int(aligned_frames),
                    "p1_completed": int(done_cnt),
                    "p1_total": int(total_cnt),
                    "p2_completed": 0,
                    "p2_total": 0,
                }
                payload = {
                    "version": 1,
                    "stage": st_name,
                    "w_px": int(w_px),
                    "h_px": int(h_px),
                    "aligned_frames": int(aligned_frames),
                    "total_lat": int(info["total_lat"]),
                    "p1_ctx_len": int(aligned_ctx_len),
                    "p1_ctx_ov": int(aligned_ctx_ov),
                    "p1_windows": [list(x) for x in windows],
                    "p1_completed": int(done_cnt),
                    "p1_out_v": cur_out_v.detach().to("cpu"),
                    "p1_out_a": cur_out_a.detach().to("cpu") if isinstance(cur_out_a, torch.Tensor) else None,
                    "p1_prev_e_lat": int(cur_e_lat),
                    "p1_prev_e_aud": int(cur_e_aud),
                }
                _save_resume_checkpoint(unique_id, payload, meta)

            keep_p1_loaded = bool(do_upscale) and (p1_model is model)
            try:
                if use_none:
                    _send_h3cc_progress(unique_id, "Sampling (Single)...", 0.25, 0, 1)
                    pass1_latent = _run_single_pass(
                        model=p1_model,
                        conditioning=combined_cond,
                        latent_image=latent,
                        base_seed=int(noise_seed),
                        sampler=sampler,
                        sigmas=sigmas_p1,
                        driven_audio_mode=bool(use_driven_audio),
                        driven_audio_strength=float(audio_driven_strength),
                        unique_id=unique_id,
                        stage_label="Sampling",
                        vae_audio=vae_audio,
                        preview_fixed_raw_audio=driven_raw_audio if (use_driven_audio and float(audio_driven_strength) >= 0.999) else None,
                        keep_model_loaded=keep_p1_loaded,
                    )
                elif use_ccw:
                    pass1_latent = _run_chained_ccw_pass(
                        model=p1_model,
                        conditioning=combined_cond,
                        latent_image=latent,
                        base_seed=int(noise_seed),
                        sampler=sampler,
                        sigmas=sigmas_p1,
                        context_length=aligned_ctx_len,
                        context_overlap=aligned_ctx_ov,
                        anchor_strength=float(anchor_strength),
                        audio_anchor_strength=float(audio_anchor_strength),
                        audio_crossfade=int(audio_crossfade),
                        seed_offset_per_window=bool(seed_offset_per_window),
                        unique_id=unique_id,
                        stage_prefix="Sampling",
                        prog_start=0.20,
                        prog_end=0.58,
                        driven_audio_mode=bool(use_driven_audio),
                        driven_audio_strength=float(audio_driven_strength),
                        cond_windows=windows,
                        resume_start_idx=p1_resume_idx,
                        resume_init_v=p1_resume_v,
                        resume_init_a=p1_resume_a,
                        on_window_done=_on_p1_ccw_win_done,
                        vae_audio=vae_audio,
                        preview_fixed_raw_audio=driven_raw_audio if (use_driven_audio and float(audio_driven_strength) >= 0.999) else None,
                        keep_model_loaded=keep_p1_loaded,
                    )
                else:
                    _send_h3cc_progress(unique_id, "Sampling...", 0.25, -1, num_windows)
                    pass1_latent = _run_native_cw_pass(
                        model=p1_model,
                        conditioning=combined_cond,
                        latent_image=latent,
                        base_seed=int(noise_seed),
                        sampler=sampler,
                        sigmas=sigmas_p1,
                        ctx_len_lat=ctx_len_lat,
                        ctx_ov_lat=ctx_ov_lat,
                        fuse_method=str(fuse_method),
                        freenoise=bool(freenoise),
                        driven_audio_mode=bool(use_driven_audio),
                        driven_audio_strength=float(audio_driven_strength),
                        unique_id=unique_id,
                        stage_label="Sampling",
                        vae_audio=vae_audio,
                        preview_fixed_raw_audio=driven_raw_audio if (use_driven_audio and float(audio_driven_strength) >= 0.999) else None,
                        keep_model_loaded=keep_p1_loaded,
                    )
            finally:
                if p1_model is not model:
                    _release_cloned_patcher(p1_model, model)
                p1_model = None
                p1_resume_v = None
                p1_resume_a = None

            # Preserve clean Pass 1 audio latent on CPU and immediately release Pass 1 wrapper
            # (prevents 2nd-pass AAC NaN corruption AND avoids pinning Pass 1 video latent during Pass 2)
            p1_samples = pass1_latent["samples"]
            if isinstance(p1_samples, comfy.nested_tensor.NestedTensor):
                p1_v, p1_a = p1_samples.unbind()
            else:
                p1_v, p1_a = p1_samples, None
            p1_a_cpu = p1_a.detach().to("cpu") if isinstance(p1_a, torch.Tensor) else p1_a
            del pass1_latent, p1_samples, p1_a, latent



        _phase_times["pass1"] = time.perf_counter() - _t_p1_start
        video_tensor_for_decode = p1_v

        # 4. Pass 2 Latent Upscale (58% -> 80%) — skipped cleanly if disabled or model unconnected
        _t_p2_start = time.perf_counter()
        p2_num_windows_logged = 0
        if bool(enable_latent_upscale) and latent_upscale_model is None:
            logging.info("[H3-Context-Chain] enable_latent_upscale=True but latent_upscale_model is not connected; skipping upscale.")

        if do_upscale:
            _check_interrupted()
            _maybe_soft_empty_cache(force=False)
            _send_h3cc_progress(unique_id, "Upscaling latent...", 0.60, -1, num_windows)
            if p2_plan is None:
                p2_plan = _compute_pass2_plan(use_opsd)
            up_w = p2_plan["up_w"]
            up_h = p2_plan["up_h"]
            p2_fuse = p2_plan["p2_fuse"]
            p2_ctx_len = p2_plan["p2_ctx_len"]
            p2_ctx_ov = p2_plan["p2_ctx_ov"]
            p2_ctx_len_lat = p2_plan["p2_ctx_len_lat"]
            p2_ctx_ov_lat = p2_plan["p2_ctx_ov_lat"]
            p2_windows = p2_plan["p2_windows"]
            p2_use_none = p2_plan["p2_use_none"]
            p2_use_ccw = p2_plan["p2_use_ccw"]
            p2_num_windows = p2_plan["p2_num_windows"]
            p2_num_windows_logged = p2_num_windows
            p2_resume_idx = p2_plan["p2_resume_idx"]
            p2_resume_v = p2_plan["p2_resume_v"]
            if p2_plan["guard_note"] is not None:
                g_kind, g_cl, g_orig_ov, g_co = p2_plan["guard_note"]
                if g_kind == "switch":
                    logging.info(
                        "[H3-Context-Chain] Pass 2 VRAM guard: switched 'same(none)' -> 'chained-ccw' "
                        "(len=%df, ov=%d->%df) for %dx%d (%df).",
                        g_cl, g_orig_ov, g_co, up_w, up_h, aligned_frames,
                    )
                else:
                    logging.info(
                        "[H3-Context-Chain] Pass 2 VRAM guard: capped context_length %d -> %df "
                        "(ov %d -> %df) for %dx%d.",
                        aligned_ctx_len, g_cl, g_orig_ov, g_co, up_w, up_h,
                    )

            # Keep CPU copy of p1_v so Pass 2 checkpoints remain rewindable to Pass 2 start
            p1_v_cpu_for_ckpt = p1_v.detach().to("cpu")

            if p2_resume_idx > 0 and p2_resume_v is not None:
                up_v_tensor = p2_resume_v.detach().to(device=comfy.model_management.intermediate_device(), copy=True)
                logging.info(
                    "[H3-Context-Chain] Resume: loaded Pass 2 upscaled buffer (skipping LatentUpscaleModel, resuming W%d/%d).",
                    p2_resume_idx + 1, p2_num_windows,
                )
                del p1_v, video_tensor_for_decode
            else:
                # Separate video latent -> upscale -> re-concat with Pass 1 audio latent
                (up_v_dict,) = _call_comfy_node(
                    "MiniMaxH3LatentUpscaleWithModel",
                    model=latent_upscale_model,
                    samples={"samples": p1_v},
                    width=int(up_w),
                    height=int(up_h),
                )
                up_v_tensor = up_v_dict["samples"]
                del p1_v, video_tensor_for_decode, up_v_dict

            if p1_a_cpu is not None:
                p1_a_aligned = (
                    p1_a_cpu.to(device=up_v_tensor.device, dtype=up_v_tensor.dtype)
                    if isinstance(p1_a_cpu, torch.Tensor)
                    else p1_a_cpu
                )
                up_av_latent = {"samples": comfy.nested_tensor.NestedTensor((up_v_tensor, p1_a_aligned))}
            else:
                up_av_latent = {"samples": up_v_tensor}

            _check_interrupted()
            p2_model = model
            try:
                if float(upscale_denoise) < 0.85:
                    p2_model, applied_sh2, orig_sh2 = _clamp_h3_refine_shift(model, _REFINE_MAX_SHIFT)
                    if orig_sh2 is not None and applied_sh2 is not None and orig_sh2 > applied_sh2 + 1e-3:
                        logging.info(
                            "[H3-Context-Chain] Auto-clamped video shift for Pass 2 refine (denoise=%.2f): %.1f -> %.1f",
                            float(upscale_denoise), orig_sh2, applied_sh2,
                        )

                sigmas_p2 = _calculate_sigmas(p2_model, scheduler, int(upscale_steps), float(upscale_denoise))
                if sigmas_p2.numel() > 1:
                    # Strip minimax_refs in Pass 2 when requested (or when Pass 1 used CodecOPSD pruned refs on base model)
                    if bool(strip_refs_pass2) or use_opsd:
                        p2_cond = _strip_minimax_refs(combined_cond)
                        logging.info("[H3-Context-Chain] Pass 2 running without minimax_refs (strip_refs_pass2=%s, codecopsd=%s).", bool(strip_refs_pass2), use_opsd)
                    else:
                        p2_cond = combined_cond

                    def _on_p2_ccw_win_done(done_cnt, total_cnt, cur_out_v, cur_out_a, cur_e_lat, cur_e_aud):
                        if done_cnt >= total_cnt:
                            return
                        meta = {
                            "stage": "pass2_ccw",
                            "w_px": int(w_px),
                            "h_px": int(h_px),
                            "up_w": int(up_w),
                            "up_h": int(up_h),
                            "aligned_frames": int(aligned_frames),
                            "p1_completed": int(num_windows),
                            "p1_total": int(num_windows),
                            "p2_completed": int(done_cnt),
                            "p2_total": int(total_cnt),
                        }
                        payload = {
                            "version": 1,
                            "stage": "pass2_ccw",
                            "w_px": int(w_px),
                            "h_px": int(h_px),
                            "aligned_frames": int(aligned_frames),
                            "total_lat": int(info["total_lat"]),
                            "p1_ctx_len": int(aligned_ctx_len),
                            "p1_ctx_ov": int(aligned_ctx_ov),
                            "p1_windows": [list(x) for x in windows],
                            "p1_completed": int(num_windows),
                            "p1_out_v": p1_v_cpu_for_ckpt,
                            "p1_out_a": p1_a_cpu,
                            "up_w": int(up_w),
                            "up_h": int(up_h),
                            "p2_ctx_len": int(p2_ctx_len),
                            "p2_ctx_ov": int(p2_ctx_ov),
                            "p2_windows": [list(x) for x in p2_windows],
                            "p2_completed": int(done_cnt),
                            "p2_out_v": cur_out_v.detach().to("cpu"),
                            "p2_prev_e_lat": int(cur_e_lat),
                        }
                        _save_resume_checkpoint(unique_id, payload, meta)

                    if p2_use_none:
                        _send_h3cc_progress(unique_id, "Upscaling (Single)...", 0.65, 0, 1)
                        pass2_latent = _run_single_pass(
                            model=p2_model,
                            conditioning=p2_cond,
                            latent_image=up_av_latent,
                            base_seed=int(noise_seed),
                            sampler=sampler,
                            sigmas=sigmas_p2,
                            driven_audio_mode=bool(use_driven_audio),
                            driven_audio_strength=float(audio_driven_strength),
                            unique_id=unique_id,
                            stage_label="Upscaling",
                            vae_audio=vae_audio,
                            preview_fixed_audio_latent=p1_a_cpu,
                            preview_fixed_raw_audio=driven_raw_audio if (use_driven_audio and float(audio_driven_strength) >= 0.999) else None,
                        )
                    elif p2_use_ccw:
                        pass2_latent = _run_chained_ccw_pass(
                            model=p2_model,
                            conditioning=p2_cond,
                            latent_image=up_av_latent,
                            base_seed=int(noise_seed),
                            sampler=sampler,
                            sigmas=sigmas_p2,
                            context_length=p2_ctx_len,
                            context_overlap=p2_ctx_ov,
                            anchor_strength=float(anchor_strength),
                            audio_anchor_strength=float(audio_anchor_strength),
                            audio_crossfade=int(audio_crossfade),
                            seed_offset_per_window=bool(seed_offset_per_window),
                            unique_id=unique_id,
                            stage_prefix="Upscaling",
                            prog_start=0.62,
                            prog_end=0.80,
                            driven_audio_mode=bool(use_driven_audio),
                            driven_audio_strength=float(audio_driven_strength),
                            cond_windows=windows,
                            resume_start_idx=p2_resume_idx,
                            resume_init_v=p2_resume_v,
                            resume_init_a=None,
                            on_window_done=_on_p2_ccw_win_done if use_ccw else None,
                            vae_audio=vae_audio,
                            preview_fixed_audio_latent=p1_a_cpu,
                            preview_fixed_raw_audio=driven_raw_audio if (use_driven_audio and float(audio_driven_strength) >= 0.999) else None,
                        )
                    else:
                        _send_h3cc_progress(unique_id, "Upscaling...", 0.65, -1, p2_num_windows)
                        pass2_latent = _run_native_cw_pass(
                            model=p2_model,
                            conditioning=p2_cond,
                            latent_image=up_av_latent,
                            base_seed=int(noise_seed),
                            sampler=sampler,
                            sigmas=sigmas_p2,
                            ctx_len_lat=p2_ctx_len_lat,
                            ctx_ov_lat=p2_ctx_ov_lat,
                            fuse_method=p2_fuse,
                            freenoise=bool(freenoise),
                            driven_audio_mode=bool(use_driven_audio),
                            driven_audio_strength=float(audio_driven_strength),
                            unique_id=unique_id,
                            stage_label="Upscaling",
                            vae_audio=vae_audio,
                            preview_fixed_audio_latent=p1_a_cpu,
                            preview_fixed_raw_audio=driven_raw_audio if (use_driven_audio and float(audio_driven_strength) >= 0.999) else None,
                        )
                    del p2_cond
                    p2_s = pass2_latent["samples"]
                    video_tensor_for_decode = p2_s.unbind()[0] if isinstance(p2_s, comfy.nested_tensor.NestedTensor) else p2_s
                    del pass2_latent, p2_s, up_av_latent, up_v_tensor
                else:
                    video_tensor_for_decode = up_v_tensor
                    del up_av_latent
            finally:
                if p2_model is not model:
                    _release_cloned_patcher(p2_model, model)
                p2_model = None

        _phase_times["pass2"] = (time.perf_counter() - _t_p2_start) if do_upscale else 0.0
        del combined_cond
        resume_ckpt = None
        if "p1_v_cpu_for_ckpt" in locals():
            del p1_v_cpu_for_ckpt
        _unload_other_models([vae_video, vae_audio], "Sampling -> VAE Decode", min_free_gb=8.0)

        # 5. VAE Decoding (80% -> 90%) — pass video-only tensor to VAEDecode
        _t_vae_start = time.perf_counter()
        _check_interrupted()
        _send_h3cc_progress(unique_id, "VAE decoding...", 0.82, -1, num_windows)
        if bool(enable_tiled_decode):
            (images,) = _call_comfy_node(
                "VAEDecodeTiled",
                samples={"samples": video_tensor_for_decode},
                vae=vae_video,
                tile_size=512,
                overlap=64,
                temporal_size=128,
                temporal_overlap=8,
            )
        else:
            (images,) = _call_comfy_node(
                "VAEDecode",
                samples={"samples": video_tensor_for_decode},
                vae=vae_video,
            )
        del video_tensor_for_decode

        # Audio decode: fast-path raw driven audio when audio_driven_strength == 1.0 (skips Audio VAE load & decode)
        _check_interrupted()
        target_audio_sec = aligned_frames / float(FPS)
        if use_driven_audio and float(audio_driven_strength) >= 0.999 and driven_raw_audio is not None:
            audio_out = _trim_or_pad_audio_waveform(driven_raw_audio, target_audio_sec)
            if audio_out is None:
                audio_out = _make_silent_audio(target_audio_sec)
            else:
                logging.info("[H3-Context-Chain] Driven audio fast-path (strength=1.00): bypassed VAEDecodeAudio.")
        elif p1_a_cpu is not None:
            (audio_out,) = _call_comfy_node(
                "VAEDecodeAudio",
                samples={"samples": p1_a_cpu},
                vae=vae_audio,
            )
            audio_out = _sanitize_audio(audio_out)
        else:
            audio_out = _make_silent_audio(target_audio_sec)
        del p1_a_cpu
        _phase_times["vae"] = time.perf_counter() - _t_vae_start
        gc.collect()

        # 6. VideoDeflicker (90% -> 98%) — skipped cleanly if disabled or optical_flow_model unconnected
        _t_def_start = time.perf_counter()
        do_deflicker = bool(enable_deflicker) and (optical_flow_model is not None) and float(deflicker_strength) > 0.0
        if bool(enable_deflicker) and optical_flow_model is None:
            logging.info("[H3-Context-Chain] enable_deflicker=True but optical_flow_model is not connected; skipping deflicker.")

        if do_deflicker:
            _check_interrupted()
            _send_h3cc_progress(unique_id, "Deflickering...", 0.92, -1, num_windows)
            (images,) = _call_comfy_node(
                "VideoDeflicker",
                optical_flow=optical_flow_model,
                images=images,
                strength=float(deflicker_strength),
                direction=str(deflicker_direction),
                threshold=float(deflicker_threshold),
            )
        _phase_times["deflicker"] = (time.perf_counter() - _t_def_start) if do_deflicker else 0.0
        _total_elapsed = time.perf_counter() - _t_run_start
        logging.info(
            "[H3-Context-Chain] Timing: Cond=%.1fs | Pass1=%.1fs (%dW) | Pass2=%.1fs (%dW) | VAE=%.1fs | Deflicker=%.1fs | Total=%.1fs",
            _phase_times.get("cond", 0.0),
            _phase_times.get("pass1", 0.0),
            num_windows,
            _phase_times.get("pass2", 0.0),
            p2_num_windows_logged,
            _phase_times.get("vae", 0.0),
            _phase_times.get("deflicker", 0.0),
            _total_elapsed,
        )

        if use_ccw:
            _clear_resume_checkpoint(unique_id, notify=True)
        _send_h3cc_progress(unique_id, "Completed", 1.0, -1, num_windows)
        return {
            "ui": {
                "h3cc_resolved": [{
                    "duration_sec": round(eff_duration_sec, 2),
                    "aligned_frames": int(aligned_frames),
                    "width": int(w_px),
                    "height": int(h_px),
                    "ctx_len": int(aligned_ctx_len),
                    "overlap": int(aligned_ctx_ov),
                    "from_duration_in": bool(from_duration_in),
                    "from_ctx_len_in": bool(from_ctx_len_in),
                    "from_overlap_in": bool(from_overlap_in),
                    "resume_cleared": bool(use_ccw),
                }]
            },
            "result": (images, audio_out, float(FPS)),
        }




def _slice_av_tensor(obj, s_lat: int, e_lat: int, s_aud: int, e_aud: int, dev=None, copy: bool = False):
    """Slice either a NestedTensor((video, audio)) or plain video tensor to the target window."""
    if obj is None:
        return None
    if isinstance(obj, comfy.nested_tensor.NestedTensor):
        v, a = obj.unbind()
        sv = v[:, :, s_lat:e_lat] if v is not None else None
        sa = a[:, :, :, s_aud:e_aud] if a is not None else None
        if dev is not None:
            if sv is not None:
                sv = sv.detach().to(dev, copy=copy)
            if sa is not None:
                sa = sa.detach().to(dev, copy=copy)
        return comfy.nested_tensor.NestedTensor((sv, sa))
    sv = obj[:, :, s_lat:e_lat]
    if dev is not None:
        sv = sv.detach().to(dev, copy=copy)
    return sv


def _expand_mask_to_shape(mask, target_shape, device):
    """Broadcast or slice a denoise_mask tensor to match target_shape (video or audio)."""
    if mask is None:
        return torch.ones(target_shape, dtype=torch.float32, device=device)
    m = mask.detach().to(device=device, dtype=torch.float32)
    while m.ndim < len(target_shape):
        m = m.unsqueeze(1)
    # Broadcast spatially/channel-wise if needed, keeping temporal dim exact
    if m.shape != target_shape:
        try:
            m = torch.broadcast_to(m, target_shape).clone()
        except Exception:
            m = torch.ones(target_shape, dtype=torch.float32, device=device)
    else:
        m = m.clone()
    return m


def _ccw_window_callback(orig_cb, win_shapes, was_packed: bool = True):
    """Replace CFGGuider.sample()'s full-sequence packed preview callback closure with one
    that unpacks using the current CCW window shapes. Returns orig_cb unchanged if the
    closure does not match ComfyUI's packed callback wrapper."""
    if not was_packed or orig_cb is None or win_shapes is None or len(win_shapes) < 2:
        return orig_cb
    cells = getattr(orig_cb, "__closure__", None)
    if not cells or len(cells) != 2:
        return orig_cb
    if getattr(getattr(orig_cb, "__code__", None), "co_name", "") != "callback":
        return orig_cb
    inner_cb = None
    full_shapes = None
    for cell in cells:
        try:
            v = cell.cell_contents
        except ValueError:
            return orig_cb
        if callable(v):
            inner_cb = v
        elif isinstance(v, (list, tuple)):
            full_shapes = v
    if inner_cb is None or full_shapes is None or len(full_shapes) != len(win_shapes):
        return orig_cb
    unpack = getattr(comfy.utils, "unpack_latents", None) or getattr(
        comfy.nested_tensor, "unpack_latents", None
    )
    if not callable(unpack):
        return orig_cb
    shapes = [tuple(t) for t in win_shapes]

    def window_callback(step, x0, x, total_steps):
        try:
            if isinstance(x0, torch.Tensor) and x0.ndim < 5:
                x0 = comfy.nested_tensor.NestedTensor(unpack(x0, shapes))
            if isinstance(x, torch.Tensor) and x.ndim < 5:
                x = comfy.nested_tensor.NestedTensor(unpack(x, shapes))
        except Exception as e:
            logging.debug("[H3-Context-Chain (Standalone)] per-window callback unpack skipped: %s", e)
        return inner_cb(step, x0, x, total_steps)

    return window_callback


def _move_mask_to_device(mask, target_device):
    """Move a per-window denoise_mask (Tensor or NestedTensor) onto target_device."""
    if mask is None or target_device is None:
        return mask
    if isinstance(mask, comfy.nested_tensor.NestedTensor):
        parts = mask.unbind()
        moved = tuple(
            p.to(target_device) if (isinstance(p, torch.Tensor) and p.device != target_device) else p
            for p in parts
        )
        return comfy.nested_tensor.NestedTensor(moved)
    if hasattr(mask, "to"):
        if getattr(mask, "device", None) != target_device:
            return mask.to(target_device)
    return mask


def _create_standalone_ccw_outer_sample_wrapper(
    context_length: int,
    context_overlap: int,
    anchor_strength: float = 1.0,
    audio_anchor_strength: float = 1.0,
    audio_crossfade: int = 2,
    seed_offset_per_window: bool = True,
    split_conds_to_windows: bool = True,
):
    """Build a WrappersMP.OUTER_SAMPLE wrapper for sequential Chained Context Windows (CCW)."""
    v_mask_val = float(max(0.0, min(1.0, 1.0 - float(anchor_strength))))
    a_mask_val = float(max(0.0, min(1.0, 1.0 - float(audio_anchor_strength))))

    def h3_ccw_outer_sample_wrapper(
        executor,
        noise,
        latent_image,
        sampler,
        sigmas,
        denoise_mask=None,
        callback=None,
        disable_pbar=False,
        seed=None,
        **kwargs,
    ):
        latent_shapes = kwargs.get("latent_shapes", None)
        was_packed = False
        unpack_fn = getattr(comfy.utils, "unpack_latents", None) or getattr(comfy.nested_tensor, "unpack_latents", None)
        pack_fn = getattr(comfy.utils, "pack_latents", None) or getattr(comfy.nested_tensor, "pack_latents", None)

        is_av = isinstance(latent_image, comfy.nested_tensor.NestedTensor)
        if is_av:
            full_v, full_a = latent_image.unbind()
        elif (
            latent_shapes is not None
            and isinstance(latent_shapes, (list, tuple))
            and len(latent_shapes) == 2
            and len(latent_shapes[0]) == 5
            and callable(unpack_fn)
            and callable(pack_fn)
            and isinstance(latent_image, torch.Tensor)
            and latent_image.ndim < 5
        ):
            full_v, full_a = unpack_fn(latent_image, latent_shapes)
            is_av = True
            was_packed = True
        else:
            full_v, full_a = latent_image, None

        if full_v is None or not isinstance(full_v, torch.Tensor) or full_v.ndim < 5:
            return executor(
                noise, latent_image, sampler, sigmas,
                denoise_mask=denoise_mask, callback=callback, disable_pbar=disable_pbar, seed=seed,
                **kwargs,
            )

        total_lat = int(full_v.shape[2])
        total_aud = int(full_a.shape[-1]) if full_a is not None else 0

        k_blocks = max(0, (total_lat - 2) // 5)
        est_total_frames = k_blocks * 17 + 5
        info = compute_h3_static_windows(est_total_frames, context_length, context_overlap)
        windows = info["windows"]
        num_windows = len(windows)

        # Single window fits natively: pass straight through with zero overhead
        if num_windows <= 1:
            return executor(
                noise, latent_image, sampler, sigmas,
                denoise_mask=denoise_mask, callback=callback, disable_pbar=disable_pbar, seed=seed,
                **kwargs,
            )

        unpacked_noise = noise
        if was_packed and isinstance(noise, torch.Tensor) and noise.ndim < 5:
            try:
                nv, na = unpack_fn(noise, latent_shapes)
                unpacked_noise = comfy.nested_tensor.NestedTensor((nv, na))
            except Exception:
                unpacked_noise = None

        in_v_mask = None
        in_a_mask = None
        if denoise_mask is not None:
            if isinstance(denoise_mask, comfy.nested_tensor.NestedTensor):
                in_v_mask, in_a_mask = denoise_mask.unbind()
            elif was_packed and isinstance(denoise_mask, torch.Tensor) and denoise_mask.ndim < 5:
                try:
                    in_v_mask, in_a_mask = unpack_fn(denoise_mask, latent_shapes)
                except Exception:
                    in_v_mask = denoise_mask
            else:
                in_v_mask = denoise_mask

        out_v = full_v.detach().to("cpu", copy=True)
        out_a = full_a.detach().to("cpu", copy=True) if full_a is not None else None

        guider = getattr(executor, "class_obj", None)
        orig_conds = getattr(guider, "conds", None) if guider is not None else None
        dev = full_v.device if full_v.device.type != "meta" else comfy.model_management.intermediate_device()
        base_seed = int(seed) if seed is not None else 0

        prev_e_lat = 0
        prev_e_aud = 0

        try:
            for i, (s_lat, e_lat) in enumerate(windows):
                _check_interrupted()
                s_blk = s_lat // 5
                e_blk = max(0, (e_lat - 2) // 5)
                s_frame = s_blk * 17
                e_frame = e_blk * 17 + 5

                if is_av and total_aud > 0:
                    s_aud = min(total_aud, max(0, int(round(s_frame * AUDIO_LATENT_FPS / FPS))))
                    if e_lat >= total_lat:
                        e_aud = total_aud
                    else:
                        e_aud = min(total_aud, max(s_aud + 1, int(round(e_frame * AUDIO_LATENT_FPS / FPS))))
                else:
                    s_aud, e_aud = 0, 0

                win_v = full_v[:, :, s_lat:e_lat].detach().to(dev, copy=True)
                win_a = full_a[:, :, :, s_aud:e_aud].detach().to(dev, copy=True) if is_av else None

                ov_lat = max(0, prev_e_lat - s_lat) if i > 0 else 0
                ov_aud = max(0, prev_e_aud - s_aud) if (i > 0 and is_av) else 0

                # Build per-window denoise_mask (preserving any upstream video/audio mask such as Audio-Driven)
                win_v_mask_in = in_v_mask[:, :, s_lat:e_lat] if (in_v_mask is not None and in_v_mask.ndim >= 3 and in_v_mask.shape[2] >= e_lat) else in_v_mask
                win_a_mask_in = in_a_mask[:, :, :, s_aud:e_aud] if (in_a_mask is not None and in_a_mask.ndim >= 4 and in_a_mask.shape[-1] >= e_aud) else in_a_mask

                need_mask = (i > 0 and ov_lat > 0) or (denoise_mask is not None)
                win_mask = None
                if need_mask:
                    v_m_shape = (win_v.shape[0], 1, win_v.shape[2], 1, 1) if win_v_mask_in is None else tuple(win_v_mask_in.shape)
                    v_mask = _expand_mask_to_shape(win_v_mask_in, v_m_shape, dev)
                    if i > 0 and ov_lat > 0:
                        win_v[:, :, :ov_lat] = out_v[:, :, s_lat:prev_e_lat].to(device=dev, dtype=win_v.dtype)
                        v_mask[:, :, :ov_lat] = torch.clamp(v_mask[:, :, :ov_lat], max=v_mask_val)

                    if is_av and win_a is not None:
                        a_m_shape = (win_a.shape[0], 1, 1, win_a.shape[-1]) if win_a_mask_in is None else tuple(win_a_mask_in.shape)
                        a_mask = _expand_mask_to_shape(win_a_mask_in, a_m_shape, dev)
                        if i > 0 and ov_aud > 0:
                            win_a[:, :, :, :ov_aud] = out_a[:, :, :, s_aud:prev_e_aud].to(device=dev, dtype=win_a.dtype)
                            a_mask[:, :, :, :ov_aud] = torch.clamp(a_mask[:, :, :, :ov_aud], max=a_mask_val)
                        win_mask = comfy.nested_tensor.NestedTensor((v_mask, a_mask))
                    else:
                        win_mask = v_mask

                win_samples = comfy.nested_tensor.NestedTensor((win_v, win_a)) if is_av else win_v
                win_seed = base_seed + (i if seed_offset_per_window else 0)

                if seed_offset_per_window or unpacked_noise is None:
                    win_noise = _prepare_window_noise(None, win_samples, win_seed)
                else:
                    win_noise = _slice_av_tensor(unpacked_noise, s_lat, e_lat, s_aud, e_aud, dev=dev, copy=True)

                # Optionally split multi-entry conditionings across windows (time-center aligned)
                if split_conds_to_windows and guider is not None and isinstance(orig_conds, dict):
                    win_conds = {}
                    for k, clist in orig_conds.items():
                        if isinstance(clist, list) and len(clist) > 1:
                            c_idx = _select_ccw_cond_index(
                                win_idx=i,
                                num_windows=num_windows,
                                num_conds=len(clist),
                                s_lat=s_lat,
                                e_lat=e_lat,
                                total_lat=total_lat,
                                cond_windows=None,
                            )
                            win_conds[k] = [clist[c_idx]]
                        else:
                            win_conds[k] = clist
                    guider.conds = win_conds

                win_kwargs = dict(kwargs)
                win_shapes = [win_v.shape, win_a.shape] if (is_av and win_a is not None) else [win_v.shape]
                if "latent_shapes" in win_kwargs and win_kwargs["latent_shapes"] is not None:
                    win_kwargs["latent_shapes"] = win_shapes

                exec_samples = win_samples
                exec_noise = win_noise
                exec_mask = win_mask
                if was_packed and is_av and callable(pack_fn):
                    pk_s = pack_fn((win_v, win_a))
                    exec_samples = pk_s[0] if isinstance(pk_s, tuple) else pk_s
                    nv_w, na_w = win_noise.unbind()
                    pk_n = pack_fn((nv_w, na_w))
                    exec_noise = pk_n[0] if isinstance(pk_n, tuple) else pk_n
                    if win_mask is not None and isinstance(win_mask, comfy.nested_tensor.NestedTensor):
                        mv_w, ma_w = win_mask.unbind()
                        mv_full = torch.broadcast_to(mv_w, win_v.shape).contiguous()
                        ma_full = torch.broadcast_to(ma_w, win_a.shape).contiguous()
                        pk_m = pack_fn((mv_full, ma_full))
                        exec_mask = pk_m[0] if isinstance(pk_m, tuple) else pk_m

                logging.info(
                    "[H3-Context-Chain (Standalone)] CCW W%d/%d | lat [%d:%d] (ov=%d) | aud [%d:%d] (ov=%d) | seed=%d",
                    i + 1, num_windows, s_lat, e_lat, ov_lat, s_aud, e_aud, ov_aud, win_seed,
                )

                if guider is not None and hasattr(guider, "model_patcher"):
                    _reset_step_cache_options(guider.model_patcher)
                if exec_mask is not None:
                    mask_dev = None
                    if guider is not None and getattr(guider, "model_patcher", None) is not None:
                        mask_dev = getattr(guider.model_patcher, "load_device", None)
                    if mask_dev is None:
                        mask_dev = comfy.model_management.get_torch_device()
                    try:
                        exec_mask = _move_mask_to_device(exec_mask, mask_dev)
                    except Exception as mask_err:
                        logging.debug("[H3-Context-Chain (Standalone)] window mask move to %s failed: %s", mask_dev, mask_err)
                win_cb = _ccw_window_callback(callback, win_shapes, was_packed=was_packed)
                res = executor(
                    exec_noise,
                    exec_samples,
                    sampler,
                    sigmas,
                    denoise_mask=exec_mask,
                    callback=win_cb,
                    disable_pbar=disable_pbar,
                    seed=win_seed,
                    **win_kwargs,
                )

                if is_av and isinstance(res, comfy.nested_tensor.NestedTensor):
                    res_v, res_a = res.unbind()
                elif was_packed and is_av and callable(unpack_fn) and isinstance(res, torch.Tensor) and res.ndim < 5:
                    res_v, res_a = unpack_fn(res, win_shapes)
                else:
                    res_v, res_a = res, None

                res_v_cpu = res_v.detach().to("cpu")
                res_a_cpu = res_a.detach().to("cpu") if res_a is not None else None

                if i == 0:
                    v_len = min(e_lat - s_lat, int(res_v_cpu.shape[2]))
                    if v_len > 0:
                        out_v[:, :, s_lat : s_lat + v_len] = res_v_cpu[:, :, :v_len]
                    if is_av and out_a is not None and res_a_cpu is not None:
                        a_len = min(e_aud - s_aud, int(res_a_cpu.shape[-1]))
                        if a_len > 0:
                            out_a[:, :, :, s_aud : s_aud + a_len] = res_a_cpu[:, :, :, :a_len]
                else:
                    v_new = min(e_lat - prev_e_lat, max(0, int(res_v_cpu.shape[2]) - ov_lat))
                    if v_new > 0:
                        out_v[:, :, prev_e_lat : prev_e_lat + v_new] = res_v_cpu[:, :, ov_lat : ov_lat + v_new]
                    if is_av and out_a is not None and res_a_cpu is not None:
                        res_a_len = int(res_a_cpu.shape[-1])
                        cf = min(int(audio_crossfade), ov_aud, prev_e_aud - s_aud, prev_e_aud, res_a_len)
                        if cf > 0 and ov_aud >= cf:
                            w_fade = torch.linspace(0.0, 1.0, steps=cf + 2, dtype=torch.float32)[1:-1].view(1, 1, 1, cf)
                            old_tail = out_a[:, :, :, prev_e_aud - cf : prev_e_aud].to(torch.float32)
                            new_tail = res_a_cpu[:, :, :, ov_aud - cf : ov_aud].to(torch.float32)
                            blended = (old_tail * (1.0 - w_fade) + new_tail * w_fade).to(out_a.dtype)
                            out_a[:, :, :, prev_e_aud - cf : prev_e_aud] = blended
                        a_new = min(e_aud - prev_e_aud, max(0, res_a_len - ov_aud))
                        if a_new > 0:
                            out_a[:, :, :, prev_e_aud : prev_e_aud + a_new] = res_a_cpu[:, :, :, ov_aud : ov_aud + a_new]

                prev_e_lat = e_lat
                prev_e_aud = e_aud

                del res, res_v, res_a, win_samples, win_v, win_a, win_noise, win_mask
                _maybe_soft_empty_cache(force=False)
        finally:
            if guider is not None and orig_conds is not None:
                guider.conds = orig_conds

        if is_av:
            ret_dev = full_v.device
            if was_packed and callable(pack_fn):
                pk_out = pack_fn((out_v.to(ret_dev), out_a.to(ret_dev)))
                return pk_out[0] if isinstance(pk_out, tuple) else pk_out
            return comfy.nested_tensor.NestedTensor((out_v.to(ret_dev), out_a.to(ret_dev)))
        return out_v.to(full_v.device)

    return h3_ccw_outer_sample_wrapper


class ComfyUIH3ContextChainStandalone:
    """Standalone MODEL -> MODEL patch node adding Chained Context Windows (CCW) to native MiniMax-H3 workflows."""

    WRAPPER_KEY = "h3_context_chain_ccw"

    @classmethod
    def INPUT_TYPES(cls):
        fuse_list = ["chained-ccw", "none"] + list(
            getattr(comfy.context_windows.ContextFuseMethods, "LIST_STATIC", ["pyramid", "overlap-linear", "flat", "relative"])
        )
        return {
            "required": {
                "model": ("MODEL", {"tooltip": "MiniMax H3 model to patch (drop-in replacement for MiniMaxH3ContextWindows)."}),
                "context_length": ("INT", {
                    "default": 124,
                    "min": 22,
                    "max": nodes.MAX_RESOLUTION,
                    "step": 17,
                    "tooltip": "Window length in frames (snapped to H3's 17k+5 grid).",
                }),
                "context_overlap": ("INT", {
                    "default": 39,
                    "min": 5,
                    "max": nodes.MAX_RESOLUTION,
                    "step": 17,
                    "tooltip": "Overlap between adjacent windows in frames (17k+5 grid).",
                }),
                "fuse_method": (fuse_list, {
                    "default": "chained-ccw",
                    "tooltip": "'chained-ccw' runs sequential non-averaging windows; 'none' disables context windows (passthrough); other modes use ComfyUI native Context Windows.",
                }),
                "freenoise": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Enable FreeNoise (used in native Context Windows modes).",
                }),
                "split_conds_to_windows": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Distribute combined conditionings across windows (works in both CCW and native modes).",
                }),
                "anchor_strength": ("FLOAT", {
                    "default": 1.0,
                    "min": 0.0,
                    "max": 1.0,
                    "step": 0.05,
                    "tooltip": "[chained-ccw] Video overlap lock strength (1.0 = exact lock, zero ghosting).",
                }),
                "audio_anchor_strength": ("FLOAT", {
                    "default": 1.0,
                    "min": 0.0,
                    "max": 1.0,
                    "step": 0.05,
                    "tooltip": "[chained-ccw] Audio overlap lock strength (1.0 = exact lock).",
                }),
                "audio_crossfade": ("INT", {
                    "default": 2,
                    "min": 0,
                    "max": 16,
                    "step": 1,
                    "tooltip": "[chained-ccw] Audio latent boundary crossfade tokens (0 = hard splice).",
                }),
                "seed_offset_per_window": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "[chained-ccw] Increment seed (+1) per window. Disable to slice upstream noise directly.",
                }),
            }
        }

    RETURN_TYPES = ("MODEL",)
    RETURN_NAMES = ("model",)
    FUNCTION = "apply"
    CATEGORY = "model/conditioning/minimax"
    DESCRIPTION = (
        "Standalone MODEL patch node for MiniMax-H3 that adds sequential Chained Context Windows (chained-ccw) "
        "alongside native Context Windows methods. Drop-in compatible with native conditioners, samplers, and Audio-Driven workflows."
    )

    def apply(
        self,
        model,
        context_length=124,
        context_overlap=39,
        fuse_method="chained-ccw",
        freenoise=False,
        split_conds_to_windows=True,
        anchor_strength=1.0,
        audio_anchor_strength=1.0,
        audio_crossfade=2,
        seed_offset_per_window=True,
    ):
        from comfy.patcher_extension import WrappersMP

        m = model.clone()
        aligned_ctx_len = align_frame_count(max(22, int(context_length)))
        aligned_ctx_ov = align_frame_count(max(5, int(context_overlap)))
        max_ov = max(5, aligned_ctx_len - 17)
        if aligned_ctx_ov > max_ov:
            aligned_ctx_ov = max_ov

        # Always clear any prior CCW wrapper before applying the selected mode
        if hasattr(m, "remove_wrappers_with_key"):
            m.remove_wrappers_with_key(WrappersMP.OUTER_SAMPLE, self.WRAPPER_KEY)

        if str(fuse_method) == "none":
            m.model_options.pop("context_handler", None)
            logging.info("[H3-Context-Chain (Standalone)] fuse_method=none; context windows disabled (passthrough).")
        elif str(fuse_method) == "chained-ccw":
            # Strip any native context_handler to avoid double-slicing
            m.model_options.pop("context_handler", None)
            wrapper = _create_standalone_ccw_outer_sample_wrapper(
                context_length=aligned_ctx_len,
                context_overlap=aligned_ctx_ov,
                anchor_strength=float(anchor_strength),
                audio_anchor_strength=float(audio_anchor_strength),
                audio_crossfade=int(audio_crossfade),
                seed_offset_per_window=bool(seed_offset_per_window),
                split_conds_to_windows=bool(split_conds_to_windows),
            )
            m.add_wrapper_with_key(WrappersMP.OUTER_SAMPLE, self.WRAPPER_KEY, wrapper)
            logging.info(
                "[H3-Context-Chain (Standalone)] Patched MODEL with chained-ccw (len=%df, ov=%df, anchor_v=%.2f, anchor_a=%.2f, fade=%d)",
                aligned_ctx_len, aligned_ctx_ov, float(anchor_strength), float(audio_anchor_strength), int(audio_crossfade),
            )
        else:
            ctx_len_lat = video_latent_t(aligned_ctx_len)
            ctx_ov_lat = max(0, min(video_latent_t(aligned_ctx_ov), ctx_len_lat - 5))
            m.model_options["context_handler"] = comfy.context_windows.IndexListContextHandler(
                context_schedule=comfy.context_windows.get_matching_context_schedule(
                    comfy.context_windows.ContextSchedules.STATIC_STANDARD
                ),
                fuse_method=comfy.context_windows.get_matching_fuse_method(str(fuse_method)),
                context_length=ctx_len_lat,
                context_overlap=ctx_ov_lat,
                context_stride=1,
                closed_loop=False,
                dim=2,
                freenoise=bool(freenoise),
                cond_retain_index_list=[],
                split_conds_to_windows=bool(split_conds_to_windows),
                latent_retain_index_list=[],
                causal_window_fix=False,
            )
            comfy.context_windows.create_prepare_sampling_wrapper(m)
            if bool(freenoise):
                comfy.context_windows.create_sampler_sample_wrapper(m)
            logging.info(
                "[H3-Context-Chain (Standalone)] Patched MODEL with native %s (len=%df/%dlat, ov=%df/%dlat, freenoise=%s)",
                str(fuse_method), aligned_ctx_len, ctx_len_lat, aligned_ctx_ov, ctx_ov_lat, bool(freenoise),
            )

        return (m,)


NODE_CLASS_MAPPINGS = {
    "ComfyUIH3ContextChain": ComfyUIH3ContextChain,
    "ComfyUIH3ContextChainStandalone": ComfyUIH3ContextChainStandalone,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "ComfyUIH3ContextChain": "ComfyUI-H3-Context-Chain",
    "ComfyUIH3ContextChainStandalone": "ComfyUI-H3-Context-Chain (Standalone)",
}
