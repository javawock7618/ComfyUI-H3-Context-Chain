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
import tempfile
import time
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


# Cross-run CPU LRU caches (max 2 entries each, zero GPU VRAM retention)
_H3CC_COND_CACHE = OrderedDict()
_H3CC_COND_CACHE_MAX = 2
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


def _calc_pass2_vram_cap_frames(up_w: int, up_h: int) -> int:
    """Return recommended max Pass 2 window length in frames for <=25GB GPUs (0 = no cap)."""
    vram_gb = _get_total_vram_gb()
    if vram_gb <= 0.0 or vram_gb > 25.0:
        return 0
    mp = (float(up_w) * float(up_h)) / 1_000_000.0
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


def _unload_models_for_phase(phase_label: str):
    """Unload staged models (e.g. Qwen3-VL after a cache-miss encode, or DiT before FHD VAE decode)
    to prevent Dynamic VRAM staging from spilling into shared GPU memory / system RAM."""
    try:
        unload_fn = getattr(comfy.model_management, "unload_all_models", None)
        if callable(unload_fn):
            unload_fn()
            logging.info("[H3-Context-Chain] Unloaded staged models at phase boundary (%s).", phase_label)
    except Exception as e:
        logging.debug("[H3-Context-Chain] Model unload skipped (%s): %s", phase_label, e)
    gc.collect()
    _maybe_soft_empty_cache(force=True)


def _check_interrupted():
    """Abort promptly if the user requested an interrupt in ComfyUI."""
    fn = getattr(comfy.model_management, "throw_exception_if_processing_interrupted", None)
    if callable(fn):
        fn()


def _is_interrupt_exc(exc: BaseException) -> bool:
    """Return True if exc is ComfyUI's InterruptProcessingException (must never be swallowed)."""
    int_cls = getattr(comfy.model_management, "InterruptProcessingException", None)
    if isinstance(int_cls, type) and isinstance(exc, int_cls):
        return True
    return type(exc).__name__ == "InterruptProcessingException"


def _release_cloned_patcher(patcher, orig_model=None):
    """Remove temporary cloned ModelPatcher from ComfyUI's current_loaded_models and break
    circular wrapper/context_handler references without deleting keys (like 'transformer_options')
    required by ModelPatcher.__del__. Prevents false 'Potential memory leak detected with model MiniMaxH3'."""
    if patcher is None or patcher is orig_model:
        return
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
        opts = getattr(patcher, "model_options", None)
        if isinstance(opts, dict):
            opts.pop("context_handler", None)
            t_opts = opts.get("transformer_options")
            if isinstance(t_opts, dict):
                wrappers = t_opts.get("wrappers")
                if isinstance(wrappers, dict):
                    wrappers.clear()
                callbacks = t_opts.get("callbacks")
                if isinstance(callbacks, dict):
                    callbacks.clear()
        if hasattr(patcher, "wrappers") and isinstance(patcher.wrappers, dict):
            patcher.wrappers.clear()
        if hasattr(patcher, "callbacks") and isinstance(patcher.callbacks, dict):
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


_H3CC_DISK_CACHE_MAX_FILES = 8


def _get_disk_cache_dir() -> str:
    base = None
    if folder_paths is not None and hasattr(folder_paths, "get_temp_directory"):
        try:
            base = folder_paths.get_temp_directory()
        except Exception:
            base = None
    if not base:
        base = tempfile.gettempdir()
    d = os.path.join(base, "h3cc_cond_cache")
    os.makedirs(d, exist_ok=True)
    return d


def _make_stable_disk_key(parts) -> str:
    h = hashlib.sha256()
    h.update(json.dumps(parts, ensure_ascii=False, sort_keys=True, default=str).encode("utf-8"))
    return h.hexdigest()[:32]


def _disk_cache_get(stable_key: str):
    try:
        p = os.path.join(_get_disk_cache_dir(), f"{stable_key}.pt")
        if not os.path.isfile(p):
            return None
        try:
            os.utime(p, None)
        except Exception:
            pass
        try:
            data = torch.load(p, map_location="cpu", weights_only=False)
        except TypeError:
            data = torch.load(p, map_location="cpu")
        if isinstance(data, list) and len(data) > 0:
            return data
    except Exception as e:
        logging.warning("[H3-Context-Chain] Disk conditioning cache read failed (%s); recomputing.", e)
    return None


def _disk_cache_put(stable_key: str, cond_cpu):
    try:
        d = _get_disk_cache_dir()
        target = os.path.join(d, f"{stable_key}.pt")
        tmp_path = f"{target}.tmp.{os.getpid()}"
        torch.save(cond_cpu, tmp_path)
        os.replace(tmp_path, target)
        # Enforce LRU file count cap
        entries = []
        for fn in os.listdir(d):
            if fn.endswith(".pt"):
                fp = os.path.join(d, fn)
                try:
                    entries.append((os.path.getmtime(fp), fp))
                except Exception:
                    pass
        entries.sort(key=lambda x: x[0], reverse=True)
        for _, old_fp in entries[_H3CC_DISK_CACHE_MAX_FILES:]:
            try:
                os.remove(old_fp)
            except Exception:
                pass
    except Exception as e:
        logging.warning("[H3-Context-Chain] Disk conditioning cache write skipped: %s", e)


# =========================================================================
# Window-Level Resume Checkpoint Storage (temp/h3cc_resume, atomic save)
# =========================================================================

def _get_resume_dir() -> str:
    base = None
    if folder_paths is not None and hasattr(folder_paths, "get_temp_directory"):
        try:
            base = folder_paths.get_temp_directory()
        except Exception:
            base = None
    if not base:
        base = tempfile.gettempdir()
    d = os.path.join(base, "h3cc_resume")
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


def _read_resume_meta(node_id):
    pt_path, meta_path = _resume_paths(node_id)
    if not os.path.isfile(pt_path) or not os.path.isfile(meta_path):
        return None
    try:
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        if isinstance(meta, dict):
            return meta
    except Exception:
        pass
    return None


def _save_resume_checkpoint(node_id, payload: dict, meta: dict):
    pt_path, meta_path = _resume_paths(node_id)
    pid = os.getpid()
    tmp_pt = f"{pt_path}.tmp.{pid}"
    tmp_meta = f"{meta_path}.tmp.{pid}"
    try:
        torch.save(payload, tmp_pt)
        os.replace(tmp_pt, pt_path)
        meta_out = dict(meta)
        meta_out["updated_at"] = round(time.time(), 3)
        with open(tmp_meta, "w", encoding="utf-8", newline="\n") as f:
            json.dump(meta_out, f, ensure_ascii=False)
        os.replace(tmp_meta, meta_path)
        _send_h3cc_resume_updated(node_id, meta_out)
        return meta_out
    except Exception as e:
        logging.warning("[H3-Context-Chain] Resume checkpoint save skipped: %s", e)
        for tp in (tmp_pt, tmp_meta):
            try:
                if os.path.isfile(tp):
                    os.remove(tp)
            except Exception:
                pass
        return None


def _load_resume_checkpoint(node_id):
    pt_path, _ = _resume_paths(node_id)
    if not os.path.isfile(pt_path):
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
    if notify:
        _send_h3cc_resume_updated(node_id, None)
    return removed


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
        "sage_attention": False,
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

            callback = None
            if latent_preview is not None:
                try:
                    callback = latent_preview.prepare_callback(guider.model_patcher, max(1, sigmas.shape[-1] - 1))
                except Exception:
                    callback = None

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
        _release_cloned_patcher(m, model)
        del m

    out_nested = comfy.nested_tensor.NestedTensor((out_v, out_a)) if is_av else out_v
    out_latent = latent_image.copy()
    out_latent["samples"] = out_nested
    out_latent.pop("noise_mask", None)
    return out_latent


def _clear_context_wrappers(m):
    """Remove any native context_handler or Standalone CCW OUTER_SAMPLE wrapper from a cloned model."""
    m.model_options.pop("context_handler", None)
    try:
        from comfy.patcher_extension import WrappersMP
        if hasattr(m, "remove_wrappers_with_key"):
            m.remove_wrappers_with_key(WrappersMP.OUTER_SAMPLE, "h3_context_chain_ccw")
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

    callback = None
    if latent_preview is not None:
        try:
            callback = latent_preview.prepare_callback(guider.model_patcher, max(1, sigmas.shape[-1] - 1))
        except Exception:
            callback = None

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
        _release_cloned_patcher(m, model)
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

    callback = None
    if latent_preview is not None:
        try:
            callback = latent_preview.prepare_callback(guider.model_patcher, max(1, sigmas.shape[-1] - 1))
        except Exception:
            callback = None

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
        _release_cloned_patcher(m, model)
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
                    "tooltip": "Persist Conditioning & Ref2VA cache to ComfyUI temp/h3cc_cond_cache (max 8 LRU files) so re-runs after restarts skip CLIP/VAE encoding.",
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

        # Handle Audio-Driven (ref_audio_1) with CPU LRU cache
        driven_audio_lat = None
        driven_raw_audio = None
        use_driven_audio = False
        ref_audio_1 = kwargs.get("ref_audio_1")
        if ref_audio_1 is not None and str(audio_mode) == "driven":
            use_driven_audio = True
            driven_raw_audio = ref_audio_1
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

        # Build content-addressed cache key for Ref2VA + CLIP conditioning
        has_ref_video = any(kwargs.get(f"ref_video_{idx}") is not None for idx in range(1, 4))
        img_fps = tuple(_fingerprint_tensor(kwargs.get(f"ref_image_{idx}")) for idx in range(1, 10))
        vid_fps = tuple(
            (_fingerprint_tensor(kwargs.get(f"ref_video_{idx}")), _fingerprint_audio(kwargs.get(f"ref_video_audio_{idx}")))
            for idx in range(1, 4)
        )
        aud_fps = tuple(
            "driven" if (idx == 1 and use_driven_audio) else _fingerprint_audio(kwargs.get(f"ref_audio_{idx}"))
            for idx in range(1, 4)
        )
        cond_cache_key = (
            id(clip),
            id(vae_video),
            id(vae_audio),
            "opsd" if use_opsd else "std",
            str(ref_image_size),
            (w_px, h_px) if (ref_image_size == "match" or use_opsd) else None,
            frame_count if (has_ref_video or use_opsd) else None,
            str(audio_mode),
            tuple(resolved_prompts),
            img_fps,
            vid_fps,
            aud_fps,
        )
        stable_disk_key = _make_stable_disk_key([
            "v035",
            "opsd" if use_opsd else "std",
            str(ref_image_size),
            [w_px, h_px] if (ref_image_size == "match" or use_opsd) else None,
            int(frame_count) if (has_ref_video or use_opsd) else None,
            str(audio_mode),
            list(resolved_prompts),
            list(img_fps),
            [list(x) for x in vid_fps],
            list(aud_fps),
        ]) if bool(enable_disk_cache) else None

        ran_conditioning_encode = False
        cached_cond = _H3CC_COND_CACHE.get(cond_cache_key)
        if cached_cond is not None:
            _H3CC_COND_CACHE.move_to_end(cond_cache_key)
            combined_cond = _clone_cond_list(cached_cond)
            _send_h3cc_progress(unique_id, "Conditioning (cached)", 0.20, -1, num_windows)
            logging.info("[H3-Context-Chain] Conditioning & Ref2VA RAM cache HIT (%d windows) — skipped CLIP/VAE re-encode.", num_windows)
        elif stable_disk_key is not None and (disk_cond := _disk_cache_get(stable_disk_key)) is not None:
            _lru_put(_H3CC_COND_CACHE, cond_cache_key, disk_cond, _H3CC_COND_CACHE_MAX)
            combined_cond = _clone_cond_list(disk_cond)
            _send_h3cc_progress(unique_id, "Conditioning (disk cache)", 0.20, -1, num_windows)
            logging.info("[H3-Context-Chain] Conditioning & Ref2VA DISK cache HIT (%s, %d windows).", stable_disk_key[:10], num_windows)
        elif use_opsd:
            # Optional CodecOPSD Conditioning path (delegates to official installed node)
            ran_conditioning_encode = True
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
            combined_cond = []
            opsd_prompt_cache = {}
            try:
                for i, full_prompt in enumerate(resolved_prompts):
                    _check_interrupted()
                    _send_h3cc_progress(unique_id, f"CodecOPSD Cond W{i + 1}/{num_windows}", 0.06 + 0.14 * (i / max(1, num_windows)), i, num_windows)
                    if full_prompt in opsd_prompt_cache:
                        cond_i = _clone_cond_list(opsd_prompt_cache[full_prompt])
                    else:
                        cond_i = _encode_window_with_codecopsd(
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
                        opsd_prompt_cache[full_prompt] = cond_i
                        cond_i = _clone_cond_list(cond_i)
                    combined_cond.extend(cond_i)
                cond_cpu = _move_structure_to_cpu(combined_cond)
                _lru_put(_H3CC_COND_CACHE, cond_cache_key, cond_cpu, _H3CC_COND_CACHE_MAX)
                if stable_disk_key is not None:
                    _disk_cache_put(stable_disk_key, cond_cpu)
                logging.info("[H3-Context-Chain] Encoded %d window(s) via optional ComfyUI-CodecOPSD bridge.", num_windows)
            except Exception as e:
                if _is_interrupt_exc(e):
                    raise
                logging.warning("[H3-Context-Chain] CodecOPSD conditioning failed (%s); falling back to standard Ref2VA.", e)
                use_opsd = False
                combined_cond = None
                cond_cache_key = (
                    id(clip),
                    id(vae_video),
                    id(vae_audio),
                    "std",
                    str(ref_image_size),
                    (w_px, h_px) if ref_image_size == "match" else None,
                    frame_count if has_ref_video else None,
                    str(audio_mode),
                    tuple(resolved_prompts),
                    img_fps,
                    vid_fps,
                    aud_fps,
                )
                stable_disk_key = _make_stable_disk_key([
                    "v035",
                    "std",
                    str(ref_image_size),
                    [w_px, h_px] if ref_image_size == "match" else None,
                    int(frame_count) if has_ref_video else None,
                    str(audio_mode),
                    list(resolved_prompts),
                    list(img_fps),
                    [list(x) for x in vid_fps],
                    list(aud_fps),
                ]) if bool(enable_disk_cache) else None
        else:
            combined_cond = None

        if combined_cond is None:
            ran_conditioning_encode = True
            ref_items = []
            ref_blocks = []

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

            combined_cond = []
            prompt_cache = {}
            for i, full_prompt in enumerate(resolved_prompts):
                _check_interrupted()
                _send_h3cc_progress(unique_id, f"Conditioning W{i + 1}/{num_windows}", 0.06 + 0.14 * (i / max(1, num_windows)), i, num_windows)

                if full_prompt in prompt_cache:
                    cond_i = _clone_cond_list(prompt_cache[full_prompt])
                else:
                    tokens = clip.tokenize(full_prompt, minimax_ref_items=ref_items)
                    cond_i = clip.encode_from_tokens_scheduled(tokens)
                    if ref_blocks:
                        cond_i = node_helpers.conditioning_set_values(cond_i, {"minimax_refs": ref_blocks})
                    prompt_cache[full_prompt] = cond_i
                    cond_i = _clone_cond_list(cond_i)
                combined_cond.extend(cond_i)

            # Store CPU-offloaded copy in RAM LRU cache (and optional disk cache)
            cond_cpu = _move_structure_to_cpu(combined_cond)
            _lru_put(_H3CC_COND_CACHE, cond_cache_key, cond_cpu, _H3CC_COND_CACHE_MAX)
            if stable_disk_key is not None:
                _disk_cache_put(stable_disk_key, cond_cpu)
            del ref_items, ref_blocks, prompt_cache

        # Unload Qwen3-VL / VAE staged models only on cache MISS so shared GPU memory does not
        # stay pinned at ~15-22GB during Pass 1 DiT loading (cache HITs keep DiT warm in VRAM).
        if ran_conditioning_encode:
            _unload_models_for_phase("Conditioning -> Pass 1")

        # 3. Pass 1 Sampling (20% -> 58%)
        _check_interrupted()
        sampler = comfy.samplers.sampler_object(sampler_name)

        # Decide whether Pass 1 can be skipped or resumed from a saved checkpoint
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



        video_tensor_for_decode = p1_v

        # 4. Pass 2 Latent Upscale (58% -> 80%) — skipped cleanly if disabled or model unconnected
        do_upscale = bool(enable_latent_upscale) and (latent_upscale_model is not None)
        if bool(enable_latent_upscale) and latent_upscale_model is None:
            logging.info("[H3-Context-Chain] enable_latent_upscale=True but latent_upscale_model is not connected; skipping upscale.")

        if do_upscale:
            _check_interrupted()
            _maybe_soft_empty_cache(force=True)
            _send_h3cc_progress(unique_id, "Upscaling latent...", 0.60, -1, num_windows)
            up_w = max(CANVAS_MULTIPLE, round((w_px * float(upscale_scale)) / CANVAS_MULTIPLE) * CANVAS_MULTIPLE)
            up_h = max(CANVAS_MULTIPLE, round((h_px * float(upscale_scale)) / CANVAS_MULTIPLE) * CANVAS_MULTIPLE)

            # Resolve Pass 2 window schedule up front so we can check Pass 2 CCW resume eligibility
            raw_p2_fuse = str(upscale_fuse_method or "same").strip()
            p2_fuse = str(fuse_method) if raw_p2_fuse in ("", "same", "None") else raw_p2_fuse
            p2_ctx_len = aligned_ctx_len
            p2_ctx_ov = aligned_ctx_ov
            p2_ctx_len_lat = ctx_len_lat
            p2_ctx_ov_lat = ctx_ov_lat

            p2_vram_cap = _calc_pass2_vram_cap_frames(up_w, up_h)
            if p2_vram_cap > 0 and aligned_frames > p2_vram_cap:
                if p2_fuse == "none" and raw_p2_fuse in ("", "same", "None"):
                    p2_fuse = "chained-ccw"
                    p2_ctx_len = p2_vram_cap
                    p2_ctx_ov = _calc_pass2_guard_overlap(p2_ctx_len, aligned_ctx_ov)
                    logging.info(
                        "[H3-Context-Chain] Pass 2 VRAM guard: switched 'same(none)' -> 'chained-ccw' "
                        "(len=%df, ov=%d->%df) for %dx%d (%df).",
                        p2_ctx_len, aligned_ctx_ov, p2_ctx_ov, up_w, up_h, aligned_frames,
                    )
                elif p2_fuse != "none" and p2_ctx_len > p2_vram_cap:
                    p2_ctx_len = p2_vram_cap
                    p2_ctx_ov = _calc_pass2_guard_overlap(p2_ctx_len, aligned_ctx_ov)
                    logging.info(
                        "[H3-Context-Chain] Pass 2 VRAM guard: capped context_length %d -> %df "
                        "(ov %d -> %df) for %dx%d.",
                        aligned_ctx_len, p2_ctx_len, aligned_ctx_ov, p2_ctx_ov, up_w, up_h,
                    )
                p2_info = compute_h3_static_windows(aligned_frames, p2_ctx_len, p2_ctx_ov)
                p2_ctx_len = p2_info["aligned_ctx_len"]
                p2_ctx_ov = p2_info["aligned_ctx_ov"]
                p2_ctx_len_lat = p2_info["ctx_len_lat"]
                p2_ctx_ov_lat = p2_info["ctx_ov_lat"]
                p2_windows = p2_info["windows"]
            else:
                p2_windows = info["windows"]

            p2_use_none = p2_fuse == "none"
            p2_use_ccw = p2_fuse == "chained-ccw"
            p2_num_windows = 1 if p2_use_none else len(p2_windows)

            # Check if we can resume Pass 2 CCW directly from saved upscaled buffer (skips LatentUpscaleModel too)
            p2_resume_idx = 0
            p2_resume_v = None
            if (
                skip_pass1
                and resume_ckpt is not None
                and resume_from == "auto"
                and p2_use_ccw
                and str(resume_ckpt.get("stage", "")) == "pass2_ccw"
                and int(resume_ckpt.get("up_w", -1)) == int(up_w)
                and int(resume_ckpt.get("up_h", -1)) == int(up_h)
                and [tuple(x) for x in (resume_ckpt.get("p2_windows") or [])] == list(p2_windows)
                and isinstance(resume_ckpt.get("p2_out_v"), torch.Tensor)
            ):
                ck_p2_done = int(resume_ckpt.get("p2_completed", 0) or 0)
                if 0 < ck_p2_done < p2_num_windows:
                    p2_resume_idx = ck_p2_done
                    p2_resume_v = resume_ckpt["p2_out_v"]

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

        del combined_cond
        resume_ckpt = None
        if "p1_v_cpu_for_ckpt" in locals():
            del p1_v_cpu_for_ckpt
        _unload_models_for_phase("Sampling -> VAE Decode")

        # 5. VAE Decoding (80% -> 90%) — pass video-only tensor to VAEDecode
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
        gc.collect()

        # 6. VideoDeflicker (90% -> 98%) — skipped cleanly if disabled or optical_flow_model unconnected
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
                res = executor(
                    exec_noise,
                    exec_samples,
                    sampler,
                    sigmas,
                    denoise_mask=exec_mask,
                    callback=callback,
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
