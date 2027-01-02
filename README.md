# ComfyUI-H3-Context-Chain

**Language:** **English** | [日本語 (Japanese)](README.ja.md)

All-in-one **MiniMax-H3 Ref2VA** custom node pack for ComfyUI featuring **Chained Context Windows (`chained-ccw`)**, **independent Pass 2 Latent Upscale splitting (`Up Fuse`)**, **Audio-Driven generation**, **unified inline `TAEH3` + `Audio VAE` live & resume preview (`Fast` / `12fps` toggle)**, **2-column Side / Stack UI**, **crash-safe 2-tier conditioning caching**, and full **Nodes 1.0 & Nodes 2.0 (Frontend 1.61+)** support.

Includes two nodes:
1. **`ComfyUI-H3-Context-Chain`** (`ComfyUIH3ContextChain`) — All-in-one Ref2VA conditioning, interactive overlap timeline, built-in sampler, Pass 2 Latent Upscale (with clean Pass 1 audio isolation), VAE Decode, and VideoDeflicker.
2. **`ComfyUI-H3-Context-Chain (Standalone)`** (`ComfyUIH3ContextChainStandalone`) — Drop-in `MODEL -> MODEL` patch node that adds `chained-ccw` alongside native Context Windows for custom native workflows.

---

## Key Features

* **Sequential Chained Context Windows (`chained-ccw`)**: Generates each window to completion and locks the overlapping boundary (`anchor_strength` / `audio_anchor_strength`) for the next window instead of averaging noisy overlap predictions—eliminating double-exposure ghosting while keeping VRAM to 1 window.
* **Independent Pass 2 Splitting (`Up Fuse` / `upscale_fuse_method`)**: Choose the Pass 2 (Latent Upscale) context window mode independently from Pass 1 (`Fuse`). Ideal for **Pass 1 = `none` (single full-length pass, zero seam artifacts) + Pass 2 = `chained-ccw`** to prevent 3D Attention slowdowns and VRAM spillover at upscaled resolutions.
* **Automatic Pass 2 Window Optimization**: When `Fuse = none` and `Up Fuse` uses a split mode, changing `Dur`, `Up Fuse`, or `Latent Upscale` automatically recalculates `Ctx Len` and `Overlap` to a zero-pullback H3 grid fit anchored to `124/39`.
* **Audio-Driven Mode (`Audio 1 Mode`)**: Switch `ref_audio_1` between `reference` (Ref2VA conditioning) and `driven` (encodes audio into the initial 40 Hz audio latent with `Audio Driven Str` mask control). Automatically greys out when `ref_audio_1` is unconnected or upstream Bypass/Muted.
* **v0.2.0 High-Speed & Low-VRAM Engine**:
  * **Cross-Run CPU LRU Cache**: Reuses Ref2VA VAE latents, CLIP (Qwen3-VL) conditionings, and Driven audio latents across seed/sampler/upscale iterations with zero GPU VRAM retention.
  * **Early Tensor Release & Single-Stream Decode**: Drops Pass 1 video latents before Pass 2 and decodes video/audio cleanly without carrying unused tensors.
  * **Driven Audio Fast-Path**: Bypasses `VAEDecodeAudio` completely when `audio_mode = driven` and `audio_driven_strength = 1.0`.
  * **Adaptive VRAM Cache Flushing & Pre-Resize Video Slicing**: Avoids unnecessary CUDA allocator stalls between windows and trims `ref_video` to the `17k + 5` grid before Lanczos resizing.
* **Unified Inline Live & Resume Preview (`PREVIEW`)**: Built-in looping video + audio player right inside the node (`TAEH3` / `Latent2RGB` + non-evicting GPU `Audio VAE`), with a 1-click **`Fast` / `12fps`** live preview toggle, zero-overhead mid-sampling **`Hide` / `Show`**, seek bar, frame-stepping (`◀|` / `▶` / `|▶`), persistent mute/volume controls, fullscreen support, and per-window Resume checkpoint playback (`W1`..`Wn`, `All`).
* **Modern Interactive 2-Column UI (Nodes 1.0 & Nodes 2.0)**: Default 2-column **`⇆ Side` / `⇅ Stack`** layout with draggable column splitter, compact 5-column controls, live overlap timeline, per-window prompt cards with vertical resize handles, collapsible I/O slots (`▾ I/O` / `▸ I/O`) with zero residual top gap, and `Ctrl+C` / `Ctrl+V` safe serialization.

---

## Quick Usage Guide

### 1. Basic All-in-One Setup (`ComfyUI-H3-Context-Chain`)
1. Connect `model`, `clip`, `vae_video`, and `vae_audio`.
2. Optionally connect `latent_upscale_model` (for Pass 2 upscale) and `optical_flow_model` (for `VideoDeflicker`). Both stages are skipped cleanly if unconnected or disabled.
3. Connect reference media (`ref_image_1..9`, `ref_video_1..3`, `ref_audio_1..3`) or external prompt/numeric inputs (`duration_in`, `width_in`, `height_in`, `ctx_len_in`, `overlap_in`, `prompt_global`, `prompt_1..9`). Dynamic slots auto-grow as you connect them.
4. Set `Dur (s)`, `Width`, `Height`, `Fuse`, and `Up Fuse`, then enter your **Global Prompt** and per-window prompts.

### 2. Recommended `Fuse` + `Up Fuse` Combinations
* **Up to ~15s (Best Speed & Seam-Free Quality)**: `Fuse = none` + `Up Fuse = chained-ccw` (Pass 1 runs in a single pass with zero seam artifacts; Pass 2 splits high-resolution upscaling across auto-fitted CCW windows to avoid VRAM spillover).
* **Long Videos (15s–150s) / Multi-Scene Prompts**: `Fuse = chained-ccw` + `Up Fuse = same` (or `pyramid`).
* **Native Averaging Compatibility**: `Fuse = pyramid` / `overlap-linear` + `FreeNoise = OFF` (recommended for dialogue stability).

### 3. Audio-Driven Mode (`ref_audio_1`)
* Connect an audio clip to `ref_audio_1` and open `SAMPLER & UPSCALE`:
  * **`reference`**: Passes audio to Ref2VA conditioning as a voice/style reference.
  * **`driven`**: Encodes the audio into the 40 Hz audio latent and locks it via `Audio Driven Str` (`1.00` = exact driven audio + bypasses `VAEDecodeAudio` for faster, lossless output; `0.70–0.90` = allows slight adaptation).

### 4. Standalone Patch Node (`ComfyUI-H3-Context-Chain (Standalone)`)
A drop-in **`MODEL -> MODEL`** replacement for ComfyUI's native `MiniMaxH3ContextWindows` (do not chain both at the same time):
* Select `chained-ccw` for sequential non-averaging windows, `none` for passthrough, or native modes (`pyramid`, `overlap-linear`, `flat`, `relative`).
* Fully compatible with `KSampler`, `SamplerCustomAdvanced`, `BasicGuider` / `CFGGuider`, `ConditioningCombine` (`split_conds_to_windows = True`), Audio-Driven `denoise_mask`, and 2nd-pass latent upscaling.

---

## Technical Architecture

### 1. Native MiniMax-H3 Frame & Latent Parity
* **Video Grid (`17k + 5` / `5k + 2`)**: Target duration at 24 fps is snapped up to `frame_count = 17k + 5` (`video_latent_t = 5k + 2`), matching ComfyUI's native `MiniMaxH3ContextWindows` and `STATIC_STANDARD` schedule identically on both Python and JS.
* **40 Hz Audio Latent Sync**: For each video window `[s_lat, e_lat)`, the corresponding audio latent slice `[s_aud, e_aud)` is computed directly from the aligned block boundaries (`round(frame * 40 / 24)`), ensuring frame-accurate A/V lock across windows.

### 2. Sequential Chained Context Windows (`chained-ccw`)
* Unlike native Context Windows (which evaluate every window at every denoising step and blend overlapping predictions), `chained-ccw` denoises Window `i` completely, copies the overlapping tail into Window `i+1`, and applies a `NestedTensor` `denoise_mask` (`1.0 - anchor_strength` for video, `1.0 - audio_anchor_strength` for audio).
* Audio boundaries are blended using `float32` linear crossfade (`audio_crossfade` tokens) before casting back to the latent dtype (`bfloat16`/`float16`), preventing precision loss or clicks at seams.
* The Standalone node implements this via ComfyUI's `WrappersMP.OUTER_SAMPLE` hook with full `**kwargs` / `latent_shapes` updating and `comfy.utils.pack_latents` / `unpack_latents` support (including full-shape `denoise_mask` broadcasting prior to packing).

### 3. Independent Pass 2 Splitting (`upscale_fuse_method`) & Auto-Fit
* `upscale_fuse_method` is appended at the end of `INPUT_TYPES["required"]` (default `"same"`) to preserve widget serialization compatibility with v0.1.x workflows.
* In Pass 2, `MiniMaxH3LatentUpscaleWithModel` upscales only the video latent (`p1_v`), which is then device-aligned with the preserved Pass 1 audio latent (`p1_a_cpu`) before `NestedTensor` construction—preventing `cuda:0` vs `cpu` device mismatch crashes in `pack_latents()`.
* When `Fuse = none` and `Up Fuse` is a split mode, `_run_native_cw_pass` automatically guards `split_conds_to_windows = len(conditioning) > 1` so a single Pass 1 conditioning cleanly broadcasts to all Pass 2 windows.
* On the frontend, `autoFitPass2WindowIfNeeded()` anchors its search to the standard `124/39` baseline to compute a zero-pullback H3 grid fit without drifting across repeated duration or mode changes.

### 4. v0.2.0 Performance & Memory Optimizations
* **Cross-Run CPU LRU Cache (`_H3CC_COND_CACHE`, `_H3CC_DRIVEN_AUDIO_CACHE`)**:
  * Content-addressed using a fast `blake2b` fingerprint (`_fingerprint_tensor`: shape, dtype, 64 strided samples + tail element, `<0.2 ms`) combined with object IDs (`clip`, `vae_video`, `vae_audio`), resolution/frame constraints, and resolved window prompts.
  * Cached entries are recursively detached and moved to CPU (`_move_structure_to_cpu`, max 2 entries per cache) so GPU VRAM is never pinned between runs. Changing seed, steps, sampler, or upscale settings hits the cache and skips CLIP (Qwen3-VL) and Ref2VA VAE encoding completely.
* **Early Tensor Lifecycle Release**:
  * Immediately after Pass 1, `p1_a` is extracted to CPU and `pass1_latent` / initial `latent` are deleted.
  * After `MiniMaxH3LatentUpscaleWithModel`, `p1_v` is deleted; after Pass 2 sampling, `pass2_latent` and `combined_cond` are released.
  * `VAEDecode` / `VAEDecodeTiled` receives only the video tensor, and `VAEDecodeAudio` receives only `p1_a_cpu` (never carrying unused tensors or Pass 2 corrupted audio).
* **Adaptive CUDA Cache Flushing (`_maybe_soft_empty_cache`)**:
  * Between CCW windows, `soft_empty_cache()` is only triggered when free VRAM drops below `2.5 GB`, avoiding repeated CUDA allocator re-allocation stalls on spacious GPUs while still forcing a flush at major phase boundaries (Pass 1 → Pass 2 → VAE Decode).
* **Pre-Resize `ref_video` Slicing**: Reference videos are truncated to `min(N, frame_count)` and snapped to `17k + 5` *before* Lanczos resizing, avoiding wasted CPU/RAM work on discarded tail frames.
* **Driven Audio Decode Bypass**: When `audio_mode = driven` and `audio_driven_strength >= 0.999`, the original `ref_audio_1` waveform is trimmed/padded to the exact aligned duration and sanitized (`nan_to_num` + `clamp(-1, 1)`), bypassing Audio VAE loading and decoding entirely.
* **Frontend DOM & Polling Optimization (`web/h3_context_chain.js`)**:
  * Polling interval relaxed from `200 ms` to `500 ms`, immediately paused when `document.hidden` is true or `!isLiveGraphNode(node)`.
  * Nodes 2.0 I/O slot collapse runs DOM queries only when the node card mounts or loses collapse markers, uses `0px` layout collapsing (never `display: none`, preserving wire links across workflow tab switches), and caches spin button references to eliminate per-tick `querySelectorAll()`.
  * Sanitizes `aux_id` / `cnr_id` / `ver` `null` properties on `onNodeCreated` / `onConfigure` / `onSerialize` to prevent ComfyUI `Ctrl+C` Zod validation errors.


### 5. v0.3.0 Performance, Memory & Optional CodecOPSD Bridge
* **Clean Cloned `ModelPatcher` Release (`_release_cloned_patcher`) & Step-Cache Isolation (`_reset_step_cache_options`)**:
  * Breaks circular wrapper/`context_handler` references on temporary cloned `ModelPatcher`s in `finally:` blocks (without removing keys required by `ModelPatcher.__del__`), preventing `Potential memory leak detected with model MiniMaxH3, doing a full garbage collect` stalls during consecutive runs.
  * Resets per-run step-cache states (`EasyCache`, `Spectrum`, `TeaCache`) at every CCW window boundary so step-caching patches can be combined safely with `chained-ccw` without cross-window corruption.
* **Optional Pass 2 `minimax_refs` Stripping (`Strip Refs P2` / `strip_refs_pass2`, default `True`)**:
  * Strips `minimax_refs` from Pass 2 conditioning while keeping Pass 1 full Ref2VA intact, reducing 3D Attention token count and VRAM during high-resolution Pass 2 refinement (recommended at low denoise `0.25–0.35` when using reference videos or multiple reference images).
* **Persistent Disk Conditioning Cache (`Disk Cond Cache` / `enable_disk_cache`, default `True`)**:
  * Persists CPU-offloaded Ref2VA + CLIP conditionings to `temp/h3cc_cond_cache/*.pt` (content-addressed SHA-256 key, max 8 LRU files with automatic eviction) so re-runs after ComfyUI restarts or across multiple scenes skip Qwen3-VL and VAE re-encoding.
* **Optional ComfyUI-CodecOPSD Bridge (`CodecOPSD` / `enable_codecopsd`, `OPSD LoRA` / `codecopsd_lora`)**:
  * Zero CodecOPSD source code is bundled (preserving this pack's **GPL-3.0** license). At runtime, the node checks `NODE_CLASS_MAPPINGS` via `GET /h3_context_chain/codecopsd_status` and automatically disables the UI controls when the official [`Kiteretsu77/CodecOPSD`](https://github.com/Kiteretsu77/CodecOPSD) nodes are not installed.
  * When installed and enabled, Pass 1 delegates Ref2VA encoding and LoRA patching dynamically to the official CodecOPSD nodes, while Pass 2 cleanly runs on the unpatched base model without pruned `minimax_refs`.

### 6. v0.3.1 – v0.4.3 Updates
* **v0.3.1 — Auto-Disable CodecOPSD in `chained-ccw` Mode**: Automatically disables CodecOPSD (both backend execution and UI controls) when `Fuse = chained-ccw` to prevent pruned reference tokens from losing against fixed overlap anchors.
* **v0.3.2 — Pass 2 VRAM Guard (`<= 25 GB` GPUs) & Chunked Video Resizing**: Adds automatic Pass 2 `context_length` capping for 16 GB (`73f` / `90f`) and 24 GB (`90f` / `107f`) GPUs at high resolutions (`>= 1.2 MP`), switches `Up Fuse = same(none)` to `chained-ccw` during Pass 2 when needed, resizes `ref_video` in 64-frame chunks into a preallocated buffer, and runs `gc.collect()` after audio decode release.
* **v0.3.3 — Proportional Overlap Scaling in Pass 2 VRAM Guard**: Fixes excessive window fragmentation (e.g., 36 windows on 28s FHD with `175/73` settings) caused by capping `context_length` to `90f` while leaving `context_overlap` at `73f`. Introduces `_calc_pass2_guard_overlap()` to cap overlap to ~1/3 of the guarded window length on H3's `17k + 5` grid (`73f -> 22f`, `90f -> 22f`, `107f -> 39f`, `124f -> 39f`), cutting 28s FHD Pass 2 from 36 windows down to 10 windows on 24 GB GPUs (13 windows on 16 GB GPUs).
* **v0.3.4 — Pass 2 Refine Shift Clamp, Phase-Boundary Model Unload & Time-Aligned CCW Conditioning**:
  * **Automatic Pass 2 `shift_video <= 5.0` Clamp (`_clamp_h3_refine_shift`)**: When `upscale_denoise < 0.85`, automatically clamps high video sigma shift (e.g. `12.0 -> 5.0`) on a cloned Pass 2 model (without mutating upstream workflow models) to prevent excessive background redrawing at low denoise.
  * **Phase-Boundary Model Unload & Ref Tensor Deduplication**: Unloads staged Qwen3-VL / VAE models before Pass 1 on conditioning cache misses (keeping DiT warm on cache hits) and unloads DiT before high-res VAE decoding, reducing shared GPU memory / system RAM spillover. Deduplicates shared `minimax_refs` tensors when offloading to CPU/disk cache.
  * **Time-Center-Aligned CCW Conditioning Mapping (`_select_ccw_cond_index`)**: When Pass 2 uses a different window count than Pass 1 (e.g. 4W -> 11W under the VRAM guard), maps each CCW window to the closest Pass 1 window by temporal center instead of naive index rounding.
  * **Recommended `Up Fuse` Usage**: Keep `Up Fuse = same` (`chained-ccw`) for fastest and safest completion on 16–24 GB GPUs; for final renders with fine static backgrounds (buildings, window grids, foliage) where zero seam drift is required, switch `Up Fuse = pyramid` with `FreeNoise = OFF`.
* **v0.3.5 — CodecOPSD V1.5 Bridge Update & `chained-ccw` Unlock**:
  * **Latest CodecOPSD V1.5 Compatibility**: Strictly targets `CodecOPSDRef2VAEncode` and `CodecOPSDLoRA` (ignoring newly bundled `FastSaveVideoCodecOPSD` and MiniMax-H3-Image nodes), prioritizes V1.5 Ref2VA LoRAs (`codecopsd_minimax_h3_ref2va_v1.5.safetensors`), passes `lora_scope="auto"` (all-token V1.5 / ref-only V1.0), and maps `Ref Size` (`max` / `match`) to CodecOPSD's new `picture_size` (`Adjusted (CodecOPSD)` / `Official setting`).
  * **Unlocked CodecOPSD in `chained-ccw` Mode**: Because CodecOPSD V1.5 applies its LoRA across all tokens (`lora_scope="all"`) and provides large speedups when `ref_video` inputs are connected, removed the forced block in `chained-ccw` mode (default remains `OFF`; recommended with V1.5 LoRA + `ref_video`, disable if image-only CCW shows reference drift).
* **v0.3.6 — Window-Level Resume Checkpoint (Toggle Mode + Auto-Delete)**:
  * **Automatic Per-Window Checkpointing (`temp/h3cc_resume/`)**: Atomically saves CPU latent checkpoints after each completed Pass 1 CCW window, and after each Pass 2 CCW window when Pass 1 uses `chained-ccw` (disabled & greyed out when `Fuse != chained-ccw`).
  * **Toggle-Gated Resume & Rewind (`Resume` / `Resume From` / `Clear`)**: Enable `Resume` (default `OFF` to prevent accidental stale resumes) after interrupting a long run to continue from the next window—or rewind to an earlier Pass 1 window (`Rewind -> P1 Wk`) or `Pass 2 (Start)`—while editing prompts or seed for remaining windows. Automatically deletes the checkpoint and resets `Resume` to `OFF` upon full completion.
* **v0.4.0 — Unified Inline Live & Resume Preview (`Fast` / `12fps` Toggle), 2-Column `Side / Stack` UI, Crash-Safe 2-Tier Cache & DiT Keep-Warm**:
  * **Built-In Live Sampling + Resume Video/Audio Preview (`PREVIEW`)**: Adds a collapsible, vertically resizable `PREVIEW` player directly above `SAMPLER & UPSCALE` that works even when `--preview-method` is `None` (suppressing ComfyUI's native bottom preview and detaching upstream preview-override wrappers on cloned models). Automatically detects `taeh3.safetensors` / `taeh3_decoder.safetensors` in `models/vae_approx/` (supporting both temporal `TAEHV` with `patch_size=2` patching and 2D flat TinyVAE, falling back to zero-VRAM `Latent2RGB`) and decodes live audio via a non-evicting GPU `Audio VAE` path (~10 ms inside `malloc_graph`, zero DiT eviction) or 0 ms cached Pass 1 / driven audio slicing in Pass 2.
  * **Live Preview `Fast` / `12fps` Switch & Zero-Overhead `Hide` / `Show`**: Defaults to **`Fast`** mode (12-latent cap → 24f @ ≤512px, ~40–60 ms/step, <150 MB peak VRAM) with a 1-click **`12fps`** toggle in the `PREVIEW` header for smooth chunked playback (up to 120f / 72 latents). Both `Fast`/`12fps` and `Hide`/`Show` take effect dynamically on the very next sampling step; mute, volume, and FPS mode persist via `localStorage` + `node.properties` without invalidating ComfyUI's node cache.
  * **Full Inline Player Controls & Per-Window Resume Playback**: Supports click play/pause, double-click / `⛶` fullscreen, seek scrubber, `◀|` / `▶` / `|▶` frame-stepping (`Shift` ±5f), volume slider + mute toggle, and per-window Resume checkpoint selectors (`W1`..`Wn`, `All`) decoded at full 24 fps / ≤1024px.
  * **2-Column `⇆ Side` / `⇅ Stack` Layout**: Defaults to a horizontal 2-column Side layout (Left: Parameters, Preview, Sampler & Upscale; Right: Overlap Timeline & Window Prompts) with a draggable column splitter (`34%–70%`, double-click reset) and 1-click top-bar toggle to Stack mode.
  * **2-Tier Per-Window Conditioning Cache & Crash-Safe `ComfyUI/user/h3cc_cache/` Storage**: Splits conditioning into prompt-independent shared Ref2VA (`refs_`, compact `ref_blocks` latents only on disk) and per-window CLIP conditionings (`win_`), so editing a single window's prompt skips re-encoding Ref2VA and all unchanged windows. Moves disk conditioning cache (`cond_cache/`) and Resume checkpoints (`resume/`) from `temp/` to persistent **`ComfyUI/user/h3cc_cache/`** with `fsync` + atomic `os.replace` writes so checkpoints survive crashes, reboots, and startup temp cleanup.
  * **DiT Keep-Warm, Selective Model Unload & Diagnostics**: Surgically evicts non-target models (`Qwen3-VL` / `VAE`) before Pass 1 while keeping the DiT weights hot in VRAM across Pass 1 → Pass 2 (`keep_model_loaded=True`), raises the Pass 2 VRAM guard cap when `strip_refs_pass2=True` (24 GB GPUs handle 5s 124f FHD in 1 window), adds clean interrupt propagation, and logs per-phase timing (`Cond | Pass1 | Pass2 | VAE | Deflicker | Total`).
* **v0.4.1 — Standalone `chained-ccw` Packed Preview Callback & Multi-Window Mask Device Fix**:
  * **Per-Window Packed Preview Callback (`_ccw_window_callback`)**: Fixed a first-step `unpack_latents` shape mismatch crash in `ComfyUI-H3-Context-Chain (Standalone)` on ComfyUI 0.49+/0.50+ caused by `CFGGuider.sample()` capturing full-sequence `latent_shapes` inside its packed preview callback closure. The wrapper now safely rebuilds the callback closure using the active window's `win_shapes` when running packed AV latents.
  * **Per-Window `denoise_mask` Device Alignment (`_move_mask_to_device`)**: Fixed a `cuda:0` vs `cpu` device mismatch error starting on Window 2 in `ComfyUI-H3-Context-Chain (Standalone)` when the incoming latent is on CPU by moving the generated per-window `denoise_mask` (both packed `Tensor` and unpacked `NestedTensor`) to `model_patcher.load_device` before calling `executor()`.
* **v0.4.2 — Resume Conditioning Skip (Completed Windows & Pass 2 Ref2VA Bypass)**:
  * **Pre-Resolved Resume Schedule Before Conditioning**: Evaluates Pass 1 and Pass 2 resume targets (`skip_pass1`, `p1_resume_idx`, `p2_resume_idx`) *before* conditioning runs, skipping CLIP / CodecOPSD encoding for completed windows that are no longer needed (e.g., resuming from W5/8 with `Latent Upscale = OFF` skips W1–W4 completely; resuming Pass 2 from W6/8 skips W1–W5 completely; resuming `pass1_done` with `Latent Upscale = OFF` skips conditioning 100% and jumps straight to VAE Decode).
  * **Zero-VAE Pass 2 Resume & Driven Audio Bypass**: When resuming directly into Pass 2 with `strip_refs_pass2 = True`, skips `vae_video`/`vae_audio` Ref2VA encoding completely (building only lightweight pixel `ref_items` if a remaining window misses CLIP cache) and skips redundant `ref_audio_1` driven audio latent encoding whenever Pass 1 is skipped. Identical prompts across remaining windows remain deduplicated via the per-window cache.
* **v0.4.3 — Context Window Fit Recalculation Fix (`Fit Win` & `Fit Dur`)**:
  * **Dynamic Window Count Cap & Safe `Ctx Len` / `Overlap` Bounds**: Removed the hardcoded `winCount <= 16` limit in `computeFitOptions()` that prevented the Fit bar from appearing on longer durations (`> 58s`) or forced extreme `192f/90f` or `107f/5f` suggestions. `Fit Win` now scales `maxWinCount` dynamically, keeps `Overlap` strictly `< 50%` of `Ctx Len` (`22f–56f`), caps `Ctx Len` to a VRAM-safe `73f–158f` range, and anchors fallback search around `124f` so drifted values recover cleanly.
  * **Restored `Fit Dur` Chip, Cache Key Fix & `Enter` Commit**: Added the `Fit Dur` option alongside `Fit Win` (adjusting duration to the nearest zero-pullback H3 grid boundary while preserving your current `Ctx Len`/`Overlap`, guaranteeing a Fit button for 100% of pullback cases), included `baseLayout.pullbackLat` in the layout cache key, and added immediate `Enter`-key commit on numeric inputs.

---

## Included Workflows

* `workflows/ComfyUI-H3-Context-Chain.json` — All-in-One workflow example.
* `workflows/ComfyUI-H3-Context-Chain_Standalone.json` — Standalone `MODEL -> MODEL` patch workflow example using native ComfyUI nodes.

---

## Installation

### Option 1: Comfy CLI / Comfy Registry
```bash
comfy node registry-install comfyui-h3-context-chain
```

### Option 2: Git Clone (Manual)
```bash
cd ComfyUI/custom_nodes
git clone https://github.com/javawock7618/ComfyUI-H3-Context-Chain.git
```

Restart ComfyUI and perform a hard refresh (`Ctrl + F5`) in your browser.

---

## Note

This custom node pack was created with **Gemini**.

## License

GNU General Public License v3.0 (GPL-3.0) — see [LICENSE](LICENSE).
