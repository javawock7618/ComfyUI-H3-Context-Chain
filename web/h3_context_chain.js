import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const TARGET_NODE = "ComfyUIH3ContextChain";
const AIO_NODE = "ComfyUIH3ContextChain";
const TARGET_NODES = new Set([TARGET_NODE]);
const PROP_KEY = "h3ContextChainState";
const FPS = 24;
const DEFAULT_W = 520;
const DEFAULT_SIDE_W = 940;
const DEFAULT_SIDE_H = 680;
const DEFAULT_LEFT_PCT = 52;
const MIN_LEFT_PCT = 34;
const MAX_LEFT_PCT = 70;
const MIN_W = 400;
const DEFAULT_H = 740;
const MIN_DOM_H = 300;
const MIN_PREV_H = 90;
const MAX_PREV_H = 420;
const DEFAULT_PREV_H = 180;
const MIN_TL_H = 36;
const MAX_TL_H = 220;
const DEFAULT_TL_H = 74;
const MIN_CARD_TA_H = 38;
const MAX_CARD_TA_H = 420;
const DEFAULT_CARD_TA_H = 56;

const COMPACT_WIDGET_NAMES = [
    "duration_sec",
    "width",
    "height",
    "context_length",
    "context_overlap",
    "ref_image_size",
    "prompt_join_mode",
    "fuse_method",
    "freenoise",
    "sampler_name",
    "scheduler",
    "steps",
    "noise_seed",
    "control_after_generate",
    "anchor_strength",
    "audio_anchor_strength",
    "audio_crossfade",
    "seed_offset_per_window",
    "enable_latent_upscale",
    "upscale_scale",
    "upscale_steps",
    "upscale_denoise",
    "enable_tiled_decode",
    "enable_deflicker",
    "deflicker_strength",
    "deflicker_direction",
    "deflicker_threshold",
    "prompts_state",
    "audio_mode",
    "audio_driven_strength",
    "upscale_fuse_method",
    "strip_refs_pass2",
    "enable_disk_cache",
    "enable_codecopsd",
    "codecopsd_lora",
];

// Dynamic auto-grow input groups: start with _1, grow up to max as connected
const DYNAMIC_GROUPS = [
    { prefix: "prompt_", type: "STRING", max: 9 },
    { prefix: "ref_image_", type: "IMAGE", max: 9 },
    { prefix: "ref_video_", type: "IMAGE", max: 3 },
    { prefix: "ref_video_audio_", type: "AUDIO", max: 3 },
    { prefix: "ref_audio_", type: "AUDIO", max: 3 },
];

const SLOT_PATTERN = /^(model|clip|vae_video|vae_audio|latent_upscale_model|optical_flow_model|width_in|height_in|duration_in|ctx_len_in|overlap_in|prompt_global|prompt_\d+|ref_image_\d+|ref_video_\d+|ref_video_audio_\d+|ref_audio_\d+|image|audio|fps)$/i;

// =========================================================================
// H3 Frame / Latent / Static-Standard Window Math (exact native parity)
// =========================================================================

function clampNum(val, minVal, maxVal, fallback = 0) {
    const n = Number(val);
    if (!Number.isFinite(n)) return fallback;
    return Math.min(maxVal, Math.max(minVal, n));
}

function alignFrameCount(n) {
    let f = Math.max(5, Math.round(Number(n) || 5));
    while (f % 17 !== 5) f += 1;
    return f;
}

function snapToH3Grid(n, minVal) {
    const base = Math.max(minVal, Math.round(Number(n) || minVal));
    const k = Math.max(0, Math.round((base - 5) / 17));
    return Math.max(minVal, k * 17 + 5);
}

function snapMultiple(n, mult, minVal, maxVal) {
    const v = clampNum(n, minVal, maxVal, minVal);
    return Math.max(minVal, Math.min(maxVal, Math.round(v / mult) * mult));
}

function videoLatentT(frameCount) {
    return frameCount <= 5 ? 2 : Math.floor((frameCount - 5) / 17) * 5 + 2;
}

function computeH3Windows(durationSec, contextLength, contextOverlap, exactFramesOverride = null) {
    const rawFrames =
        exactFramesOverride !== null && Number.isFinite(exactFramesOverride) && exactFramesOverride > 0
            ? Math.max(5, Math.round(exactFramesOverride))
            : Math.max(5, Math.round((Number(durationSec) || 5) * FPS));
    const totalFrames = alignFrameCount(rawFrames);
    const totalLat = videoLatentT(totalFrames);

    const ctxLenFrames = alignFrameCount(Math.max(22, Number(contextLength) || 124));
    let ctxOvFrames = alignFrameCount(Math.max(5, Number(contextOverlap) || 39));
    const maxOvFrames = Math.max(5, ctxLenFrames - 17);
    if (ctxOvFrames > maxOvFrames) ctxOvFrames = maxOvFrames;

    const ctxLenLat = videoLatentT(ctxLenFrames);
    const ctxOvLat = Math.max(0, Math.min(videoLatentT(ctxOvFrames), ctxLenLat - 5));

    const windows = [];
    if (totalLat <= ctxLenLat) {
        windows.push({ startLat: 0, endLat: totalLat });
    } else {
        const delta = Math.max(1, ctxLenLat - ctxOvLat);
        for (let startIdx = 0; startIdx < totalLat; startIdx += delta) {
            const ending = startIdx + ctxLenLat;
            if (ending >= totalLat) {
                const finalDelta = ending - totalLat;
                const finalStart = Math.max(0, startIdx - finalDelta);
                windows.push({
                    startLat: finalStart,
                    endLat: Math.min(totalLat, finalStart + ctxLenLat),
                });
                break;
            }
            windows.push({ startLat: startIdx, endLat: ending });
        }
    }

    const totalSec = totalFrames / FPS;
    const mapped = windows.map((w, idx) => {
        const startRatio = totalLat > 0 ? w.startLat / totalLat : 0;
        const endRatio = totalLat > 0 ? w.endLat / totalLat : 1;
        const startFrame = Math.round(startRatio * totalFrames);
        const endFrame = Math.round(endRatio * totalFrames);
        return {
            index: idx,
            startLat: w.startLat,
            endLat: w.endLat,
            startRatio,
            endRatio,
            startFrame,
            endFrame,
            startSec: startFrame / FPS,
            endSec: endFrame / FPS,
        };
    });

    const deltaLat = Math.max(1, ctxLenLat - ctxOvLat);
    let pullbackLat = 0;
    let tailExtraFrames = 0;
    if (mapped.length >= 2) {
        const prev = mapped[mapped.length - 2];
        const last = mapped[mapped.length - 1];
        const expectedStart = prev.startLat + deltaLat;
        pullbackLat = Math.max(0, expectedStart - last.startLat);
        tailExtraFrames = Math.max(0, last.endFrame - prev.endFrame);
    }

    return {
        totalFrames,
        totalLat,
        totalSec,
        ctxLenFrames,
        ctxOvFrames,
        ctxLenLat,
        ctxOvLat,
        deltaLat,
        pullbackLat,
        tailExtraFrames,
        tailExtraSec: tailExtraFrames / FPS,
        windows: mapped,
    };
}

function framesToExactDurSec(targetFrames) {
    const ideal = targetFrames / FPS;
    const cands1 = [
        Number(ideal.toFixed(1)),
        Number((ideal - 0.1).toFixed(1)),
        Number((ideal + 0.1).toFixed(1)),
    ];
    for (const d of cands1) {
        if (d >= 0.2 && alignFrameCount(Math.round(d * FPS)) === targetFrames) {
            return d;
        }
    }
    for (let step = -5; step <= 5; step++) {
        const d = Number((ideal + step * 0.01).toFixed(2));
        if (d >= 0.2 && alignFrameCount(Math.round(d * FPS)) === targetFrames) {
            return d;
        }
    }
    return Number(ideal.toFixed(2));
}

function computeFitOptions(layout, durLinked, winLinked = false) {
    if (!layout || layout.pullbackLat <= 0 || layout.windows.length < 2) {
        return null;
    }
    const n = layout.windows.length;
    const options = [];

    const K = Math.floor((layout.totalFrames - 5) / 17);
    const curL = Math.floor((layout.ctxLenFrames - 5) / 17);
    const curO = Math.floor((layout.ctxOvFrames - 5) / 17);
    // Scale allowed window count dynamically (supports up to 150s without forcing giant VRAM windows)
    const maxWinCount = Math.min(64, Math.max(n + 3, Math.ceil(n * 1.35)));

    const findBestWinFit = (minO, maxOCap, minL, maxL) => {
        let best = null;
        const lo = Math.max(2, minL);
        const hi = Math.min(11, maxL);
        for (let L = lo; L <= hi; L++) {
            if (L >= K) continue;
            // Strictly < 50% overlap (blocks 107/56, 141/73, 175/90) and caps overlap to <= 56f (O <= 3)
            const ovHi = Math.min(maxOCap, Math.floor((L - 1) / 2));
            for (let O = minO; O <= ovHi; O++) {
                const stride = L - O;
                if (stride <= 0) continue;
                if ((K - L) % stride !== 0) continue;
                const winCount = 1 + (K - L) / stride;
                if (winCount < 2 || winCount > maxWinCount) continue;
                const lenPen = L < curL ? (curL - L) * 2.6 : (L - curL) * 2.0;
                const vramPen = Math.max(0, L - 8) * 2.5;
                const ovPen = Math.abs(O - curO) * 1.1 + (O < 2 ? 2.2 : 0.0);
                const winPen = winCount > n ? (winCount - n) * 1.8 : (n - winCount) * 0.5;
                const score = lenPen + vramPen + ovPen + winPen;
                if (!best || score < best.score) {
                    best = {
                        score,
                        winCount,
                        ctxLenFrames: L * 17 + 5,
                        ctxOvFrames: O * 17 + 5,
                    };
                }
            }
        }
        return best;
    };

    // 1. Fit Window (keep current duration exact; stay in safe 73f..158f / 22f..56f range, never 5f overlap or 192f+ OOM)
    const bestWin = !winLinked
        ? (
            findBestWinFit(2, 3, Math.max(5, curL - 1), Math.min(9, curL + 1)) ||
            findBestWinFit(1, 3, Math.max(4, curL - 2), Math.min(9, curL + 2)) ||
            findBestWinFit(1, 3, 4, 9)
        )
        : null;
    if (bestWin) {
        options.push({
            kind: "window",
            label: `Fit Win ${bestWin.ctxLenFrames}/${bestWin.ctxOvFrames} (${bestWin.winCount}W)`,
            title: `Keep ${layout.totalSec.toFixed(1)}s and set Ctx Len=${bestWin.ctxLenFrames}f, Overlap=${bestWin.ctxOvFrames}f for exact ${bestWin.winCount} windows (0 pullback)`,
            ctxLenFrames: bestWin.ctxLenFrames,
            ctxOvFrames: bestWin.ctxOvFrames,
        });
    }

    // 2. Fit Duration (keep current Ctx Len / Overlap exact; nudge duration to nearest 0-pullback H3 grid boundary)
    if (!durLinked) {
        const stride = curL - curO;
        if (stride > 0) {
            const kDown = curL + (n - 2) * stride;
            const kUp = curL + (n - 1) * stride;
            const cands = [];
            if (kDown >= curL && kDown < K) {
                const fDown = kDown * 17 + 5;
                const dDown = framesToExactDurSec(fDown);
                if (dDown >= 0.2 && dDown <= 150.0) {
                    cands.push({ dist: K - kDown, durSec: dDown, winCount: n - 1, frames: fDown });
                }
            }
            if (kUp > K) {
                const fUp = kUp * 17 + 5;
                const dUp = framesToExactDurSec(fUp);
                if (dUp >= 0.2 && dUp <= 150.0) {
                    cands.push({ dist: kUp - K, durSec: dUp, winCount: n, frames: fUp });
                }
            }
            cands.sort((a, b) => a.dist - b.dist);
            if (cands.length > 0) {
                const bestDur = cands[0];
                options.push({
                    kind: "duration",
                    label: `Fit Dur ${bestDur.durSec.toFixed(1)}s (${bestDur.winCount}W)`,
                    title: `Keep Ctx Len=${layout.ctxLenFrames}f / Overlap=${layout.ctxOvFrames}f and adjust duration to ${bestDur.durSec.toFixed(1)}s (${bestDur.frames}f, exact ${bestDur.winCount} windows)`,
                    durationSec: bestDur.durSec,
                });
            }
        }
    }

    return options.length > 0 ? options : null;
}

// =========================================================================
// Dynamic Auto-Grow Input Slots (1 -> 2 -> 3 ... on connect, trim on disconnect)
// =========================================================================

function syncDynamicInputs(node) {
    if (!node || !Array.isArray(node.inputs)) return false;
    let changed = false;

    // Remove legacy `length_in` slot if present from older saved workflows
    for (let i = node.inputs.length - 1; i >= 0; i--) {
        if (node.inputs[i]?.name === "length_in") {
            node.removeInput(i);
            changed = true;
        }
    }

    for (const grp of DYNAMIC_GROUPS) {
        const regex = new RegExp(`^${grp.prefix}(\\d+)$`);
        const matching = [];
        for (let i = 0; i < node.inputs.length; i++) {
            const inp = node.inputs[i];
            if (!inp || typeof inp.name !== "string") continue;
            const m = inp.name.match(regex);
            if (m) {
                matching.push({ idx: i, num: parseInt(m[1], 10), inp });
            }
        }
        matching.sort((a, b) => a.num - b.num);

        // Highest connected slot number
        let maxConnected = 0;
        for (const item of matching) {
            if (item.inp.link != null && item.num > maxConnected) {
                maxConnected = item.num;
            }
        }
        const desiredMax = Math.min(grp.max, Math.max(1, maxConnected + 1));

        // Remove trailing unconnected slots above desiredMax (from highest down)
        for (let k = matching.length - 1; k >= 0; k--) {
            const item = matching[k];
            if (item.num > desiredMax && item.inp.link == null) {
                const curIdx = node.inputs.indexOf(item.inp);
                if (curIdx >= 0) {
                    node.removeInput(curIdx);
                    changed = true;
                }
            }
        }

        // Add missing slots up to desiredMax
        const existingNums = new Set();
        for (const inp of node.inputs) {
            const m = inp?.name?.match?.(regex);
            if (m) existingNums.add(parseInt(m[1], 10));
        }

        for (let num = 1; num <= desiredMax; num++) {
            if (!existingNums.has(num)) {
                node.addInput(`${grp.prefix}${num}`, grp.type);
                changed = true;
            }
        }
    }

    if (changed) {
        node.setDirtyCanvas?.(true, true);
        app.graph?.setDirtyCanvas?.(true, true);
    }
    return changed;
}

// =========================================================================
// Read Upstream Linked Primitive Value (for live duration/width/height preview)
// =========================================================================

function getInputSlot(node, name) {
    return node?.inputs?.find((inp) => inp && inp.name === name) || null;
}

function isInputConnected(node, name) {
    const slot = getInputSlot(node, name);
    if (!slot || slot.link == null) return false;

    const graph = node?.graph || app.graph;
    if (!graph) return true;

    let curSlot = slot;
    let expectedType = String(slot.type || "*");
    const visited = new Set();

    for (let depth = 0; depth < 16; depth++) {
        if (!curSlot || curSlot.link == null) return false;
        const link = getGraphLink(graph, curSlot.link);
        if (!link) return false;

        const originNode = graph.getNodeById?.(link.origin_id);
        if (!originNode || visited.has(originNode.id)) return false;
        visited.add(originNode.id);

        const mode = Number(originNode.mode ?? 0);
        // LiteGraph.NEVER (2) = Muted -> output is inactive
        if (mode === 2) return false;

        const typeStr = String(originNode.type || originNode.comfyClass || "").toLowerCase();
        const isReroute =
            typeStr === "reroute" ||
            typeStr.includes("reroute") ||
            ((!originNode.widgets || originNode.widgets.length === 0) &&
                Array.isArray(originNode.inputs) &&
                originNode.inputs.length === 1 &&
                originNode.inputs[0]?.link != null);

        if (isReroute) {
            const nextSlot = originNode.inputs?.[0];
            if (!nextSlot || nextSlot.link == null) return false;
            curSlot = nextSlot;
            continue;
        }

        // KJNodes / virtual GetNode -> matching SetNode
        if (typeStr === "getnode" || typeStr.startsWith("getnode")) {
            const varName = String(originNode.widgets?.[0]?.value ?? originNode.widgets_values?.[0] ?? "").trim();
            if (varName && Array.isArray(graph._nodes)) {
                const setNode = graph._nodes.find((n) => {
                    if (!n) return false;
                    const nt = String(n.type || n.comfyClass || "").toLowerCase();
                    if (!nt.startsWith("setnode")) return false;
                    const sv = String(n.widgets?.[0]?.value ?? n.widgets_values?.[0] ?? "").trim();
                    return sv === varName;
                });
                if (!setNode || Number(setNode.mode ?? 0) === 2) return false;
                const setInp = setNode.inputs?.find((inp) => inp && inp.link != null);
                if (!setInp) return false;
                curSlot = setInp;
                continue;
            }
            return false;
        }

        // LiteGraph.BYPASS (4) -> passes through matching-type connected input, otherwise inactive (e.g. bypassed LoadAudio)
        if (mode === 4) {
            const outType = String(originNode.outputs?.[link.origin_slot]?.type || expectedType || "*");
            const passInp = originNode.inputs?.find((inp) => {
                if (!inp || inp.link == null) return false;
                const inType = String(inp.type || "*");
                return outType === "*" || inType === "*" || inType === outType;
            });
            if (!passInp) return false;
            expectedType = outType;
            curSlot = passInp;
            continue;
        }

        return true;
    }
    return false;
}

function getGraphLink(graph, linkId) {
    if (!graph || linkId == null) return null;
    const links = graph.links;
    if (!links) return null;
    if (links instanceof Map) {
        return links.get(linkId) || links.get(Number(linkId)) || links.get(String(linkId)) || null;
    }
    if (typeof links.get === "function") {
        return links.get(linkId) || links.get(Number(linkId)) || null;
    }
    return links[linkId] || links[String(linkId)] || null;
}

function tryReadLinkedNumber(node, inputName) {
    const graph = node?.graph || app.graph;
    if (!graph) return null;

    let curNode = node;
    let curSlot = getInputSlot(curNode, inputName);
    let link = null;
    const visited = new Set();

    // Traverse through Reroute / passthrough nodes up to 12 hops
    for (let depth = 0; depth < 12; depth++) {
        if (!curSlot || curSlot.link == null) return null;
        link = getGraphLink(graph, curSlot.link);
        if (!link) return null;

        const originNode = graph.getNodeById?.(link.origin_id);
        if (!originNode || visited.has(originNode.id)) return null;
        visited.add(originNode.id);

        const typeStr = String(originNode.type || originNode.comfyClass || "").toLowerCase();
        const isReroute =
            typeStr === "reroute" ||
            typeStr.includes("reroute") ||
            ((!originNode.widgets || originNode.widgets.length === 0) &&
                Array.isArray(originNode.inputs) &&
                originNode.inputs.length === 1 &&
                originNode.inputs[0]?.link != null);

        if (isReroute && originNode.inputs?.[0]?.link != null) {
            curNode = originNode;
            curSlot = originNode.inputs[0];
            continue;
        }

        // Traverse KJNodes / virtual GetNode -> matching SetNode
        if (typeStr === "getnode" || typeStr.startsWith("getnode")) {
            const varName = String(originNode.widgets?.[0]?.value ?? originNode.widgets_values?.[0] ?? "").trim();
            if (varName && Array.isArray(graph._nodes)) {
                const setNode = graph._nodes.find((n) => {
                    if (!n) return false;
                    const nt = String(n.type || n.comfyClass || "").toLowerCase();
                    if (!nt.startsWith("setnode")) return false;
                    const sv = String(n.widgets?.[0]?.value ?? n.widgets_values?.[0] ?? "").trim();
                    return sv === varName;
                });
                const setInp = setNode?.inputs?.find((inp) => inp && inp.link != null);
                if (setNode && setInp) {
                    curNode = setNode;
                    curSlot = setInp;
                    continue;
                }
            }
        }

        // Extract numeric value strictly from pure primitive/constant nodes OR
        // widgets whose name explicitly matches the connected output slot name.
        // (Avoids picking unrelated widgets like multiple=32 or batch_size=1 on Image/Video loaders.)
        if (Array.isArray(originNode.widgets) && originNode.widgets.length > 0) {
            const outName = String(originNode.outputs?.[link.origin_slot]?.name || "").toLowerCase();

            const isNumericWidget = (w) => {
                if (!w || w.value === undefined || w.value === null || w.value === "") return false;
                if (typeof w.value === "boolean") return false;
                const wType = String(w.type || "").toLowerCase();
                if (wType === "combo" || wType === "toggle" || wType === "button") return false;
                const n = Number(w.value);
                return Number.isFinite(n) && n > 0;
            };

            const meaningfulWidgets = originNode.widgets.filter((w) => {
                if (!w || w.hidden) return false;
                const wn = String(w.name || "").toLowerCase();
                if (wn === "control_after_generate") return false;
                const wt = String(w.type || "").toLowerCase();
                if (wt === "button" || wt === "converted-widget") return false;
                return true;
            });

            const isPureNumericPrimitive =
                meaningfulWidgets.length === 1 &&
                isNumericWidget(meaningfulWidgets[0]) &&
                (!Array.isArray(originNode.inputs) || originNode.inputs.every((i) => !i || i.link == null));

            if (isPureNumericPrimitive) {
                return Number(meaningfulWidgets[0].value);
            }

            // Accept a widget whose name matches the exact output slot name (e.g., width / height / duration)
            if (outName && outName !== "int" && outName !== "float" && outName !== "number" && outName !== "value") {
                const exact = originNode.widgets.find(
                    (w) => String(w?.name || "").toLowerCase() === outName && isNumericWidget(w)
                );
                if (exact) {
                    return Number(exact.value);
                }
            }

            // Also match target semantic name (width/height) if origin node has an explicit width/height widget
            // and has no image/video inputs (i.e. a pure size/resolution selector node)
            const targetKeys =
                inputName === "width_in"
                    ? ["width"]
                    : inputName === "height_in"
                        ? ["height"]
                        : inputName === "ctx_len_in"
                            ? ["context_length", "ctx_len"]
                            : inputName === "overlap_in"
                                ? ["context_overlap", "overlap"]
                                : [];
            if (targetKeys.length > 0 && (!Array.isArray(originNode.inputs) || originNode.inputs.every((i) => !i || i.link == null))) {
                const semMatch = originNode.widgets.find(
                    (w) => targetKeys.includes(String(w?.name || "").toLowerCase()) && isNumericWidget(w)
                );
                if (semMatch) {
                    return Number(semMatch.value);
                }
            }
        }
        return null;
    }
    return null;
}

// =========================================================================
// Collapsible I/O Slots Controller (Nodes 2.0 Vue clean DOM collapse)
// =========================================================================

function isLiveGraphNode(node) {
    if (!node || !node.graph) return false;
    if (typeof node.graph.getNodeById === "function" && node.id != null) {
        return node.graph.getNodeById(node.id) === node;
    }
    return Array.isArray(node.graph._nodes) ? node.graph._nodes.includes(node) : true;
}

function sanitizeNullMetadataProps(props) {
    if (!props || typeof props !== "object") return;
    for (const key of ["aux_id", "cnr_id", "ver"]) {
        if (props[key] === null) {
            delete props[key];
        }
    }
}

const _ioRegistry = new Map();
let _sharedIoObserver = null;
let _sharedIoTimer = null;

function isVueNodesMode() {
    if (typeof window !== "undefined" && window.LiteGraph && window.LiteGraph.vueNodesMode) return true;
    if (typeof LiteGraph !== "undefined" && LiteGraph.vueNodesMode) return true;
    return false;
}

function _findNodeCard(node, rootEl) {
    if (rootEl && typeof rootEl.closest === "function") {
        const viaRoot = rootEl.closest("[data-node-id], .lg-node, .comfy-node");
        if (viaRoot) return viaRoot;
    }
    if (node?.id != null && typeof document !== "undefined") {
        return document.querySelector(
            `[data-node-id="${node.id}"], .lg-node[data-id="${node.id}"], .comfy-node[data-node-id="${node.id}"]`
        );
    }
    return null;
}

function _restoreSlotEl(el) {
    if (!el || !el.style) return;
    el.classList?.remove("h3cc-io-collapsed-slot");
    el.style.maxHeight = "";
    el.style.minHeight = "";
    el.style.height = "";
    el.style.overflow = "";
    el.style.paddingTop = "";
    el.style.paddingBottom = "";
    el.style.marginTop = "";
    el.style.marginBottom = "";
    el.style.borderTopWidth = "";
    el.style.borderBottomWidth = "";
    el.style.opacity = "";
    el.style.pointerEvents = "";
    if (el.dataset) delete el.dataset.h3ccIoCollapsed;
}

function _collapseSlotEl(el) {
    if (!el || !el.style) return;
    el.classList?.add("h3cc-io-collapsed-slot");
    if (el.dataset) el.dataset.h3ccIoCollapsed = "1";
}

function _isHeaderEl(el, card, node) {
    if (!el || el.nodeType !== 1) return false;
    const cls = String(el.className || "").toLowerCase();
    if (cls.includes("header") || cls.includes("title")) return true;
    if (el.querySelector?.('[class*="header"], [class*="title"]')) return true;
    if (card && el.parentElement === card && card.firstElementChild === el) {
        const txt = (el.textContent || "").trim();
        const nodeTitle = String(node?.title || "").trim();
        if (txt.includes("ComfyUI-H3-Context-Chain") || (nodeTitle && txt.includes(nodeTitle))) {
            return true;
        }
    }
    return false;
}

function _isForbiddenCollapseContainer(el, rootEl, card, node) {
    if (!el || el === card || el.nodeType !== 1) return true;
    if (rootEl && (el === rootEl || rootEl.contains(el) || el.contains(rootEl))) return true;
    if (_isHeaderEl(el, card, node)) return true;
    const cls = String(el.className || "").toLowerCase();
    if (
        cls.includes("lg-node-widget") ||
        cls.includes("dom-widget") ||
        cls.includes("node-body") ||
        cls.includes("node-content")
    ) {
        return true;
    }
    for (const ch of el.children || []) {
        if (_isHeaderEl(ch, card, node)) return true;
    }
    return false;
}

function _applyDomCollapse(node, rootEl, collapsed) {
    if (typeof document === "undefined" || !node || !isVueNodesMode()) return;
    if (!isLiveGraphNode(node)) return;
    if (rootEl && !rootEl.isConnected) return;
    const card = _findNodeCard(node, rootEl);
    if (!card) return;

    if (!collapsed) {
        const prev = card.querySelectorAll('[data-h3cc-io-collapsed="1"], .h3cc-io-collapsed-slot');
        for (const el of prev) _restoreSlotEl(el);
        const bodies = card.querySelectorAll(".h3cc-io-collapsed-body");
        for (const b of bodies) b.classList.remove("h3cc-io-collapsed-body");
        return;
    }

    const prev = card.querySelectorAll('[data-h3cc-io-collapsed="1"], .h3cc-io-collapsed-slot');
    for (const el of prev) {
        if (_isForbiddenCollapseContainer(el, rootEl, card, node)) {
            _restoreSlotEl(el);
        }
    }

    const containers = new Set();
    const bodyContainers = new Set();

    // 1. Direct slot selectors -> hoist to outermost non-forbidden slot wrapper
    const bySel = card.querySelectorAll(
        '.lg-node-slots, .node-slots, [data-slot-key], [data-slot-name], .lg-slot, .comfy-slot, .slot-row, [class*="node-slot"], [class*="lg-slot"], [class*="slot"]'
    );
    for (const el of bySel) {
        if (_isForbiddenCollapseContainer(el, rootEl, card, node)) continue;
        let cur = el;
        while (cur.parentElement && cur.parentElement !== card) {
            const parent = cur.parentElement;
            if (_isForbiddenCollapseContainer(parent, rootEl, card, node)) break;
            cur = parent;
        }
        if (!_isForbiddenCollapseContainer(cur, rootEl, card, node)) {
            containers.add(cur);
            if (cur.parentElement && cur.parentElement !== card) {
                bodyContainers.add(cur.parentElement);
            }
        }
    }

    // 2. Walk up from rootEl to card and collapse EVERY preceding sibling block above widgets
    //    (catches Tailwind-only slot wrappers / spacers in Frontend 1.61+ without 'slot' class names)
    let curBranch = rootEl;
    while (curBranch && curBranch.parentElement) {
        const parent = curBranch.parentElement;
        const children = Array.from(parent.children);
        const curIdx = children.indexOf(curBranch);
        for (let i = 0; i < curIdx; i++) {
            const sib = children[i];
            if (_isForbiddenCollapseContainer(sib, rootEl, card, node)) continue;
            containers.add(sib);
            if (parent !== card) {
                bodyContainers.add(parent);
            }
        }
        if (parent === card) break;
        curBranch = parent;
    }

    for (const c of containers) _collapseSlotEl(c);
    for (const bc of bodyContainers) {
        if (bc !== card && !_isHeaderEl(bc, card, node)) {
            bc.classList.add("h3cc-io-collapsed-body");
        }
    }
}

function _scheduleSharedIoSync(delayMs = 60) {
    if (_ioRegistry.size === 0) return;
    if (_sharedIoTimer) clearTimeout(_sharedIoTimer);
    _sharedIoTimer = setTimeout(() => {
        _sharedIoTimer = null;
        for (const [n, cfg] of [..._ioRegistry.entries()]) {
            if (!n || !isLiveGraphNode(n)) {
                _ioRegistry.delete(n);
                continue;
            }
            if (cfg.getCollapsed()) _applyDomCollapse(n, cfg.getRoot(), true);
        }
    }, delayMs);
}

function _ensureSharedIoObserver() {
    if (_sharedIoObserver || typeof MutationObserver === "undefined" || typeof document === "undefined") return;
    const target = document.body || document.documentElement;
    if (!target) return;
    _sharedIoObserver = new MutationObserver((mutations) => {
        if (_ioRegistry.size === 0 || !isVueNodesMode()) return;
        let anyCollapsed = false;
        for (const cfg of _ioRegistry.values()) {
            if (cfg.getCollapsed()) {
                anyCollapsed = true;
                break;
            }
        }
        if (!anyCollapsed) return;
        for (const m of mutations) {
            if (!m.addedNodes || m.addedNodes.length === 0) continue;
            for (const added of m.addedNodes) {
                if (added && added.nodeType === 1) {
                    _scheduleSharedIoSync(80);
                    return;
                }
            }
        }
    });
    _sharedIoObserver.observe(target, { childList: true, subtree: true });
}

function isSizePair(val) {
    return val != null && typeof val.length === "number" && val.length >= 2;
}

function installCollapsibleIoSlots(node, { buttonEl, getRoot, getCollapsed, setCollapsed, onAfterChange }) {
    const getOrigSlotLabel = (slot) => {
        if (!slot) return "";
        if (typeof slot.__h3ccOrigLabel === "string" && slot.__h3ccOrigLabel.trim() !== "") {
            return slot.__h3ccOrigLabel;
        }
        const candidate =
            typeof slot.label === "string" && slot.label.trim() !== ""
                ? slot.label
                : String(slot.name || "");
        slot.__h3ccOrigLabel = candidate;
        return candidate;
    };

    const syncCanvasPositions = () => {
        if (!node) return;
        const nodeW = isSizePair(node.size) && node.size[0] > 0 ? node.size[0] : DEFAULT_W;
        const titleH =
            typeof LiteGraph !== "undefined" && LiteGraph.NODE_TITLE_HEIGHT
                ? LiteGraph.NODE_TITLE_HEIGHT
                : 30;
        const cy = -Math.round(titleH * 0.5);

        if (Array.isArray(node.inputs)) {
            for (const inp of node.inputs) {
                if (!inp) continue;
                getOrigSlotLabel(inp);
                if (!isSizePair(inp.pos)) {
                    inp.pos = [0, cy];
                } else {
                    inp.pos[0] = 0;
                    inp.pos[1] = cy;
                }
                inp.label = " ";
            }
        }
        if (Array.isArray(node.outputs)) {
            for (const out of node.outputs) {
                if (!out) continue;
                getOrigSlotLabel(out);
                if (!isSizePair(out.pos)) {
                    out.pos = [nodeW, cy];
                } else {
                    out.pos[0] = nodeW;
                    out.pos[1] = cy;
                }
                out.label = " ";
            }
        }
        node.widgets_start_y = 6;
    };

    const clearCanvasSlotPositionsOnly = () => {
        if (!node) return;
        if (Array.isArray(node.inputs)) {
            for (const inp of node.inputs) {
                if (!inp) continue;
                const orig = getOrigSlotLabel(inp);
                if (inp.pos !== undefined) delete inp.pos;
                if (inp.label !== orig) inp.label = orig;
            }
        }
        if (Array.isArray(node.outputs)) {
            for (const out of node.outputs) {
                if (!out) continue;
                const orig = getOrigSlotLabel(out);
                if (out.pos !== undefined) delete out.pos;
                if (out.label !== orig) out.label = orig;
            }
        }
    };

    const applyCanvasMode = (collapsed) => {
        if (!node) return;
        if (isVueNodesMode()) {
            clearCanvasSlotPositionsOnly();
            node.widgets_start_y = undefined;
            return;
        }
        if (collapsed) {
            syncCanvasPositions();
        } else {
            clearCanvasSlotPositionsOnly();
            node.widgets_start_y = undefined;
        }
    };

    const countConnections = () => {
        let inCount = 0;
        let outCount = 0;
        if (Array.isArray(node?.inputs)) {
            for (const inp of node.inputs) if (inp && inp.link != null) inCount++;
        }
        if (Array.isArray(node?.outputs)) {
            for (const out of node.outputs) if (out && Array.isArray(out.links) && out.links.length > 0) outCount++;
        }
        return { inCount, outCount };
    };

    const updateButton = () => {
        if (!buttonEl) return;
        buttonEl.style.display = "inline-flex";
        const collapsed = Boolean(getCollapsed());
        const { inCount, outCount } = countConnections();
        const arrow = collapsed ? "▸" : "▾";
        const badge = inCount > 0 || outCount > 0 ? ` (${inCount}→${outCount})` : "";
        buttonEl.textContent = `${arrow} I/O${badge}`;
        buttonEl.classList.toggle("collapsed", collapsed);
    };

    const ensureRegistered = () => {
        if (isLiveGraphNode(node) && !_ioRegistry.has(node)) {
            _ioRegistry.set(node, { getRoot, getCollapsed: () => Boolean(getCollapsed()) });
            _ensureSharedIoObserver();
        }
    };

    let lastCollapsedCard = null;
    const followupTimers = [];

    const clearFollowupTimers = () => {
        while (followupTimers.length > 0) {
            clearTimeout(followupTimers.pop());
        }
    };

    const syncCollapsedDom = (forceDom = false) => {
        if (!isLiveGraphNode(node)) return;
        ensureRegistered();
        const cur = Boolean(getCollapsed());
        if (isVueNodesMode()) {
            clearCanvasSlotPositionsOnly();
            node.widgets_start_y = undefined;
            if (cur) {
                const rootEl = getRoot();
                const card = _findNodeCard(node, rootEl);
                const needsDom =
                    forceDom ||
                    !card ||
                    card !== lastCollapsedCard ||
                    !card.querySelector(".h3cc-io-collapsed-slot");
                if (needsDom) {
                    _applyDomCollapse(node, rootEl, true);
                    lastCollapsedCard = card;
                }
            } else {
                lastCollapsedCard = null;
            }
        } else if (cur) {
            syncCanvasPositions();
        }
    };

    const applyCollapse = (scheduleFollowup = true) => {
        ensureRegistered();
        updateButton();
        const collapsed = Boolean(getCollapsed());
        applyCanvasMode(collapsed);
        if (isVueNodesMode()) {
            const rootEl = getRoot();
            _applyDomCollapse(node, rootEl, collapsed);
            lastCollapsedCard = collapsed ? _findNodeCard(node, rootEl) : null;
        }
        node.setDirtyCanvas?.(true, true);
        app.graph?.setDirtyCanvas?.(true, true);
        if (scheduleFollowup) {
            clearFollowupTimers();
            const runFollowup = () => {
                if (!isLiveGraphNode(node)) return;
                ensureRegistered();
                updateButton();
                const cur = Boolean(getCollapsed());
                if (isVueNodesMode()) {
                    clearCanvasSlotPositionsOnly();
                    node.widgets_start_y = undefined;
                    const rootEl = getRoot();
                    _applyDomCollapse(node, rootEl, cur);
                    lastCollapsedCard = cur ? _findNodeCard(node, rootEl) : null;
                } else if (cur) {
                    syncCanvasPositions();
                }
                app.graph?.setDirtyCanvas?.(true, true);
            };
            requestAnimationFrame(runFollowup);
            followupTimers.push(setTimeout(runFollowup, 80));
            followupTimers.push(setTimeout(runFollowup, 250));
            followupTimers.push(setTimeout(runFollowup, 550));
        }
    };

    if (buttonEl) {
        let lastToggleTs = 0;
        const triggerToggle = (e) => {
            const now = performance.now();
            if (now - lastToggleTs < 120) return;
            lastToggleTs = now;
            e.stopPropagation();
            e.preventDefault();
            const next = !Boolean(getCollapsed());
            setCollapsed(next);
            applyCollapse(true);
            onAfterChange?.(next);
        };
        buttonEl.addEventListener("pointerdown", (e) => {
            if (e.button !== 0) return;
            triggerToggle(e);
        });
        buttonEl.addEventListener("mousedown", (e) => e.stopPropagation());
        buttonEl.addEventListener("click", (e) => {
            e.stopPropagation();
            e.preventDefault();
            if (e.detail === 0) triggerToggle(e);
        });
    }

    const prevOnDrawBackground = node.onDrawBackground;
    node.onDrawBackground = function () {
        if (!isVueNodesMode()) {
            if (Boolean(getCollapsed())) {
                syncCanvasPositions();
            } else if (this.widgets_start_y !== undefined) {
                clearCanvasSlotPositionsOnly();
                this.widgets_start_y = undefined;
            }
        }
        return prevOnDrawBackground ? prevOnDrawBackground.apply(this, arguments) : undefined;
    };

    const prevGetConnectionPos = node.getConnectionPos;
    node.getConnectionPos = function (isInput, slotNumber, out) {
        if (!isVueNodesMode() && Boolean(getCollapsed())) {
            syncCanvasPositions();
        }
        return prevGetConnectionPos ? prevGetConnectionPos.apply(this, arguments) : out;
    };

    if (isLiveGraphNode(node)) {
        _ioRegistry.set(node, { getRoot, getCollapsed: () => Boolean(getCollapsed()) });
    }
    _ensureSharedIoObserver();

    return {
        applyCollapse,
        updateButton,
        syncCollapsedDom,
        refreshCanvasIfCollapsed: () => {
            if (!isVueNodesMode() && Boolean(getCollapsed())) {
                syncCanvasPositions();
            }
        },
        cleanup: () => {
            clearFollowupTimers();
            lastCollapsedCard = null;
            _ioRegistry.delete(node);
        },
    };
}

// =========================================================================
// Horizontal Drag-to-Scrub Helper
// =========================================================================

function attachHorizontalDragNumber(inputEl, { min, max, step, decimals = 0, pxPerStep = 7, onDragChange, onDragEnd }) {
    let dragging = false;
    let moved = false;
    let startX = 0;
    let startVal = 0;

    inputEl.addEventListener("pointerdown", (e) => {
        if (e.button !== 0 || inputEl.disabled) return;
        e.stopPropagation();
        startX = e.clientX;
        startVal = Number(inputEl.value) || 0;
        dragging = true;
        moved = false;
        inputEl.setPointerCapture?.(e.pointerId);
    });

    inputEl.addEventListener("pointermove", (e) => {
        if (!dragging) return;
        const dx = e.clientX - startX;
        if (!moved && Math.abs(dx) < 4) return;
        moved = true;
        e.preventDefault();
        e.stopPropagation();
        const baseStep = typeof step === "function" ? step() : step;
        const mult = e.shiftKey ? 5 : 1;
        const steps = Math.trunc(dx / pxPerStep);
        let next = clampNum(startVal + steps * baseStep * mult, min, max, startVal);
        next = decimals > 0 ? Number(next.toFixed(decimals)) : Math.round(next);
        inputEl.value = decimals > 0 ? next.toFixed(decimals) : String(next);
        onDragChange?.(next);
    });

    const finish = (e) => {
        if (!dragging) return;
        dragging = false;
        try {
            inputEl.releasePointerCapture?.(e.pointerId);
        } catch (_) {}
        if (moved) {
            inputEl.blur();
            onDragEnd?.();
        }
    };

    inputEl.addEventListener("pointerup", finish);
    inputEl.addEventListener("pointercancel", finish);
}

// =========================================================================
// Vertical Resize Guide Handle Helper
// =========================================================================

function attachVerticalResizeHandle(handleEl, { onDelta, onEnd }) {
    let active = false;
    let lastY = 0;

    handleEl.addEventListener("pointerdown", (e) => {
        if (e.button !== 0) return;
        e.preventDefault();
        e.stopPropagation();
        active = true;
        lastY = e.clientY;
        handleEl.classList.add("active");
        handleEl.setPointerCapture?.(e.pointerId);
    });

    handleEl.addEventListener("pointermove", (e) => {
        if (!active) return;
        e.preventDefault();
        e.stopPropagation();
        const scale = app.canvas?.ds?.scale || 1;
        const dy = (e.clientY - lastY) / Math.max(0.25, scale);
        lastY = e.clientY;
        if (Math.abs(dy) >= 0.5) {
            onDelta?.(dy);
        }
    });

    const finish = (e) => {
        if (!active) return;
        active = false;
        handleEl.classList.remove("active");
        try {
            handleEl.releasePointerCapture?.(e.pointerId);
        } catch (_) {}
        onEnd?.();
    };

    handleEl.addEventListener("pointerup", finish);
    handleEl.addEventListener("pointercancel", finish);
}

// =========================================================================
// Widget & State Utilities
// =========================================================================

function getWidget(node, name) {
    return node.widgets?.find((w) => w.name === name) || null;
}

function hideRawWidget(node, name) {
    const w = getWidget(node, name);
    if (!w) return null;
    w.hidden = true;
    w.options = w.options || {};
    w.options.hidden = true;
    w.computeSize = () => [0, -4];
    w.computeLayoutSize = () => ({ minHeight: 0, maxHeight: 0, minWidth: 0, maxWidth: 0 });
    if (!isVueNodesMode()) {
        w.type = "converted-widget";
        w.draw = () => {};
    }
    if (w.element) w.element.style.display = "none";
    return w;
}

const PREVIEW_AUDIO_STORAGE_KEY = "h3cc_preview_audio_prefs_v1";

function normalizePreviewFpsMode(v) {
    return String(v || "").toLowerCase() === "12fps" ? "12fps" : "fast";
}

function loadPreviewAudioPrefs() {
    const fallback = { muted: true, volume: 1.0, fpsMode: "fast" };
    try {
        if (typeof window === "undefined" || !window.localStorage) return fallback;
        const raw = window.localStorage.getItem(PREVIEW_AUDIO_STORAGE_KEY);
        if (!raw) return fallback;
        const obj = JSON.parse(raw);
        if (!obj || typeof obj !== "object") return fallback;
        const muted = typeof obj.muted === "boolean" ? obj.muted : true;
        const volRaw = Number(obj.volume);
        const volume = Number.isFinite(volRaw) ? Math.round(clampNum(volRaw, 0, 1, 1.0) * 100) / 100 : 1.0;
        const fpsMode = normalizePreviewFpsMode(obj.fpsMode);
        return { muted, volume, fpsMode };
    } catch (_) {
        return fallback;
    }
}

function savePreviewAudioPrefs(muted, volume, fpsMode = undefined) {
    try {
        if (typeof window === "undefined" || !window.localStorage) return;
        const prev = loadPreviewAudioPrefs();
        const vol = Math.round(clampNum(Number(volume), 0, 1, prev.volume) * 100) / 100;
        const nextFps = fpsMode !== undefined ? normalizePreviewFpsMode(fpsMode) : prev.fpsMode;
        window.localStorage.setItem(
            PREVIEW_AUDIO_STORAGE_KEY,
            JSON.stringify({ muted: Boolean(muted), volume: vol, fpsMode: nextFps })
        );
    } catch (_) {}
}

function parseState(raw, fallbackProp) {
    const savedAudio = loadPreviewAudioPrefs();
    const base = {
        global: "",
        windows: [""],
        globalPromptH: DEFAULT_CARD_TA_H,
        windowHeights: [],
        slotsCollapsed: false,
        timelineH: DEFAULT_TL_H,
        resolved: { duration: null, width: null, height: null, ctxLen: null, overlap: null },
        seedMode: "randomize",
        samplerCompact: false,
        resumeEnabled: false,
        resumeFrom: "auto",
        previewOpen: true,
        previewH: DEFAULT_PREV_H,
        previewMuted: savedAudio.muted,
        previewVolume: savedAudio.volume,
        previewFpsMode: savedAudio.fpsMode,
        layout: "side",
        layoutExplicit: false,
        leftColPct: DEFAULT_LEFT_PCT,
        size: null,
    };
    for (const c of [raw, fallbackProp]) {
        if (!c) continue;
        try {
            const obj = typeof c === "string" ? JSON.parse(c) : c;
            if (obj && typeof obj === "object") {
                base.global = typeof obj.global === "string" ? obj.global : "";
                if (Array.isArray(obj.windows)) {
                    base.windows = obj.windows.map((x) => (typeof x === "string" ? x : ""));
                }
                if (typeof obj.globalPromptH === "number") {
                    base.globalPromptH = Math.round(clampNum(obj.globalPromptH, MIN_CARD_TA_H, MAX_CARD_TA_H, DEFAULT_CARD_TA_H));
                }
                if (Array.isArray(obj.windowHeights)) {
                    base.windowHeights = obj.windowHeights.map((h) =>
                        Math.round(clampNum(h, MIN_CARD_TA_H, MAX_CARD_TA_H, DEFAULT_CARD_TA_H))
                    );
                }
                base.slotsCollapsed = Boolean(obj.slotsCollapsed);
                if (typeof obj.timelineH === "number") {
                    base.timelineH = clampNum(obj.timelineH, MIN_TL_H, MAX_TL_H, DEFAULT_TL_H);
                }
                if (obj.resolved && typeof obj.resolved === "object") {
                    const r = obj.resolved;
                    base.resolved = {
                        duration: typeof r.duration === "number" && Number.isFinite(r.duration) ? r.duration : null,
                        width: typeof r.width === "number" && Number.isFinite(r.width) ? r.width : null,
                        height: typeof r.height === "number" && Number.isFinite(r.height) ? r.height : null,
                        ctxLen: typeof r.ctxLen === "number" && Number.isFinite(r.ctxLen) ? r.ctxLen : null,
                        overlap: typeof r.overlap === "number" && Number.isFinite(r.overlap) ? r.overlap : null,
                    };
                }
                if (obj.seedMode === "fixed" || obj.seedMode === "randomize") {
                    base.seedMode = obj.seedMode;
                }
                base.samplerCompact = Boolean(obj.samplerCompact);
                base.resumeEnabled = Boolean(obj.resumeEnabled);
                if (typeof obj.resumeFrom === "string" && obj.resumeFrom.trim()) {
                    base.resumeFrom = obj.resumeFrom.trim();
                }
                if (typeof obj.previewOpen === "boolean") {
                    base.previewOpen = obj.previewOpen;
                }
                if (typeof obj.previewH === "number") {
                    base.previewH = Math.round(clampNum(obj.previewH, MIN_PREV_H, MAX_PREV_H, DEFAULT_PREV_H));
                }
                if (typeof obj.previewMuted === "boolean") {
                    base.previewMuted = obj.previewMuted;
                }
                if (typeof obj.previewVolume === "number" && Number.isFinite(obj.previewVolume)) {
                    base.previewVolume = Math.round(clampNum(obj.previewVolume, 0, 1, savedAudio.volume) * 100) / 100;
                }
                if (typeof obj.previewFpsMode === "string") {
                    base.previewFpsMode = normalizePreviewFpsMode(obj.previewFpsMode);
                }
                if (obj.layout === "side" || obj.layout === "stack") {
                    base.layout = obj.layout;
                    base.layoutExplicit = true;
                }
                if (typeof obj.leftColPct === "number") {
                    base.leftColPct = Math.round(clampNum(obj.leftColPct, MIN_LEFT_PCT, MAX_LEFT_PCT, DEFAULT_LEFT_PCT) * 10) / 10;
                }
                if (isSizePair(obj.size)) {
                    base.size = [Number(obj.size[0]) || DEFAULT_SIDE_W, Number(obj.size[1]) || DEFAULT_SIDE_H];
                }
                // Merge preview audio prefs from fallbackProp (node.properties) if omitted in prompts_state
                if (c === raw && fallbackProp) {
                    try {
                        const fp = typeof fallbackProp === "string" ? JSON.parse(fallbackProp) : fallbackProp;
                        if (fp && typeof fp === "object") {
                            if (typeof obj.previewMuted !== "boolean" && typeof fp.previewMuted === "boolean") {
                                base.previewMuted = fp.previewMuted;
                            }
                            if (
                                (typeof obj.previewVolume !== "number" || !Number.isFinite(obj.previewVolume)) &&
                                typeof fp.previewVolume === "number" &&
                                Number.isFinite(fp.previewVolume)
                            ) {
                                base.previewVolume = Math.round(clampNum(fp.previewVolume, 0, 1, savedAudio.volume) * 100) / 100;
                            }
                            if (typeof obj.previewFpsMode !== "string" && typeof fp.previewFpsMode === "string") {
                                base.previewFpsMode = normalizePreviewFpsMode(fp.previewFpsMode);
                            }
                        }
                    } catch (_) {}
                }
                return base;
            }
        } catch (_) {}
    }
    return base;
}

// =========================================================================
// Styles
// =========================================================================

function injectStylesOnce() {
    if (document.getElementById("h3cc-styles")) return;
    const style = document.createElement("style");
    style.id = "h3cc-styles";
    style.textContent = `
        /* =====================================================================
           Nodes 2.0 (Frontend 1.61+) ONLY:
           Scoped strictly under .lg-node-widgets / .lg-node-widget so Nodes 1.0
           fixed-pixel .dom-widget positioning is NEVER affected.
           Fixes fixed 210px height + self-center upward overflow & bottom gap.
           ===================================================================== */
        .lg-node-widgets:has(.h3cc-root) {
            flex: 1 1 0% !important;
            min-height: 0 !important;
            width: 100% !important;
            gap: 0 !important;
            row-gap: 0 !important;
            padding: 0 !important;
            margin: 0 !important;
            display: flex !important;
            flex-direction: column !important;
        }
        .lg-node-widget:has(.h3cc-root) {
            flex: 1 1 0% !important;
            align-self: stretch !important;
            align-items: stretch !important;
            justify-content: flex-start !important;
            height: auto !important;
            min-height: 0 !important;
            width: 100% !important;
            max-width: 100% !important;
            margin-top: 0 !important;
            margin-bottom: 0 !important;
            padding-top: 0 !important;
            display: flex !important;
            flex-direction: column !important;
        }
        .lg-node-widget:has(.h3cc-root) > *,
        .lg-node-widget:has(.h3cc-root) .dom-widget:has(.h3cc-root),
        .lg-node-widget:has(.h3cc-root) div:has(> .h3cc-root) {
            flex: 1 1 0% !important;
            align-self: stretch !important;
            align-items: stretch !important;
            justify-content: flex-start !important;
            width: 100% !important;
            max-width: 100% !important;
            height: 100% !important;
            min-height: 0 !important;
            display: flex !important;
            flex-direction: column !important;
        }
        .lg-node-widgets:has(.h3cc-root) > *:not(:has(.h3cc-root)) {
            display: none !important;
        }
        /* Suppress ComfyUI Nodes 2.0 native bottom preview image container */
        .lg-node-widgets:has(.h3cc-root) ~ *:not(.lg-node-resize-handle):not([class*="resize"]),
        [data-node-id]:has(.h3cc-root) .node-preview,
        [data-node-id]:has(.h3cc-root) .image-preview,
        [data-node-id]:has(.h3cc-root) .lg-node-preview,
        [data-node-id]:has(.h3cc-root) [class*="image-preview"],
        [data-node-id]:has(.h3cc-root) [class*="node-preview"] {
            display: none !important;
        }
        /* Collapsed I/O slots in Nodes 2.0: 0px residual space WITHOUT display:none (preserves wire links on tab switch) */
        .h3cc-io-collapsed-slot {
            max-height: 0px !important;
            min-height: 0px !important;
            height: 0px !important;
            flex: 0 0 0px !important;
            overflow: hidden !important;
            padding-top: 0px !important;
            padding-bottom: 0px !important;
            margin-top: 0px !important;
            margin-bottom: 0px !important;
            border-top-width: 0px !important;
            border-bottom-width: 0px !important;
            gap: 0px !important;
            row-gap: 0px !important;
            opacity: 0 !important;
            pointer-events: none !important;
        }
        .h3cc-io-collapsed-body {
            row-gap: 0px !important;
            gap: 0px !important;
            padding-top: 0px !important;
        }

        .h3cc-root {
            box-sizing: border-box;
            width: 100%;
            height: 100%;
            min-width: 0;
            min-height: 0;
            flex: 1 1 auto;
            display: flex;
            flex-direction: column;
            gap: 5px;
            padding: 7px;
            background: #161a22;
            border: 1px solid #2b3344;
            border-radius: 8px;
            color: #dce4f2;
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
            font-size: 11px;
            overflow: hidden;
            user-select: none;
        }
        .h3cc-topbar {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 6px;
            padding: 4px 6px;
            background: #1d2330;
            border: 1px solid #2c3547;
            border-radius: 6px;
            flex-shrink: 0;
        }
        .h3cc-topbar-left {
            display: flex;
            align-items: center;
            gap: 6px;
            min-width: 0;
            overflow: hidden;
        }
        .h3cc-topbar-right {
            display: flex;
            align-items: center;
            gap: 5px;
            flex-shrink: 0;
        }
        .h3cc-layout-btn {
            display: inline-flex;
            align-items: center;
            gap: 3px;
            padding: 2px 7px;
            border-radius: 4px;
            border: 1px solid #3c4a64;
            background: #243247;
            color: #d6e4f7;
            font-size: 10px;
            font-weight: 600;
            cursor: pointer;
            white-space: nowrap;
            flex-shrink: 0;
        }
        .h3cc-layout-btn:hover { background: #2e405b; color: #fff; }
        .h3cc-layout-btn.is-side {
            background: #1a2636;
            border-color: #38bdf8;
            color: #7dd3fc;
        }
        /* Main body: Side (2-column) or Stack (1-column) */
        .h3cc-main {
            display: flex;
            flex: 1 1 auto;
            min-width: 0;
            min-height: 0;
            overflow: hidden;
        }
        .h3cc-main.is-side {
            flex-direction: row;
            align-items: stretch;
            gap: 0;
        }
        .h3cc-main.is-stack {
            flex-direction: column;
            gap: 5px;
        }
        .h3cc-col-left {
            display: flex;
            flex-direction: column;
            gap: 5px;
            min-width: 0;
            min-height: 0;
        }
        .h3cc-main.is-side .h3cc-col-left {
            flex: 0 0 52%;
            overflow-y: auto;
            overflow-x: hidden;
            padding-right: 2px;
        }
        .h3cc-main.is-stack .h3cc-col-left {
            flex: 0 0 auto;
            width: 100% !important;
            flex-basis: auto !important;
            overflow: visible;
            padding-right: 0;
        }
        .h3cc-col-splitter {
            display: none;
            width: 9px;
            flex: 0 0 9px;
            cursor: ew-resize;
            align-items: center;
            justify-content: center;
            border-radius: 4px;
            background: transparent;
            transition: background 0.12s;
            user-select: none;
        }
        .h3cc-main.is-side .h3cc-col-splitter {
            display: flex;
        }
        .h3cc-col-splitter:hover,
        .h3cc-col-splitter.active {
            background: rgba(56, 189, 248, 0.14);
        }
        .h3cc-col-grip {
            width: 3px;
            height: 36px;
            border-radius: 999px;
            background: #465773;
            pointer-events: none;
            transition: background 0.12s, height 0.12s;
        }
        .h3cc-col-splitter:hover .h3cc-col-grip,
        .h3cc-col-splitter.active .h3cc-col-grip {
            background: #7dd3fc;
            height: 52px;
        }
        .h3cc-col-right {
            display: flex;
            flex-direction: column;
            gap: 5px;
            min-width: 0;
            min-height: 0;
            overflow: hidden;
        }
        .h3cc-main.is-side .h3cc-col-right {
            flex: 1 1 0%;
        }
        .h3cc-main.is-stack .h3cc-col-right {
            flex: 1 1 auto;
        }
        .h3cc-io-btn {
            display: inline-flex;
            align-items: center;
            gap: 3px;
            padding: 2px 7px;
            border-radius: 4px;
            border: 1px solid #3c4a64;
            background: #243247;
            color: #d6e4f7;
            font-size: 10px;
            font-weight: 600;
            cursor: pointer;
            white-space: nowrap;
            flex-shrink: 0;
        }
        .h3cc-io-btn:hover { background: #2e405b; color: #fff; }
        .h3cc-io-btn.collapsed {
            background: #1a2636;
            border-color: #38bdf8;
            color: #7dd3fc;
        }
        .h3cc-stats {
            font-size: 10.5px;
            color: #9fb0c9;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }
        .h3cc-badge {
            display: inline-flex;
            align-items: center;
            padding: 2px 8px;
            border-radius: 999px;
            font-weight: 600;
            font-size: 10.5px;
            background: rgba(56, 189, 248, 0.16);
            color: #7dd3fc;
            border: 1px solid rgba(56, 189, 248, 0.35);
            white-space: nowrap;
            flex-shrink: 0;
        }
        .h3cc-statusbar {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 8px;
            padding: 3px 7px;
            background: #141923;
            border: 1px solid #263042;
            border-radius: 6px;
            flex-shrink: 0;
        }
        .h3cc-status-left {
            display: flex;
            align-items: center;
            gap: 6px;
            min-width: 0;
            overflow: hidden;
        }
        .h3cc-status-dot {
            width: 7px;
            height: 7px;
            border-radius: 50%;
            background: #64748b;
            flex-shrink: 0;
            transition: background 0.15s, box-shadow 0.15s;
        }
        .h3cc-status-dot.running {
            background: #38bdf8;
            box-shadow: 0 0 6px rgba(56, 189, 248, 0.75);
        }
        .h3cc-status-dot.sampling {
            background: #a78bfa;
            box-shadow: 0 0 6px rgba(167, 139, 250, 0.75);
        }
        .h3cc-status-dot.done {
            background: #34d399;
            box-shadow: 0 0 5px rgba(52, 211, 153, 0.6);
        }
        .h3cc-status-dot.error {
            background: #f87171;
            box-shadow: 0 0 5px rgba(248, 113, 113, 0.6);
        }
        .h3cc-status-dot.interrupted {
            background: #f59e0b;
            box-shadow: 0 0 5px rgba(245, 158, 11, 0.6);
        }
        .h3cc-status-text {
            font-size: 10.5px;
            font-weight: 600;
            color: #94a3b8;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }
        .h3cc-status-right {
            display: flex;
            align-items: center;
            gap: 6px;
            flex-shrink: 0;
        }
        .h3cc-prog-track {
            width: 88px;
            height: 6px;
            border-radius: 999px;
            background: #0d1118;
            border: 1px solid #263042;
            overflow: hidden;
        }
        .h3cc-prog-fill {
            width: 0%;
            height: 100%;
            border-radius: 999px;
            background: linear-gradient(90deg, #38bdf8, #818cf8);
            transition: width 0.12s ease;
        }
        .h3cc-prog-fill.done {
            background: linear-gradient(90deg, #10b981, #34d399);
        }
        .h3cc-prog-fill.error {
            background: #ef4444;
        }
        .h3cc-prog-fill.interrupted {
            background: #f59e0b;
        }
        .h3cc-prog-pct {
            min-width: 28px;
            text-align: right;
            font-size: 10px;
            font-variant-numeric: tabular-nums;
            color: #94a3b8;
        }
        .h3cc-params {
            display: flex;
            flex-direction: column;
            gap: 5px;
            padding: 6px;
            background: #1a202c;
            border: 1px solid #293244;
            border-radius: 6px;
            flex-shrink: 0;
        }
        .h3cc-param-row {
            display: grid;
            gap: 5px;
            align-items: center;
        }
        .h3cc-param-row.row1 { grid-template-columns: 1.05fr 1fr 1fr 1fr 1fr; }
        .h3cc-param-row.row2 { grid-template-columns: 0.92fr 1.08fr 1.02fr 1.02fr 0.62fr; }
        /* Bridge-style Sampler & Upscale panel */
        .h3cc-bridge-card {
            background: #141922;
            border: 1px solid #263145;
            border-radius: 7px;
            padding: 6px 8px;
            display: flex;
            flex-direction: column;
            gap: 6px;
            flex-shrink: 0;
        }
        .h3cc-bridge-head {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 8px;
        }
        .h3cc-bridge-title {
            font-size: 10.5px;
            font-weight: 700;
            letter-spacing: 0.06em;
            color: #7dd3fc;
            text-transform: uppercase;
            white-space: nowrap;
        }
        .h3cc-bridge-summary {
            flex: 1 1 auto;
            min-width: 0;
            font-size: 10px;
            color: #94a3b8;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
            display: none;
        }
        .h3cc-bridge-card.is-compact .h3cc-bridge-summary { display: block; }
        .h3cc-bridge-card.is-compact .h3cc-bridge-body { display: none; }
        .h3cc-bridge-compact-btn {
            background: #1c2433;
            color: #cbd5e1;
            border: 1px solid #334155;
            border-radius: 5px;
            padding: 2px 9px;
            font-size: 10px;
            font-weight: 600;
            cursor: pointer;
            white-space: nowrap;
            flex-shrink: 0;
        }
        .h3cc-bridge-compact-btn:hover { background: #263349; color: #ffffff; border-color: #475569; }
        .h3cc-bridge-body {
            display: grid;
            grid-template-columns: 1fr 1fr;
            column-gap: 12px;
            row-gap: 5px;
        }
        .h3cc-b-row {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 8px;
            min-width: 0;
            min-height: 24px;
            transition: opacity 0.12s;
        }
        .h3cc-b-row.dimmed { opacity: 0.42; }
        .h3cc-b-row.disabled { opacity: 0.36; pointer-events: none; }
        .h3cc-b-lbl {
            font-size: 10.5px;
            color: #94a3b8;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
            min-width: 0;
            flex: 1 1 auto;
        }
        .h3cc-b-num-box {
            display: flex;
            align-items: stretch;
            width: 112px;
            max-width: 58%;
            min-width: 68px;
            height: 23px;
            background: #0d1118;
            border: 1px solid #253042;
            border-radius: 5px;
            overflow: hidden;
            box-sizing: border-box;
            flex-shrink: 1;
        }
        .h3cc-b-num-box:focus-within { border-color: #38bdf8; }
        .h3cc-b-num {
            box-sizing: border-box;
            flex: 1 1 auto;
            min-width: 0;
            width: 100%;
            height: 100%;
            background: transparent;
            color: #f1f5f9;
            border: none;
            padding: 0 6px;
            font-family: inherit;
            font-size: 11px;
            font-weight: 500;
            text-align: right;
            font-variant-numeric: tabular-nums;
            outline: none;
            cursor: ew-resize;
        }
        .h3cc-b-num:focus { cursor: text; }
        .h3cc-b-spin-col {
            display: flex;
            flex-direction: column;
            width: 15px;
            flex-shrink: 0;
            border-left: 1px solid #222d40;
            background: #141c29;
        }
        .h3cc-b-spin-btn {
            flex: 1 1 50%;
            display: flex;
            align-items: center;
            justify-content: center;
            padding: 0;
            margin: 0;
            border: none;
            background: transparent;
            color: #8ea3c2;
            font-size: 7px;
            line-height: 1;
            cursor: pointer;
            user-select: none;
        }
        .h3cc-b-spin-btn + .h3cc-b-spin-btn { border-top: 1px solid #222d40; }
        .h3cc-b-spin-btn:hover { background: #233046; color: #e2f1ff; }
        .h3cc-b-spin-btn:active { background: #38bdf8; color: #0b1120; }
        .h3cc-b-sel {
            box-sizing: border-box;
            width: 122px;
            max-width: 60%;
            min-width: 72px;
            height: 23px;
            background: #0d1118;
            color: #f1f5f9;
            border: 1px solid #253042;
            border-radius: 5px;
            padding: 0 6px;
            font-family: inherit;
            font-size: 11px;
            outline: none;
        }
        .h3cc-b-sel:focus { border-color: #38bdf8; }
        .h3cc-b-chk {
            width: 15px;
            height: 15px;
            margin: 0;
            accent-color: #3b82f6;
            cursor: pointer;
            flex-shrink: 0;
        }
        .h3cc-b-seed-wrap {
            display: flex;
            align-items: center;
            gap: 4px;
            justify-content: flex-end;
            min-width: 0;
        }
        .h3cc-b-seed-inp {
            box-sizing: border-box;
            width: 94px;
            height: 23px;
            background: #0d1118;
            color: #f1f5f9;
            border: 1px solid #253042;
            border-radius: 5px;
            padding: 0 7px;
            font-family: inherit;
            font-size: 11px;
            font-weight: 500;
            text-align: right;
            font-variant-numeric: tabular-nums;
            outline: none;
        }
        .h3cc-b-seed-inp:focus { border-color: #38bdf8; }
        .h3cc-b-seed-btn {
            box-sizing: border-box;
            width: 24px;
            height: 23px;
            display: inline-flex;
            align-items: center;
            justify-content: center;
            padding: 0;
            background: #141c29;
            color: #64748b;
            border: 1px solid #2a364a;
            border-radius: 5px;
            cursor: pointer;
            flex-shrink: 0;
        }
        .h3cc-b-seed-btn:hover { background: #1e2a3d; color: #cbd5e1; }
        .h3cc-b-seed-btn.rand {
            background: #162436;
            border-color: #38bdf8;
            color: #7dd3fc;
        }
        .h3cc-b-div {
            grid-column: 1 / -1;
            height: 1px;
            background: #1f293b;
            margin: 1px 0;
        }
        .h3cc-b-resume-bar {
            grid-column: 1 / -1;
            display: none;
            align-items: center;
            justify-content: space-between;
            gap: 8px;
            padding: 3px 7px;
            background: rgba(56, 189, 248, 0.08);
            border: 1px solid rgba(56, 189, 248, 0.30);
            border-radius: 5px;
            min-height: 22px;
        }
        .h3cc-b-resume-bar.visible { display: flex; }
        .h3cc-b-resume-info {
            font-size: 10px;
            font-weight: 600;
            color: #7dd3fc;
            font-variant-numeric: tabular-nums;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
            min-width: 0;
        }
        .h3cc-b-resume-clear {
            background: rgba(244, 63, 94, 0.16);
            color: #fda4af;
            border: 1px solid rgba(244, 63, 94, 0.42);
            border-radius: 4px;
            padding: 1px 7px;
            font-size: 9.5px;
            font-weight: 600;
            cursor: pointer;
            white-space: nowrap;
            flex-shrink: 0;
        }
        .h3cc-b-resume-clear:hover {
            background: rgba(244, 63, 94, 0.30);
            color: #ffffff;
            border-color: #fb7185;
        }
        .h3cc-b-resume-actions {
            display: flex;
            align-items: center;
            gap: 4px;
            flex-shrink: 0;
        }
        .h3cc-b-resume-preview {
            background: rgba(56, 189, 248, 0.16);
            color: #7dd3fc;
            border: 1px solid rgba(56, 189, 248, 0.45);
            border-radius: 4px;
            padding: 1px 7px;
            font-size: 9.5px;
            font-weight: 600;
            cursor: pointer;
            white-space: nowrap;
            flex-shrink: 0;
        }
        .h3cc-b-resume-preview:hover {
            background: rgba(56, 189, 248, 0.30);
            color: #ffffff;
            border-color: #38bdf8;
        }
        .h3cc-b-resume-preview:disabled {
            opacity: 0.55;
            cursor: wait;
        }

        /* Unified Inline Preview Card (Live Sampling + Resume Video/Audio) */
        .h3cc-prev-card {
            background: #141922;
            border: 1px solid #263145;
            border-radius: 7px;
            padding: 5px 8px 4px 8px;
            display: flex;
            flex-direction: column;
            gap: 4px;
            flex-shrink: 0;
        }
        .h3cc-prev-card.is-collapsed .h3cc-prev-winbar,
        .h3cc-prev-card.is-collapsed .h3cc-prev-stage,
        .h3cc-prev-card.is-collapsed .h3cc-prev-controls,
        .h3cc-prev-card.is-collapsed .h3cc-prev-resize-handle {
            display: none !important;
        }
        .h3cc-prev-winbar {
            display: none;
            align-items: center;
            flex-wrap: wrap;
            gap: 4px;
            padding: 2px 0;
        }
        .h3cc-prev-winbar.visible { display: flex; }
        .h3cc-prev-wbtn {
            background: #1c2433;
            color: #9fb2cc;
            border: 1px solid #334155;
            border-radius: 4px;
            padding: 1px 7px;
            font-size: 9.5px;
            font-weight: 600;
            font-variant-numeric: tabular-nums;
            cursor: pointer;
            white-space: nowrap;
        }
        .h3cc-prev-wbtn:hover { background: #263349; color: #ffffff; border-color: #475569; }
        .h3cc-prev-wbtn.active {
            background: rgba(56, 189, 248, 0.22);
            color: #e0f2fe;
            border-color: #38bdf8;
        }
        .h3cc-prev-wbtn:disabled { opacity: 0.55; cursor: wait; }
        .h3cc-prev-head {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 6px;
        }
        .h3cc-prev-head-left {
            display: flex;
            align-items: center;
            gap: 6px;
            min-width: 0;
            overflow: hidden;
        }
        .h3cc-prev-title {
            font-size: 10.5px;
            font-weight: 700;
            letter-spacing: 0.06em;
            color: #7dd3fc;
            text-transform: uppercase;
            white-space: nowrap;
        }
        .h3cc-prev-badge {
            padding: 1px 6px;
            border-radius: 999px;
            font-size: 9.5px;
            font-weight: 600;
            font-variant-numeric: tabular-nums;
            background: rgba(148, 163, 184, 0.12);
            color: #94a3b8;
            border: 1px solid rgba(148, 163, 184, 0.28);
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
            max-width: 240px;
        }
        .h3cc-prev-badge.live {
            background: rgba(167, 139, 250, 0.16);
            color: #c4b5fd;
            border-color: rgba(167, 139, 250, 0.42);
        }
        .h3cc-prev-badge.resume {
            background: rgba(52, 211, 153, 0.14);
            color: #6ee7b7;
            border-color: rgba(52, 211, 153, 0.38);
        }
        .h3cc-prev-badge.resume-noaudio {
            background: rgba(56, 189, 248, 0.14);
            color: #7dd3fc;
            border-color: rgba(56, 189, 248, 0.38);
        }
        .h3cc-prev-head-right {
            display: flex;
            align-items: center;
            gap: 4px;
            flex-shrink: 0;
        }
        .h3cc-prev-load-btn {
            display: none;
            background: rgba(56, 189, 248, 0.16);
            color: #7dd3fc;
            border: 1px solid rgba(56, 189, 248, 0.45);
            border-radius: 5px;
            padding: 2px 7px;
            font-size: 9.5px;
            font-weight: 600;
            cursor: pointer;
            white-space: nowrap;
        }
        .h3cc-prev-load-btn.visible { display: inline-flex; align-items: center; }
        .h3cc-prev-load-btn:hover { background: rgba(56, 189, 248, 0.30); color: #ffffff; border-color: #38bdf8; }
        .h3cc-prev-load-btn:disabled { opacity: 0.55; cursor: wait; }
        .h3cc-prev-fps-btn {
            background: #1c2433;
            color: #94a3b8;
            border: 1px solid #334155;
            border-radius: 5px;
            padding: 2px 7px;
            font-size: 9.5px;
            font-weight: 600;
            font-variant-numeric: tabular-nums;
            cursor: pointer;
            white-space: nowrap;
            flex-shrink: 0;
        }
        .h3cc-prev-fps-btn:hover { background: #263349; color: #ffffff; border-color: #475569; }
        .h3cc-prev-fps-btn.is-12fps {
            background: #1a2636;
            border-color: #38bdf8;
            color: #7dd3fc;
            font-weight: 700;
        }
        .h3cc-prev-stage {
            position: relative;
            width: 100%;
            height: ${DEFAULT_PREV_H}px;
            background: #0a0d12;
            border: 1px solid #253042;
            border-radius: 5px;
            overflow: hidden;
            contain: strict;
            display: flex;
            align-items: center;
            justify-content: center;
        }
        .h3cc-prev-img {
            position: absolute;
            inset: 0;
            width: 100%;
            height: 100%;
            object-fit: contain;
            display: none;
            pointer-events: none;
            background: #000;
        }
        .h3cc-prev-img.visible { display: block; }
        .h3cc-prev-video {
            position: absolute;
            inset: 0;
            width: 100%;
            height: 100%;
            object-fit: contain;
            display: none;
            background: #000;
            outline: none;
            cursor: pointer;
        }
        .h3cc-prev-video.visible { display: block; }
        .h3cc-prev-empty {
            display: flex;
            flex-direction: column;
            align-items: center;
            justify-content: center;
            gap: 6px;
            padding: 8px;
            text-align: center;
            color: #64748b;
            font-size: 10.5px;
            z-index: 1;
        }
        .h3cc-prev-empty.hidden { display: none; }
        .h3cc-prev-empty-cta {
            display: none;
            background: #4cc9f0;
            color: #0b0e14;
            border: none;
            border-radius: 5px;
            padding: 4px 11px;
            font-size: 10.5px;
            font-weight: 700;
            cursor: pointer;
        }
        .h3cc-prev-empty-cta.visible { display: inline-flex; align-items: center; gap: 4px; }
        .h3cc-prev-empty-cta:hover { filter: brightness(1.1); }
        .h3cc-prev-empty-cta:disabled { opacity: 0.6; cursor: wait; }
        .h3cc-prev-controls {
            display: none;
            flex-direction: column;
            gap: 3px;
            padding-top: 2px;
        }
        .h3cc-prev-controls.visible { display: flex; }
        .h3cc-prev-seek-row {
            display: flex;
            align-items: center;
            width: 100%;
            height: 12px;
        }
        .h3cc-prev-seek {
            width: 100%;
            height: 12px;
            margin: 0;
            cursor: pointer;
            accent-color: #38bdf8;
        }
        .h3cc-prev-btn-row {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 6px;
            min-width: 0;
        }
        .h3cc-prev-steps {
            display: flex;
            align-items: center;
            gap: 4px;
            min-width: 0;
            flex-shrink: 0;
        }
        .h3cc-prev-right {
            display: flex;
            align-items: center;
            gap: 5px;
            min-width: 0;
            overflow: hidden;
        }
        .h3cc-prev-sbtn {
            background: #243247;
            color: #d6e4f7;
            border: 1px solid #3c4a64;
            border-radius: 4px;
            padding: 1px 7px;
            font-size: 10px;
            font-weight: 600;
            cursor: pointer;
            line-height: 16px;
        }
        .h3cc-prev-sbtn:hover { background: #2e405b; color: #fff; }
        .h3cc-prev-sbtn.play {
            background: #4cc9f0;
            color: #0b0e14;
            border-color: #4cc9f0;
            font-weight: 700;
        }
        .h3cc-prev-vol {
            width: 54px;
            height: 14px;
            margin: 0 2px;
            cursor: pointer;
            accent-color: #38bdf8;
            flex-shrink: 0;
        }
        .h3cc-prev-time {
            font-size: 10px;
            color: #94a3b8;
            font-variant-numeric: tabular-nums;
            margin-left: 3px;
        }
        .h3cc-prev-hint {
            font-size: 9.5px;
            color: #798aa4;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }
        .h3cc-prev-resize-handle {
            height: 7px;
            margin-top: -1px;
            flex-shrink: 0;
            display: flex;
            align-items: center;
            justify-content: center;
            cursor: ns-resize;
            border-radius: 4px;
            background: transparent;
            transition: background 0.12s;
        }
        .h3cc-prev-resize-handle:hover, .h3cc-prev-resize-handle.active { background: rgba(56, 189, 248, 0.14); }
        .h3cc-prev-resize-handle:hover .h3cc-resize-grip,
        .h3cc-prev-resize-handle.active .h3cc-resize-grip {
            background: #7dd3fc;
            width: 48px;
        }
        .h3cc-toggle-btn {
            box-sizing: border-box;
            width: 100%;
            height: 24px;
            background: #11151d;
            color: #94a3b8;
            border: 1px solid #2e384b;
            border-radius: 4px;
            padding: 0 5px;
            font-family: inherit;
            font-size: 10.5px;
            font-weight: 600;
            cursor: pointer;
            text-align: center;
        }
        .h3cc-toggle-btn.on {
            background: rgba(56, 189, 248, 0.16);
            border-color: rgba(56, 189, 248, 0.55);
            color: #7dd3fc;
        }
        .h3cc-tl-ov {
            position: absolute;
            top: 0;
            bottom: 0;
            pointer-events: none;
            background: repeating-linear-gradient(
                -45deg,
                rgba(251, 191, 36, 0.28),
                rgba(251, 191, 36, 0.28) 3px,
                rgba(251, 191, 36, 0.06) 3px,
                rgba(251, 191, 36, 0.06) 6px
            );
        }
        .h3cc-tl-label {
            position: relative;
            z-index: 1;
        }
        .h3cc-field {
            display: flex;
            flex-direction: column;
            gap: 2px;
            min-width: 0;
            transition: opacity 0.12s;
        }
        .h3cc-field.disabled { opacity: 0.36; pointer-events: none; }
        .h3cc-field label {
            font-size: 9.5px;
            font-weight: 600;
            color: #8899b4;
            letter-spacing: 0.02em;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 3px;
        }
        .h3cc-ext-dot {
            display: none;
            font-size: 8.5px;
            padding: 0 4px;
            border-radius: 3px;
            background: rgba(34, 197, 94, 0.2);
            color: #86efac;
            border: 1px solid rgba(34, 197, 94, 0.4);
        }
        .h3cc-field.linked .h3cc-ext-dot { display: inline-block; }
        .h3cc-num-box {
            display: flex;
            align-items: stretch;
            width: 100%;
            height: 24px;
            background: #11151d;
            border: 1px solid #2e384b;
            border-radius: 4px;
            overflow: hidden;
            box-sizing: border-box;
        }
        .h3cc-num-box:focus-within {
            border-color: #38bdf8;
        }
        .h3cc-field.linked .h3cc-num-box {
            border-color: rgba(34, 197, 94, 0.55);
            background: #121d1b;
        }
        .h3cc-field.linked .h3cc-input {
            background: transparent;
            color: #bbf7d0;
        }
        .h3cc-input {
            box-sizing: border-box;
            flex: 1 1 auto;
            min-width: 0;
            width: 100%;
            height: 100%;
            background: transparent;
            color: #e6edf7;
            border: none;
            padding: 0 3px;
            font-family: inherit;
            font-size: 11px;
            outline: none;
            cursor: ew-resize;
            text-align: center;
            font-variant-numeric: tabular-nums;
        }
        .h3cc-input:focus { cursor: text; }
        .h3cc-spin-col {
            display: flex;
            flex-direction: column;
            width: 16px;
            flex-shrink: 0;
            border-left: 1px solid #263042;
            background: #181f2c;
        }
        .h3cc-spin-btn {
            flex: 1 1 50%;
            display: flex;
            align-items: center;
            justify-content: center;
            padding: 0;
            margin: 0;
            border: none;
            background: transparent;
            color: #93a6c2;
            font-size: 7.5px;
            line-height: 1;
            cursor: pointer;
            user-select: none;
        }
        .h3cc-spin-btn + .h3cc-spin-btn {
            border-top: 1px solid #263042;
        }
        .h3cc-spin-btn:hover {
            background: #27344a;
            color: #e2f1ff;
        }
        .h3cc-spin-btn:active {
            background: #38bdf8;
            color: #0b1120;
        }
        .h3cc-select {
            box-sizing: border-box;
            width: 100%;
            height: 24px;
            background: #11151d;
            color: #e6edf7;
            border: 1px solid #2e384b;
            border-radius: 4px;
            padding: 0 5px;
            font-family: inherit;
            font-size: 11px;
            outline: none;
        }
        .h3cc-select:focus { border-color: #38bdf8; }
        .h3cc-timeline {
            background: #10141c;
            border: 1px solid #262e3d;
            border-radius: 6px;
            padding: 5px 5px 3px 5px;
            display: flex;
            flex-direction: column;
            gap: 2.5px;
            flex-shrink: 0;
            overflow-y: auto;
        }
        .h3cc-tl-row {
            position: relative;
            height: 11px;
            background: rgba(255, 255, 255, 0.03);
            border-radius: 3px;
            overflow: hidden;
            flex-shrink: 0;
        }
        .h3cc-tl-bar {
            position: absolute;
            top: 0;
            bottom: 0;
            border-radius: 3px;
            background: linear-gradient(90deg, rgba(56, 189, 248, 0.78), rgba(99, 102, 241, 0.78));
            border: 1px solid rgba(125, 211, 252, 0.55);
            cursor: pointer;
            font-size: 9px;
            line-height: 9px;
            color: #f8fafc;
            padding: 0 4px;
            box-sizing: border-box;
            overflow: hidden;
            white-space: nowrap;
            text-overflow: ellipsis;
        }
        .h3cc-tl-bar:hover { filter: brightness(1.2); }
        .h3cc-tl-bar.active-win {
            background: linear-gradient(90deg, rgba(250, 204, 21, 0.92), rgba(249, 115, 22, 0.92));
            border-color: #fef08a;
            color: #0b1120;
            font-weight: 700;
            box-shadow: 0 0 8px rgba(250, 204, 21, 0.45);
        }
        .h3cc-fitbar {
            display: none;
            align-items: center;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 4px;
            padding: 4px 6px;
            background: rgba(245, 158, 11, 0.09);
            border: 1px solid rgba(245, 158, 11, 0.32);
            border-radius: 6px;
            flex-shrink: 0;
        }
        .h3cc-fitbar.visible { display: flex; }
        .h3cc-fit-label {
            font-size: 10px;
            color: #fcd34d;
            font-weight: 600;
            white-space: nowrap;
        }
        .h3cc-fit-chips {
            display: flex;
            align-items: center;
            flex-wrap: wrap;
            gap: 4px;
        }
        .h3cc-fit-chip {
            background: #233044;
            color: #bae6fd;
            border: 1px solid rgba(56, 189, 248, 0.45);
            border-radius: 999px;
            padding: 1px 8px;
            font-size: 10px;
            font-weight: 600;
            cursor: pointer;
            white-space: nowrap;
        }
        .h3cc-fit-chip:hover {
            background: #2f4360;
            color: #ffffff;
            border-color: #7dd3fc;
        }

        /* Timeline Bottom Resize Handle */
        .h3cc-tl-resize-handle {
            height: 7px;
            margin-top: -2px;
            flex-shrink: 0;
            display: flex;
            align-items: center;
            justify-content: center;
            cursor: ns-resize;
            border-radius: 4px;
            background: transparent;
            transition: background 0.12s;
        }
        .h3cc-tl-resize-handle:hover, .h3cc-tl-resize-handle.active { background: rgba(56, 189, 248, 0.14); }

        /* Prompt Scroll Container */
        .h3cc-prompt-frame {
            display: flex;
            flex-direction: column;
            flex: 1 1 auto;
            min-height: 84px;
            border: 1px solid #293346;
            border-radius: 6px;
            background: #131720;
            overflow: hidden;
        }

        /* Per-Prompt Vertical Resize Guide Handle */
        .h3cc-card-resize-handle {
            height: 9px;
            margin: 1px -1px -2px -1px;
            flex-shrink: 0;
            display: flex;
            align-items: center;
            justify-content: center;
            cursor: ns-resize;
            border-radius: 3px;
            background: rgba(255, 255, 255, 0.02);
            transition: background 0.12s;
        }
        .h3cc-card-resize-handle:hover, .h3cc-card-resize-handle.active {
            background: rgba(56, 189, 248, 0.16);
        }
        .h3cc-resize-grip {
            width: 36px;
            height: 3px;
            border-radius: 999px;
            background: #465773;
            pointer-events: none;
            transition: background 0.12s, width 0.12s;
        }
        .h3cc-tl-resize-handle:hover .h3cc-resize-grip,
        .h3cc-tl-resize-handle.active .h3cc-resize-grip,
        .h3cc-card-resize-handle:hover .h3cc-resize-grip,
        .h3cc-card-resize-handle.active .h3cc-resize-grip {
            background: #7dd3fc;
            width: 48px;
        }
        .h3cc-scroll {
            flex: 1 1 auto;
            min-height: 0;
            overflow-y: auto;
            display: flex;
            flex-direction: column;
            gap: 6px;
            padding: 6px;
        }
        .h3cc-card {
            background: #1d222e;
            border: 1px solid #2e3748;
            border-radius: 6px;
            padding: 5px 6px;
            display: flex;
            flex-direction: column;
            gap: 4px;
            flex-shrink: 0;
        }
        .h3cc-card.global {
            border-color: #3a5b7c;
            background: #1a2433;
        }
        .h3cc-card.ext-linked {
            border-color: rgba(34, 197, 94, 0.55);
        }
        .h3cc-card-head {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 6px;
        }
        .h3cc-card-title {
            font-weight: 600;
            font-size: 11px;
            color: #e2e8f0;
            display: flex;
            align-items: center;
            gap: 5px;
            min-width: 0;
        }
        .h3cc-time-tag {
            font-weight: 400;
            font-size: 10px;
            color: #93c5fd;
            background: rgba(59, 130, 246, 0.14);
            padding: 1px 5px;
            border-radius: 4px;
            white-space: nowrap;
        }
        .h3cc-link-tag {
            font-weight: 600;
            font-size: 9px;
            color: #86efac;
            background: rgba(34, 197, 94, 0.18);
            border: 1px solid rgba(34, 197, 94, 0.4);
            padding: 0 5px;
            border-radius: 4px;
            white-space: nowrap;
        }
        .h3cc-mini-btn {
            background: #273041;
            color: #cbd5e1;
            border: 1px solid #3a465c;
            border-radius: 4px;
            padding: 1px 6px;
            font-size: 10px;
            cursor: pointer;
            white-space: nowrap;
        }
        .h3cc-mini-btn:hover { background: #334155; color: #ffffff; }
        .h3cc-textarea {
            box-sizing: border-box;
            width: 100%;
            min-height: ${MIN_CARD_TA_H}px;
            max-height: ${MAX_CARD_TA_H}px;
            resize: none;
            background: #11151d;
            color: #e6edf7;
            border: 1px solid #2c3648;
            border-radius: 4px;
            padding: 5px 6px;
            font-family: inherit;
            font-size: 11.5px;
            line-height: 1.38;
            outline: none;
            user-select: text;
        }
        .h3cc-textarea:focus { border-color: #38bdf8; }
        .h3cc-textarea.ext-disabled {
            opacity: 0.55;
            background: #101917;
            border-style: dashed;
        }
        .h3cc-footer {
            font-size: 9.5px;
            color: #798aa4;
            display: flex;
            justify-content: space-between;
            gap: 6px;
            flex-shrink: 0;
        }
    `;
    document.head.appendChild(style);
}

// =========================================================================
// Main UI Setup
// =========================================================================

let _h3ccOpsdStatus = { loaded: false, available: false, loras: [], default_lora: "" };
let _h3ccOpsdPromise = null;

function fetchCodecOpsdStatusOnce(onUpdate) {
    if (_h3ccOpsdStatus.loaded) {
        onUpdate?.(_h3ccOpsdStatus);
        return;
    }
    if (!_h3ccOpsdPromise) {
        _h3ccOpsdPromise = (async () => {
            try {
                const resp = await api.fetchApi("/h3_context_chain/codecopsd_status");
                if (resp && resp.ok) {
                    const data = await resp.json();
                    _h3ccOpsdStatus = {
                        loaded: true,
                        available: Boolean(data?.available),
                        loras: Array.isArray(data?.loras) ? data.loras.map(String) : [],
                        default_lora: typeof data?.default_lora === "string" ? data.default_lora : "",
                    };
                    return _h3ccOpsdStatus;
                }
            } catch (_) {}
            _h3ccOpsdStatus = { loaded: true, available: false, loras: [], default_lora: "" };
            return _h3ccOpsdStatus;
        })();
    }
    _h3ccOpsdPromise.then((st) => onUpdate?.(st));
}

function setupContextConditioningUI(node) {
    if (node._h3ccInitialized) return;
    node._h3ccInitialized = true;
    injectStylesOnce();
    try {
        Object.defineProperty(node, "imgs", {
            get() { return undefined; },
            set() {},
            configurable: true,
        });
    } catch (_) {}

    const hideAllNativeWidgets = () => {
        for (const name of COMPACT_WIDGET_NAMES) hideRawWidget(node, name);
        const wCag = getWidget(node, "control_after_generate");
        if (wCag && wCag.value !== "fixed") {
            wCag.value = "fixed";
        }
    };

    const wDur = getWidget(node, "duration_sec");
    const wWidth = getWidget(node, "width");
    const wHeight = getWidget(node, "height");
    const wCtxLen = getWidget(node, "context_length");
    const wCtxOv = getWidget(node, "context_overlap");
    const wRefSize = getWidget(node, "ref_image_size");
    const wJoinMode = getWidget(node, "prompt_join_mode");
    const wFuse = getWidget(node, "fuse_method");
    const wUpFuse = getWidget(node, "upscale_fuse_method");
    const wFreenoise = getWidget(node, "freenoise");
    const wState = getWidget(node, "prompts_state");

    hideAllNativeWidgets();
    node.properties = node.properties || {};

    let state = parseState(wState?.value, node.properties[PROP_KEY]);

    const saveState = () => {
        sanitizeNullMetadataProps(node.properties);
        const baseObj = {
            global: state.global,
            windows: state.windows,
            globalPromptH: Math.round(state.globalPromptH),
            windowHeights: state.windowHeights.map((h) => Math.round(h)),
            slotsCollapsed: Boolean(state.slotsCollapsed),
            timelineH: Math.round(state.timelineH),
            resolved: state.resolved,
            seedMode: state.seedMode || "randomize",
            samplerCompact: Boolean(state.samplerCompact),
            resumeEnabled: Boolean(state.resumeEnabled),
            resumeFrom: String(state.resumeFrom || "auto"),
            previewOpen: Boolean(state.previewOpen),
            previewH: Math.round(state.previewH || DEFAULT_PREV_H),
            layout: state.layout === "stack" ? "stack" : "side",
            leftColPct: Math.round(clampNum(state.leftColPct, MIN_LEFT_PCT, MAX_LEFT_PCT, DEFAULT_LEFT_PCT) * 10) / 10,
            size: state.size,
        };
        // Omit previewMuted/previewVolume/previewFpsMode from prompts_state widget so preview tweaks never break ComfyUI node cache;
        // persist them to node.properties[PROP_KEY] + localStorage instead.
        if (wState) wState.value = JSON.stringify(baseObj);
        node.properties[PROP_KEY] = JSON.stringify({
            ...baseObj,
            previewMuted: Boolean(state.previewMuted),
            previewVolume: Math.round(clampNum(state.previewVolume, 0, 1, 1.0) * 100) / 100,
            previewFpsMode: normalizePreviewFpsMode(state.previewFpsMode),
        });
    };
    node._h3ccSaveState = saveState;

    const commitWidget = (w, val) => {
        if (!w) return;
        w.value = val;
        if (typeof w.callback === "function") w.callback(val);
        node.setDirtyCanvas?.(true, true);
    };

    const root = document.createElement("div");
    root.className = "h3cc-root";

    // --- Top Bar ---
    const topBar = document.createElement("div");
    topBar.className = "h3cc-topbar";

    const topLeft = document.createElement("div");
    topLeft.className = "h3cc-topbar-left";

    const ioBtn = document.createElement("button");
    ioBtn.type = "button";
    ioBtn.className = "h3cc-io-btn";
    ioBtn.title = "Collapse / expand I/O slots (Nodes 1.0 & 2.0)";
    ioBtn.textContent = "▾ I/O";

    const statsEl = document.createElement("div");
    statsEl.className = "h3cc-stats";

    topLeft.append(ioBtn, statsEl);

    const topRight = document.createElement("div");
    topRight.className = "h3cc-topbar-right";

    const layoutBtn = document.createElement("button");
    layoutBtn.type = "button";
    layoutBtn.className = "h3cc-layout-btn";
    layoutBtn.title = "Switch layout: Side (2-column) / Stack (1-column)";

    const badgeEl = document.createElement("span");
    badgeEl.className = "h3cc-badge";

    topRight.append(layoutBtn, badgeEl);
    topBar.append(topLeft, topRight);

    // --- Status & Progress Bar ---
    const statusBar = document.createElement("div");
    statusBar.className = "h3cc-statusbar";

    const statusLeft = document.createElement("div");
    statusLeft.className = "h3cc-status-left";
    const statusDot = document.createElement("span");
    statusDot.className = "h3cc-status-dot";
    const statusTextEl = document.createElement("span");
    statusTextEl.className = "h3cc-status-text";
    statusTextEl.textContent = "Idle";
    statusLeft.append(statusDot, statusTextEl);

    const statusRight = document.createElement("div");
    statusRight.className = "h3cc-status-right";
    const progTrack = document.createElement("div");
    progTrack.className = "h3cc-prog-track";
    const progFill = document.createElement("div");
    progFill.className = "h3cc-prog-fill";
    progTrack.appendChild(progFill);
    const progPctEl = document.createElement("span");
    progPctEl.className = "h3cc-prog-pct";
    progPctEl.textContent = "0%";
    statusRight.append(progTrack, progPctEl);

    statusBar.append(statusLeft, statusRight);

    // --- Smart 2-Row Parameter Grid ---
    const paramsBox = document.createElement("div");
    paramsBox.className = "h3cc-params";

    const makeField = (labelText, controlEl, titleText = "", extLabel = "") => {
        const wrap = document.createElement("div");
        wrap.className = "h3cc-field";
        if (titleText) wrap.title = titleText;
        const lbl = document.createElement("label");
        const txtSpan = document.createElement("span");
        txtSpan.textContent = labelText;
        lbl.appendChild(txtSpan);
        if (extLabel) {
            const dot = document.createElement("span");
            dot.className = "h3cc-ext-dot";
            dot.textContent = extLabel;
            lbl.appendChild(dot);
        }
        wrap.append(lbl, controlEl);
        return wrap;
    };

    const makeStepperNumInput = (val, titleText, onStep) => {
        const box = document.createElement("div");
        box.className = "h3cc-num-box";

        const inp = document.createElement("input");
        inp.type = "text";
        inp.inputMode = "decimal";
        inp.className = "h3cc-input";
        inp.value = String(val);
        if (titleText) inp.title = titleText;

        const spinCol = document.createElement("div");
        spinCol.className = "h3cc-spin-col";

        const btnUp = document.createElement("button");
        btnUp.type = "button";
        btnUp.className = "h3cc-spin-btn";
        btnUp.textContent = "△";
        btnUp.title = "Increase (Shift: x5)";

        const btnDown = document.createElement("button");
        btnDown.type = "button";
        btnDown.className = "h3cc-spin-btn";
        btnDown.textContent = "▽";
        btnDown.title = "Decrease (Shift: x5)";

        for (const btn of [btnUp, btnDown]) {
            btn.addEventListener("pointerdown", (e) => e.stopPropagation());
            btn.addEventListener("mousedown", (e) => e.stopPropagation());
        }
        btnUp.addEventListener("click", (e) => {
            e.stopPropagation();
            onStep?.(e.shiftKey ? 5 : 1);
        });
        btnDown.addEventListener("click", (e) => {
            e.stopPropagation();
            onStep?.(e.shiftKey ? -5 : -1);
        });

        spinCol.append(btnUp, btnDown);
        box.append(inp, spinCol);
        return { box, inp };
    };

    const durCtl = makeStepperNumInput(
        wDur?.value ?? 20.0,
        "Duration (sec @24fps). Drag horizontally or use △▽. Auto-updated when duration_in is connected.",
        (dir) => {
            const cur = Number(wDur?.value ?? inpDur.value ?? 20.0);
            const next = Number(clampNum(cur + dir * 0.5, 0.2, 150.0, 20.0).toFixed(1));
            inpDur.value = next.toFixed(1);
            commitWidget(wDur, next);
            autoFitPass2WindowIfNeeded();
            rebuildWindows(false);
        }
    );
    const wCtl = makeStepperNumInput(
        wWidth?.value ?? 1344,
        "Width (multiple of 32). Drag horizontally or use △▽. Overridden when width_in is connected.",
        (dir) => {
            const cur = snapMultiple(wWidth?.value ?? inpW.value ?? 1344, 32, 32, 4096);
            const next = snapMultiple(cur + dir * 32, 32, 32, 4096);
            inpW.value = String(next);
            commitWidget(wWidth, next);
        }
    );
    const hCtl = makeStepperNumInput(
        wHeight?.value ?? 768,
        "Height (multiple of 32). Drag horizontally or use △▽. Overridden when height_in is connected.",
        (dir) => {
            const cur = snapMultiple(wHeight?.value ?? inpH.value ?? 768, 32, 32, 4096);
            const next = snapMultiple(cur + dir * 32, 32, 32, 4096);
            inpH.value = String(next);
            commitWidget(wHeight, next);
        }
    );
    const lenCtl = makeStepperNumInput(
        wCtxLen?.value ?? 124,
        "H3 context_length (17k + 5 frames). Drag horizontally or use △▽.",
        (dir) => {
            const cur = snapToH3Grid(wCtxLen?.value ?? inpLen.value ?? 124, 22);
            const next = clampNum(snapToH3Grid(cur + dir * 17, 22), 22, 1025, 124);
            inpLen.value = String(next);
            commitWidget(wCtxLen, next);
            const maxOv = Math.max(5, next - 17);
            const curOv = snapToH3Grid(wCtxOv?.value ?? 39, 5);
            if (curOv > maxOv) {
                inpOv.value = String(maxOv);
                commitWidget(wCtxOv, maxOv);
            }
            rebuildWindows(false);
        }
    );
    const ovCtl = makeStepperNumInput(
        wCtxOv?.value ?? 39,
        "H3 context_overlap (17k + 5 frames). Drag horizontally or use △▽.",
        (dir) => {
            const curLen = snapToH3Grid(wCtxLen?.value ?? 124, 22);
            const maxOv = Math.max(5, curLen - 17);
            const cur = snapToH3Grid(wCtxOv?.value ?? inpOv.value ?? 39, 5);
            const next = Math.min(maxOv, snapToH3Grid(cur + dir * 17, 5));
            inpOv.value = String(next);
            commitWidget(wCtxOv, next);
            rebuildWindows(false);
        }
    );

    const inpDur = durCtl.inp;
    const inpW = wCtl.inp;
    const inpH = hCtl.inp;
    const inpLen = lenCtl.inp;
    const inpOv = ovCtl.inp;
    const lenSpinBtns = Array.from(lenCtl.box.querySelectorAll("button"));
    const ovSpinBtns = Array.from(ovCtl.box.querySelectorAll("button"));

    const fldDur = makeField("Dur (s)", durCtl.box, "Target duration (seconds). Overridden by duration_in.", "IN");
    const fldW = makeField("Width", wCtl.box, "Video width (multiple of 32). Overridden by width_in.", "IN");
    const fldH = makeField("Height", hCtl.box, "Video height (multiple of 32). Overridden by height_in.", "IN");
    const fldLen = makeField("Ctx Len", lenCtl.box, "Window length in frames (17k+5). Overridden by ctx_len_in.", "IN");
    const fldOv = makeField("Overlap", ovCtl.box, "Window overlap in frames (17k+5). Overridden by overlap_in.", "IN");

    const row1 = document.createElement("div");
    row1.className = "h3cc-param-row row1";
    row1.append(fldDur, fldW, fldH, fldLen, fldOv);

    const selRefSize = document.createElement("select");
    selRefSize.className = "h3cc-select";
    for (const [val, label] of [["match", "match (area)"], ["max", "max (2048px)"]]) {
        const opt = document.createElement("option");
        opt.value = val;
        opt.textContent = label;
        selRefSize.appendChild(opt);
    }

    const selJoinMode = document.createElement("select");
    selJoinMode.className = "h3cc-select";
    for (const [val, label] of [
        ["global_then_window", "Global → Window"],
        ["window_then_global", "Window → Global"],
    ]) {
        const opt = document.createElement("option");
        opt.value = val;
        opt.textContent = label;
        selJoinMode.appendChild(opt);
    }

    const selFuse = document.createElement("select");
    selFuse.className = "h3cc-select";
    const fuseOpts =
        Array.isArray(wFuse?.options?.values) && wFuse.options.values.length > 0
            ? wFuse.options.values
            : ["chained-ccw", "none", "pyramid", "overlap-linear", "flat", "relative"];
    for (const val of fuseOpts) {
        const opt = document.createElement("option");
        opt.value = String(val);
        opt.textContent = String(val);
        selFuse.appendChild(opt);
    }

    const selUpFuse = document.createElement("select");
    selUpFuse.className = "h3cc-select";
    const upFuseOpts =
        Array.isArray(wUpFuse?.options?.values) && wUpFuse.options.values.length > 0
            ? wUpFuse.options.values
            : ["same", "chained-ccw", "none", "pyramid", "overlap-linear", "flat", "relative"];
    for (const val of upFuseOpts) {
        const opt = document.createElement("option");
        opt.value = String(val);
        opt.textContent = String(val);
        selUpFuse.appendChild(opt);
    }

    const btnFreenoise = document.createElement("button");
    btnFreenoise.type = "button";
    btnFreenoise.className = "h3cc-toggle-btn";
    btnFreenoise.title = "Toggle FreeNoise (OFF can improve Japanese dialogue stability)";
    const updateFreenoiseBtn = (isOn) => {
        btnFreenoise.classList.toggle("on", Boolean(isOn));
        btnFreenoise.textContent = isOn ? "ON" : "OFF";
    };
    updateFreenoiseBtn(wFreenoise?.value ?? true);
    btnFreenoise.addEventListener("pointerdown", (e) => e.stopPropagation());
    btnFreenoise.addEventListener("click", (e) => {
        e.stopPropagation();
        const next = !(wFreenoise?.value ?? true);
        commitWidget(wFreenoise, next);
        updateFreenoiseBtn(next);
    });

    const fldUpFuse = makeField("Up Fuse", selUpFuse, "Pass 2 (Latent Upscale) context window mode ('same' follows Fuse; pick 'chained-ccw' or native to split Pass 2 even when Pass 1 is 'none')");
    const fldFreenoise = makeField("FreeNoise", btnFreenoise, "FreeNoise shuffling (native Context Windows modes)");
    const row2 = document.createElement("div");
    row2.className = "h3cc-param-row row2";
    row2.append(
        makeField("Ref Size", selRefSize, "Ref2VA reference image scaling"),
        makeField("Prompt Join", selJoinMode, "How Global and Window prompts are combined"),
        makeField("Fuse", selFuse, "Context window mode ('chained-ccw', 'none' = single pass, or native)"),
        fldUpFuse,
        fldFreenoise
    );

    paramsBox.append(row1, row2);

    const isAIO = (node.comfyClass || node.type) === AIO_NODE;
    let syncAioControls = null;
    let rollAioSeedIfRandom = null;
    let refreshResumeStatus = null;
    let applyResumeMeta = null;
    let loadResumePreviewInline = null;
    let showLivePreviewBlob = null;
    let showLivePreviewVideo = null;
    let resetLivePreviewSeq = null;
    let clearResumePreviewMedia = null;
    let syncPreviewCardUI = null;
    let syncPreviewAudioPrefsToVideo = null;
    let pushPreviewState = null;
    let cleanupPreviewListeners = null;
    let previewCardEl = null;
    let bridgeCardEl = null;

    if (isAIO) {
        const wSampler = getWidget(node, "sampler_name");
        const wSched = getWidget(node, "scheduler");
        const wSteps = getWidget(node, "steps");
        const wSeed = getWidget(node, "noise_seed");
        const wAnchorV = getWidget(node, "anchor_strength");
        const wAnchorA = getWidget(node, "audio_anchor_strength");
        const wAudFade = getWidget(node, "audio_crossfade");
        const wSeedOff = getWidget(node, "seed_offset_per_window");
        const wEnUp = getWidget(node, "enable_latent_upscale");
        const wUpScale = getWidget(node, "upscale_scale");
        const wUpSteps = getWidget(node, "upscale_steps");
        const wUpDenoise = getWidget(node, "upscale_denoise");
        const wTiledDec = getWidget(node, "enable_tiled_decode");
        const wEnDef = getWidget(node, "enable_deflicker");
        const wDefStr = getWidget(node, "deflicker_strength");
        const wDefDir = getWidget(node, "deflicker_direction");
        const wAudioMode = getWidget(node, "audio_mode");
        const wAudioStr = getWidget(node, "audio_driven_strength");
        const wStripRefsP2 = getWidget(node, "strip_refs_pass2");
        const wDiskCache = getWidget(node, "enable_disk_cache");
        const wEnOpsd = getWidget(node, "enable_codecopsd");
        const wOpsdLora = getWidget(node, "codecopsd_lora");

        // Bridge-style 9-10 digit 32-bit seed (e.g. 231801027)
        const randomSeedValue = () => Math.floor(100000000 + Math.random() * 2047483647);
        if (wSeed && (!Number(wSeed.value) || Number(wSeed.value) === 0 || Number(wSeed.value) > 2147483647)) {
            commitWidget(wSeed, randomSeedValue());
        }

        const makeBridgeRow = (labelText, controlEl, titleText = "") => {
            const row = document.createElement("div");
            row.className = "h3cc-b-row";
            if (titleText) row.title = titleText;
            const lbl = document.createElement("span");
            lbl.className = "h3cc-b-lbl";
            lbl.textContent = labelText;
            row.append(lbl, controlEl);
            return row;
        };

        const makeBridgeSelect = (w, fallbackList) => {
            const sel = document.createElement("select");
            sel.className = "h3cc-b-sel";
            const opts = Array.isArray(w?.options?.values) && w.options.values.length > 0 ? w.options.values : fallbackList;
            for (const v of opts) {
                const o = document.createElement("option");
                o.value = String(v);
                o.textContent = String(v);
                sel.appendChild(o);
            }
            if (w?.value != null) sel.value = String(w.value);
            sel.addEventListener("change", () => {
                commitWidget(w, sel.value);
                syncAioControls?.();
            });
            return sel;
        };

        const makeBridgeNumber = (w, { min, max, step, decimals = 0, fallback = 0 }) => {
            const box = document.createElement("div");
            box.className = "h3cc-b-num-box";

            const inp = document.createElement("input");
            inp.type = "text";
            inp.inputMode = "decimal";
            inp.className = "h3cc-b-num";
            const fmt = (v) => (decimals > 0 ? Number(v).toFixed(decimals) : String(Math.round(v)));
            inp.value = fmt(clampNum(w?.value ?? fallback, min, max, fallback));

            const commitVal = (raw) => {
                let v = clampNum(raw, min, max, fallback);
                v = decimals > 0 ? Number(v.toFixed(decimals)) : Math.round(v);
                inp.value = fmt(v);
                commitWidget(w, v);
                syncAioControls?.();
            };
            const commit = () => commitVal(inp.value);

            const spinCol = document.createElement("div");
            spinCol.className = "h3cc-b-spin-col";

            const btnUp = document.createElement("button");
            btnUp.type = "button";
            btnUp.className = "h3cc-b-spin-btn";
            btnUp.textContent = "△";
            btnUp.title = "Increase (Shift: x5)";

            const btnDown = document.createElement("button");
            btnDown.type = "button";
            btnDown.className = "h3cc-b-spin-btn";
            btnDown.textContent = "▽";
            btnDown.title = "Decrease (Shift: x5)";

            for (const btn of [btnUp, btnDown]) {
                btn.addEventListener("pointerdown", (e) => e.stopPropagation());
                btn.addEventListener("mousedown", (e) => e.stopPropagation());
            }
            btnUp.addEventListener("click", (e) => {
                e.stopPropagation();
                const mult = e.shiftKey ? 5 : 1;
                commitVal((Number(w?.value ?? inp.value) || 0) + step * mult);
            });
            btnDown.addEventListener("click", (e) => {
                e.stopPropagation();
                const mult = e.shiftKey ? 5 : 1;
                commitVal((Number(w?.value ?? inp.value) || 0) - step * mult);
            });

            spinCol.append(btnUp, btnDown);
            box.append(inp, spinCol);

            inp.addEventListener("change", commit);
            attachHorizontalDragNumber(inp, {
                min,
                max,
                step,
                decimals,
                pxPerStep: 8,
                onDragChange: (v) => {
                    commitWidget(w, v);
                },
                onDragEnd: commit,
            });
            return { box, inp, fmt };
        };

        const makeBridgeCheckbox = (w) => {
            const chk = document.createElement("input");
            chk.type = "checkbox";
            chk.className = "h3cc-b-chk";
            chk.checked = Boolean(w?.value);
            chk.addEventListener("pointerdown", (e) => e.stopPropagation());
            chk.addEventListener("change", (e) => {
                e.stopPropagation();
                commitWidget(w, Boolean(chk.checked));
                syncAioControls?.();
            });
            return chk;
        };

        // Build Unified Inline Preview Card (Live Sampling Preview + Idle Resume Video/Audio)
        previewCardEl = document.createElement("div");
        previewCardEl.className = "h3cc-prev-card";

        const pHead = document.createElement("div");
        pHead.className = "h3cc-prev-head";
        const pHeadLeft = document.createElement("div");
        pHeadLeft.className = "h3cc-prev-head-left";
        const pTitle = document.createElement("span");
        pTitle.className = "h3cc-prev-title";
        pTitle.textContent = "PREVIEW";
        const pBadge = document.createElement("span");
        pBadge.className = "h3cc-prev-badge";
        pBadge.textContent = "Idle";
        pHeadLeft.append(pTitle, pBadge);

        const pHeadRight = document.createElement("div");
        pHeadRight.className = "h3cc-prev-head-right";
        const pLoadBtn = document.createElement("button");
        pLoadBtn.type = "button";
        pLoadBtn.className = "h3cc-prev-load-btn";
        pLoadBtn.textContent = "▶ Resume";
        pLoadBtn.title = "Decode & play saved resume checkpoint in this preview (TAEH3 / Latent2RGB + Audio VAE)";
        pLoadBtn.addEventListener("pointerdown", (e) => e.stopPropagation());
        pLoadBtn.addEventListener("click", (e) => {
            e.stopPropagation();
            loadResumePreviewInline?.();
        });

        pushPreviewState = (enabled) => {
            if (node?.id == null || !api || typeof api.fetchApi !== "function") return;
            try {
                api.fetchApi("/h3_context_chain/preview_state", {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({
                        node_id: String(node.id),
                        enabled: Boolean(enabled),
                        fps_mode: normalizePreviewFpsMode(state.previewFpsMode),
                    }),
                }).catch(() => {});
            } catch (_) {}
        };

        let waitingNextLiveStep = false;

        const pFpsBtn = document.createElement("button");
        pFpsBtn.type = "button";
        pFpsBtn.className = "h3cc-prev-fps-btn";
        pFpsBtn.addEventListener("pointerdown", (e) => e.stopPropagation());
        pFpsBtn.addEventListener("mousedown", (e) => e.stopPropagation());
        pFpsBtn.addEventListener("click", (e) => {
            e.stopPropagation();
            const nextMode = normalizePreviewFpsMode(state.previewFpsMode) === "12fps" ? "fast" : "12fps";
            state.previewFpsMode = nextMode;
            savePreviewAudioPrefs(state.previewMuted, state.previewVolume, nextMode);
            pushPreviewState?.(Boolean(state.previewOpen));
            syncPreviewCardUI?.();
            saveState();
        });

        const pToggleBtn = document.createElement("button");
        pToggleBtn.type = "button";
        pToggleBtn.className = "h3cc-bridge-compact-btn";
        pToggleBtn.title = "Hide disables live preview completely (zero overhead). Show re-enables from the next sampling step.";
        pToggleBtn.addEventListener("pointerdown", (e) => e.stopPropagation());
        pToggleBtn.addEventListener("click", (e) => {
            e.stopPropagation();
            const nextOpen = !Boolean(state.previewOpen);
            state.previewOpen = nextOpen;
            if (!nextOpen) {
                waitingNextLiveStep = false;
                try {
                    if (!pVideo.paused) pVideo.pause();
                } catch (_) {}
            } else if (isSelfExecuting) {
                waitingNextLiveStep = true;
            }
            pushPreviewState?.(nextOpen);
            syncPreviewCardUI?.();
            saveState();
        });
        pHeadRight.append(pLoadBtn, pFpsBtn, pToggleBtn);
        pHead.append(pHeadLeft, pHeadRight);

        const pStage = document.createElement("div");
        pStage.className = "h3cc-prev-stage";
        pStage.style.height = `${Math.round(state.previewH || DEFAULT_PREV_H)}px`;

        const pLiveImg = document.createElement("img");
        pLiveImg.className = "h3cc-prev-img";
        pLiveImg.alt = "Sampling Preview";

        const pVideo = document.createElement("video");
        pVideo.className = "h3cc-prev-video";
        pVideo.controls = false;
        pVideo.loop = true;
        pVideo.autoplay = true;
        pVideo.volume = clampNum(state.previewVolume, 0, 1, 1.0);
        pVideo.muted = Boolean(state.previewMuted);
        pVideo.playsInline = true;
        pVideo.title = "Click: Play / Pause • Double-click: Fullscreen";
        for (const evName of ["pointerdown", "mousedown", "wheel"]) {
            pVideo.addEventListener(evName, (e) => e.stopPropagation());
        }
        const togglePreviewFullscreen = () => {
            try {
                if (document.fullscreenElement === pVideo) {
                    document.exitFullscreen?.().catch?.(() => {});
                } else if (pVideo.requestFullscreen) {
                    pVideo.requestFullscreen().catch?.(() => {});
                } else if (pVideo.webkitRequestFullscreen) {
                    pVideo.webkitRequestFullscreen();
                }
            } catch (_) {}
        };
        const onPreviewFsChange = () => {
            const isFs = (document.fullscreenElement === pVideo) || (document.webkitFullscreenElement === pVideo);
            pVideo.controls = Boolean(isFs);
        };
        document.addEventListener("fullscreenchange", onPreviewFsChange);
        document.addEventListener("webkitfullscreenchange", onPreviewFsChange);
        cleanupPreviewListeners = () => {
            if (videoClickTimer) {
                clearTimeout(videoClickTimer);
                videoClickTimer = null;
            }
            document.removeEventListener("fullscreenchange", onPreviewFsChange);
            document.removeEventListener("webkitfullscreenchange", onPreviewFsChange);
        };
        let videoClickTimer = null;
        pVideo.addEventListener("click", (e) => {
            if (pVideo.controls) return;
            e.stopPropagation();
            if (!pVideo.src) return;
            if (e.detail >= 2) {
                if (videoClickTimer) {
                    clearTimeout(videoClickTimer);
                    videoClickTimer = null;
                }
                return;
            }
            if (videoClickTimer) clearTimeout(videoClickTimer);
            videoClickTimer = setTimeout(() => {
                videoClickTimer = null;
                if (!pVideo.src || pVideo.controls) return;
                if (pVideo.paused) pVideo.play().catch(() => {});
                else pVideo.pause();
            }, 180);
        });
        pVideo.addEventListener("dblclick", (e) => {
            e.stopPropagation();
            if (videoClickTimer) {
                clearTimeout(videoClickTimer);
                videoClickTimer = null;
            }
            if (!pVideo.src) return;
            togglePreviewFullscreen();
        });

        const pEmpty = document.createElement("div");
        pEmpty.className = "h3cc-prev-empty";
        const pEmptyTxt = document.createElement("span");
        pEmptyTxt.textContent = "Live sampling preview / Resume playback";
        const pEmptyCta = document.createElement("button");
        pEmptyCta.type = "button";
        pEmptyCta.className = "h3cc-prev-empty-cta";
        pEmptyCta.textContent = "▶ Preview Saved Checkpoint";
        pEmptyCta.addEventListener("pointerdown", (e) => e.stopPropagation());
        pEmptyCta.addEventListener("click", (e) => {
            e.stopPropagation();
            loadResumePreviewInline?.();
        });
        pEmpty.append(pEmptyTxt, pEmptyCta);
        pStage.append(pLiveImg, pVideo, pEmpty);

        const pControls = document.createElement("div");
        pControls.className = "h3cc-prev-controls";

        const pSeekRow = document.createElement("div");
        pSeekRow.className = "h3cc-prev-seek-row";
        const pSeekSlider = document.createElement("input");
        pSeekSlider.type = "range";
        pSeekSlider.className = "h3cc-prev-seek";
        pSeekSlider.min = "0";
        pSeekSlider.max = "1000";
        pSeekSlider.step = "1";
        pSeekSlider.value = "0";
        pSeekSlider.title = "Scrub playback position";
        pSeekRow.appendChild(pSeekSlider);

        const pBtnRow = document.createElement("div");
        pBtnRow.className = "h3cc-prev-btn-row";
        const pStepsGrp = document.createElement("div");
        pStepsGrp.className = "h3cc-prev-steps";
        const pRightGrp = document.createElement("div");
        pRightGrp.className = "h3cc-prev-right";

        const pBtnPrev = document.createElement("button");
        pBtnPrev.type = "button";
        pBtnPrev.className = "h3cc-prev-sbtn";
        pBtnPrev.textContent = "◀|";
        pBtnPrev.title = "Step back 1 frame (Shift: -5f)";

        const pBtnPlay = document.createElement("button");
        pBtnPlay.type = "button";
        pBtnPlay.className = "h3cc-prev-sbtn play";
        pBtnPlay.textContent = "▶";
        pBtnPlay.title = "Play / Pause";

        const pBtnNext = document.createElement("button");
        pBtnNext.type = "button";
        pBtnNext.className = "h3cc-prev-sbtn";
        pBtnNext.textContent = "|▶";
        pBtnNext.title = "Step forward 1 frame (Shift: +5f)";

        const pBtnMute = document.createElement("button");
        pBtnMute.type = "button";
        pBtnMute.className = "h3cc-prev-sbtn";
        pBtnMute.textContent = (Boolean(state.previewMuted) || Number(state.previewVolume) <= 0) ? "🔇" : "🔊";
        pBtnMute.title = "Toggle preview audio mute (saved across reloads & Resume previews)";

        const pVolSlider = document.createElement("input");
        pVolSlider.type = "range";
        pVolSlider.className = "h3cc-prev-vol";
        pVolSlider.min = "0";
        pVolSlider.max = "100";
        pVolSlider.step = "1";
        pVolSlider.value = String(Math.round(clampNum(state.previewVolume, 0, 1, 1.0) * 100));
        pVolSlider.title = "Preview audio volume (saved)";

        const pTimeEl = document.createElement("span");
        pTimeEl.className = "h3cc-prev-time";
        pTimeEl.textContent = "0.00s (#0)";

        const pHintEl = document.createElement("span");
        pHintEl.className = "h3cc-prev-hint";

        const pBtnFs = document.createElement("button");
        pBtnFs.type = "button";
        pBtnFs.className = "h3cc-prev-sbtn";
        pBtnFs.textContent = "⛶";
        pBtnFs.title = "Fullscreen preview";
        pBtnFs.addEventListener("click", (e) => {
            e.stopPropagation();
            if (!pVideo.src) return;
            togglePreviewFullscreen();
        });

        for (const el of [pSeekSlider, pBtnPrev, pBtnPlay, pBtnNext, pBtnMute, pVolSlider, pBtnFs]) {
            el.addEventListener("pointerdown", (e) => e.stopPropagation());
            el.addEventListener("mousedown", (e) => e.stopPropagation());
        }
        pSeekSlider.addEventListener("wheel", (e) => e.stopPropagation());
        pVolSlider.addEventListener("wheel", (e) => e.stopPropagation());

        let isSeekingPreview = false;
        const getEffectivePreviewDuration = () => {
            if (Number.isFinite(pVideo.duration) && pVideo.duration > 0) return pVideo.duration;
            const dInfo = previewMode === "resume" ? resumePreviewInfo?.duration_sec : liveVideoInfo?.duration_sec;
            const d = Number(dInfo || 0);
            return Number.isFinite(d) && d > 0 ? d : 0;
        };
        const commitPreviewSeek = () => {
            const dur = getEffectivePreviewDuration();
            if (dur <= 0 || !pVideo.src) return;
            const frac = clampNum(Number(pSeekSlider.value) / 1000, 0, 1, 0);
            try {
                pVideo.currentTime = frac * dur;
            } catch (_) {}
            updateVideoTimeReadout();
        };
        pSeekSlider.addEventListener("pointerdown", () => { isSeekingPreview = true; });
        pSeekSlider.addEventListener("input", () => {
            isSeekingPreview = true;
            commitPreviewSeek();
        });
        pSeekSlider.addEventListener("change", () => {
            commitPreviewSeek();
            isSeekingPreview = false;
        });
        pSeekSlider.addEventListener("pointerup", () => { isSeekingPreview = false; });
        pSeekSlider.addEventListener("pointercancel", () => { isSeekingPreview = false; });

        let suppressAudioPrefUntil = 0;
        const armSuppressAudioPrefSave = (ms = 300) => {
            suppressAudioPrefUntil = Math.max(suppressAudioPrefUntil, performance.now() + ms);
        };
        const updateAudioControlsVisual = (effMuted, effVol) => {
            const v = Math.round(clampNum(effVol, 0, 1, 1.0) * 100) / 100;
            const m = Boolean(effMuted) || v <= 0;
            pBtnMute.textContent = m ? "🔇" : "🔊";
            if (document.activeElement !== pVolSlider) {
                pVolSlider.value = String(Math.round(v * 100));
            }
            pVolSlider.style.opacity = m ? "0.5" : "1";
        };

        syncPreviewAudioPrefsToVideo = () => {
            const vol = Math.round(clampNum(state.previewVolume, 0, 1, 1.0) * 100) / 100;
            const muted = Boolean(state.previewMuted);
            armSuppressAudioPrefSave(300);
            try {
                pVideo.volume = vol;
                pVideo.muted = muted;
            } catch (_) {}
            updateAudioControlsVisual(muted, vol);
        };

        const persistPreviewAudioPrefs = (muted, volume) => {
            const vol = Math.round(clampNum(volume, 0, 1, 1.0) * 100) / 100;
            state.previewMuted = Boolean(muted);
            state.previewVolume = vol;
            savePreviewAudioPrefs(state.previewMuted, state.previewVolume);
            saveState();
            node.setDirtyCanvas?.(true, false);
        };

        pBtnMute.addEventListener("click", (e) => {
            e.stopPropagation();
            const curMuted = Boolean(pVideo.muted) || Number(pVideo.volume) <= 0;
            const nextMuted = !curMuted;
            let nextVol = clampNum(state.previewVolume, 0, 1, 1.0);
            if (!nextMuted && nextVol <= 0) {
                nextVol = 1.0;
            }
            persistPreviewAudioPrefs(nextMuted, nextVol);
            syncPreviewAudioPrefsToVideo();
        });

        const onVolSliderChange = () => {
            const v = Math.round(clampNum(Number(pVolSlider.value) / 100, 0, 1, 1.0) * 100) / 100;
            const nextMuted = v <= 0;
            persistPreviewAudioPrefs(nextMuted, v);
            syncPreviewAudioPrefsToVideo();
        };
        pVolSlider.addEventListener("input", onVolSliderChange);
        pVolSlider.addEventListener("change", onVolSliderChange);

        pVideo.addEventListener("volumechange", () => {
            const v = Math.round(clampNum(Number(pVideo.volume), 0, 1, 1.0) * 100) / 100;
            const m = Boolean(pVideo.muted);
            updateAudioControlsVisual(m, v);
            if (performance.now() < suppressAudioPrefUntil) return;
            const nextVol = (m && v <= 0 && Number(state.previewVolume) > 0) ? state.previewVolume : v;
            persistPreviewAudioPrefs(m, nextVol);
        });

        syncPreviewAudioPrefsToVideo();
        pStepsGrp.append(pBtnPrev, pBtnPlay, pBtnNext, pBtnMute, pVolSlider, pTimeEl);
        pRightGrp.append(pHintEl, pBtnFs);
        pBtnRow.append(pStepsGrp, pRightGrp);
        pControls.append(pSeekRow, pBtnRow);

        const pResizeHandle = document.createElement("div");
        pResizeHandle.className = "h3cc-prev-resize-handle";
        pResizeHandle.title = "Drag up/down to resize preview height (double-click to reset)";
        const pResizeGrip = document.createElement("div");
        pResizeGrip.className = "h3cc-resize-grip";
        pResizeHandle.appendChild(pResizeGrip);
        attachVerticalResizeHandle(pResizeHandle, {
            onDelta: (dy) => {
                state.previewH = clampNum((state.previewH || DEFAULT_PREV_H) + dy, MIN_PREV_H, MAX_PREV_H, DEFAULT_PREV_H);
                pStage.style.height = `${Math.round(state.previewH)}px`;
            },
            onEnd: () => saveState(),
        });
        pResizeHandle.addEventListener("dblclick", (e) => {
            e.stopPropagation();
            state.previewH = DEFAULT_PREV_H;
            pStage.style.height = `${DEFAULT_PREV_H}px`;
            saveState();
        });

        const pWinBar = document.createElement("div");
        pWinBar.className = "h3cc-prev-winbar";
        previewCardEl.append(pHead, pWinBar, pStage, pControls, pResizeHandle);

        let previewMode = "empty"; // "empty" | "live_img" | "live_video" | "resume"
        let livePrevObjUrl = null;
        let livePrevHasImage = false;
        let liveVideoInfo = null;
        let lastH3ccLiveTs = 0;
        let resumePreviewInfo = null;
        let isDecodingResumePreview = false;
        let previewFps = FPS;

        const updateVideoTimeReadout = () => {
            const curT = Number(pVideo.currentTime || 0);
            const fNum = Math.max(0, Math.round(curT * previewFps));
            pTimeEl.textContent = `${curT.toFixed(2)}s (#${fNum})`;
            if (!isSeekingPreview) {
                const dur = getEffectivePreviewDuration();
                pSeekSlider.value = dur > 0 ? String(Math.round(clampNum(curT / dur, 0, 1, 0) * 1000)) : "0";
            }
        };
        pVideo.addEventListener("timeupdate", updateVideoTimeReadout);
        pVideo.addEventListener("seeked", updateVideoTimeReadout);
        pVideo.addEventListener("loadedmetadata", updateVideoTimeReadout);
        pVideo.addEventListener("durationchange", updateVideoTimeReadout);
        pVideo.addEventListener("play", () => { pBtnPlay.textContent = "⏸"; });
        pVideo.addEventListener("pause", () => { pBtnPlay.textContent = "▶"; });
        pVideo.addEventListener("ended", () => { pBtnPlay.textContent = "▶"; });

        pBtnPlay.addEventListener("click", (e) => {
            e.stopPropagation();
            if (!pVideo.src) return;
            if (pVideo.paused) pVideo.play().catch(() => {});
            else pVideo.pause();
        });
        const stepPreviewFrames = (delta) => {
            if (!pVideo.src) return;
            pVideo.pause();
            const dur = getEffectivePreviewDuration();
            pVideo.currentTime = Math.max(0, Math.min(dur, (pVideo.currentTime || 0) + delta / previewFps));
            updateVideoTimeReadout();
        };
        pBtnPrev.addEventListener("click", (e) => { e.stopPropagation(); stepPreviewFrames(e.shiftKey ? -5 : -1); });
        pBtnNext.addEventListener("click", (e) => { e.stopPropagation(); stepPreviewFrames(e.shiftKey ? 5 : 1); });

        clearResumePreviewMedia = (keepLive = true) => {
            resumePreviewInfo = null;
            if (!keepLive) {
                try {
                    pVideo.pause();
                    pVideo.removeAttribute("src");
                    pVideo.load();
                } catch (_) {}
                try { pLiveImg.removeAttribute("src"); } catch (_) {}
                if (livePrevObjUrl) {
                    try { URL.revokeObjectURL(livePrevObjUrl); } catch (_) {}
                    livePrevObjUrl = null;
                }
                if (liveVideoBlobUrl) {
                    try { URL.revokeObjectURL(liveVideoBlobUrl); } catch (_) {}
                    liveVideoBlobUrl = null;
                }
                livePrevHasImage = false;
                liveVideoInfo = null;
                previewMode = "empty";
            } else if (previewMode === "resume") {
                try {
                    pVideo.pause();
                    pVideo.removeAttribute("src");
                    pVideo.load();
                } catch (_) {}
                previewMode = livePrevHasImage ? "live_img" : "empty";
            }
            syncPreviewCardUI?.();
        };

        showLivePreviewBlob = (blob) => {
            if (!blob || !Boolean(state.previewOpen)) return;
            if (previewMode === "live_video" || liveVideoInfo) return;
            if (performance.now() - lastH3ccLiveTs < 5000) return;
            try {
                const nextUrl = URL.createObjectURL(blob);
                const oldUrl = livePrevObjUrl;
                livePrevObjUrl = nextUrl;
                livePrevHasImage = true;
                pLiveImg.src = nextUrl;
                if (oldUrl) {
                    setTimeout(() => {
                        try { URL.revokeObjectURL(oldUrl); } catch (_) {}
                    }, 120);
                }
                if (!pVideo.paused) {
                    try { pVideo.pause(); } catch (_) {}
                }
                previewMode = "live_img";
                syncPreviewCardUI?.();
            } catch (_) {}
        };

        let liveVideoBlobUrl = null;
        let liveVideoReqSeq = 0;
        resetLivePreviewSeq = () => { liveVideoReqSeq = 0; waitingNextLiveStep = false; };

        const applyLiveVideoBlob = (blob, reqSeq) => {
            if (!blob || reqSeq !== liveVideoReqSeq) return;
            const nextUrl = URL.createObjectURL(blob);
            const prevUrl = liveVideoBlobUrl;
            liveVideoBlobUrl = nextUrl;
            previewMode = "live_video";
            pVideo.loop = true;
            pVideo.src = nextUrl;
            syncPreviewAudioPrefsToVideo?.();
            updateVideoTimeReadout();
            pVideo.play().catch(() => {
                armSuppressAudioPrefSave(350);
                try {
                    pVideo.muted = true;
                } catch (_) {}
                updateAudioControlsVisual(true, state.previewVolume);
                pVideo.play().catch(() => {});
            });
            syncPreviewCardUI?.();
            if (prevUrl) {
                setTimeout(() => {
                    try { URL.revokeObjectURL(prevUrl); } catch (_) {}
                }, 400);
            }
        };

        showLivePreviewVideo = (info) => {
            if (!info || info.seq == null) return;
            if (!Boolean(state.previewOpen)) return;
            const reqSeq = Number(info.seq);
            if (reqSeq < liveVideoReqSeq) return;
            liveVideoReqSeq = reqSeq;
            waitingNextLiveStep = false;
            lastH3ccLiveTs = performance.now();
            liveVideoInfo = info;
            previewFps = Number(info.fps || FPS) || FPS;
            syncPreviewCardUI?.();

            if (typeof info.video_b64 === "string" && info.video_b64.length > 0) {
                try {
                    const bin = atob(info.video_b64);
                    const bytes = new Uint8Array(bin.length);
                    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
                    const blob = new Blob([bytes], { type: info.mime || "video/mp4" });
                    applyLiveVideoBlob(blob, reqSeq);
                    return;
                } catch (_) {}
            }

            const nidStr = String(node.id ?? "");
            const url = api.apiURL(
                `/h3_context_chain/live_preview_file?node_id=${encodeURIComponent(nidStr)}&seq=${encodeURIComponent(String(reqSeq))}`
            );
            fetch(url, { cache: "no-store" })
                .then((resp) => (resp.ok ? resp.blob() : null))
                .then((blob) => applyLiveVideoBlob(blob, reqSeq))
                .catch(() => {});
        };

        // Build SAMPLER & UPSCALE Bridge-style card
        bridgeCardEl = document.createElement("div");
        bridgeCardEl.className = "h3cc-bridge-card";

        const bHead = document.createElement("div");
        bHead.className = "h3cc-bridge-head";
        const bTitle = document.createElement("span");
        bTitle.className = "h3cc-bridge-title";
        bTitle.textContent = "SAMPLER & UPSCALE";
        const bSummary = document.createElement("span");
        bSummary.className = "h3cc-bridge-summary";
        const bCompactBtn = document.createElement("button");
        bCompactBtn.type = "button";
        bCompactBtn.className = "h3cc-bridge-compact-btn";
        bCompactBtn.addEventListener("pointerdown", (e) => e.stopPropagation());
        bCompactBtn.addEventListener("click", (e) => {
            e.stopPropagation();
            state.samplerCompact = !Boolean(state.samplerCompact);
            syncAioControls?.();
            saveState();
        });
        bHead.append(bTitle, bSummary, bCompactBtn);

        const bBody = document.createElement("div");
        bBody.className = "h3cc-bridge-body";

        // Sampler & Scheduler
        const selSampler = makeBridgeSelect(wSampler, ["res_multistep", "euler"]);
        const selSched = makeBridgeSelect(wSched, ["simple", "normal"]);
        const rSampler = makeBridgeRow("Sampler", selSampler);
        const rSched = makeBridgeRow("Scheduler", selSched);

        // Steps & Seed (Bridge-style [ 231801027 ] [🔀])
        const numSteps = makeBridgeNumber(wSteps, { min: 1, max: 100, step: 1, decimals: 0, fallback: 8 });
        const rSteps = makeBridgeRow("Steps", numSteps.box, "1st-pass sampling steps (drag horizontally or type)");

        const seedWrap = document.createElement("div");
        seedWrap.className = "h3cc-b-seed-wrap";
        const inpSeed = document.createElement("input");
        inpSeed.type = "text";
        inpSeed.inputMode = "numeric";
        inpSeed.className = "h3cc-b-seed-inp";
        inpSeed.value = String(Math.floor(Number(wSeed?.value ?? 0)));
        inpSeed.addEventListener("change", () => {
            const v = Math.max(0, Math.floor(Number(inpSeed.value) || 0));
            inpSeed.value = String(v);
            commitWidget(wSeed, v);
            syncAioControls?.();
        });

        const btnSeedShuffle = document.createElement("button");
        btnSeedShuffle.type = "button";
        btnSeedShuffle.className = "h3cc-b-seed-btn";
        btnSeedShuffle.innerHTML = `<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><polyline points="16 3 21 3 21 8"/><line x1="4" y1="20" x2="21" y2="3"/><polyline points="21 16 21 21 16 21"/><line x1="15" y1="15" x2="21" y2="21"/><line x1="4" y1="4" x2="9" y2="9"/></svg>`;
        btnSeedShuffle.addEventListener("pointerdown", (e) => e.stopPropagation());
        btnSeedShuffle.addEventListener("click", (e) => {
            e.stopPropagation();
            if (e.shiftKey) {
                const rolled = randomSeedValue();
                commitWidget(wSeed, rolled);
                inpSeed.value = String(rolled);
            } else {
                const nextMode = (state.seedMode || "randomize") === "randomize" ? "fixed" : "randomize";
                state.seedMode = nextMode;
                if (nextMode === "randomize") {
                    const rolled = randomSeedValue();
                    commitWidget(wSeed, rolled);
                    inpSeed.value = String(rolled);
                }
                saveState();
            }
            syncAioControls?.();
        });
        seedWrap.append(inpSeed, btnSeedShuffle);
        const rSeed = makeBridgeRow("Seed", seedWrap, "Seed value (click shuffle icon to toggle auto-randomize, Shift+click to roll now)");

        rollAioSeedIfRandom = () => {
            if ((state.seedMode || "randomize") === "randomize" && wSeed) {
                const nextSeed = randomSeedValue();
                commitWidget(wSeed, nextSeed);
                inpSeed.value = String(nextSeed);
            }
        };

        // Chained CCW rows (auto-hidden when Fuse != chained-ccw)
        const ccwDiv = document.createElement("div");
        ccwDiv.className = "h3cc-b-div";
        const numAnchorV = makeBridgeNumber(wAnchorV, { min: 0, max: 1, step: 0.05, decimals: 2, fallback: 1.0 });
        const numAnchorA = makeBridgeNumber(wAnchorA, { min: 0, max: 1, step: 0.05, decimals: 2, fallback: 1.0 });
        const numAudFade = makeBridgeNumber(wAudFade, { min: 0, max: 16, step: 1, decimals: 0, fallback: 2 });
        const chkSeedOff = makeBridgeCheckbox(wSeedOff);

        const rAnchorV = makeBridgeRow("Anchor V", numAnchorV.box, "Video overlap lock strength (1.0 = zero ghosting)");
        const rAnchorA = makeBridgeRow("Anchor A", numAnchorA.box, "Audio overlap lock strength (1.0 = exact lock)");
        const rAudFade = makeBridgeRow("Audio Fade", numAudFade.box, "Audio boundary crossfade tokens (0 = hard splice)");
        const rSeedOff = makeBridgeRow("Win Seed+", chkSeedOff, "Offset seed (+1) per window");

        // Latent Upscale section
        const upDiv = document.createElement("div");
        upDiv.className = "h3cc-b-div";
        const chkUp = makeBridgeCheckbox(wEnUp);
        const numUpScale = makeBridgeNumber(wUpScale, { min: 1.0, max: 4.0, step: 0.1, decimals: 1, fallback: 1.5 });
        const numUpSteps = makeBridgeNumber(wUpSteps, { min: 1, max: 50, step: 1, decimals: 0, fallback: 3 });
        const numUpDen = makeBridgeNumber(wUpDenoise, { min: 0.05, max: 1.0, step: 0.05, decimals: 2, fallback: 0.30 });

        chkUp.addEventListener("change", () => {
            syncLinkedInputsAndControls();
            autoFitPass2WindowIfNeeded();
            syncLinkedInputsAndControls();
            rebuildWindows(true);
        });

        const chkStripP2 = makeBridgeCheckbox(wStripRefsP2);
        const chkDiskCache = makeBridgeCheckbox(wDiskCache);

        const rUpEn = makeBridgeRow("Latent Upscale", chkUp, "Enable 2nd-pass Latent Upscale (skipped if model unconnected)");
        const rUpScale = makeBridgeRow("Upscale Scale", numUpScale.box, "Resolution multiplier for 2nd-pass upscale");
        const rUpSteps = makeBridgeRow("Upscale Steps", numUpSteps.box, "2nd-pass sampling steps");
        const rUpDen = makeBridgeRow("Upscale Denoise", numUpDen.box, "2nd-pass denoise strength");
        const rStripP2 = makeBridgeRow("Strip Refs P2", chkStripP2, "Remove minimax_refs from Pass 2 conditioning to accelerate high-res refinement (safe at low denoise 0.25-0.35)");
        const rDiskCache = makeBridgeRow("Disk Cond Cache", chkDiskCache, "Persist Conditioning & Ref2VA cache to ComfyUI/user/h3cc_cache/cond_cache across restarts & crashes");

        // Optional CodecOPSD Bridge section (auto-disabled if official ComfyUI-CodecOPSD is not installed)
        const opsdDiv = document.createElement("div");
        opsdDiv.className = "h3cc-b-div";
        const chkOpsd = makeBridgeCheckbox(wEnOpsd);
        const selOpsdLora = document.createElement("select");
        selOpsdLora.className = "h3cc-b-sel";
        selOpsdLora.addEventListener("change", () => {
            commitWidget(wOpsdLora, selOpsdLora.value);
            syncAioControls?.();
        });
        const populateOpsdLoraOptions = (loras, defaultLora) => {
            const curVal = String(wOpsdLora?.value ?? "").trim();
            selOpsdLora.innerHTML = "";
            const optNone = document.createElement("option");
            optNone.value = "";
            optNone.textContent = loras.length > 0 ? "(auto detect)" : "(not installed)";
            selOpsdLora.appendChild(optNone);
            const seen = new Set([""]);
            for (const item of loras) {
                const s = String(item);
                if (seen.has(s)) continue;
                seen.add(s);
                const o = document.createElement("option");
                o.value = s;
                o.textContent = s;
                selOpsdLora.appendChild(o);
            }
            if (curVal && !seen.has(curVal)) {
                const o = document.createElement("option");
                o.value = curVal;
                o.textContent = curVal;
                selOpsdLora.appendChild(o);
            }
            if (!curVal && defaultLora && _h3ccOpsdStatus.available) {
                commitWidget(wOpsdLora, defaultLora);
                selOpsdLora.value = defaultLora;
            } else {
                selOpsdLora.value = curVal;
            }
        };
        populateOpsdLoraOptions(_h3ccOpsdStatus.loras, _h3ccOpsdStatus.default_lora);

        const rOpsdEn = makeBridgeRow("CodecOPSD", chkOpsd, "Optional bridge to official ComfyUI-CodecOPSD (install Kiteretsu77/CodecOPSD to enable)");
        const rOpsdLora = makeBridgeRow("OPSD LoRA", selOpsdLora, "CodecOPSD LoRA file (e.g. codecopsd_minimax_h3_ref2va_v1.5.safetensors, lora_scope=auto) for Pass 1");

        fetchCodecOpsdStatusOnce((st) => {
            populateOpsdLoraOptions(st.loras, st.default_lora);
            syncAioControls?.();
        });

        // Deflicker & Tiled Decode section
        const defDiv = document.createElement("div");
        defDiv.className = "h3cc-b-div";
        const chkDef = makeBridgeCheckbox(wEnDef);
        const numDefStr = makeBridgeNumber(wDefStr, { min: 0.0, max: 1.0, step: 0.05, decimals: 2, fallback: 1.0 });
        const selDefDir = makeBridgeSelect(wDefDir, ["bidirectional", "forward", "backward"]);
        const chkTiled = makeBridgeCheckbox(wTiledDec);

        const rDefEn = makeBridgeRow("Deflicker", chkDef, "Enable VideoDeflicker (skipped if optical_flow_model unconnected)");
        const rDefStr = makeBridgeRow("Deflicker Str", numDefStr.box, "VideoDeflicker strength");
        const rDefDir = makeBridgeRow("Deflicker Dir", selDefDir, "VideoDeflicker direction");
        const rTiled = makeBridgeRow("Tiled Decode", chkTiled, "Enable Tiled VAE Decode (lower VRAM)");

        // Audio 1 (reference / driven) section — always visible, greyed out when ref_audio_1 is unconnected
        const audDiv = document.createElement("div");
        audDiv.className = "h3cc-b-div";
        const selAudMode = makeBridgeSelect(wAudioMode, ["reference", "driven"]);
        const numAudStr = makeBridgeNumber(wAudioStr, { min: 0.0, max: 1.0, step: 0.05, decimals: 2, fallback: 1.0 });
        const numAudStrBtns = Array.from(numAudStr.box.querySelectorAll("button"));

        const rAudMode = makeBridgeRow("Audio 1 Mode", selAudMode, "When ref_audio_1 is connected: 'reference' (Ref2VA conditioning) or 'driven' (encode into audio latent)");
        const rAudStr = makeBridgeRow("Audio Driven Str", numAudStr.box, "In 'driven' mode, audio latent lock strength (1.00 = exact driven audio)");

        // Window-Level Resume Checkpoint section (Toggle mode, auto-cleared on completion)
        let resumeMeta = null;
        const resDiv = document.createElement("div");
        resDiv.className = "h3cc-b-div";

        const chkResume = document.createElement("input");
        chkResume.type = "checkbox";
        chkResume.className = "h3cc-b-chk";
        chkResume.checked = Boolean(state.resumeEnabled);
        chkResume.addEventListener("pointerdown", (e) => e.stopPropagation());
        chkResume.addEventListener("change", (e) => {
            e.stopPropagation();
            state.resumeEnabled = Boolean(chkResume.checked);
            saveState();
            syncAioControls?.();
        });

        const selResumeFrom = document.createElement("select");
        selResumeFrom.className = "h3cc-b-sel";
        selResumeFrom.addEventListener("change", () => {
            state.resumeFrom = String(selResumeFrom.value || "auto");
            saveState();
            syncAioControls?.();
        });

        const rResumeEn = makeBridgeRow("Resume", chkResume, "Resume from saved window checkpoint (auto-disabled & deleted after full completion)");
        const rResumeFrom = makeBridgeRow("Resume From", selResumeFrom, "Choose Auto (next window) or rewind to an earlier window / Pass 2 start");

        const resumeInfoBar = document.createElement("div");
        resumeInfoBar.className = "h3cc-b-resume-bar";
        const resumeInfoTxt = document.createElement("span");
        resumeInfoTxt.className = "h3cc-b-resume-info";
        const resumeActions = document.createElement("div");
        resumeActions.className = "h3cc-b-resume-actions";

        const btnResumePreview = document.createElement("button");
        btnResumePreview.type = "button";
        btnResumePreview.className = "h3cc-b-resume-preview";
        btnResumePreview.textContent = "Preview";
        btnResumePreview.title = "Decode & play completed checkpoint in the Preview panel above (TAEH3 / Latent2RGB + Audio VAE)";
        btnResumePreview.addEventListener("pointerdown", (e) => e.stopPropagation());
        btnResumePreview.addEventListener("click", (e) => {
            e.stopPropagation();
            loadResumePreviewInline?.();
        });

        let resumePreviewScope = "latest";
        let lastWinBarKey = "";

        loadResumePreviewInline = async (reqScope = null) => {
            if (isDecodingResumePreview || !resumeMeta) return;
            if (reqScope != null) {
                resumePreviewScope = String(reqScope);
            }
            if (!state.previewOpen) {
                state.previewOpen = true;
                pushPreviewState?.(true);
                saveState();
            }
            const nidStr = String(node.id ?? "");
            isDecodingResumePreview = true;
            syncPreviewCardUI?.();
            try {
                const resp = await api.fetchApi("/h3_context_chain/resume_preview", {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({ node_id: nidStr, scope: resumePreviewScope }),
                });
                const data = await resp.json();
                if (!resp.ok || !data?.ok) {
                    const errMsg = data?.error || `HTTP ${resp.status}`;
                    setStatusUI(`Preview err: ${errMsg}`, 0, "error");
                } else {
                    resumePreviewInfo = data;
                    if (data.scope) resumePreviewScope = String(data.scope);
                    previewFps = Number(data.fps || FPS) || FPS;
                    const scParam = encodeURIComponent(String(data.scope || "all"));
                    const url = api.apiURL(
                        `/h3_context_chain/resume_preview_file?node_id=${encodeURIComponent(nidStr)}&scope=${scParam}&t=${Date.now()}`
                    );
                    pVideo.src = url;
                    syncPreviewAudioPrefsToVideo?.();
                    previewMode = "resume";
                    updateVideoTimeReadout();
                    pVideo.play().catch(() => {
                        armSuppressAudioPrefSave(350);
                        try {
                            pVideo.muted = true;
                        } catch (_) {}
                        updateAudioControlsVisual(true, state.previewVolume);
                        pVideo.play().catch(() => {});
                    });
                }
            } catch (err) {
                setStatusUI(`Preview err: ${err?.message || err}`, 0, "error");
            } finally {
                isDecodingResumePreview = false;
                syncPreviewCardUI?.();
            }
        };

        syncPreviewCardUI = () => {
            const isOpen = Boolean(state.previewOpen);
            const is12fps = normalizePreviewFpsMode(state.previewFpsMode) === "12fps";
            previewCardEl.classList.toggle("is-collapsed", !isOpen);
            pToggleBtn.textContent = isOpen ? "Hide" : "Show";
            pFpsBtn.classList.toggle("is-12fps", is12fps);
            pFpsBtn.textContent = is12fps ? "12fps" : "Fast";
            pFpsBtn.title = is12fps
                ? "Live Preview: Smooth 12fps (chunked TAEH3, takes effect on next step). Click to switch back to Fast (~5fps)."
                : "Live Preview: Fast default (~5fps, lowest overhead). Click to switch to smooth 12fps (takes effect on next step).";
            pStage.style.height = `${Math.round(state.previewH || DEFAULT_PREV_H)}px`;

            const p1FuseVal = String(wFuse?.value ?? "chained-ccw");
            const canLoadResume = !isSelfExecuting && p1FuseVal === "chained-ccw" && Boolean(resumeMeta);

            pLoadBtn.classList.toggle("visible", canLoadResume);

            // Render per-window selector buttons (W1, W2, ..., All) for Resume checkpoint preview
            pWinBar.classList.toggle("visible", isOpen && canLoadResume);
            if (isOpen && canLoadResume && resumeMeta) {
                const isP2Stage = String(resumeMeta.stage || "") === "pass2_ccw";
                const doneCnt = Math.max(1, Number(isP2Stage ? (resumeMeta.p2_completed || 1) : (resumeMeta.p1_completed || 1)));
                const totCnt = Math.max(doneCnt, Number(isP2Stage ? (resumeMeta.p2_total || doneCnt) : (resumeMeta.p1_total || doneCnt)));
                const activeScope = resumePreviewInfo?.scope || (resumePreviewScope === "latest" ? `w${doneCnt}` : resumePreviewScope);
                const wbKey = `${isP2Stage ? "p2" : "p1"}|${doneCnt}|${totCnt}|${activeScope}|${isDecodingResumePreview ? 1 : 0}`;
                if (wbKey !== lastWinBarKey) {
                    lastWinBarKey = wbKey;
                    pWinBar.innerHTML = "";
                    const pTag = isP2Stage ? "P2 " : "";
                    for (let k = 1; k <= doneCnt; k++) {
                        const sc = `w${k}`;
                        const btn = document.createElement("button");
                        btn.type = "button";
                        btn.className = "h3cc-prev-wbtn" + (activeScope === sc ? " active" : "");
                        btn.textContent = `${pTag}W${k}`;
                        btn.disabled = isDecodingResumePreview;
                        btn.title = `Preview ${pTag}Window #${k} only`;
                        btn.addEventListener("pointerdown", (e) => e.stopPropagation());
                        btn.addEventListener("click", (e) => {
                            e.stopPropagation();
                            loadResumePreviewInline?.(sc);
                        });
                        pWinBar.appendChild(btn);
                    }
                    if (doneCnt >= 2) {
                        const btnAll = document.createElement("button");
                        btnAll.type = "button";
                        btnAll.className = "h3cc-prev-wbtn" + (activeScope === "all" ? " active" : "");
                        btnAll.textContent = `All (1–${doneCnt})`;
                        btnAll.disabled = isDecodingResumePreview;
                        btnAll.title = `Preview all completed windows (W1–W${doneCnt})`;
                        btnAll.addEventListener("pointerdown", (e) => e.stopPropagation());
                        btnAll.addEventListener("click", (e) => {
                            e.stopPropagation();
                            loadResumePreviewInline?.("all");
                        });
                        pWinBar.appendChild(btnAll);
                    }
                }
            }
            pLoadBtn.disabled = isDecodingResumePreview;
            pLoadBtn.textContent = isDecodingResumePreview
                ? "Decoding..."
                : previewMode === "resume"
                    ? "↻ Resume"
                    : "▶ Resume";

            btnResumePreview.disabled = isDecodingResumePreview;
            btnResumePreview.textContent = isDecodingResumePreview ? "Decoding..." : "Preview";

            const hasVideoPlayer =
                (previewMode === "live_video" && Boolean(liveVideoInfo)) ||
                (previewMode === "resume" && Boolean(resumePreviewInfo));
            pLiveImg.classList.toggle("visible", previewMode === "live_img" && livePrevHasImage);
            pVideo.classList.toggle("visible", hasVideoPlayer);
            pControls.classList.toggle("visible", isOpen && hasVideoPlayer);

            const isEmptyView =
                (previewMode === "empty") ||
                (previewMode === "live_img" && !livePrevHasImage) ||
                (previewMode === "live_video" && !liveVideoInfo) ||
                (previewMode === "resume" && !resumePreviewInfo);
            pEmpty.classList.toggle("hidden", !isEmptyView);
            pEmptyCta.classList.toggle("visible", isEmptyView && canLoadResume);
            pEmptyCta.disabled = isDecodingResumePreview;
            if (isEmptyView && canLoadResume) {
                const st = String(resumeMeta?.stage || "");
                const stLabel = st === "pass1_ccw"
                    ? `P1 W${resumeMeta.p1_completed}/${resumeMeta.p1_total}`
                    : st === "pass1_done"
                        ? `P1 Done (${resumeMeta.p1_total}W)`
                        : `P2 W${resumeMeta.p2_completed}/${resumeMeta.p2_total}`;
                pEmptyTxt.textContent = `Saved checkpoint: ${stLabel}`;
                pEmptyCta.textContent = isDecodingResumePreview ? "Decoding..." : "▶ Preview Saved Video & Audio";
            } else {
                pEmptyTxt.textContent = "Live sampling preview / Resume playback";
            }

            pBadge.className = "h3cc-prev-badge";
            if (!isOpen) {
                pBadge.textContent = isSelfExecuting ? "Off (Hidden)" : "Hidden";
            } else if (isDecodingResumePreview) {
                pBadge.classList.add("live");
                pBadge.textContent = "Decoding TAEH3 / Audio...";
            } else if (isSelfExecuting && waitingNextLiveStep) {
                pBadge.classList.add("live");
                pBadge.textContent = "LIVE (Next step...)";
            } else if (previewMode === "live_video" && liveVideoInfo) {
                const lv = liveVideoInfo;
                const stLbl = lv.label ? `${lv.label} ` : "";
                const stepStr = lv.step && lv.total_steps ? `${lv.step}/${lv.total_steps}` : "";
                const decTxt = lv.decoder || "Latent2RGB";
                const audTxt = lv.has_audio ? " + Audio" : "";
                pBadge.classList.add(isSelfExecuting ? "live" : (lv.has_audio ? "resume" : "resume-noaudio"));
                pBadge.textContent = `${isSelfExecuting ? "LIVE" : "DONE"} ${stLbl}${stepStr} • ${decTxt}${audTxt}`.trim();
                const msTxt = lv.elapsed_ms ? ` • ${lv.elapsed_ms}ms` : "";
                pHintEl.textContent = `${Number(lv.duration_sec || 0).toFixed(2)}s (${lv.frames || 0}f)${msTxt}`;
            } else if (previewMode === "live_img" && isSelfExecuting) {
                pBadge.classList.add("live");
                pBadge.textContent = "LIVE Sampling";
            } else if (previewMode === "resume" && resumePreviewInfo) {
                const decTxt = resumePreviewInfo.video_decoder || "Latent2RGB";
                pBadge.classList.add(resumePreviewInfo.has_audio ? "resume" : "resume-noaudio");
                pBadge.textContent = `${resumePreviewInfo.stage_label || "Resume"} • ${decTxt}${resumePreviewInfo.has_audio ? " + Audio" : ""}`;
                pHintEl.textContent = resumePreviewInfo.used_taeh3
                    ? `TAEH3 • ${Number(resumePreviewInfo.duration_sec || 0).toFixed(2)}s (${resumePreviewInfo.frames || 0}f)`
                    : `Latent2RGB • ${Number(resumePreviewInfo.duration_sec || 0).toFixed(2)}s (taeh3.safetensors in vae_approx for HD)`;
            } else if (previewMode === "live_img" && livePrevHasImage) {
                pBadge.textContent = canLoadResume ? "Last Frame (Resume Ready)" : "Last Frame";
            } else if (canLoadResume) {
                pBadge.classList.add("resume-noaudio");
                pBadge.textContent = "Resume Ready";
            } else {
                pBadge.textContent = "Idle";
            }
        };

        const btnResumeClear = document.createElement("button");
        btnResumeClear.type = "button";
        btnResumeClear.className = "h3cc-b-resume-clear";
        btnResumeClear.textContent = "Clear";
        btnResumeClear.title = "Delete saved resume checkpoint for this node";
        btnResumeClear.addEventListener("pointerdown", (e) => e.stopPropagation());
        btnResumeClear.addEventListener("click", async (e) => {
            e.stopPropagation();
            try {
                await api.fetchApi("/h3_context_chain/resume_clear", {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({ node_id: String(node.id ?? "") }),
                });
            } catch (_) {}
            resumeMeta = null;
            state.resumeEnabled = false;
            state.resumeFrom = "auto";
            clearResumePreviewMedia?.(true);
            saveState();
            syncAioControls?.();
        });
        resumeActions.append(btnResumePreview, btnResumeClear);
        resumeInfoBar.append(resumeInfoTxt, resumeActions);

        const rebuildResumeFromOptions = (meta) => {
            const curVal = String(state.resumeFrom || "auto");
            selResumeFrom.innerHTML = "";
            const addOpt = (v, label) => {
                const o = document.createElement("option");
                o.value = v;
                o.textContent = label;
                selResumeFrom.appendChild(o);
            };
            if (!meta) {
                addOpt("auto", "(no checkpoint)");
                selResumeFrom.value = "auto";
                return;
            }
            const stage = String(meta.stage || "");
            const p1Done = Math.max(0, Number(meta.p1_completed || 0));
            const p1Tot = Math.max(1, Number(meta.p1_total || 1));
            const p2Done = Math.max(0, Number(meta.p2_completed || 0));
            const p2Tot = Math.max(0, Number(meta.p2_total || 0));

            let autoLabel = "Auto (Next)";
            if (stage === "pass1_ccw") {
                autoLabel = `Auto (P1 W${Math.min(p1Tot, p1Done + 1)}/${p1Tot})`;
            } else if (stage === "pass1_done") {
                autoLabel = "Auto (Pass 2)";
            } else if (stage === "pass2_ccw" && p2Tot > 0) {
                autoLabel = `Auto (P2 W${Math.min(p2Tot, p2Done + 1)}/${p2Tot})`;
            }
            addOpt("auto", autoLabel);

            const validVals = new Set(["auto"]);
            const maxRewindW = Math.min(p1Tot, p1Done + 1);
            for (let k = 2; k <= maxRewindW; k++) {
                const val = `p1_w${k}`;
                addOpt(val, `Rewind -> P1 W${k}/${p1Tot}`);
                validVals.add(val);
            }
            if (stage === "pass1_done" || stage === "pass2_ccw") {
                addOpt("pass2", "Pass 2 (Start)");
                validVals.add("pass2");
            }
            if (validVals.has(curVal)) {
                selResumeFrom.value = curVal;
            } else {
                state.resumeFrom = "auto";
                selResumeFrom.value = "auto";
            }
        };

        applyResumeMeta = (meta, resetToggle = false) => {
            resumeMeta = meta && typeof meta === "object" ? meta : null;
            if (!resumeMeta || resetToggle) {
                if (state.resumeEnabled) {
                    state.resumeEnabled = false;
                }
                if (resetToggle || !resumeMeta) {
                    state.resumeFrom = "auto";
                }
                saveState();
            }
            if (!resumeMeta) {
                clearResumePreviewMedia?.(true);
            }
            rebuildResumeFromOptions(resumeMeta);
            syncAioControls?.();
        };

        refreshResumeStatus = async () => {
            if (node?.id == null) return;
            try {
                const resp = await api.fetchApi(`/h3_context_chain/resume_status?node_id=${encodeURIComponent(String(node.id))}`);
                if (resp && resp.ok) {
                    const data = await resp.json();
                    applyResumeMeta(data?.exists ? data.meta : null, false);
                }
            } catch (_) {}
        };

        bBody.append(
            rSampler, rSched,
            rSteps, rSeed,
            ccwDiv, rAnchorV, rAnchorA, rAudFade, rSeedOff,
            audDiv, rAudMode, rAudStr,
            upDiv, rUpEn, rUpScale, rUpSteps, rUpDen, rStripP2, rDiskCache,
            opsdDiv, rOpsdEn, rOpsdLora,
            resDiv, rResumeEn, rResumeFrom, resumeInfoBar,
            defDiv, rDefEn, rDefStr, rDefDir, rTiled
        );
        bridgeCardEl.append(bHead, bBody);

        syncAioControls = () => {
            const isCompact = Boolean(state.samplerCompact);
            bridgeCardEl.classList.toggle("is-compact", isCompact);
            bCompactBtn.textContent = isCompact ? "Expand" : "Compact";

            if (wSampler?.value != null) selSampler.value = String(wSampler.value);
            if (wSched?.value != null) selSched.value = String(wSched.value);
            if (document.activeElement !== numSteps.inp) numSteps.inp.value = numSteps.fmt(Number(wSteps?.value ?? 8));
            if (document.activeElement !== inpSeed) inpSeed.value = String(Math.floor(Number(wSeed?.value ?? 0)));

            const isRand = (state.seedMode || "randomize") === "randomize";
            btnSeedShuffle.classList.toggle("rand", isRand);
            btnSeedShuffle.title = isRand
                ? "Auto-randomize ON (click to fix seed, Shift+click to roll now)"
                : "Seed Fixed (click to enable auto-randomize, Shift+click to roll now)";

            const upOn = Boolean(wEnUp?.value);
            const p1FuseVal = String(wFuse?.value ?? "chained-ccw");
            const rawUpFuseVal = String(wUpFuse?.value ?? "same");
            const effP2FuseVal = rawUpFuseVal === "same" ? p1FuseVal : rawUpFuseVal;
            const isCcw = p1FuseVal === "chained-ccw" || (upOn && effP2FuseVal === "chained-ccw");
            for (const el of [ccwDiv, rAnchorV, rAnchorA, rAudFade, rSeedOff]) {
                el.style.display = isCcw ? "" : "none";
            }
            if (document.activeElement !== numAnchorV.inp) numAnchorV.inp.value = numAnchorV.fmt(Number(wAnchorV?.value ?? 1.0));
            if (document.activeElement !== numAnchorA.inp) numAnchorA.inp.value = numAnchorA.fmt(Number(wAnchorA?.value ?? 1.0));
            if (document.activeElement !== numAudFade.inp) numAudFade.inp.value = numAudFade.fmt(Number(wAudFade?.value ?? 2));
            chkSeedOff.checked = Boolean(wSeedOff?.value);

            chkUp.checked = upOn;
            for (const el of [rUpScale, rUpSteps, rUpDen, rStripP2]) el.classList.toggle("dimmed", !upOn);
            chkStripP2.checked = Boolean(wStripRefsP2?.value);
            chkDiskCache.checked = Boolean(wDiskCache?.value);
            if (document.activeElement !== numUpScale.inp) numUpScale.inp.value = numUpScale.fmt(Number(wUpScale?.value ?? 1.5));
            if (document.activeElement !== numUpSteps.inp) numUpSteps.inp.value = numUpSteps.fmt(Number(wUpSteps?.value ?? 3));
            if (document.activeElement !== numUpDen.inp) numUpDen.inp.value = numUpDen.fmt(Number(wUpDenoise?.value ?? 0.30));

            const opsdAvail = Boolean(_h3ccOpsdStatus.available);
            const opsdUsable = opsdAvail;
            const opsdOn = opsdUsable && Boolean(wEnOpsd?.value);
            chkOpsd.checked = opsdOn;
            chkOpsd.disabled = !opsdUsable;
            rOpsdEn.classList.toggle("disabled", !opsdUsable);
            rOpsdEn.title = !opsdAvail
                ? "Official ComfyUI-CodecOPSD not detected (install Kiteretsu77/CodecOPSD to enable)"
                : p1FuseVal === "chained-ccw"
                    ? "Enable optional ComfyUI-CodecOPSD bridge for Pass 1 (V1.5 LoRA recommended; best with ref_video, turn OFF if image-only reference drift occurs)"
                    : "Enable optional ComfyUI-CodecOPSD bridge for faster Ref2VA Pass 1 denoising (V1.5 LoRA recommended)";
            const opsdLoraDisabled = !opsdUsable || !opsdOn;
            selOpsdLora.disabled = opsdLoraDisabled;
            rOpsdLora.classList.toggle("disabled", !opsdUsable);
            rOpsdLora.classList.toggle("dimmed", opsdUsable && !opsdOn);
            if (wOpsdLora?.value != null && selOpsdLora.value !== String(wOpsdLora.value)) {
                selOpsdLora.value = String(wOpsdLora.value);
            }

            const defOn = Boolean(wEnDef?.value);
            chkDef.checked = defOn;
            for (const el of [rDefStr, rDefDir]) el.classList.toggle("dimmed", !defOn);
            if (document.activeElement !== numDefStr.inp) numDefStr.inp.value = numDefStr.fmt(Number(wDefStr?.value ?? 1.0));
            if (wDefDir?.value != null) selDefDir.value = String(wDefDir.value);
            chkTiled.checked = Boolean(wTiledDec?.value);

            const refAud1Linked = isInputConnected(node, "ref_audio_1");
            if (wAudioMode?.value != null) selAudMode.value = String(wAudioMode.value);
            if (document.activeElement !== numAudStr.inp) numAudStr.inp.value = numAudStr.fmt(Number(wAudioStr?.value ?? 1.0));
            const isDrivenMode = String(wAudioMode?.value ?? "reference") === "driven";

            rAudMode.classList.toggle("disabled", !refAud1Linked);
            selAudMode.disabled = !refAud1Linked;

            const audStrDisabled = !refAud1Linked || !isDrivenMode;
            rAudStr.classList.toggle("disabled", !refAud1Linked);
            rAudStr.classList.toggle("dimmed", refAud1Linked && !isDrivenMode);
            numAudStr.inp.disabled = audStrDisabled;
            for (const btn of numAudStrBtns) {
                btn.disabled = audStrDisabled;
            }

            const isP1Ccw = p1FuseVal === "chained-ccw";
            const hasResumeCkpt = Boolean(resumeMeta);
            const resumeUsable = isP1Ccw && hasResumeCkpt;
            const resumeOn = resumeUsable && Boolean(state.resumeEnabled);
            chkResume.checked = resumeOn;
            chkResume.disabled = !resumeUsable;
            rResumeEn.classList.toggle("disabled", !resumeUsable);
            rResumeEn.title = !isP1Ccw
                ? "Resume is only available when Fuse = chained-ccw"
                : !hasResumeCkpt
                    ? "No saved checkpoint yet (auto-saved after each completed Pass 1 CCW window)"
                    : "Resume from saved window checkpoint (auto-disabled & deleted after full completion)";
            selResumeFrom.disabled = !resumeUsable || !resumeOn;
            rResumeFrom.classList.toggle("disabled", !resumeUsable);
            rResumeFrom.classList.toggle("dimmed", resumeUsable && !resumeOn);
            resumeInfoBar.classList.toggle("visible", isP1Ccw && hasResumeCkpt);
            if (hasResumeCkpt) {
                const st = String(resumeMeta.stage || "");
                const p1d = Number(resumeMeta.p1_completed || 0);
                const p1t = Number(resumeMeta.p1_total || 0);
                const p2d = Number(resumeMeta.p2_completed || 0);
                const p2t = Number(resumeMeta.p2_total || 0);
                const dimStr = st === "pass2_ccw" && resumeMeta.up_w
                    ? `${resumeMeta.up_w}×${resumeMeta.up_h}`
                    : `${resumeMeta.w_px || "?"}×${resumeMeta.h_px || "?"}`;
                const stTxt = st === "pass1_ccw"
                    ? `P1 W${p1d}/${p1t}`
                    : st === "pass1_done"
                        ? `P1 Done (${p1t}W)`
                        : `P2 W${p2d}/${p2t}`;
                resumeInfoTxt.textContent = `Saved: ${stTxt} • ${dimStr} • ${resumeMeta.aligned_frames || "?"}f`;
            }

            const parts = [
                `${selSampler.value}/${selSched.value}`,
                `${Math.round(Number(wSteps?.value ?? 8))}st`,
                ...(resumeOn ? ["Resume"] : []),
                ...(refAud1Linked && isDrivenMode ? [`Aud:Driven(${Number(wAudioStr?.value ?? 1.0).toFixed(2)})`] : []),
                ...(opsdOn ? ["OPSD"] : []),
                ...(Boolean(wDiskCache?.value) ? ["DiskCache"] : []),
                upOn ? `Up ${Number(wUpScale?.value ?? 1.5).toFixed(1)}x${rawUpFuseVal !== "same" ? ` (${rawUpFuseVal})` : ""}` : "Up OFF",
                defOn ? `Def ${Number(wDefStr?.value ?? 1.0).toFixed(2)}` : "Def OFF",
            ];
            bSummary.textContent = parts.join(" • ");
            syncPreviewCardUI?.();
        };
    }

    // --- Interactive Overlap Timeline ---
    const timelineEl = document.createElement("div");
    timelineEl.className = "h3cc-timeline";

    // --- Tail-Overlap Fit Suggestion Bar (auto-shown when last window pulls back) ---
    const fitBarEl = document.createElement("div");
    fitBarEl.className = "h3cc-fitbar";
    const fitLabelEl = document.createElement("span");
    fitLabelEl.className = "h3cc-fit-label";
    const fitChipsEl = document.createElement("div");
    fitChipsEl.className = "h3cc-fit-chips";
    fitBarEl.append(fitLabelEl, fitChipsEl);

    // --- Timeline Bottom Resize Handle ---
    const tlHandle = document.createElement("div");
    tlHandle.className = "h3cc-tl-resize-handle";
    tlHandle.title = "Drag up/down to resize timeline height";
    const tlGrip = document.createElement("div");
    tlGrip.className = "h3cc-resize-grip";
    tlHandle.appendChild(tlGrip);

    // --- Helper: Create Per-Prompt Vertical Resize Guide Handle ---
    const createCardResizeHandle = (textareaEl, getH, setH) => {
        const handle = document.createElement("div");
        handle.className = "h3cc-card-resize-handle";
        handle.title = "Drag up/down to resize this prompt box (double-click to reset)";
        const grip = document.createElement("div");
        grip.className = "h3cc-resize-grip";
        handle.appendChild(grip);

        attachVerticalResizeHandle(handle, {
            onDelta: (dy) => {
                const next = clampNum(getH() + dy, MIN_CARD_TA_H, MAX_CARD_TA_H, DEFAULT_CARD_TA_H);
                setH(next);
                textareaEl.style.height = `${Math.round(next)}px`;
            },
            onEnd: () => saveState(),
        });

        handle.addEventListener("dblclick", (e) => {
            e.stopPropagation();
            setH(DEFAULT_CARD_TA_H);
            textareaEl.style.height = `${DEFAULT_CARD_TA_H}px`;
            saveState();
        });

        return handle;
    };

    // --- Prompt Scroll Area ---
    const promptFrame = document.createElement("div");
    promptFrame.className = "h3cc-prompt-frame";

    const scrollEl = document.createElement("div");
    scrollEl.className = "h3cc-scroll";

    // Global prompt card (with its own vertical resize guide handle)
    const globalCard = document.createElement("div");
    globalCard.className = "h3cc-card global";

    const globalHead = document.createElement("div");
    globalHead.className = "h3cc-card-head";
    const globalTitle = document.createElement("div");
    globalTitle.className = "h3cc-card-title";
    const globalTitleTxt = document.createElement("span");
    globalTitleTxt.textContent = "Global Prompt";
    const globalLinkTag = document.createElement("span");
    globalLinkTag.className = "h3cc-link-tag";
    globalLinkTag.textContent = "prompt_global linked";
    globalLinkTag.style.display = "none";
    globalTitle.append(globalTitleTxt, globalLinkTag);

    const globalClearBtn = document.createElement("button");
    globalClearBtn.type = "button";
    globalClearBtn.className = "h3cc-mini-btn";
    globalClearBtn.textContent = "Clear";
    globalHead.append(globalTitle, globalClearBtn);

    const globalTextarea = document.createElement("textarea");
    globalTextarea.className = "h3cc-textarea";
    globalTextarea.placeholder = "Base style, character (<Picture 1>), lighting, audio mood...";
    globalTextarea.value = state.global;
    globalTextarea.style.height = `${Math.round(state.globalPromptH)}px`;

    globalTextarea.addEventListener("input", () => {
        state.global = globalTextarea.value;
        saveState();
    });
    globalClearBtn.addEventListener("click", (e) => {
        e.stopPropagation();
        state.global = "";
        globalTextarea.value = "";
        saveState();
    });

    const globalResizeHandle = createCardResizeHandle(
        globalTextarea,
        () => state.globalPromptH,
        (v) => { state.globalPromptH = v; }
    );

    globalCard.append(globalHead, globalTextarea, globalResizeHandle);

    const windowsContainer = document.createElement("div");
    windowsContainer.style.cssText = "display:flex;flex-direction:column;gap:6px;";
    scrollEl.append(globalCard, windowsContainer);
    promptFrame.append(scrollEl);

    // --- Footer Hint ---
    const footerEl = document.createElement("div");
    footerEl.className = "h3cc-footer";
    footerEl.innerHTML = isAIO ? "<span>All-in-One: <b>Conditioning → Sampler → Upscale → Decode → Deflicker</b></span><span>Pass-1 Audio Safe</span>" : "<span>Connect <b>model</b> directly (auto H3 Context Windows) or wire ctx_len/ov</span><span>split_conds = True</span>";

    // --- Main Split Container (Left: Params/Preview/Sampler | Right: Window Timeline & Prompts) ---
    const mainSplitEl = document.createElement("div");
    mainSplitEl.className = "h3cc-main";

    const leftColEl = document.createElement("div");
    leftColEl.className = "h3cc-col-left";
    if (bridgeCardEl) {
        leftColEl.append(paramsBox, previewCardEl, bridgeCardEl);
    } else {
        leftColEl.append(paramsBox);
    }

    const colSplitterEl = document.createElement("div");
    colSplitterEl.className = "h3cc-col-splitter";
    colSplitterEl.title = "Drag left/right to resize columns (double-click to reset)";
    const colGripEl = document.createElement("div");
    colGripEl.className = "h3cc-col-grip";
    colSplitterEl.appendChild(colGripEl);

    const rightColEl = document.createElement("div");
    rightColEl.className = "h3cc-col-right";
    rightColEl.append(timelineEl, tlHandle, fitBarEl, promptFrame);

    mainSplitEl.append(leftColEl, colSplitterEl, rightColEl);
    root.append(topBar, statusBar, mainSplitEl, footerEl);

    const applyLayoutUI = () => {
        const isSide = (state.layout || "side") === "side";
        mainSplitEl.classList.toggle("is-side", isSide);
        mainSplitEl.classList.toggle("is-stack", !isSide);
        const pct = clampNum(state.leftColPct, MIN_LEFT_PCT, MAX_LEFT_PCT, DEFAULT_LEFT_PCT);
        leftColEl.style.flexBasis = isSide ? `${pct}%` : "";
        layoutBtn.classList.toggle("is-side", isSide);
        layoutBtn.textContent = isSide ? "⇆ Side" : "⇅ Stack";
    };

    layoutBtn.addEventListener("pointerdown", (e) => e.stopPropagation());
    layoutBtn.addEventListener("mousedown", (e) => e.stopPropagation());
    layoutBtn.addEventListener("click", (e) => {
        e.stopPropagation();
        const nextLayout = (state.layout || "side") === "side" ? "stack" : "side";
        state.layout = nextLayout;
        state.layoutExplicit = true;
        applyLayoutUI();
        const curW = isSizePair(node.size) ? Number(node.size[0]) || DEFAULT_SIDE_W : DEFAULT_SIDE_W;
        const curH = isSizePair(node.size) ? Number(node.size[1]) || DEFAULT_SIDE_H : DEFAULT_SIDE_H;
        if (nextLayout === "side" && curW < 760) {
            const nw = DEFAULT_SIDE_W;
            const nh = Math.max(440, curH);
            state.size = [nw, nh];
            node.setSize([nw, nh]);
        } else if (nextLayout === "stack" && curW > 700) {
            const nw = DEFAULT_W;
            const nh = Math.max(440, curH);
            state.size = [nw, nh];
            node.setSize([nw, nh]);
        }
        saveState();
        ioCtrl.refreshCanvasIfCollapsed();
        node.setDirtyCanvas?.(true, true);
    });

    // Horizontal column splitter drag
    {
        let draggingCol = false;
        let startX = 0;
        let startPct = DEFAULT_LEFT_PCT;
        colSplitterEl.addEventListener("pointerdown", (e) => {
            if (e.button !== 0) return;
            e.preventDefault();
            e.stopPropagation();
            draggingCol = true;
            startX = e.clientX;
            startPct = clampNum(state.leftColPct, MIN_LEFT_PCT, MAX_LEFT_PCT, DEFAULT_LEFT_PCT);
            colSplitterEl.classList.add("active");
            colSplitterEl.setPointerCapture?.(e.pointerId);
        });
        colSplitterEl.addEventListener("pointermove", (e) => {
            if (!draggingCol) return;
            e.preventDefault();
            e.stopPropagation();
            const totalW = Math.max(200, mainSplitEl.getBoundingClientRect().width || mainSplitEl.clientWidth || 800);
            const dx = e.clientX - startX;
            const nextPct = clampNum(startPct + (dx / totalW) * 100, MIN_LEFT_PCT, MAX_LEFT_PCT, DEFAULT_LEFT_PCT);
            state.leftColPct = Math.round(nextPct * 10) / 10;
            leftColEl.style.flexBasis = `${state.leftColPct}%`;
        });
        const finishCol = (e) => {
            if (!draggingCol) return;
            draggingCol = false;
            colSplitterEl.classList.remove("active");
            try { colSplitterEl.releasePointerCapture?.(e.pointerId); } catch (_) {}
            saveState();
        };
        colSplitterEl.addEventListener("pointerup", finishCol);
        colSplitterEl.addEventListener("pointercancel", finishCol);
        colSplitterEl.addEventListener("dblclick", (e) => {
            e.stopPropagation();
            state.leftColPct = DEFAULT_LEFT_PCT;
            applyLayoutUI();
            saveState();
        });
    }

    // Prevent canvas zoom/key hijacking inside interactive areas
    for (const evName of ["wheel", "keydown", "keyup", "keypress"]) {
        root.addEventListener(evName, (e) => {
            if (!e.target) return;
            if (evName === "wheel") {
                if (
                    scrollEl.contains(e.target) ||
                    timelineEl.contains(e.target) ||
                    (leftColEl.contains(e.target) && leftColEl.scrollHeight > leftColEl.clientHeight + 2)
                ) {
                    e.stopPropagation();
                }
                return;
            }
            if (
                e.target.tagName === "TEXTAREA" ||
                e.target.tagName === "INPUT" ||
                e.target.tagName === "SELECT" ||
                scrollEl.contains(e.target) ||
                timelineEl.contains(e.target)
            ) {
                e.stopPropagation();
            }
        });
    }

    // --- Apply Section Heights ---
    const applySectionHeights = () => {
        applyLayoutUI();
        timelineEl.style.height = `${Math.round(state.timelineH)}px`;
        globalTextarea.style.height = `${Math.round(state.globalPromptH)}px`;
    };

    attachVerticalResizeHandle(tlHandle, {
        onDelta: (dy) => {
            state.timelineH = clampNum(state.timelineH + dy, MIN_TL_H, MAX_TL_H, DEFAULT_TL_H);
            applySectionHeights();
        },
        onEnd: () => saveState(),
    });

    // --- Sync Controls + Linked External Inputs ---
    let lastLayoutKey = "";
    const linkedPreview = { duration: null, width: null, height: null, ctxLen: null, overlap: null };
    const windowTextareas = [];
    const windowLinkTags = [];
    const windowCards = [];
    const timelineBars = [];
    let activeEncodingWin = -1;

    const syncLinkedInputsAndControls = () => {
        const durLinked = isInputConnected(node, "duration_in");
        const wLinked = isInputConnected(node, "width_in");
        const hLinked = isInputConnected(node, "height_in");
        const lenLinked = isInputConnected(node, "ctx_len_in");
        const ovLinked = isInputConnected(node, "overlap_in");
        const globalLinked = isInputConnected(node, "prompt_global");

        fldDur.classList.toggle("linked", durLinked);
        fldW.classList.toggle("linked", wLinked);
        fldH.classList.toggle("linked", hLinked);
        fldLen.classList.toggle("linked", lenLinked);
        fldOv.classList.toggle("linked", ovLinked);

        // Read upstream values without clobbering user's own widget values.
        // Priority: live readable upstream -> last executed resolved value -> widget value (never shows "auto").
        if (durLinked) {
            const extDur = tryReadLinkedNumber(node, "duration_in");
            if (extDur !== null) {
                linkedPreview.duration = Number(clampNum(extDur, 0.2, 150.0, 20.0).toFixed(2));
            } else if (linkedPreview.duration === null && state.resolved?.duration !== null) {
                linkedPreview.duration = state.resolved.duration;
            }
        } else {
            linkedPreview.duration = null;
        }

        if (wLinked) {
            const extW = tryReadLinkedNumber(node, "width_in");
            if (extW !== null && extW >= 32) {
                linkedPreview.width = snapMultiple(extW, 32, 32, 4096);
            } else if (linkedPreview.width === null && state.resolved?.width !== null) {
                linkedPreview.width = state.resolved.width;
            }
        } else {
            linkedPreview.width = null;
        }

        if (hLinked) {
            const extH = tryReadLinkedNumber(node, "height_in");
            if (extH !== null && extH >= 32) {
                linkedPreview.height = snapMultiple(extH, 32, 32, 4096);
            } else if (linkedPreview.height === null && state.resolved?.height !== null) {
                linkedPreview.height = state.resolved.height;
            }
        } else {
            linkedPreview.height = null;
        }

        if (lenLinked) {
            const extLen = tryReadLinkedNumber(node, "ctx_len_in");
            if (extLen !== null && extLen >= 5) {
                linkedPreview.ctxLen = alignFrameCount(Math.max(22, Math.round(extLen)));
            } else if (linkedPreview.ctxLen === null && state.resolved?.ctxLen !== null) {
                linkedPreview.ctxLen = state.resolved.ctxLen;
            }
        } else {
            linkedPreview.ctxLen = null;
        }

        if (ovLinked) {
            const extOv = tryReadLinkedNumber(node, "overlap_in");
            if (extOv !== null && extOv >= 1) {
                const effL = lenLinked && linkedPreview.ctxLen !== null
                    ? linkedPreview.ctxLen
                    : alignFrameCount(Math.max(22, Number(wCtxLen?.value ?? 124)));
                const maxOv = Math.max(5, effL - 17);
                linkedPreview.overlap = Math.min(maxOv, alignFrameCount(Math.max(5, Math.round(extOv))));
            } else if (linkedPreview.overlap === null && state.resolved?.overlap !== null) {
                linkedPreview.overlap = state.resolved.overlap;
            }
        } else {
            linkedPreview.overlap = null;
        }

        if (document.activeElement !== inpDur) {
            const showDur = durLinked && linkedPreview.duration !== null
                ? linkedPreview.duration
                : Number(wDur?.value ?? 20.0);
            inpDur.value = Number(showDur).toFixed(1);
        }
        if (document.activeElement !== inpW) {
            const showW = wLinked && linkedPreview.width !== null
                ? linkedPreview.width
                : Math.round(Number(wWidth?.value ?? 1344));
            inpW.value = String(showW);
        }
        if (document.activeElement !== inpH) {
            const showH = hLinked && linkedPreview.height !== null
                ? linkedPreview.height
                : Math.round(Number(wHeight?.value ?? 768));
            inpH.value = String(showH);
        }
        if (document.activeElement !== inpLen) {
            const showLen = lenLinked && linkedPreview.ctxLen !== null
                ? linkedPreview.ctxLen
                : Math.round(Number(wCtxLen?.value ?? 124));
            inpLen.value = String(showLen);
        }
        if (document.activeElement !== inpOv) {
            const showOv = ovLinked && linkedPreview.overlap !== null
                ? linkedPreview.overlap
                : Math.round(Number(wCtxOv?.value ?? 39));
            inpOv.value = String(showOv);
        }
        selRefSize.value = String(wRefSize?.value ?? "match");
        selJoinMode.value = String(wJoinMode?.value ?? "global_then_window");
        if (wFuse?.value != null) selFuse.value = String(wFuse.value);
        if (wUpFuse?.value != null) selUpFuse.value = String(wUpFuse.value);
        updateFreenoiseBtn(wFreenoise?.value ?? true);

        const p1Fuse = String(wFuse?.value ?? "chained-ccw");
        const upEnabled = Boolean(getWidget(node, "enable_latent_upscale")?.value);
        const rawP2Fuse = String(wUpFuse?.value ?? "same");
        const effP2Fuse = rawP2Fuse === "same" ? p1Fuse : rawP2Fuse;

        fldUpFuse.classList.toggle("disabled", !upEnabled);
        selUpFuse.disabled = !upEnabled;

        const p1IsNone = p1Fuse === "none";
        const p2UsesSplit = upEnabled && effP2Fuse !== "none";
        const ctxDisabled = p1IsNone && !p2UsesSplit;
        fldLen.classList.toggle("disabled", ctxDisabled);
        fldOv.classList.toggle("disabled", ctxDisabled);
        inpLen.disabled = ctxDisabled;
        inpOv.disabled = ctxDisabled;
        for (const btn of lenSpinBtns) btn.disabled = ctxDisabled;
        for (const btn of ovSpinBtns) btn.disabled = ctxDisabled;

        const p1UsesNative = !p1IsNone && p1Fuse !== "chained-ccw";
        const p2UsesNative = p2UsesSplit && effP2Fuse !== "chained-ccw";
        const fnDisabled = !p1UsesNative && !p2UsesNative;
        fldFreenoise.classList.toggle("disabled", fnDisabled);
        btnFreenoise.disabled = fnDisabled;

        // Update Global Prompt external-link visual state
        globalCard.classList.toggle("ext-linked", globalLinked);
        globalLinkTag.style.display = globalLinked ? "inline-block" : "none";
        globalTextarea.classList.toggle("ext-disabled", globalLinked);

        // Update Window #1..N external-link visual state
        for (let i = 0; i < windowCards.length; i++) {
            const linked = isInputConnected(node, `prompt_${i + 1}`);
            windowCards[i]?.classList.toggle("ext-linked", linked);
            if (windowLinkTags[i]) windowLinkTags[i].style.display = linked ? "inline-block" : "none";
            windowTextareas[i]?.classList.toggle("ext-disabled", linked);
        }
        syncAioControls?.();
    };

    let lastAutoFitP2Frames = null;

    const autoFitPass2WindowIfNeeded = () => {
        const p1Fuse = String(wFuse?.value ?? selFuse.value ?? "chained-ccw");
        if (p1Fuse !== "none") return false;
        const upOn = Boolean(getWidget(node, "enable_latent_upscale")?.value);
        if (!upOn) return false;
        const rawP2 = String(wUpFuse?.value ?? selUpFuse.value ?? "same");
        const effP2 = rawP2 === "same" ? p1Fuse : rawP2;
        if (effP2 === "none") return false;

        const lenLinked = isInputConnected(node, "ctx_len_in");
        const ovLinked = isInputConnected(node, "overlap_in");
        if (lenLinked || ovLinked) return false;

        const durLinked = isInputConnected(node, "duration_in");
        const dur = durLinked && linkedPreview.duration !== null
            ? linkedPreview.duration
            : Number(wDur?.value ?? 20.0);

        // Anchor auto-fit to standard 124/39 baseline so repeated Dur or Up Fuse changes never drift
        const baseRef = computeH3Windows(dur, 124, 39);
        lastAutoFitP2Frames = baseRef.totalFrames;

        let targetLen = 124;
        let targetOv = 39;
        if (baseRef.totalFrames > 124) {
            if (baseRef.pullbackLat === 0 && baseRef.windows.length >= 2) {
                targetLen = baseRef.ctxLenFrames;
                targetOv = baseRef.ctxOvFrames;
            } else {
                const refOpts = computeFitOptions(baseRef, durLinked, false);
                const refWinOpt = refOpts?.find((o) => o.kind === "window");
                if (refWinOpt) {
                    targetLen = refWinOpt.ctxLenFrames;
                    targetOv = refWinOpt.ctxOvFrames;
                } else {
                    const curBase = computeH3Windows(dur, Number(wCtxLen?.value ?? 124), Number(wCtxOv?.value ?? 39));
                    const curOpts = computeFitOptions(curBase, durLinked, false);
                    const curWinOpt = curOpts?.find((o) => o.kind === "window");
                    if (!curWinOpt) return false;
                    targetLen = curWinOpt.ctxLenFrames;
                    targetOv = curWinOpt.ctxOvFrames;
                }
            }
        }

        if (Number(wCtxLen?.value) !== targetLen || Number(wCtxOv?.value) !== targetOv) {
            inpLen.value = String(targetLen);
            inpOv.value = String(targetOv);
            commitWidget(wCtxLen, targetLen);
            commitWidget(wCtxOv, targetOv);
            return true;
        }
        return false;
    };

    const rebuildWindows = (force = false) => {
        const durLinked = isInputConnected(node, "duration_in");
        const lenLinked = isInputConnected(node, "ctx_len_in");
        const ovLinked = isInputConnected(node, "overlap_in");
        const winLinked = lenLinked || ovLinked;
        const dur = durLinked && linkedPreview.duration !== null
            ? linkedPreview.duration
            : Number(wDur?.value ?? 20.0);
        const isNoneFuse = String(wFuse?.value ?? "chained-ccw") === "none";
        const upEnabledNow = Boolean(getWidget(node, "enable_latent_upscale")?.value);
        const rawP2FuseNow = String(getWidget(node, "upscale_fuse_method")?.value ?? "same");
        const effP2FuseNow = rawP2FuseNow === "same" ? String(wFuse?.value ?? "chained-ccw") : rawP2FuseNow;
        const p2SplitOnNone = isNoneFuse && upEnabledNow && effP2FuseNow !== "none";

        if (p2SplitOnNone && durLinked && !winLinked) {
            const probeFrames = alignFrameCount(Math.max(5, Math.round((Number(dur) || 5) * FPS)));
            if (lastAutoFitP2Frames !== null && lastAutoFitP2Frames !== probeFrames) {
                autoFitPass2WindowIfNeeded();
            } else if (lastAutoFitP2Frames === null) {
                lastAutoFitP2Frames = probeFrames;
            }
        }

        const cLen = lenLinked && linkedPreview.ctxLen !== null
            ? linkedPreview.ctxLen
            : Number(wCtxLen?.value ?? 124);
        const cOv = ovLinked && linkedPreview.overlap !== null
            ? linkedPreview.overlap
            : Number(wCtxOv?.value ?? 39);
        const baseLayout = computeH3Windows(dur, cLen, cOv);
        const layout = isNoneFuse
            ? {
                ...baseLayout,
                pullbackLat: 0,
                tailExtraFrames: 0,
                tailExtraSec: 0,
                windows: [{
                    index: 0,
                    startLat: 0,
                    endLat: baseLayout.totalLat,
                    startRatio: 0,
                    endRatio: 1,
                    startFrame: 0,
                    endFrame: baseLayout.totalFrames,
                    startSec: 0,
                    endSec: baseLayout.totalSec,
                }],
            }
            : baseLayout;

        const key = `${layout.totalFrames}|${layout.ctxLenFrames}|${layout.ctxOvFrames}|${layout.windows.length}|${baseLayout.windows.length}|${baseLayout.pullbackLat}|${durLinked ? 1 : 0}|${winLinked ? 1 : 0}|${isNoneFuse ? 1 : 0}|${p2SplitOnNone ? effP2FuseNow : ""}`;
        if (!force && key === lastLayoutKey) return;
        lastLayoutKey = key;

        while (state.windows.length < layout.windows.length) {
            state.windows.push("");
        }
        while (state.windowHeights.length < layout.windows.length) {
            state.windowHeights.push(DEFAULT_CARD_TA_H);
        }

        if (isNoneFuse) {
            if (p2SplitOnNone) {
                statsEl.textContent = `${layout.totalSec.toFixed(1)}s (${layout.totalFrames}f / ${layout.totalLat} lat) • P1 Single • P2 ${effP2FuseNow} (${layout.ctxLenFrames}/${layout.ctxOvFrames}f)`;
                badgeEl.textContent = `Single / P2 ${baseLayout.windows.length}W`;
            } else {
                statsEl.textContent = `${layout.totalSec.toFixed(1)}s (${layout.totalFrames}f / ${layout.totalLat} lat) • Single Pass (No Chain)`;
                badgeEl.textContent = "Single";
            }
        } else {
            statsEl.textContent = `${layout.totalSec.toFixed(1)}s (${layout.totalFrames}f / ${layout.totalLat} lat) • Win ${layout.ctxLenFrames}f • Ov ${layout.ctxOvFrames}f`;
            badgeEl.textContent = `${layout.windows.length} ${layout.windows.length === 1 ? "Window" : "Windows"}`;
        }

        // Timeline bars
        timelineEl.innerHTML = "";
        timelineBars.length = 0;
        layout.windows.forEach((w) => {
            const row = document.createElement("div");
            row.className = "h3cc-tl-row";
            const bar = document.createElement("div");
            bar.className = "h3cc-tl-bar";
            if (w.index === activeEncodingWin) bar.classList.add("active-win");
            bar.style.left = `${(w.startRatio * 100).toFixed(2)}%`;
            bar.style.width = `${Math.max(5, (w.endRatio - w.startRatio) * 100).toFixed(2)}%`;
            const spanLat = Math.max(1, w.endLat - w.startLat);
            const prevW = w.index > 0 ? layout.windows[w.index - 1] : null;
            const nextW = w.index + 1 < layout.windows.length ? layout.windows[w.index + 1] : null;
            if (prevW && prevW.endLat > w.startLat) {
                const leftOvPct = Math.min(100, ((prevW.endLat - w.startLat) / spanLat) * 100);
                const ovL = document.createElement("span");
                ovL.className = "h3cc-tl-ov";
                ovL.style.left = "0%";
                ovL.style.width = `${leftOvPct.toFixed(2)}%`;
                bar.appendChild(ovL);
            }
            if (nextW && nextW.startLat < w.endLat) {
                const rightOvPct = Math.min(100, ((w.endLat - nextW.startLat) / spanLat) * 100);
                const ovR = document.createElement("span");
                ovR.className = "h3cc-tl-ov";
                ovR.style.right = "0%";
                ovR.style.width = `${rightOvPct.toFixed(2)}%`;
                bar.appendChild(ovR);
            }
            const lbl = document.createElement("span");
            lbl.className = "h3cc-tl-label";
            lbl.textContent = isNoneFuse
                ? `Single (${w.startSec.toFixed(1)}–${w.endSec.toFixed(1)}s)`
                : `W${w.index + 1} (${w.startSec.toFixed(1)}–${w.endSec.toFixed(1)}s)`;
            bar.appendChild(lbl);
            bar.title = `Window #${w.index + 1}: ${w.startSec.toFixed(2)}s – ${w.endSec.toFixed(2)}s (frames ${w.startFrame}–${w.endFrame}, lat ${w.startLat}–${w.endLat})`;
            bar.addEventListener("click", (e) => {
                e.stopPropagation();
                const ta = windowTextareas[w.index];
                if (ta) {
                    ta.scrollIntoView({ behavior: "smooth", block: "nearest" });
                    ta.focus();
                }
            });
            row.appendChild(bar);
            timelineEl.appendChild(row);
            timelineBars.push(bar);
        });

        // Update Tail-Overlap Fit suggestion bar
        const fitTargetLayout = p2SplitOnNone ? baseLayout : layout;
        const fitOptions = computeFitOptions(fitTargetLayout, durLinked, winLinked);
        fitChipsEl.innerHTML = "";
        if (fitOptions && fitOptions.length > 0) {
            fitLabelEl.textContent = p2SplitOnNone
                ? `P2 Tail +${fitTargetLayout.tailExtraSec.toFixed(1)}s (${fitTargetLayout.tailExtraFrames}f):`
                : `Tail +${fitTargetLayout.tailExtraSec.toFixed(1)}s (${fitTargetLayout.tailExtraFrames}f):`;
            for (const opt of fitOptions) {
                const chip = document.createElement("button");
                chip.type = "button";
                chip.className = "h3cc-fit-chip";
                chip.textContent = opt.label;
                chip.title = opt.title;
                chip.addEventListener("pointerdown", (e) => e.stopPropagation());
                chip.addEventListener("click", (e) => {
                    e.stopPropagation();
                    if (opt.kind === "duration") {
                        inpDur.value = opt.durationSec.toFixed(1);
                        commitWidget(wDur, opt.durationSec);
                    } else if (opt.kind === "window") {
                        inpLen.value = String(opt.ctxLenFrames);
                        inpOv.value = String(opt.ctxOvFrames);
                        commitWidget(wCtxLen, opt.ctxLenFrames);
                        commitWidget(wCtxOv, opt.ctxOvFrames);
                    }
                    rebuildWindows(true);
                });
                fitChipsEl.appendChild(chip);
            }
            fitBarEl.classList.add("visible");
        } else {
            fitBarEl.classList.remove("visible");
        }

        // Dynamic window prompt cards
        windowsContainer.innerHTML = "";
        windowTextareas.length = 0;
        windowLinkTags.length = 0;
        windowCards.length = 0;

        layout.windows.forEach((w) => {
            const card = document.createElement("div");
            card.className = "h3cc-card";

            const head = document.createElement("div");
            head.className = "h3cc-card-head";

            const title = document.createElement("div");
            title.className = "h3cc-card-title";
            const lblSpan = document.createElement("span");
            lblSpan.textContent = `Window #${w.index + 1}`;
            const timeTag = document.createElement("span");
            timeTag.className = "h3cc-time-tag";
            timeTag.textContent = `${w.startSec.toFixed(1)}s – ${w.endSec.toFixed(1)}s (${w.startFrame}–${w.endFrame}f)`;
            const linkTag = document.createElement("span");
            linkTag.className = "h3cc-link-tag";
            linkTag.textContent = `prompt_${w.index + 1} linked`;
            linkTag.style.display = "none";
            title.append(lblSpan, timeTag, linkTag);

            const actions = document.createElement("div");
            actions.style.cssText = "display:flex;gap:4px;";

            if (w.index > 0) {
                const copyBtn = document.createElement("button");
                copyBtn.type = "button";
                copyBtn.className = "h3cc-mini-btn";
                copyBtn.textContent = "Copy prev";
                copyBtn.addEventListener("click", (e) => {
                    e.stopPropagation();
                    const prevVal = state.windows[w.index - 1] || "";
                    state.windows[w.index] = prevVal;
                    ta.value = prevVal;
                    saveState();
                });
                actions.appendChild(copyBtn);
            }

            const clearBtn = document.createElement("button");
            clearBtn.type = "button";
            clearBtn.className = "h3cc-mini-btn";
            clearBtn.textContent = "Clear";
            actions.appendChild(clearBtn);

            head.append(title, actions);

            const ta = document.createElement("textarea");
            ta.className = "h3cc-textarea";
            ta.placeholder = `Action / scene progression for Window #${w.index + 1}...`;
            ta.value = state.windows[w.index] || "";
            const initH = clampNum(state.windowHeights[w.index], MIN_CARD_TA_H, MAX_CARD_TA_H, DEFAULT_CARD_TA_H);
            state.windowHeights[w.index] = initH;
            ta.style.height = `${Math.round(initH)}px`;

            ta.addEventListener("input", () => {
                state.windows[w.index] = ta.value;
                saveState();
            });
            clearBtn.addEventListener("click", (e) => {
                e.stopPropagation();
                state.windows[w.index] = "";
                ta.value = "";
                saveState();
            });

            const cardResizeHandle = createCardResizeHandle(
                ta,
                () => state.windowHeights[w.index] ?? DEFAULT_CARD_TA_H,
                (v) => { state.windowHeights[w.index] = v; }
            );

            card.append(head, ta, cardResizeHandle);
            windowsContainer.appendChild(card);
            windowTextareas.push(ta);
            windowLinkTags.push(linkTag);
            windowCards.push(card);
        });

        syncLinkedInputsAndControls();
        saveState();
    };

    // --- Input Bindings + Horizontal Drag ---
    const applyDur = () => {
        const v = Number(clampNum(inpDur.value, 0.2, 150.0, 20.0).toFixed(1));
        inpDur.value = v.toFixed(1);
        commitWidget(wDur, v);
        autoFitPass2WindowIfNeeded();
        rebuildWindows(false);
    };
    const applyW = () => {
        const v = snapMultiple(inpW.value, 32, 32, 4096);
        inpW.value = String(v);
        commitWidget(wWidth, v);
    };
    const applyH = () => {
        const v = snapMultiple(inpH.value, 32, 32, 4096);
        inpH.value = String(v);
        commitWidget(wHeight, v);
    };
    const applyLen = () => {
        const v = snapToH3Grid(inpLen.value, 22);
        inpLen.value = String(v);
        commitWidget(wCtxLen, v);
        const maxOv = Math.max(5, v - 17);
        const curOv = snapToH3Grid(wCtxOv?.value ?? 39, 5);
        if (curOv > maxOv) {
            inpOv.value = String(maxOv);
            commitWidget(wCtxOv, maxOv);
        }
        rebuildWindows(false);
    };
    const applyOv = () => {
        const curLen = snapToH3Grid(wCtxLen?.value ?? 124, 22);
        const maxOv = Math.max(5, curLen - 17);
        const v = Math.min(maxOv, snapToH3Grid(inpOv.value, 5));
        inpOv.value = String(v);
        commitWidget(wCtxOv, v);
        rebuildWindows(false);
    };

    inpDur.addEventListener("change", applyDur);
    inpW.addEventListener("change", applyW);
    inpH.addEventListener("change", applyH);
    inpLen.addEventListener("change", applyLen);
    inpOv.addEventListener("change", applyOv);
    for (const [el, fn] of [[inpDur, applyDur], [inpW, applyW], [inpH, applyH], [inpLen, applyLen], [inpOv, applyOv]]) {
        el.addEventListener("keydown", (e) => {
            if (e.key === "Enter") {
                e.preventDefault();
                e.stopPropagation();
                fn();
                el.blur();
            }
        });
    }

    selRefSize.addEventListener("change", () => commitWidget(wRefSize, selRefSize.value));
    selJoinMode.addEventListener("change", () => commitWidget(wJoinMode, selJoinMode.value));
    selFuse.addEventListener("change", () => {
        commitWidget(wFuse, selFuse.value);
        syncLinkedInputsAndControls();
        autoFitPass2WindowIfNeeded();
        syncLinkedInputsAndControls();
        rebuildWindows(true);
    });
    selUpFuse.addEventListener("change", () => {
        commitWidget(wUpFuse, selUpFuse.value);
        syncLinkedInputsAndControls();
        autoFitPass2WindowIfNeeded();
        syncLinkedInputsAndControls();
        rebuildWindows(true);
    });

    attachHorizontalDragNumber(inpDur, {
        min: 0.2,
        max: 150.0,
        step: 0.5,
        decimals: 1,
        pxPerStep: 8,
        onDragChange: (v) => {
            commitWidget(wDur, v);
            autoFitPass2WindowIfNeeded();
            rebuildWindows(false);
        },
        onDragEnd: applyDur,
    });
    attachHorizontalDragNumber(inpW, {
        min: 32,
        max: 4096,
        step: 32,
        pxPerStep: 8,
        onDragChange: (v) => {
            const s = snapMultiple(v, 32, 32, 4096);
            inpW.value = String(s);
            commitWidget(wWidth, s);
        },
        onDragEnd: applyW,
    });
    attachHorizontalDragNumber(inpH, {
        min: 32,
        max: 4096,
        step: 32,
        pxPerStep: 8,
        onDragChange: (v) => {
            const s = snapMultiple(v, 32, 32, 4096);
            inpH.value = String(s);
            commitWidget(wHeight, s);
        },
        onDragEnd: applyH,
    });
    attachHorizontalDragNumber(inpLen, {
        min: 22,
        max: 1025,
        step: 17,
        pxPerStep: 12,
        onDragChange: (v) => {
            const s = snapToH3Grid(v, 22);
            inpLen.value = String(s);
            commitWidget(wCtxLen, s);
            rebuildWindows(false);
        },
        onDragEnd: applyLen,
    });
    attachHorizontalDragNumber(inpOv, {
        min: 5,
        max: 1008,
        step: 17,
        pxPerStep: 12,
        onDragChange: (v) => {
            const curLen = snapToH3Grid(wCtxLen?.value ?? 124, 22);
            const maxOv = Math.max(5, curLen - 17);
            const s = Math.min(maxOv, snapToH3Grid(v, 5));
            inpOv.value = String(s);
            commitWidget(wCtxOv, s);
            rebuildWindows(false);
        },
        onDragEnd: applyOv,
    });

    // --- Collapsible I/O Controller ---
    const ioCtrl = installCollapsibleIoSlots(node, {
        buttonEl: ioBtn,
        getRoot: () => root,
        getCollapsed: () => Boolean(state.slotsCollapsed),
        setCollapsed: (v) => {
            state.slotsCollapsed = Boolean(v);
        },
        onAfterChange: () => saveState(),
    });

    // --- Add DOM Widget ---
    const domWidget = node.addDOMWidget("h3cc_ui", "H3CC_UI", root, {
        serialize: false,
        hideOnZoom: false,
        getMinHeight: () => MIN_DOM_H,
    });
    if (domWidget) {
        // Keep computeSize constant so LiteGraph (Nodes 1.0) never enters an infinite growth loop
        domWidget.computeSize = () => [MIN_W, MIN_DOM_H];
        domWidget.computeLayoutSize = () => ({
            minWidth: MIN_W,
            minHeight: MIN_DOM_H,
            maxHeight: undefined,
        });

        // In Nodes 1.0 (Canvas), stretch DOM widget height to fill remaining node space.
        // In Nodes 2.0 (Vue), let CSS flex (.lg-node-widget:has(.h3cc-root)) drive height cleanly.
        if (typeof domWidget.draw === "function" && !domWidget.__h3ccDrawWrapped) {
            const origDraw = domWidget.draw;
            domWidget.__h3ccDrawWrapped = true;
            domWidget.draw = function (ctx, targetNode, widgetWidth, y, widgetHeight) {
                if (isVueNodesMode()) {
                    if (this.element && this.element.style && this.element.style.height !== "100%") {
                        this.element.style.height = "100%";
                    }
                    return origDraw.apply(this, arguments);
                }
                const hasSize = isSizePair(targetNode?.size);
                const nodeH = hasSize ? Number(targetNode.size[1]) || 0 : 0;
                const safeY = Number.isFinite(Number(y)) ? Math.max(0, Number(y)) : 0;
                const availH =
                    nodeH > 0
                        ? Math.max(MIN_DOM_H, Math.round(nodeH - safeY - 10))
                        : Math.max(MIN_DOM_H, Math.round(Number(widgetHeight) || MIN_DOM_H));
                this.computedHeight = availH;
                if (this.element && this.element.style) {
                    this.element.style.height = `${availH}px`;
                }
                return origDraw.call(this, ctx, targetNode, widgetWidth, safeY, availH);
            };
        }
    }

    // --- Node Lifecycle Hooks ---
    const prevOnResize = node.onResize;
    node.onResize = function (size) {
        if (isSizePair(size)) {
            state.size = [Math.max(MIN_W, Math.round(size[0])), Math.max(360, Math.round(size[1]))];
            saveState();
        }
        ioCtrl.refreshCanvasIfCollapsed();
        return prevOnResize ? prevOnResize.apply(this, arguments) : undefined;
    };

    const prevOnConnectionsChange = node.onConnectionsChange;
    node.onConnectionsChange = function () {
        const r = prevOnConnectionsChange ? prevOnConnectionsChange.apply(this, arguments) : undefined;
        syncDynamicInputs(node);
        syncLinkedInputsAndControls();
        rebuildWindows(false);
        ioCtrl.updateButton();
        if (state.slotsCollapsed) ioCtrl.applyCollapse(true);
        return r;
    };

    // Reflect resolved external inputs from backend execution (duration_in / width_in / height_in / ctx_len_in / overlap_in)
    const prevOnExecuted = node.onExecuted;
    node.onExecuted = function (message) {
        const r = prevOnExecuted ? prevOnExecuted.apply(this, arguments) : undefined;
        const info = message?.h3cc_resolved?.[0];
        if (info && typeof info === "object") {
            let resolvedChanged = false;
            if (info.from_duration_in && typeof info.duration_sec === "number" && isInputConnected(node, "duration_in")) {
                const d = Number(info.duration_sec.toFixed(2));
                linkedPreview.duration = d;
                state.resolved.duration = d;
                resolvedChanged = true;
            }
            if (typeof info.width === "number" && isInputConnected(node, "width_in")) {
                linkedPreview.width = info.width;
                state.resolved.width = info.width;
                resolvedChanged = true;
            }
            if (typeof info.height === "number" && isInputConnected(node, "height_in")) {
                linkedPreview.height = info.height;
                state.resolved.height = info.height;
                resolvedChanged = true;
            }
            if (info.from_ctx_len_in && typeof info.ctx_len === "number" && isInputConnected(node, "ctx_len_in")) {
                linkedPreview.ctxLen = info.ctx_len;
                state.resolved.ctxLen = info.ctx_len;
                resolvedChanged = true;
            }
            if (info.from_overlap_in && typeof info.overlap === "number" && isInputConnected(node, "overlap_in")) {
                linkedPreview.overlap = info.overlap;
                state.resolved.overlap = info.overlap;
                resolvedChanged = true;
            }
            if (info.resume_cleared) {
                applyResumeMeta?.(null, true);
            }
            if (resolvedChanged) saveState();
            syncLinkedInputsAndControls();
            rebuildWindows(false);
        }
        return r;
    };

    const sanitizeWidgets = () => {
        const numDefaults = {
            duration_sec: 15.0,
            width: 864,
            height: 480,
            context_length: 124,
            context_overlap: 39,
            steps: 8,
            noise_seed: 0,
            anchor_strength: 1.0,
            audio_anchor_strength: 1.0,
            audio_crossfade: 2,
            upscale_scale: 1.5,
            upscale_steps: 3,
            upscale_denoise: 0.30,
            deflicker_strength: 1.0,
            deflicker_threshold: 0.10,
            audio_driven_strength: 1.0,
        };
        for (const [wName, defVal] of Object.entries(numDefaults)) {
            const w = getWidget(node, wName);
            if (!w) continue;
            const n = Number(w.value);
            if (w.value === "" || w.value === null || w.value === undefined || !Number.isFinite(n)) {
                w.value = defVal;
            }
        }
        const wAm = getWidget(node, "audio_mode");
        if (wAm && wAm.value !== "reference" && wAm.value !== "driven") {
            wAm.value = "reference";
        }
        const wUf = getWidget(node, "upscale_fuse_method");
        if (wUf && (typeof wUf.value !== "string" || !wUf.value.trim())) {
            wUf.value = "same";
        }
        const boolDefaults = {
            strip_refs_pass2: true,
            enable_disk_cache: true,
            enable_codecopsd: false,
        };
        for (const [bName, defBool] of Object.entries(boolDefaults)) {
            const wb = getWidget(node, bName);
            if (!wb) continue;
            if (typeof wb.value !== "boolean") {
                wb.value = wb.value === undefined || wb.value === null || wb.value === "" ? defBool : Boolean(wb.value);
            }
        }
        const wOl = getWidget(node, "codecopsd_lora");
        if (wOl && typeof wOl.value !== "string") wOl.value = "";
        const wCag = getWidget(node, "control_after_generate");
        if (wCag && wCag.value !== "fixed") wCag.value = "fixed";
    };

    node._h3ccRefreshFromNode = () => {
        sanitizeWidgets();
        hideAllNativeWidgets();
        syncDynamicInputs(node);
        state = parseState(wState?.value, node.properties?.[PROP_KEY]);
        globalTextarea.value = state.global;
        if (root && !root.isConnected && domWidget) {
            domWidget.element = root;
        }
        applySectionHeights();
        syncLinkedInputsAndControls();
        rebuildWindows(true);
        ioCtrl.applyCollapse(true);
        syncPreviewAudioPrefsToVideo?.();
        pushPreviewState?.(Boolean(state.previewOpen));
        if (isSizePair(state.size)) {
            let nw = Math.max(MIN_W, state.size[0]);
            let nh = Math.max(360, state.size[1]);
            if (state.layout === "side" && !state.layoutExplicit && nw < 760) {
                nw = DEFAULT_SIDE_W;
                state.layoutExplicit = true;
                state.size = [nw, nh];
                saveState();
            }
            node.setSize([nw, nh]);
        }
    };

    // --- Real-time Status & Progress Bar Event Listeners ---
    let ranInCurrentQueue = false;
    let isSelfExecuting = false;
    let ownSamplerActive = false;
    let ownSamplerFinished = false;
    let activeExecutingNodeId = null;

    // Collect ONLY the immediate downstream sampler node(s) fed by this node's
    // `model` / `conditioning` outputs (stops at sampler boundary and never
    // crosses into a 2nd-pass H3ContextConditioningRef2VA or 2nd-pass sampler).
    const getOwnedSamplerNodeIds = () => {
        const owned = new Set();
        const g = node?.graph || app.graph;
        if (!g || !Array.isArray(node.outputs)) return owned;

        const queue = [];
        const visited = new Set([String(node.id)]);
        for (const out of node.outputs) {
            if (!out || !Array.isArray(out.links)) continue;
            const outName = String(out.name || "").toLowerCase();
            if (outName !== "model" && outName !== "conditioning") continue;
            for (const lid of out.links) {
                const lk = getGraphLink(g, lid);
                if (lk && lk.target_id != null) {
                    queue.push({ id: lk.target_id, depth: 0 });
                }
            }
        }

        while (queue.length > 0) {
            const { id, depth } = queue.shift();
            const sid = String(id);
            if (visited.has(sid) || depth > 8) continue;
            visited.add(sid);

            const targetNode = g.getNodeById?.(id);
            if (!targetNode) continue;

            const cls = String(targetNode.comfyClass || targetNode.type || "");
            const clsLow = cls.toLowerCase();
            if (TARGET_NODES.has(cls)) continue;

            const isSampler =
                clsLow.includes("sampler") &&
                !clsLow.includes("select");
            if (isSampler) {
                owned.add(sid);
                // Do not traverse past this node's own sampler (prevents picking up 2nd-pass upscale sampler)
                continue;
            }

            if (Array.isArray(targetNode.outputs)) {
                for (const out of targetNode.outputs) {
                    if (!out || !Array.isArray(out.links)) continue;
                    for (const lid of out.links) {
                        const lk = getGraphLink(g, lid);
                        if (lk && lk.target_id != null) {
                            queue.push({ id: lk.target_id, depth: depth + 1 });
                        }
                    }
                }
            }
        }
        return owned;
    };

    const setActiveTimelineWindow = (winIdx) => {
        activeEncodingWin = typeof winIdx === "number" ? winIdx : -1;
        for (let i = 0; i < timelineBars.length; i++) {
            timelineBars[i]?.classList.toggle("active-win", i === activeEncodingWin);
        }
    };

    const setStatusUI = (text, ratio, mode = "idle") => {
        const clamped = clampNum(ratio, 0, 1, 0);
        const pct = Math.round(clamped * 100);
        statusTextEl.textContent = text || "Idle";
        progFill.style.width = `${pct}%`;
        progPctEl.textContent = `${pct}%`;

        statusDot.className = "h3cc-status-dot" + (mode !== "idle" ? ` ${mode}` : "");
        progFill.className = "h3cc-prog-fill" + (mode === "done" || mode === "error" || mode === "interrupted" ? ` ${mode}` : "");

        if (mode === "running") {
            statusTextEl.style.color = "#7dd3fc";
        } else if (mode === "sampling") {
            statusTextEl.style.color = "#c4b5fd";
        } else if (mode === "done") {
            statusTextEl.style.color = "#6ee7b7";
        } else if (mode === "error") {
            statusTextEl.style.color = "#fca5a5";
        } else if (mode === "interrupted") {
            statusTextEl.style.color = "#fcd34d";
        } else {
            statusTextEl.style.color = "#94a3b8";
        }
    };

    const onExecStart = () => {
        ranInCurrentQueue = false;
        isSelfExecuting = false;
        ownSamplerActive = false;
        ownSamplerFinished = false;
        activeExecutingNodeId = null;
        resetLivePreviewSeq?.();
        pushPreviewState?.(Boolean(state.previewOpen));
        setActiveTimelineWindow(-1);
    };

    const onH3ccResumeUpdated = (ev) => {
        const d = ev?.detail || {};
        if (!d.node_id || String(d.node_id) !== String(node.id)) return;
        applyResumeMeta?.(d.exists ? d.meta : null, !d.exists);
    };

    const clearNativeNodePreview = () => {
        try {
            const nid = node?.id;
            if (nid != null) {
                if (app?.nodePreviewImages && app.nodePreviewImages[nid]) {
                    delete app.nodePreviewImages[nid];
                }
                if (app?.nodePreviewImages && app.nodePreviewImages[String(nid)]) {
                    delete app.nodePreviewImages[String(nid)];
                }
            }
        } catch (_) {}
    };

    const onLiveBinaryPreview = (ev) => {
        if (!isLiveGraphNode(node)) return;
        const d = ev?.detail;
        if (!d) return;
        let blob = null;
        let targetId = null;
        if (d instanceof Blob) {
            blob = d;
        } else if (typeof d === "object") {
            blob = d.blob instanceof Blob ? d.blob : null;
            const meta = d.metadata && typeof d.metadata === "object" ? d.metadata : null;
            targetId =
                meta?.display_node ??
                meta?.node_id ??
                meta?.node ??
                d.display_node ??
                d.node_id ??
                d.node ??
                null;
        }
        if (!blob) return;
        const selfIdStr = String(node.id);
        const isForSelf = targetId != null
            ? String(targetId) === selfIdStr
            : (isSelfExecuting || activeExecutingNodeId === selfIdStr);
        if (!isForSelf) return;
        clearNativeNodePreview();
        if (!Boolean(state.previewOpen)) return;
        showLivePreviewBlob?.(blob);
    };

    const onH3ccLivePreview = (ev) => {
        if (!isLiveGraphNode(node)) return;
        const d = ev?.detail || {};
        if (!d.node_id || String(d.node_id) !== String(node.id)) return;
        if (d.seq == null) return;
        clearNativeNodePreview();
        if (!Boolean(state.previewOpen)) return;
        showLivePreviewVideo?.(d);
    };

    const onH3ccProgress = (ev) => {
        const d = ev?.detail || {};
        if (!d.node_id || String(d.node_id) !== String(node.id)) return;
        const stage = String(d.stage || "Encoding...");
        const ratio = Number(d.progress ?? 0);
        const isDone = ratio >= 1.0;
        isSelfExecuting = !isDone;
        ranInCurrentQueue = true;
        ownSamplerActive = false;
        ownSamplerFinished = false;
        setActiveTimelineWindow(typeof d.active_window === "number" ? d.active_window : -1);
        setStatusUI(stage, ratio, isDone ? "done" : "running");
    };

    const onExecuting = (ev) => {
        const detail = ev?.detail;
        const activeId = typeof detail === "object" && detail !== null ? detail.node : detail;
        activeExecutingNodeId = activeId != null ? String(activeId) : null;

        if (activeId === null || activeId === undefined) {
            isSelfExecuting = false;
            ownSamplerActive = false;
            setActiveTimelineWindow(-1);
            if (ranInCurrentQueue) {
                setStatusUI("Completed", 1.0, "done");
                ranInCurrentQueue = false;
                ownSamplerFinished = true;
            }
            return;
        }

        const activeStr = String(activeId);
        if (activeStr === String(node.id)) {
            isSelfExecuting = true;
            ranInCurrentQueue = true;
            ownSamplerActive = false;
            ownSamplerFinished = false;
            pushPreviewState?.(Boolean(state.previewOpen));
            setStatusUI("Starting...", 0.02, "running");
            syncPreviewCardUI?.();
            return;
        }

        isSelfExecuting = false;
        setActiveTimelineWindow(-1);

        if (ranInCurrentQueue && !ownSamplerFinished) {
            const ownedSamplers = getOwnedSamplerNodeIds();
            if (ownedSamplers.has(activeStr)) {
                ownSamplerActive = true;
            } else if (ownSamplerActive) {
                // Our own sampler just finished and execution moved on (e.g. to 2nd-pass upscale)
                ownSamplerActive = false;
                ownSamplerFinished = true;
                setStatusUI("Completed", 1.0, "done");
            }
        }
    };

    const onGlobalProgress = (ev) => {
        if (!ranInCurrentQueue || isSelfExecuting || ownSamplerFinished) return;
        const d = ev?.detail || {};
        const progNodeId = d.node != null ? String(d.node) : activeExecutingNodeId;
        if (!progNodeId) return;

        const ownedSamplers = getOwnedSamplerNodeIds();
        if (!ownedSamplers.has(progNodeId)) return;

        ownSamplerActive = true;
        const val = Number(d.value);
        const max = Number(d.max);
        if (Number.isFinite(val) && Number.isFinite(max) && max > 0) {
            setStatusUI(`Sampling ${val}/${max}`, val / max, "sampling");
        }
    };

    const onExecSuccess = () => {
        isSelfExecuting = false;
        ownSamplerActive = false;
        setActiveTimelineWindow(-1);
        if (ranInCurrentQueue) {
            setStatusUI("Completed", 1.0, "done");
            ranInCurrentQueue = false;
            ownSamplerFinished = true;
            rollAioSeedIfRandom?.();
            syncPreviewCardUI?.();
        }
    };

    const onExecError = (ev) => {
        const d = ev?.detail || {};
        const errId = d.node_id !== undefined ? String(d.node_id) : null;
        const ownedSamplers = getOwnedSamplerNodeIds();
        if (errId && errId !== String(node.id) && !ownedSamplers.has(errId) && !isSelfExecuting && !ownSamplerActive) {
            return;
        }
        isSelfExecuting = false;
        ownSamplerActive = false;
        ranInCurrentQueue = false;
        setActiveTimelineWindow(-1);
        setStatusUI("Error", 0, "error");
    };

    const onExecInterrupted = (ev) => {
        const d = ev?.detail || {};
        const intId = d.node_id !== undefined ? String(d.node_id) : null;
        const ownedSamplers = getOwnedSamplerNodeIds();
        const relevant =
            isSelfExecuting ||
            ownSamplerActive ||
            ranInCurrentQueue ||
            (intId && (intId === String(node.id) || ownedSamplers.has(intId)));
        if (!relevant) return;
        isSelfExecuting = false;
        ownSamplerActive = false;
        ranInCurrentQueue = false;
        ownSamplerFinished = true;
        setActiveTimelineWindow(-1);
        setStatusUI("Interrupted", 0, "interrupted");
        refreshResumeStatus?.();
    };

    if (api && typeof api.addEventListener === "function") {
        api.addEventListener("execution_start", onExecStart);
        api.addEventListener("h3cc_progress", onH3ccProgress);
        api.addEventListener("h3cc_resume_updated", onH3ccResumeUpdated);
        api.addEventListener("b_preview", onLiveBinaryPreview);
        api.addEventListener("b_preview_with_metadata", onLiveBinaryPreview);
        api.addEventListener("h3cc_live_preview", onH3ccLivePreview);
        api.addEventListener("executing", onExecuting);
        api.addEventListener("progress", onGlobalProgress);
        api.addEventListener("execution_success", onExecSuccess);
        api.addEventListener("execution_error", onExecError);
        api.addEventListener("execution_interrupted", onExecInterrupted);
    }

    const pollTimer = setInterval(() => {
        if (typeof document !== "undefined" && document.hidden) return;
        if (!isLiveGraphNode(node)) return;
        syncLinkedInputsAndControls();
        rebuildWindows(false);
        ioCtrl.updateButton();
        ioCtrl.syncCollapsedDom(false);
    }, 500);

    const prevOnAdded = node.onAdded;
    node.onAdded = function () {
        const res = prevOnAdded ? prevOnAdded.apply(this, arguments) : undefined;
        ioCtrl.applyCollapse(true);
        return res;
    };

    const prevOnRemoved = node.onRemoved;
    node.onRemoved = function () {
        clearInterval(pollTimer);
        if (api && typeof api.removeEventListener === "function") {
            api.removeEventListener("execution_start", onExecStart);
            api.removeEventListener("h3cc_progress", onH3ccProgress);
            api.removeEventListener("h3cc_resume_updated", onH3ccResumeUpdated);
            api.removeEventListener("b_preview", onLiveBinaryPreview);
            api.removeEventListener("b_preview_with_metadata", onLiveBinaryPreview);
            api.removeEventListener("h3cc_live_preview", onH3ccLivePreview);
            api.removeEventListener("executing", onExecuting);
            api.removeEventListener("progress", onGlobalProgress);
            api.removeEventListener("execution_success", onExecSuccess);
            api.removeEventListener("execution_error", onExecError);
            api.removeEventListener("execution_interrupted", onExecInterrupted);
        }
        cleanupPreviewListeners?.();
        clearResumePreviewMedia?.(false);
        ioCtrl.cleanup();
        if (prevOnRemoved) return prevOnRemoved.apply(this, arguments);
    };

    // Initial render
    syncDynamicInputs(node);
    applySectionHeights();
    syncLinkedInputsAndControls();
    rebuildWindows(true);
    ioCtrl.applyCollapse(true);
    setTimeout(() => {
        refreshResumeStatus?.();
        pushPreviewState?.(Boolean(state.previewOpen));
    }, 150);

    if (isSizePair(state.size)) {
        let nw = Math.max(MIN_W, state.size[0]);
        let nh = Math.max(360, state.size[1]);
        if (state.layout === "side" && !state.layoutExplicit && nw < 760) {
            nw = DEFAULT_SIDE_W;
            state.layoutExplicit = true;
            state.size = [nw, nh];
            saveState();
        }
        node.setSize([nw, nh]);
    } else {
        const initW = (state.layout || "side") === "side" ? DEFAULT_SIDE_W : DEFAULT_W;
        const initH = (state.layout || "side") === "side" ? DEFAULT_SIDE_H : DEFAULT_H;
        node.setSize([Math.max(initW, node.size?.[0] || 0), Math.max(initH, node.size?.[1] || 0)]);
    }
}

app.registerExtension({
    name: "ComfyUI.H3ContextChain",

    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (!TARGET_NODES.has(nodeData.name)) return;

        const origCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const res = origCreated ? origCreated.apply(this, arguments) : undefined;
            sanitizeNullMetadataProps(this.properties);
            if (!this._h3ccInitialized) {
                setupContextConditioningUI(this);
            } else {
                this._h3ccRefreshFromNode?.();
            }
            queueMicrotask(() => sanitizeNullMetadataProps(this.properties));
            return res;
        };

        const origConfigure = nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure = function (info) {
            let incomingPropRaw = null;
            if (info && typeof info === "object") {
                sanitizeNullMetadataProps(info.properties);
                if (info.properties && info.properties[PROP_KEY] != null) {
                    incomingPropRaw = info.properties[PROP_KEY];
                    this.properties = this.properties || {};
                    this.properties[PROP_KEY] = incomingPropRaw;
                }
            }
            const res = origConfigure ? origConfigure.apply(this, arguments) : undefined;
            sanitizeNullMetadataProps(this.properties);

            // Reconcile prompts_state widget vs saved properties[PROP_KEY] so slotsCollapsed is never lost
            const wStateNow = getWidget(this, "prompts_state");
            if (incomingPropRaw != null) {
                const parsedProp = parseState(incomingPropRaw, null);
                let parsedWidget = null;
                if (wStateNow && typeof wStateNow.value === "string" && wStateNow.value.trim()) {
                    try { parsedWidget = JSON.parse(wStateNow.value); } catch (_) {}
                }
                if (wStateNow) {
                    if (!parsedWidget || typeof parsedWidget !== "object" || typeof parsedWidget.slotsCollapsed !== "boolean") {
                        wStateNow.value = typeof incomingPropRaw === "string" ? incomingPropRaw : JSON.stringify(incomingPropRaw);
                    } else if (parsedProp.slotsCollapsed !== parsedWidget.slotsCollapsed) {
                        parsedWidget.slotsCollapsed = parsedProp.slotsCollapsed;
                        wStateNow.value = JSON.stringify(parsedWidget);
                    }
                }
            }

            if (!this._h3ccInitialized) {
                setupContextConditioningUI(this);
            } else {
                this._h3ccRefreshFromNode?.();
            }
            return res;
        };

        const origSerialize = nodeType.prototype.onSerialize;
        nodeType.prototype.onSerialize = function (o) {
            this._h3ccSaveState?.();
            sanitizeNullMetadataProps(this.properties);
            const res = origSerialize ? origSerialize.apply(this, arguments) : undefined;
            if (o && typeof o === "object") {
                sanitizeNullMetadataProps(o.properties);
                for (const key of ["inputs", "outputs"]) {
                    const liveArr = this[key];
                    const serArr = o[key];
                    if (Array.isArray(serArr)) {
                        for (let i = 0; i < serArr.length; i++) {
                            const s = serArr[i];
                            if (!s || typeof s !== "object") continue;
                            if (s.pos !== undefined) delete s.pos;
                            const origLbl = liveArr?.[i]?.__h3ccOrigLabel;
                            if (s.label === " " && typeof origLbl === "string" && origLbl.trim()) {
                                s.label = origLbl;
                            }
                        }
                    }
                }
            }
            return res;
        };
    },
});
