import assert from "node:assert/strict";
import { performance } from "node:perf_hooks";

import {
    STABILIZE_DEFAULTS,
    applyContourToAlpha,
    applyErodeFromInnerDistanceField,
    applyFeatherBlur,
    applyGrowFromDistanceField,
    computeInnerSquaredDistanceField,
    computeSquaredDistanceField,
    effectiveCropExtent,
    normalizeStabilizeSettings,
    postprocessMaskAlpha,
    stabilizeSettingsEqual,
} from "../web/mask_postprocess.js";

// 1. Distance field & circular Grow symmetry + empty mask fast-exit
{
    const empty = new Uint8Array(32 * 32);
    assert.equal(computeSquaredDistanceField(empty, 32, 32), null, "empty mask returns null");

    const width = 260;
    const height = 260;
    const cx = 130;
    const cy = 130;
    const seed = new Uint8Array(width * height);
    seed[cy * width + cx] = 255;

    const field = computeSquaredDistanceField(seed, width, height);
    assert.ok(field);
    assert.equal(field.fillVal, 255);

    const out0 = applyGrowFromDistanceField(seed, field, 0);
    assert.equal(out0[cy * width + cx], 255);
    assert.equal(out0[cy * width + cx + 1], 0);

    for (const radius of [1, 8, 50, 100]) {
        const grown = applyGrowFromDistanceField(seed, field, radius);
        assert.equal(grown[cy * width + (cx + radius)], 255, `axis pixel at radius=${radius} is inside`);
        assert.equal(grown[(cy + radius) * width + cx], 255, `vertical axis pixel at radius=${radius} is inside`);
        const diagDist = Math.hypot(radius, radius);
        if (diagDist > radius + 1) {
            assert.equal(grown[(cy + radius) * width + (cx + radius)], 0, `diagonal (${radius}, ${radius}) is outside circle`);
        }
        assert.equal(grown[cy * width + Math.min(width - 1, cx + radius + 2)], 0, `pixel outside radius=${radius}+2 is 0`);
    }
}

// 2. Feather blur smoothness, monotonicity & edge clamping (no border vignette)
{
    const w = 120;
    const h = 80;
    const stepMask = new Uint8Array(w * h);
    for (let y = 0; y < h; y += 1) {
        for (let x = 0; x < 40; x += 1) {
            stepMask[y * w + x] = 255;
        }
    }
    const f0 = applyFeatherBlur(stepMask, w, h, 0);
    assert.equal(f0[40 * w + 0], 255);
    assert.equal(f0[40 * w + 40], 0);

    for (const feather of [4, 16, 64, 256]) {
        const blurred = applyFeatherBlur(stepMask, w, h, feather);
        if (feather <= 16) {
            assert.equal(blurred[0], 255, `top-left corner touching edge keeps 255 for feather=${feather}`);
            assert.equal(blurred[(h - 1) * w], 255, `bottom-left edge keeps 255 for feather=${feather}`);
            assert.equal(blurred[40 * w], 255, `left edge keeps 255 for feather=${feather}`);
        } else {
            assert.ok(blurred[40 * w] > blurred[40 * w + 39], `left edge stays brighter than interior step for feather=${feather}`);
        }
        let prev = 255;
        for (let x = 0; x < w; x += 1) {
            const val = blurred[40 * w + x];
            assert.ok(val <= prev, `monotonically non-increasing across step at x=${x}, feather=${feather}`);
            prev = val;
        }
        if (feather <= 64) {
            assert.ok(blurred[40 * w + 42] > 0 && blurred[40 * w + 42] < 255, `smooth falloff near edge for feather=${feather}`);
        }
    }

    const fullMask = new Uint8Array(w * h).fill(255);
    const blurredFull = applyFeatherBlur(fullMask, w, h, 256);
    assert.equal(blurredFull[0], 255);
    assert.equal(blurredFull[Math.floor(h / 2) * w + Math.floor(w / 2)], 255);
}

// 3. 640x480 performance benchmark (initial pass + cached Grow sweep)
{
    const w = 640;
    const h = 480;
    const mask = new Uint8Array(w * h);
    for (let y = 160; y < 320; y += 1) {
        for (let x = 220; x < 420; x += 1) {
            mask[y * w + x] = 255;
        }
    }
    const t0 = performance.now();
    const distField = computeSquaredDistanceField(mask, w, h);
    const out = postprocessMaskAlpha(mask, w, h, { growPx: 67, featherPx: 27, distField });
    const firstMs = performance.now() - t0;
    assert.ok(out[160 * w + 220] > 0);
    assert.ok(firstMs < 150, `initial 640x480 pass should be fast, got ${firstMs.toFixed(2)}ms`);

    const reuseBuf = new Uint8Array(w * h);
    // Warm up JIT once before measuring cached sweep
    applyGrowFromDistanceField(mask, distField, 66, reuseBuf);
    const t1 = performance.now();
    applyGrowFromDistanceField(mask, distField, 67, reuseBuf);
    const cachedGrowMs = performance.now() - t1;
    assert.ok(cachedGrowMs < 15, `cached Grow sweep must stay < 15ms, got ${cachedGrowMs.toFixed(2)}ms`);
}

// 4. effectiveCropExtent parity and clamped symmetric expansion
{
    const source = { width: 400, height: 300 };
    const meta = {
        crop_extent: { box: [80, 60, 160, 140], frames: [0, 1] },
        raw_crop_extent: { box: [88, 64, 152, 136], frames: [0, 1] },
        mask_postprocess: { grow: 8, feather: 4 },
    };
    assert.deepEqual(effectiveCropExtent(meta, 8, 4, source), meta.crop_extent);
    assert.deepEqual(effectiveCropExtent(meta, 40, 20, source), {
        frames: [0, 1],
        box: [28, 4, 212, 196],
    });
    assert.deepEqual(effectiveCropExtent(meta, 200, 100, source), {
        frames: [0, 1],
        box: [0, 0, 400, 300],
    });
}

// 5. Full editor live Grow/Feather slider + pixel integration test
{
    class FakeElement {
        constructor(tagName) {
            this.tagName = String(tagName).toUpperCase();
            this.children = [];
            this.style = { setProperty(k, v) { this[k] = v; } };
            this.listeners = new Map();
            this.attributes = {};
            this.textContent = "";
            this.hidden = false;
            this.dataset = {};
            this.className = "";
            this.disabled = false;
            this.value = "";
        }
        append(...children) { this.children.push(...children.filter(Boolean)); }
        appendChild(child) { this.append(child); return child; }
        setAttribute(name, value) { this.attributes[name] = String(value); }
        removeAttribute(name) { delete this.attributes[name]; }
        addEventListener(type, handler) { const list = this.listeners.get(type) || []; list.push(handler); this.listeners.set(type, list); }
        dispatchEvent(event) { event.target ||= this; event.currentTarget = this; for (const handler of this.listeners.get(event.type) || []) handler(event); return !event.defaultPrevented; }
        click() { this.dispatchEvent({ type: "click" }); }
        focus() {}
        getBoundingClientRect() { return { left: 0, top: 0, width: 120, height: 120 }; }
        setPointerCapture() {}
        releasePointerCapture() {}
    }

    class PixelContext {
        constructor(canvas) {
            this.canvas = canvas;
            this.rgba = new Uint8ClampedArray(canvas.width * canvas.height * 4);
            this.globalAlpha = 1;
        }
        _ensureBuffer() {
            const needed = this.canvas.width * this.canvas.height * 4;
            if (this.rgba.length !== needed) {
                this.rgba = new Uint8ClampedArray(needed);
            }
        }
        save() {}
        restore() {}
        setTransform() {}
        fillRect() { this._ensureBuffer(); }
        clearRect() {
            this._ensureBuffer();
            this.rgba.fill(0);
        }
        beginPath() {}
        moveTo() {}
        lineTo() {}
        arc() {}
        closePath() {}
        fill() {}
        stroke() {}
        strokeRect() {}
        drawImage(img) {
            this._ensureBuffer();
            if (img?.rgba) {
                this.rgba.set(img.rgba);
            }
        }
        getImageData() {
            this._ensureBuffer();
            return {
                width: this.canvas.width,
                height: this.canvas.height,
                data: new Uint8ClampedArray(this.rgba),
            };
        }
        putImageData(imageData) {
            this._ensureBuffer();
            this.rgba.set(imageData.data);
        }
    }

    const canvases = [];
    class FakeCanvas extends FakeElement {
        constructor() {
            super("canvas");
            this.width = 120;
            this.height = 120;
            this.context = new PixelContext(this);
            canvases.push(this);
        }
        getContext() { return this.context; }
    }

    globalThis.Image = class FakeImage {};
    globalThis.document = {
        activeElement: null,
        createElement(tagName) { return String(tagName).toLowerCase() === "canvas" ? new FakeCanvas() : new FakeElement(tagName); },
    };
    globalThis.window = { devicePixelRatio: 1, addEventListener() {}, removeEventListener() {}, sessionStorage: null };

    const { createUniversalMaskEditor } = await import("../web/universal_mask_editor.js");

    const find = (root, predicate) => {
        if (!root) return null;
        if (predicate(root)) return root;
        for (const child of root.children || []) {
            const hit = find(child, predicate);
            if (hit) return hit;
        }
        return null;
    };

    const makeMaskBuffer = (w, h, x0, y0, x1, y1) => {
        const rgba = new Uint8ClampedArray(w * h * 4);
        for (let y = y0; y < y1; y += 1) {
            for (let x = x0; x < x1; x += 1) {
                const p = (y * w + x) * 4;
                rgba[p] = 255;
                rgba[p + 1] = 255;
                rgba[p + 2] = 255;
                rgba[p + 3] = 255;
            }
        }
        return { naturalWidth: w, naturalHeight: h, rgba };
    };

    const W = 120;
    const H = 120;
    const widgets = [
        { name: "mask_data", value: JSON.stringify({ crop: { mode: "auto", margin: 10 }, tracking_mode: "sam3", sam3: { action: "track", frame: 0, direction: "both", seed_token: "tok-live", prompt: { frame: 0, points: [[0.5, 0.5]], labels: [1] } }, frames: {} }), options: {} },
        { name: "tracking_mode", value: "sam3" },
        { name: "grow", value: 8, options: {} },
        { name: "feather", value: 0, options: {} },
        { name: "start_frame", value: 0 },
        { name: "end_frame", value: -1 },
        { name: "fps", value: 24 },
    ];
    const node = { id: 77, widgets, graph: { setDirtyCanvas() {} }, addDOMWidget(_n, _t, root) { this.root = root; } };
    const editor = createUniversalMaskEditor(node, { app: null, api: null });

    const sourceImage = { naturalWidth: W, naturalHeight: H, rgba: new Uint8ClampedArray(W * H * 4) };
    const rawMaskImage = makeMaskBuffer(W, H, 50, 50, 70, 70);
    const serverMaskImage = makeMaskBuffer(W, H, 42, 42, 78, 78);

    editor.state.source = { frames: 3, width: W, height: H, fingerprint: "live-edge-fp" };
    editor.state.frameCount = 3;
    editor.state.metadata = {
        crop_extent: { box: [42, 42, 78, 78], frames: [0, 1, 2] },
        raw_crop_extent: { box: [50, 50, 70, 70], frames: [0, 1, 2] },
        mask_postprocess: { grow: 8, feather: 0 },
        sam3: { frame_ready: true, track_ready: true, frame: 0, seed_token: "tok-live", direction: "both" },
    };
    editor.state.serverMaskSettings = { grow: 8, feather: 0 };
    editor.state.sam3.frameReady = true;
    editor.state.sam3.trackReady = true;
    editor.state.sam3.frame = 0;
    editor.state.sam3.seedToken = "tok-live";
    editor.state.sam3.frameSignature = editor.state.sam3.frameSignature || "";
    editor.state.previewStale = false;
    editor.state.frameItems.set(0, { sourceImage, maskImage: serverMaskImage, rawMaskImage });
    editor.state.previews.set(0, { sourceImage, maskImage: serverMaskImage, rawMaskImage, lastUsed: 1 });
    editor.state.previewSignature = JSON.stringify((({ crop: _c, ...rest }) => rest)(editor.document));

    const growRange = find(editor.root, (el) => el.tagName === "INPUT" && el.attributes["aria-label"] === "Ползунок Grow");
    const growInput = find(editor.root, (el) => el.tagName === "INPUT" && el.attributes["aria-label"] === "Grow");
    const featherRange = find(editor.root, (el) => el.tagName === "INPUT" && el.attributes["aria-label"] === "Ползунок Feather");
    const featherInput = find(editor.root, (el) => el.tagName === "INPUT" && el.attributes["aria-label"] === "Feather");
    const cropInfo = find(editor.root, (el) => String(el.className || "").includes("ths-crop-readout"));
    const maskViewBtn = find(editor.root, (el) => el.tagName === "BUTTON" && el.textContent === "Маска");
    assert.ok(growRange && growInput && featherRange && featherInput && cropInfo && maskViewBtn);

    // Switch to "Маска" view so RGBA channels directly show 0..255 mask value
    maskViewBtn.click();
    const maskCanvas = canvases[1];
    const alphaAt = (x, y) => maskCanvas.context.rgba[(y * W + x) * 4];

    // Initial server state (grow=8): (45, 60) is inside serverMaskImage [42..78), (35, 60) is 0
    assert.equal(alphaAt(45, 60), 255);
    assert.equal(alphaAt(35, 60), 0);

    // Live drag Grow via input event to 40 (without pushing history)
    const historyLenBeforeDrag = editor.state.history.length;
    growRange.value = "25";
    growRange.dispatchEvent({ type: "input" });
    growRange.value = "40";
    growRange.dispatchEvent({ type: "input" });
    assert.equal(growInput.value, "40");
    assert.equal(widgets[2].value, 40);
    assert.equal(editor.state.history.length, historyLenBeforeDrag, "live drag does not spam history");
    assert.equal(editor.state.previewStale, false, "live Grow does not stale computed mask");
    assert.ok(alphaAt(15, 60) > 200, "Grow=40 expands mask out to x=15 (from x0=50)");
    assert.match(cropInfo.textContent, /Кроп 120×120 px|Кроп 100×100 px/);

    // Release slider -> single history commit, SAM3 readiness preserved
    growRange.dispatchEvent({ type: "change" });
    assert.equal(editor.state.history.length, historyLenBeforeDrag + 1);
    assert.equal(editor.state.previewStale, false);

    // Shrink Grow from 40 -> 0 (must shrink back to rawMaskImage [50..70), proving no double dilation!)
    growRange.value = "0";
    growRange.dispatchEvent({ type: "input" });
    growRange.dispatchEvent({ type: "change" });
    assert.equal(alphaAt(45, 60), 0, "Grow=0 shrinks back inside rawMaskImage (45 < 50)");
    assert.equal(alphaAt(55, 60), 255, "core raw mask remains 255");

    // Live Feather 0 -> 20 produces soft intermediate alpha around edge x=50
    featherRange.value = "20";
    featherRange.dispatchEvent({ type: "input" });
    featherRange.dispatchEvent({ type: "change" });
    assert.equal(featherInput.value, "20");
    const edgeVal = alphaAt(46, 60);
    assert.ok(edgeVal > 0 && edgeVal < 255, `Feather=20 creates soft alpha at x=46, got ${edgeVal}`);

    // Undo restores Feather=0 cleanly
    find(editor.root, (el) => el.tagName === "BUTTON" && el.attributes["aria-label"] === "Отменить").click();
    assert.equal(featherInput.value, "0");
    assert.equal(featherRange.value, "0");
    assert.equal(alphaAt(46, 60), 0);
    assert.equal(editor.state.previewStale, false);
}

// 6. JS Contour unit tests, edge cases, performance & effectiveCropExtent
{
    const W = 80;
    const H = 80;
    const square = new Uint8Array(W * H);
    for (let y = 20; y < 60; y += 1) {
        for (let x = 20; x < 60; x += 1) {
            square[y * W + x] = 255;
        }
    }

    // outside: only outside mask, hollow center
    const outOnly = postprocessMaskAlpha(square, W, H, {
        contourEnabled: true,
        contourWidthPx: 4,
        contourSide: "outside",
    });
    assert.equal(outOnly[40 * W + 40], 0);
    assert.equal(outOnly[40 * W + 20], 0);
    assert.equal(outOnly[40 * W + 19], 255);
    assert.equal(outOnly[40 * W + 16], 255);
    assert.equal(outOnly[40 * W + 15], 0);

    // inside: only inside mask, 0 outside, hollow center
    const inOnly = postprocessMaskAlpha(square, W, H, {
        contourEnabled: true,
        contourWidthPx: 4,
        contourSide: "inside",
    });
    assert.equal(inOnly[40 * W + 19], 0);
    assert.equal(inOnly[40 * W + 20], 255);
    assert.equal(inOnly[40 * W + 23], 255);
    assert.equal(inOnly[40 * W + 24], 0);
    assert.equal(inOnly[40 * W + 40], 0);

    // both: continuous band straddling original edge, hollow center
    const both = postprocessMaskAlpha(square, W, H, {
        contourEnabled: true,
        contourWidthPx: 4,
        contourSide: "both",
    });
    assert.equal(both[40 * W + 15], 0);
    assert.equal(both[40 * W + 16], 255);
    assert.equal(both[40 * W + 20], 255);
    assert.equal(both[40 * W + 23], 255);
    assert.equal(both[40 * W + 24], 0);
    assert.equal(both[40 * W + 40], 0);

    // Grow -> Contour -> Feather combined pipeline
    const piped = postprocessMaskAlpha(square, W, H, {
        growPx: 3,
        featherPx: 2,
        contourEnabled: true,
        contourWidthPx: 4,
        contourSide: "outside",
    });
    assert.equal(piped[40 * W + 40], 0);
    assert.ok(piped[40 * W + 16] > 0 && piped[40 * W + 16] < 255);
    assert.ok(piped[40 * W + 14] > 128);

    // Empty mask, full-frame mask, and border-touching mask
    const empty = new Uint8Array(40 * 40);
    assert.equal(computeInnerSquaredDistanceField(empty, 40, 40), null);
    assert.equal(applyContourToAlpha(empty, 40, 40, { widthPx: 5, side: "both" }).some((v) => v > 0), false);

    const full = new Uint8Array(40 * 40).fill(255);
    assert.equal(computeInnerSquaredDistanceField(full, 40, 40), null);
    for (const side of ["outside", "inside", "both"]) {
        const res = applyContourToAlpha(full, 40, 40, { widthPx: 5, side });
        assert.equal(res.some((v) => v > 0), false, `full-frame mask produces empty ${side} contour`);
    }

    const border = new Uint8Array(40 * 40);
    for (let y = 0; y < 40; y += 1) {
        for (let x = 0; x < 15; x += 1) {
            border[y * 40 + x] = 255;
        }
    }
    const borderIn = applyContourToAlpha(border, 40, 40, { widthPx: 4, side: "inside" });
    assert.equal(borderIn[20 * 40 + 0], 0, "border-touching object has no false contour on image edge");
    assert.equal(borderIn[20 * 40 + 14], 255);

    // 640x480 cached contour sweep < 15ms
    const bw = 640;
    const bh = 480;
    const big = new Uint8Array(bw * bh);
    for (let y = 160; y < 320; y += 1) {
        for (let x = 220; x < 420; x += 1) {
            big[y * bw + x] = 255;
        }
    }
    const outField = computeSquaredDistanceField(big, bw, bh);
    const inField = computeInnerSquaredDistanceField(big, bw, bh);
    const outBuf = new Uint8Array(bw * bh);
    const inBuf = new Uint8Array(bw * bh);
    const dstBuf = new Uint8Array(bw * bh);
    applyContourToAlpha(big, bw, bh, { widthPx: 11, side: "both", outDistField: outField, innerDistField: inField, outerBuf: outBuf, innerBuf: inBuf, out: dstBuf });
    const t0 = performance.now();
    applyContourToAlpha(big, bw, bh, { widthPx: 12, side: "both", outDistField: outField, innerDistField: inField, outerBuf: outBuf, innerBuf: inBuf, out: dstBuf });
    const contourSweepMs = performance.now() - t0;
    assert.ok(contourSweepMs < 15, `cached 640x480 contour sweep must stay < 15ms, got ${contourSweepMs.toFixed(2)}ms`);

    const eroded = applyErodeFromInnerDistanceField(square, computeInnerSquaredDistanceField(square, W, H), 2);
    assert.equal(eroded[40 * W + 21], 0);
    assert.equal(eroded[40 * W + 23], 255);

    // effectiveCropExtent with contour
    const source = { width: 400, height: 300 };
    const meta = {
        crop_extent: { box: [80, 60, 160, 140], frames: [0, 1] },
        raw_crop_extent: { box: [88, 64, 152, 136], frames: [0, 1] },
        mask_postprocess: { grow: 8, feather: 4 },
    };
    assert.deepEqual(
        effectiveCropExtent(meta, 8, 4, source, { enabled: true, width: 10, side: "outside" }),
        { frames: [0, 1], box: [66, 42, 174, 158] },
    );
    assert.deepEqual(
        effectiveCropExtent(meta, 8, 4, source, { enabled: true, width: 10, side: "both" }),
        { frames: [0, 1], box: [66, 42, 174, 158] },
    );
    assert.deepEqual(
        effectiveCropExtent(meta, 8, 4, source, { enabled: true, width: 10, side: "inside" }),
        { frames: [0, 1], box: [76, 52, 164, 148] },
    );
}

// 7. Full editor live Contour ("Кант") UI, pixel rendering, persistence, Undo & onConfigure reload
{
    const { createUniversalMaskEditor } = await import("../web/universal_mask_editor.js");

    const find = (root, predicate) => {
        if (!root) return null;
        if (predicate(root)) return root;
        for (const child of root.children || []) {
            const hit = find(child, predicate);
            if (hit) return hit;
        }
        return null;
    };
    const makeMaskBuffer = (w, h, x0, y0, x1, y1) => {
        const rgba = new Uint8ClampedArray(w * h * 4);
        for (let y = y0; y < y1; y += 1) {
            for (let x = x0; x < x1; x += 1) {
                const p = (y * w + x) * 4;
                rgba[p] = 255;
                rgba[p + 1] = 255;
                rgba[p + 2] = 255;
                rgba[p + 3] = 255;
            }
        }
        return { naturalWidth: w, naturalHeight: h, rgba };
    };

    const W = 120;
    const H = 120;
    const widgets = [
        { name: "mask_data", value: JSON.stringify({ crop: { mode: "auto", margin: 10 }, tracking_mode: "sam3", sam3: { action: "track", frame: 0, direction: "both", seed_token: "tok-c", prompt: { frame: 0, points: [[0.5, 0.5]], labels: [1] } }, frames: {} }), options: {} },
        { name: "tracking_mode", value: "sam3" },
        { name: "grow", value: 0, options: {} },
        { name: "feather", value: 0, options: {} },
        { name: "start_frame", value: 0 },
        { name: "end_frame", value: -1 },
        { name: "fps", value: 24 },
    ];
    const node = { id: 88, widgets, graph: { setDirtyCanvas() {} }, addDOMWidget(_n, _t, root) { this.root = root; } };
    const editor = createUniversalMaskEditor(node, { app: null, api: null });

    const sourceImage = { naturalWidth: W, naturalHeight: H, rgba: new Uint8ClampedArray(W * H * 4) };
    const rawMaskImage = makeMaskBuffer(W, H, 40, 40, 80, 80);
    const serverMaskImage = makeMaskBuffer(W, H, 40, 40, 80, 80);

    editor.state.source = { frames: 3, width: W, height: H, fingerprint: "contour-live-fp" };
    editor.state.frameCount = 3;
    editor.state.metadata = {
        crop_extent: { box: [40, 40, 80, 80], frames: [0, 1, 2] },
        raw_crop_extent: { box: [40, 40, 80, 80], frames: [0, 1, 2] },
        mask_postprocess: { grow: 0, feather: 0 },
        sam3: { frame_ready: true, track_ready: true, frame: 0, seed_token: "tok-c", direction: "both" },
    };
    editor.state.serverMaskSettings = { grow: 0, feather: 0, contour: { enabled: false, width: 8, side: "both" } };
    editor.state.sam3.frameReady = true;
    editor.state.sam3.trackReady = true;
    editor.state.sam3.frame = 0;
    editor.state.sam3.seedToken = "tok-c";
    editor.state.previewStale = false;
    editor.state.frameItems.set(0, { sourceImage, maskImage: serverMaskImage, rawMaskImage });
    editor.state.previews.set(0, { sourceImage, maskImage: serverMaskImage, rawMaskImage, lastUsed: 1 });
    editor.state.previewSignature = JSON.stringify((({ crop: _c, contour: _ct, ...rest }) => rest)(editor.document));

    const contourToggle = find(editor.root, (el) => el.tagName === "INPUT" && el.attributes["aria-label"] === "Кант");
    const contourControls = find(editor.root, (el) => String(el.className || "").includes("ths-mask-contour-controls"));
    const widthRange = find(editor.root, (el) => el.tagName === "INPUT" && el.attributes["aria-label"] === "Ползунок ширины канта");
    const widthInput = find(editor.root, (el) => el.tagName === "INPUT" && el.attributes["aria-label"] === "Ширина канта");
    const insideBtn = find(editor.root, (el) => el.tagName === "BUTTON" && el.attributes["aria-label"] === "Кант внутрь");
    const bothBtn = find(editor.root, (el) => el.tagName === "BUTTON" && el.attributes["aria-label"] === "Кант в обе стороны");
    const outsideBtn = find(editor.root, (el) => el.tagName === "BUTTON" && el.attributes["aria-label"] === "Кант наружу");
    const maskViewBtn = find(editor.root, (el) => el.tagName === "BUTTON" && el.textContent === "Маска");
    const undoBtn = find(editor.root, (el) => el.tagName === "BUTTON" && el.attributes["aria-label"] === "Отменить");
    assert.ok(contourToggle && contourControls && widthRange && widthInput && insideBtn && bothBtn && outsideBtn && maskViewBtn && undoBtn);

    // Initially off & collapsed
    assert.equal(contourToggle.checked, false);
    assert.equal(contourControls.hidden, true);
    assert.equal(JSON.parse(widgets[0].value).contour, undefined, "untouched contour omits key from mask_data");

    const trackedCanvases = [];
    const origCreate2 = globalThis.document.createElement;
    globalThis.document.createElement = (tag) => {
        const el = origCreate2(tag);
        if (String(tag).toLowerCase() === "canvas") trackedCanvases.push(el);
        return el;
    };
    const node2 = {
        id: 89,
        widgets: widgets.map((w) => ({ ...w })),
        graph: { setDirtyCanvas() {} },
        addDOMWidget(_n, _t, root) { this.root = root; },
    };
    const ed2 = createUniversalMaskEditor(node2, { app: null, api: null });
    globalThis.document.createElement = origCreate2;

    ed2.state.source = { frames: 3, width: W, height: H, fingerprint: "contour-live-fp2" };
    ed2.state.frameCount = 3;
    ed2.state.metadata = {
        crop_extent: { box: [40, 40, 80, 80], frames: [0, 1, 2] },
        raw_crop_extent: { box: [40, 40, 80, 80], frames: [0, 1, 2] },
        mask_postprocess: { grow: 0, feather: 0 },
        sam3: { frame_ready: true, track_ready: true, frame: 0, seed_token: "tok-c", direction: "both" },
    };
    ed2.state.serverMaskSettings = { grow: 0, feather: 0, contour: { enabled: false, width: 8, side: "both" } };
    ed2.state.sam3.frameReady = true;
    ed2.state.sam3.trackReady = true;
    ed2.state.sam3.frame = 0;
    ed2.state.sam3.seedToken = "tok-c";
    ed2.state.previewStale = false;
    ed2.state.frameItems.set(0, { sourceImage, maskImage: serverMaskImage, rawMaskImage });
    ed2.state.previews.set(0, { sourceImage, maskImage: serverMaskImage, rawMaskImage, lastUsed: 1 });
    ed2.state.previewSignature = JSON.stringify((({ crop: _c, contour: _ct, ...rest }) => rest)(ed2.document));

    const cToggle = find(ed2.root, (el) => el.tagName === "INPUT" && el.attributes["aria-label"] === "Кант");
    const cControls = find(ed2.root, (el) => String(el.className || "").includes("ths-mask-contour-controls"));
    const cRange = find(ed2.root, (el) => el.tagName === "INPUT" && el.attributes["aria-label"] === "Ползунок ширины канта");
    const cInput = find(ed2.root, (el) => el.tagName === "INPUT" && el.attributes["aria-label"] === "Ширина канта");
    const cIn = find(ed2.root, (el) => el.tagName === "BUTTON" && el.attributes["aria-label"] === "Кант внутрь");
    const cBoth = find(ed2.root, (el) => el.tagName === "BUTTON" && el.attributes["aria-label"] === "Кант в обе стороны");
    const cOut = find(ed2.root, (el) => el.tagName === "BUTTON" && el.attributes["aria-label"] === "Кант наружу");
    const cMaskBtn = find(ed2.root, (el) => el.tagName === "BUTTON" && el.textContent === "Маска");
    const cUndo = find(ed2.root, (el) => el.tagName === "BUTTON" && el.attributes["aria-label"] === "Отменить");

    cMaskBtn.click();
    const maskCvs = trackedCanvases[1];
    const px = (x, y) => maskCvs.context.rgba[(y * W + x) * 4];

    // Before enabling contour: center is 255, outside x=35 is 0
    assert.equal(px(60, 60), 255);
    assert.equal(px(35, 60), 0);

    // Toggle "Кант" ON -> default width=8, side="both"
    cToggle.checked = true;
    cToggle.dispatchEvent({ type: "change" });
    assert.equal(cControls.hidden, false);
    assert.equal(cInput.value, "8");
    assert.equal(cBoth.attributes["aria-pressed"], "true");
    assert.equal(ed2.state.previewStale, false);
    assert.equal(ed2.state.sam3.trackReady, true);
    assert.equal(px(60, 60), 0, "contour hollows out center");
    assert.equal(px(35, 60), 255, "outside edge within 8px is active");
    assert.equal(px(43, 60), 255, "inside edge within 8px is active");

    // Switch side to "Внутрь"
    cIn.click();
    assert.equal(cIn.attributes["aria-pressed"], "true");
    assert.equal(cBoth.attributes["aria-pressed"], "false");
    assert.equal(px(39, 60), 0, "inside contour has 0 outside object");
    assert.equal(px(43, 60), 255);
    assert.equal(px(60, 60), 0);

    // Switch side to "Наружу"
    cOut.click();
    assert.equal(cOut.attributes["aria-pressed"], "true");
    assert.equal(px(35, 60), 255);
    assert.equal(px(40, 60), 0, "outside contour has 0 inside object");

    // Live drag width to 15 without spamming history or staling preview
    const histBefore = ed2.state.history.length;
    cRange.value = "12";
    cRange.dispatchEvent({ type: "input" });
    cRange.value = "15";
    cRange.dispatchEvent({ type: "input" });
    assert.equal(cInput.value, "15");
    assert.equal(ed2.state.history.length, histBefore);
    assert.equal(ed2.state.previewStale, false);
    assert.equal(px(28, 60), 255, "outside 15px reaches x=28 (40-12)");

    // Commit width 15 -> single history entry & serialized into mask_data
    cRange.dispatchEvent({ type: "change" });
    assert.equal(ed2.state.history.length, histBefore + 1);
    assert.equal(ed2.state.previewStale, false);
    const saved = JSON.parse(node2.widgets[0].value);
    assert.deepEqual(saved.contour, { enabled: true, width: 15, side: "outside" });

    // Undo restores width=8 without staling preview or invalidating SAM3
    cUndo.click();
    assert.equal(cInput.value, "8");
    assert.equal(ed2.state.previewStale, false);
    assert.equal(ed2.state.sam3.trackReady, true);
    assert.equal(px(28, 60), 0);
    assert.equal(px(35, 60), 255);

    // Reload via onConfigure restores Contour UI state
    const reloadedNode = {
        id: 90,
        widgets: [
            { name: "mask_data", value: "{}", options: {} },
            { name: "tracking_mode", value: "static" },
            { name: "grow", value: 0 },
            { name: "feather", value: 0 },
            { name: "start_frame", value: 0 },
            { name: "end_frame", value: -1 },
        ],
        graph: { setDirtyCanvas() {} },
        addDOMWidget(_n, _t, root) { this.root = root; },
        onConfigure(cfg) {
            this.widgets[0].value = cfg.widgets_values[0];
        },
    };
    const ed3 = createUniversalMaskEditor(reloadedNode, { app: null, api: null });
    reloadedNode.onConfigure({
        widgets_values: [
            JSON.stringify({ version: 1, tracking_mode: "static", contour: { enabled: true, width: 14, side: "inside" }, frames: {} }),
        ],
    });
    const rToggle = find(ed3.root, (el) => el.tagName === "INPUT" && el.attributes["aria-label"] === "Кант");
    const rControls = find(ed3.root, (el) => String(el.className || "").includes("ths-mask-contour-controls"));
    const rInput = find(ed3.root, (el) => el.tagName === "INPUT" && el.attributes["aria-label"] === "Ширина канта");
    const rIn = find(ed3.root, (el) => el.tagName === "BUTTON" && el.attributes["aria-label"] === "Кант внутрь");
    assert.equal(rToggle.checked, true);
    assert.equal(rControls.hidden, false);
    assert.equal(rInput.value, "14");
    assert.equal(rIn.attributes["aria-pressed"], "true");
}

// 8. Stabilize UI ("Гашение скачков"), UX cleanup ("Размер кисти", divider, refine label/hint), Undo/Redo & scoped preview apply
{
    assert.deepEqual(STABILIZE_DEFAULTS, { strength: 0, mode: "smooth" });
    assert.deepEqual(normalizeStabilizeSettings({ strength: 9, mode: "ENVELOPE" }), { strength: 5, mode: "envelope" });
    assert.deepEqual(normalizeStabilizeSettings({ strength: -3, mode: "bad" }), { strength: 0, mode: "smooth" });
    assert.equal(stabilizeSettingsEqual({ strength: 0, mode: "smooth" }, { strength: 0, mode: "envelope" }), true);
    assert.equal(stabilizeSettingsEqual({ strength: 2, mode: "smooth" }, { strength: 2, mode: "envelope" }), false);

    const { createUniversalMaskEditor } = await import("../web/universal_mask_editor.js");

    const find = (root, predicate) => {
        if (!root) return null;
        if (predicate(root)) return root;
        for (const child of root.children || []) {
            const hit = find(child, predicate);
            if (hit) return hit;
        }
        return null;
    };

    const submitted = [];
    const api = {
        async queuePrompt(_idx, prompt) {
            submitted.push(prompt);
            return { prompt_id: `stab-p-${submitted.length}` };
        },
        addEventListener() {},
        removeEventListener() {},
    };
    const app = {
        graph: {},
        async graphToPrompt() {
            return {
                output: {
                    "1": { class_type: "LoadVideo", inputs: {} },
                    "55": {
                        class_type: "THSUniversalMaskEditor",
                        inputs: {
                            images: ["1", 0],
                            mask_data: widgets[0].value,
                            tracking_mode: widgets[1].value,
                            grow: widgets[2].value,
                            feather: widgets[3].value,
                            start_frame: 0,
                            end_frame: -1,
                        },
                    },
                },
            };
        },
    };
    const widgets = [
        { name: "mask_data", value: "{}", options: {} },
        { name: "tracking_mode", value: "optical_flow" },
        { name: "grow", value: 0, options: {} },
        { name: "feather", value: 0, options: {} },
        { name: "start_frame", value: 0 },
        { name: "end_frame", value: -1 },
        { name: "fps", value: 24 },
    ];
    const node = { id: 55, widgets, graph: { setDirtyCanvas() {} }, addDOMWidget(_n, _t, root) { this.root = root; } };
    const editor = createUniversalMaskEditor(node, { app, api });

    const edgesPanel = find(editor.root, (el) => el.tagName === "SECTION" && el.attributes["aria-label"] === "2. Настройки маски");
    assert.ok(edgesPanel, "section '2. Настройки маски' exists");

    // UX cleanup assertions inside section 2
    const divider = find(edgesPanel, (el) => String(el.className || "").includes("ths-mask-tool-divider"));
    assert.equal(divider?.textContent, "Инструмент: кисть и рамка");
    const brushLabel = find(edgesPanel, (el) => el.tagName === "LABEL" && (el.children || []).some((c) => c.textContent === "Размер кисти"));
    assert.ok(brushLabel, "brush control renamed to 'Размер кисти'");
    assert.match(brushLabel.dataset?.tooltip || brushLabel.title || "", /Кисть.*Ластик/);
    const refineBtn = find(edgesPanel, (el) => el.tagName === "BUTTON" && el.textContent.startsWith("Рамка:"));
    assert.equal(refineBtn.textContent, "Рамка: обычная область (Выкл)");
    const refineHint = find(edgesPanel, (el) => String(el.className || "").includes("ths-mask-refine-hint"));
    assert.match(refineHint?.textContent || "", /Размер кисти.*Рамка.*инструментам рисования слева/);
    refineBtn.click();
    assert.equal(refineBtn.textContent, "Рамка: выделять объект (Вкл)");
    assert.equal(refineBtn.attributes["aria-label"], "Рамка: выделять объект (Вкл)");

    // Stabilize block assertions
    const stabBox = find(edgesPanel, (el) => String(el.className || "").includes("ths-mask-stabilize"));
    const stabBadge = find(stabBox, (el) => String(el.className || "").includes("ths-mask-stab-badge"));
    const stabRange = find(stabBox, (el) => el.tagName === "INPUT" && el.attributes["aria-label"] === "Сила гашения скачков маски");
    const stabVal = find(stabBox, (el) => String(el.className || "").includes("ths-mask-stab-val"));
    const smoothBtn = find(stabBox, (el) => el.tagName === "BUTTON" && el.textContent === "Сгладить");
    const envBtn = find(stabBox, (el) => el.tagName === "BUTTON" && el.textContent === "Без провалов");
    const applyBtn = find(stabBox, (el) => el.tagName === "BUTTON" && el.textContent === "Применить");
    const stabStatus = find(stabBox, (el) => String(el.className || "").includes("ths-mask-stab-status"));
    assert.ok(stabBox && stabBadge && stabRange && stabVal && smoothBtn && envBtn && applyBtn && stabStatus);
    assert.equal(stabBadge.textContent, "Выкл");
    assert.equal(applyBtn.disabled, true);

    // Simulate calculated server mask on optical_flow clip
    const source = { frames: 4, width: 120, height: 120, fingerprint: "stab-ui-fp" };
    editor.state.source = source;
    editor.state.frameCount = 4;
    editor.document.source = source;
    editor.document.frames = { "0": { events: [{ type: "rect", mode: "add", x: 0.1, y: 0.1, w: 0.4, h: 0.4 }] } };
    editor.commit();
    await editor.applyExecuted({
        universal_mask_meta: [{
            source,
            has_mask: true,
            anchors: [0],
            mask_postprocess: { grow: 0, feather: 0 },
            stabilize: { strength: 0, mode: "smooth", applied: false, stats: { before: { mean_jump_pct: 40, max_jump_pct: 80 }, after: { mean_jump_pct: 40, max_jump_pct: 80 } }, elapsed_sec: 0 },
        }],
        universal_mask_frames: [{ frame: 0 }, { frame: 1 }, { frame: 2 }, { frame: 3 }],
    });
    assert.equal(applyBtn.disabled, true, "apply stays disabled while strength=0 matches server");

    // Drag slider to 3 (input updates readout/badge without submitting, change submits scoped preview)
    stabRange.value = "3";
    stabRange.dispatchEvent({ type: "input" });
    assert.equal(stabVal.textContent, "3");
    assert.equal(stabBadge.textContent, "Сглаж. · 3");
    assert.equal(applyBtn.disabled, false);
    assert.equal(submitted.length, 0);

    stabRange.dispatchEvent({ type: "change" });
    await new Promise((resolve) => setTimeout(resolve, 0));
    assert.equal(submitted.length, 1, "releasing slider with computed mask auto-submits scoped stabilize preview");
    const sentDoc = JSON.parse(widgets[0].value);
    assert.deepEqual(sentDoc.stabilize, { strength: 3, mode: "smooth" });

    // Server returns stabilized preview + metrics
    await editor.applyExecuted({
        prompt_id: editor.state.pendingPreview.promptId,
        universal_mask_meta: [{
            source,
            has_mask: true,
            anchors: [0],
            mask_postprocess: { grow: 0, feather: 0, stabilize: { strength: 3, mode: "smooth" } },
            stabilize: {
                strength: 3,
                mode: "smooth",
                applied: true,
                stats: { before: { mean_jump_pct: 40.5, max_jump_pct: 82.0 }, after: { mean_jump_pct: 4.2, max_jump_pct: 9.5 } },
                elapsed_sec: 0.12,
            },
        }],
        universal_mask_frames: [{ frame: 0 }, { frame: 1 }, { frame: 2 }, { frame: 3 }],
    });
    assert.match(stabStatus.textContent, /Скачки: 82% → 9\.5% \(ср\. 40\.5% → 4\.2%\) · 0\.12с/);

    // Switch mode to "Без провалов" -> auto-applies & updates badge
    envBtn.click();
    await new Promise((resolve) => setTimeout(resolve, 0));
    assert.equal(submitted.length, 2);
    assert.equal(JSON.parse(widgets[0].value).stabilize.mode, "envelope");
    assert.equal(stabBadge.textContent, "Без провалов · 3");
    await editor.applyExecuted({
        prompt_id: editor.state.pendingPreview.promptId,
        universal_mask_meta: [{
            source,
            has_mask: true,
            anchors: [0],
            mask_postprocess: { grow: 0, feather: 0, stabilize: { strength: 3, mode: "envelope" } },
            stabilize: {
                strength: 3,
                mode: "envelope",
                applied: true,
                stats: { before: { mean_jump_pct: 40.5, max_jump_pct: 82.0 }, after: { mean_jump_pct: 3.1, max_jump_pct: 6.4 } },
                elapsed_sec: 0.08,
            },
        }],
        universal_mask_frames: [{ frame: 0 }, { frame: 1 }, { frame: 2 }, { frame: 3 }],
    });
    assert.equal(envBtn.attributes["aria-pressed"], "true");
    assert.equal(smoothBtn.attributes["aria-pressed"], "false");

    // Undo restores previous stabilize mode without staling preview
    const undoBtn = find(editor.root, (el) => el.tagName === "BUTTON" && el.attributes["aria-label"] === "Отменить");
    undoBtn.click();
    assert.equal(smoothBtn.attributes["aria-pressed"], "true");
    assert.equal(editor.state.previewStale, false);

    // Reload via onConfigure restores stabilize settings
    const reloadNode = {
        id: 56,
        widgets: [
            { name: "mask_data", value: "{}", options: {} },
            { name: "tracking_mode", value: "static" },
            { name: "grow", value: 0 },
            { name: "feather", value: 0 },
            { name: "start_frame", value: 0 },
            { name: "end_frame", value: -1 },
        ],
        graph: { setDirtyCanvas() {} },
        addDOMWidget(_n, _t, root) { this.root = root; },
        onConfigure(cfg) { this.widgets[0].value = cfg.widgets_values[0]; },
    };
    const edReload = createUniversalMaskEditor(reloadNode, { app: null, api: null });
    reloadNode.onConfigure({
        widgets_values: [JSON.stringify({ version: 1, tracking_mode: "static", stabilize: { strength: 4, mode: "envelope" }, frames: {} })],
    });
    const rRange = find(edReload.root, (el) => el.tagName === "INPUT" && el.attributes["aria-label"] === "Сила гашения скачков маски");
    const rEnv = find(edReload.root, (el) => el.tagName === "BUTTON" && el.textContent === "Без провалов");
    const rBadge = find(edReload.root, (el) => String(el.className || "").includes("ths-mask-stab-badge"));
    assert.equal(rRange.value, "4");
    assert.equal(rEnv.attributes["aria-pressed"], "true");
    assert.equal(rBadge.textContent, "Без провалов · 4");

    // SAM3 tracked mode: stabilize slider & Применить submit tracked SAM3 preview and allow reverting to 0
    const samSubmitted = [];
    const samApi = {
        async queuePrompt(_idx, prompt) {
            samSubmitted.push(prompt);
            return { prompt_id: `sam-stab-${samSubmitted.length}` };
        },
        addEventListener() {},
        removeEventListener() {},
    };
    const samWidgets = [
        {
            name: "mask_data",
            value: JSON.stringify({
                version: 1,
                source: { frames: 3, width: 120, height: 120, fingerprint: "sam-stab-fp" },
                tracking_mode: "sam3",
                sam3: { action: "track", frame: 0, direction: "both", seed_token: "tok-s", prompt: { frame: 0, points: [[0.5, 0.5]], labels: [1] } },
                frames: {},
            }),
            options: {},
        },
        { name: "tracking_mode", value: "sam3" },
        { name: "grow", value: 0 },
        { name: "feather", value: 0 },
        { name: "start_frame", value: 0 },
        { name: "end_frame", value: -1 },
    ];
    const samApp = {
        graph: {},
        async graphToPrompt() {
            return {
                output: {
                    "1": { class_type: "LoadVideo", inputs: {} },
                    "57": {
                        class_type: "THSUniversalMaskEditor",
                        inputs: {
                            images: ["1", 0],
                            mask_data: samWidgets[0].value,
                            tracking_mode: samWidgets[1].value,
                            grow: 0,
                            feather: 0,
                            start_frame: 0,
                            end_frame: -1,
                        },
                    },
                },
            };
        },
    };
    const samNode = { id: 57, widgets: samWidgets, graph: { setDirtyCanvas() {} }, addDOMWidget(_n, _t, root) { this.root = root; } };
    const samEd = createUniversalMaskEditor(samNode, { app: samApp, api: samApi });
    await samEd.applyExecuted({
        universal_mask_meta: [{
            source: { frames: 3, width: 120, height: 120, fingerprint: "sam-stab-fp" },
            has_mask: true,
            mask_postprocess: { grow: 0, feather: 0 },
            sam3: { frame_ready: true, track_ready: true, frame: 0, seed_token: "tok-s", direction: "both", computed_frames: [0, 1, 2] },
            stabilize: { strength: 0, mode: "smooth", applied: false, stats: { before: { mean_jump_pct: 12, max_jump_pct: 25 }, after: { mean_jump_pct: 12, max_jump_pct: 25 } }, elapsed_sec: 0 },
        }],
        universal_mask_frames: [{ frame: 0 }, { frame: 1 }, { frame: 2 }],
    });
    const samRange = find(samEd.root, (el) => el.tagName === "INPUT" && el.attributes["aria-label"] === "Сила гашения скачков маски");
    const samApply = find(samEd.root, (el) => el.tagName === "BUTTON" && el.textContent === "Применить");
    const samStabStatus = find(samEd.root, (el) => String(el.className || "").includes("ths-mask-stab-status"));
    samRange.value = "2";
    samRange.dispatchEvent({ type: "input" });
    samApply.click();
    await new Promise((resolve) => setTimeout(resolve, 0));
    assert.equal(samSubmitted.length, 1);
    const samPayload = JSON.parse(samSubmitted[0].output["57"].inputs.mask_data);
    assert.equal(samPayload.sam3.action, "track");
    assert.deepEqual(samPayload.stabilize, { strength: 2, mode: "smooth" });
    await samEd.applyExecuted({
        prompt_id: samEd.state.pendingPreview.promptId,
        universal_mask_meta: [{
            source: { frames: 3, width: 120, height: 120, fingerprint: "sam-stab-fp" },
            has_mask: true,
            mask_postprocess: { grow: 0, feather: 0, stabilize: { strength: 2, mode: "smooth" } },
            sam3: { frame_ready: true, track_ready: true, frame: 0, seed_token: "tok-s", direction: "both", computed_frames: [0, 1, 2] },
            stabilize: { strength: 2, mode: "smooth", applied: true, stats: { before: { mean_jump_pct: 12, max_jump_pct: 25 }, after: { mean_jump_pct: 3.5, max_jump_pct: 7.0 } }, elapsed_sec: 0.05 },
        }],
        universal_mask_frames: [{ frame: 0 }, { frame: 1 }, { frame: 2 }],
    });
    assert.match(samStabStatus.textContent, /Скачки: 25% → 7% \(ср\. 12% → 3\.5%\) · 0\.05с/);

    // Revert strength back to 0 and apply
    samRange.value = "0";
    samRange.dispatchEvent({ type: "input" });
    assert.equal(samApply.disabled, false, "apply is enabled when reverting active stabilization back to 0");
    samRange.dispatchEvent({ type: "change" });
    await new Promise((resolve) => setTimeout(resolve, 0));
    assert.equal(samSubmitted.length, 2);
    assert.deepEqual(JSON.parse(samWidgets[0].value).stabilize, { strength: 0, mode: "smooth" });
}

console.log("mask_postprocess: PASS");
