import assert from "node:assert/strict";

class FakeElement {
    constructor(tagName) {
        this.tagName = String(tagName || "DIV").toUpperCase();
        this.children = [];
        this.attributes = {};
        this.dataset = {};
        this.style = {};
        this.listeners = new Map();
        this.parentNode = null;
        this._text = "";
        this.value = "";
        this.disabled = false;
        this.className = "";
        this.isContentEditable = false;
        this.classList = {
            add: (...names) => {
                const set = new Set(String(this.className || "").split(/\s+/).filter(Boolean));
                for (const name of names) set.add(name);
                this.className = [...set].join(" ");
            },
            remove: (...names) => {
                const drop = new Set(names);
                this.className = String(this.className || "").split(/\s+/).filter((item) => item && !drop.has(item)).join(" ");
            },
            contains: (name) => String(this.className || "").split(/\s+/).includes(name),
        };
    }
    set textContent(value) { this._text = String(value ?? ""); }
    get textContent() { return this._text + this.children.map((child) => child.textContent).join(""); }
    append(...nodes) {
        for (const node of nodes) {
            if (!node) continue;
            if (typeof node === "string") this._text += node;
            else { node.parentNode = this; this.children.push(node); }
        }
    }
    after(node) { this.parentNode?.append(node); }
    replaceChildren(...nodes) { this.children = []; this._text = ""; this.append(...nodes); }
    setAttribute(name, value) {
        this.attributes[name] = String(value);
        if (name.startsWith("data-")) {
            const camel = name.slice(5).replace(/-([a-z])/g, (_, ch) => ch.toUpperCase());
            this.dataset[camel] = String(value);
        }
    }
    getAttribute(name) { return this.attributes[name] ?? null; }
    removeAttribute(name) { delete this.attributes[name]; }
    addEventListener(type, fn) { const list = this.listeners.get(type) || []; list.push(fn); this.listeners.set(type, list); }
    removeEventListener(type, fn) { this.listeners.set(type, (this.listeners.get(type) || []).filter((item) => item !== fn)); }
    dispatchEvent(event) {
        const payload = { target: this, currentTarget: this, ...event };
        for (const fn of [...(this.listeners.get(event.type) || [])]) fn(payload);
        return !payload.defaultPrevented;
    }
    click() { this.dispatchEvent({ type: "click" }); }
    remove() {}
    focus() {}
    getBoundingClientRect() { return { left: 0, top: 0, width: 640, height: 360 }; }
    setPointerCapture() {}
    releasePointerCapture() {}
}

class FakeContext {
    constructor() {
        this.draws = [];
        this.ops = [];
        this.globalAlpha = 1;
        this.globalCompositeOperation = "source-over";
    }
    save() {}
    restore() { this.globalCompositeOperation = "source-over"; }
    setTransform() {}
    clearRect() {}
    fillRect() { this.ops.push({ op: "fillRect", gco: this.globalCompositeOperation }); }
    strokeRect() { this.ops.push({ op: "strokeRect", gco: this.globalCompositeOperation }); }
    setLineDash() {}
    fillText() {}
    beginPath() {}
    rect() {}
    moveTo() {}
    lineTo() {}
    arc() { this.ops.push({ op: "arc", gco: this.globalCompositeOperation }); }
    closePath() {}
    fill() { this.ops.push({ op: "fill", gco: this.globalCompositeOperation }); }
    stroke() { this.ops.push({ op: "stroke", gco: this.globalCompositeOperation }); }
    clip() {}
    drawImage(...args) { this.draws.push(args[0]); }
    getImageData(_x, _y, width, height) { return { width, height, data: new Uint8ClampedArray(width * height * 4) }; }
    putImageData() {}
}

class FakeCanvas extends FakeElement {
    constructor() {
        super("canvas");
        this.width = 640;
        this.height = 360;
        this.context = new FakeContext();
    }
    getContext() { return this.context; }
}

const canvases = [];
globalThis.document = {
    activeElement: null,
    createElement(tag) {
        if (String(tag).toLowerCase() === "canvas") {
            const canvas = new FakeCanvas();
            canvases.push(canvas);
            return canvas;
        }
        return new FakeElement(tag);
    },
};
globalThis.window = { devicePixelRatio: 1, addEventListener() {}, removeEventListener() {} };

const { createUniversalMaskEditor } = await import("../web/universal_mask_editor.js");

function find(root, predicate) {
    if (!root) return null;
    if (predicate(root)) return root;
    for (const child of root.children || []) { const hit = find(child, predicate); if (hit) return hit; }
    return null;
}
function findAll(root, predicate, acc = []) {
    if (!root) return acc;
    if (predicate(root)) acc.push(root);
    for (const child of root.children || []) findAll(child, predicate, acc);
    return acc;
}
function clickLayerById(root, layerId) {
    const row = findAll(root, (el) => String(el.className || "").includes("ths-layer-item"))
        .find((el) => el.attributes["data-layer-id"] === layerId || el.dataset?.layerId === layerId);
    const mainBtn = find(row, (el) => el.tagName === "BUTTON" && String(el.className || "").includes("ths-layer-main"));
    mainBtn.click();
}
function findButton(root, text) {
    return find(root, (el) => el.tagName === "BUTTON" && (el._text === text || el.textContent === text || el.attributes["aria-label"] === text));
}
function createEditor(mode = "sam3") {
    const startIdx = canvases.length;
    const submitted = [];
    const api = {
        queuePrompt: async (_n, prompt) => { submitted.push(prompt); return { prompt_id: `p-${submitted.length}` }; },
        addEventListener() {},
        removeEventListener() {},
    };
    const app = {
        graph: {},
        queuePrompt: async () => ({ prompt_id: "queue-1" }),
        graphToPrompt: async () => ({
            output: {
                "1": { class_type: "LoadVideo", inputs: {} },
                "2": { class_type: "THSUniversalMaskEditor", inputs: { images: ["1", 0] } },
            },
        }),
    };
    const widgets = [
        { name: "mask_data", value: "{}", options: {} },
        { name: "tracking_mode", value: mode },
        { name: "grow", value: 0 },
        { name: "feather", value: 0 },
        { name: "start_frame", value: 0 },
        { name: "end_frame", value: -1 },
        { name: "fps", value: 24 },
    ];
    const node = { id: 2, widgets, properties: {}, graph: { setDirtyCanvas() {} }, addDOMWidget(_n, _t, root) { this.root = root; } };
    const editor = createUniversalMaskEditor(node, { app, api });
    const maskContext = canvases[startIdx + 1].context;
    return { editor, node, widgets, maskContext, submitted };
}
function click(editor, x, y, extra = {}) {
    editor.canvas.dispatchEvent({ type: "pointerdown", button: 0, pointerId: 1, clientX: x, clientY: y, preventDefault() {}, ...extra });
    editor.canvas.dispatchEvent({ type: "pointerup", button: 0, pointerId: 1, clientX: x, clientY: y, preventDefault() {}, ...extra });
}
const tick = () => new Promise((resolve) => setImmediate(resolve));

// 1. SAM3 box object accepts same-frame +/- points & right-click deletes point without deleting box.
{
    const { editor } = createEditor("sam3");
    const source = { frames: 3, width: 640, height: 360, fingerprint: "clip-box-pts" };
    const srcImg = { naturalWidth: 640, naturalHeight: 360 };
    editor.state.source = source;
    editor.state.frameCount = 3;
    editor.document.source = source;
    editor.state.frameItems.set(0, { sourceImage: srcImg });
    editor.state.previews.set(0, { sourceImage: srcImg });
    editor.setFrame(0, { load: false });

    findButton(editor.root, "Прямоугольник").click();
    editor.canvas.dispatchEvent({ type: "pointerdown", button: 0, pointerId: 1, clientX: 64, clientY: 36, preventDefault() {} });
    editor.canvas.dispatchEvent({ type: "pointermove", pointerId: 1, clientX: 256, clientY: 180 });
    editor.canvas.dispatchEvent({ type: "pointerup", button: 0, pointerId: 1, clientX: 256, clientY: 180 });

    findButton(editor.root, "Добавить к объекту").click();
    click(editor, 320, 180);
    await tick();
    const boxObj = editor.document.sam3.prompt || editor.document.sam3.objects?.[0];
    assert.ok(boxObj && Number(boxObj.w) > 0, "SAM3 box object preserved");
    assert.deepEqual(boxObj.points, [[0.5, 0.5]], "same-frame + point added to box object");
    assert.deepEqual(boxObj.labels, [1]);

    // Simulate frame response completing before right-click delete (since pendingPreview blocks right-click while running).
    await editor.applyExecuted({
        prompt_id: editor.state.pendingPreview.promptId,
        universal_mask_meta: [{ source, has_mask: true, sam3: { frame_ready: true, track_ready: false, frame: 0, seed_token: "tok-box-1", computed_frames: [0] } }],
        universal_mask_frame_patch: [{ frame: 0, mask: "data:image/png;base64,m", edit_base: "data:image/png;base64,eb" }],
    });

    editor.canvas.dispatchEvent({ type: "contextmenu", button: 2, clientX: 320, clientY: 180, preventDefault() {} });
    await tick();
    const remainingBox = editor.document.sam3.prompt || editor.document.sam3.objects?.[0];
    assert.ok(remainingBox && Number(remainingBox.w) > 0, "deleting point keeps the SAM3 box object alive");
    assert.equal(remainingBox.points, undefined);
    editor.destroy();
}

// 2. SAM3 mode allows toggling "Рамка: выделять объект (Вкл)" OFF to draw a plain geometric rect overlay.
{
    const { editor } = createEditor("sam3");
    const source = { frames: 2, width: 640, height: 360, fingerprint: "clip-plain-rect" };
    const srcImg = { naturalWidth: 640, naturalHeight: 360 };
    editor.state.source = source;
    editor.state.frameCount = 2;
    editor.document.source = source;
    editor.state.frameItems.set(0, { sourceImage: srcImg });
    editor.state.previews.set(0, { sourceImage: srcImg });
    editor.setFrame(0, { load: false });

    const refineBtn = findButton(editor.root, "Рамка: выделять объект (Вкл)");
    assert.notEqual(refineBtn.style.display, "none", "Рамка: выделять объект (Вкл) is accessible in SAM3 mode");
    refineBtn.click(); // turns OFF object segmentation
    findButton(editor.root, "Прямоугольник").click();
    editor.canvas.dispatchEvent({ type: "pointerdown", button: 0, pointerId: 2, clientX: 64, clientY: 36, preventDefault() {} });
    editor.canvas.dispatchEvent({ type: "pointermove", pointerId: 2, clientX: 192, clientY: 144 });
    editor.canvas.dispatchEvent({ type: "pointerup", button: 0, pointerId: 2, clientX: 192, clientY: 144 });

    const lastEv = editor.document.frames["0"].events.at(-1);
    assert.equal(lastEv.type, "rect");
    assert.equal(Boolean(lastEv.refine), false, "plain rectangle has refine:false");
    assert.equal(lastEv.refine_method, undefined);
    assert.equal(editor.document.sam3?.prompt, undefined, "plain rectangle does not become a SAM3 prompt");
    editor.destroy();
}

// 3. Pen tool supports "Вырезать пером" (polygon mode: "erase").
{
    const { editor } = createEditor("static");
    const source = { frames: 2, width: 640, height: 360, fingerprint: "clip-pen-erase" };
    const srcImg = { naturalWidth: 640, naturalHeight: 360 };
    editor.state.source = source;
    editor.state.frameCount = 2;
    editor.document.source = source;
    editor.state.frameItems.set(0, { sourceImage: srcImg });
    editor.state.previews.set(0, { sourceImage: srcImg });
    editor.setFrame(0, { load: false });

    findButton(editor.root, "Перо").click();
    const penEraseBtn = findButton(editor.root, "Вырезать пером");
    assert.equal(penEraseBtn.style.display, "inline-flex", "Pen erase toggle appears when Pen is selected");
    penEraseBtn.click();

    click(editor, 100, 100, { pointerId: 1 });
    click(editor, 200, 100, { pointerId: 2 });
    click(editor, 150, 200, { pointerId: 3 });
    editor.root.dispatchEvent({ type: "keydown", key: "Enter", preventDefault() {}, stopPropagation() {} });

    const poly = editor.document.frames["0"].events.at(-1);
    assert.equal(poly.type, "polygon");
    assert.equal(poly.mode, "erase", "Pen erase emits polygon with mode='erase'");
    editor.destroy();
}

// 4. Multi-layer applyFramePatch preserves other layers across other frames & multi-layer Undo uses layerEditBaseImages.
{
    const { editor, maskContext } = createEditor("sam3");
    const source = { frames: 3, width: 640, height: 360, fingerprint: "clip-ml-patch" };
    const srcImg = { naturalWidth: 640, naturalHeight: 360, tag: "s" };
    const flowImg0 = { naturalWidth: 640, naturalHeight: 360, tag: "flow-0" };
    const flowImg1 = { naturalWidth: 640, naturalHeight: 360, tag: "flow-1" };
    const samImg0 = { naturalWidth: 640, naturalHeight: 360, tag: "sam-0" };
    const samImg1 = { naturalWidth: 640, naturalHeight: 360, tag: "sam-1" };

    editor.state.source = source;
    editor.state.frameCount = 3;
    editor.document.source = source;
    findButton(editor.root, "− Вырез").click();
    assert.equal(editor.document.layers[1].blend, "subtract", "− Вырез quick button creates a subtract layer");
    const samId = editor.document.layers[0].id;
    const flowId = editor.document.layers[1].id;

    // Seed cached multi-layer descriptors on frames 0 and 1
    editor.state.frameItems.set(0, {
        source: srcImg,
        mask: "m0",
        has_layer_masks: true,
        layer_masks: { [samId]: "s0", [flowId]: "f0" },
        layer_edit_bases: { [flowId]: "zero" },
    });
    editor.state.frameItems.set(1, {
        source: srcImg,
        mask: "m1",
        has_layer_masks: true,
        layer_masks: { [samId]: "s1", [flowId]: "f1" },
    });
    editor.state.previews.set(0, {
        sourceImage: srcImg,
        has_layer_masks: true,
        layerMaskImages: new Map([[samId, samImg0], [flowId, flowImg0]]),
        layerEditBaseImages: new Map([[flowId, "zero"]]),
    });
    editor.state.previews.set(1, {
        sourceImage: srcImg,
        has_layer_masks: true,
        layerMaskImages: new Map([[samId, samImg1], [flowId, flowImg1]]),
    });

    // Switch to SAM3 layer, click point -> applyExecuted receives frame patch for frame 0
    clickLayerById(editor.root, samId);
    editor.setFrame(0, { load: false });
    click(editor, 160, 120);
    await tick();
    await editor.applyExecuted({
        prompt_id: editor.state.pendingPreview.promptId,
        universal_mask_meta: [{
            source,
            has_mask: true,
            has_per_layer_masks: true,
            active_layer_id: samId,
            layers: [
                { id: samId, type: "sam3", blend: "add", enabled: true, has_mask: true, sam3: { frame_ready: true, track_ready: false, frame: 0, seed_token: "t-ml", computed_frames: [0] } },
                { id: flowId, type: "optical_flow", blend: "subtract", enabled: true, has_mask: true },
            ],
            sam3: { frame_ready: true, track_ready: false, frame: 0, direction: "both", seed_token: "t-ml", computed_frames: [0] },
        }],
        universal_mask_frame_patch: [{
            frame: 0,
            mask: "m0-new",
            edit_base: "eb0-new",
            has_layer_masks: true,
            layer_masks: { [samId]: "s0-new", [flowId]: "f0" },
        }],
    });

    const fi1 = editor.state.frameItems.get(1);
    assert.equal(fi1.has_layer_masks, true, "applyFramePatch keeps has_layer_masks on other frames");
    assert.equal(fi1.layer_masks[flowId], "f1", "applyFramePatch keeps companion layer_masks on frame 1");
    assert.equal(editor.state.previews.get(1).layerMaskImages.get(flowId), flowImg1, "companion Image cache preserved on frame 1");

    // Test clean Undo on flow layer with layer_edit_bases = "zero" (no baked post-overlay mask!)
    clickLayerById(editor.root, flowId);
    editor.setFrame(0, { load: false });
    editor.state.serverLayerSignatures.set(flowId, "stale-sig");
    editor.document.frames["0"] = { inherit: true, events: [{ type: "stroke", mode: "add", radius: 0.04, points: [[0.2, 0.2]] }] };
    editor.commit();
    await editor.applyExecuted({
        universal_mask_meta: [{
            source,
            has_mask: true,
            has_per_layer_masks: true,
            active_layer_id: flowId,
            layers: [
                { id: samId, type: "sam3", blend: "add", enabled: true, has_mask: true, sam3: { frame_ready: true, track_ready: true, frame: 0, seed_token: "t-ml" } },
                { id: flowId, type: "optical_flow", blend: "subtract", enabled: true, has_mask: true },
            ],
        }],
        universal_mask_frames: [{ frame: 0 }],
    });
    editor.state.previews.set(0, {
        sourceImage: srcImg,
        has_layer_masks: true,
        layerMaskImages: new Map([[samId, samImg0], [flowId, flowImg0]]),
        layerEditBaseImages: new Map([[flowId, "zero"]]),
    });
    findButton(editor.root, "Кисть").click();
    click(editor, 200, 150, { pointerId: 9 });
    assert.equal(editor.document.frames["0"].events.length, 2);
    maskContext.draws.length = 0;
    findButton(editor.root, "Отменить").click();
    assert.ok(!maskContext.draws.includes(flowImg0), "Undo uses pre-overlay layerEditBaseImages='zero', not post-overlay flowImg0");
    editor.destroy();
}

// 5. Drawing a 2nd refined rect on same frame keeps 1st refined rect rawMaskImage visible.
{
    const { editor, maskContext } = createEditor("optical_flow");
    const source = { frames: 2, width: 640, height: 360, fingerprint: "clip-2nd-refine" };
    const srcImg = { naturalWidth: 640, naturalHeight: 360, tag: "s" };
    const rawImg = { naturalWidth: 640, naturalHeight: 360, tag: "refined-1-raw" };
    const mImg = { naturalWidth: 640, naturalHeight: 360, tag: "refined-1-mask" };
    editor.state.source = source;
    editor.state.frameCount = 2;
    editor.document.source = source;
    editor.state.frameItems.set(0, { sourceImage: srcImg });
    editor.state.previews.set(0, { sourceImage: srcImg });
    editor.setFrame(0, { load: false });

    findButton(editor.root, "Рамка: обычная область (Выкл)").click();
    editor.canvas.dispatchEvent({ type: "pointerdown", button: 0, pointerId: 1, clientX: 50, clientY: 50, preventDefault() {} });
    editor.canvas.dispatchEvent({ type: "pointermove", pointerId: 1, clientX: 150, clientY: 150 });
    editor.canvas.dispatchEvent({ type: "pointerup", button: 0, pointerId: 1, clientX: 150, clientY: 150 });
    await editor.applyExecuted({
        universal_mask_meta: [{ source, has_mask: true, anchors: [0] }],
        universal_mask_frames: [{ frame: 0, mask: { data_url: "m0" }, raw_mask: { data_url: "r0" }, edit_base: { data_url: "eb0" } }],
    });
    editor.state.previews.set(0, { sourceImage: srcImg, maskImage: mImg, rawMaskImage: rawImg });

    maskContext.draws.length = 0;
    editor.canvas.dispatchEvent({ type: "pointerdown", button: 0, pointerId: 2, clientX: 300, clientY: 100, preventDefault() {} });
    editor.canvas.dispatchEvent({ type: "pointermove", pointerId: 2, clientX: 450, clientY: 250 });
    editor.canvas.dispatchEvent({ type: "pointerup", button: 0, pointerId: 2, clientX: 450, clientY: 250 });
    assert.ok(maskContext.draws.includes(rawImg), "drawing 2nd refined rect keeps 1st refined rect rawMaskImage visible");
    editor.destroy();
}

// 6. Optical Flow eraser before first server run sets inherit: true instead of wiping frame.
{
    const { editor } = createEditor("optical_flow");
    const source = { frames: 4, width: 640, height: 360, fingerprint: "clip-early-erase" };
    const srcImg = { naturalWidth: 640, naturalHeight: 360 };
    editor.state.source = source;
    editor.state.frameCount = 4;
    editor.document.source = source;
    for (const f of [0, 2]) {
        editor.state.frameItems.set(f, { sourceImage: srcImg });
        editor.state.previews.set(f, { sourceImage: srcImg });
    }
    editor.setFrame(0, { load: false });
    click(editor, 100, 100, { pointerId: 1 });
    editor.setFrame(2, { load: false });
    findButton(editor.root, "Ластик").click();
    click(editor, 120, 120, { pointerId: 2 });
    assert.equal(editor.document.frames["2"].inherit, true, "erasing on another frame before server preview inherits prior mask instead of blanking");
    editor.destroy();
}

// 7. Single-layer -> multi-layer applyFramePatch promotes serverSingleLayerId cache to other frames.
{
    const { editor } = createEditor("sam3");
    const source = { frames: 2, width: 640, height: 360, fingerprint: "clip-promote-single" };
    const srcImg = { naturalWidth: 640, naturalHeight: 360, tag: "s" };
    const prevRaw = { naturalWidth: 640, naturalHeight: 360, tag: "l1-raw-f1" };
    const prevMask = { naturalWidth: 640, naturalHeight: 360, tag: "l1-mask-f1" };
    editor.state.source = source;
    editor.state.frameCount = 2;
    editor.document.source = source;

    const l1 = editor.document.layers[0].id;
    await editor.applyExecuted({
        universal_mask_meta: [{ source, has_mask: true, sam3: { frame_ready: true, track_ready: true, frame: 0, seed_token: "t-single" } }],
        universal_mask_frames: [{ frame: 0 }, { frame: 1 }],
    });
    assert.equal(editor.state.serverSingleLayerId, l1);
    editor.state.frameItems.set(0, { source: srcImg, mask: "m0", raw_mask: "r0" });
    editor.state.frameItems.set(1, { source: srcImg, mask: "m1", raw_mask: "r1", edit_base: "eb1" });
    editor.state.previews.set(0, { sourceImage: srcImg, maskImage: prevMask, rawMaskImage: prevRaw });
    editor.state.previews.set(1, { sourceImage: srcImg, maskImage: prevMask, rawMaskImage: prevRaw, editBaseImage: prevRaw });

    findButton(editor.root, "+ SAM3").click();
    const l2 = editor.document.layers[1].id;
    findButton(editor.root, "Выбрать объект").click();
    editor.setFrame(0, { load: false });
    click(editor, 120, 90);
    await tick();
    await editor.applyExecuted({
        prompt_id: editor.state.pendingPreview.promptId,
        universal_mask_meta: [{
            source,
            has_mask: true,
            has_per_layer_masks: true,
            active_layer_id: l2,
            layers: [
                { id: l1, type: "sam3", blend: "add", enabled: true, has_mask: true, sam3: { frame_ready: true, track_ready: true, frame: 0, seed_token: "t-single" } },
                { id: l2, type: "sam3", blend: "add", enabled: true, has_mask: true, sam3: { frame_ready: true, track_ready: false, frame: 0, seed_token: "t-l2", computed_frames: [0] } },
            ],
            sam3: { frame_ready: true, track_ready: false, frame: 0, seed_token: "t-l2", computed_frames: [0] },
        }],
        universal_mask_frame_patch: [{
            frame: 0,
            mask: "m0-both",
            has_layer_masks: true,
            layer_masks: { [l1]: "r0", [l2]: "l2-m0" },
        }],
    });
    const fi1 = editor.state.frameItems.get(1);
    assert.equal(fi1.has_layer_masks, true, "frame 1 upgraded to multi-layer descriptors");
    assert.equal(fi1.layer_masks[l1], "r1", "single-layer raw_mask promoted to layer 1 on frame 1");
    assert.equal(editor.state.previews.get(1).layerMaskImages.get(l1), prevRaw, "single-layer rawMaskImage promoted to layerMaskImages on frame 1");
    editor.destroy();
}

// 8. Manual rect/brush outside SAM3 computed_frames stays visible after SAM3 framePatch clears previewStale.
{
    const { editor, maskContext } = createEditor("sam3");
    const source = { frames: 3, width: 640, height: 360, fingerprint: "clip-oob-overlay" };
    const srcImg = { naturalWidth: 640, naturalHeight: 360 };
    editor.state.source = source;
    editor.state.frameCount = 3;
    editor.document.source = source;
    editor.state.frameItems.set(0, { sourceImage: srcImg });
    editor.state.frameItems.set(2, { sourceImage: srcImg });
    editor.state.previews.set(0, { sourceImage: srcImg });
    editor.state.previews.set(2, { sourceImage: srcImg });

    // Plain rect on frame 0
    editor.setFrame(0, { load: false });
    findButton(editor.root, "Рамка: выделять объект (Вкл)").click();
    findButton(editor.root, "Прямоугольник").click();
    editor.canvas.dispatchEvent({ type: "pointerdown", button: 0, pointerId: 1, clientX: 40, clientY: 40, preventDefault() {} });
    editor.canvas.dispatchEvent({ type: "pointermove", pointerId: 1, clientX: 160, clientY: 140 });
    editor.canvas.dispatchEvent({ type: "pointerup", button: 0, pointerId: 1, clientX: 160, clientY: 140 });

    // SAM3 click on frame 2 returns computed_frames: [2] and sets previewStale = false
    editor.setFrame(2, { load: false });
    findButton(editor.root, "Выбрать объект").click();
    click(editor, 320, 180, { pointerId: 2 });
    await tick();
    await editor.applyExecuted({
        prompt_id: editor.state.pendingPreview.promptId,
        universal_mask_meta: [{ source, has_mask: true, sam3: { frame_ready: true, track_ready: false, frame: 2, seed_token: "t-f2", computed_frames: [2] } }],
        universal_mask_frame_patch: [{ frame: 2, mask: "m2", edit_base: "eb2" }],
    });

    // Switch back to frame 0 (outside computed_frames): draft rect must draw even without stale flag
    maskContext.ops.length = 0;
    editor.setFrame(0, { load: false });
    assert.ok(maskContext.ops.some((op) => op.op === "fillRect"), "manual rect outside SAM3 computed_frames draws on frame 0");
    editor.destroy();
}

// 9. Inherited frame preserves 1st refined rect rawMaskImage when drawing 2nd refined rect.
{
    const { editor, maskContext } = createEditor("optical_flow");
    const source = { frames: 3, width: 640, height: 360, fingerprint: "clip-inherit-refine" };
    const srcImg = { naturalWidth: 640, naturalHeight: 360, tag: "s" };
    const rawImg2 = { naturalWidth: 640, naturalHeight: 360, tag: "inherit-refined-raw" };
    const mImg2 = { naturalWidth: 640, naturalHeight: 360, tag: "inherit-refined-mask" };
    editor.state.source = source;
    editor.state.frameCount = 3;
    editor.document.source = source;
    for (const f of [0, 2]) {
        editor.state.frameItems.set(f, { sourceImage: srcImg });
        editor.state.previews.set(f, { sourceImage: srcImg });
    }
    editor.setFrame(0, { load: false });
    findButton(editor.root, "Кисть").click();
    click(editor, 80, 80, { pointerId: 1 });
    await editor.applyExecuted({
        universal_mask_meta: [{ source, has_mask: true, anchors: [0] }],
        universal_mask_frames: [{ frame: 0, mask: { data_url: "m0" } }, { frame: 2, mask: { data_url: "m2p" }, edit_base: { data_url: "eb2p" } }],
    });
    const propImg = { naturalWidth: 640, naturalHeight: 360, tag: "prop-2" };
    editor.state.previews.set(0, { sourceImage: srcImg, maskImage: propImg });
    editor.state.previews.set(2, { sourceImage: srcImg, maskImage: propImg, editBaseImage: propImg });
    editor.setFrame(2, { load: false });
    findButton(editor.root, "Рамка: обычная область (Выкл)").click();
    findButton(editor.root, "Прямоугольник").click();
    editor.canvas.dispatchEvent({ type: "pointerdown", button: 0, pointerId: 2, clientX: 100, clientY: 100, preventDefault() {} });
    editor.canvas.dispatchEvent({ type: "pointermove", pointerId: 2, clientX: 200, clientY: 200 });
    editor.canvas.dispatchEvent({ type: "pointerup", button: 0, pointerId: 2, clientX: 200, clientY: 200 });
    assert.equal(editor.document.frames["2"].inherit, true);

    await editor.applyExecuted({
        universal_mask_meta: [{ source, has_mask: true, anchors: [0, 2] }],
        universal_mask_frames: [{ frame: 0 }, { frame: 2, mask: { data_url: "m2" }, raw_mask: { data_url: "r2" } }],
    });
    editor.state.previews.set(2, { sourceImage: srcImg, maskImage: mImg2, rawMaskImage: rawImg2 });

    maskContext.draws.length = 0;
    editor.canvas.dispatchEvent({ type: "pointerdown", button: 0, pointerId: 3, clientX: 300, clientY: 80, preventDefault() {} });
    editor.canvas.dispatchEvent({ type: "pointermove", pointerId: 3, clientX: 420, clientY: 180 });
    editor.canvas.dispatchEvent({ type: "pointerup", button: 0, pointerId: 3, clientX: 420, clientY: 180 });
    assert.ok(maskContext.draws.includes(rawImg2), "inherited frame keeps 1st refined rect rawMaskImage visible when drawing 2nd refined rect");
    editor.destroy();
}

// 10. Disabling a layer on server clears serverLayerSignatures so re-enabling shows/replays draft strokes.
{
    const { editor } = createEditor("static");
    const source = { frames: 2, width: 640, height: 360, fingerprint: "clip-disable-sig" };
    const srcImg = { naturalWidth: 640, naturalHeight: 360 };
    editor.state.source = source;
    editor.state.frameCount = 2;
    editor.document.source = source;
    editor.state.frameItems.set(0, { sourceImage: srcImg });
    editor.state.previews.set(0, { sourceImage: srcImg });

    findButton(editor.root, "+ Статика").click();
    const l2 = editor.document.layers[1].id;
    editor.setFrame(0, { load: false });
    findButton(editor.root, "Кисть").click();
    click(editor, 100, 100, { pointerId: 1 });
    await editor.applyExecuted({
        universal_mask_meta: [{
            source,
            has_mask: true,
            has_per_layer_masks: true,
            active_layer_id: l2,
            layers: [
                { id: editor.document.layers[0].id, type: "static", blend: "add", enabled: true, has_mask: false },
                { id: l2, type: "static", blend: "add", enabled: true, has_mask: true },
            ],
        }],
        universal_mask_frames: [{ frame: 0 }],
    });
    assert.ok(editor.state.serverLayerSignatures.has(l2));

    // Server runs with layer 2 disabled -> serverLayerSignatures for l2 must be cleared.
    editor.document.layers[1].enabled = false;
    await editor.applyExecuted({
        universal_mask_meta: [{
            source,
            has_mask: false,
            has_per_layer_masks: true,
            active_layer_id: l2,
            layers: [
                { id: editor.document.layers[0].id, type: "static", blend: "add", enabled: true, has_mask: false },
                { id: l2, type: "static", blend: "add", enabled: false, has_mask: false },
            ],
        }],
        universal_mask_frames: [{ frame: 0 }],
    });
    assert.equal(editor.state.serverLayerSignatures.has(l2), false, "disabled layer signature cleared on server run");
    editor.destroy();
}

// 11. Eraser warning on empty add layer stays visible after pointerup (not overwritten by "dirty").
{
    const { editor } = createEditor("static");
    const source = { frames: 2, width: 640, height: 360, fingerprint: "clip-erase-warn" };
    const srcImg = { naturalWidth: 640, naturalHeight: 360 };
    editor.state.source = source;
    editor.state.frameCount = 2;
    editor.document.source = source;
    editor.state.frameItems.set(0, { sourceImage: srcImg });
    editor.state.previews.set(0, { sourceImage: srcImg });
    editor.setFrame(0, { load: false });

    findButton(editor.root, "Кисть").click();
    click(editor, 90, 90, { pointerId: 1 });
    findButton(editor.root, "+ Статика").click();
    findButton(editor.root, "Ластик").click();
    click(editor, 90, 90, { pointerId: 2 });
    const statusText = find(editor.root, (el) => String(el.className || "").includes("ths-mask-status"))?.textContent || "";
    assert.ok(statusText.includes("− Вырез"), `expected subtract hint warning to remain visible, got: ${statusText}`);
    editor.destroy();
}

console.log("multi_tool_combining: PASS");
