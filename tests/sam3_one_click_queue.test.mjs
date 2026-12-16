import assert from "node:assert/strict";

class FakeElement {
    constructor(tagName) {
        this.tagName = String(tagName || "DIV").toUpperCase();
        this.children = [];
        this.style = {};
        this.listeners = new Map();
        this.attributes = {};
        this.dataset = {};
        this.hidden = false;
        this.disabled = false;
        this.textContent = "";
        this.value = "";
        this.className = "";
        this.parentNode = null;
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
    append(...children) {
        for (const child of children) {
            if (!child) continue;
            if (typeof child === "string") this.textContent += child;
            else { child.parentNode = this; this.children.push(child); }
        }
    }
    appendChild(child) { this.append(child); return child; }
    after(node) { this.parentNode?.append(node); }
    replaceChildren(...nodes) { this.children = []; this.textContent = ""; this.append(...nodes); }
    setAttribute(name, value) { this.attributes[name] = String(value); }
    removeAttribute(name) { delete this.attributes[name]; }
    addEventListener(type, handler) {
        const list = this.listeners.get(type) || [];
        list.push(handler);
        this.listeners.set(type, list);
    }
    dispatchEvent(event) {
        event.target ||= this;
        event.currentTarget = this;
        for (const handler of [...(this.listeners.get(event.type) || [])]) handler(event);
        return !event.defaultPrevented;
    }
    click() { this.dispatchEvent({ type: "click" }); }
    focus() {}
    remove() {}
    getBoundingClientRect() { return { left: 0, top: 0, width: 640, height: 360 }; }
    setPointerCapture() {}
    releasePointerCapture() {}
}

class FakeCanvas extends FakeElement {
    constructor() { super("canvas"); this.width = 640; this.height = 360; }
    getContext() { const noop = () => {}; return new Proxy({}, { get: () => noop, set: () => true }); }
}

globalThis.document = {
    activeElement: null,
    createElement(tagName) {
        return String(tagName).toLowerCase() === "canvas" ? new FakeCanvas() : new FakeElement(tagName);
    },
};
globalThis.window = { devicePixelRatio: 1, addEventListener() {}, removeEventListener() {}, sessionStorage: null };

const { createUniversalMaskEditor } = await import("../web/universal_mask_editor.js");

function find(root, predicate) {
    if (!root) return null;
    if (predicate(root)) return root;
    for (const child of root.children || []) {
        const match = find(child, predicate);
        if (match) return match;
    }
    return null;
}
function findAll(root, predicate, acc = []) {
    if (!root) return acc;
    if (predicate(root)) acc.push(root);
    for (const child of root.children || []) findAll(child, predicate, acc);
    return acc;
}
function button(root, label) {
    return find(root, (item) => item.tagName === "BUTTON" && (item.attributes["aria-label"] === label || item.textContent === label));
}
function clickLayerById(root, layerId) {
    const row = findAll(root, (el) => String(el.className || "").includes("ths-layer-item"))
        .find((el) => el.attributes["data-layer-id"] === layerId || el.dataset?.layerId === layerId);
    find(row, (el) => el.tagName === "BUTTON" && String(el.className || "").includes("ths-layer-main")).click();
}
const tick = () => new Promise((resolve) => setImmediate(resolve));

function makeHarness(initialMaskData = "{}", initialMode = "sam3") {
    const previewSubmitted = [];
    const queueSnapshots = [];
    let counter = 0;
    const widgets = [
        { name: "mask_data", value: initialMaskData, options: {} },
        { name: "tracking_mode", value: initialMode },
        { name: "grow", value: 0, options: {} },
        { name: "feather", value: 0, options: {} },
        { name: "start_frame", value: 0 },
        { name: "end_frame", value: -1 },
        { name: "fps", value: 24 },
    ];
    const app = {
        graph: {},
        async graphToPrompt() {
            return {
                output: {
                    "5": { class_type: "LoadVideo", inputs: {} },
                    "7": { class_type: "THSUniversalMaskEditor", inputs: { images: ["5", 0], mask_data: widgets[0].value } },
                    "99": { class_type: "KSampler", inputs: { mask: ["7", 0] } },
                },
            };
        },
        async queuePrompt(_num) {
            queueSnapshots.push(JSON.parse(widgets[0].value));
            return { prompt_id: `graph-${++counter}` };
        },
    };
    const api = {
        queuePrompt(_num, prompt) {
            previewSubmitted.push(prompt);
            return Promise.resolve({ prompt_id: `prev-${++counter}` });
        },
        addEventListener() {},
        removeEventListener() {},
    };
    const node = { id: 7, widgets, properties: {}, graph: { setDirtyCanvas() {} }, addDOMWidget(_n, _t, root) { this.root = root; } };
    const editor = createUniversalMaskEditor(node, { app, api });
    return { editor, node, widgets, previewSubmitted, queueSnapshots };
}

function seedFrames(editor, source, count = 3) {
    editor.state.source = source;
    editor.state.frameCount = count;
    editor.document.source = source;
    for (let f = 0; f < count; f += 1) {
        const item = { sourceImage: { naturalWidth: source.width, naturalHeight: source.height }, edit_base: { data_url: `b-${f}` } };
        editor.state.frameItems.set(f, item);
        editor.state.previews.set(f, item);
    }
    editor.setFrame(0, { load: false });
}

// 1. Single-layer SAM3: frame -> track -> brush/eraser/pen/plain-rect -> 1-click "Запустить граф"
{
    const { editor, widgets, queueSnapshots } = makeHarness();
    const source = { frames: 3, width: 640, height: 360, fingerprint: "sam3-one-click-1" };
    seedFrames(editor, source, 3);

    const queueBtn = button(editor.root, "Запустить граф");
    const queueHint = find(editor.root, (el) => String(el.className || "").includes("ths-mask-queue-hint"));
    assert.equal(queueBtn.disabled, true, "empty SAM3 disables queue button");
    assert.equal(await editor.requestQueue(), false, "empty SAM3 requestQueue returns false");
    assert.equal(queueSnapshots.length, 0);

    // Click SAM3 object point -> frameReady=true -> queue button unlocks immediately
    editor.canvas.dispatchEvent({ type: "pointerdown", button: 0, pointerId: 1, clientX: 160, clientY: 90, preventDefault() {} });
    editor.canvas.dispatchEvent({ type: "pointerup", button: 0, pointerId: 1, clientX: 160, clientY: 90 });
    await tick();
    const framePromptId = editor.state.pendingPreview.promptId;

    // While preview request is in-flight, queue MUST stay disabled and requestQueue must refuse to conflict.
    assert.equal(queueBtn.disabled, true, "queue disabled while sam3_frame preview is pending");
    assert.equal(await editor.requestQueue(), false, "requestQueue refuses to conflict with pending preview");

    await editor.applyExecuted({
        prompt_id: framePromptId,
        universal_mask_meta: [{ source, has_mask: true, sam3: { frame_ready: true, track_ready: false, frame: 0, seed_token: "tok-frame-1", direction: "both", computed_frames: [0] } }],
        universal_mask_frame_patch: [{ frame: 0, mask: "data:image/png;base64,m0", edit_base: "data:image/png;base64,b0" }],
    });
    assert.equal(queueBtn.disabled, false, "queue unlocked with frameReady=true");

    // Track once -> trackReady=true
    button(editor.root, "Отследить видео").click();
    await tick();
    await editor.applyExecuted({
        prompt_id: editor.state.pendingPreview.promptId,
        universal_mask_meta: [{ source, has_mask: true, sam3: { frame_ready: true, track_ready: true, frame: 0, seed_token: "tok-frame-1", direction: "both", computed_frames: [0, 1, 2] } }],
        universal_mask_frames: [0, 1, 2].map((f) => ({ frame: f, source: { data_url: `data:image/png;base64,s${f}` }, mask: { data_url: `data:image/png;base64,m${f}` }, edit_base: { data_url: `data:image/png;base64,b${f}` } })),
    });
    seedFrames(editor, source, 3);
    assert.equal(editor.state.sam3.trackReady, true);

    // Paint Brush, Eraser, Pen polygon, and plain Rectangle over tracked SAM3
    editor.setFrame(1, { load: false });
    button(editor.root, "Кисть").click();
    editor.canvas.dispatchEvent({ type: "pointerdown", button: 0, pointerId: 2, clientX: 200, clientY: 140, preventDefault() {} });
    editor.canvas.dispatchEvent({ type: "pointerup", button: 0, pointerId: 2, clientX: 220, clientY: 160 });
    assert.equal(editor.state.sam3.trackReady, false, "manual edit marks track as needing re-track");
    assert.equal(editor.state.sam3.frameReady, true, "manual edit preserves frameReady");
    assert.equal(queueBtn.disabled, false, "manual edit over SAM3 keeps 1-click Запустить граф enabled");
    assert.match(queueHint.textContent, /учтутся и перетрекнутся/);
    assert.match(editor.status.textContent, /учтутся и перетрекнутся/);

    button(editor.root, "Ластик").click();
    editor.canvas.dispatchEvent({ type: "pointerdown", button: 0, pointerId: 3, clientX: 160, clientY: 90, preventDefault() {} });
    editor.canvas.dispatchEvent({ type: "pointerup", button: 0, pointerId: 3, clientX: 170, clientY: 95 });

    button(editor.root, "Перо").click();
    for (const [pid, x, y] of [[4, 100, 100], [5, 180, 100], [6, 140, 170]]) {
        editor.canvas.dispatchEvent({ type: "pointerdown", button: 0, pointerId: pid, clientX: x, clientY: y, preventDefault() {} });
        editor.canvas.dispatchEvent({ type: "pointerup", button: 0, pointerId: pid, clientX: x, clientY: y });
    }
    editor.root.dispatchEvent({ type: "keydown", key: "Enter", preventDefault() {}, stopPropagation() {} });
    assert.match(editor.status.textContent, /учтутся и перетрекнутся/);

    button(editor.root, "Рамка: выделять объект (Вкл)").click(); // turn OFF object refinement -> plain rect
    button(editor.root, "Прямоугольник").click();
    editor.canvas.dispatchEvent({ type: "pointerdown", button: 0, pointerId: 7, clientX: 40, clientY: 40, preventDefault() {} });
    editor.canvas.dispatchEvent({ type: "pointermove", pointerId: 7, clientX: 120, clientY: 110 });
    editor.canvas.dispatchEvent({ type: "pointerup", button: 0, pointerId: 7, clientX: 120, clientY: 110 });
    assert.equal(queueBtn.disabled, false);

    // 1-click Запустить граф
    queueBtn.click();
    await tick();
    assert.equal(queueSnapshots.length, 1, "app.queuePrompt called once");
    const sent = queueSnapshots[0];
    assert.equal(sent.sam3.action, "track", "requestQueue commits action='track' before queueing");
    assert.equal(sent.sam3.seed_token, "tok-frame-1");
    assert.equal(sent.editor_request, undefined);
    assert.equal(sent.frames["1"].events.length, 4, "brush, eraser, pen, and plain rect all preserved");
    assert.match(editor.status.textContent, /учтутся и перетрекнутся/);

    // Complete queued run with authoritative backend token
    const queuePromptId = editor.state.pendingQueue.promptId;
    await editor.applyExecuted({
        prompt_id: queuePromptId,
        universal_mask_meta: [{ source, has_mask: true, sam3: { frame_ready: true, track_ready: true, frame: 0, seed_token: "tok-retracked-2", direction: "both", computed_frames: [0, 1, 2] } }],
    });
    assert.equal(editor.state.sam3.trackReady, true, "queue execution updates live trackReady");
    assert.equal(editor.state.sam3.frameReady, true);
    assert.equal(editor.state.sam3.seedToken, "tok-retracked-2", "queue execution adopts fresh authoritative backend token");
    assert.equal(JSON.parse(widgets[0].value).sam3.action, "track");
    assert.equal(JSON.parse(widgets[0].value).sam3.seed_token, "tok-retracked-2");
    editor.destroy();
}

// 2. Reloaded / transferred SAM3 document (frameReady=false, action="frame", stale token + manual edits) -> 1-click queue
{
    const source = { frames: 3, width: 640, height: 360, fingerprint: "sam3-reloaded-clip" };
    const savedDoc = {
        version: 1,
        source,
        tracking_mode: "sam3",
        sam3: {
            action: "frame",
            frame: 0,
            direction: "both",
            seed_token: "stale-old-session-token",
            prompt: { frame: 0, points: [[0.25, 0.25]], labels: [1] },
        },
        frames: {
            "1": { inherit: true, events: [{ type: "stroke", mode: "add", radius: 0.04, points: [[0.5, 0.5]] }] },
        },
    };
    const { editor, widgets, queueSnapshots } = makeHarness(JSON.stringify(savedDoc), "sam3");
    assert.equal(editor.state.sam3.frameReady, false, "reloaded editor starts with frameReady=false");
    const queueBtn = button(editor.root, "Запустить граф");
    assert.equal(queueBtn.disabled, false, "reloaded SAM3 document with prompt and manual edits allows 1-click queue");

    queueBtn.click();
    await tick();
    assert.equal(queueSnapshots.length, 1);
    assert.equal(queueSnapshots[0].sam3.action, "track");
    assert.equal(queueSnapshots[0].frames["1"].events.length, 1);

    await editor.applyExecuted({
        prompt_id: editor.state.pendingQueue.promptId,
        universal_mask_meta: [{ source, has_mask: true, sam3: { frame_ready: true, track_ready: true, frame: 0, seed_token: "tok-fresh-backend", direction: "both", computed_frames: [0, 1, 2] } }],
    });
    assert.equal(editor.state.sam3.trackReady, true);
    assert.equal(editor.state.sam3.seedToken, "tok-fresh-backend");
    assert.equal(JSON.parse(widgets[0].value).sam3.seed_token, "tok-fresh-backend");
    editor.destroy();
}

// 3. Multi-layer 1-click queue: active layer is Static, while enabled prompted SAM3 layers get action="track" and disabled stays untouched
{
    const source = { frames: 3, width: 640, height: 360, fingerprint: "sam3-ml-one-click" };
    const mlDoc = {
        version: 1,
        source,
        active_layer_id: "l-static",
        layers: [
            {
                id: "l-sam1",
                name: "SAM3 #1",
                type: "sam3",
                blend: "add",
                enabled: true,
                start_frame: 0,
                end_frame: 2,
                sam3: { action: "frame", frame: 0, direction: "both", seed_token: "tok-1", prompt: { frame: 0, points: [[0.2, 0.2]], labels: [1] } },
                frames: { "1": { inherit: true, events: [{ type: "stroke", mode: "add", radius: 0.04, points: [[0.3, 0.3]] }] } },
            },
            {
                id: "l-sam2",
                name: "SAM3 #2",
                type: "sam3",
                blend: "add",
                enabled: true,
                start_frame: 0,
                end_frame: 2,
                sam3: { action: "frame", frame: 0, direction: "forward", seed_token: "", prompt: { frame: 0, x: 0.5, y: 0.5, w: 0.2, h: 0.2 } },
                frames: {},
            },
            {
                id: "l-sam-off",
                name: "SAM3 выкл",
                type: "sam3",
                blend: "add",
                enabled: false,
                start_frame: 0,
                end_frame: 2,
                sam3: { action: "frame", frame: 0, direction: "both", seed_token: "", prompt: { frame: 0, points: [[0.8, 0.8]], labels: [1] } },
                frames: {},
            },
            {
                id: "l-static",
                name: "Статика",
                type: "static",
                blend: "subtract",
                enabled: true,
                start_frame: 0,
                end_frame: 2,
                frames: { "0": { events: [{ type: "rect", mode: "add", x: 0.2, y: 0.2, w: 0.1, h: 0.1 }] } },
            },
        ],
    };
    const { editor, widgets, queueSnapshots } = makeHarness(JSON.stringify(mlDoc), "static");
    const queueBtn = button(editor.root, "Запустить граф");
    const queueHint = find(editor.root, (el) => String(el.className || "").includes("ths-mask-queue-hint"));
    assert.equal(queueBtn.disabled, false, "multi-layer with untracked SAM3 companion allows 1-click queue");
    assert.match(queueHint.textContent, /SAM3 будет перетрекнут/);

    queueBtn.click();
    await tick();
    assert.equal(queueSnapshots.length, 1);
    const queuedLayers = queueSnapshots[0].layers;
    assert.equal(queuedLayers[0].sam3.action, "track", "enabled companion SAM3 #1 promoted to track");
    assert.equal(queuedLayers[1].sam3.action, "track", "enabled companion SAM3 #2 promoted to track");
    assert.equal(queuedLayers[2].sam3.action, "frame", "disabled SAM3 layer stays untouched");

    // Backend finishes and reports track_ready + tokens for both enabled SAM3 layers
    await editor.applyExecuted({
        prompt_id: editor.state.pendingQueue.promptId,
        universal_mask_meta: [{
            source,
            has_mask: true,
            has_per_layer_masks: true,
            active_layer_id: "l-static",
            layers: [
                { id: "l-sam1", type: "sam3", blend: "add", enabled: true, has_mask: true, sam3: { frame_ready: true, track_ready: true, frame: 0, direction: "both", seed_token: "tok-1-fresh", computed_frames: [0, 1, 2] } },
                { id: "l-sam2", type: "sam3", blend: "add", enabled: true, has_mask: true, sam3: { frame_ready: true, track_ready: true, frame: 0, direction: "forward", seed_token: "tok-2-fresh", computed_frames: [0, 1, 2] } },
                { id: "l-sam-off", type: "sam3", blend: "add", enabled: false, has_mask: false },
                { id: "l-static", type: "static", blend: "subtract", enabled: true, has_mask: true },
            ],
        }],
    });
    const updated = JSON.parse(widgets[0].value);
    assert.equal(updated.layers[0].sam3.seed_token, "tok-1-fresh");
    assert.equal(updated.layers[0].sam3.action, "track");
    assert.equal(updated.layers[1].sam3.seed_token, "tok-2-fresh");
    assert.equal(updated.layers[1].sam3.action, "track");

    // Switching to companion SAM3 layer immediately reflects live trackReady=true
    clickLayerById(editor.root, "l-sam1");
    assert.equal(editor.state.sam3.trackReady, true, "companion SAM3 layer readiness survives layer switch");
    assert.equal(editor.state.sam3.seedToken, "tok-1-fresh");
    editor.destroy();
}

// 4. Explicit "Рассчитать кадр" without cached frameItems tags SAM3_FRAME_FULL_PREVIEW so backend keeps action='frame'
{
    const { editor, widgets, previewSubmitted } = makeHarness();
    const source = { frames: 2, width: 640, height: 360, fingerprint: "sam3-full-frame-req" };
    editor.state.source = source;
    editor.state.frameCount = 2;
    editor.document.source = source;
    editor.document.sam3 = { action: "frame", frame: 0, direction: "both", seed_token: "", prompt: { frame: 0, points: [[0.5, 0.5]], labels: [1] } };
    editor.commit();
    button(editor.root, "Рассчитать кадр").click();
    await tick();
    assert.equal(previewSubmitted.length, 1);
    assert.equal(JSON.parse(previewSubmitted[0].output["7"].inputs.mask_data).editor_request, "sam3_frame_full_v1");
    assert.equal(JSON.parse(widgets[0].value).editor_request, undefined);
    editor.destroy();
}

console.log("sam3_one_click_queue: PASS");
