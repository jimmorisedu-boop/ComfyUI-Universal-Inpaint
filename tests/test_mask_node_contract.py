import copy
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ths_universal_inpaint.mask_nodes import (  # noqa: E402
    NODE_CLASS_MAPPINGS,
    NODE_DISPLAY_NAME_MAPPINGS,
    THSUniversalAnchorAlignComposite,
    THSUniversalMaskEditor,
    THSUniversalMaskRestoreCrop,
)
import ths_universal_inpaint.mask_nodes as mask_nodes  # noqa: E402
import ths_universal_inpaint.mask_core as mask_core  # noqa: E402
from ths_universal_inpaint.mask_core import (  # noqa: E402
    MaskDataError,
    frame_fingerprint,
    mask_extent,
    parse_crop_info,
    plan_crop_window,
    restore_crop_window,
)


def test_node_contract_matches_workflow_schema_without_importing_torch():
    inputs = THSUniversalMaskEditor.INPUT_TYPES()
    required = inputs["required"]
    assert required["images"][0] == "IMAGE"
    assert required["mask_data"][0] == "STRING"
    assert required["mask_data"][1]["default"] == "{}"
    assert required["tracking_mode"][1]["default"] == "sam3"
    assert required["grow"][1]["default"] == 8
    assert required["feather"][1]["default"] == 4
    assert required["start_frame"][1]["default"] == 0
    assert required["end_frame"][1]["default"] == -1
    assert inputs["optional"]["fps"][0] == "FLOAT"
    assert inputs["hidden"]["unique_id"] == "UNIQUE_ID"
    assert THSUniversalMaskEditor.RETURN_TYPES == ("MASK", "IMAGE", "IMAGE", "MASK", "STRING", "IMAGE")
    assert THSUniversalMaskEditor.RETURN_NAMES == ("edit_mask", "preview", "cropped_images", "cropped_mask", "crop_info", "original_images")
    assert THSUniversalMaskEditor.OUTPUT_NODE is True


class _ExecutionBlocker:
    calls = []

    def __new__(cls, message):
        cls.calls.append(message)
        instance = super().__new__(cls)
        instance.message = message
        return instance


def _install_execution_blocker(monkeypatch):
    _ExecutionBlocker.calls = []
    package = types.ModuleType("comfy_execution")
    graph_utils = types.ModuleType("comfy_execution.graph_utils")
    graph_utils.ExecutionBlocker = _ExecutionBlocker
    package.graph_utils = graph_utils
    monkeypatch.setitem(sys.modules, "comfy_execution", package)
    monkeypatch.setitem(sys.modules, "comfy_execution.graph_utils", graph_utils)
    monkeypatch.setattr(mask_nodes, "encode_preview_assets", lambda images, masks: [
        {"frame": 0, "mask_zero": not bool(np.any(masks))}
    ])
    monkeypatch.setattr(mask_nodes, "cache_preview_assets", lambda images, masks, **kwargs: (
        [{"frame": 0, "mask_zero": not bool(np.any(masks))}],
        {"available": True, "error": None, "session": "test", "frames": 1},
    ))


def test_source_mismatch_returns_source_only_preview_and_blocks_both_outputs(monkeypatch):
    _install_execution_blocker(monkeypatch)
    source = np.zeros((2, 12, 16, 3), dtype=np.float32)
    fingerprint = frame_fingerprint(source)
    document = {
        "source": {"frames": 3, "width": 16, "height": 12, "fingerprint": fingerprint},
        "frames": {"0": {"events": [{
            "type": "rect", "mode": "add", "x": 0.1, "y": 0.1, "w": 0.4, "h": 0.4,
        }]}},
    }
    original = copy.deepcopy(document)
    response = THSUniversalMaskEditor().run(
        source, document, tracking_mode="static", grow=0, feather=0, fps=24.0
    )
    assert document == original
    assert _ExecutionBlocker.calls == [None, None, None, None, None, None]
    assert all(getattr(item, "message", "not-blocked") is None for item in response["result"])
    assert "universal_mask_data" not in response["ui"]
    assert response["ui"]["universal_mask_preview"][0]["mask_zero"] is True
    assert response["ui"]["universal_mask_frames"][0]["mask_zero"] is True
    meta = response["ui"]["universal_mask_meta"][0]
    assert meta["source_mismatch"] is True
    assert meta["source_mismatch_reason"] == "frames"
    assert meta["previous_source"] == {
        "frames": 3, "width": 16, "height": 12, "fingerprint": fingerprint,
    }
    assert meta["source"] == {
        "frames": 2, "width": 16, "height": 12, "fingerprint": fingerprint,
    }
    assert meta["has_mask"] is False and meta["anchors"] == []


def test_refinement_failure_returns_source_only_preview_and_blocks_both_outputs(monkeypatch):
    _install_execution_blocker(monkeypatch)
    source = np.zeros((2, 12, 16, 3), dtype=np.float32)
    document = {"frames": {"0": {"events": [{
        "type": "rect", "mode": "add", "refine": True,
        "x": 0.0, "y": 0.0, "w": 1.0, "h": 1.0,
    }]}}}
    response = THSUniversalMaskEditor().run(
        source, document, tracking_mode="static", grow=0, feather=0
    )
    assert _ExecutionBlocker.calls == [None, None, None, None, None, None]
    assert all(getattr(item, "message", "not-blocked") is None for item in response["result"])
    assert "universal_mask_data" not in response["ui"]
    meta = response["ui"]["universal_mask_meta"][0]
    assert "refinement_error" in meta and meta["refinement_error"]
    assert "source_mismatch" not in meta
    assert meta["has_mask"] is False and meta["anchors"] == []


def test_invalid_json_still_raises_instead_of_becoming_recovery_preview(monkeypatch):
    _install_execution_blocker(monkeypatch)
    source = np.zeros((1, 8, 8, 3), dtype=np.float32)
    with pytest.raises(MaskDataError) as exc_info:
        THSUniversalMaskEditor().run(source, "{not-json", tracking_mode="static")
    assert type(exc_info.value) is MaskDataError
    assert _ExecutionBlocker.calls == []


def test_disabling_preview_output_still_prepares_editor_frames(monkeypatch):
    _install_execution_blocker(monkeypatch)
    monkeypatch.setattr(mask_nodes, "_torch_tensor", lambda x: x)
    monkeypatch.setattr(mask_nodes, "_preview_tensor", lambda *_: pytest.fail("must not allocate RGB preview"))
    result = THSUniversalMaskEditor().run(
        np.zeros((2, 12, 16, 3), dtype=np.float32),
        {"frames": {"0": {"events": [{"type": "rect", "x": .1, "y": .1, "w": .4, "h": .4}]}}},
        tracking_mode="static", preview_output=False,
    )
    assert result["ui"]["universal_mask_frames"]
    assert result["result"][0].any()
    assert isinstance(result["result"][1], _ExecutionBlocker)


def test_scoped_sam3_frame_returns_only_changed_masks_and_a_trackable_seed(monkeypatch):
    import base64
    import io
    import json

    from PIL import Image
    from ths_universal_inpaint import mask_sam3_video as video

    _install_execution_blocker(monkeypatch)
    source = np.zeros((3, 24, 64, 3), dtype=np.float16)[:, :, ::2, :]
    source[1] = 0.25
    source[2, 0, 0] = [np.nan, np.inf, -np.inf]
    native_mask = np.zeros(source.shape[1:3], dtype=bool)
    native_mask[4:18, 6:20] = True
    calls = []

    def predict(image, prompt, *, keep_loaded):
        calls.append(keep_loaded)
        np.testing.assert_array_equal(image, source[1])
        if prompt["labels"] == [1, 0]:
            return native_mask
        other = np.zeros_like(native_mask)
        other[4:18, 14:25] = True
        return other

    def reject_full_preview(*args, **kwargs):
        pytest.fail("one click must not build or encode a full-clip preview")

    video.clear_sam3_video_cache()
    monkeypatch.setattr(video, "_predict_native", predict)
    for name in ("build_mask_sequence", "encode_preview_assets", "cache_preview_assets", "_preview_tensor"):
        monkeypatch.setattr(mask_nodes, name, reject_full_preview)
    document = {
        "editor_request": mask_nodes.SAM3_FRAME_PREVIEW,
        "tracking_mode": "sam3",
        "source": {"frames": 3, "width": 32, "height": 24, "fingerprint": frame_fingerprint(source)},
        "sam3": {"action": "frame", "frame": 1, "prompt": {"frame": 1, "points": [[.3, .3], [.8, .8]], "labels": [1, 0]}},
        "frames": {"1": {"inherit": True, "events": [{"type": "rect", "mode": "add", "x": .8, "y": .8, "w": .1, "h": .1}]}},
    }
    result = THSUniversalMaskEditor().run(source, json.dumps(document), tracking_mode="sam3", grow=2, feather=1)
    ui = result["ui"]
    assert calls == [True]
    assert all(isinstance(output, _ExecutionBlocker) for output in result["result"])
    assert "universal_mask_frames" not in ui and "universal_mask_preview" not in ui
    patch, = ui["universal_mask_frame_patch"]
    assert patch["frame"] == 1

    def pixels(name):
        payload = base64.b64decode(patch[name].split(",", 1)[1])
        return np.asarray(Image.open(io.BytesIO(payload))) > 0

    np.testing.assert_array_equal(pixels("edit_base"), native_mask)
    assert pixels("raw_mask").sum() > native_mask.sum()
    assert pixels("mask").sum() > pixels("raw_mask").sum()
    patch_meta = ui["universal_mask_meta"][0]
    assert patch_meta["mask_postprocess"] == {"grow": 2, "feather": 1}
    assert patch_meta["raw_crop_extent"]["frames"] == [1]
    assert patch_meta["crop_extent"]["box"] != patch_meta["raw_crop_extent"]["box"]
    saved = json.loads(ui["universal_mask_data"][0])
    assert "editor_request" not in saved
    token = saved["sam3"]["seed_token"]
    normalized = np.nan_to_num(source.astype(np.float32), nan=0.0, posinf=1.0, neginf=0.0)
    assert video._lookup_seed(normalized, saved, 1, token).frame == 1
    normalized[2, 1, 1, 0] = 0.5
    with pytest.raises(video.SAM3VideoError, match="does not belong"):
        video._lookup_seed(normalized, saved, 1, token)
    assert ui["universal_mask_meta"][0]["sam3"]["track_ready"] is False

    sam3 = document["sam3"]
    sam3["objects"] = [sam3.pop("prompt"), {"frame": 1, "points": [[.6, .3]], "labels": [1]}]
    grouped = THSUniversalMaskEditor().run(source, json.dumps(document), tracking_mode="sam3", grow=0, feather=0)
    data = grouped["ui"]["universal_mask_frame_patch"][0]["object_map"].split(",", 1)[1]
    membership = np.asarray(Image.open(io.BytesIO(base64.b64decode(data))))
    assert list(membership[8, [2, 8, 16, 24]]) == [0, 1, 3, 2]


def test_autocrop_modes_crop_images_and_masks_accurately(monkeypatch):
    import json
    from ths_universal_inpaint.mask_core import mask_extent, plan_crop_window

    monkeypatch.setattr(mask_nodes, "encode_preview_assets", lambda images, masks: [])
    monkeypatch.setattr(mask_nodes, "cache_preview_assets", lambda images, masks, **kwargs: (
        [],
        {"available": True, "error": None, "session": "crop-test", "frames": len(images)},
    ))
    monkeypatch.setattr(mask_nodes, "_torch_tensor", lambda x: np.asarray(x, dtype=np.float32))
    monkeypatch.setattr(mask_nodes, "_preview_tensor", lambda x, m: np.asarray(x, dtype=np.float32))

    source = np.zeros((3, 300, 400, 3), dtype=np.float32)
    source[:, 60:140, 80:160, 1] = 1.0
    auto_doc = {
        "crop": {"mode": "auto", "margin": 20},
        "frames": {
            "0": {"events": [{"type": "rect", "mode": "add", "x": 80 / 400, "y": 60 / 300, "w": 80 / 400, "h": 80 / 300}]}
        },
    }
    res_auto = THSUniversalMaskEditor().run(source, auto_doc, tracking_mode="static", grow=4, feather=2)
    mask_full, _, cropped_img, cropped_mask, crop_info_raw, original_img = res_auto["result"]
    crop_info = json.loads(crop_info_raw)
    assert crop_info["mode"] == "auto"
    assert tuple(original_img.shape) == tuple(source.shape)
    assert tuple(cropped_img.shape) == (3, crop_info["height"], crop_info["width"], 3)
    assert tuple(cropped_mask.shape) == (3, crop_info["height"], crop_info["width"])
    assert 120 <= crop_info["width"] < 400 and 100 <= crop_info["height"] < 300
    assert float(cropped_mask.max()) == pytest.approx(1.0)
    run_meta = res_auto["ui"]["universal_mask_meta"][0]
    assert run_meta["crop_extent"]["frames"] == [0, 1, 2]
    assert run_meta["mask_postprocess"] == {"grow": 4, "feather": 2}
    assert run_meta["raw_crop_extent"]["frames"] == [0, 1, 2]
    rx0, ry0, rx1, ry1 = run_meta["raw_crop_extent"]["box"]
    gx0, gy0, gx1, gy1 = run_meta["crop_extent"]["box"]
    assert 78 <= rx0 <= 80 and 58 <= ry0 <= 60 and 160 <= rx1 <= 162 and 140 <= ry1 <= 142
    assert gx0 < rx0 and gy0 < ry0 and gx1 > rx1 and gy1 > ry1

    # Manual crop expands outward cleanly while protecting the masked bounding box
    manual_plan = plan_crop_window(
        (3, 300, 400),
        mask_extent(mask_full),
        {"mode": "manual", "margin": 20, "box": [40, 20, 240, 220], "size": [400, 300]},
    )
    assert manual_plan["box"] == [40, 20, 240, 220]
    assert manual_plan["multiple"] == 1

    # Side-multiple crop rounds width & height to exact multiples in run() and plan_crop_window()
    mult_doc = {
        "crop": {"mode": "auto", "margin": 20, "multiple": 64},
        "frames": auto_doc["frames"],
    }
    res_mult = THSUniversalMaskEditor().run(source, mult_doc, tracking_mode="static", grow=4, feather=2)
    _, _, mult_img, mult_mask, mult_info_raw, mult_orig = res_mult["result"]
    mult_info = json.loads(mult_info_raw)
    assert mult_info["multiple"] == 64
    assert tuple(mult_orig.shape) == tuple(source.shape)
    assert mult_info["width"] % 64 == 0 and mult_info["height"] % 64 == 0
    assert tuple(mult_img.shape) == (3, mult_info["height"], mult_info["width"], 3)
    assert tuple(mult_mask.shape) == (3, mult_info["height"], mult_info["width"])

    # Non-divisible 1920x1080 canvas with >=90% fallback preserves multiple=64
    hd_plan = plan_crop_window(
        (2, 1080, 1920),
        {"box": [20, 20, 1900, 1060], "frames": [0, 1]},
        {"mode": "auto", "margin": 64, "multiple": 64},
    )
    assert hd_plan["width"] % 64 == 0 and hd_plan["height"] == 1024

    # Invalid crop mode or multiple must raise MaskDataError
    with pytest.raises(MaskDataError, match="crop.mode"):
        THSUniversalMaskEditor().run(source, {"crop": {"mode": "invalid"}, "frames": {}}, tracking_mode="static")
    for bad_mult in (0, -8, 999):
        with pytest.raises(MaskDataError, match="crop.multiple"):
            plan_crop_window((1, 300, 400), mask_extent(mask_full), {"mode": "auto", "margin": 10, "multiple": bad_mult})


def test_restore_crop_node_contract_and_mappings():
    assert NODE_CLASS_MAPPINGS["THSUniversalMaskEditor"] is THSUniversalMaskEditor
    assert NODE_CLASS_MAPPINGS["THSUniversalMaskRestoreCrop"] is THSUniversalMaskRestoreCrop
    assert NODE_DISPLAY_NAME_MAPPINGS["THSUniversalMaskEditor"] == "DAI Video Mask Editor"
    assert NODE_DISPLAY_NAME_MAPPINGS["THSUniversalMaskRestoreCrop"] == "DAI Video Mask Restore Crop"
    assert THSUniversalMaskEditor.CATEGORY == "DAI/Universal Mask Editor"
    assert "dai" in [alias.lower() for alias in THSUniversalMaskEditor.SEARCH_ALIASES]
    assert "dai" in [alias.lower() for alias in THSUniversalMaskRestoreCrop.SEARCH_ALIASES]

    inputs = THSUniversalMaskRestoreCrop.INPUT_TYPES()
    required = inputs["required"]
    optional = inputs["optional"]
    assert required["original_images"][0] == "IMAGE"
    assert required["cropped_images"][0] == "IMAGE"
    assert required["crop_info"][0] == "STRING"
    assert required["crop_info"][1]["forceInput"] is True

    assert optional["mask"][0] == "MASK"
    assert optional["edge_feather"][1]["default"] == 0
    assert optional["resize_method"][1]["default"] == "lanczos"
    assert optional["invert_mask"][1]["default"] is False
    assert optional["color_match"][1]["default"] == "none"
    assert "harmonic_seam" in optional["color_match"][0]
    assert "lab_ring" in optional["color_match"][0]
    assert optional["blend_mode"] == (["alpha", "multiband"], {"default": "alpha"})
    assert optional["detail_match"][1]["default"] == 0.0
    assert optional["grain_match"][1]["default"] == 0.0
    assert optional["holdout_mask"][0] == "MASK"

    assert THSUniversalMaskRestoreCrop.RETURN_TYPES == ("IMAGE", "MASK")
    assert THSUniversalMaskRestoreCrop.RETURN_NAMES == ("image", "mask")
    assert THSUniversalMaskRestoreCrop.CATEGORY == "DAI/Universal Mask Editor"
    assert THSUniversalMaskRestoreCrop.OUTPUT_NODE is False


def test_restore_crop_roundtrip_with_cropped_and_full_masks(monkeypatch):
    monkeypatch.setattr(mask_nodes, "_torch_tensor", lambda array: np.asarray(array, dtype=np.float32))

    rng = np.random.default_rng(42)
    source = rng.uniform(0.1, 0.7, size=(3, 128, 160, 3)).astype(np.float32)
    mask_data = json.dumps(
        {
            "crop": {"mode": "auto", "margin": 8, "multiple": 16},
            "frames": {
                "0": {
                    "events": [
                        {"type": "rect", "mode": "add", "x": 0.30, "y": 0.30, "w": 0.25, "h": 0.25},
                    ]
                }
            },
        }
    )

    editor_out = THSUniversalMaskEditor().run(
        source,
        mask_data,
        tracking_mode="static",
        grow=0,
        feather=0,
    )["result"]
    edit_mask, _preview, cropped_images, cropped_mask, crop_info, original_images = editor_out
    np.testing.assert_allclose(original_images, source, atol=1e-6)
    info = parse_crop_info(crop_info, orig_h=128, orig_w=160)
    left, top, right, bottom = info["box"]
    assert info["multiple"] == 16
    assert (right - left) % 16 == 0
    assert (bottom - top) % 16 == 0

    edited_crop = np.clip(cropped_images + 0.25, 0.0, 1.0)
    restored_from_crop, applied_from_crop = THSUniversalMaskRestoreCrop().run(
        original_images,
        edited_crop,
        crop_info,
        mask=cropped_mask,
    )
    restored_from_full, applied_from_full = THSUniversalMaskRestoreCrop().run(
        source,
        edited_crop,
        crop_info,
        mask=edit_mask,
    )

    np.testing.assert_allclose(restored_from_crop, restored_from_full, atol=1e-6)
    np.testing.assert_allclose(applied_from_crop, applied_from_full, atol=1e-6)

    outside = edit_mask < 0.01
    inside = edit_mask > 0.99
    assert np.any(outside) and np.any(inside)
    np.testing.assert_allclose(restored_from_crop[outside], source[outside], atol=1e-6)
    expected_inside = np.zeros_like(source)
    expected_inside[:, top:bottom, left:right, :] = edited_crop
    np.testing.assert_allclose(restored_from_crop[inside], expected_inside[inside], atol=1e-6)

    restored_inv, applied_inv = THSUniversalMaskRestoreCrop().run(
        source,
        edited_crop,
        crop_info,
        mask=cropped_mask,
        invert_mask=True,
    )
    outside_box = np.ones((3, 128, 160), dtype=bool)
    outside_box[:, top:bottom, left:right] = False
    np.testing.assert_allclose(restored_inv[outside_box], source[outside_box], atol=1e-6)
    assert np.all(applied_inv[outside_box] == 0.0)
    # Inverted matte inside the crop box takes unmasked border pixels instead of center.
    assert np.allclose(applied_inv[:, top, left], 1.0, atol=1e-6)


def test_restore_crop_upscaled_diffusion_and_color_match(monkeypatch):
    monkeypatch.setattr(mask_nodes, "_torch_tensor", lambda array: np.asarray(array, dtype=np.float32))

    ys = np.linspace(0.2, 0.5, 128, dtype=np.float32)[:, None]
    xs = np.linspace(0.3, 0.6, 160, dtype=np.float32)[None, :]
    r_ch, g_ch, b_ch = np.broadcast_arrays(ys + xs * 0.2, 0.25 + ys * 0.4, 0.35 + xs * 0.3)
    base_frame = np.stack([r_ch, g_ch, b_ch], axis=-1)
    source = np.repeat(base_frame[None, ...], 2, axis=0).astype(np.float32)

    full_mask = np.zeros((2, 128, 160), dtype=np.float32)
    full_mask[:, 40:72, 48:80] = 1.0
    crop_info = json.dumps(plan_crop_window(full_mask.shape, mask_extent(full_mask), {"mode": "auto", "margin": 16}))
    info = parse_crop_info(crop_info, orig_h=128, orig_w=160)
    left, top, right, bottom = info["box"]
    crop_h, crop_w = bottom - top, right - left

    orig_patch = source[:, top:bottom, left:right, :]
    # Simulate 2x upscaled diffusion patch with a uniform brightness shift.
    up_h, up_w = crop_h * 2, crop_w * 2
    upscaled_crop = np.repeat(np.repeat(np.clip(orig_patch + 0.18, 0.0, 1.0), 2, axis=1), 2, axis=2)
    upscaled_mask = np.zeros((2, up_h, up_w), dtype=np.float32)
    upscaled_mask[:, 32:-32, 32:-32] = 1.0

    restored_no_cm, _ = THSUniversalMaskRestoreCrop().run(
        source,
        upscaled_crop,
        crop_info,
        mask=upscaled_mask,
        resize_method="bilinear",
        color_match="none",
    )
    restored_cm, _ = THSUniversalMaskRestoreCrop().run(
        source,
        upscaled_crop,
        crop_info,
        mask=upscaled_mask,
        resize_method="bilinear",
        color_match="mean_std",
    )

    assert restored_cm.shape == source.shape
    err_no_cm = float(np.mean(np.abs(restored_no_cm[:, 40:72, 48:80, :] - source[:, 40:72, 48:80, :])))
    err_cm = float(np.mean(np.abs(restored_cm[:, 40:72, 48:80, :] - source[:, 40:72, 48:80, :])))
    assert err_cm < err_no_cm * 0.25


def test_restore_crop_no_mask_edge_feather_border_aware():
    source = np.zeros((1, 120, 160, 3), dtype=np.float32)
    crop = np.ones((1, 60, 80, 3), dtype=np.float32)
    crop_info = json.dumps(
        {
            "mode": "auto",
            "box": [0, 0, 80, 60],
            "source_width": 160,
            "source_height": 120,
            "active_frames": [0, 1],
            "total_frames": 1,
        }
    )

    restored, applied = restore_crop_window(source, crop, crop_info, mask=None, edge_feather=8)
    # Left and top touch the frame border -> no feather decay on outer image edges.
    assert np.allclose(applied[0, :40, 0], 1.0, atol=1e-6)
    assert np.allclose(applied[0, 0, :60], 1.0, atol=1e-6)
    # Interior crop seams taper smoothly close to zero.
    assert float(applied[0, 20, 79]) < 0.05
    assert float(applied[0, 59, 30]) < 0.05
    # Center interior stays solid 1.0 and outside stays untouched 0.0.
    assert np.allclose(restored[0, 15:45, 15:65, :], 1.0, atol=1e-6)
    assert np.allclose(restored[0, 60:, :, :], 0.0, atol=1e-6)
    assert np.allclose(restored[0, :, 80:, :], 0.0, atol=1e-6)

    # Full-frame passthrough touches all four edges -> edge_feather keeps everything at 1.0.
    full_info = json.dumps(plan_crop_window((1, 120, 160), None, {"mode": "full"}))
    full_crop = np.full((1, 120, 160, 3), 0.75, dtype=np.float32)
    full_restored, full_applied = restore_crop_window(source, full_crop, full_info, mask=None, edge_feather=12)
    assert np.allclose(full_applied, 1.0, atol=1e-6)
    assert np.allclose(full_restored, 0.75, atol=1e-6)


def test_restore_crop_frame_broadcast_active_frames_and_partial_clip():
    source = np.zeros((5, 64, 64, 3), dtype=np.float32)
    info = {
        "mode": "auto",
        "box": [16, 16, 48, 48],
        "source_width": 64,
        "source_height": 64,
        "active_frames": [1, 4],
        "total_frames": 5,
    }

    # Single cropped frame broadcasts across active_frames [1, 4).
    single_crop = np.full((1, 32, 32, 3), 0.8, dtype=np.float32)
    out_single, mask_single = restore_crop_window(source, single_crop, info)
    assert np.allclose(out_single[0], 0.0)
    assert np.allclose(out_single[4], 0.0)
    assert np.allclose(out_single[1:4, 16:48, 16:48, :], 0.8, atol=1e-6)
    assert np.allclose(mask_single[0], 0.0) and np.allclose(mask_single[4], 0.0)

    # Shorter clip T_crop=2 updates only frames [1, 3), keeping [0, 3, 4] untouched.
    short_crop = np.full((2, 32, 32, 3), 0.5, dtype=np.float32)
    out_short, mask_short = restore_crop_window(source, short_crop, info)
    assert np.allclose(out_short[1:3, 16:48, 16:48, :], 0.5, atol=1e-6)
    assert np.allclose(out_short[3], 0.0)
    assert np.allclose(mask_short[3], 0.0)

    # Full-frame edit_mask (T=5) aligns by original frame index (1, 2, 3).
    full_edit_mask = np.zeros((5, 64, 64), dtype=np.float32)
    full_edit_mask[1, 20:28, 20:28] = 1.0
    full_edit_mask[2, 28:36, 28:36] = 1.0
    full_edit_mask[3, 36:44, 36:44] = 1.0
    crop_three = np.ones((3, 32, 32, 3), dtype=np.float32)
    out_aligned, mask_aligned = restore_crop_window(source, crop_three, info, mask=full_edit_mask)
    np.testing.assert_allclose(mask_aligned[1], full_edit_mask[1], atol=1e-6)
    np.testing.assert_allclose(mask_aligned[2], full_edit_mask[2], atol=1e-6)
    np.testing.assert_allclose(mask_aligned[3], full_edit_mask[3], atol=1e-6)
    np.testing.assert_allclose(out_aligned[1, :, :, 0], full_edit_mask[1], atol=1e-6)

    # Full-timeline cropped_images (T_crop=5) + cropped_mask (T_mask=5) from editor align by orig_idx without shift.
    full_crop_timeline = np.stack(
        [np.full((32, 32, 3), 0.1 * (idx + 1), dtype=np.float32) for idx in range(5)],
        axis=0,
    )
    full_crop_mask_timeline = full_edit_mask[:, 16:48, 16:48]
    out_timeline, mask_timeline = restore_crop_window(
        source,
        full_crop_timeline,
        info,
        mask=full_crop_mask_timeline,
    )
    np.testing.assert_allclose(out_timeline[0], 0.0, atol=1e-6)
    np.testing.assert_allclose(out_timeline[4], 0.0, atol=1e-6)
    np.testing.assert_allclose(mask_timeline[1], full_edit_mask[1], atol=1e-6)
    np.testing.assert_allclose(mask_timeline[2], full_edit_mask[2], atol=1e-6)
    np.testing.assert_allclose(mask_timeline[3], full_edit_mask[3], atol=1e-6)
    assert np.allclose(out_timeline[1, 20:28, 20:28, :], 0.2, atol=1e-6)
    assert np.allclose(out_timeline[2, 28:36, 28:36, :], 0.3, atol=1e-6)
    assert np.allclose(out_timeline[3, 36:44, 36:44, :], 0.4, atol=1e-6)


def test_restore_crop_pil_fallback_and_validation(monkeypatch):
    monkeypatch.setattr(mask_core, "cv2", None)
    source = np.zeros((1, 80, 100, 3), dtype=np.float32)
    crop = np.full((1, 64, 64, 3), 0.6, dtype=np.float32)
    info = {
        "mode": "auto",
        "box": [18, 8, 50, 40],
        "source_width": 100,
        "source_height": 80,
        "active_frames": [0, 1],
        "total_frames": 1,
    }
    restored, applied = restore_crop_window(source, crop, info, resize_method="lanczos")
    assert restored.shape == source.shape
    assert np.allclose(restored[0, 8:40, 18:50, :], 0.6, atol=1e-3)
    assert np.allclose(applied[0, 8:40, 18:50], 1.0, atol=1e-6)

    for bad_info in ("{not-json", "[1, 2, 3]", '{"box": [0, 0, 10, 10]}'):
        with pytest.raises(MaskDataError):
            parse_crop_info(bad_info)

    with pytest.raises(MaskDataError, match="source_width"):
        restore_crop_window(
            source,
            crop,
            {**info, "source_width": 120},
        )
    with pytest.raises(MaskDataError, match="invalid"):
        parse_crop_info({**info, "box": [10, 10, 120, 40]}, orig_h=80, orig_w=100)
    with pytest.raises(MaskDataError, match="edge_feather"):
        restore_crop_window(source, crop, info, edge_feather=-1)
    with pytest.raises(MaskDataError, match="resize_method"):
        restore_crop_window(source, crop, info, resize_method="spline99")
    with pytest.raises(MaskDataError, match="color_match"):
        restore_crop_window(source, crop, info, color_match="histogram")
    with pytest.raises(MaskDataError, match="blend_mode"):
        restore_crop_window(source, crop, info, blend_mode="poisson")


def test_restore_crop_node_passes_finishing_and_holdout_options(monkeypatch):
    monkeypatch.setattr(mask_nodes, "_torch_tensor", lambda array: np.asarray(array, dtype=np.float32))
    source = np.full((2, 96, 96, 3), 0.5, dtype=np.float32)
    crop = np.full((2, 96, 96, 3), 0.42, dtype=np.float32)
    info = json.dumps(plan_crop_window(source.shape[:3], None, {"mode": "full"}))
    mask = np.zeros((2, 96, 96), dtype=np.float32)
    mask[:, 24:72, 24:72] = 1.0
    holdout = np.zeros((2, 96, 96), dtype=np.float32)
    holdout[:, 36:60, 36:60] = 1.0
    source[holdout > 0.5] = 0.9

    restored, applied = THSUniversalMaskRestoreCrop().run(
        source,
        crop,
        info,
        mask=mask,
        color_match="harmonic_seam",
        blend_mode="multiband",
        detail_match=0.5,
        grain_match=0.8,
        holdout_mask=holdout,
    )
    assert float(np.max(np.abs(restored[holdout > 0.5] - source[holdout > 0.5]))) == 0.0
    assert float(np.max(np.abs(restored[applied == 0.0] - source[applied == 0.0]))) == 0.0


def test_node_multilayer_meta_frame_preview_and_smart_blocker(monkeypatch):
    import ths_universal_inpaint.mask_sam3_video as sam3_video

    _install_execution_blocker(monkeypatch)
    monkeypatch.setattr(mask_nodes, "_torch_tensor", lambda array: np.asarray(array, dtype=np.float32))
    sam3_video.clear_sam3_video_cache()
    source = np.zeros((3, 32, 40, 3), dtype=np.float32)

    def fake_predict(image, event, **_kwargs):
        mask = np.zeros((32, 40), dtype=bool)
        mask[4:12, 4:14] = True
        return mask

    monkeypatch.setattr(sam3_video, "_predict_native", fake_predict)

    # 1) Empty or disabled SAM3 layer must NOT block a ready Static layer from emitting downstream outputs.
    mixed_doc = json.dumps(
        {
            "layers": [
                {"id": "l-sam3", "name": "SAM3", "type": "sam3", "blend": "add", "enabled": True, "frames": {}},
                {
                    "id": "l-static",
                    "name": "Статика",
                    "type": "static",
                    "blend": "add",
                    "enabled": True,
                    "frames": {"0": {"events": [{"type": "rect", "mode": "add", "x": 0.5, "y": 0.5, "w": 0.3, "h": 0.3}]}},
                },
            ],
            "active_layer_id": "l-sam3",
        }
    )
    res_mixed = THSUniversalMaskEditor().run(source, mixed_doc, tracking_mode="sam3", grow=0, feather=0)
    mask_out, preview_out, cropped_out, cropped_mask_out, crop_info_out, orig_out = res_mixed["result"]
    assert not isinstance(mask_out, _ExecutionBlocker), "ready Static layer releases downstream outputs despite empty SAM3 layer"
    assert mask_out.any() and preview_out is not None and cropped_out is not None and cropped_mask_out is not None
    assert isinstance(crop_info_out, str) and orig_out.shape == source.shape
    meta_mixed = res_mixed["ui"]["universal_mask_meta"][0]
    assert meta_mixed["active_layer_id"] == "l-sam3"
    assert len(meta_mixed["layers"]) == 2
    assert meta_mixed["layers"][0]["has_mask"] is False and meta_mixed["layers"][1]["has_mask"] is True

    # 2) Disabled prompted SAM3 layer does not block either.
    disabled_sam3_doc = json.dumps(
        {
            "layers": [
                {
                    "id": "l-sam3",
                    "type": "sam3",
                    "blend": "add",
                    "enabled": False,
                    "sam3": {"action": "frame", "frame": 0, "direction": "both", "prompt": {"frame": 0, "points": [[0.2, 0.2]], "labels": [1]}},
                    "frames": {},
                },
                {
                    "id": "l-static",
                    "type": "static",
                    "blend": "add",
                    "enabled": True,
                    "frames": {"0": {"events": [{"type": "rect", "mode": "add", "x": 0.5, "y": 0.5, "w": 0.3, "h": 0.3}]}},
                },
            ],
            "active_layer_id": "l-static",
        }
    )
    res_disabled = THSUniversalMaskEditor().run(source, disabled_sam3_doc, tracking_mode="static", grow=0, feather=0)
    assert not isinstance(res_disabled["result"][0], _ExecutionBlocker)

    # 3) SAM3 frame preview patch composites other enabled layers alongside the active SAM3 frame seed.
    patch_doc = json.dumps(
        {
            "editor_request": "sam3_frame_v1",
            "layers": [
                {
                    "id": "l-sam3",
                    "type": "sam3",
                    "blend": "add",
                    "enabled": True,
                    "sam3": {"action": "frame", "frame": 0, "direction": "both", "prompt": {"frame": 0, "points": [[0.2, 0.2]], "labels": [1]}},
                    "frames": {},
                },
                {
                    "id": "l-static",
                    "type": "static",
                    "blend": "add",
                    "enabled": True,
                    "frames": {"0": {"events": [{"type": "rect", "mode": "add", "x": 0.6, "y": 0.6, "w": 0.25, "h": 0.25}]}},
                },
            ],
            "active_layer_id": "l-sam3",
        }
    )
    patch_res = THSUniversalMaskEditor().run(source, patch_doc, tracking_mode="sam3", grow=0, feather=0)
    assert "universal_mask_frame_patch" in patch_res["ui"]
    patch_obj = patch_res["ui"]["universal_mask_frame_patch"][0]
    assert patch_obj["has_layer_masks"] is True
    assert set(patch_obj["layer_masks"].keys()) == {"l-sam3", "l-static"}
    patch_meta = patch_res["ui"]["universal_mask_meta"][0]
    assert len(patch_meta["layers"]) == 2
    assert patch_meta["layers"][0]["has_mask"] is True and patch_meta["layers"][1]["has_mask"] is True
    assert patch_meta["has_per_layer_masks"] is True
    # Interactive SAM3 frame preview stops downstream execution cleanly.
    assert all(isinstance(item, _ExecutionBlocker) for item in patch_res["result"])

    # 4) Disabled active SAM3 layer skips calculate_frame during frame preview while preserving other enabled layers.
    predict_calls = []
    monkeypatch.setattr(sam3_video, "_predict_native", lambda image, event, **_kw: (predict_calls.append(1), fake_predict(image, event))[1])
    disabled_active_patch_doc = json.dumps(
        {
            "editor_request": "sam3_frame_v1",
            "layers": [
                {
                    "id": "l-sam3",
                    "type": "sam3",
                    "blend": "add",
                    "enabled": False,
                    "sam3": {"action": "frame", "frame": 0, "direction": "both", "prompt": {"frame": 0, "points": [[0.2, 0.2]], "labels": [1]}},
                    "frames": {},
                },
                {
                    "id": "l-static",
                    "type": "static",
                    "blend": "add",
                    "enabled": True,
                    "frames": {"0": {"events": [{"type": "rect", "mode": "add", "x": 0.6, "y": 0.6, "w": 0.25, "h": 0.25}]}},
                },
            ],
            "active_layer_id": "l-sam3",
        }
    )
    disabled_patch_res = THSUniversalMaskEditor().run(source, disabled_active_patch_doc, tracking_mode="sam3", grow=0, feather=0)
    assert len(predict_calls) == 0, "disabled active SAM3 layer must not run SAM3 frame inference"
    disabled_patch_obj = disabled_patch_res["ui"]["universal_mask_frame_patch"][0]
    assert disabled_patch_obj["has_layer_masks"] is True
    assert set(disabled_patch_obj["layer_masks"].keys()) == {"l-static"}

    # 5) Companion cached SAM3 layer is preserved in zero extra GPU calls and out-of-range companion is skipped.
    sam3_video.clear_sam3_video_cache()
    comp_calls = []

    def fake_predict_by_pos(image, event, **_kwargs):
        comp_calls.append(event)
        m = np.zeros((32, 40), dtype=bool)
        pts = list(event.get("points") or [])
        if pts and float(pts[0][0]) > 0.5:
            m[16:28, 24:36] = True
        else:
            m[4:12, 4:14] = True
        return m

    monkeypatch.setattr(sam3_video, "_predict_native", fake_predict_by_pos)
    comp_init_doc = json.dumps(
        {
            "editor_request": "sam3_frame_v1",
            "layers": [
                {
                    "id": "l-comp-sam3",
                    "type": "sam3",
                    "blend": "add",
                    "enabled": True,
                    "sam3": {"action": "frame", "frame": 0, "direction": "both", "prompt": {"frame": 0, "points": [[0.2, 0.2]], "labels": [1]}},
                    "frames": {},
                },
            ],
            "active_layer_id": "l-comp-sam3",
        }
    )
    comp_init_res = THSUniversalMaskEditor().run(source, comp_init_doc, tracking_mode="sam3", grow=0, feather=0)
    comp_token = comp_init_res["ui"]["universal_mask_meta"][0]["sam3"]["seed_token"]
    assert len(comp_calls) == 1

    # Now active layer 2 runs sam3_frame_v1 on frame 0: companion SAM3 must reuse cache (only 1 predict for active!),
    # while out-of-range static layer (start_frame=2, end_frame=2) is skipped cleanly.
    comp_calls.clear()
    two_sam3_doc = json.dumps(
        {
            "editor_request": "sam3_frame_v1",
            "layers": [
                {
                    "id": "l-comp-sam3",
                    "type": "sam3",
                    "blend": "add",
                    "enabled": True,
                    "sam3": {"action": "frame", "frame": 0, "direction": "both", "prompt": {"frame": 0, "points": [[0.2, 0.2]], "labels": [1]}},
                    "frames": {},
                },
                {
                    "id": "l-active-sam3",
                    "type": "sam3",
                    "blend": "add",
                    "enabled": True,
                    "sam3": {"action": "frame", "frame": 0, "direction": "both", "prompt": {"frame": 0, "points": [[0.75, 0.75]], "labels": [1]}},
                    "frames": {},
                },
                {
                    "id": "l-oob",
                    "type": "static",
                    "blend": "add",
                    "enabled": True,
                    "start_frame": 2,
                    "end_frame": 2,
                    "frames": {"2": {"events": [{"type": "rect", "mode": "add", "x": 0.1, "y": 0.1, "w": 0.2, "h": 0.2}]}},
                },
            ],
            "active_layer_id": "l-active-sam3",
        }
    )
    two_res = THSUniversalMaskEditor().run(source, two_sam3_doc, tracking_mode="sam3", grow=0, feather=0)
    assert len(comp_calls) == 1, "only active SAM3 layer should invoke native prediction during frame preview"
    two_patch = two_res["ui"]["universal_mask_frame_patch"][0]
    assert set(two_patch["layer_masks"].keys()) == {"l-comp-sam3", "l-active-sam3"}
    assert "l-oob" not in two_patch["layer_masks"]
    comp_meta_entry = next(entry for entry in two_res["ui"]["universal_mask_meta"][0]["layers"] if entry["id"] == "l-comp-sam3")
    assert comp_meta_entry["has_mask"] is True
    assert comp_meta_entry["sam3"]["seed_token"] == comp_token



def test_anchor_align_composite_node_contract(monkeypatch):
    monkeypatch.setattr(mask_nodes, "_torch_tensor", lambda array: np.asarray(array, dtype=np.float32))
    assert NODE_CLASS_MAPPINGS["THSUniversalAnchorAlignComposite"] is THSUniversalAnchorAlignComposite
    assert NODE_DISPLAY_NAME_MAPPINGS["THSUniversalAnchorAlignComposite"] == "DAI Video Anchor Align & Lock"

    schema = THSUniversalAnchorAlignComposite.INPUT_TYPES()
    assert schema["required"]["base_crop_images"][0] == "IMAGE"
    assert schema["required"]["anchor_image"][0] == "IMAGE"
    assert schema["required"]["crop_mask"][0] == "MASK"
    assert schema["optional"]["frame_index"][0] == "INT"
    assert schema["optional"]["align_mode"][0] == ["auto_sift_affine", "auto_sift_similarity", "resize_only"]
    assert THSUniversalAnchorAlignComposite.RETURN_TYPES == ("IMAGE", "INT", "STRING")
    assert THSUniversalAnchorAlignComposite.RETURN_NAMES == ("aligned_anchor", "resolved_frame_idx", "align_report")
    assert THSUniversalAnchorAlignComposite.OUTPUT_NODE is False

    base = np.full((4, 64, 64, 3), 0.6, dtype=np.float32)
    anch = np.full((1, 80, 60, 3), 0.3, dtype=np.float32)
    mask = np.zeros((4, 64, 64), dtype=np.float32)
    mask[:, 16:48, 16:48] = 1.0

    aligned, resolved_idx, report_str = THSUniversalAnchorAlignComposite().run(
        base, anch, mask, frame_index=-1, align_mode="resize_only"
    )
    report = json.loads(report_str)
    assert aligned.shape == (1, 64, 64, 3)
    assert resolved_idx == 3 and report["resolved_frame_idx"] == 3
    assert report["outside_max_diff"] == 0.0
    assert float(np.max(np.abs(aligned[0, :10, :10] - base[3, :10, :10]))) == 0.0


def test_contour_node_execution_meta_crop_extent_and_sam3_frame_preview(monkeypatch):
    import base64
    import io
    from PIL import Image
    from ths_universal_inpaint import mask_sam3_video as video

    pytest.importorskip("cv2")
    monkeypatch.setattr(mask_nodes, "encode_preview_assets", lambda images, masks, **_kw: [])
    monkeypatch.setattr(mask_nodes, "cache_preview_assets", lambda images, masks, **_kw: (
        [],
        {"available": True, "error": None, "session": "contour-test", "frames": len(images)},
    ))
    monkeypatch.setattr(mask_nodes, "_torch_tensor", lambda array: np.asarray(array, dtype=np.float32))
    monkeypatch.setattr(mask_nodes, "_preview_tensor", lambda x, m: np.asarray(x, dtype=np.float32))

    source = np.zeros((2, 120, 120, 3), dtype=np.float32)
    base_doc = {
        "crop": {"mode": "auto", "margin": 8},
        "frames": {"0": {"events": [{"type": "rect", "mode": "add", "x": 30 / 120, "y": 30 / 120, "w": 60 / 120, "h": 60 / 120}]}},
    }

    # Outside contour expands crop_extent past raw box and leaves center hollow
    out_doc = {**base_doc, "contour": {"enabled": True, "width": 6, "side": "outside"}}
    out_res = THSUniversalMaskEditor().run(source, out_doc, tracking_mode="static", grow=0, feather=0)
    out_mask = out_res["result"][0]
    assert float(out_mask[0, 60, 60]) == 0.0
    assert float(out_mask[0, 60, 26]) == pytest.approx(1.0)
    out_meta = out_res["ui"]["universal_mask_meta"][0]
    assert out_meta["mask_postprocess"] == {
        "grow": 0,
        "feather": 0,
        "contour": {"enabled": True, "width": 6, "side": "outside"},
    }
    rx0, ry0, rx1, ry1 = out_meta["raw_crop_extent"]["box"]
    cx0, cy0, cx1, cy1 = out_meta["crop_extent"]["box"]
    assert cx0 <= rx0 - 6 and cy0 <= ry0 - 6 and cx1 >= rx1 + 6 and cy1 >= ry1 + 6

    # Inside contour does not expand crop_extent beyond raw box
    in_doc = {**base_doc, "contour": {"enabled": True, "width": 6, "side": "inside"}}
    in_res = THSUniversalMaskEditor().run(source, in_doc, tracking_mode="static", grow=0, feather=0)
    in_meta = in_res["ui"]["universal_mask_meta"][0]
    assert in_meta["crop_extent"]["box"] == in_meta["raw_crop_extent"]["box"]

    # Disabled contour omits contour key from mask_postprocess
    off_doc = {**base_doc, "contour": {"enabled": False, "width": 6, "side": "both"}}
    off_res = THSUniversalMaskEditor().run(source, off_doc, tracking_mode="static", grow=0, feather=0)
    assert off_res["ui"]["universal_mask_meta"][0]["mask_postprocess"] == {"grow": 0, "feather": 0}

    # SAM3 frame preview applies contour to mask patch while keeping raw_mask solid
    _install_execution_blocker(monkeypatch)
    video.clear_sam3_video_cache()
    native_mask = np.zeros((120, 120), dtype=bool)
    native_mask[30:90, 30:90] = True
    monkeypatch.setattr(video, "_predict_native", lambda image, prompt, *, keep_loaded: native_mask)
    sam3_doc = {
        "editor_request": mask_nodes.SAM3_FRAME_PREVIEW,
        "tracking_mode": "sam3",
        "source": {"frames": 2, "width": 120, "height": 120, "fingerprint": frame_fingerprint(source)},
        "sam3": {"action": "frame", "frame": 0, "prompt": {"frame": 0, "points": [[0.5, 0.5]], "labels": [1]}},
        "contour": {"enabled": True, "width": 5, "side": "both"},
        "frames": {},
    }
    sam3_res = THSUniversalMaskEditor().run(source, json.dumps(sam3_doc), tracking_mode="sam3", grow=0, feather=0)
    patch = sam3_res["ui"]["universal_mask_frame_patch"][0]

    def decode(field_name):
        payload = base64.b64decode(patch[field_name].split(",", 1)[1])
        return np.asarray(Image.open(io.BytesIO(payload)))

    raw_img = decode("raw_mask")
    final_img = decode("mask")
    assert raw_img[60, 60] > 200
    assert final_img[60, 60] == 0
    assert final_img[60, 27] > 200 and final_img[60, 32] > 200
    assert sam3_res["ui"]["universal_mask_meta"][0]["mask_postprocess"]["contour"] == {
        "enabled": True,
        "width": 5,
        "side": "both",
    }


def test_node_sam3_one_click_execution_with_manual_edits_stale_seed_and_multilayer(monkeypatch):
    import ths_universal_inpaint.mask_sam3_video as sam3_video

    _install_execution_blocker(monkeypatch)
    monkeypatch.setattr(mask_nodes, "_torch_tensor", lambda array: np.asarray(array, dtype=np.float32))
    monkeypatch.setattr(mask_nodes, "_preview_tensor", lambda x, m: np.asarray(x, dtype=np.float32))
    sam3_video.clear_sam3_video_cache()

    source = np.zeros((3, 24, 64, 3), dtype=np.float16)[:, :, ::2, :]
    source[2, 0, 0] = [np.nan, np.inf, -np.inf]

    predict_calls = []
    track_calls = []

    def fake_predict(_image, event, **_kwargs):
        predict_calls.append(dict(event))
        mask = np.zeros((24, 32), dtype=bool)
        if event.get("points") and float(event["points"][0][0]) > 0.6:
            mask[12:20, 20:28] = True
        else:
            mask[4:12, 4:14] = True
        return mask

    def fake_track(imgs, prompts, *, seed, start, end, direction, **_kwargs):
        track_calls.append((start, end, direction, seed.token, len(prompts)))
        out = {}
        for idx in range(start, end + 1):
            if idx == seed.frame:
                out[idx] = np.asarray(seed.mask, dtype=bool).copy()
            else:
                m = np.zeros(imgs.shape[1:3], dtype=bool)
                for p in prompts:
                    if p.get("points") and float(p["points"][0][0]) > 0.6:
                        m[12:20, 20:28] = True
                    else:
                        m[4:12, 4:14] = True
                out[idx] = m
        return out

    monkeypatch.setattr(sam3_video, "_predict_native", fake_predict)
    monkeypatch.setattr(sam3_video, "_native_track", fake_track)

    # 1) Frame preview first, then manual brush/eraser/pen/plain-rect edits with action='frame' still stored.
    # Direct THSUniversalMaskEditor.run() (without editor_request) must reuse the cached seed (no 2nd _predict_native)
    # and auto-promote to action='track' without ExecutionBlocker.
    frame_preview_doc = {
        "editor_request": mask_nodes.SAM3_FRAME_PREVIEW,
        "tracking_mode": "sam3",
        "source": {"frames": 3, "width": 32, "height": 24, "fingerprint": frame_fingerprint(source)},
        "sam3": {"action": "frame", "frame": 0, "direction": "both", "prompt": {"frame": 0, "points": [[0.25, 0.25]], "labels": [1]}},
        "frames": {},
    }
    preview_res = THSUniversalMaskEditor().run(source, json.dumps(frame_preview_doc), tracking_mode="sam3", grow=0, feather=0)
    assert len(predict_calls) == 1
    assert all(isinstance(item, _ExecutionBlocker) for item in preview_res["result"])
    cached_token = json.loads(preview_res["ui"]["universal_mask_data"][0])["sam3"]["seed_token"]

    edited_frame_doc = {
        "tracking_mode": "sam3",
        "source": {"frames": 3, "width": 32, "height": 24, "fingerprint": frame_fingerprint(source)},
        "sam3": {
            "action": "frame",
            "frame": 0,
            "direction": "both",
            "seed_token": cached_token,
            "prompt": {"frame": 0, "points": [[0.25, 0.25]], "labels": [1]},
        },
        "frames": {
            "0": {"inherit": True, "events": [{"type": "rect", "mode": "erase", "x": 0.125, "y": 0.16, "w": 0.15, "h": 0.15}]},
            "1": {
                "inherit": True,
                "events": [
                    {"type": "stroke", "mode": "add", "radius": 0.08, "points": [[0.8, 0.2]]},
                    {"type": "rect", "mode": "add", "x": 0.05, "y": 0.70, "w": 0.20, "h": 0.20},
                ],
            },
            "2": {"inherit": True, "events": [{"type": "polygon", "mode": "add", "points": [[0.7, 0.7], [0.9, 0.7], [0.8, 0.9]]}]},
        },
    }
    res_cached = THSUniversalMaskEditor().run(source, json.dumps(edited_frame_doc), tracking_mode="sam3", grow=0, feather=0)
    assert len(predict_calls) == 1, "cached seed token reused without redundant frame prediction"
    assert len(track_calls) == 1
    assert not any(isinstance(item, _ExecutionBlocker) for item in res_cached["result"])
    mask_cached = res_cached["result"][0]
    assert float(mask_cached[0, 5, 5]) == 0.0, "seed-frame manual eraser preserved"
    assert float(mask_cached[1, 18, 3]) == 1.0, "non-seed manual plain rect preserved"
    assert float(mask_cached[2, 19, 25]) == 1.0, "non-seed manual pen polygon preserved"
    meta_cached = res_cached["ui"]["universal_mask_meta"][0]
    assert meta_cached["sam3"]["track_ready"] is True
    canonical_cached = json.loads(res_cached["ui"]["universal_mask_data"][0])
    assert canonical_cached["sam3"]["action"] == "track"
    assert canonical_cached["sam3"]["seed_token"] == cached_token

    # 2) Stale or missing seed_token (e.g. after server restart / transferred doc) auto-calculates frame -> track
    # in one pass, even with preview_output=False.
    sam3_video.clear_sam3_video_cache()
    predict_calls.clear()
    track_calls.clear()
    stale_doc = copy.deepcopy(edited_frame_doc)
    stale_doc["sam3"]["action"] = "track"
    stale_doc["sam3"]["seed_token"] = "stale-token-from-old-session"
    res_stale = THSUniversalMaskEditor().run(
        source, json.dumps(stale_doc), tracking_mode="sam3", grow=0, feather=0, preview_output=False
    )
    assert len(predict_calls) == 1, "stale token triggers single frame re-seed"
    assert len(track_calls) == 1
    assert not isinstance(res_stale["result"][0], _ExecutionBlocker)
    assert isinstance(res_stale["result"][1], _ExecutionBlocker), "preview_output=False still blocks preview output only"
    stale_meta = res_stale["ui"]["universal_mask_meta"][0]
    assert stale_meta["sam3"]["track_ready"] is True
    assert stale_meta["sam3"]["seed_token"] != "stale-token-from-old-session"
    assert float(res_stale["result"][0][1, 18, 3]) == 1.0

    # 3) Explicit SAM3_FRAME_FULL_PREVIEW preserves frame-only preview and blocks downstream nodes.
    sam3_video.clear_sam3_video_cache()
    predict_calls.clear()
    track_calls.clear()
    full_frame_req = {
        "editor_request": mask_nodes.SAM3_FRAME_FULL_PREVIEW,
        "tracking_mode": "sam3",
        "source": {"frames": 3, "width": 32, "height": 24, "fingerprint": frame_fingerprint(source)},
        "sam3": {"action": "frame", "frame": 0, "direction": "both", "prompt": {"frame": 0, "points": [[0.25, 0.25]], "labels": [1]}},
        "frames": {},
    }
    res_frame_only = THSUniversalMaskEditor().run(source, json.dumps(full_frame_req), tracking_mode="sam3", grow=0, feather=0)
    assert len(predict_calls) == 1
    assert len(track_calls) == 0, "explicit SAM3_FRAME_FULL_PREVIEW never triggers tracking"
    assert res_frame_only["ui"]["universal_mask_meta"][0]["sam3"]["track_ready"] is False
    assert all(isinstance(res_frame_only["result"][i], _ExecutionBlocker) for i in (0, 2, 3, 4, 5))

    # 4) Empty SAM3 and manual-only single-layer SAM3 without prompt still block downstream outputs.
    empty_res = THSUniversalMaskEditor().run(source, {"tracking_mode": "sam3", "frames": {}}, tracking_mode="sam3", grow=0, feather=0)
    assert all(isinstance(empty_res["result"][i], _ExecutionBlocker) for i in (0, 2, 3, 4, 5))
    manual_no_prompt = {
        "tracking_mode": "sam3",
        "frames": {"0": {"events": [{"type": "rect", "mode": "add", "x": 0.1, "y": 0.1, "w": 0.3, "h": 0.3}]}},
    }
    no_prompt_res = THSUniversalMaskEditor().run(source, manual_no_prompt, tracking_mode="sam3", grow=0, feather=0)
    assert all(isinstance(no_prompt_res["result"][i], _ExecutionBlocker) for i in (0, 2, 3, 4, 5))

    # 5) Multi-layer with active Static subtract layer and enabled/disabled/empty SAM3 layers:
    # auto-tracks only enabled prompted SAM3 layers, never touches disabled SAM3, and releases final composite.
    sam3_video.clear_sam3_video_cache()
    predict_calls.clear()
    track_calls.clear()
    ml_doc = {
        "active_layer_id": "l-cut",
        "layers": [
            {
                "id": "l-sam1",
                "type": "sam3",
                "blend": "add",
                "enabled": True,
                "start_frame": 0,
                "end_frame": 2,
                "sam3": {"action": "frame", "frame": 0, "direction": "both", "seed_token": "", "prompt": {"frame": 0, "points": [[0.25, 0.25]], "labels": [1]}},
                "frames": {"1": {"inherit": True, "events": [{"type": "rect", "mode": "add", "x": 0.05, "y": 0.70, "w": 0.20, "h": 0.20}]}},
            },
            {
                "id": "l-sam2",
                "type": "sam3",
                "blend": "add",
                "enabled": True,
                "start_frame": 0,
                "end_frame": 2,
                "sam3": {"action": "track", "frame": 0, "direction": "both", "seed_token": "stale-l2", "prompt": {"frame": 0, "points": [[0.75, 0.65]], "labels": [1]}},
                "frames": {},
            },
            {
                "id": "l-sam-off",
                "type": "sam3",
                "blend": "add",
                "enabled": False,
                "start_frame": 0,
                "end_frame": 2,
                "sam3": {"action": "frame", "frame": 0, "direction": "both", "seed_token": "", "prompt": {"frame": 0, "points": [[0.9, 0.1]], "labels": [1]}},
                "frames": {},
            },
            {
                "id": "l-sam-empty",
                "type": "sam3",
                "blend": "add",
                "enabled": True,
                "start_frame": 0,
                "end_frame": 2,
                "frames": {},
            },
            {
                "id": "l-cut",
                "type": "static",
                "blend": "subtract",
                "enabled": True,
                "start_frame": 0,
                "end_frame": 2,
                "frames": {"0": {"events": [{"type": "rect", "mode": "add", "x": 0.15, "y": 0.15, "w": 0.15, "h": 0.20}]}},
            },
        ],
    }
    ml_res = THSUniversalMaskEditor().run(source, json.dumps(ml_doc), tracking_mode="static", grow=0, feather=0)
    assert len(predict_calls) == 2, "only the two enabled prompted SAM3 layers run seed prediction"
    assert len(track_calls) == 2, "only the two enabled prompted SAM3 layers run tracking"
    assert not any(isinstance(item, _ExecutionBlocker) for item in ml_res["result"])
    ml_mask = ml_res["result"][0]
    assert float(ml_mask[1, 18, 3]) == 1.0, "SAM3 #1 manual rect preserved"
    assert float(ml_mask[1, 15, 24]) == 1.0, "SAM3 #2 tracked mask preserved"
    assert float(ml_mask[1, 6, 6]) == 0.0, "Static subtract layer carved into SAM3 #1"
    ml_saved = json.loads(ml_res["ui"]["universal_mask_data"][0])
    assert ml_saved["layers"][0]["sam3"]["action"] == "track" and ml_saved["layers"][0]["sam3"]["seed_token"]
    assert ml_saved["layers"][1]["sam3"]["action"] == "track" and ml_saved["layers"][1]["sam3"]["seed_token"] != "stale-l2"
    assert ml_saved["layers"][2]["sam3"]["action"] == "frame"


def test_node_stabilize_updates_tensors_crop_info_lazy_pngs_and_meta_without_breaking_raw_masks(tmp_path, monkeypatch):
    from PIL import Image

    monkeypatch.setitem(sys.modules, "folder_paths", types.SimpleNamespace(get_temp_directory=lambda: str(tmp_path)))
    monkeypatch.setattr(mask_nodes, "_torch_tensor", lambda array: np.asarray(array, dtype=np.float32))
    monkeypatch.setattr(mask_nodes, "_preview_tensor", lambda x, m: np.asarray(m, dtype=np.float32))

    source = np.zeros((5, 64, 64, 3), dtype=np.float32)
    base_doc = {
        "crop": {"mode": "auto", "margin": 4},
        "frames": {
            "0": {"events": [{"type": "rect", "mode": "add", "x": 0.2, "y": 0.2, "w": 0.5, "h": 0.5}]},
            "2": {"events": [{"type": "rect", "mode": "add", "x": 0.4, "y": 0.4, "w": 0.1, "h": 0.1}]},
            "3": {"events": [{"type": "rect", "mode": "add", "x": 0.2, "y": 0.2, "w": 0.5, "h": 0.5}]},
        },
    }

    # 1) strength=0 -> passthrough & omitted from mask_postprocess
    off_doc = {**base_doc, "stabilize": {"strength": 0, "mode": "smooth"}}
    res_off = THSUniversalMaskEditor().run(source, off_doc, tracking_mode="keyframes", grow=0, feather=0)
    mask_off = res_off["result"][0]
    meta_off = res_off["ui"]["universal_mask_meta"][0]
    assert float(mask_off[2, 16, 16]) == 0.0
    assert meta_off["mask_postprocess"] == {"grow": 0, "feather": 0}
    assert meta_off["stabilize"]["applied"] is False
    assert meta_off["stabilize"]["stats"]["before"] == meta_off["stabilize"]["stats"]["after"]

    # 2) strength=3, mode=envelope -> MASK, cropped_mask, crop_info, and /view PNGs reflect stabilized mask
    on_doc = {**base_doc, "stabilize": {"strength": 3, "mode": "envelope"}}
    res_on = THSUniversalMaskEditor().run(source, on_doc, tracking_mode="keyframes", grow=0, feather=0)
    mask_on, _prev, _cimg, cropped_mask, crop_info_raw, _orig = res_on["result"]
    meta_on = res_on["ui"]["universal_mask_meta"][0]
    crop_info = json.loads(crop_info_raw)

    assert float(mask_on[2, 16, 16]) > 0.9, "envelope stabilization fills frame 2 dropout"
    assert float(cropped_mask[2].max()) > 0.9
    assert cropped_mask.shape[1:] == (crop_info["box"][3] - crop_info["box"][1], crop_info["box"][2] - crop_info["box"][0])
    assert meta_on["mask_postprocess"]["stabilize"] == {"strength": 3, "mode": "envelope"}
    assert meta_on["stabilize"]["applied"] is True
    assert meta_on["stabilize"]["stats"]["after"]["max_jump_pct"] < meta_on["stabilize"]["stats"]["before"]["max_jump_pct"]

    frame2_desc = res_on["ui"]["universal_mask_frames"][2]
    mask_png = tmp_path / frame2_desc["mask"]["subfolder"] / frame2_desc["mask"]["filename"]
    raw_png = tmp_path / frame2_desc["raw_mask"]["subfolder"] / frame2_desc["raw_mask"]["filename"]
    eb_png = tmp_path / frame2_desc["edit_base"]["subfolder"] / frame2_desc["edit_base"]["filename"]
    mask_px = np.asarray(Image.open(mask_png))
    raw_px = np.asarray(Image.open(raw_png))
    eb_px = np.asarray(Image.open(eb_png))
    assert int(mask_px[16, 16]) > 200, "lazy /view PNG reflects stabilized mask on frame 2"
    assert int(raw_px[16, 16]) == 0, "raw_mask PNG stays un-stabilized for non-destructive edits"
    assert int(eb_px[16, 16]) == 0, "edit_base PNG stays un-stabilized on anchor frame 2"

