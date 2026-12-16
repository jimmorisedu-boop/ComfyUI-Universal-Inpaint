import sys
import types
from pathlib import Path

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ths_universal_inpaint.mask_core import (  # noqa: E402
    MaskDataError,
    MaskRefinementError,
    MaskSourceMismatch,
    _flow_between,
    build_mask_sequence,
    cache_preview_assets,
    canonical_mask_data,
    frame_fingerprint,
    parse_mask_data,
    rasterize_events,
    refine_rectangle,
)


def _clip(frames=4, height=48, width=64):
    return np.zeros((frames, height, width, 3), dtype=np.float32)


def test_static_rectangle_and_ordered_erase_are_not_full_frame():
    images = _clip(frames=2)
    data = {
        "frames": {
            "0": {
                "events": [
                    {"type": "rect", "mode": "add", "x": 0.20, "y": 0.20, "w": 0.35, "h": 0.35},
                    {"type": "stroke", "mode": "erase", "radius": 0.055, "points": [[0.36, 0.36]]},
                ]
            }
        }
    }
    mask, _, anchors = build_mask_sequence(images, data, tracking_mode="static", grow=0, feather=0)
    assert anchors == {0}
    assert 0 < int(mask[0].sum()) < images.shape[1] * images.shape[2]
    # The erase follows the rectangle and therefore removes its centre.
    assert mask[0, 17, 23] == 0
    assert mask[0, 12, 14] == 1
    # Static mode intentionally repeats the finite area, never a full-frame fill.
    assert np.array_equal(mask[0], mask[1])


def test_polygon_and_rectangle_edits_preserve_cross_tool_order():
    images = _clip(frames=1, height=32, width=32)
    data = {
        "frames": {"0": {"events": [
            {"type": "rect", "mode": "add", "x": 0.1, "y": 0.1, "w": 0.8, "h": 0.8},
            {"type": "stroke", "mode": "erase", "radius": 0.12, "points": [[0.5, 0.5]]},
            {"type": "polygon", "mode": "add", "points": [[0.45, 0.45], [0.55, 0.45], [0.5, 0.58]]},
        ]}}
    }
    mask, _, _ = build_mask_sequence(images, data, tracking_mode="static", grow=0, feather=0)
    # Polygon re-adds a small triangle inside the erased centre.
    assert mask[0, 16, 16] == 1
    assert mask[0, 13, 16] == 0


def test_translated_patch_is_tracked_forward_with_optical_flow():
    frames, height, width = 5, 64, 80
    images = _clip(frames, height, width)
    for frame in range(frames):
        images[frame, 22:38, 12 + frame * 4:28 + frame * 4, 0] = 1.0
        images[frame, 22:38, 12 + frame * 4:28 + frame * 4, 1] = 0.8
    data = {"frames": {"0": {"events": [{
        "type": "rect", "mode": "add", "x": 12 / width, "y": 22 / height,
        "w": 16 / width, "h": 16 / height,
    }]}}}
    mask, _, _ = build_mask_sequence(images, data, tracking_mode="optical_flow", grow=0, feather=0)
    centers = [np.argwhere(mask[frame] > 0.5).mean(axis=0) for frame in range(frames)]
    assert centers[0][1] < centers[-1][1]
    assert centers[-1][1] - centers[0][1] > 8
    assert abs(centers[-1][0] - centers[0][0]) < 4


def test_optical_flow_preserves_opposing_local_motion_instead_of_global_fallback():
    """A constant phase-correlation shift must not replace local Farneback flow."""
    height, width = 96, 128
    rng = np.random.default_rng(4)
    yy, xx = np.indices((height, width), dtype=np.float32)
    background = np.empty((height, width, 3), dtype=np.float32)
    gradient = (xx + yy) / 256.0
    background[..., 0] = 0.20 + 0.10 * gradient
    background[..., 1] = 0.30 + 0.10 * gradient
    background[..., 2] = 0.25 + 0.05 * gradient
    texture = rng.random((24, 24, 3), dtype=np.float32)
    images = np.stack([background.copy(), background.copy()])
    # The left patch moves right while the right patch moves left.  Their
    # opposite motions make a single global phase shift observably wrong.
    images[0, 30:54, 20:44] = texture
    images[0, 30:54, 84:108] = 1.0 - texture
    images[1, 30:54, 28:52] = texture
    images[1, 30:54, 76:100] = 1.0 - texture

    tracked = _flow_between(images[0], images[1])
    assert tracked is not None
    flow = tracked[0] if isinstance(tracked, tuple) else tracked
    left = flow[33:51, 23:41]
    right = flow[33:51, 79:97]
    left_median = np.median(left.reshape(-1, 2), axis=0)
    right_median = np.median(right.reshape(-1, 2), axis=0)
    assert left_median[0] > 4.0
    assert right_median[0] < -4.0
    assert abs(float(left_median[1])) < 1.0
    assert abs(float(right_median[1])) < 1.0


def test_optical_flow_sweeps_backward_from_late_anchor_without_gaps():
    frames, height, width = 5, 64, 80
    images = _clip(frames, height, width)
    for frame in range(frames):
        images[frame, 22:38, 12 + frame * 4:28 + frame * 4, :2] = 1.0
    data = {"frames": {"4": {"events": [{
        "type": "rect", "mode": "add", "x": 28 / width, "y": 22 / height,
        "w": 16 / width, "h": 16 / height,
    }]}}}
    mask, _, _ = build_mask_sequence(images, data, tracking_mode="optical_flow", grow=0, feather=0)
    assert np.all(mask.sum(axis=(1, 2)) > 0)
    centers = [np.argwhere(mask[frame] > 0.5).mean(axis=0) for frame in range(frames)]
    assert centers[0][1] < centers[-1][1]


def test_optical_flow_two_anchors_cover_every_interval_frame():
    frames, height, width = 7, 64, 80
    images = _clip(frames, height, width)
    for frame in range(frames):
        images[frame, 22:38, 12 + frame * 3:28 + frame * 3, :2] = 1.0
    data = {"frames": {
        "1": {"events": [{"type": "rect", "mode": "add", "x": 15 / width, "y": 22 / height, "w": 16 / width, "h": 16 / height}]},
        "5": {"events": [{"type": "rect", "mode": "add", "x": 27 / width, "y": 22 / height, "w": 16 / width, "h": 16 / height}]},
    }}
    mask, _, _ = build_mask_sequence(images, data, tracking_mode="keyframes", grow=0, feather=0,
                                     start_frame=1, end_frame=5)
    assert np.all(mask[1:6].sum(axis=(1, 2)) > 0)


def test_keyframe_anchor_is_exact_and_range_is_zero_outside():
    images = _clip(frames=6, height=40, width=50)
    data = {"frames": {
        "1": {"events": [{"type": "rect", "mode": "add", "x": 0.1, "y": 0.1, "w": 0.2, "h": 0.2}]},
        "4": {"events": [{"type": "rect", "mode": "add", "x": 0.6, "y": 0.6, "w": 0.2, "h": 0.2}]},
    }}
    mask, _, anchors = build_mask_sequence(images, data, tracking_mode="keyframes", grow=0, feather=0,
                                            start_frame=1, end_frame=4)
    assert anchors == {1, 4}
    assert mask[0].sum() == 0 and mask[5].sum() == 0
    # A correction frame is kept pixel-for-pixel, not replaced by a propagated mask.
    expected_first = rasterize_events(data["frames"]["1"]["events"], 40, 50)
    expected_last = rasterize_events(data["frames"]["4"]["events"], 40, 50)
    assert np.array_equal(mask[1], expected_first)
    assert np.array_equal(mask[4], expected_last)


def test_invalid_coordinates_and_source_fingerprint_are_rejected():
    with pytest.raises(MaskDataError, match="outside"):
        parse_mask_data({"frames": {"0": {"events": [{"type": "rect", "x": 0.9, "y": 0, "w": 0.2, "h": 0.2}]}}}, 1)
    images = _clip(frames=2)
    document = {"source": {"frames": 2, "width": 64, "height": 48, "fingerprint": frame_fingerprint(images)}, "frames": {}}
    parse_mask_data(document, 2, width=64, height=48, fingerprint=frame_fingerprint(images))
    changed = images.copy(); changed[0, 0, 0, 0] = 1.0
    with pytest.raises(MaskDataError, match="different source clip"):
        parse_mask_data(document, 2, width=64, height=48, fingerprint=frame_fingerprint(changed))


@pytest.mark.parametrize(
    ("reason", "current"),
    [
        ("frames", {"frame_count": 3, "width": 64, "height": 48, "fingerprint": "source-a"}),
        ("width", {"frame_count": 2, "width": 65, "height": 48, "fingerprint": "source-a"}),
        ("height", {"frame_count": 2, "width": 64, "height": 49, "fingerprint": "source-a"}),
        ("fingerprint", {"frame_count": 2, "width": 64, "height": 48, "fingerprint": "source-b"}),
    ],
)
def test_source_mismatch_is_typed_and_preserves_sanitized_previous_source(reason, current):
    document = {"source": current, "frames": {}}
    with pytest.raises(MaskSourceMismatch) as exc_info:
        parse_mask_data(document, 2, width=64, height=48, fingerprint="source-a")
    error = exc_info.value
    assert error.reason == reason
    assert error.previous_source == {
        "frames": 3 if reason == "frames" else 2,
        "width": current["width"],
        "height": current["height"],
        "fingerprint": current["fingerprint"],
    }


def test_same_source_remains_valid_and_invalid_json_is_not_swallowed_as_mismatch():
    document = {
        "source": {"frames": 2, "width": 64, "height": 48, "fingerprint": "source-a"},
        "frames": {},
    }
    parsed = parse_mask_data(document, 2, width=64, height=48, fingerprint="source-a")
    assert parsed["source"]["frames"] == 2
    with pytest.raises(MaskDataError) as exc_info:
        parse_mask_data("{not-json", 2, width=64, height=48, fingerprint="source-a")
    assert type(exc_info.value) is MaskDataError


def _refinement_fixture():
    import cv2

    height, width = 128, 160
    image = np.zeros((height, width, 3), dtype=np.float32)
    cv2.ellipse(image, (80, 64), (30, 40), 0, 0, 360, (0.8, 0.3, 0.1), -1)
    event = {
        "type": "rect", "mode": "add", "refine": True,
        "x": 0.20, "y": 0.125, "w": 0.60, "h": 0.75,
    }
    return image, event


def test_refine_rectangle_segments_object_and_never_paints_outside_selection():
    pytest.importorskip("cv2")
    image, event = _refinement_fixture()
    refined = refine_rectangle(image, event)
    assert refined is not None
    assert refined.shape == image.shape[:2]
    x0, y0 = int(np.floor(event["x"] * (image.shape[1] - 1))), int(np.floor(event["y"] * (image.shape[0] - 1)))
    x1 = int(np.ceil((event["x"] + event["w"]) * (image.shape[1] - 1)))
    y1 = int(np.ceil((event["y"] + event["h"]) * (image.shape[0] - 1)))
    outside = refined.copy()
    outside[y0:y1 + 1, x0:x1 + 1] = False
    assert not np.any(outside)
    selected_area = (x1 - x0 + 1) * (y1 - y0 + 1)
    assert 0 < int(refined.sum()) < selected_area
    rasterized = rasterize_events([event], image.shape[0], image.shape[1], image=image)
    assert np.array_equal(rasterized.astype(bool), refined)


def test_refinement_failure_is_explicit_for_full_frame_or_missing_opencv(monkeypatch):
    image, event = _refinement_fixture()
    full_frame = dict(event, x=0.0, y=0.0, w=1.0, h=1.0)
    with pytest.raises(MaskRefinementError, match="unavailable"):
        rasterize_events([full_frame], image.shape[0], image.shape[1], image=image)
    import ths_universal_inpaint.mask_core as core
    monkeypatch.setattr(core, "cv2", None)
    assert refine_rectangle(image, event) is None
    with pytest.raises(MaskRefinementError, match="unavailable"):
        rasterize_events([event], image.shape[0], image.shape[1], image=image)


def test_canonical_serialization_is_ordered_and_bounded():
    raw = {"frames": {"0": {"events": [
        {"type": "rect", "mode": "add", "x": 0.1, "y": 0.1, "w": 0.2, "h": 0.2},
        {"type": "stroke", "mode": "erase", "radius": 0.02, "points": [[0.2, 0.2]]},
    ]}}}
    encoded = canonical_mask_data(raw, 1, width=10, height=10)
    assert '"events"' in encoded and '"rect"' in encoded and '"stroke"' in encoded
    assert encoded.index('"rect"') < encoded.index('"stroke"')


def test_static_mask_edge_controls_apply_identically_on_the_anchor_frame():
    images = _clip(frames=3, height=40, width=50)
    data = {"frames": {"0": {"events": [
        {"type": "rect", "mode": "add", "x": 0.3, "y": 0.3, "w": 0.2, "h": 0.2}
    ]}}}
    mask, _, anchors = build_mask_sequence(
        images, data, tracking_mode="static", grow=3, feather=2
    )
    assert anchors == {0}
    assert np.array_equal(mask[0], mask[1])
    assert np.array_equal(mask[1], mask[2])
    assert np.any((mask[0] > 0) & (mask[0] < 1))
    assert mask[0, 16, 12] > 0  # Outside the painted rectangle, inside its grown edge.


def _inherit_document():
    return {
        "frames": {
            "0": {"events": [
                {"type": "rect", "mode": "add", "x": 0.15, "y": 0.15, "w": 0.55, "h": 0.55},
            ]},
            "2": {"inherit": True, "events": [
                {"type": "rect", "mode": "erase", "x": 0.15, "y": 0.15, "w": 0.15, "h": 0.15},
                {"type": "rect", "mode": "add", "x": 0.70, "y": 0.70, "w": 0.12, "h": 0.12},
            ]},
        }
    }


def test_inherit_is_canonical_and_must_be_boolean():
    parsed = parse_mask_data(_inherit_document(), 4)
    assert parsed["frames"]["2"]["inherit"] is True
    assert '"inherit":true' in canonical_mask_data(_inherit_document(), 4)

    for invalid in ("true", 1, 0, None, [], {}):
        document = {"frames": {"0": {"inherit": invalid, "events": []}}}
        with pytest.raises(MaskDataError, match="inherit must be a boolean"):
            parse_mask_data(document, 1)


def test_inherited_erase_keeps_the_propagated_mask_and_becomes_anchor():
    images = _clip()
    mask, _parsed, anchors = build_mask_sequence(
        images, _inherit_document(), tracking_mode="keyframes", grow=0, feather=0
    )
    assert anchors == {0, 2}
    # The independently painted anchor is present outside the inherited erase.
    assert mask[2, 6, 6] == 0
    assert mask[2, 18, 18] == 1
    # A frame after the correction inherits the corrected anchor rather than
    # reverting to the pre-correction rectangle.
    assert mask[3, 6, 6] == 0
    assert mask[3, 18, 18] == 1
    assert mask[3, 25, 25] == 1


def test_reloaded_anchor_list_does_not_erase_inherited_baseline():
    images = _clip()
    document = _inherit_document()
    expected, _, _ = build_mask_sequence(images, document, grow=0, feather=0)
    document["anchors"] = [0, 2]
    actual, parsed, _ = build_mask_sequence(images, document, grow=0, feather=0)
    assert np.array_equal(actual, expected)
    from ths_universal_inpaint.mask_core import derive_edit_base_sequence
    bases = derive_edit_base_sequence(images, parsed)
    assert bases[2, 18, 18] == 1
    assert bases[0].sum() == 0


def test_empty_independent_key_survives_roundtrip_and_stops_mask():
    document = _inherit_document()
    document["frames"]["2"] = {"events": [], "inherit": False}
    canonical = canonical_mask_data(document, 4)
    mask, parsed, anchors = build_mask_sequence(_clip(), canonical, grow=0, feather=0)
    assert parsed["frames"]["2"] == {"events": [], "inherit": False}
    assert anchors == {0, 2}
    assert mask[0].sum() > 0
    assert mask[2:].sum() == 0


def test_edit_preview_reuses_tracking_pass(monkeypatch):
    import ths_universal_inpaint.mask_core as core
    calls = []
    monkeypatch.setattr(core, "_flow_between", lambda a, b: calls.append(1))
    document = _inherit_document()
    del document["frames"]["2"]
    mask, _, _, bases = build_mask_sequence(_clip(), document, grow=0, feather=0, return_edit_bases=True)
    assert len(calls) == 3  # one adjacent-frame pass, also reused by edit preview
    assert bases[0].sum() == 0
    assert np.array_equal(bases[2], mask[2])


def test_cache_eviction_preserves_unowned_paths(tmp_path, monkeypatch):
    import ths_universal_inpaint.mask_core as core
    monkeypatch.setitem(sys.modules, "folder_paths", types.SimpleNamespace(get_temp_directory=lambda: str(tmp_path)))
    monkeypatch.setattr(core, "MAX_TEMP_CACHE_SESSIONS", 1)
    unrelated = tmp_path / core.TEMP_CACHE_ROOT / "session-user-backup"
    unrelated.mkdir(parents=True)
    (unrelated / "keep.txt").write_text("user data", encoding="utf-8")
    images = _clip(frames=1, height=8, width=8)
    masks = np.zeros((1, 8, 8), dtype=np.float32)
    old, _ = cache_preview_assets(images, masks)
    new, _ = cache_preview_assets(images, masks)
    assert not (tmp_path / old[0]["subfolder"]).exists()
    assert (tmp_path / new[0]["subfolder"]).is_dir()
    assert (unrelated / "keep.txt").read_text(encoding="utf-8") == "user data"


def test_static_mode_keeps_legacy_zero_based_event_order_with_inherit_flag():
    images = _clip(frames=2)
    document = {
        "frames": {
            "0": {"events": [{"type": "rect", "mode": "add", "x": 0.1, "y": 0.1, "w": 0.6, "h": 0.6}]},
            "1": {"inherit": True, "events": [{"type": "rect", "mode": "erase", "x": 0.1, "y": 0.1, "w": 0.1, "h": 0.1}]},
        }
    }
    mask, _parsed, _anchors = build_mask_sequence(
        images, document, tracking_mode="static", grow=0, feather=0
    )
    expected = rasterize_events(
        [*document["frames"]["0"]["events"], *document["frames"]["1"]["events"]],
        images.shape[1],
        images.shape[2],
    )
    assert np.array_equal(mask[0], expected)
    assert np.array_equal(mask[1], expected)


def test_build_mask_sequence_can_return_pre_postprocess_raw_mask():
    images = _clip(frames=2, height=32, width=32)
    document = {
        "frames": {
            "0": {"events": [{"type": "rect", "mode": "add", "x": 0.25, "y": 0.25, "w": 0.5, "h": 0.5}]}
        }
    }
    mask, _parsed, _anchors, raw_mask = build_mask_sequence(
        images,
        document,
        tracking_mode="static",
        grow=4,
        feather=3,
        return_raw_mask=True,
    )
    assert raw_mask.shape == mask.shape
    assert float(raw_mask[0, 6, 16]) == 0.0
    assert float(mask[0, 6, 16]) > 0.0


def test_all_frame_cache_uses_temp_descriptors_and_isolates_sessions(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "folder_paths", types.SimpleNamespace(
        get_temp_directory=lambda: str(tmp_path),
    ))
    images = _clip(frames=3, height=40, width=60)
    masks = np.zeros((3, 40, 60), dtype=np.float32)
    edit_bases = np.zeros_like(masks)
    raw_masks = np.zeros_like(masks)
    descriptors, info = cache_preview_assets(
        images, masks, edit_bases=edit_bases, raw_masks=raw_masks, source_session="source-A"
    )
    assert info["available"] is True
    assert len(descriptors) == 3
    first = descriptors[0]
    assert first["type"] == "temp"
    assert first["mask"]["type"] == "temp"
    assert first["raw_mask"]["type"] == "temp"
    assert first["edit_base"]["type"] == "temp"
    assert "data_url" not in first
    assert first["width"] <= 640 and first["height"] <= 640
    for item in descriptors:
        for descriptor in (item, item["mask"], item["raw_mask"], item["edit_base"]):
            assert (tmp_path / descriptor["subfolder"] / descriptor["filename"]).is_file()

    second, second_info = cache_preview_assets(
        images, masks, edit_bases=edit_bases, source_session="source-A"
    )
    assert second_info["available"] is True
    assert second_info["session"] != info["session"]
    assert second[0]["subfolder"] != first["subfolder"]


def test_parse_mask_data_layers_validation_and_v1_compat():
    from ths_universal_inpaint.mask_core import MAX_MASK_LAYERS

    legacy = parse_mask_data({"frames": {"0": {"events": [{"type": "rect", "mode": "add", "x": 0.1, "y": 0.1, "w": 0.2, "h": 0.2}]}}})
    assert "layers" not in legacy and "active_layer_id" not in legacy

    multi = parse_mask_data(
        {
            "layers": [
                {
                    "id": "layer-1",
                    "name": "SAM3",
                    "type": "sam3",
                    "blend": "add",
                    "enabled": True,
                    "start_frame": 0,
                    "end_frame": 3,
                    "sam3": {"action": "frame", "frame": 1, "direction": "both", "prompt": {"frame": 1, "points": [[0.2, 0.2]], "labels": [1]}},
                    "frames": {},
                },
                {
                    "id": "layer-2",
                    "name": "Статика",
                    "type": "static",
                    "blend": "subtract",
                    "enabled": True,
                    "start_frame": 1,
                    "end_frame": -1,
                    "frames": {"0": {"events": [{"type": "rect", "mode": "add", "x": 0.4, "y": 0.4, "w": 0.2, "h": 0.2}]}},
                },
            ],
            "active_layer_id": "layer-2",
        },
        frame_count=4,
    )
    assert len(multi["layers"]) == 2
    assert multi["active_layer_id"] == "layer-2"
    assert multi["tracking_mode"] == "static"
    assert multi["layers"][0]["type"] == "sam3"
    assert multi["layers"][1]["blend"] == "subtract"

    # Defaults active_layer_id to first layer when omitted.
    default_active = parse_mask_data({"layers": [{"id": "a", "type": "static", "frames": {}}]})
    assert default_active["active_layer_id"] == "a"

    # Validation failures.
    for bad in (
        {"layers": []},
        {"layers": [{"id": f"l-{i}", "type": "static", "frames": {}} for i in range(MAX_MASK_LAYERS + 1)]},
        {"layers": [{"id": "dup", "type": "static", "frames": {}}, {"id": "dup", "type": "static", "frames": {}}]},
        {"layers": [{"id": "a", "type": "unknown", "frames": {}}]},
        {"layers": [{"id": "a", "type": "static", "blend": "xor", "frames": {}}]},
        {"layers": [{"id": "a", "type": "static", "frames": {}}], "active_layer_id": "missing"},
    ):
        with pytest.raises(MaskDataError):
            parse_mask_data(bad)


def test_build_mask_sequence_multilayer_compositing_and_independent_cache(monkeypatch):
    import ths_universal_inpaint.mask_core as core
    import ths_universal_inpaint.mask_sam3_video as video

    core.clear_raw_tracking_cache()
    video.clear_sam3_video_cache()
    images = _clip(frames=4, height=40, width=60)
    track_calls = []

    def fake_predict(image, event):
        out = np.zeros(images.shape[1:3], dtype=bool)
        out[5:20, 5:25] = True
        return out

    def fake_track(imgs, prompts, *, seed, start, end, direction):
        track_calls.append((start, end, direction))
        out = np.zeros(imgs.shape[1:3], dtype=bool)
        out[5:20, 5:25] = True
        return {idx: out.copy() for idx in range(start, end + 1)}

    monkeypatch.setattr(video, "_predict_native", fake_predict)
    monkeypatch.setattr(video, "_native_track", fake_track)

    sam3_seed_doc = {
        "tracking_mode": "sam3",
        "sam3": {"action": "frame", "frame": 0, "direction": "both", "prompt": {"frame": 0, "points": [[0.2, 0.2]], "labels": [1]}},
        "frames": {},
    }
    _, _, _, _, seed_meta = core.build_mask_sequence(
        images, sam3_seed_doc, tracking_mode="sam3", grow=0, feather=0, return_edit_bases=True, return_sam3_meta=True
    )
    token = seed_meta["seed_token"]

    # Pass 1: SAM3 (+) union Static (+), across distinct ranges.
    doc_union = {
        "layers": [
            {
                "id": "l-sam3",
                "type": "sam3",
                "blend": "add",
                "enabled": True,
                "start_frame": 0,
                "end_frame": 3,
                "sam3": {"action": "track", "frame": 0, "direction": "both", "seed_token": token, "prompt": {"frame": 0, "points": [[0.2, 0.2]], "labels": [1]}},
                "frames": {},
            },
            {
                "id": "l-static",
                "type": "static",
                "blend": "add",
                "enabled": True,
                "start_frame": 2,
                "end_frame": 3,
                "frames": {"0": {"events": [{"type": "rect", "mode": "add", "x": 0.6, "y": 0.5, "w": 0.25, "h": 0.3}]}},
            },
        ],
        "active_layer_id": "l-static",
    }
    union_mask, _, _, _, _, _, layers_meta = core.build_mask_sequence(
        images, doc_union, tracking_mode="static", grow=0, feather=0, return_edit_bases=True, return_sam3_meta=True, return_raw_mask=True, return_layers_meta=True
    )
    assert len(track_calls) == 1
    assert len(layers_meta) == 2 and all(item["has_mask"] for item in layers_meta)
    assert float(union_mask[0, 10, 10]) == 1.0  # SAM3 active on frame 0
    assert float(union_mask[0, 25, 42]) == 0.0  # Static inactive on frame 0 (start_frame=2)
    assert float(union_mask[2, 25, 42]) == 1.0  # Static active on frame 2

    # Pass 2: Add Static subtract layer carving into SAM3 region without re-running native SAM3 track.
    before_hits = core.raw_tracking_cache_info()["hits"]
    doc_sub = {
        "layers": [
            doc_union["layers"][0],
            doc_union["layers"][1],
            {
                "id": "l-cut",
                "type": "static",
                "blend": "subtract",
                "enabled": True,
                "start_frame": 0,
                "end_frame": 3,
                "frames": {"0": {"events": [{"type": "rect", "mode": "add", "x": 10 / 59, "y": 8 / 39, "w": 8 / 59, "h": 8 / 39}]}},
            },
        ],
        "active_layer_id": "l-cut",
    }
    sub_mask, _, _ = core.build_mask_sequence(images, doc_sub, tracking_mode="static", grow=0, feather=0)
    assert len(track_calls) == 1, "SAM3 video cache reused without a second native track run"
    assert core.raw_tracking_cache_info()["hits"] > before_hits, "l-static layer hits per-layer tracking cache"
    assert float(sub_mask[1, 12, 14]) == 0.0, "subtract layer cuts hole inside SAM3 region"
    assert float(sub_mask[1, 6, 6]) == 1.0, "uncut SAM3 pixel stays masked"

    # Intersect + disabled layer + single postprocess pass after composite.
    doc_intersect = {
        "layers": [
            {
                "id": "l-base",
                "type": "static",
                "blend": "add",
                "enabled": True,
                "frames": {"0": {"events": [{"type": "rect", "mode": "add", "x": 0.1, "y": 0.1, "w": 0.6, "h": 0.6}]}},
            },
            {
                "id": "l-gate",
                "type": "keyframes",
                "blend": "intersect",
                "enabled": True,
                "frames": {"0": {"events": [{"type": "rect", "mode": "add", "x": 0.3, "y": 0.3, "w": 0.5, "h": 0.5}]}},
            },
            {
                "id": "l-off",
                "type": "static",
                "blend": "add",
                "enabled": False,
                "frames": {"0": {"events": [{"type": "rect", "mode": "add", "x": 0.85, "y": 0.05, "w": 0.1, "h": 0.1}]}},
            },
        ],
        "active_layer_id": "l-gate",
    }
    inter_mask, _, _ = core.build_mask_sequence(images, doc_intersect, tracking_mode="keyframes", grow=0, feather=0)
    assert float(inter_mask[0, 6, 8]) == 0.0, "outside intersection is zero"
    assert float(inter_mask[0, 20, 25]) == 1.0, "inside intersection is one"
    assert float(inter_mask[0, 3, 55]) == 0.0, "disabled layer does not contribute"

    grown_mask, _, _, grown_raw = core.build_mask_sequence(
        images, doc_intersect, tracking_mode="keyframes", grow=3, feather=2, return_raw_mask=True
    )
    assert float(grown_raw[0, 10, 25]) == 0.0
    assert float(grown_mask[0, 10, 25]) > 0.0, "postprocess grow/feather applies to combined composite"


def test_encode_preview_assets_optional_edit_base_and_raw_mask():
    from ths_universal_inpaint.mask_core import encode_preview_assets

    images = np.zeros((3, 16, 16, 3), dtype=np.float32)
    masks = np.zeros((3, 16, 16), dtype=np.float32)
    edit_bases = np.zeros((3, 16, 16), dtype=np.float32)
    raw_masks = np.zeros((3, 16, 16), dtype=np.float32)

    compact = encode_preview_assets(images, masks)
    assert len(compact) == 3
    assert "edit_base" not in compact[0] and "raw_mask" not in compact[0]

    fallback = encode_preview_assets(images, masks, edit_bases=edit_bases, raw_masks=raw_masks)
    assert len(fallback) == 3
    assert fallback[0]["edit_base"].startswith("data:image/png;base64,")
    assert fallback[0]["raw_mask"].startswith("data:image/png;base64,")


def test_build_mask_sequence_and_cache_preview_emit_per_layer_masks(tmp_path, monkeypatch):
    import sys
    import types

    images = np.zeros((4, 40, 60, 3), dtype=np.float32)
    doc = {
        "layers": [
            {
                "id": "l-1",
                "type": "static",
                "blend": "add",
                "enabled": True,
                "start_frame": 0,
                "end_frame": 3,
                "frames": {"0": {"events": [{"type": "rect", "mode": "add", "x": 0.1, "y": 0.1, "w": 0.25, "h": 0.25}]}},
            },
            {
                "id": "l-2",
                "type": "static",
                "blend": "add",
                "enabled": True,
                "start_frame": 2,
                "end_frame": 3,
                "frames": {"0": {"events": [{"type": "rect", "mode": "add", "x": 0.6, "y": 0.5, "w": 0.25, "h": 0.3}]}},
            },
        ],
        "active_layer_id": "l-1",
    }
    mask, _parsed, _anchors, _eb, _sm, _raw, _lmeta, layer_masks = build_mask_sequence(
        images,
        doc,
        tracking_mode="static",
        grow=0,
        feather=0,
        return_edit_bases=True,
        return_sam3_meta=True,
        return_raw_mask=True,
        return_layers_meta=True,
        return_layer_masks=True,
    )
    assert set(layer_masks.keys()) == {"l-1", "l-2"}
    assert layer_masks["l-1"].shape == (4, 40, 60)
    assert not np.any(layer_masks["l-2"][0] > 0) and np.any(layer_masks["l-2"][2] > 0)

    monkeypatch.setitem(sys.modules, "folder_paths", types.SimpleNamespace(get_temp_directory=lambda: str(tmp_path)))
    descriptors, info = cache_preview_assets(images, mask, layer_masks=layer_masks)
    assert info["available"] is True and len(descriptors) == 4
    assert descriptors[0]["has_layer_masks"] is True
    assert "l-1" in descriptors[0]["layer_masks"]
    assert "l-2" not in descriptors[0]["layer_masks"]
    assert "l-2" in descriptors[2]["layer_masks"]


def _feathered_rect_mask(t: int, h: int, w: int, y0: int, y1: int, x0: int, x1: int, feather: int = 8) -> np.ndarray:
    import ths_universal_inpaint.mask_core as core

    mask = np.zeros((t, h, w), dtype=np.float32)
    mask[:, y0:y1, x0:x1] = 1.0
    return core.postprocess_mask(mask, grow=0, feather=feather)


def test_restore_crop_finishing_zero_outside_and_harmonic_gradient_match():
    import ths_universal_inpaint.mask_core as core

    t, h, w = 3, 128, 128
    # Smooth horizontal illumination gradient across the scene.
    x = np.linspace(-0.15, 0.15, w, dtype=np.float32)[None, None, :, None]
    y = np.linspace(-0.04, 0.04, h, dtype=np.float32)[None, :, None, None]
    base = np.clip(0.50 + x + y, 0.08, 0.92)
    source = np.repeat(np.repeat(base, t, axis=0), 3, axis=-1).astype(np.float32)
    # Generated crop lacks the left-to-right lighting gradient and has a slight hue tint.
    crop = np.full((t, h, w, 3), np.array([0.48, 0.52, 0.49], dtype=np.float32), dtype=np.float32)
    crop_info = core.plan_crop_window(source.shape[:3], None, {"mode": "full"})
    mask = _feathered_rect_mask(t, h, w, 36, 92, 32, 96, feather=8)

    out_mean, _ = core.restore_crop_window(source, crop, crop_info, mask=mask, color_match="mean_std")
    out_lab, _ = core.restore_crop_window(source, crop, crop_info, mask=mask, color_match="lab_ring")
    out_harm, applied = core.restore_crop_window(
        source,
        crop,
        crop_info,
        mask=mask,
        color_match="harmonic_seam",
        blend_mode="multiband",
        detail_match=0.6,
        grain_match=1.0,
    )

    outside = applied == 0.0
    assert np.any(outside)
    assert float(np.max(np.abs(out_lab[outside] - source[outside]))) == 0.0
    assert float(np.max(np.abs(out_harm[outside] - source[outside]))) == 0.0

    interior = (applied > 0.99)
    err_mean = float(np.mean(np.abs(out_mean[interior] - source[interior])))
    err_lab = float(np.mean(np.abs(out_lab[interior] - source[interior])))
    err_harm = float(np.mean(np.abs(out_harm[interior] - source[interior])))
    assert err_harm < err_mean * 0.45
    assert err_harm < err_lab * 0.45


def test_restore_crop_harmonic_multiband_does_not_bleed_high_contrast_neighbor():
    import ths_universal_inpaint.mask_core as core

    t, h, w = 2, 128, 128
    # White shirt interior adjacent to dark black lapels on left & right (like Case A).
    source = np.full((t, h, w, 3), 0.92, dtype=np.float32)
    source[:, :, :38, :] = 0.02
    source[:, :, 90:, :] = 0.02
    crop = source.copy()
    # Slight brightness mismatch across the generated shirt region while keeping dark lapels intact.
    crop[:, :, 38:90, :] = 0.87
    mask = _feathered_rect_mask(t, h, w, 34, 94, 44, 84, feather=6)
    crop_info = core.plan_crop_window(source.shape[:3], None, {"mode": "full"})

    out, applied = core.restore_crop_window(
        source,
        crop,
        crop_info,
        mask=mask,
        color_match="harmonic_seam",
        blend_mode="multiband",
        detail_match=0.5,
        grain_match=0.5,
    )
    outside = applied == 0.0
    assert float(np.max(np.abs(out[outside] - source[outside]))) == 0.0
    # Dark lapels must never pull the white shirt brightness down toward 0.
    interior_luma = out[:, 44:84, 52:76, :].mean()
    assert interior_luma > 0.88
    assert float(out[:, 44:84, 44:84, :].min()) > 0.87

    # Uniform crop shift across the whole crop (even clipped at 0.02 dark lapels) lifts shirt > 0.895 without dark bleed.
    shifted_crop = np.clip(source - 0.05, 0.0, 1.0)
    out_shifted, applied_shifted = core.restore_crop_window(
        source,
        shifted_crop,
        crop_info,
        mask=mask,
        color_match="harmonic_seam",
        blend_mode="multiband",
    )
    assert float(np.max(np.abs(out_shifted[applied_shifted == 0.0] - source[applied_shifted == 0.0]))) == 0.0
    assert float(out_shifted[:, 44:84, 52:76, :].mean()) > 0.895
    assert float(out_shifted[:, 44:84, 44:84, :].min()) > 0.885


def test_restore_crop_grain_and_detail_match_and_temporal_noise():
    import ths_universal_inpaint.mask_core as core

    rng = np.random.default_rng(7)
    t, h, w = 3, 128, 128
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    pattern = 0.50 + 0.08 * np.sin(xx * 0.6) * np.sin(yy * 0.6)
    clean_plate = np.repeat(np.repeat(pattern[None, ..., None], t, axis=0), 3, axis=-1)
    # 1) Noiseless plate: grain_match adds near-zero noise.
    crop_clean = clean_plate.copy()
    mask = _feathered_rect_mask(t, h, w, 32, 96, 32, 96, feather=6)
    crop_info = core.plan_crop_window(clean_plate.shape[:3], None, {"mode": "full"})
    out_clean, _ = core.restore_crop_window(
        clean_plate, crop_clean, crop_info, mask=mask, color_match="none", grain_match=1.0, detail_match=1.0
    )
    assert float(np.std(out_clean[:, 40:88, 40:88, :] - clean_plate[:, 40:88, 40:88, :])) < 0.01

    # 2) Noisy textured plate vs smooth blurred generated center: grain_match + detail_match restore both.
    noisy_src = np.clip(clean_plate + rng.normal(0.0, 0.025, size=clean_plate.shape).astype(np.float32), 0.0, 1.0)
    blurred_crop = np.stack([core._gaussian_blur(clean_plate[i], 2.0) for i in range(t)], axis=0)
    out_matched, applied = core.restore_crop_window(
        noisy_src,
        blurred_crop,
        crop_info,
        mask=mask,
        color_match="none",
        detail_match=1.0,
        grain_match=1.0,
    )
    assert float(np.max(np.abs(out_matched[applied == 0.0] - noisy_src[applied == 0.0]))) == 0.0
    hp_before = float(np.std(blurred_crop[0, 44:84, 44:84, :] - core._gaussian_blur(blurred_crop[0], 0.9)[44:84, 44:84, :]))
    hp_after = float(np.std(out_matched[0, 44:84, 44:84, :] - core._gaussian_blur(out_matched[0], 0.9)[44:84, 44:84, :]))
    assert hp_after > hp_before * 2.0
    # Temporal grain must vary frame to frame (not frozen screen door).
    assert float(np.mean(np.abs(out_matched[0, 44:84, 44:84, :] - out_matched[1, 44:84, 44:84, :]))) > 0.005


def test_restore_crop_grain_calibrated_ratio_and_dark_bokeh_chroma_suppression():
    import ths_universal_inpaint.mask_core as core

    rng = np.random.default_rng(19)
    t, h, w = 2, 128, 128
    # 1) Flat noisy midtone plate with noiseless generated core -> output Immerkaer MAD matches ring within [0.80, 1.20].
    flat_noisy = np.clip(0.50 + rng.normal(0.0, 0.020, size=(t, h, w, 3)).astype(np.float32), 0.0, 1.0)
    flat_crop = np.full((t, h, w, 3), 0.50, dtype=np.float32)
    mask = _feathered_rect_mask(t, h, w, 36, 92, 36, 92, feather=6)
    crop_info = core.plan_crop_window(flat_noisy.shape[:3], None, {"mode": "full"})

    out_flat, _ = core.restore_crop_window(
        flat_noisy, flat_crop, crop_info, mask=mask, color_match="none", grain_match=1.0
    )
    ring_imm = float(1.4826 * np.median(np.abs(core._immerkaer_noise_map(core._rgb_to_ycbcr(flat_noisy[0])[..., 0])[10:30, 10:118])))
    core_imm = float(1.4826 * np.median(np.abs(core._immerkaer_noise_map(core._rgb_to_ycbcr(out_flat[0])[..., 0])[46:82, 46:82])))
    ratio = core_imm / max(ring_imm, 1e-6)
    assert 0.80 <= ratio <= 1.20

    # 2) Dark bokeh interior (Y = 0.05) surrounded by textured noisy midtone ring (Y = 0.45 + noise) -> chroma speckles suppressed.
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    knit = 0.45 + 0.06 * np.sin(xx * 0.9) * np.sin(yy * 0.9)
    ring_src = np.repeat(np.repeat(knit[None, ..., None], t, axis=0), 3, axis=-1)
    ring_src += rng.normal(0.0, 0.020, size=ring_src.shape).astype(np.float32)
    ring_src[:, 36:92, 36:92, :] = 0.05 + rng.normal(0.0, 0.002, size=(t, 56, 56, 3)).astype(np.float32)
    ring_src = np.clip(ring_src, 0.0, 1.0)
    dark_crop = np.full((t, h, w, 3), 0.05, dtype=np.float32)

    out_dark, _ = core.restore_crop_window(
        ring_src, dark_crop, crop_info, mask=mask, color_match="none", grain_match=1.0
    )
    dark_ycc = core._rgb_to_ycbcr(out_dark[0, 44:84, 44:84, :])
    assert float(np.std(dark_ycc[..., 1])) < 0.0005
    assert float(np.std(dark_ycc[..., 2])) < 0.0005


def test_restore_crop_holdout_preserves_foreground_and_avoids_bias():
    import ths_universal_inpaint.mask_core as core

    t, h, w = 2, 128, 128
    # Neutral gray background + bright red foreground finger crossing from bottom to center.
    source = np.full((t, h, w, 3), 0.45, dtype=np.float32)
    fg = np.zeros((t, h, w), dtype=np.float32)
    fg[:, 48:128, 52:76] = 1.0
    source[fg > 0.5] = np.array([0.92, 0.15, 0.12], dtype=np.float32)

    crop = np.full((t, h, w, 3), 0.40, dtype=np.float32)  # slightly darker generated plate
    mask = _feathered_rect_mask(t, h, w, 24, 96, 24, 104, feather=6)
    crop_info = core.plan_crop_window(source.shape[:3], None, {"mode": "full"})

    out, applied = core.restore_crop_window(
        source,
        crop,
        crop_info,
        mask=mask,
        color_match="harmonic_seam",
        blend_mode="multiband",
        holdout_mask=fg,
    )
    fg_pixels = fg > 0.5
    assert float(np.max(np.abs(out[fg_pixels] - source[fg_pixels]))) == 0.0
    assert np.all(applied[fg_pixels] == 0.0)
    # Background aligned to 0.45 gray without red bleed from the foreground occluder.
    bg_center = out[:, 32:44, 34:48, :].mean(axis=(0, 1, 2))
    assert abs(float(bg_center[0]) - float(bg_center[1])) < 0.03
    assert abs(float(bg_center[0]) - 0.45) < 0.02


def test_restore_crop_finishing_numpy_fallback(monkeypatch):
    import ths_universal_inpaint.mask_core as core

    monkeypatch.setattr(core, "cv2", None)
    t, h, w = 2, 64, 64
    source = np.full((t, h, w, 3), 0.55, dtype=np.float32)
    crop = np.full((t, h, w, 3), 0.45, dtype=np.float32)
    mask = np.zeros((t, h, w), dtype=np.float32)
    mask[:, 16:48, 16:48] = 1.0
    crop_info = core.plan_crop_window(source.shape[:3], None, {"mode": "full"})

    out, applied = core.restore_crop_window(
        source,
        crop,
        crop_info,
        mask=mask,
        color_match="harmonic_seam",
        blend_mode="multiband",
        detail_match=0.5,
        grain_match=0.5,
    )
    assert float(np.max(np.abs(out[applied == 0.0] - source[applied == 0.0]))) == 0.0
    assert abs(float(out[:, 24:40, 24:40, :].mean()) - 0.55) < 0.03


def test_align_and_composite_anchor_sift_negative_idx_and_fallbacks(monkeypatch):
    import cv2  # noqa: PLC0415
    import ths_universal_inpaint.mask_core as core

    rng = np.random.default_rng(123)
    t, h, w = 3, 256, 256
    # Asymmetric multi-scale texture + unique local landmarks outside the mask for Lowe ratio test
    tex = rng.uniform(0.15, 0.85, size=(h, w, 3)).astype(np.float32)
    tex = 0.65 * core._gaussian_blur(tex, 1.8) + 0.35 * core._gaussian_blur(
        rng.uniform(0.0, 1.0, (h, w, 3)).astype(np.float32), 4.5
    )
    for _ in range(20):
        y0, x0 = int(rng.integers(10, 220)), int(rng.integers(10, 200))
        if 70 <= x0 <= 170 and 75 <= y0 <= 180:
            continue
        rad = int(rng.integers(8, 20))
        col = tuple(float(c) for c in rng.uniform(0.05, 0.98, 3))
        cv2.circle(tex, (x0, y0), rad, col, -1)
        cv2.rectangle(
            tex,
            (max(0, x0 - rad // 2), max(0, y0 - rad // 2)),
            (min(w - 1, x0 + rad), min(h - 1, y0 + rad)),
            (1.0 - col[0], col[1], 0.2),
            2,
        )

    # Replicate-pad right 24 columns (mimicking THSFramePadToMultiple)
    tex[:, 232:, :] = tex[:, 231:232, :]
    base = np.repeat(tex[None], t, axis=0)
    # Place distinct interior target pattern on frame index -1 (t - 1 = 2)
    target_f2 = tex.copy()
    target_f2[84:172, 76:164, :] = np.array([0.22, 0.65, 0.78], dtype=np.float32)
    mask = _feathered_rect_mask(t, h, w, 80, 176, 72, 168, feather=6)

    # Simulate an image-generator output that was scaled (0.85x width, 0.82x height) and shifted into 240x288
    mat_fwd = np.array([[0.85, 0.01, 14.0], [-0.01, 0.82, 10.0]], dtype=np.float32)
    anchor_edited = (
        cv2.warpAffine(
            np.clip(target_f2 * 255.0, 0, 255).astype(np.uint8),
            mat_fwd,
            (240, 288),
            flags=cv2.INTER_LANCZOS4,
            borderMode=cv2.BORDER_REFLECT_101,
        ).astype(np.float32)
        / 255.0
    )

    # Verify exact SIFT alignment geometry recovery & pixel lock outside mask
    comp_geom, resolved_idx, report = core.align_and_composite_anchor(
        base,
        anchor_edited,
        mask,
        frame_index=-1,
        align_mode="auto_sift_affine",
        color_match="none",
        blend_mode="alpha",
        detail_match=0.0,
        grain_match=0.0,
    )
    assert resolved_idx == 2
    assert report["mode_used"] in ("auto_sift_affine", "auto_sift_similarity")
    assert report["inliers"] >= 10
    assert abs(report["sx"] - 1.1765) < 0.03 and abs(report["sy"] - 1.2195) < 0.03
    assert report["outside_max_diff"] == 0.0
    outside = mask[2] == 0.0
    assert float(np.max(np.abs(comp_geom[0][outside] - base[2][outside]))) == 0.0
    assert float(np.mean(np.abs(comp_geom[0, 96:160, 88:152, :] - target_f2[96:160, 88:152, :]))) < 0.02

    # Also verify harmonic_seam + multiband finishing preserves exact zero diff outside mask
    comp_harm, idx_h, rep_h = core.align_and_composite_anchor(
        base,
        anchor_edited,
        mask,
        frame_index=-1,
        align_mode="auto_sift_affine",
        color_match="harmonic_seam",
        blend_mode="multiband",
        detail_match=0.4,
        grain_match=0.5,
    )
    assert idx_h == 2 and rep_h["outside_max_diff"] == 0.0
    assert float(np.max(np.abs(comp_harm[0][outside] - base[2][outside]))) == 0.0

    # Low-texture blank plate falls back cleanly to resize_only without crashing
    blank = np.full((2, 64, 64, 3), 0.5, dtype=np.float32)
    blank_m = _feathered_rect_mask(2, 64, 64, 16, 48, 16, 48, feather=4)
    comp_fb, idx_fb, rep_fb = core.align_and_composite_anchor(blank, np.full((1, 80, 60, 3), 0.3, dtype=np.float32), blank_m, frame_index=0)
    assert idx_fb == 0 and rep_fb["mode_used"] == "resize_only" and rep_fb["outside_max_diff"] == 0.0

    # Pure-NumPy fallback when cv2 is None
    monkeypatch.setattr(core, "cv2", None)
    comp_np, idx_np, rep_np = core.align_and_composite_anchor(blank, np.full((1, 80, 60, 3), 0.3, dtype=np.float32), blank_m, frame_index=0)
    assert idx_np == 0 and rep_np["mode_used"] == "resize_only" and rep_np["outside_max_diff"] == 0.0


def test_restore_crop_harmonic_seam_no_halo_on_high_contrast_insert():
    import ths_universal_inpaint.mask_core as core

    h, w = 256, 256
    floor_rgb = np.array([170.0 / 255.0, 147.0 / 255.0, 108.0 / 255.0], dtype=np.float32)
    orig = np.broadcast_to(floor_rgb, (1, h, w, 3)).copy()
    gen = orig.copy()
    gen[:, 60:200, 100:156] = np.array([30.0 / 255.0, 32.0 / 255.0, 28.0 / 255.0], dtype=np.float32)

    raw_m = np.zeros((1, h, w), dtype=np.float32)
    raw_m[:, 60:200, 100:156] = 1.0
    app_m = core.postprocess_mask(raw_m, grow=6, feather=6)
    crop_info = core.plan_crop_window(app_m.shape, core.mask_extent(app_m), {"mode": "full"})

    for bm in ("alpha", "multiband"):
        out, applied = core.restore_crop_window(
            orig,
            gen,
            crop_info,
            mask=app_m,
            color_match="harmonic_seam",
            blend_mode=bm,
            detail_match=0.45,
            grain_match=0.0,
        )
        outside = applied == 0.0
        assert float(np.max(np.abs(out[outside] - orig[outside]))) == 0.0
        # Adjacent unmasked-by-object floor pixels inside the dilated feather band must never halo
        floor_band_r = out[0, 130, 85:100, 0] * 255.0
        assert float(floor_band_r.max()) < 171.0

    # Genuine +0.06 exposure shift on generated crop still corrects without dark-edge haloing
    shifted_gen = np.clip(gen + 0.06, 0.0, 1.0)
    out_shift, applied_shift = core.restore_crop_window(
        orig,
        shifted_gen,
        crop_info,
        mask=app_m,
        color_match="harmonic_seam",
        blend_mode="multiband",
        detail_match=0.45,
        grain_match=0.0,
    )
    outside_s = applied_shift == 0.0
    assert float(np.max(np.abs(out_shift[outside_s] - orig[outside_s]))) == 0.0
    floor_band_shifted_r = out_shift[0, 130, 85:100, 0]
    assert abs(float(floor_band_shifted_r.mean()) - float(floor_rgb[0])) < 0.015
    assert float(floor_band_shifted_r.max()) * 255.0 < 174.0


def test_normalize_contour_settings_validation_and_canonical_serialization():
    import json
    import ths_universal_inpaint.mask_core as core

    assert core.normalize_contour_settings(None) is None
    assert core.normalize_contour_settings({}) == {"enabled": False, "width": 8, "side": "both"}
    assert core.normalize_contour_settings({"enabled": True, "width": 12, "side": "outside"}) == {
        "enabled": True,
        "width": 12,
        "side": "outside",
    }

    for bad in (
        "invalid",
        {"enabled": "yes"},
        {"enabled": True, "width": -1},
        {"enabled": True, "width": 257},
        {"enabled": True, "width": True},
        {"enabled": True, "side": "diagonal"},
    ):
        with pytest.raises(MaskDataError):
            core.normalize_contour_settings(bad)

    plain = parse_mask_data({"frames": {"0": {"events": []}}}, 1)
    assert "contour" not in plain
    assert "contour" not in json.loads(canonical_mask_data(plain, 1))

    with_contour = parse_mask_data(
        {"frames": {"0": {"events": []}}, "contour": {"enabled": True, "width": 6, "side": "inside"}},
        1,
    )
    assert with_contour["contour"] == {"enabled": True, "width": 6, "side": "inside"}
    assert json.loads(canonical_mask_data(with_contour, 1))["contour"] == {
        "enabled": True,
        "width": 6,
        "side": "inside",
    }


def test_postprocess_mask_contour_modes_edge_protection_and_pipeline():
    import ths_universal_inpaint.mask_core as core

    pytest.importorskip("cv2")
    base = np.zeros((1, 80, 80), dtype=np.float32)
    base[0, 20:60, 20:60] = 1.0

    # 1. outside: exclusively outside original mask, hollow interior
    out_only = core.postprocess_mask(base, grow=0, feather=0, contour={"enabled": True, "width": 4, "side": "outside"})
    assert float(out_only[0, 20:60, 20:60].max()) == 0.0
    assert float(out_only[0, 40, 17]) == pytest.approx(1.0)
    assert float(out_only[0, 40, 16]) == pytest.approx(1.0)
    assert float(out_only[0, 40, 15]) == 0.0

    # 2. inside: exclusively inside original mask, 0 outside, hollow center
    in_only = core.postprocess_mask(base, grow=0, feather=0, contour={"enabled": True, "width": 4, "side": "inside"})
    assert float(in_only[0, :, :20].max()) == 0.0
    assert float(in_only[0, 40, 20]) == pytest.approx(1.0)
    assert float(in_only[0, 40, 23]) == pytest.approx(1.0)
    assert float(in_only[0, 40, 24]) == 0.0
    assert float(in_only[0, 40, 40]) == 0.0

    # 3. both: spans both inside and outside continuously, hollow center
    both = core.postprocess_mask(base, grow=0, feather=0, contour={"enabled": True, "width": 4, "side": "both"})
    assert float(both[0, 40, 16]) == pytest.approx(1.0)
    assert float(both[0, 40, 20]) == pytest.approx(1.0)
    assert float(both[0, 40, 23]) == pytest.approx(1.0)
    assert float(both[0, 40, 15]) == 0.0
    assert float(both[0, 40, 24]) == 0.0
    assert float(both[0, 40, 40]) == 0.0

    # 4. Grow -> Contour -> Feather ordering
    piped = core.postprocess_mask(base, grow=3, feather=2, contour={"enabled": True, "width": 4, "side": "outside"})
    assert float(piped[0, 40, 40]) == 0.0
    assert 0.0 < float(piped[0, 40, 17]) < 1.0
    assert float(piped[0, 40, 15]) > 0.5

    # 5. Edge cases: empty mask, full-frame mask, border-touching mask
    empty = np.zeros((1, 40, 40), dtype=np.float32)
    assert float(core.postprocess_mask(empty, contour={"enabled": True, "width": 5, "side": "both"}).max()) == 0.0

    full = np.ones((1, 40, 40), dtype=np.float32)
    for side in ("outside", "inside", "both"):
        assert float(core.postprocess_mask(full, contour={"enabled": True, "width": 5, "side": side}).max()) == 0.0

    border = np.zeros((1, 40, 40), dtype=np.float32)
    border[0, :, :15] = 1.0
    border_in = core.postprocess_mask(border, grow=0, feather=0, contour={"enabled": True, "width": 4, "side": "inside"})
    assert float(border_in[0, 20, 0]) == 0.0, "frame border must not produce a fake interior contour stripe"
    assert float(border_in[0, 20, 14]) == pytest.approx(1.0)


def test_sequential_inherited_corrections_accumulate_chronologically():
    images = _clip(frames=5, height=40, width=50)
    doc = {
        "frames": {
            "0": {"events": [{"type": "rect", "mode": "add", "x": 0.1, "y": 0.1, "w": 0.3, "h": 0.3}]},
            "1": {"inherit": True, "events": [{"type": "rect", "mode": "add", "x": 0.6, "y": 0.1, "w": 0.2, "h": 0.2}]},
            "3": {"inherit": True, "events": [{"type": "rect", "mode": "erase", "x": 0.1, "y": 0.1, "w": 0.1, "h": 0.1}]},
        }
    }
    mask, _parsed, anchors, edit_bases = build_mask_sequence(
        images, doc, tracking_mode="keyframes", grow=0, feather=0, return_edit_bases=True
    )
    assert anchors == {0, 1, 3}
    # Frame 3 inherits frame 1's added rectangle AND keeps frame 0's untouched region while erasing its corner.
    assert float(mask[3, 6, 35]) == 1.0
    assert float(mask[3, 5, 6]) == 0.0
    assert float(mask[3, 13, 16]) == 1.0
    assert float(edit_bases[3, 6, 35]) == 1.0

    # Optical flow shares the same chronological accumulation without dropping frame 1's correction on frame 3.
    flow_mask, _p2, _a2, flow_bases = build_mask_sequence(
        images, doc, tracking_mode="optical_flow", grow=0, feather=0, return_edit_bases=True
    )
    assert float(flow_mask[3, 6, 35]) > 0.5
    assert float(flow_mask[3, 5, 6]) == 0.0
    assert float(flow_bases[3, 6, 35]) > 0.5


def test_static_mode_refines_rectangle_against_its_own_frame_image():
    pytest.importorskip("cv2")
    import cv2

    images = _clip(frames=3, height=80, width=100)
    # Frame 2 has a bright ellipse inside the refine box; frame 0 is pure black.
    cv2.ellipse(images[2], (50, 40), (16, 20), 0, 0, 360, (0.9, 0.4, 0.2), -1)
    doc = {
        "frames": {
            "2": {
                "events": [
                    {"type": "rect", "mode": "add", "refine": True, "refine_method": "grabcut", "x": 0.2, "y": 0.1, "w": 0.6, "h": 0.8}
                ]
            }
        }
    }
    mask, _parsed, _anchors = build_mask_sequence(images, doc, tracking_mode="static", grow=0, feather=0)
    assert float(mask[2, 40, 50]) == 1.0
    assert float(mask[2, 10, 22]) == 0.0
    assert np.array_equal(mask[0], mask[2])


def test_multilayer_emits_layer_edit_bases_only_on_edited_frames(tmp_path, monkeypatch):
    import sys
    import types

    images = _clip(frames=3, height=32, width=40)
    doc = {
        "layers": [
            {
                "id": "l-1",
                "type": "keyframes",
                "blend": "add",
                "enabled": True,
                "frames": {
                    "0": {"events": [{"type": "rect", "mode": "add", "x": 0.1, "y": 0.1, "w": 0.3, "h": 0.3}]},
                    "2": {"inherit": True, "events": [{"type": "rect", "mode": "add", "x": 0.6, "y": 0.6, "w": 0.2, "h": 0.2}]},
                },
            },
            {
                "id": "l-2",
                "type": "static",
                "blend": "add",
                "enabled": True,
                "frames": {"0": {"events": [{"type": "rect", "mode": "add", "x": 0.4, "y": 0.1, "w": 0.1, "h": 0.1}]}},
            },
        ],
        "active_layer_id": "l-1",
    }
    mask, _parsed, _a, _eb, _sm, _raw, _lmeta, layer_masks, layer_edit_bases = build_mask_sequence(
        images,
        doc,
        tracking_mode="keyframes",
        grow=0,
        feather=0,
        return_edit_bases=True,
        return_sam3_meta=True,
        return_raw_mask=True,
        return_layers_meta=True,
        return_layer_masks=True,
        return_layer_edit_bases=True,
    )
    assert "l-1" in layer_edit_bases
    # Frame 0 is an independent anchor -> pre-overlay edit_base is zero.
    assert float(layer_edit_bases["l-1"][0].max()) == 0.0
    # Frame 2 is an inherited edit -> pre-overlay edit_base holds frame 0's rect without frame 2's added rect.
    assert float(layer_edit_bases["l-1"][2, 5, 6]) == 1.0
    assert float(layer_edit_bases["l-1"][2, 22, 26]) == 0.0

    monkeypatch.setitem(sys.modules, "folder_paths", types.SimpleNamespace(get_temp_directory=lambda: str(tmp_path)))
    descriptors, info = cache_preview_assets(
        images, mask, layer_masks=layer_masks, layer_edit_bases=layer_edit_bases
    )
    assert info["available"] is True
    assert descriptors[0]["layer_edit_bases"]["l-1"] == "zero"
    assert "l-1" not in descriptors[1].get("layer_edit_bases", {})
    assert isinstance(descriptors[2]["layer_edit_bases"]["l-1"], dict)


def test_sam3_box_object_allows_negative_only_same_frame_refinement():
    images = _clip(frames=2)
    doc = {
        "tracking_mode": "sam3",
        "sam3": {
            "action": "frame",
            "frame": 0,
            "direction": "both",
            "objects": [
                {
                    "object_id": 1,
                    "frame": 0,
                    "x": 0.1,
                    "y": 0.1,
                    "w": 0.5,
                    "h": 0.5,
                    "points": [[0.3, 0.3]],
                    "labels": [0],
                }
            ],
        },
        "frames": {},
    }
    parsed = parse_mask_data(doc, images.shape[0], width=images.shape[2], height=images.shape[1])
    obj = parsed["sam3"]["objects"][0]
    assert obj["x"] == pytest.approx(0.1)
    assert obj["points"] == [[0.3, 0.3]]
    assert obj["labels"] == [0]

    bad_doc = {
        "tracking_mode": "sam3",
        "sam3": {
            "action": "frame",
            "frame": 0,
            "direction": "both",
            "objects": [
                {
                    "object_id": 1,
                    "frame": 0,
                    "points": [[0.3, 0.3]],
                    "labels": [0],
                }
            ],
        },
        "frames": {},
    }
    with pytest.raises(MaskDataError, match="positive"):
        parse_mask_data(bad_doc, images.shape[0], width=images.shape[2], height=images.shape[1])


def test_normalize_stabilize_settings_validation_and_canonical_serialization():
    import json
    import ths_universal_inpaint.mask_core as core

    assert core.normalize_stabilize_settings(None) is None
    assert core.normalize_stabilize_settings({}) == {"strength": 0, "mode": "smooth"}
    assert core.normalize_stabilize_settings({"strength": 3, "mode": "envelope"}) == {
        "strength": 3,
        "mode": "envelope",
    }
    assert core.normalize_stabilize_settings({"strength": 5, "mode": " Smooth "}) == {
        "strength": 5,
        "mode": "smooth",
    }

    for bad in (
        "invalid",
        123,
        {"strength": -1},
        {"strength": 6},
        {"strength": True},
        {"strength": "2"},
        {"mode": "unknown"},
        {"mode": 1},
    ):
        with pytest.raises(MaskDataError):
            core.normalize_stabilize_settings(bad)

    plain = parse_mask_data({"frames": {"0": {"events": []}}}, 1)
    assert "stabilize" not in plain
    assert "stabilize" not in json.loads(canonical_mask_data(plain, 1))

    with_stab = parse_mask_data(
        {"frames": {"0": {"events": []}}, "stabilize": {"strength": 4, "mode": "envelope"}},
        1,
    )
    assert with_stab["stabilize"] == {"strength": 4, "mode": "envelope"}
    assert json.loads(canonical_mask_data(with_stab, 1))["stabilize"] == {
        "strength": 4,
        "mode": "envelope",
    }


def test_stabilize_mask_sequence_passthrough_smooth_envelope_and_numpy_fallback(monkeypatch):
    import ths_universal_inpaint.mask_core as core

    # 7-frame 64x64 sequence with a sudden 1-frame dropout dip on frame 3
    seq = np.zeros((7, 64, 64), dtype=np.float32)
    seq[:, 16:48, 16:48] = 1.0
    seq[3, :, :] = 0.0
    seq[3, 28:36, 28:36] = 1.0

    # 1) strength == 0 -> strict passthrough
    out0, stats0 = core.stabilize_mask_sequence(seq, strength=0, mode="smooth")
    np.testing.assert_array_equal(out0, seq)
    assert stats0["before"] == stats0["after"]
    assert stats0["before"]["max_jump_pct"] > 50.0

    # 2) T < 2 -> strict passthrough even when strength > 0
    single = seq[:1].copy()
    out_single, stats_single = core.stabilize_mask_sequence(single, strength=4, mode="envelope")
    np.testing.assert_array_equal(out_single, single)
    assert stats_single["before"] == {"mean_jump_pct": 0.0, "max_jump_pct": 0.0}
    assert stats_single["after"] == stats_single["before"]

    # 3) smooth mode suppresses 1-frame dropout & cuts jump metrics sharply
    out_smooth, stats_smooth = core.stabilize_mask_sequence(seq, strength=3, mode="smooth", feather_px=4.0)
    assert out_smooth.shape == seq.shape
    assert float(out_smooth[3, 20, 20]) > 0.8
    assert stats_smooth["after"]["max_jump_pct"] < stats_smooth["before"]["max_jump_pct"] * 0.25
    assert stats_smooth["after"]["mean_jump_pct"] < stats_smooth["before"]["mean_jump_pct"] * 0.35
    # Soft edge preserved due to feather_px=4.0
    assert 0.0 < float(out_smooth[0, 16, 32]) < 1.0 or 0.0 < float(out_smooth[0, 15, 32]) < 1.0

    # 4) envelope mode prevents foreground dip and keeps union coverage
    out_env, stats_env = core.stabilize_mask_sequence(seq, strength=3, mode="envelope", feather_px=0.0)
    assert float(out_env[3, 18, 18]) > 0.9
    assert stats_env["after"]["max_jump_pct"] < stats_env["before"]["max_jump_pct"] * 0.25

    # 5) High-res (>512px) downscale + bilinear upscale round-trip
    hires = np.zeros((3, 600, 700), dtype=np.float32)
    hires[:, 150:450, 200:500] = 1.0
    hires[1, 150:450, 480:500] = 0.0
    out_hi, _ = core.stabilize_mask_sequence(hires, strength=2, mode="smooth")
    assert out_hi.shape == hires.shape
    assert 0.0 <= float(out_hi.min()) <= float(out_hi.max()) <= 1.0
    assert float(out_hi[1, 300, 490]) > 0.5

    # 6) Pure-NumPy fallback (scipy disabled) produces identical/matching results
    monkeypatch.setattr(core, "_scipy_median_filter", None)
    monkeypatch.setattr(core, "_scipy_maximum_filter1d", None)
    monkeypatch.setattr(core, "_scipy_gaussian_filter1d", None)
    out_np_smooth, _ = core.stabilize_mask_sequence(seq, strength=3, mode="smooth", feather_px=4.0)
    out_np_env, _ = core.stabilize_mask_sequence(seq, strength=3, mode="envelope", feather_px=0.0)
    np.testing.assert_allclose(out_np_smooth, out_smooth, atol=1e-4)
    np.testing.assert_allclose(out_np_env, out_env, atol=1e-4)


def test_build_mask_sequence_applies_stabilize_without_mutating_raw_mask_or_edit_bases():
    import ths_universal_inpaint.mask_core as core

    images = _clip(frames=5, height=48, width=48)
    doc = {
        "frames": {
            "0": {"events": [{"type": "rect", "mode": "add", "x": 0.2, "y": 0.2, "w": 0.6, "h": 0.6}]},
            "2": {"events": [{"type": "rect", "mode": "add", "x": 0.45, "y": 0.45, "w": 0.1, "h": 0.1}]},
            "3": {"events": [{"type": "rect", "mode": "add", "x": 0.2, "y": 0.2, "w": 0.6, "h": 0.6}]},
        },
        "stabilize": {"strength": 3, "mode": "smooth"},
    }
    mask, parsed, _anchors, edit_bases, raw_mask, stab_meta = build_mask_sequence(
        images,
        doc,
        tracking_mode="keyframes",
        grow=0,
        feather=0,
        return_edit_bases=True,
        return_raw_mask=True,
        return_stabilize_meta=True,
    )
    assert parsed["stabilize"] == {"strength": 3, "mode": "smooth"}
    assert stab_meta["applied"] is True
    assert stab_meta["stats"]["after"]["max_jump_pct"] < stab_meta["stats"]["before"]["max_jump_pct"]
    # Stabilized mask recovers frame 2's dropped area, while raw_mask retains original frame 2 dip.
    assert float(mask[2, 12, 12]) > 0.8
    assert float(raw_mask[2, 12, 12]) == 0.0
    assert float(edit_bases[2].max()) == 0.0




