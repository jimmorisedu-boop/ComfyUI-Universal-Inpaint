import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ths_universal_inpaint.mask_nodes import (  # noqa: E402
    NODE_CLASS_MAPPINGS,
    NODE_DISPLAY_NAME_MAPPINGS,
    THSFrameExactTrim,
    THSFramePadToMultiple,
    THSFrameRemovePadding,
    THSH3PadSourceLatentInputs,
)


def test_padding_nodes_registered_and_numpy_roundtrip():
    for cls in (
        THSFramePadToMultiple,
        THSFrameRemovePadding,
        THSFrameExactTrim,
        THSH3PadSourceLatentInputs,
    ):
        assert NODE_CLASS_MAPPINGS[cls.__name__] is cls
        assert cls.__name__ in NODE_DISPLAY_NAME_MAPPINGS
        assert cls.CATEGORY == "DAI/Universal Mask Editor"

    rng = np.random.default_rng(7)
    images = rng.uniform(0.0, 1.0, size=(10, 45, 50, 3)).astype(np.float32)

    padded, pad_info = THSFramePadToMultiple().run(images, multiple=32)
    assert padded.shape == (10, 64, 64, 3)
    assert pad_info == {"height": 45, "width": 50, "pad_bottom": 19, "pad_right": 14}
    # Right/bottom replication keeps original pixels untouched at [:, :45, :50]
    np.testing.assert_array_equal(padded[:, :45, :50], images)

    restored, = THSFrameRemovePadding().run(padded, pad_info)
    assert restored.shape == images.shape
    np.testing.assert_array_equal(restored, images)

    trimmed, = THSFrameExactTrim().run(padded, original_count=6)
    assert trimmed.shape == (6, 64, 64, 3)
    np.testing.assert_array_equal(trimmed[:, :45, :50], images[:6])


def test_h3_pad_source_latent_inputs_modulo_remainder_and_audio():
    images = np.linspace(0.0, 1.0, num=22 * 16 * 20 * 3, dtype=np.float32).reshape(22, 16, 20, 3)
    masks = np.ones((22, 16, 20), dtype=np.float32) * 0.75

    # Default modulo=17, remainder=5: next valid H3 length >= 22 is exactly 22 (1*17 + 5)
    p_img, p_msk, p_aud, orig, added, total = THSH3PadSourceLatentInputs().run(
        images, masks, model_fps=24.0, modulo=17, remainder=5, silence_sample_rate=48000, audio=None
    )
    assert (orig, added, total) == (22, 0, 22)
    assert p_img.shape == (22, 16, 20, 3)
    assert p_msk.shape == (22, 16, 20)
    assert p_aud["sample_rate"] == 48000
    assert p_aud["waveform"].shape == (1, 2, round(22 / 24.0 * 48000))

    # For 25 frames -> next valid H3 count >= 25 is 39 (2*17 + 5), so +14 tail frames
    images25 = np.zeros((25, 16, 20, 3), dtype=np.float32)
    images25[-1] = 0.88
    masks25 = np.zeros((25, 16, 20), dtype=np.float32)
    masks25[-1] = 0.5
    existing_audio = {"waveform": np.ones((1, 2, 10000), dtype=np.float32), "sample_rate": 48000}

    p_img2, p_msk2, p_aud2, orig2, added2, total2 = THSH3PadSourceLatentInputs().run(
        images25, masks25, model_fps=24.0, modulo=17, remainder=5, audio=existing_audio
    )
    assert (orig2, added2, total2) == (25, 14, 39)
    assert p_img2.shape == (39, 16, 20, 3)
    assert np.allclose(p_img2[25:], 0.88)
    assert np.allclose(p_msk2[25:], 0.5)
    assert p_aud2["waveform"].shape == (1, 2, round(39 / 24.0 * 48000))
    assert np.allclose(p_aud2["waveform"][..., :10000], 1.0)
    assert np.allclose(p_aud2["waveform"][..., 10000:], 0.0)


def test_padding_validation_errors():
    with pytest.raises(ValueError, match="multiple"):
        THSFramePadToMultiple().run(np.zeros((2, 8, 8, 3), dtype=np.float32), multiple=0)
    with pytest.raises(ValueError, match="pad_info"):
        THSFrameRemovePadding().run(np.zeros((2, 8, 8, 3), dtype=np.float32), {})
    with pytest.raises(ValueError, match="expected at least"):
        THSFrameExactTrim().run(np.zeros((4, 8, 8, 3), dtype=np.float32), original_count=10)
    with pytest.raises(ValueError, match="frame counts"):
        THSH3PadSourceLatentInputs().run(
            np.zeros((4, 8, 8, 3), dtype=np.float32),
            np.zeros((3, 8, 8), dtype=np.float32),
            model_fps=24.0,
        )
