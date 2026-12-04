"""Portable spatial/temporal padding and trimming nodes for video inpainting workflows."""

from __future__ import annotations

import math
from typing import Any, Mapping

import numpy as np


def _is_torch_tensor(value: Any) -> bool:
    return type(value).__module__.startswith("torch") and hasattr(value, "movedim")


def _as_numpy_float32(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        array = value.detach().cpu().numpy()
    else:
        array = np.asarray(value)
    return np.asarray(array, dtype=np.float32)


def _to_like_tensor(array: np.ndarray, template: Any) -> Any:
    if _is_torch_tensor(template):
        import torch  # type: ignore

        return torch.from_numpy(np.ascontiguousarray(array, dtype=np.float32)).to(
            device=template.device,
            dtype=template.dtype,
        )
    return np.ascontiguousarray(array, dtype=np.float32)


def pad_frames_to_multiple(
    images: Any,
    multiple: int = 32,
) -> tuple[Any, dict[str, int]]:
    """Pad only the right/bottom edges so crop coordinates remain unchanged."""

    divisor = int(multiple)
    if divisor < 1:
        raise ValueError("multiple must be at least 1")
    if _is_torch_tensor(images):
        import torch  # type: ignore
        import torch.nn.functional as F  # type: ignore

        if not isinstance(images, torch.Tensor) or images.ndim != 4:
            raise ValueError("images must have shape [T,H,W,C]")
        height, width = int(images.shape[1]), int(images.shape[2])
        pad_bottom = (-height) % divisor
        pad_right = (-width) % divisor
        if pad_bottom or pad_right:
            channel_first = images.movedim(-1, 1)
            padded = F.pad(
                channel_first,
                (0, pad_right, 0, pad_bottom),
                mode="replicate",
            ).movedim(1, -1)
        else:
            padded = images
        return padded, {
            "height": height,
            "width": width,
            "pad_bottom": pad_bottom,
            "pad_right": pad_right,
        }

    array = np.asarray(images)
    if array.ndim != 4:
        raise ValueError("images must have shape [T,H,W,C]")
    height, width = int(array.shape[1]), int(array.shape[2])
    pad_bottom = (-height) % divisor
    pad_right = (-width) % divisor
    if pad_bottom or pad_right:
        padded_np = np.pad(
            array,
            ((0, 0), (0, pad_bottom), (0, pad_right), (0, 0)),
            mode="edge",
        )
    else:
        padded_np = np.array(array, copy=True)
    return np.ascontiguousarray(padded_np, dtype=np.float32), {
        "height": height,
        "width": width,
        "pad_bottom": pad_bottom,
        "pad_right": pad_right,
    }


def remove_frame_padding(images: Any, pad_info: Mapping[str, Any]) -> Any:
    """Crop a decoded padded frame batch back to its exact source resolution."""

    try:
        height = int(pad_info["height"])
        width = int(pad_info["width"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("pad_info must contain source height and width") from exc
    if not hasattr(images, "ndim") or int(images.ndim) != 4:
        raise ValueError("images must have shape [T,H,W,C]")
    if height < 1 or width < 1 or height > int(images.shape[1]) or width > int(images.shape[2]):
        raise ValueError("pad_info source dimensions exceed decoded images")
    if _is_torch_tensor(images):
        return images[:, :height, :width].clone()
    return np.ascontiguousarray(np.asarray(images)[:, :height, :width])


def frame_exact_trim(images: Any, original_count: int) -> Any:
    """Trim tail frames back to exact source frame count."""

    count = int(original_count)
    if count < 1:
        raise ValueError("original_count must be at least 1")
    if len(images) < count:
        raise ValueError(f"generated {len(images)} frames, expected at least {count}")
    if _is_torch_tensor(images):
        return images[:count]
    return np.ascontiguousarray(np.asarray(images)[:count])


def _next_h3_frame_count(frame_count: int, modulo: int = 17, remainder: int = 5) -> int:
    """Return the smallest valid H3 timeline count (k * modulo + remainder >= frame_count)."""

    frame_count = int(frame_count)
    modulo = int(modulo)
    remainder = int(remainder)
    if frame_count < 1:
        raise ValueError("cannot pad an empty timeline")
    if modulo < 1:
        raise ValueError("modulo must be positive")
    if remainder < 0 or remainder >= modulo:
        raise ValueError("remainder must be in [0, modulo)")
    if frame_count <= remainder:
        return max(frame_count, remainder)
    return remainder + modulo * math.ceil((frame_count - remainder) / modulo)


def _pad_waveform(waveform: Any, target_samples: int) -> Any:
    if _is_torch_tensor(waveform):
        import torch  # type: ignore

        kept = waveform[..., :target_samples].clone()
        missing = target_samples - int(kept.shape[-1])
        if missing > 0:
            zeros = torch.zeros(
                (*waveform.shape[:-1], missing),
                device=waveform.device,
                dtype=waveform.dtype,
            )
            kept = torch.cat((kept, zeros), dim=-1)
        return kept

    arr = np.asarray(waveform)
    kept_np = np.array(arr[..., :target_samples], copy=True)
    missing = target_samples - int(kept_np.shape[-1])
    if missing > 0:
        zeros_np = np.zeros((*arr.shape[:-1], missing), dtype=arr.dtype)
        kept_np = np.concatenate((kept_np, zeros_np), axis=-1)
    return np.ascontiguousarray(kept_np)


def pad_h3_source_inputs(
    images: Any,
    mask: Any,
    audio: Mapping[str, Any] | None,
    model_fps: float,
    modulo: int = 17,
    remainder: int = 5,
    silence_sample_rate: int = 48000,
) -> tuple[Any, Any, dict[str, Any], int, int, int]:
    """Pad source images, masks, and audio upward to the H3 temporal latent grid.

    Real source frames stay intact at indices ``0..original_count-1``; only a repeated
    final image/mask tail and trailing silent audio samples are appended.
    """

    if not hasattr(images, "ndim") or int(images.ndim) < 1 or len(images) < 1:
        raise ValueError("images must contain at least one frame")
    if _is_torch_tensor(mask):
        source_mask = mask.unsqueeze(0) if int(mask.ndim) == 2 else mask
    else:
        source_mask = np.asarray(mask)
        if source_mask.ndim == 2:
            source_mask = source_mask[None, ...]
    if not hasattr(source_mask, "ndim") or int(source_mask.ndim) != 3:
        shape = getattr(source_mask, "shape", None)
        raise ValueError(f"expected mask [T,H,W], got {shape}")
    if len(images) != len(source_mask):
        raise ValueError("image and mask frame counts must match")

    fps_val = float(model_fps)
    if not math.isfinite(fps_val) or fps_val <= 0:
        raise ValueError("model_fps must be positive")

    original_count = len(images)
    padded_count = _next_h3_frame_count(original_count, modulo, remainder)
    added_frames = padded_count - original_count

    use_torch = _is_torch_tensor(images) or _is_torch_tensor(source_mask)
    if use_torch:
        import torch  # type: ignore

        img_t = images if _is_torch_tensor(images) else torch.from_numpy(_as_numpy_float32(images))
        msk_t = source_mask if _is_torch_tensor(source_mask) else torch.from_numpy(_as_numpy_float32(source_mask))
        if added_frames:
            image_tail = img_t[-1:].expand(added_frames, *img_t.shape[1:]).clone()
            mask_tail = msk_t[-1:].expand(added_frames, *msk_t.shape[1:]).clone()
            padded_images: Any = torch.cat((img_t, image_tail), dim=0)
            padded_mask: Any = torch.cat((msk_t, mask_tail), dim=0)
        else:
            padded_images = img_t
            padded_mask = msk_t
    else:
        img_np = np.asarray(images)
        msk_np = np.asarray(source_mask)
        if added_frames:
            image_tail = np.repeat(img_np[-1:], added_frames, axis=0)
            mask_tail = np.repeat(msk_np[-1:], added_frames, axis=0)
            padded_images = np.ascontiguousarray(np.concatenate((img_np, image_tail), axis=0))
            padded_mask = np.ascontiguousarray(np.concatenate((msk_np, mask_tail), axis=0))
        else:
            padded_images = img_np
            padded_mask = msk_np

    if audio is None:
        sample_rate = int(silence_sample_rate)
        if sample_rate < 1:
            raise ValueError("silence_sample_rate must be positive")
        if use_torch:
            import torch  # type: ignore

            waveform: Any = torch.zeros((1, 2, 0), device=padded_images.device, dtype=torch.float32)
        else:
            waveform = np.zeros((1, 2, 0), dtype=np.float32)
    else:
        if not isinstance(audio, Mapping):
            raise ValueError("audio must contain a waveform tensor")
        waveform = audio.get("waveform")
        if waveform is None or not hasattr(waveform, "ndim") or int(waveform.ndim) < 1:
            raise ValueError("audio must contain a waveform tensor")
        sample_rate = int(audio.get("sample_rate", 0))
        if sample_rate < 1:
            raise ValueError("audio sample_rate must be positive")

    target_samples = round(padded_count / fps_val * sample_rate)
    kept_waveform = _pad_waveform(waveform, target_samples)
    padded_audio = {"waveform": kept_waveform, "sample_rate": sample_rate}
    return (
        padded_images,
        padded_mask,
        padded_audio,
        original_count,
        added_frames,
        padded_count,
    )


class THSFramePadToMultiple:
    """Pad frame height/width outward on right/bottom edges to a model divisor."""

    CATEGORY = "DAI/Universal Mask Editor"
    SEARCH_ALIASES = ["dai", "pad", "frame pad", "multiple", "ths"]
    RETURN_TYPES = ("IMAGE", "THS_FRAME_PAD")
    RETURN_NAMES = ("padded_images", "pad_info")
    FUNCTION = "run"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "multiple": ("INT", {"default": 32, "min": 1, "max": 256}),
            }
        }

    def run(self, images: Any, multiple: int = 32):
        return pad_frames_to_multiple(images, multiple)


class THSFrameRemovePadding:
    """Crop padded video frames back to their exact source width and height."""

    CATEGORY = "DAI/Universal Mask Editor"
    SEARCH_ALIASES = ["dai", "unpad", "remove padding", "ths"]
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("images",)
    FUNCTION = "run"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "pad_info": ("THS_FRAME_PAD",),
            }
        }

    def run(self, images: Any, pad_info: Mapping[str, Any]):
        return (remove_frame_padding(images, pad_info),)


class THSFrameExactTrim:
    """Trim generated video frames back to the exact original frame count."""

    CATEGORY = "DAI/Universal Mask Editor"
    SEARCH_ALIASES = ["dai", "trim", "exact trim", "ths"]
    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "run"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "original_count": ("INT", {"default": 81, "min": 1}),
            }
        }

    def run(self, images: Any, original_count: int = 81):
        return (frame_exact_trim(images, original_count),)


class THSH3PadSourceLatentInputs:
    """Pad source images, mask, and optional audio to the MiniMax H3 frame grid."""

    CATEGORY = "DAI/Universal Mask Editor"
    SEARCH_ALIASES = ["dai", "h3", "pad source", "latent inputs", "ths"]
    RETURN_TYPES = ("IMAGE", "MASK", "AUDIO", "INT", "INT", "INT")
    RETURN_NAMES = (
        "padded_images",
        "padded_mask",
        "padded_audio",
        "original_count",
        "added_frames",
        "padded_count",
    )
    FUNCTION = "run"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "mask": ("MASK",),
                "model_fps": (
                    "FLOAT",
                    {
                        "default": 24.0,
                        "min": 1.0,
                        "max": 120.0,
                        "step": 0.01,
                        "tooltip": "MiniMax H3 internal timeline rate; not source playback FPS.",
                    },
                ),
                "modulo": ("INT", {"default": 17, "min": 1, "max": 256}),
                "remainder": ("INT", {"default": 5, "min": 0, "max": 255}),
                "silence_sample_rate": ("INT", {"default": 48000, "min": 8000, "max": 192000}),
            },
            "optional": {
                "audio": ("AUDIO",),
            },
        }

    def run(
        self,
        images: Any,
        mask: Any,
        model_fps: float = 24.0,
        modulo: int = 17,
        remainder: int = 5,
        silence_sample_rate: int = 48000,
        audio: Mapping[str, Any] | None = None,
    ):
        return pad_h3_source_inputs(
            images,
            mask,
            audio,
            model_fps,
            modulo,
            remainder,
            silence_sample_rate,
        )


__all__ = [
    "THSFramePadToMultiple",
    "THSFrameRemovePadding",
    "THSFrameExactTrim",
    "THSH3PadSourceLatentInputs",
    "frame_exact_trim",
    "pad_frames_to_multiple",
    "pad_h3_source_inputs",
    "remove_frame_padding",
]
