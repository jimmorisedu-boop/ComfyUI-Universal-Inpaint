# ComfyUI Universal Inpaint & Video Mask Editor

[Русский](README.md) · [5 Workflows Guide (RU)](docs/WORKFLOWS_RU.md) · [Node Reference (RU)](docs/NODES_RU.md) · [Mask Editor Walkthrough (RU)](docs/USER_GUIDE_RU.md) · [Installation](docs/INSTALL.md)

Interactive video mask editor, zero-leak seamless compositor, automatic `3:4` anchor alignment node, and **5 production MiniMax H3 / MiniMax Remover video inpainting workflows** for ComfyUI:

- **`THSUniversalMaskEditor`** (*DAI Video Mask Editor*): Multi-layer video masking with **SAM3** object tracking (up to 8 independent objects per clip), CPU **Optical Flow**, **Manual Keyframes**, **Static Mask**, **Bezier Pen**, brush/eraser/rectangle overrides, and native auto-crop to clean multiples.
- **`THSUniversalMaskRestoreCrop`** (*DAI Video Mask Restore Crop*): Puts edited crops back onto full-resolution video with **`harmonic_seam`** color matching, **`multiband`** Laplacian pyramid blending, **`detail_match`**, **`grain_match`**, and foreground **`holdout_mask`** — guaranteeing **`0.0 px` outside-mask modification**.
- **`THSUniversalAnchorAlignComposite`** (*DAI Video Anchor Align & Lock*): Aligns unaligned edited anchor images (e.g. `3:4` portraits/frames) to the target clip frame via **`auto_sift_affine`** / **`auto_sift_similarity`** (safe `resize_only` fallback) and locks surrounding background pixels.
- **Bundled H3 & Frame Padding Helpers**: `THSFramePadToMultiple`, `THSFrameRemovePadding`, `THSFrameExactTrim`, `THSH3PadSourceLatentInputs`.

---

## Showreel & Live ComfyUI Walkthrough

- **In-repo preview (`1280×720 @ 30 fps`, `6.9 MB`)**: [`docs/videos/universal_inpaint_showreel_720p30.mp4`](docs/videos/universal_inpaint_showreel_720p30.mp4)
- **Full 1080p60 master (GitHub Release `v0.3.0`, `46.1 MB`, `-15.2 LUFS`)**: [Universal_Inpaint_H3_Showreel_1080p60.mp4](https://github.com/jimmorisedu-boop/ComfyUI-Universal-Inpaint/releases/download/v0.3.0/Universal_Inpaint_H3_Showreel_1080p60.mp4)

![8 showcase video inpainting examples across 5 workflows](docs/images/showreel-examples-sheet.png)

![ComfyUI H3_Universal_Inpaint_Quality 3-step UI walkthrough](docs/images/showreel-workflow-sheet.png)

---

## 5 Ready-to-Run Video Inpainting Workflows

Drop any workflow from [`workflows/`](workflows/) directly onto the ComfyUI canvas (`REPLACE_WITH_INPUT_VIDEO.mp4` and `REPLACE_WITH_REFERENCE_IMAGE.png` placeholders are ready to swap):

| Workflow | Mode | Best For |
| --- | --- | --- |
| [`MiniMax_Clean_Plate_Quality.json`](workflows/MiniMax_Clean_Plate_Quality.json) | **Clean-plate object removal** | Removing objects, props, logos, or people cleanly; fastest and lightest VRAM footprint. |
| [`H3_Text_Inpaint_Quality.json`](workflows/H3_Text_Inpaint_Quality.json) | **Text-guided local edit** | Changing textures, surface relief, dials, or logos inside a mask from a text prompt alone. |
| [`H3_Universal_Inpaint_Quality.json`](workflows/H3_Universal_Inpaint_Quality.json) | **Photo-reference replacement** | Replacing a masked object with a reference photo (`LoadImage`) while keeping scene lighting, contact shadows, and motion. |
| [`H3_Anchored_Inpaint_Quality.json`](workflows/H3_Anchored_Inpaint_Quality.json) | **Auto-aligned first-frame anchor** | Driving the clip from an unaligned edited anchor image via SIFT alignment + locking background pixels. |
| [`H3_Two_Stage_Inpaint_Quality.json`](workflows/H3_Two_Stage_Inpaint_Quality.json) | **Two-stage silhouette change** | Stage 1 (`MinimaxVideoRemover`) clears the old object for a clean background; Stage 2 (MiniMax H3) inserts a differently shaped object from a reference photo. |
| [`Universal_Video_Mask_Editor.json`](workflows/Universal_Video_Mask_Editor.json) | **Standalone mask graph** | Minimal CPU/SAM3 graph outputting `MASK` and `IMAGE` without diffusion weights. |

---

## Quickstart in 3 Steps

![H3_Universal_Inpaint_Quality graph overview in ComfyUI](docs/images/workflow-h3-overview.png)

1. **Step 1 · Inputs**: Pick your clip in `LoadVideo` (replacing `REPLACE_WITH_INPUT_VIDEO.mp4`), and a reference or anchor image in `LoadImage` when the workflow uses one.
2. **Step 2 · SAM3 / Pen Mask (`DAI Video Mask Editor`)**: Click **«Загрузить кадры»** (Load frames), click object pixels (`+` keep / `−` exclude) or draw with brush/Bezier Pen, run **«Отследить видео»** (Track video), inspect the timeline, then click **«Запустить граф»**.
3. **Step 3 · Prompt & Queue**: Describe what should appear **inside** the mask (for Stage 2 / `H3_Universal`, avoid naming the removed object), connect a foreground occlusion mask to `holdout_mask` if hands/spoons cross in front, and queue. `THSUniversalMaskRestoreCrop` stitches the crop back with `harmonic_seam + multiband` and `0.0 px` outside-mask diff.

![Interactive SAM3 point mask inside DAI Video Mask Editor](docs/images/workflow-h3-mask-editor.png)

---

## Hardware, Weights & Companion Custom Nodes

### Local Hardware Requirements
- **H3 workflows**: NVIDIA GPU with **`>= 16 GB VRAM`** and **`>= 64 GB` system RAM** recommended (validated end-to-end on RTX 4080 16 GB; peak VRAM measured at `15.2–15.8 GiB`). Clear VRAM between batches (`POST /free` / **Unload Models**).
- **Clean Plate (`MiniMax_Clean_Plate_Quality`)**: significantly lower memory footprint; does not load Qwen3-VL 32B or MiniMax H3.
- **Mask Editor (`Optical Flow`, `Keyframes`, `Static`, `Pen`)**: pure CPU.

### Model Paths (`ComfyUI/models/`)
- `models/diffusion_models/Minimax/minimax_h3_ref2va_pruned_int8_convrot.safetensors`
- `models/text_encoders/Minimax/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors` (`CLIPLoader`, type `minimax`)
- `models/vae/Minimax/minimax_h3_video_vae_fp16.safetensors`
- `models/vae/Minimax/minimax_h3_audio_vae_fp32.safetensors`
- `ComfyUI-MiniMax-Remover` weights (loaded automatically by `MinimaxModelLoader`)
- Optional `facebook/sam3` gated weights at `models/sam3/sam3.safetensors`

### Companion Custom Nodes
- [`ComfyUI-SAM3`](https://github.com/PozzettiAndrea/ComfyUI-SAM3) *(optional GPU SAM3 adapter)*
- [`comfyui-minimax-h3-audio-T8`](https://github.com/T8mars/comfyui-minimax-h3-audio-T8)
- [`MaskVidExperiments`](https://github.com/drozbay/MaskVidExperiments)
- [`ComfyUI-MiniMax-Remover`](https://github.com/1038lab/ComfyUI-MiniMax-Remover)
- [`ComfyUI-KJNodes`](https://github.com/kijai/ComfyUI-KJNodes)
- [`ComfyUI-VideoHelperSuite`](https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite)
- [`ComfyUI-Custom-Scripts`](https://github.com/pythongosssss/ComfyUI-Custom-Scripts)
- [`Comfyui-Simple-Json-Node`](https://github.com/Q-Bug4/Comfyui-Simple-Json-Node)

---

## Install & Development Checks

```powershell
cd custom_nodes
git clone https://github.com/jimmorisedu-boop/ComfyUI-Universal-Inpaint.git
cd ComfyUI-Universal-Inpaint
python scripts/setup.py install --profile editor --comfy-root "<COMFYUI_ROOT>" --apply
```

For optional SAM3 tracking (`facebook/sam3`), see [docs/INSTALL.md](docs/INSTALL.md).

```powershell
python -m pytest -q
node --test tests/*.test.mjs
npx -y modern-web-guidance@latest legacy-scan web
```

- Maintainer: **jimmorisedu-boop**
- Repository: [jimmorisedu-boop/ComfyUI-Universal-Inpaint](https://github.com/jimmorisedu-boop/ComfyUI-Universal-Inpaint)
- License: **GPL-3.0-only** (`LICENSE`)
