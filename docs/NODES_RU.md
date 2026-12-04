# Справочник нод `ComfyUI-Universal-Inpaint` (`v0.3.0`)

[На главную](../README.md) · [Подробный разбор 5 воркфлоу](WORKFLOWS_RU.md) · [Гайд по редактору масок](USER_GUIDE_RU.md)

Все ноды находятся в категории **`DAI/Universal Mask Editor`** и находят друг друга по поисковому алиасу **`dai`**. Готовые графы лежат в [`workflows/`](../workflows/).

---

## 1. `THSUniversalMaskEditor` (*DAI Video Mask Editor*)

Интерактивный покадровый редактор видеомасок и авто-кропа. Подробности по инструментам рисования и слоям см. в [USER_GUIDE_RU.md](USER_GUIDE_RU.md).

### Входы

| Вход | Тип | Описание |
| --- | --- | --- |
| `images` | `IMAGE` | Последовательность кадров из `GetVideoComponents` или загрузчика изображений. |
| `mask_data` | `STRING` | Сериализованный JSON со слоями масок, ключевыми кадрами, кривыми Безье, настройками авто-кропа и SAM3-подсказками. |
| `tracking_mode` | `COMBO` | Режим: `sam3`, `optical_flow`, `keyframes`, `static`. |
| `grow` | `INT` | Расширение границы маски в пикселях (`0–256`, по умолч. `8`). |
| `feather` | `INT` | Смягчение края маски в пикселях (`0–256`, по умолч. `4`). |
| `start_frame` | `INT` | Начальный кадр диапазона (`0–4096`). |
| `end_frame` | `INT` | Конечный кадр диапазона (`-1` — до конца клипа). |
| `fps` *(опц.)* | `FLOAT` | Частота кадров для расчёта таймкода и скорости воспроизведения (`24.0`). |
| `preview_output` *(опц.)* | `BOOLEAN` | Формировать ли цветной выход `preview` (сам редактор работает и без него). |

### Выходы

| Выход | Тип | Описание |
| --- | --- | --- |
| `edit_mask` | `MASK` | Итоговая полноразмерная маска клипа (`T×H×W`). До готовности непустой маски защищена через `ExecutionBlocker`. |
| `preview` | `IMAGE` | Исходник с зелёным наложением маски (или `ExecutionBlocker` при `preview_output=false`). |
| `cropped_images` | `IMAGE` | Вырезанная область вокруг маски (с учётом настроенного в редакторе `margin` и `multiple`). |
| `cropped_mask` | `MASK` | Маска внутри того же окна авто-кропа. |
| `crop_info` | `STRING` | JSON-паспорт окна кропа для точного возврата нодой `THSUniversalMaskRestoreCrop`. |
| `original_images` | `IMAGE` | Неизменённый исходный тензор для безопасной передачи в `THSUniversalMaskRestoreCrop`. |

---

## 2. `THSUniversalMaskRestoreCrop` (*DAI Video Mask Restore Crop*)

Бесшовная вклейка сгенерированного/обработанного кропа обратно в оригинальный видеопоток с выравниванием тона и нулевой утечкой за пределы маски.

### Входы

| Вход | Тип | Описание |
| --- | --- | --- |
| `original_images` | `IMAGE` | Полные исходные кадры с выхода `original_images`. |
| `cropped_images` | `IMAGE` | Обработанный нейросетью (или ремувером) кроп. |
| `crop_info` | `STRING` | Паспорт окна с выхода `crop_info`. |
| `mask` *(опц.)* | `MASK` | Рабочая маска (полная или в координатах кропа). Всё, где маска = `0`, копируется из `original_images` без изменений (`0.0 px` diff). |
| `edge_feather` *(опц.)* | `INT` | Дополнительное сглаживание границы при вклейке (`0–256`, по умолч. `0`). |
| `resize_method` *(опц.)* | `COMBO` | Интерполяция масштабирования кропа обратно: `lanczos`, `bicubic`, `bilinear`, `area`, `nearest`. |
| `invert_mask` *(опц.)* | `BOOLEAN` | Инвертировать ли переданную маску. |
| `color_match` *(опц.)* | `COMBO` | Подгонка цвета по кромке маски: `harmonic_seam` *(рек.)*, `lab_ring`, `mean_std`, `none`. |
| `blend_mode` *(опц.)* | `COMBO` | Режим смешивания: `multiband` *(лапласовская пирамида, рек.)* или `alpha`. |
| `detail_match` *(опц.)* | `FLOAT` | Перенос микро-резкости исходника в восстановленную зону (`0.0–1.5`). |
| `grain_match` *(опц.)* | `FLOAT` | Подгонка шума/зерна видео матрицы (`0.0–1.5`). |
| `holdout_mask` *(опц.)* | `MASK` | Маска объектов переднего плана (руки, пальцы, рамки), которые **жёстко блокируются** от изменений (`0.0 px` diff). |

### Выходы

| Выход | Тип | Описание |
| --- | --- | --- |
| `image` | `IMAGE` | Итоговые кадры в исходном разрешении клипа. |
| `mask` | `MASK` | Фактически применённая итоговая маска в размерах исходного клипа (уже с учётом `holdout_mask`). |

---

## 3. `THSUniversalAnchorAlignComposite` (*DAI Video Anchor Align & Lock*)

Автоматическое выравнивание невыровненного якорного кадра (например, `3:4` редактированного изображения из сторонней модели) под конкретный кадр рабочего кропа с жёсткой фиксацией пикселей за пределами маски.

### Входы

| Вход | Тип | Описание |
| --- | --- | --- |
| `base_crop_images` | `IMAGE` | Рабочий кроп исходного видео. |
| `anchor_image` | `IMAGE` | Якорная картинка (произвольного соотношения сторон, в т.ч. `3:4`). |
| `crop_mask` | `MASK` | Маска области замены внутри `base_crop_images`. |
| `frame_index` *(опц.)* | `INT` | Индекс целевого кадра (`0` — первый, `-1` — последний). |
| `align_mode` *(опц.)* | `COMBO` | `auto_sift_affine` *(рек.)*, `auto_sift_similarity`, `resize_only`. При нехватке SIFT-точек автоматически откатывается в `resize_only`. |
| `color_match` *(опц.)* | `COMBO` | `harmonic_seam`, `lab_ring`, `none`. |
| `blend_mode` *(опц.)* | `COMBO` | `multiband`, `alpha`. |
| `detail_match` *(опц.)* | `FLOAT` | Перенос ВЧ-детализации (`0.0–1.5`, по умолч. `0.45`). |
| `grain_match` *(опц.)* | `FLOAT` | Перенос зерна (`0.0–1.5`, по умолч. `0.80`). |

### Выходы

| Выход | Тип | Описание |
| --- | --- | --- |
| `aligned_anchor` | `IMAGE` | Выровненный и вклеенный кадр размером с один кадр `base_crop_images` (`outside_max_diff = 0.0`). |
| `resolved_frame_idx` | `INT` | Фактический индекс кадра после разрешения отрицательных значений (`-1 → T-1`). |
| `align_report` | `STRING` | JSON-отчёт: выбранный метод (`sift_affine` / `resize_only_fallback`), число `inliers`, смещение и `outside_max_diff`. |

---

## 4. Вспомогательные ноды геометрии и сетки MiniMax H3

| Нода (ID и Display Name) | Назначение | Входы → Выходы |
| --- | --- | --- |
| `THSFramePadToMultiple` (*DAI Video Frame Pad to Multiple*) | Дополняет кадры только снизу и справа методом `replicate` до кратности `multiple` (`32`), не сдвигая координаты левого верхнего угла кропа. | `images`, `multiple=32` → `padded_images`, `pad_info` |
| `THSFrameRemovePadding` (*DAI Video Frame Remove Padding*) | Точно обрезает справа/снизу добавленные пиксели по `pad_info`. | `images`, `pad_info` → `images` |
| `THSFrameExactTrim` (*DAI Video Frame Exact Trim*) | Отрезает хвостовые кадры после H3 обратно до точного `original_count`. | `images`, `original_count` → `images` |
| `THSH3PadSourceLatentInputs` (*DAI H3 Pad Source Latent Inputs*) | Выравнивает число кадров видео, маски и аудио вверх до ближайшего валидного числа для MiniMax H3 (`k × modulo + remainder`, по умолч. `17/5`), дописывая повтор последнего кадра и тишину до точной длительности `padded_count / model_fps`. | `images`, `mask`, `model_fps=24.0`, `modulo=17`, `remainder=5`, `silence_sample_rate=48000`, opt `audio` → `padded_images`, `padded_mask`, `padded_audio`, `original_count`, `added_frames`, `padded_count` |
