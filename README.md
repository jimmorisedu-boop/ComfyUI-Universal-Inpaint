# ComfyUI Universal Inpaint & Video Mask Editor

[English](README_EN.md) · [Подробный разбор 5 воркфлоу](docs/WORKFLOWS_RU.md) · [Справочник всех нод](docs/NODES_RU.md) · [Гайд по редактору масок](docs/USER_GUIDE_RU.md) · [Установка и SAM3](docs/INSTALL_RU.md)

Пакет нод и готовых графов для точного локального инпейнта видео в ComfyUI: интерактивный редактор масок **`THSUniversalMaskEditor`** (**SAM3** до 8 объектов, **Optical Flow**, **Перо Безье**, многослойность и авто-кроп), бесшовный композитор **`THSUniversalMaskRestoreCrop`** (`harmonic_seam` + `multiband` с нулевой утечкой **`0.0 px`** за пределами маски), авто-выравниватель якорей **`THSUniversalAnchorAlignComposite`** (SIFT affine/similarity) и **5 продакшен-воркфлоу** под **MiniMax H3** и **MiniMax Remover**.

## Содержание

- [Видео-демо и разбор воркфлоу](#видео-демо-и-разбор-воркфлоу)
- [5 готовых воркфлоу для инпейнта видео](#5-готовых-воркфлоу-для-инпейнта-видео)
- [Как пользоваться за 3 шага](#как-пользоваться-за-3-шага)
- [Что нового в v0.3.0](#что-нового-в-v030)
- [Модели, сторонние ноды и требования к железу](#модели-сторонние-ноды-и-требования-к-железу)
- [Редактор маски видео (SAM3, Optical Flow, Перо Безье)](#редактор-маски-видео-sam3-optical-flow-перо-безье)
- [Горячие клавиши и управление](#горячие-клавиши-и-управление)
- [Установка](#установка)
- [Локальные проверки](#локальные-проверки)

---

## Видео-демо и разбор воркфлоу

- **Компактный превью-ролик в репозитории (`1280×720 @ 30 fps`, `6.9 MB`)**: [`docs/videos/universal_inpaint_showreel_720p30.mp4`](docs/videos/universal_inpaint_showreel_720p30.mp4)
- **Полный мастер-ролик в Release `v0.3.0` (`1920×1080 @ 60 fps`, `46.1 MB`, `-15.2 LUFS`)**: [Universal_Inpaint_H3_Showreel_1080p60.mp4](https://github.com/jimmorisedu-boop/ComfyUI-Universal-Inpaint/releases/download/v0.3.0/Universal_Inpaint_H3_Showreel_1080p60.mp4)

На видео показаны **8 отобранных примеров** во всех 5 продакшен-сценариях (каждый: стоп-кадр с выделенной областью + референс/якорь/увеличение 200% → реальное видео «До → После») и **пошаговая инструкция прямо внутри интерфейса ComfyUI**:

![8 примеров инпейнта по 5 воркфлоу — стоп-кадры и результаты](docs/images/showreel-examples-sheet.png)

![Разбор интерфейса ComfyUI H3_Universal_Inpaint_Quality за 3 шага](docs/images/showreel-workflow-sheet.png)

<details>
<summary>Таблица объективных метрик по 8 примерам из шоурила (все прогоны — RTX 4080 16 GB)</summary>

| Кейс | Воркфлоу | Задача | `out_diff` (вне маски) | `border_lab_jump` |
| --- | --- | --- | ---: | ---: |
| `w1_clean_a` | `MiniMax_Clean_Plate_Quality` | Удаление половины авокадо перед ананасом и виноградом | `0.0 px` | `2.108` |
| `w1_clean_b` | `MiniMax_Clean_Plate_Quality` | Удаление белой вазы со столешницы без сдвига плитки | `0.0 px` | `0.921` |
| `w2_text_a` | `H3_Text_Inpaint_Quality` | Золотой рельеф кинцуги и оливковая ветвь на кружке текстом | `0.0 px` | `0.207` |
| `w3_photo_a` | `H3_Universal_Inpaint_Quality` | Замена белой чашки на кобальтовую по фото-референсу | `0.0 px` | `0.763` |
| `w3_photo_b` | `H3_Universal_Inpaint_Quality` | Апельсиновый фреш → янтарный чай со льдом под струёй сверху | `0.0 px` | `0.986` |
| `w4_anchor_a` | `H3_Anchored_Inpaint_Quality` | Перенос вышивки с сырого `3:4` якоря (SIFT `46 inliers`) на футболку | `0.0 px` | `0.374` |
| `w4_anchor_b` | `H3_Anchored_Inpaint_Quality` | Деревянная цикля → кованая латунная у гончара (`3:4` якорь) | `0.0 px` | `0.787` |
| `w5_twostage_a` | `H3_Two_Stage_Inpaint_Quality` | Удаление чашки + вставка глянцевого красного чайника за 2 этапа | `0.0 px` | `0.149` |

</details>

---

## 5 готовых воркфлоу для инпейнта видео

Все графы лежат в [`workflows/`](workflows/) и открываются перетаскиванием JSON прямо в ComfyUI. По умолчанию в них подставлены переносимые плейсхолдеры (`REPLACE_WITH_INPUT_VIDEO.mp4`, `REPLACE_WITH_REFERENCE_IMAGE.png`):

| Файл воркфлоу | Назначение | Когда выбирать |
| --- | --- | --- |
| [`MiniMax_Clean_Plate_Quality.json`](workflows/MiniMax_Clean_Plate_Quality.json) | **Удаление объекта** | Убрать предмет, человека, логотип или логоплашку на чистом/восстанавливаемом фоне (самый быстрый и лёгкий по памяти, работает без H3 32B). |
| [`H3_Text_Inpaint_Quality.json`](workflows/H3_Text_Inpaint_Quality.json) | **Правка по тексту** | Перерисовать фактуру, узор, материал, циферблат или надпись внутри маски одним текстовым промптом. |
| [`H3_Universal_Inpaint_Quality.json`](workflows/H3_Universal_Inpaint_Quality.json) | **Замена по фото-референсу** | Вставить конкретный объект со студийного/чистого фото (`LoadImage`) с сохранением освещения, тени и движения камеры. |
| [`H3_Anchored_Inpaint_Quality.json`](workflows/H3_Anchored_Inpaint_Quality.json) | **Замена с `3:4` якорем 1-го кадра** | Вы отредактировали первый кадр (например, `3:4` картинкой из генератора без выравнивания под клип) — нода `THSUniversalAnchorAlignComposite` сама подгонит якорь по SIFT и заблокирует фон, а H3 распространит правку на всё видео. |
| [`H3_Two_Stage_Inpaint_Quality.json`](workflows/H3_Two_Stage_Inpaint_Quality.json) | **Двухэтапная замена геометрии** | Когда у нового объекта из фото-референса **совсем другая форма** (шире/выше/силуэт другого типа): Stage 1 сначала вычищает старый объект (`MinimaxVideoRemover`), Stage 2 вставляет новый по чистому фону через H3. |
| [`Universal_Video_Mask_Editor.json`](workflows/Universal_Video_Mask_Editor.json) | **Только редактор масок** | Минимальный граф без нейросетей генерации — если нужен только экспорт `MASK` и `IMAGE` в собственный пайплайн. |

Подробные советы по `grow`, `feather`, `denoise` (`0.92` vs `0.98`), `holdout_mask` (защита рук на переднем плане) и профилактике OOM — в [`docs/WORKFLOWS_RU.md`](docs/WORKFLOWS_RU.md).

---

## Как пользоваться за 3 шага

![Общая архитектура графа H3_Universal_Inpaint_Quality в ComfyUI](docs/images/workflow-h3-overview.png)

1. **Шаг 1 · Вход**: укажите исходное видео в ноде `LoadVideo` (замените `REPLACE_WITH_INPUT_VIDEO.mp4`). Для воркфлоу с фото-референсом или якорем загрузите картинку в `LoadImage` (`REPLACE_WITH_REFERENCE_IMAGE.png`). Остальные узлы уже настроены.
2. **Шаг 2 · Маска SAM3 в `DAI Video Mask Editor`**: выберите удобный опорный кадр и нажмите **«Загрузить кадры»**. Поставьте зелёные точки на объект (и красные точки на то, что нужно исключить — руки, тень или ручку), либо обведите прямоугольником / **Пером Безье**, и нажмите **«Отследить видео»**. После проверки таймлайна нажмите **«Запустить граф»**. Авто-кроп до кратности сетки H3 (`longest 896`, padding mod `17/5` и пространственный кратный `32`) собирается автоматически.

![Выделение чашки точками SAM3 внутри DAI Video Mask Editor](docs/images/workflow-h3-mask-editor.png)

3. **Шаг 3 · Промпт и очередь (`Queue`)**: опишите текстом **новый** результат внутри маски (в Stage 2 и `H3_Universal` не упоминайте удалённый объект), при наличии перекрывающих рук/элементов на переднем плане подключите их маску в `holdout_mask`, и запустите генерацию. Узел `THSUniversalMaskRestoreCrop` вернёт сгенерированный кроп обратно в оригинальное разрешение с **`harmonic_seam + multiband`** и **`0.0 px`** изменений за пределами маски.

---

## Что нового в v0.3.0

- **`THSUniversalMaskRestoreCrop` (невидимый композитинг)**:
  - Новый режим выравнивания цвета **`harmonic_seam`** (решение уравнения Лапласа/гармоническая коррекция освещения по кольцу края маски) и многополосное смешивание Лапласа **`multiband`**, дополненные **`detail_match`** (перенос ВЧ-резкости) и **`grain_match`** (подгонка плёночного/сенсорного шума).
  - Вход **`holdout_mask`** для принудительной блокировки элементов переднего плана (руки, пальцы, ложки, струи жидкости) с гарантией **`0.0 px`** изменений как вне рабочей маски, так и внутри `holdout_mask`.
- **`THSUniversalAnchorAlignComposite` (*DAI Video Anchor Align & Lock*)**:
  - Принимает сырой невыровненный якорный кадр (например, `3:4` после внешнего фоторедактора), автоматически сопоставляет его по фону через **`auto_sift_affine`** / **`auto_sift_similarity`** (с безопасным откатом к **`resize_only`** на макро-боке) и жёстко вклеивает с гармоническим краем и нулевой утечкой вне маски.
- **4 встроенные утилиты геометрии и сетки H3 (`inpaint_padding.py`)**:
  - `THSFramePadToMultiple`, `THSFrameRemovePadding`, `THSFrameExactTrim` и `THSH3PadSourceLatentInputs` (паддинг `modulo=17, remainder=5` с синхронным тихим аудио до exact frame count) теперь встроены прямо в `ComfyUI-Universal-Inpaint` — приватные репозитории больше не нужны.
- **5 продакшен-воркфлоу**, проверенные на живых HD-клипах, плюс обновлённые тесты CI без обязательной зависимости от `torch`.

---

## Модели, сторонние ноды и требования к железу

### Железо для локального запуска

- **H3-воркфлоу** (`H3_Text`, `H3_Universal`, `H3_Anchored`, `H3_Two_Stage`): локальная GPU **NVIDIA от 16 ГБ VRAM** и **от 64 ГБ ОЗУ** (проверено на **RTX 4080 16 GB** — пиковая VRAM в 14 живых прогонах составила **`15.2–15.8 GiB`** без OOM). Между сериями клипов рекомендуется очищать кэш (`POST /free` или кнопка **Unload Models** в ComfyUI).
- **`MiniMax_Clean_Plate_Quality.json`**: работает заметно быстрее и легче, подходит для простого удаления объектов без загрузки Qwen3-VL 32B + H3.
- **`Universal_Video_Mask_Editor.json`**: режимы `Optical Flow`, `Keyframes`, `Static` и **Перо Безье** работают полностью на CPU.

### Веса моделей (пути в `ComfyUI/models/`)

| Назначение | Путь / модель | Где используется |
| --- | --- | --- |
| MiniMax H3 (Video DiT `int8`) | `models/diffusion_models/Minimax/minimax_h3_ref2va_pruned_int8_convrot.safetensors` | Все 4 `H3_*` воркфлоу |
| Text Encoder (Qwen3-VL 32B) | `models/text_encoders/Minimax/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors` (`CLIPLoader`, тип `minimax`) | Все 4 `H3_*` воркфлоу |
| MiniMax H3 Video VAE | `models/vae/Minimax/minimax_h3_video_vae_fp16.safetensors` | Все 4 `H3_*` воркфлоу |
| MiniMax H3 Audio VAE | `models/vae/Minimax/minimax_h3_audio_vae_fp32.safetensors` | Все 4 `H3_*` воркфлоу |
| MiniMax Video Remover | Веса загружаются нодой `MinimaxModelLoader` (`ComfyUI-MiniMax-Remover`) | `MiniMax_Clean_Plate` и Stage 1 в `H3_Two_Stage` |
| SAM3 *(опционально)* | `models/sam3/sam3.safetensors` (`facebook/sam3`, gated на HF) | Автовыделение и трекинг объектов в `THSUniversalMaskEditor` |

### Сторонние пакеты нод ComfyUI

Сами ноды масок, кропа, SIFT-якоря, гармонической вклейки (`THSUniversalMaskEditor`, `THSUniversalMaskRestoreCrop`, `THSUniversalAnchorAlignComposite`) и паддинга (`THSFramePadToMultiple`, `THSFrameRemovePadding`, `THSFrameExactTrim`, `THSH3PadSourceLatentInputs`) уже входят в **этот репозиторий**. Для запуска 5 готовых графов установите публичные пакеты-партнёры:

| Пакет нод | Что даёт в графе | Репозиторий |
| --- | --- | --- |
| **ComfyUI-SAM3** *(опц.)* | Нативный бэкенд `facebook/sam3` для трекинга масок | https://github.com/PozzettiAndrea/ComfyUI-SAM3 |
| **comfyui-minimax-h3-audio-T8** | `MiniMaxH3SourceAVPrepareT8`, `MiniMaxH3AddGuide`, `MiniMaxH3SigmaShift`, `ThresholdMask`, `LTXVSeparateAVLatent` | https://github.com/T8mars/comfyui-minimax-h3-audio-T8 |
| **MaskVidExperiments** | `MVEx_MaskToLatentSpace`, `MVEx_DifferentialDiffusionSoft` | https://github.com/drozbay/MaskVidExperiments |
| **ComfyUI-MiniMax-Remover** | `MinimaxModelLoader`, `MinimaxVideoRemover` | https://github.com/1038lab/ComfyUI-MiniMax-Remover |
| **ComfyUI-KJNodes** | `ImageResizeKJv2`, `GetImageRangeFromBatch`, `GetImageSize` | https://github.com/kijai/ComfyUI-KJNodes |
| **ComfyUI-VideoHelperSuite** | `VHS_VideoCombine` | https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite |
| **ComfyUI-Custom-Scripts** | `MathExpression\|pysssss` (вычисление индекса кадра-референса) | https://github.com/pythongosssss/ComfyUI-Custom-Scripts |
| **Comfyui-Simple-Json-Node** | `JSONParserNode` (чтение параметров диапазона из JSON) | https://github.com/Q-Bug4/Comfyui-Simple-Json-Node |

---

## Редактор маски видео (SAM3, Optical Flow, Перо Безье)

![Интерфейс ноды Video Mask Editor в ComfyUI](docs/images/editor-overview.png)

- **Четыре независимых режима и многослойность (`+ SAM3`, `+ Flow`, `+ Ключи`, `+ Статика`)**: можно комбинировать до нескольких слоёв (например, объект SAM3 + вычитание руки кистью или вторым слоем).
- **До 8 независимых объектов SAM3** на одном клипе с двухэтапной проверкой (`Рассчитать кадр` → `Отследить видео` `вперёд`/`назад`/`оба`).
- **Векторное Перо Безье**: обычный клик для углов, клик + перетаскивание для гладких кубических ручек (даже за пределы холста), кольцо привязки на первой вершине, `Backspace`/`Delete` для отката узла, `Enter`/двойной клик для замыкания.
- **Сквозной полноэкранный `<dialog>`**, зум под курсором, 80 шагов `Ctrl+Z / Ctrl+Y`, всплывающие подсказки `popover="hint"` строго по наведению без сдвига вёрстки и `ExecutionBlocker` на выходах при подборе маски.

Подробности по каждому инструменту: [docs/USER_GUIDE_RU.md](docs/USER_GUIDE_RU.md) · [docs/NODES_RU.md](docs/NODES_RU.md).

## Горячие клавиши и управление

| Действие | Клавиша / жест |
| --- | --- |
| Воспроизведение / пауза | `Space` |
| Переход на ±1 / ±10 кадров | `←` / `→` (`Shift + ← / →`) |
| Первый / последний кадр | `Home` / `End` |
| Отмена / повтор правки | `Ctrl+Z` / `Ctrl+Shift+Z` / `Ctrl+Y` |
| Замкнуть / отменить контур **Пером** | `Enter` / двойной клик / клик по 1-й точке · `Backspace` (шаг) · `Esc` (сброс) |
| Масштаб под курсором | `Ctrl / Meta + колесо` в ноде · `колесо` в полном экране |
| Панорамирование кадра | Средняя кнопка мыши или `Alt / Shift + перетаскивание` |
| Закрыть тултип или модальное окно | `Esc` |

## Установка

Клонируйте репозиторий в `ComfyUI/custom_nodes/`:

```powershell
cd custom_nodes
git clone https://github.com/jimmorisedu-boop/ComfyUI-Universal-Inpaint.git
cd ComfyUI-Universal-Inpaint
```

Установите базовый CPU-профиль редактора (`editor`: `numpy`, `Pillow`, `opencv-python-headless`) в Python вашего ComfyUI — скрипт предварительно проверяет план `pip --dry-run` и не трогает ваши версии `torch` / CUDA:

```powershell
python scripts/setup.py install --profile editor --comfy-root "<COMFYUI_ROOT>" --apply
```

Для работы режима **Объект · SAM3** дополнительно подключите профиль `sam3` и скачайте веса по [подробной инструкции по установке](docs/INSTALL_RU.md) (модель `facebook/sam3` требует ручного принятия условий на Hugging Face).

## Локальные проверки

```powershell
python -m pytest -q
node --test tests/*.test.mjs
npx -y modern-web-guidance@latest legacy-scan web
```

См. также [CHANGELOG.md](CHANGELOG.md), [docs/WORKFLOWS_RU.md](docs/WORKFLOWS_RU.md), [docs/NODES_RU.md](docs/NODES_RU.md), [docs/USER_GUIDE_RU.md](docs/USER_GUIDE_RU.md), [docs/EDITOR_DESIGN.md](docs/EDITOR_DESIGN.md) и [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md).
