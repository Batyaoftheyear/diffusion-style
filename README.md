# Диффузионные методы переноса стиля

Учебный проект: сравнение стилевой LoRA и IP-Adapter при сохранении композиции через ControlNet Canny. На первом этапе выполнен baseline **Stable Diffusion 1.5 + ControlNet + IP-Adapter**. Обучение LoRA и сравнение параметров запланированы на второй этап.

[Отчёт PDF](docs/stage1_report.pdf) · [Текст отчёта и анализ](docs/stage1_report.md) · [Colab](https://colab.research.google.com/github/Batyaoftheyear/diffusion-style/blob/main/colab_stage1.ipynb)

## Этап 2: обучение LoRA

[Открыть Colab для второго этапа](https://colab.research.google.com/github/Batyaoftheyear/diffusion-style/blob/main/colab_stage2.ipynb). Требуется T4 GPU и Drive с подготовленными данными первого этапа. Порядок запуска: окружение → тесты → фиксация выборок → короткая проверка → обучение → эксперименты → метрики и галереи.

В `configs/stage2.yaml` раздельно заданы `data_seed`, `train_seed` и `generation_seeds`. Исходные 24 тестовые фотографии закреплены по контрольным суммам. Для настройки добавляются 6 других фотографий COCO. Из 70 картин выделены 64 для обучения и 6 для проверки loss; 5 референсов остаются отложенными.

Обучение: batch size 1, FP16, gradient checkpointing, 600 шагов оптимизатора на ранг, learning rate 1e-4. Начальные латенты VAE и текстовые признаки вычисляются заранее; затем обучается только LoRA в attention-проекциях UNet.

В Colab рабочая папка — `/content/diffusion-style-work/`, кэш скачанных моделей — `/content/diffusion-style-cache/`. Закреплённые данные первого этапа копируются с Drive. Локальная запись отделена от синхронизации: недоступность Drive не уничтожает локальные чекпойнты. Перед командами проверяются свободное место (не менее 2 ГиБ) и запись/чтение временного файла.

Через каждые 200 шагов, после завершения ранга, через 25 новых генераций и после команд эксперимента создаётся ZIP с данными, последними чекпойнтами, готовыми LoRA, признаками, loss, параметрами, кодом и полученными результатами. Архив проверяется по SHA-256 каждого файла. Локальные копии находятся в `/content/diffusion-style-backups/`; последняя также копируется в `MyDrive/diffusion_style_transfer/stage2_backups/latest.zip`. Базовые модели Hugging Face в ZIP не включаются.

После каждого обученного ранга ноутбук запрашивает скачивание ZIP в браузере. Разрешите скачивания с Colab и проверьте сохранённые файлы на компьютере. При потере среды последняя копия с Drive восстанавливается автоматически; для своего ZIP задайте `RESTORE_ARCHIVE` в первой ячейке. Сохранённые готовые LoRA используются без обучения; для продолжения незавершённого запуска нужна совместимая среда. [Архивы и восстановление](docs/backups.md).

```bash
python -m pip install -r requirements-stage2.txt
python scripts/train_lora.py --prepare-only
python scripts/train_lora.py --smoke
python scripts/train_lora.py --ranks 8 4 16
python scripts/stage2.py run --phase validation --smoke
python scripts/stage2.py run --phase validation
python scripts/stage2.py evaluate --phase validation
python scripts/stage2.py artifacts --phase validation
python scripts/stage2.py run --phase test
python scripts/stage2.py evaluate --phase test
python scripts/stage2.py artifacts --phase test
```

GPU-запуски второго этапа пока не подтверждены. На CPU проверены независимость seed, отсутствие пересечений, градиенты только LoRA, сохранение и загрузка адаптера, а также расписания обеих ветвей в небольшом ControlNet-пайплайне. [Протокол экспериментов](docs/stage2_protocol.md).

Проверочная серия содержит 126 генераций, итоговая — 312. Веса и сравнение нескольких референсов исследуются на проверочных фото; основные методы оцениваются на 24 тестовых фото с тремя seed, расписания — с seed 42. Коэффициенты по шагам сохраняются после проверки фактических значений в слоях. Результаты с постфильтром отмечаются отдельно. Сводки усредняют seed внутри фотографии, затем фотографии. Парные сравнения используют общие успешные пары.

Таблицы, графики и автономные галереи находятся в `stage2/delivery/<study_id>/<phase>/`. Для просмотра HTML распакуйте ZIP и откройте `payload/stage2/delivery/<study_id>/<phase>/gallery.html` в браузере. Команды демо: `python scripts/stage2.py demo --method lora` и `python scripts/stage2.py demo --method ip`. [Подготовка к защите](docs/demo.md).

## Результаты этапа 1

Прогон `c66b0a9fe8ce4d583cfd` выполнен на Tesla T4. Подготовлены 75 картин импрессионизма (70 для будущей LoRA и 5 референсов) и 24 фотографии COCO validation 2017. Для всех генераций использован один фиксированный референс `wikiart_00000798`.

Получено **23 изображения**, один случай (`coco_000000423971`) пропущен после срабатывания safety checker. Средние и выборочные стандартные отклонения ниже рассчитаны по 23 успешным результатам при seed 42.

| Показатель | Среднее ± SD |
|---|---|
| Edge precision | 0.755 ± 0.218 |
| Edge recall | 0.846 ± 0.085 |
| Edge F1 | 0.772 ± 0.149 |
| DINOv2 cosine | 0.482 ± 0.224 |
| Время генерации, с | 13.486 ± 7.698 |
| Пик allocated, МиБ | 3186.285 ± 2.420 |

Контуры помогают сохранить основные силуэты и расположение объектов, но лица, одежда и предметные детали могут меняться. На первых шести сценах заметны перенос палитры и живописной фактуры, а также изменение фона и содержимого отдельных сцен. Подробный разбор — в разделе 4.1 отчёта. Edge F1 и DINO оценивают разные свойства; эти показатели нельзя напрямую сопоставлять между собой или считать оценкой качества стиля.

![Первые два примера: исходник, Canny, референс, результат](docs/figures/examples.png)

[Первые шесть сцен](docs/figures/comparisons.png) · [Метрики по фотографиям](docs/baseline/metrics.csv) · [Сводка и протокол](docs/baseline/summary.json) · [Параметры прогона](docs/baseline/run.json)

## Пайплайн и настройки

Исходное фото → Canny → ControlNet; художественный референс → CLIP vision → IP-Adapter; описание фото → CLIP text. Условия поступают в SD 1.5 / UNet, который преобразует сохранённый начальный шум; VAE декодирует результат. Исходная фотография не используется как img2img-латент.

| Параметр | Значение |
|---|---|
| Разрешение | 512 × 512 |
| Scheduler / шаги / eta | DDIM / 30 / 0 |
| CFG | 7.5 |
| ControlNet / IP-Adapter | 1.0 / 0.6 |
| Canny | 100 / 200 |
| Seed | 42 |
| Точность / память | FP16 / CPU offload |

Версии моделей и наборов данных закреплены в [configs/baseline.yaml](configs/baseline.yaml). Эта конфигурация служит отправной точкой для сравнения параметров.

## Запуск в Colab

1. Открыть [colab_stage1.ipynb](https://colab.research.google.com/github/Batyaoftheyear/diffusion-style/blob/main/colab_stage1.ipynb) и выбрать T4 GPU.
2. Подключить Google Drive, получить код и установить зависимости в отдельное окружение.
3. Выполнить тесты, подготовить данные и просмотреть примеры.
4. Запустить проверку на двух фото, затем основной baseline и расчёт метрик.

Целевая среда: Linux / Colab, Python 3.11–3.13, PyTorch 2.8.0 + CUDA 12.6. Версии закреплены в `requirements.txt`. Ноутбук создаёт отдельное окружение через virtualenv; контрольная сумма установочного архива проверяется по SHA-256. Скрипты выполняются отдельными процессами; перед расчётом DINO генерационные модели освобождают память.

Данные, веса и результаты сохраняются в `MyDrive/diffusion_style_transfer/`. После сброса Colab необходимо восстановить окружение и подключить тот же Drive. Подготовленные данные и результаты переиспользуются после проверки целостности. При изменении конфигурации, входов, генерационного кода или окружения создаётся отдельный прогон.

## Команды

Из корня проекта в подготовленном окружении:

```bash
python -m unittest discover -s tests -v
python scripts/prepare_data.py --config configs/baseline.yaml
python scripts/prepare_data.py --config configs/baseline.yaml --check-only
python scripts/run_baseline.py --config configs/baseline.yaml --limit 2
python scripts/run_baseline.py --config configs/baseline.yaml
python scripts/evaluate.py --config configs/baseline.yaml
```

Если все остальные результаты сохранены, срабатывание постфильтра можно отметить как пропуск:

```bash
python scripts/finalize_run.py --skip-photo coco_000000423971 --reason safety_checker
python scripts/evaluate.py
```

Команда проверяет изображения и начальный шум, затем сохраняет причину пропуска в том же `run_id`. `completed_images`, `skipped_images` и `processed_complete` учитываются отдельно. Заблокированные постфильтром изображения исключаются из метрик. При дальнейшем сравнении нужны общие пары фото/seed и отдельный учёт доли неуспехов.

Для проверки пайплайна на GPU: `RUN_GPU_SMOKE=1 python -m unittest discover -s tests -p test_gpu_smoke.py -v` в Linux. По умолчанию этот тест пропускается.

## Данные, метрики и воспроизводимость

WikiArt: [huggan/wikiart](https://huggingface.co/datasets/huggan/wikiart), импрессионизм, детерминированный отбор по seed и ID, удаление точных и близких дубликатов до разбиения. Пять референсов не пересекаются с будущей обучающей выборкой. COCO: [validation 2017](https://huggingface.co/datasets/phiyodr/coco2017), по четыре фото в шести тематических группах, определённых по аннотациям. Промпт — исходная аннотация с минимальным ID. Загружаются только выбранные изображения.

Преобразования: EXIF → RGB → центральная обрезка и масштабирование с сохранением пропорций → 512 × 512; для фотографий дополнительно Canny. Сохраняются исходники, текстовые описания, ID, URL, разбиения, контрольные суммы и начальный шум в FP32. Центральная обрезка может удалить важные объекты.

Композиция оценивается через Canny precision/recall/F1 с допуском 2 пикселя; содержание — cosine similarity нормированных CLS-признаков DINOv2. Стиль оценивается визуально по палитре, мазкам и фактуре. Среднее и SD при одном seed отражают различия между фотографиями, а не устойчивость к шуму.

Основные артефакты в Drive:

```text
data/<data_id>/                 # исходники, prepared, Canny, manifests, captions
results/<run_id>/
  images/ latents/ metadata/
  run.json parameters.json
  results.csv results.jsonl
  coverage.csv skipped.csv
  figures/comparisons.png
  evaluation/<evaluation_id>/
  metrics.csv summary.json
results/current_run.json
.cache/huggingface/
```

В репозитории находятся код, отчёт, сравнительные иллюстрации и небольшие таблицы завершённого baseline. Полные датасеты, веса и кэши в Git не включаются.

## Структура проекта

| Путь | Содержание |
|---|---|
| `src/data.py`, `src/preprocessing.py` | Загрузка, отбор и преобразования данных |
| `src/pipeline.py`, `src/inference.py` | Модели, начальный шум, генерация и продолжение прогона |
| `src/run_status.py` | Учёт пропущенных результатов |
| `src/metrics.py`, `src/visualization.py` | Метрики и сравнительные таблицы |
| `src/config.py`, `src/io.py`, `src/bootstrap.py` | Конфигурация, сохранение файлов и окружение |
| `scripts/` | Независимые команды подготовки, генерации и оценки |
| `tests/` | Проверки данных, метрик, начального шума и продолжения прогона |
| `docs/` | Отчёт, теория, методология, результаты и план этапа 2 |

## Источники и дальнейшая работа

SD 1.5 и ControlNet имеют условия OpenRAIL; IP-Adapter и выбранная конверсия DINOv2 — Apache-2.0 по карточкам моделей. Карточка WikiArt ограничивает использование некоммерческими исследованиями; права на отдельные изображения сохраняются у правообладателей. У COCO сохраняются индивидуальные `license_id` и ссылки. Подробности и первичные источники — в [методологии](docs/methodology.md) и [теории](docs/theory.md).

На втором этапе планируется обучить LoRA с рангами 4, 8 и 16, исследовать статические веса и расписания коэффициентов, затем выполнить парное сравнение на нескольких seed. [План экспериментов](docs/stage2_plan.md).
