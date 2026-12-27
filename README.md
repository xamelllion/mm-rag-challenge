# MM-RAG Challenge · мультимодальный поиск страниц

По английскому вопросу и `doc_id` система возвращает пять самых релевантных страниц документа. Вариант 11 объединяет поиск по OCR, изображениям целых страниц и отдельным блокам. Ответ на вопрос не генерируется.

## Результаты

| Выборка | Вопросов | Recall@5 | nDCG@5 | MRR@5 | AllEvidence@5 |
|---|---:|---:|---:|---:|---:|
| Dev | 40 | **95,00%** | 84,88% | 82,67% | 92,50% |
| Test · попытка №29 | 100 | **93,50%** | 83,55% | 80,77% | 93,00% |

На test вариант 11 превысил официальный baseline (77,67% Recall@5) на **15,83 п. п.**, а полностраничный гибрид варианта 7 (90,00%) — на **3,50 п. п.** Отправленная выдача сохранена в [results/test.jsonl](results/test.jsonl). Разбивка по категориям, сравнение конфигураций и замеры на T4 приведены в [отчёте](REPORT.md).

## Архитектура

```mermaid
flowchart TD
    Q["Вопрос и doc_id"]
    Q --> T["BGE-M3 · полный OCR и смысловые фрагменты"]
    Q --> V["ColQwen2 · JPEG страниц и блоки image/table"]
    T --> A["Ранги Dense, Sparse и ColBERT"]
    V --> B["Лучший MaxSim страницы или блока"]
    A --> F["Взвешенный RRF"]
    B --> F
    F --> S["Приоритет диапазона или два кандидата ColQwen2"]
    S --> K["Пять страниц документа"]
```

1. **Текст.** BGE-M3 вычисляет Dense, Sparse и ColBERT для целого OCR страницы и смысловых фрагментов. Границы фрагментов определяются по близости соседних групп абзацев. Для каждого канала берётся лучший результат среди фрагментов страницы, затем усредняются вклады рангов фрагмента и целой страницы.
2. **Изображения.** ColQwen2 кодирует целую страницу и вырезанные по координатам изображения и таблицы. Визуальная оценка страницы — максимальный MaxSim среди целой страницы и её блоков.
3. **Объединение.** Взвешенный Reciprocal Rank Fusion использует веса `1, 1, 1, 2` в порядке Dense, Sparse, ColBERT, ColQwen2 и `k = 10`. Оцениваются все страницы заданного документа.
4. **Выбор страниц.** Для явных диапазонов вида `first N pages` страницы из диапазона идут первыми. В вопросах про графики внутри диапазона предпочтение получают страницы с блоками изображений. В остальных случаях в топ-5 входят два лучших визуальных кандидата, а остальные места и итоговый порядок определяет RRF.

## Воспроизведение

Команды выполняются из корня репозитория. Датасет уже находится в `data/`. В нём 927 страниц из 25 документов, размеченные вопросы dev и запросы test. Для полного прогона использовались Python 3.13, одна NVIDIA Tesla T4 и PyTorch с CUDA 13. При первом запуске открытые веса загружаются с Hugging Face. Ревизии моделей зафиксированы в [коде индексации](src/mmrag/hybrid_index.py).

```bash
uv venv --python 3.13 .venv-gpu
source .venv-gpu/bin/activate
uv pip install --torch-backend cu130 -e '.[gpu,submit]'
```

В Colab с подходящим предустановленным CUDA-окружением можно установить пакет через `python -m pip install -e '.[gpu,submit]'`. Запускайте этапы последовательно, чтобы модели не делили память GPU.

```bash
python -m mmrag.hybrid_index visual --batch-size 2
python -m mmrag.hybrid_search visual --split both
python -m mmrag.region_search crops --split both
python -m mmrag.hybrid_index text --batch-size 4
python -m mmrag.hybrid_search text --split both
python -m mmrag.region_search chunks --split both
python -m mmrag.rank --split both
python -m mmrag.evaluate runs/regions/11/dev.jsonl
python -m mmrag.submit runs/regions/11/test.jsonl --check
```

Промежуточные индексы и оценки сохраняются в `runs/`. Если оценки всех четырёх этапов уже есть, команда `python -m mmrag.rank --split both` собирает выдачу на CPU. Поле `page_ids` содержит уникальные номера страниц с нуля в порядке выдачи. Для проверки включённой отправки на CPU достаточно установить `uv pip install -e '.[submit]'` и выполнить `python -m mmrag.submit results/test.jsonl --check`. Для отправки скопируйте `.env.example` в `.env`, заполните параметры курса и запустите ту же команду без `--check`.

## Проверки

```bash
uv pip install -e '.[dev]'
ruff check .
ruff format --check .
```

GitHub Actions выполняет обе проверки Ruff при push и pull request. Юнит-тесты используют синтетические данные и запускаются на CPU командой `python -m unittest discover -s tests -v` в окружении с PyTorch и Pillow.

## Данные и атрибуция

Материалы курса и официальный baseline доступны в [репозитории MM-RAG Challenge](https://github.com/spbuiinod2026/MMRagChallenge). Датасет представляет собой подвыборку [MMDocIR Evaluation Dataset](https://huggingface.co/datasets/MMDocIR/MMDocIR_Evaluation_Dataset) и распространяется на условиях [Apache 2.0](LICENSE-MMDocIR.txt).
