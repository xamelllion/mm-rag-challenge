# Вариант 7. BGE-M3 + ColQwen2

Система возвращает пять страниц внутри `doc_id`. Вариант 7 использует только признаки от двух моделей. BM25 доступен как отдельный контрольный эксперимент. Генерации ответов, перефразировок и подписей к изображениям нет.

## Воспроизведение с нуля

Нужны каталог `data/` и скрипты курса на коммите `550f0b7` [репозитория задания](https://github.com/spbuiinod2026/MMRagChallenge). Все команды выполняются из корня проекта. На машине с одной T4, Python 3.13 и драйвером для CUDA 13 можно создать отдельное окружение с помощью uv.

```bash
uv venv --python 3.13 .venv-gpu
source .venv-gpu/bin/activate
uv pip install --torch-backend cu130 -r requirements-hybrid.txt
python -c 'import torch; print(torch.cuda.get_device_name(0))'
bash run_hybrid.sh
uv run submit.py --check
```

В Colab можно использовать установленный CUDA PyTorch, если версии совпадают с [requirements-hybrid.txt](requirements-hybrid.txt). Для запуска из ячейки используйте `!bash run_hybrid.sh` в каталоге проекта. На первом запуске потребуется доступ к Hugging Face для загрузки открытых весов. Отдельно устанавливать CPU-окружение или зависимости из `requirements.txt` поверх GPU-окружения не нужно. Ключ лидерборда для запуска и проверки не требуется.

[run_hybrid.sh](run_hybrid.sh) последовательно выполняет следующие этапы. Для изменения весов достаточно повторить последний этап.

```bash
python hybrid_index.py visual --batch-size 2
python hybrid_search.py visual --split both
python hybrid_index.py text --batch-size 4
python hybrid_search.py text --split both
python hybrid_search.py fuse --split both
```

- [hybrid_index.py](hybrid_index.py) создаёт по одному файлу `.pt` на документ в `runs/hybrid/{visual,text}/`. Файл `stats.json` хранит ревизию модели и замеры индексации. Перед поиском используются все страницы документа, предварительного отсечения по OCR нет.
- [hybrid_search.py](hybrid_search.py) загружает векторы одного индекса на GPU, считает оценки каждой страницы и пишет `dev.scores.jsonl`, `test.scores.jsonl` и замеры в той же папке. Каждая строка содержит идентификаторы вопроса и документа, массив номеров страниц, оценки в том же порядке и время одного запроса. При изменении данных или модели заново постройте соответствующий индекс и пересчитайте оценки.
- Команда `fuse` работает с сохранёнными оценками на CPU. Результаты по умолчанию попадают в `runs/dev.jsonl` и `runs/test.jsonl`. Параметр `--weights` задаёт четыре веса в порядке dense, sparse, ColBERT, ColQwen2. Нулевой вес отключает канал. По умолчанию выбраны веса `1 1 1 2` и `--k 10` по результатам [dev](REPORT.md).

## Повторное сравнение без GPU

Для расчёта метрик на текущих файлах оценок достаточно NumPy. Пример для одинаковых весов, без перезаписи основной выдачи

```bash
python hybrid_search.py fuse --split dev --weights 1 1 1 1 --output runs/equal.jsonl
python evaluate.py runs/equal.jsonl
python compare_dev.py
```

[compare_dev.py](compare_dev.py) сравнивает каждый канал отдельно, три текстовых канала вместе и три набора весов гибрида. Метрики берутся из штатного `evaluate.py` и сохраняются в `runs/hybrid/experiments/metrics.json`. Для включения baseline и BM25 в таблицу сначала выполните

```bash
python baseline.py index --index runs/base/index.npz --batch-size 4
python baseline.py search --split dev --index runs/base/index.npz --output runs/base/dev.jsonl
python bm25.py --split dev
python compare_dev.py
```

Локальные тесты используют CPU и синтетические векторы. Запуск через `python -m unittest discover -s tests -v`. Файлы в `runs/` игнорируются Git. Для сдачи приложите `runs/test.jsonl` отдельно. Не включайте `.env` в архив и не переносите его в Colab.
