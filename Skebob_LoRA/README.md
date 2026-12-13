# Обычная LoRA для Stories15M

Готовая ветка участника № 1 команды Skebob team, тема 16. Начните с **TEAM_HANDOFF.md**. Финальный адаптер лежит в **adapter/**, модель до обучения — в **base/**, начальные матрицы LoRA — в **initial_adapter/**. Входные батчи, порядок примеров, контрольные суммы и результаты сохранены вместе с кодом.

## Запуск, на котором получены результаты

Проверено в Linux x86‑64, Python 3.12.16, NumPy 2.3.5, OpenBLAS 0.3.30, 3 потока BLAS. `train_cpu.py` замораживает чекпойнт, вычисляет градиенты по A и B через Autograd и обновляет только эти матрицы. Каталог для нового запуска должен иметь новое имя. Из распакованного архива:

```bash
python -m pip install -r requirements-cpu.txt
python train_cpu.py --base-file base/model.safetensors --output repeat_cpu --threads 3
```

Для обучения достаточно содержимого архива и перечисленных библиотек. Скрипт проверяет SHA-256 базы, сохраняет историю каждого обновления и повторно загружает итоговый адаптер. При повторе на том же окружении совпали численные значения всех 24 тензоров и оба CSV-файла. Между аппаратными платформами возможны различия округления.

- `lora_model.py` — прямой проход Stories15M, проекции Q и V с LoRA, причинная маска внимания, токенная кросс-энтропия и сериализация в формате PEFT.
- `results/train_loss.csv` — 128 значений loss отдельных батчей, вычисленных непосредственно перед соответствующим обновлением.
- `results/epoch_loss.csv` — средняя кросс-энтропия на тех же 16 384 целевых позициях при фиксированных весах в начале и после каждой эпохи.
- `results/run.json`, `results/reference_check.json`, `results/repeat_check.json` — итоговые числа, проверка логитов по независимой реализации llama2.c и результат повторного обучения.
- `SHA256SUMS` — контрольные суммы переданных файлов. В Linux их проверяет `sha256sum -c SHA256SUMS`.

Для перестроения рисунка:

```bash
python -m pip install matplotlib==3.10.8
python plot_loss.py --results results --out loss.png
```

## PyTorch и PEFT для командного запуска

`train_hf.py` использует Hugging Face Transformers и стандартный загрузчик PEFT. Для него удобно использовать отдельную среду Python 3.12. Файл `requirements-hf.txt` задаёт версии для этого маршрута. Для GPU нужна сборка PyTorch с CUDA. Проверка доступности видеокарты — `python -c "import torch; print(torch.cuda.is_available())"`.

```bash
python -m pip install -r requirements-hf.txt
python train_hf.py --check-adapter
python train_hf.py --device cuda --precision fp16 --output lora_t4
```

Первая команда запуска скрипта загружает **финальный** адаптер на CPU в FP32 и сверяет 128 000 логитов с сохранённым образцом. Вторая обучает новый адаптер от **начальных** A/B. В режиме CUDA/FP16 базовые веса и вычисления матричных слоёв используют FP16, обучаемые параметры и состояния оптимизатора остаются FP32. Доступен и `--precision fp32`. Общий цикл обновлений выделен в функцию `train_updates` для интеграции с измерениями команды. Автоматический сбор сравнительных метрик в этот скрипт не включён.

## Как восстановить вход запуска

В `inputs/train_ids.npy` находятся 256 × 65 целых ID. Первый ID равен 1 (BOS). В `inputs/epoch_order.npy` — две перестановки индексов 0…255. В `source_rows.csv` внутри той же папки — исходные номера строк. Это фиксация входа данной ветки, у командной оценки свой сплит и код.

Источник — неизменённый upstream-файл `train-00000-of-00001.parquet`, его SHA-256 и ревизия записаны в `config.json`. Из официального train перемешиваются индексы с seed 16. Для каждой строки убираются крайние пробельные символы, затем применяется исходный SentencePiece без автоматических BOS/EOS. Берутся первые 256 строк длиной хотя бы 64 токена. Из каждой берутся 64 первых токена и добавляется BOS слева. Отдельный seed 42 задаёт порядок в каждой эпохе. Дубликатов индексов исходных строк в 256 примерах нет. EOS и padding в этих блоках отсутствуют.

Для пересборки входных файлов скачайте два оригинальных файла по ссылкам ниже, сохраните их как `train.parquet` и `tokenizer.model` и выполните команды. Скрипт проверит оба входных хеша. Для оценки произвольного текста можно загрузить этот же `tokenizer.model` в `sentencepiece.SentencePieceProcessor`.

```bash
python -m pip install duckdb==1.3.2 sentencepiece==0.2.1
python input_data.py train.parquet tokenizer.model --out rebuilt_inputs
```

[Исходный train-файл](https://huggingface.co/datasets/Salesforce/wikitext/resolve/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1/train-00000-of-00001.parquet) · [Точный файл токенизатора](https://huggingface.co/Xenova/llama2.c-stories15M/resolve/17c2f1eabe1e163acc15ad35e225794e7b907682/tokenizer.model)

## Источники и происхождение материалов

- Метод адаптации и низкоранговая параметризация привязаны к работе Edward Hu и соавторов. [LoRA, §4](https://arxiv.org/abs/2106.09685)
- Исходные веса Stories15M опубликованы Андреем Карпатым. Архив содержит их представление в формате Hugging Face от Xenova и эквивалентную исходной конфигурацию. Исходная карточка указывает лицензию MIT. [Серия TinyLlamas](https://huggingface.co/karpathy/tinyllamas) · [Файлы зафиксированной ревизии](https://huggingface.co/Xenova/llama2.c-stories15M/tree/17c2f1eabe1e163acc15ad35e225794e7b907682)
- Формат весов адаптера следует соглашению PEFT. [Формат checkpoint](https://huggingface.co/docs/peft/developer_guides/checkpoint)
- WikiText основан на текстах авторов английской Википедии. Предоставленные ID токенов — выбранные укороченные и токенизированные фрагменты train WikiText‑2. Номера первичных строк приложены. Эти фрагменты доступны на условиях CC BY-SA 3.0. [WikiText, Stephen Merity и соавт.](https://arxiv.org/abs/1609.07843) · [Карточка и лицензии](https://huggingface.co/datasets/Salesforce/wikitext) · [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/)
- Для независимой сверки применялся прямой проход из авторского проекта `llama2.c` с оригинальным `stories15M.bin`. В контрольной последовательности сопоставлены все 32 000 логитов на каждой из 20 позиций до и после добавления обученной поправки. [Реализация llama2.c](https://github.com/karpathy/llama2.c)
