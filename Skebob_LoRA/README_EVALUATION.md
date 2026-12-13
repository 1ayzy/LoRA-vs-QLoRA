# Оценка качества на WikiText-2

## Готовые данные

Основной эксперимент выполнен на Tesla T4 с батчем 4. В [metrics.csv](evaluation_results/native/metrics.csv) находятся результаты для исходной модели FP16, LoRA FP16 и QLoRA NF4 на двух выборках. В [analysis.md](evaluation_results/native/analysis.md) приведены сравнение методов и примеры ошибок.

В каталоге `evaluation_data/` уже есть токенизатор и входные массивы для 1 465 фрагментов validation и 1 658 фрагментов test. Для воспроизведения оценки используются сохранённые адаптеры из `lora_t4/adapter/` и `qlora_t4/adapter/`.

## Запуск в Google Colab

1. Откройте [Skebob_quality_experiment.ipynb](Skebob_quality_experiment.ipynb) в Google Colab и выберите среду с GPU.
2. Запустите ячейки по порядку. На шаге загрузки выберите ZIP проекта с папкой `Skebob_LoRA/` внутри.
3. Блокнот проверит загрузку адаптеров на CPU. При наличии готовых массивов и результатов он использует их для анализа. Последняя ячейка собирает архив результатов.

## Запуск на компьютере

Команды выполняются из корня проекта в окружении с установленным PyTorch и CUDA. Установка зависимостей описана в [основном README](../README.md).

`smoke_test.py` проверяет вычисления в FP32 на восьми обучающих фрагментах. Скрипт записывает локальный результат в `Skebob_LoRA/smoke_test_results.json`.

```powershell
.\.venv\Scripts\python.exe Skebob_LoRA/smoke_test.py
```

Для повторной оценки задайте новый каталог. Скрипт `evaluate.py` создаст в нём папку режима `native/`. В `analyze.py` передайте тот же каталог.

```powershell
.\.venv\Scripts\python.exe Skebob_LoRA/evaluate.py --mode native --device cuda --out results/quality_1
.\.venv\Scripts\python.exe Skebob_LoRA/analyze.py --mode native --results results/quality_1
```

Дополнительный режим `--mode common-fp32 --device cpu` в `evaluate.py` позволяет сравнить оба адаптера на общей базе FP32. При разборе этого запуска укажите `--mode common-fp32`.

## Подготовка выборок с нуля

Для повторной подготовки укажите отдельную папку, чтобы сохранить контрольные суммы исходной серии.

```powershell
.\.venv\Scripts\python.exe Skebob_LoRA/prepare_eval_data.py --out results/quality_inputs_1
```

Скрипт загружает файлы по зафиксированным ревизиям Hugging Face. Для работы с локальными файлами передайте `--source-dir` с путём к папке, содержащей `tokenizer.model`, `validation.parquet` и `test.parquet`. Чтобы использовать подготовленные данные, добавьте `--data results/quality_inputs_1` к обеим командам оценки и анализа.

## Ссылки на входы

- https://huggingface.co/Xenova/llama2.c-stories15M/resolve/17c2f1eabe1e163acc15ad35e225794e7b907682/tokenizer.model
- https://huggingface.co/datasets/Salesforce/wikitext/resolve/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1/validation-00000-of-00001.parquet
- https://huggingface.co/datasets/Salesforce/wikitext/resolve/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1/test-00000-of-00001.parquet

## Артефакты после запуска

- `evaluation_data/manifest.json`: размеры, фильтрация, хеши источников и блоков. `.npy` — данные, `.csv` — исходные индексы, `tokenizer.model` — проверенный токенизатор.
- `evaluation_results/native/run.json`: версии, устройство, хеши адаптеров и метрики.
- `metrics.csv`: 6 строк (3 модели × 2 сплита), NLL, PPL, дополнительная top-1 accuracy.
- `*_tokens.csv`: истинный и предсказанный ID и субсловный токен, NLL; `*_examples.csv`: средняя ошибка и исходный номер строки.
- `analysis.md`, `largest_token_differences.csv`, `loss_comparison.png`, `ppl_comparison.png`: сравнение и диагностика. Анализ по категориям эвристический, ручная интерпретация нужна.
- `report_section_2_measured.md`: автоматически заполненный черновик раздела 2; проверьте фактический вывод и скорректируйте текст по примерам.

## К защите

- Токен — часть слова или символ, не обязательно целое слово. BOS — специальный маркер начала. Для 65 ID подаем первые 64, предсказываем следующие 64; повторный сдвиг не нужен.
- Loss = среднее отрицательное логарифмическое правдоподобие истинных токенов. Perplexity = exp(loss); это монотонно связанная метрика, а не независимый показатель. Меньше — лучше при одинаковой токенизации и обработке. При небольшом отличии нельзя заключать о статистической значимости по одному запуску.
- Train нужен для обучения, validation — для проверки/выбора конфигурации, test — для финальной проверки. Здесь параметры и веса уже зафиксированы; не подбираем их по test. Не оцениваем на тех же 256 строках train.
- LoRA учит маленькую поправку к замороженным весам; QLoRA хранит многие замороженные линейные веса в 4-битном NF4. Оба адаптера сами хранятся в FP32. Общая FP32 оценка изолирует различие обученных поправок, а native сравнивает реально используемые режимы. В основной таблице нужны именно финальные адаптеры T4.
- 15M — модель очень маленькая; эмбеддинги, активации и служебные расходы остаются, поэтому экономия общей пиковой памяти может быть небольшой. Из результата нельзя делать универсальный вывод о QLoRA.
