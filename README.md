# moe_training

Инструменты для SFT/LoRA-дообучения моделей семейства Qwen 3.5 с упором на запуск в `Vast.ai`: установка стека, запуск обучения через CLI и веб-панель с сохранением состояния на диск.

Проект собирает в одном месте:

- установку training-стека с `Unsloth`, `TRL`, `PEFT`, `datasets`, `gradio` и опциональным `FlashAttention 2`
- CLI для обучения с assistant-only loss
- веб-панель для запуска, остановки и возобновления ранoв
- сохранение логов, метрик и состояния в файлы, чтобы прогресс не терялся после перезапуска браузера или сессии

## Что умеет проект

- Дообучает Qwen 3.5 через LoRA/RSLoRA/DoRA.
- Пытается использовать `Unsloth` как основной backend, но умеет откатываться на `transformers`.
- Поддерживает `4-bit` загрузку базовой модели.
- Готов к запуску на `Vast.ai` через одну команду.
- Хранит метрики и статус ранoв в JSON/JSONL.
- Даёт веб-интерфейс для:
  - старта нового ранa
  - остановки активного ранa
  - возобновления с последнего чекпоинта
  - просмотра логов и графиков прямо в браузере

## Структура репозитория

- `train_qwen35_cli.py` — основной training CLI.
- `app.py` — Gradio-панель для запуска и мониторинга.
- `install_training_stack.py` — установщик зависимостей.
- `vast_bootstrap.sh` — bootstrap-скрипт для Vast.ai.
- `main_training3_qwen35_adapted.ipynb` — исходный ноутбук-референс.

## Требования

Минимально:

- Linux-машина с GPU для полноценного обучения
- Python 3.10+
- CUDA-совместимое окружение
- доступ к Hugging Face Hub

Для `FlashAttention 2` нормальный путь здесь рассчитан именно на Linux/Vast.ai. На Windows скрипт установки сам пропускает этот шаг в `auto`.

## Быстрый старт на Vast.ai

Если код уже лежит на инстансе, самый короткий путь теперь такой:

```bash
cd /workspace/moe_training
bash vast_bootstrap.sh
```

Что произойдёт:

1. Создаст persistent-папки.
2. Выставит переменные окружения для кэша и выходных данных.
3. Поставит зависимости через `install_training_stack.py`.
4. Поднимет веб-панель на `0.0.0.0:7860`.

После этого в интерфейсе Vast нужно открыть порт `7860`.

## Bootstrap-режимы

По умолчанию `vast_bootstrap.sh` работает в режиме `ui`, то есть поднимает веб-панель сразу после установки.

### 1. Запуск панели

```bash
cd /workspace/moe_training
bash vast_bootstrap.sh
```

Эквивалентно:

```bash
BOOTSTRAP_MODE=ui bash vast_bootstrap.sh
```

### 2. Только установка зависимостей

```bash
BOOTSTRAP_MODE=install-only bash vast_bootstrap.sh
```

### 3. Сразу старт обучения без панели

```bash
BOOTSTRAP_MODE=train \
TRAIN_ARGS="--model-name Qwen/Qwen3.5-4B --chat-template-mode auto" \
bash vast_bootstrap.sh
```

## Основные переменные окружения

- `PERSIST_ROOT` — корень persistent storage, по умолчанию `/workspace/persist`
- `HF_HOME` — кэш Hugging Face, по умолчанию `$PERSIST_ROOT/hf_cache`
- `OUTPUT_ROOT` — корень для ранoв, по умолчанию `$PERSIST_ROOT/outputs`
- `APP_HOST` — адрес веб-панели, по умолчанию `0.0.0.0`
- `APP_PORT` — порт веб-панели, по умолчанию `7860`
- `BOOTSTRAP_MODE` — режим bootstrap: `ui`, `train`, `install-only`
- `FLASH_ATTN_MODE` — режим установки FlashAttention: `auto`, `force`, `skip`
- `FLASH_ATTN_REINSTALL` — переустановка FlashAttention: `fresh` или `reuse`
- `VERIFY_INSTALL` — проверка окружения после установки: `1` или `0`
- `TRAIN_ARGS` — строка с аргументами для `train_qwen35_cli.py` в режиме `train`

Пример с явными путями:

```bash
PERSIST_ROOT=/workspace/persist \
OUTPUT_ROOT=/workspace/persist/outputs \
APP_PORT=7860 \
bash vast_bootstrap.sh
```

## Установка без bootstrap

Если нужно отдельно поставить стек, можно запускать установщик напрямую:

```bash
python install_training_stack.py \
  --install-scope system \
  --install-profile official-unsloth \
  --persist-root /workspace/persist \
  --flash-attn force \
  --flash-attn-reinstall fresh
```

Полезные режимы:

- `--install-profile official-unsloth` — основной рекомендованный путь
- `--install-profile manual-pins` — ручной профиль с более жёсткими пинами
- `--flash-attn auto` — безопаснее для смешанных окружений
- `--flash-attn skip` — если FlashAttention сейчас не нужен или ломает сборку
- `--no-verify` — если нужно пропустить итоговую проверку импортов

## Запуск веб-панели вручную

После установки зависимостей:

```bash
python app.py
```

По умолчанию панель доступна на:

```text
http://0.0.0.0:7860
```

Если это Vast.ai, открывать нужно внешний URL/порт, который проброшен на `7860`.

## Что есть в веб-панели

Панель в `app.py` рассчитана на долговременные training runs:

- выбор имени модели
- имя ранa
- настройка chat template
- выбор двух датасетов
- базовые гиперпараметры обучения
- чекбоксы `4-bit`, `RSLoRA`, `DoRA`, `group by length`
- live-логи
- графики training/eval/system метрик
- resume с последнего чекпоинта

Панель не хранит состояние только в памяти. Статус и метрики пишутся на диск, поэтому после обновления страницы данные не пропадают.

## CLI для обучения

Базовый пример:

```bash
python train_qwen35_cli.py \
  --model-name Qwen/Qwen3.5-4B \
  --output-root /workspace/persist/outputs \
  --chat-template-mode auto
```

Пример с более явными параметрами:

```bash
python train_qwen35_cli.py \
  --model-name Qwen/Qwen3.5-4B \
  --run-name qwen35_reasoning_run \
  --output-root /workspace/persist/outputs \
  --chat-template-mode auto \
  --max-seq-len 3072 \
  --batch-size 1 \
  --grad-accum 16 \
  --learning-rate 1e-4 \
  --epochs 2 \
  --eval-ratio 0.02 \
  --eval-steps 100
```

Полезные флаги:

- `--loader-backend auto|unsloth|transformers`
- `--use-4bit / --no-use-4bit`
- `--use-rslora / --no-use-rslora`
- `--use-dora / --no-use-dora`
- `--chat-template-mode auto|tokenizer|unsloth|inline`
- `--chat-template-name ...`
- `--chat-template-file ...`
- `--use-fallback-template`
- `--resume-from-checkpoint path/to/checkpoint-*`
- `--save-merged / --no-save-merged`
- `--save-gguf / --no-save-gguf`

Посмотреть полный список:

```bash
python train_qwen35_cli.py --help
python install_training_stack.py --help
```

## Датасеты по умолчанию

Скрипт по умолчанию ожидает два датасета из Hugging Face Hub:

- `nohurry/Opus-4.6-Reasoning-3000x-filtered`
- `Roman1111111/gemini-3-pro-10000x-hard-high-reasoning`

Они подаются через аргументы:

- `--dataset1-name`
- `--dataset1-split`
- `--dataset2-name`
- `--dataset2-split`

Если у тебя свои датасеты, просто передай другие значения.

## Что сохраняется во время ранa

Для каждого run создаётся отдельная директория внутри `OUTPUT_ROOT`. Внутри неё появляются:

- `trainer/` — чекпоинты Trainer
- `lora/` — LoRA-артефакты
- `merged_fp16/` — merged-модель, если включено сохранение
- `gguf/` — GGUF-экспорт, если включён
- `logs/console.log` — основной лог
- `metrics/train_metrics.jsonl`
- `metrics/eval_metrics.jsonl`
- `metrics/system_metrics.jsonl`
- `metrics/events.jsonl`
- `run_state.json` — текущее состояние процесса
- `run_config.json` — конфигурация запуска

Это и позволяет панели корректно показывать старые и текущие раны после перезапуска.

## Как работает resume

Веб-панель ищет последний `checkpoint-*` внутри `trainer/` и переиспользует сохранённую команду запуска. CLI также поддерживает прямой resume:

```bash
python train_qwen35_cli.py \
  --model-name Qwen/Qwen3.5-4B \
  --output-root /workspace/persist/outputs \
  --resume-from-checkpoint /workspace/persist/outputs/my_run/trainer/checkpoint-100
```

## Типовой сценарий на Vast.ai

```bash
git clone <URL_РЕПО> /workspace/moe_training
cd /workspace/moe_training
bash vast_bootstrap.sh
```

Дальше:

1. Открываешь порт `7860` в Vast.
2. Заходишь в веб-панель.
3. Стартуешь run.
4. При обрыве сессии возвращаешься в ту же persistent storage и продолжаешь работу.

## Возможные проблемы

### FlashAttention не ставится

Это частый случай в неподходящем окружении. Попробуй:

```bash
FLASH_ATTN_MODE=skip bash vast_bootstrap.sh
```

или:

```bash
python install_training_stack.py --flash-attn skip
```

### Панель не открывается

Проверь:

- открыт ли в Vast порт `7860`
- действительно ли процесс запущен
- не занят ли порт другим приложением
- какой `APP_PORT` ты выставил

### Unsloth не загрузился

CLI умеет пытаться падать обратно на `transformers`, но это всё равно признак того, что стек или версия пакетов требуют проверки.

## Для чего полезен этот проект

Проект удобен, если тебе нужен практичный pipeline под GPU-инстансы:

- быстро развернуть окружение
- не терять логи и состояние
- запускать обучение через UI, а не только через длинные CLI-команды
- возобновлять обучение после разрыва сессии

## Статус

Репозиторий ориентирован на рабочий сценарий под `Vast.ai` и Qwen 3.5 SFT/LoRA. Это не универсальный training framework "на всё подряд", а прикладной стек под конкретный workflow: поставить, поднять панель, запустить run, следить за метриками и продолжить при необходимости.
