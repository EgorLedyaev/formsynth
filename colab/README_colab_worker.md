# Подключение Google Colab GPU Worker к локальной разработке (FormSynth)

Чтобы не нагружать ноутбук тяжелыми ML/GPU-вычислениями (`TabPFN v2`, `BoTorch qNEHVI`, `Chemprop v2`, `REINVENT 4`, `AiZynthFinder`), в гибридном режиме разработки используется бэкенд `COMPUTE_BACKEND=colab_remote`.

## Архитектура связи и безопасность

```text
[Ноутбук: FastAPI / CLI / Celery]
    --(HTTPS JSON + Authorization: Bearer <token>, Zero PII)-->
[Cloudflare Quick Tunnel (*.trycloudflare.com)]
    -->
[Google Colab T4/L4 GPU: FastAPI Worker (colab/colab_gpu_worker.py)]
```

- **Zero PII:** клиент `ColabRemoteBackend` блокирует любые поля с персональными и коммерческими метаданными (`tenant_id`, `company_name`, `email` и т.д.) — на Colab отправляются только обезличенные числовые матрицы `X`, целевые `y` и канонические коды компонентов.
- **Bearer-аутентификация:** одноразовый криптостойкий токен генерируется в памяти Colab при каждом запуске и передается только через переменные окружения (никогда не коммитится в Git).

## HTTP-контракт Colab-воркера

1. `GET /health` — статус воркера, тип устройства (`cuda` / `cpu`), модель GPU (`Tesla T4`, `NVIDIA L4`) и объем VRAM (`vram_gb`).
2. `POST /v1/formulation/retrotest` — слепой ретро-тест (`kfold` / `time_split`) с метриками `R2`, `MAE`, `RMSE`, `PICP`, конформными интервалами `MAPIE v1` и OOD-сводкой (`LedoitWolfKnnOODDetector`).
3. `POST /v1/formulation/optimize` — многокритериальная Парето-оптимизация рецептур в 100%-симплексе с взаимоисключающими парами и групповыми лимитами (`BoTorch qNEHVI` + `TabPFN v2` / `CatBoost` + `MAPIE v1` + `LedoitWolfKnnOODDetector`, с автоматическим CPU fallback).
4. `POST /v1/molecules/generate` — генерация молекулярных аналогов (`REINVENT 4` + `Chemprop v2` + `AiZynthFinder`, Этап 4).

---

## Пошаговая инструкция запуска (Шаги 1–5)

### Шаг 1. Откройте ноутбук в Google Colab и выберите GPU-рантайм

1. Откройте [`colab/formsynth_gpu_worker.ipynb`](formsynth_gpu_worker.ipynb) в [Google Colab](https://colab.research.google.com/) (через загрузку из GitHub или импорт `.ipynb`).
2. В верхнем меню перейдите в **Среда выполнения → Сменить среду выполнения** (**Runtime → Change runtime type**).
3. Выберите аппаратный ускоритель **T4 GPU** или **L4 GPU** и нажмите **Сохранить** (**Save**).

### Шаг 2. Последовательно выполните ячейки 1–5 в ноутбуке

- **Cell 1 (Markdown — описание):** проверьте требования к GPU-рантайму и политику Zero PII.
- **Cell 2 (`nvidia-smi` + клонирование репозитория):** проверяет наличие NVIDIA GPU через `nvidia-smi` и клонирует (или обновляет через `git pull --ff-only`) репозиторий FormSynth в `/content/formsynth`.
- **Cell 3 (установка ML/GPU-зависимостей):** устанавливает актуальный стек воркера:
  `tabpfn>=2.0`, `botorch>=0.12`, `gpytorch>=1.13`, `catboost>=1.2`, `xgboost>=2.0`, `mapie>=1.0`, `scikit-learn>=1.5`, `fastapi`, `uvicorn[standard]`, `httpx`, `tenacity` (плюс опциональный `baybe`), затем выводит версии пакетов и объем доступной CUDA VRAM.
- **Cell 4 (генерация Bearer-токена и установка `cloudflared`):** генерирует одноразовый токен (`secrets.token_urlsafe(32)`) в `os.environ["COLAB_WORKER_TOKEN"]` и скачивает бинарный файл `/usr/local/bin/cloudflared`.
- **Cell 5 (запуск `uvicorn` + Cloudflare Quick Tunnel):** поднимает `uvicorn colab.colab_gpu_worker:app` на порту `8080`, открывает публичный HTTPS-туннель `https://<random>.trycloudflare.com`, проверяет `GET /health` через туннель и печатает готовый блок переменных для `.env`.

> **Диагностика в Colab:** при необходимости запустите **Cell 6** — она покажет статус процессов `uvicorn` / `cloudflared`, ответ `/health` и последние 40 строк логов `/tmp/formsynth_worker.log`.

### Шаг 3. Скопируйте выведенный блок `.env` на ноутбук

В локальном файле `.env` в корне репозитория FormSynth (создайте из `.env.example`, если его еще нет) обновите секцию `Hybrid Compute Backend` значениями из вывода **Cell 5**:

```env
COMPUTE_BACKEND=colab_remote
COLAB_WORKER_URL=https://<your-active-tunnel>.trycloudflare.com
COLAB_WORKER_TOKEN=<paste-generated-token-from-cell-5>
COLAB_TIMEOUT_SECONDS=180
```

> Не коммитьте `.env` в Git. При каждом перезапуске Colab URL туннеля и токен меняются — повторите **Cell 4–5** и обновите `.env`.

### Шаг 4. Проверьте живое подключение и запустите бенчмарки

1. **Проверка подключения и сравнение с локальным CPU (`GET /health`, `retrotest`, `optimize`):**

   ```powershell
   .venv\Scripts\python.exe scripts/test_colab_connection.py
   ```

   Скрипт прочитает `COLAB_WORKER_URL`, `COLAB_WORKER_TOKEN` и `COLAB_TIMEOUT_SECONDS` из `.env` (также можно передать явно через `--url`, `--token`, `--timeout`) и выведет инженерную таблицу:
   - Шаг 1: `GET /health` (`status`, `device`, `gpu_name`, `vram_gb`, сетевая задержка в `ms`);
   - Шаг 2: `POST /v1/formulation/retrotest` на детерминированной матрице из 35 рецептур — сравнение `colab_remote` vs `local_cpu` (`Time`, `R2`, `MAE`, `PICP`, `model_version`);
   - Шаг 3: `POST /v1/formulation/optimize` (`n_candidates=6`, 100%-симплекс + запрещенная пара `STAB_A`/`STAB_B`) — проверка `sum(x_i) = 100%`, `0` нарушений запрещенной пары, время и `model_version`.

   Для офлайн-самопроверки скрипта без запущенного Colab (0 сетевых запросов, in-process ASGI):

   ```powershell
   .venv\Scripts\python.exe scripts/test_colab_connection.py --self-test
   ```

2. **Запуск полного набора бенчмарков на GPU Colab:**

   ```powershell
   .venv\Scripts\python.exe scripts/run_benchmarks.py --backend colab_remote
   ```

### Шаг 5. Переключение обратно на автономный режим ноутбука (`local_cpu`)

После завершения GPU-сессии в Colab (или при работе без интернета / air-gapped) верните в локальном `.env`:

```env
COMPUTE_BACKEND=local_cpu
```

Все автотесты, FastAPI-бэкенд и локальный движок (`CatBoost + ExtraTrees + XGBoost/HGB + MAPIE v1 + Pareto Optimizer`) продолжат работать полностью автономно на CPU ноутбука без исходящих сетевых запросов.
