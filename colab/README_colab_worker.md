# Подключение Google Colab GPU к локальной разработке на Windows (FormSynth)

Чтобы не нагружать ноутбук тяжелыми ML/GPU-вычислениями (`TabPFN v2`, `BoTorch qNEHVI`, `Chemprop v2`, `REINVENT 4`, `AiZynthFinder`), в FormSynth предусмотрены **два документированных способа** запуска задач на GPU Google Colab под Windows:

- **Путь A (Рекомендуется для автоматизации на Windows):** нативный **Google Colab REST API v1beta** (`COMPUTE_BACKEND=colab_api`, `scripts/colab_api_runner.py`, `scripts/run_benchmarks.py --backend colab_api`) + **Hosted Google Colab MCP** (`colab/mcp_config.example.json`) — без ручного открытия браузера Colab и без `cloudflared`.
- **Путь B (Ручной fallback):** ноутбук [`colab/formsynth_gpu_worker.ipynb`](formsynth_gpu_worker.ipynb) + `cloudflared` туннель (`COMPUTE_BACKEND=colab_remote`).

> **Безопасность и Zero PII (для обоих путей):**
> - **Zero PII:** клиенты `ColabApiComputeBackend` и `ColabRemoteBackend` рекурсивно проверяют исходящий JSON и блокируют любые поля с персональными/коммерческими метаданными (`tenant_id`, `company_name`, `email`, `access_token`, `refresh_token` и т.д.). На Colab уходят только обезличенные числовые матрицы `X`, `y` и канонические коды сырья.
> - **Нулевая утечка токенов:** OAuth2-токен хранится **строго вне Git-репозитория** в `%USERPROFILE%\.config\formsynth-colab\token.json` (попытка указать `COLAB_OAUTH_TOKEN_PATH` внутри репозитория блокируется исключением `ValueError`). Все логи и исключения проходят через `redact_sensitive_text(...)`.
> - **Гарантированное освобождение GPU VM:** контекстный менеджер `ColabApiClient.managed_runtime(...)` и `ColabApiComputeBackend.close()` всегда вызывают `DELETE /v1beta/{runtime_name}` внутри блока `finally:`.

---

## Путь A (Рекомендуется): Нативный Colab REST API v1beta & Hosted Colab MCP

### Архитектура связи (Путь A)

```text
[Windows ноутбук: CLI / Benchmark Runner / Antigravity MCP]
    --(HTTPS OAuth2 Bearer, Zero PII)-->
[Google Colab REST API v1beta: https://colaboratory.googleapis.com/v1beta]
    --(POST /runtimes -> ConnectionInfo + X-Colab-Runtime-Proxy-Token)-->
[Colab T4/L4 GPU Runtime Proxy: Jupyter REST + WebSocket]
    --(finally: DELETE /v1beta/{runtime_name})--> [GPU VM гарантированно удалена]
```

### Шаг A1. Однократная авторизация OAuth2 (токен сохраняется вне репозитория)

Выберите один из трех способов получения OAuth2-токена со scope `https://www.googleapis.com/auth/colaboratory`:

1. **Интерактивный OAuth2 Desktop PKCE вход в браузере (рекомендуется):**

   ```powershell
   $env:COLAB_OAUTH_CLIENT_ID = "<your-google-desktop-oauth-client-id>"
   # Если ваш OAuth Desktop клиент требует client_secret:
   # $env:COLAB_OAUTH_CLIENT_SECRET = "<your-client-secret>"

   .venv\Scripts\python.exe scripts/colab_api_runner.py --login
   ```

2. **Через `gcloud CLI` (если авторизован аккаунт со scope `colaboratory`):**

   ```powershell
   .venv\Scripts\python.exe scripts/colab_api_runner.py --use-gcloud
   ```

3. **Скрытый импорт готового токена (`getpass`, без вывода в терминал):**

   ```powershell
   .venv\Scripts\python.exe scripts/colab_api_runner.py --import-token
   ```

Токен сохраняется по пути `%USERPROFILE%\.config\formsynth-colab\token.json` (путь можно переопределить через переменную окружения `COLAB_OAUTH_TOKEN_PATH` — строго вне директории репозитория).

### Шаг A2. Проверка токена и GPU smoke-тест

1. Проверка наличия и срока действия токена (выводит только обезличенные метаданные, сам токен никогда не печатается):

   ```powershell
   .venv\Scripts\python.exe scripts/colab_api_runner.py --check-token
   ```

2. Живой GPU smoke-тест (`create_runtime` -> `nvidia-smi` + `torch.cuda.is_available()` -> `delete_runtime` в `finally`):

   ```powershell
   .venv\Scripts\python.exe scripts/colab_api_runner.py --smoke-gpu --accelerator T4
   ```

### Шаг A3. Запуск бенчмарков и живого интеграционного теста

1. **Полный прогон бенчмарков на Google Colab GPU (`TabPFN v2 + BoTorch qNEHVI`) в одной общей GPU-сессии:**

   ```powershell
   .venv\Scripts\python.exe scripts/run_benchmarks.py --backend colab_api --gpu-accelerator T4
   ```

   Для выборочных шаблонов и одновременного сравнения с локальным CPU:

   ```powershell
   .venv\Scripts\python.exe scripts/run_benchmarks.py --backend colab_api --templates concrete_compressive_uci,concrete_slump_uci --compare-cpu
   ```

2. **Живой интеграционный автотест (без моков; при отсутствии токена делает явный `pytest.skip`):**

   ```powershell
   .venv\Scripts\pytest.exe ml_core/tests/test_colab_api_live.py -v
   ```

### Шаг A4. Подключение Hosted Google Colab MCP в Antigravity CLI

Готовый шаблон конфигурации находится в [`colab/mcp_config.example.json`](mcp_config.example.json):

- Endpoint: `https://colaboratory.googleapis.com/mcp`
- OAuth Scope: `https://www.googleapis.com/auth/colaboratory`
- Секреты не хардкодятся в JSON — используется переменная окружения `${COLAB_ACCESS_TOKEN}` либо внешний файл `%USERPROFILE%\.config\formsynth-colab\token.json`.

Скопируйте блок `mcpServers.google-colab` из [`colab/mcp_config.example.json`](mcp_config.example.json) в пользовательскую конфигурацию MCP (вне репозитория).

---

## Путь B (Ручной fallback): Ноутбук `formsynth_gpu_worker.ipynb` + Cloudflare Tunnel (`colab_remote`)

Используйте этот путь, если OAuth2 REST API недоступен и вы запускаете воркер вручную в веб-интерфейсе Google Colab.

### Архитектура связи (Путь B)

```text
[Ноутбук: FastAPI / CLI / Celery]
    --(HTTPS JSON + Authorization: Bearer <token>, Zero PII)-->
[Cloudflare Quick Tunnel (*.trycloudflare.com)]
    -->
[Google Colab T4/L4 GPU: FastAPI Worker (colab/colab_gpu_worker.py)]
```

### HTTP-контракт Colab-воркера (`colab/colab_gpu_worker.py`)

1. `GET /health` — статус воркера, тип устройства (`cuda` / `cpu`), модель GPU (`Tesla T4`, `NVIDIA L4`) и объем VRAM (`vram_gb`).
2. `POST /v1/formulation/retrotest` — слепой ретро-тест (`kfold` / `time_split`) с метриками `R2`, `MAE`, `RMSE`, `PICP`, конформными интервалами `MAPIE v1` и OOD-сводкой (`LedoitWolfKnnOODDetector`).
3. `POST /v1/formulation/optimize` — многокритериальная Парето-оптимизация рецептур в 100%-симплексе с взаимоисключающими парами и групповыми лимитами (`BoTorch qNEHVI` + `TabPFN v2` / `CatBoost` + `MAPIE v1` + `LedoitWolfKnnOODDetector`, с автоматическим CPU fallback).
4. `POST /v1/molecules/generate` — генерация молекулярных аналогов (`REINVENT 4` + `Chemprop v2` + `AiZynthFinder`, Этап 4).

### Пошаговая инструкция (Путь B, Шаги 1–5)

#### Шаг 1. Откройте ноутбук в Google Colab и выберите GPU-рантайм

1. Откройте [`colab/formsynth_gpu_worker.ipynb`](formsynth_gpu_worker.ipynb) в [Google Colab](https://colab.research.google.com/) (через загрузку из GitHub или импорт `.ipynb`).
2. Перейдите в **Среда выполнения → Сменить среду выполнения** (**Runtime → Change runtime type**).
3. Выберите ускоритель **T4 GPU** или **L4 GPU** и нажмите **Сохранить** (**Save**).

#### Шаг 2. Последовательно выполните ячейки 1–5 в ноутбуке

- **Cell 1:** проверьте требования к GPU-рантайму и политику Zero PII.
- **Cell 2:** проверяет `nvidia-smi` и клонирует/обновляет репозиторий в `/content/formsynth`.
- **Cell 3:** устанавливает `tabpfn>=2.0`, `botorch>=0.12`, `gpytorch>=1.13`, `catboost>=1.2`, `xgboost>=2.0`, `mapie>=1.0`, `scikit-learn>=1.5`, `rdkit`, `fastapi`, `uvicorn[standard]`, `httpx`, `tenacity` и опциональные пакеты `baybe`, `chemprop`, `aizynthfinder`, `reinvent` (с корректным предупреждением при несовместимости wheel в Colab).
- **Cell 4:** генерирует одноразовый Bearer-токен в `os.environ["COLAB_WORKER_TOKEN"]` и скачивает `/usr/local/bin/cloudflared`.
- **Cell 5:** запускает `uvicorn colab.colab_gpu_worker:app` + Cloudflare Quick Tunnel и печатает блок переменных для `.env`.

#### Шаг 3. Обновите локальный `.env`

```env
COMPUTE_BACKEND=colab_remote
COLAB_WORKER_URL=https://<your-active-tunnel>.trycloudflare.com
COLAB_WORKER_TOKEN=<paste-generated-token-from-cell-5>
COLAB_TIMEOUT_SECONDS=180
```

#### Шаг 4. Проверьте подключение и запустите бенчмарки

```powershell
.venv\Scripts\python.exe scripts/test_colab_connection.py
.venv\Scripts\python.exe scripts/run_benchmarks.py --backend colab_remote
```

#### Шаг 5. Переключение обратно на автономный режим ноутбука (`local_cpu`)

После завершения GPU-сессии (или для работы в air-gapped режиме) верните в `.env`:

```env
COMPUTE_BACKEND=local_cpu
```

Все автотесты, FastAPI-бэкенд и локальный движок продолжат работать полностью автономно на CPU ноутбука без исходящих сетевых запросов.
