# Подключение Google Colab GPU воркера к локальной разработке (Ноутбук)

Чтобы не нагружать ноутбук тяжелыми моделями (`TabPFN v2`, `BoTorch`, `Chemprop v2`, `REINVENT 4`, `AiZynthFinder`), используется режим `COMPUTE_BACKEND=colab_remote`.

## Архитектура связи
`[Ноутбук: FastAPI + Celery cpu_etl]` --(HTTPS JSON + Bearer Token)--> `[Cloudflare Tunnel / ngrok]` --> `[Google Colab T4/L4 GPU: FastAPI Worker]`

## Контракт эндпоинтов Colab-воркера (реализуется `ml-contracts-agent`)
1. `GET /health` -> `{"status": "ok", "device": "cuda", "gpu_name": "Tesla T4", "vram_gb": 15.0}`
2. `POST /v1/formulation/retrotest` -> принимает матрицу признаков `X`, целевые `y`, режим `kfold|time_split`; возвращает метрики `R2`, `MAE`, `RMSE`, `PICP` и предсказания.
3. `POST /v1/formulation/optimize` -> **Stage 3 (активен):** принимает очищенный датасет, ограничения 100%-симплекса, взаимоисключающие пары, групповые лимиты, цены и цели ГОСТ/ТУ; на GPU запускает `BoTorch qNEHVI` + `TabPFN v2`/`CatBoost` + `MAPIE v1` + `LedoitWolfKnnOODDetector` (с чистым CPU fallback), возвращая топ-N Парето-кандидатов с интервалами и OOD-флагами.
4. `POST /v1/molecules/generate` -> запускает REINVENT 4 + Chemprop v2 + AiZynthFinder (Этап 4).

## Переменные окружения на ноутбуке (`.env`)
```env
COMPUTE_BACKEND=colab_remote
COLAB_WORKER_URL=https://your-temp-tunnel.trycloudflare.com
COLAB_WORKER_TOKEN=dev-local-token-change-me
COLAB_TIMEOUT_SECONDS=180
```

При выключенном Colab достаточно переключить `COMPUTE_BACKEND=local_cpu` в `.env`: все автотесты и легкий CatBoost-движок продолжат работать автономно на CPU ноутбука.

## Готовый ноутбук Google Colab
Для быстрого запуска GPU-воркера (`TabPFN v2` + `CatBoost` + `MAPIE v1` + `LedoitWolfKnnOODDetector` + `BoTorch qNEHVI`) через Cloudflare Quick Tunnel откройте в Google Colab ноутбук [`colab/formsynth_gpu_worker.ipynb`](formsynth_gpu_worker.ipynb) (среда выполнения `T4 GPU` или `L4 GPU`).
