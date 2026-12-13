# FormSynth (ФормСинтез): Правила разработки для агентов Antigravity CLI

## 1. Общие стандарты кода
- **Python 3.11+:** строгая типизация (все публичные функции с type hints), проверка `ruff check` и `mypy`, форматирование `ruff format`.
- **TypeScript:** `strict: true`, запрет `any` в API-контрактах и состоянии.
- **Полный запрет моков и заглушек (код и тесты):** в продакшн-модулях ETL, ML, API и БД, а также в автотестах строго запрещено использовать `unittest.mock`, подмены сервисов через `monkeypatch`, фейковые HTTP-ответы, захардкоженные таблицы результатов и `TODO: implement`. Для чистых функций пишутся прямые unit-тесты на реальных структурах данных; для внешних сервисов (PostgreSQL 16 RLS, Google Colab GPU API) пишутся живые интеграционные тесты, выполняющие реальный вызов при наличии учетных данных и делающие явный `pytest.skip(...)` только при их отсутствии в среде. Если внешняя модель недоступна, выбрасывай явную типизированную ошибку или используй документированный `local_cpu` бэкенд.
- **Безопасность и секреты:** ни одного ключа, пароля или токена в коде и коммитах. Все настройки только через переменные окружения и шаблон `.env.example`.
- **Air-Gapped готовность:** в продакшн-режиме (`COMPUTE_BACKEND=gpu_worker` / `local_cpu`) код не делает исходящих HTTP-запросов в интернет во время работы (все веса моделей, шрифты и словари читаются из локальных путей).
- **Авторство и оформление коммитов Git:** все коммиты всех агентов выполняются строго от имени владельца репозитория (`git config user.name` / `user.email`) без трейлеров `Co-authored-by:`, без `Signed-off-by:` от ботов и без упоминаний AI-агентов или ИИ-инструментов в заголовке и теле коммита.

## 2. Режим разработки на ноутбуке + Google Colab (Гибридный Compute Backend)
Разработка ведется на ноутбуке без мощной локальной видеокарты. Все тяжелые вычисления (`TabPFN v2`, `BoTorch qNEHVI`, `Chemprop v2`, `REINVENT 4`, `AiZynthFinder`) обязаны работать через единый интерфейс `ComputeBackend`, управляемый переменной `COMPUTE_BACKEND`:
- `local_cpu` (по умолчанию для быстрых автотестов и CI на ноутбуке): легкие модели на CPU (CatBoost/XGBoost, быстрый ретро-тест, облегченный BO) без требования CUDA.
- `colab_remote` (режим разработки с GPU в Google Colab): бэкенд/Celery отправляет задачи на тонкий HTTP GPU-воркер, запущенный в ноутбуке Google Colab (через `COLAB_WORKER_URL` и `COLAB_WORKER_TOKEN`, поднятый через Cloudflare Tunnel / ngrok).
- `gpu_worker` (продакшн / on-premise): локальная очередь Celery `gpu_compute` на выделенном GPU-сервере (Selectel или сервер заказчика на Astra Linux / РЕД ОС).

Docker Compose для локальной разработки (`docker-compose.yml`) обязан запускать легкий стек (`postgres`, `redis`, `api`, `celery-cpu`, `frontend`) на CPU ноутбука. Сервис `celery-gpu` выносится в отдельный профиль `profiles: ["gpu"]`, чтобы ноутбук не падал из-за отсутствия NVIDIA runtime.

## 3. Мультитенантность и БД
- Все бизнес-таблицы в PostgreSQL 16 обязаны содержать `tenant_id UUID NOT NULL` и активную политику Row-Level Security (RLS).
- Каждая сессия БД выставляет `SET LOCAL app.current_tenant_id = :tenant_id`.
- Обязательный автотест в `backend/tests/test_rls.py`: запрос от имени Тенанта A физически возвращает 0 записей Тенанта B.

## 4. Зоны ответственности субагентов (непересекающиеся директории)
- `infra-db-agent`: `/infra`, `/backend/alembic`, `/backend/app/db`, `docker-compose.yml`, `.env.example`
- `backend-etl-agent`: `/backend/app/api`, `/backend/app/etl`, `/backend/app/workers`, `/backend/tests`
- `ml-contracts-agent`: `/ml_core/contracts`, `/ml_core/schemas`, `/ml_core/compute`, `/colab`
- `frontend-agent`: `/frontend`

Субагент изменяет только свои директории. Изменения в общих контрактах согласуются через `ml-contracts-agent` и фиксируются в схеме OpenAPI.

## 5. Обязательная проверка перед сдачей любой задачи
1. `ruff check backend ml_core`
2. `mypy backend/app ml_core`
3. `pytest backend/tests ml_core/tests`
4. `cd frontend && npm run build`
5. Проверка, что `docker compose config` валиден без ошибок.
