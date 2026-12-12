"""CLI diagnostic utility for verifying FormSynth Google Colab GPU worker connectivity.

Checks all three live worker stages against a remote Google Colab FastAPI worker
(or an in-process ASGI worker via ``--self-test`` / ``--dry-run-local`` with zero
network calls):

1. ``GET /health`` via :class:`ColabRemoteBackend.health`
2. ``POST /v1/formulation/retrotest`` on a deterministic 35-row simplex dataset
   (side-by-side comparison of remote ``ColabRemoteBackend`` vs ``LocalCPUBackend``)
3. ``POST /v1/formulation/optimize`` (``n_candidates=6``, 100% simplex + forbidden pair)
   on both remote ``ColabRemoteBackend`` and ``LocalCPUBackend``, verifying mass balance
   and zero forbidden-pair violations.

Zero hardcoded secrets/tokens. Zero top-level ``torch`` imports.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import secrets
import sys
import time
from collections.abc import Sequence
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from dotenv import load_dotenv

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from ml_core.compute.colab_remote import ColabRemoteBackend  # noqa: E402
from ml_core.compute.local_cpu import LocalCPUBackend  # noqa: E402
from ml_core.contracts.errors import (  # noqa: E402
    ColabWorkerError,
    ComputeBackendError,
    ComputeBackendUnavailableError,
)
from ml_core.schemas.common import (  # noqa: E402
    OptimizationDirection,
    SplitMode,
    WorkerHealthResponse,
)
from ml_core.schemas.formulation import (  # noqa: E402
    DEFAULT_MASS_BALANCE_EPSILON,
    ForbiddenPairSchema,
    FormulationSampleSchema,
    GroupConstraintSchema,
    IngredientConstraintSchema,
    OptimizeRequest,
    OptimizeResponse,
    RetrotestRequest,
    RetrotestResponse,
    TargetSpecSchema,
)

_DEFAULT_TIMEOUT_SECONDS = 180.0
_N_ROWS = 35
_N_CANDIDATES = 6
_RANDOM_SEED = 202604
_ACTIVE_SHARE_EPS = 1e-6
_SELF_TEST_BASE_URL = "http://colab-self-test.local"


class _SyncASGITransport(httpx.BaseTransport):
    """Synchronous httpx transport backed by ``httpx.ASGITransport`` for zero-network self-tests."""

    def __init__(self, app: Any) -> None:
        self._async_transport = httpx.ASGITransport(app=app)

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        async def _dispatch() -> tuple[int, list[tuple[bytes, bytes]], bytes]:
            response = await self._async_transport.handle_async_request(request)
            body = await response.aread()
            return response.status_code, list(response.headers.raw), body

        status_code, raw_headers, body = asyncio.run(_dispatch())
        return httpx.Response(
            status_code=status_code,
            headers=raw_headers,
            content=body,
            request=request,
        )

    def close(self) -> None:
        asyncio.run(self._async_transport.aclose())


@dataclass(frozen=True, slots=True)
class RetrotestBenchmarkResult:
    """Timed retrotest output for one compute backend."""

    label: str
    elapsed_sec: float
    response: RetrotestResponse


@dataclass(frozen=True, slots=True)
class OptimizeBenchmarkResult:
    """Timed optimization output and invariant verification summary for one backend."""

    label: str
    elapsed_sec: float
    response: OptimizeResponse
    min_mass_sum_pct: float
    max_mass_sum_pct: float
    max_simplex_error_pct: float
    simplex_violations: int
    forbidden_pair_violations: int
    best_cost_rub_per_ton: float


def _configure_stdout() -> None:
    """Ensure UTF-8 output on Windows terminals so Russian/English tables render cleanly."""
    reconfigure = getattr(sys.stdout, "reconfigure", None)
    if callable(reconfigure):
        reconfigure(encoding="utf-8", errors="replace")
    err_reconfigure = getattr(sys.stderr, "reconfigure", None)
    if callable(err_reconfigure):
        err_reconfigure(encoding="utf-8", errors="replace")


def _format_table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    """Render a clean ASCII/Markdown-compatible engineering table."""
    widths = [len(h) for h in headers]
    for row in rows:
        for idx, cell in enumerate(row):
            widths[idx] = max(widths[idx], len(cell))

    border = "+-" + "-+-".join("-" * w for w in widths) + "-+"
    header_line = "| " + " | ".join(h.ljust(widths[i]) for i, h in enumerate(headers)) + " |"
    body_lines = [
        "| " + " | ".join(cell.ljust(widths[i]) for i, cell in enumerate(row)) + " |"
        for row in rows
    ]
    return "\n".join([border, header_line, border, *body_lines, border])


def _mask_token_info(token: str) -> str:
    """Return non-sensitive token metadata without ever printing the secret value."""
    return f"<configured, len={len(token)}>" if token else "<missing>"


def build_deterministic_requests() -> tuple[RetrotestRequest, OptimizeRequest]:
    """Build deterministic 35-row formulation requests on the 100% simplex with a forbidden pair."""
    rng = np.random.default_rng(_RANDOM_SEED)
    feature_names = ["PP_01030", "TALC_M15", "POE_8150", "STAB_A", "STAB_B"]
    target_names = ["impact_strength_kj_m2", "mfi_g_10min"]

    x_rows: list[list[float | None]] = []
    impact_values: list[float | None] = []
    mfi_values: list[float | None] = []
    dates: list[date | None] = []
    historical_samples: list[FormulationSampleSchema] = []

    start_date = date(2025, 1, 15)
    for idx in range(_N_ROWS):
        talc = round(float(rng.uniform(12.0, 28.0)), 2)
        poe = round(float(rng.uniform(4.0, 16.0)), 2)
        stab_total = round(float(rng.uniform(0.8, 3.2)), 2)
        if idx % 2 == 0:
            stab_a, stab_b = stab_total, 0.0
        else:
            stab_a, stab_b = 0.0, stab_total
        pp = round(100.0 - (talc + poe + stab_a + stab_b), 2)

        # Physics-inspired nonlinear polymer compound responses + controlled noise
        impact = float(
            7.8
            + 0.48 * poe
            - 0.16 * talc
            + 0.045 * pp
            + 0.55 * stab_a
            + 0.42 * stab_b
            + 0.004 * poe * (30.0 - talc)
            + rng.normal(0.0, 0.25)
        )
        mfi = float(
            10.5
            + 0.14 * pp
            - 0.24 * talc
            - 0.18 * poe
            + 0.20 * stab_a
            + 0.15 * stab_b
            + rng.normal(0.0, 0.20)
        )

        exp_date = start_date + timedelta(days=idx * 3)
        dates.append(exp_date)
        x_rows.append([pp, talc, poe, stab_a, stab_b])
        impact_values.append(round(impact, 4))
        mfi_values.append(round(mfi, 4))

        shares = {
            "PP_01030": pp,
            "TALC_M15": talc,
            "POE_8150": poe,
            "STAB_A": stab_a,
            "STAB_B": stab_b,
        }
        historical_samples.append(
            FormulationSampleSchema(
                sample_index=idx,
                experiment_date=exp_date,
                ingredient_shares=shares,
                targets={
                    "impact_strength_kj_m2": round(impact, 4),
                    "mfi_g_10min": round(mfi, 4),
                },
                mass_sum_pct=round(sum(shares.values()), 4),
                passed_spec=impact >= 12.0 and 10.0 <= mfi <= 22.0,
            )
        )

    retrotest_request = RetrotestRequest(
        feature_names=feature_names,
        target_names=target_names,
        X=x_rows,
        y={
            "impact_strength_kj_m2": impact_values,
            "mfi_g_10min": mfi_values,
        },
        dates=dates,
        mode=SplitMode.KFOLD,
        alpha=0.10,
        n_splits=5,
    )

    optimize_request = OptimizeRequest(
        ingredients=[
            IngredientConstraintSchema(
                canonical_code="PP_01030",
                price_rub_per_kg=145.0,
                min_pct=48.0,
                max_pct=82.0,
                category="matrix",
            ),
            IngredientConstraintSchema(
                canonical_code="TALC_M15",
                price_rub_per_kg=62.0,
                min_pct=10.0,
                max_pct=34.0,
                category="filler",
            ),
            IngredientConstraintSchema(
                canonical_code="POE_8150",
                price_rub_per_kg=310.0,
                min_pct=2.0,
                max_pct=18.0,
                category="elastomer",
            ),
            IngredientConstraintSchema(
                canonical_code="STAB_A",
                price_rub_per_kg=420.0,
                min_pct=0.0,
                max_pct=4.0,
                category="stabilizer",
            ),
            IngredientConstraintSchema(
                canonical_code="STAB_B",
                price_rub_per_kg=390.0,
                min_pct=0.0,
                max_pct=4.0,
                category="stabilizer",
            ),
        ],
        forbidden_pairs=[
            ForbiddenPairSchema(ingredient_a_code="STAB_A", ingredient_b_code="STAB_B"),
        ],
        group_constraints=[
            GroupConstraintSchema(
                name="stabilizers",
                ingredient_codes=["STAB_A", "STAB_B"],
                min_sum_pct=0.5,
                max_sum_pct=4.0,
            )
        ],
        targets=[
            TargetSpecSchema(
                property_name="impact_strength_kj_m2",
                unit="kJ/m2",
                min_limit=12.0,
                direction=OptimizationDirection.MAXIMIZE,
            ),
            TargetSpecSchema(
                property_name="mfi_g_10min",
                unit="g/10min",
                min_limit=10.0,
                max_limit=22.0,
                direction=OptimizationDirection.TARGET_RANGE,
            ),
        ],
        historical_samples=historical_samples,
        baseline_cost_per_ton_rub=152_000.0,
        n_candidates=_N_CANDIDATES,
        alpha=0.10,
        random_seed=_RANDOM_SEED,
        candidate_id_prefix="FS-COLAB-CHK",
        primary_property_name="impact_strength_kj_m2",
    )
    return retrotest_request, optimize_request


def verify_optimize_response(
    *,
    label: str,
    elapsed_sec: float,
    request: OptimizeRequest,
    response: OptimizeResponse,
) -> OptimizeBenchmarkResult:
    """Verify 100% simplex sum and zero forbidden-pair violations for every candidate."""
    if not response.candidates:
        raise ValueError(f"{label}: optimize returned 0 candidates.")

    sums: list[float] = []
    simplex_violations = 0
    forbidden_violations = 0
    epsilon = min(request.mass_balance_epsilon, DEFAULT_MASS_BALANCE_EPSILON)

    for candidate in response.candidates:
        share_sum = float(sum(candidate.ingredient_shares.values()))
        sums.append(share_sum)
        if abs(share_sum - 100.0) > epsilon + 1e-6:
            simplex_violations += 1
        for pair in request.forbidden_pairs:
            share_a = candidate.ingredient_shares.get(pair.ingredient_a_code, 0.0)
            share_b = candidate.ingredient_shares.get(pair.ingredient_b_code, 0.0)
            if share_a > _ACTIVE_SHARE_EPS and share_b > _ACTIVE_SHARE_EPS:
                forbidden_violations += 1

    max_err = max(abs(s - 100.0) for s in sums)
    best_cost = min(c.cost_per_ton_rub for c in response.candidates)
    return OptimizeBenchmarkResult(
        label=label,
        elapsed_sec=elapsed_sec,
        response=response,
        min_mass_sum_pct=min(sums),
        max_mass_sum_pct=max(sums),
        max_simplex_error_pct=max_err,
        simplex_violations=simplex_violations,
        forbidden_pair_violations=forbidden_violations,
        best_cost_rub_per_ton=best_cost,
    )


@contextmanager
def open_remote_backend(
    *,
    self_test: bool,
    url: str,
    token: str,
    timeout_seconds: float,
) -> Any:
    """Context manager yielding a configured ``ColabRemoteBackend`` (live or in-process ASGI)."""
    if self_test:
        # Lazy import so live HTTP mode never imports FastAPI or colab worker internals.
        from colab.colab_gpu_worker import app as colab_worker_app

        ephemeral_token = secrets.token_urlsafe(24)
        previous_token = os.environ.get("COLAB_WORKER_TOKEN")
        os.environ["COLAB_WORKER_TOKEN"] = ephemeral_token
        transport = _SyncASGITransport(colab_worker_app)
        client = httpx.Client(
            base_url=_SELF_TEST_BASE_URL,
            transport=transport,
            timeout=timeout_seconds,
        )
        backend = ColabRemoteBackend(
            base_url=_SELF_TEST_BASE_URL,
            token=ephemeral_token,
            timeout_seconds=timeout_seconds,
            max_attempts=1,
            retry_wait_seconds=0.01,
            client=client,
        )
        try:
            yield backend, _SELF_TEST_BASE_URL, ephemeral_token
        finally:
            backend.close()
            client.close()
            if previous_token is None:
                os.environ.pop("COLAB_WORKER_TOKEN", None)
            else:
                os.environ["COLAB_WORKER_TOKEN"] = previous_token
        return

    backend = ColabRemoteBackend(
        base_url=url,
        token=token,
        timeout_seconds=timeout_seconds,
    )
    try:
        yield backend, url.strip().rstrip("/"), token
    finally:
        backend.close()


def _print_troubleshooting(exc: Exception, *, url: str) -> None:
    """Print actionable Russian/English troubleshooting steps for connection/auth failures."""
    status_code = getattr(exc, "status_code", None)
    print("\n[FAIL] Ошибка проверки Colab GPU Worker / Colab worker check failed:", file=sys.stderr)
    print(f"       {type(exc).__name__}: {exc}", file=sys.stderr)
    print("\nРекомендации по устранению / Troubleshooting:", file=sys.stderr)
    if status_code == 401:
        print(
            "  1. HTTP 401 Unauthorized: токен COLAB_WORKER_TOKEN не совпадает с токеном воркера.\n"
            "     Скопируйте актуальный COLAB_WORKER_TOKEN из вывода Cell 5 и обновите .env.",
            file=sys.stderr,
        )
    elif status_code == 503:
        print(
            "  1. HTTP 503 Service Unavailable: воркер прогревается или не задан токен.\n"
            "     Повторно выполните Cell 4 и Cell 5 в colab/formsynth_gpu_worker.ipynb.",
            file=sys.stderr,
        )
    else:
        print(
            f"  1. Проверьте, что туннель ({url or '<empty>'}) активен: в Colab запустите Cell 6\n"
            "     и убедитесь, что процессы uvicorn и cloudflared в статусе 'running'.\n"
            "  2. При перезапуске Colab URL *.trycloudflare.com меняется — перезапустите Cell 5\n"
            "     и скопируйте новые COLAB_WORKER_URL и COLAB_WORKER_TOKEN в .env.\n"
            "  3. Если задача на GPU выполняется дольше таймаута, увеличьте COLAB_TIMEOUT_SECONDS\n"
            "     (или передайте --timeout 300).",
            file=sys.stderr,
        )
    print(
        "  4. Для автономной работы на ноутбуке задайте COMPUTE_BACKEND=local_cpu в .env.\n"
        "  5. Для офлайн-проверки самого скрипта без сети запустите:\n"
        "     .venv\\Scripts\\python.exe scripts/test_colab_connection.py --self-test",
        file=sys.stderr,
    )


def _print_health_summary(
    health: WorkerHealthResponse,
    *,
    latency_ms: float,
    mode_label: str,
    target_url: str,
    token: str,
) -> None:
    print("\n=== Step 1 / Шаг 1: GET /health (Colab GPU Worker) ===")
    rows = [
        ["Mode / Режим", mode_label],
        ["Worker URL", target_url],
        ["Bearer Token", _mask_token_info(token)],
        ["Status", health.status],
        ["Backend", health.backend.value],
        ["Device", health.device],
        ["GPU Name", health.gpu_name or "N/A (CPU fallback)"],
        ["VRAM (GB)", f"{health.vram_gb:.2f}" if health.vram_gb is not None else "N/A"],
        ["Round-trip Latency", f"{latency_ms:.1f} ms"],
    ]
    print(_format_table(["Parameter / Параметр", "Value / Значение"], rows))


def _print_retrotest_comparison(results: Sequence[RetrotestBenchmarkResult]) -> None:
    print(
        f"\n=== Step 2 / Шаг 2: POST /v1/formulation/retrotest "
        f"(n_rows={_N_ROWS}, 5-fold CV, alpha=0.10) ==="
    )
    rows: list[list[str]] = []
    for result in results:
        for metric in result.response.metrics:
            rows.append(
                [
                    metric.property_name,
                    result.label,
                    f"{result.elapsed_sec:.2f}",
                    f"{metric.r2:.4f}",
                    f"{metric.mae:.4f}",
                    f"{metric.picp:.3f}",
                    result.response.model_version,
                ]
            )
    print(
        _format_table(
            ["Target", "Backend", "Time (s)", "R2", "MAE", "PICP", "Model Version"],
            rows,
        )
    )


def _print_optimize_comparison(results: Sequence[OptimizeBenchmarkResult]) -> None:
    print(
        f"\n=== Step 3 / Шаг 3: POST /v1/formulation/optimize "
        f"(n_candidates={_N_CANDIDATES}, 100% simplex + forbidden pair STAB_A/STAB_B) ==="
    )
    rows: list[list[str]] = []
    for res in results:
        ok = (
            len(res.response.candidates) == _N_CANDIDATES
            and res.simplex_violations == 0
            and res.forbidden_pair_violations == 0
        )
        simplex_cell = (
            f"{res.min_mass_sum_pct:.2f}..{res.max_mass_sum_pct:.2f}% "
            f"(err<={res.max_simplex_error_pct:.3f}%)"
        )
        rows.append(
            [
                res.label,
                f"{len(res.response.candidates)}/{_N_CANDIDATES}",
                simplex_cell,
                str(res.forbidden_pair_violations),
                f"{res.best_cost_rub_per_ton:,.0f}",
                f"{res.elapsed_sec:.2f}",
                res.response.model_version,
                "PASS" if ok else "FAIL",
            ]
        )
    print(
        _format_table(
            [
                "Backend",
                "Cand.",
                "Simplex Sum",
                "Forb. Viol.",
                "Min Cost (RUB/t)",
                "Time (s)",
                "Model Version",
                "Check",
            ],
            rows,
        )
    )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the Colab connection check utility."""
    parser = argparse.ArgumentParser(
        description=(
            "FormSynth Stage 3.5 — проверка подключения к Google Colab GPU Worker "
            "(/health, /v1/formulation/retrotest, /v1/formulation/optimize) "
            "и сравнение с LocalCPUBackend."
        )
    )
    parser.add_argument(
        "--url",
        default=None,
        help="URL воркера Google Colab (по умолчанию из COLAB_WORKER_URL в .env / окружении).",
    )
    parser.add_argument(
        "--token",
        default=None,
        help="Bearer-токен воркера (по умолчанию из COLAB_WORKER_TOKEN в .env / окружении).",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=None,
        help=(
            "Таймаут HTTP-запросов в секундах "
            f"(по умолчанию из COLAB_TIMEOUT_SECONDS или {_DEFAULT_TIMEOUT_SECONDS:.0f})."
        ),
    )
    parser.add_argument(
        "--env-file",
        type=Path,
        default=_REPO_ROOT / ".env",
        help="Путь к .env файлу (по умолчанию .env в корне репозитория).",
    )
    parser.add_argument(
        "--self-test",
        "--dry-run-local",
        dest="self_test",
        action="store_true",
        help=(
            "Офлайн-проверка (0 сетевых вызовов): монтирует colab.colab_gpu_worker:app "
            "в процессе через httpx.Client + httpx.ASGITransport."
        ),
    )
    parser.add_argument(
        "--skip-local-baseline",
        action="store_true",
        help="Пропустить локальный прогон LocalCPUBackend (выполнить запросы только на Colab).",
    )
    return parser.parse_args(argv)


def _resolve_timeout(cli_timeout: float | None) -> float:
    if cli_timeout is not None:
        if cli_timeout <= 0:
            raise ValueError("--timeout must be a positive number of seconds.")
        return cli_timeout
    raw_env = os.getenv("COLAB_TIMEOUT_SECONDS", "").strip()
    if not raw_env:
        return _DEFAULT_TIMEOUT_SECONDS
    parsed = float(raw_env)
    if parsed <= 0:
        raise ValueError("COLAB_TIMEOUT_SECONDS must be a positive number of seconds.")
    return parsed


def run_check(args: argparse.Namespace) -> int:
    """Execute the 3-step Colab GPU worker verification and return process exit code."""
    if args.env_file is not None and args.env_file.exists():
        load_dotenv(dotenv_path=args.env_file, override=False)

    try:
        timeout_seconds = _resolve_timeout(args.timeout)
    except ValueError as exc:
        print(f"[CONFIG ERROR] {exc}", file=sys.stderr)
        return 2

    url = (args.url if args.url is not None else os.getenv("COLAB_WORKER_URL", "")).strip()
    token = (args.token if args.token is not None else os.getenv("COLAB_WORKER_TOKEN", "")).strip()

    if not args.self_test and (not url or not token):
        missing = [
            name
            for name, val in (("COLAB_WORKER_URL", url), ("COLAB_WORKER_TOKEN", token))
            if not val
        ]
        print(
            "[CONFIG ERROR] Не заданы обязательные параметры подключения: "
            + ", ".join(missing),
            file=sys.stderr,
        )
        print(
            "Скопируйте блок .env из Cell 5 ноутбука colab/formsynth_gpu_worker.ipynb "
            "(или передайте --url и --token).\n"
            "Для офлайн-проверки без запущенного Colab используйте флаг --self-test.",
            file=sys.stderr,
        )
        return 2

    retro_req, opt_req = build_deterministic_requests()
    local_backend = LocalCPUBackend()
    mode_label = (
        "self-test (in-process ASGI, 0 network)" if args.self_test else "live (colab_remote HTTPS)"
    )
    remote_label = "colab_remote (self-test)" if args.self_test else "colab_remote"

    ctx: AbstractContextManager[tuple[ColabRemoteBackend, str, str]] = open_remote_backend(
        self_test=args.self_test,
        url=url,
        token=token,
        timeout_seconds=timeout_seconds,
    )

    try:
        with ctx as (remote_backend, resolved_url, resolved_token):
            # Step 1: GET /health
            t0 = time.perf_counter()
            health_resp = remote_backend.health()
            latency_ms = (time.perf_counter() - t0) * 1000.0
            _print_health_summary(
                health_resp,
                latency_ms=latency_ms,
                mode_label=mode_label,
                target_url=resolved_url,
                token=resolved_token,
            )

            # Step 2: POST /v1/formulation/retrotest (remote vs local_cpu)
            t1 = time.perf_counter()
            remote_retro_resp = remote_backend.run_retrotest(retro_req)
            remote_retro_sec = time.perf_counter() - t1
            retro_results = [
                RetrotestBenchmarkResult(
                    label=remote_label,
                    elapsed_sec=remote_retro_sec,
                    response=remote_retro_resp,
                )
            ]

            if not args.skip_local_baseline:
                t2 = time.perf_counter()
                local_retro_resp = local_backend.run_retrotest(retro_req)
                local_retro_sec = time.perf_counter() - t2
                retro_results.append(
                    RetrotestBenchmarkResult(
                        label="local_cpu",
                        elapsed_sec=local_retro_sec,
                        response=local_retro_resp,
                    )
                )
            _print_retrotest_comparison(retro_results)

            # Step 3: POST /v1/formulation/optimize (remote vs local_cpu)
            t3 = time.perf_counter()
            remote_opt_resp = remote_backend.run_optimize(opt_req)
            remote_opt_sec = time.perf_counter() - t3
            opt_results = [
                verify_optimize_response(
                    label=remote_label,
                    elapsed_sec=remote_opt_sec,
                    request=opt_req,
                    response=remote_opt_resp,
                )
            ]

            if not args.skip_local_baseline:
                t4 = time.perf_counter()
                local_opt_resp = local_backend.run_optimize(opt_req)
                local_opt_sec = time.perf_counter() - t4
                opt_results.append(
                    verify_optimize_response(
                        label="local_cpu",
                        elapsed_sec=local_opt_sec,
                        request=opt_req,
                        response=local_opt_resp,
                    )
                )
            _print_optimize_comparison(opt_results)

    except (
        ComputeBackendUnavailableError,
        ColabWorkerError,
        ComputeBackendError,
        httpx.HTTPError,
        OSError,
        ValueError,
    ) as exc:
        _print_troubleshooting(exc, url=url)
        return 1

    # Verify all hard invariants across tested backends
    invariant_failures: list[str] = []
    if health_resp.status.lower() != "ok":
        invariant_failures.append(f"Unexpected /health status: {health_resp.status!r}")
    for opt_res in opt_results:
        if len(opt_res.response.candidates) != _N_CANDIDATES:
            invariant_failures.append(
                f"{opt_res.label}: expected {_N_CANDIDATES} candidates, "
                f"got {len(opt_res.response.candidates)}"
            )
        if opt_res.simplex_violations > 0:
            invariant_failures.append(
                f"{opt_res.label}: {opt_res.simplex_violations} candidate(s) violated 100% simplex"
            )
        if opt_res.forbidden_pair_violations > 0:
            invariant_failures.append(
                f"{opt_res.label}: {opt_res.forbidden_pair_violations} forbidden-pair violation(s)"
            )

    if invariant_failures:
        print("\n[FAIL] Нарушены доменные инварианты / Invariant failures:", file=sys.stderr)
        for item in invariant_failures:
            print(f"  - {item}", file=sys.stderr)
        return 1

    print(
        "\n[OK] Все 3 проверки пройдены успешно "
        "(GET /health, retrotest, optimize: 100% simplex & 0 forbidden-pair violations)."
    )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint."""
    _configure_stdout()
    args = parse_args(argv)
    return run_check(args)


if __name__ == "__main__":
    raise SystemExit(main())
