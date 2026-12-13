"""Native Windows CLI runner for Google Colab REST API v1beta authentication and GPU smoke tests.

Commands / flags:
- ``--login``: Interactive OAuth2 Desktop PKCE browser login saving credentials outside Git
  at ``%USERPROFILE%\\.config\\formsynth-colab\\token.json`` (or ``COLAB_OAUTH_TOKEN_PATH``).
- ``--use-gcloud``: Import an active ``gcloud auth print-access-token`` token into the external
  token store.
- ``--import-token``: Prompt securely (via ``getpass``) or read from ``COLAB_ACCESS_TOKEN`` to
  save a bearer token into the external token store without echoing it.
- ``--check-token``: Inspect token availability, scope, and expiry (strictly redacted; never
  prints raw credentials).
- ``--smoke-gpu``: Provision a real Colab GPU runtime via ``managed_runtime``, execute
  ``nvidia-smi`` and ``torch.cuda.is_available()``, and guarantee ``delete_runtime`` in ``finally``.
"""

from __future__ import annotations

import argparse
import getpass
import json
import os
import sys
import time
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from ml_core.compute.colab_api import (  # noqa: E402
    COLAB_API_BASE_URL,
    COLAB_HOSTED_MCP_URL,
    COLAB_OAUTH_SCOPE,
    ColabApiClient,
    ColabOAuthToken,
    ColabRuntimeSpec,
    import_gcloud_access_token,
    load_stored_token,
    redact_sensitive_text,
    resolve_token_path,
    run_oauth_pkce_login,
    save_stored_token,
)
from ml_core.contracts.errors import ColabWorkerError, ComputeBackendError  # noqa: E402

_GPU_SMOKE_CODE = """
import json, subprocess, torch
smi = subprocess.run(
    ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
    capture_output=True,
    text=True,
    check=False,
)
has_cuda = bool(torch.cuda.is_available())
gpu_name = str(torch.cuda.get_device_properties(0).name) if has_cuda else None
vram_gb = (
    round(float(torch.cuda.get_device_properties(0).total_memory) / (1024.0 ** 3), 2)
    if has_cuda
    else None
)
print("FORMSYNTH_SMOKE_GPU_RESULT=" + json.dumps({
    "cuda_available": has_cuda,
    "gpu_name": gpu_name,
    "vram_gb": vram_gb,
    "nvidia_smi": smi.stdout.strip(),
    "nvidia_smi_rc": smi.returncode,
}))
"""


def _configure_stdout() -> None:
    reconfigure = getattr(sys.stdout, "reconfigure", None)
    if callable(reconfigure):
        reconfigure(encoding="utf-8", errors="replace")
    err_reconfigure = getattr(sys.stderr, "reconfigure", None)
    if callable(err_reconfigure):
        err_reconfigure(encoding="utf-8", errors="replace")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for colab_api_runner.py."""
    parser = argparse.ArgumentParser(
        description=(
            "FormSynth Windows CLI for Google Colab REST API v1beta "
            f"({COLAB_API_BASE_URL}) and Hosted MCP ({COLAB_HOSTED_MCP_URL})."
        )
    )
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument(
        "--login",
        action="store_true",
        help="Run interactive Google OAuth2 Desktop PKCE login in the system browser.",
    )
    action.add_argument(
        "--use-gcloud",
        action="store_true",
        help="Import bearer token from `gcloud auth print-access-token` and save outside repo.",
    )
    action.add_argument(
        "--import-token",
        action="store_true",
        help="Securely prompt for (or import from COLAB_ACCESS_TOKEN) a Colab OAuth token.",
    )
    action.add_argument(
        "--check-token",
        action="store_true",
        help="Verify stored Colab OAuth token metadata and expiry (never prints raw token).",
    )
    action.add_argument(
        "--smoke-gpu",
        action="store_true",
        help="Provision Colab GPU runtime, run nvidia-smi + torch.cuda check, and delete runtime.",
    )

    parser.add_argument(
        "--token-path",
        type=Path,
        default=None,
        help=(
            "External token JSON file path outside the repository "
            "(default: %USERPROFILE%\\.config\\formsynth-colab\\token.json or "
            "COLAB_OAUTH_TOKEN_PATH)."
        ),
    )
    parser.add_argument(
        "--client-id",
        default=None,
        help="Google OAuth2 Desktop Client ID (default: COLAB_OAUTH_CLIENT_ID env var).",
    )
    parser.add_argument(
        "--client-secret",
        default=None,
        help="Optional Google OAuth2 Client Secret (default: COLAB_OAUTH_CLIENT_SECRET env var).",
    )
    parser.add_argument(
        "--accelerator",
        choices=["T4", "L4"],
        default="T4",
        help="GPU accelerator for --smoke-gpu (default: T4).",
    )
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Print OAuth2 authorization URL instead of launching the system browser.",
    )
    return parser.parse_args(argv)


def _handle_login(args: argparse.Namespace) -> int:
    token_path = resolve_token_path(args.token_path)
    client_id = (args.client_id or os.getenv("COLAB_OAUTH_CLIENT_ID", "")).strip()
    client_secret = (args.client_secret or os.getenv("COLAB_OAUTH_CLIENT_SECRET", "")).strip()

    if not client_id:
        print(
            "[SETUP REQUIRED] COLAB_OAUTH_CLIENT_ID is not set.\n"
            "Чтобы выполнить интерактивный OAuth2 PKCE вход:\n"
            "  1. Создайте OAuth 2.0 Client ID (тип 'Desktop app') в Google Cloud Console.\n"
            "  2. Задайте переменную окружения:\n"
            "     $env:COLAB_OAUTH_CLIENT_ID = '<your-desktop-client-id>'\n"
            "  3. Повторите запуск:\n"
            "     .venv\\Scripts\\python.exe scripts/colab_api_runner.py --login\n\n"
            "Альтернативные способы (без создания OAuth Client ID):\n"
            "  - Через gcloud CLI (с scope colaboratory):\n"
            "    .venv\\Scripts\\python.exe scripts/colab_api_runner.py --use-gcloud\n"
            "  - Импорт готового OAuth access token через интерактивный скрытый ввод:\n"
            "    .venv\\Scripts\\python.exe scripts/colab_api_runner.py --import-token\n"
            f"Токен будет сохранён строго вне Git-репозитория: {token_path}",
            file=sys.stderr,
        )
        return 2

    token, saved_path = run_oauth_pkce_login(
        client_id=client_id,
        client_secret=client_secret or None,
        token_path=token_path,
        open_browser=not args.no_browser,
    )
    print(f"[OK] Colab OAuth2 token saved outside repository: {saved_path}")
    print(json.dumps(token.redacted_summary(), indent=2))
    return 0


def _handle_use_gcloud(args: argparse.Namespace) -> int:
    token, saved_path = import_gcloud_access_token(token_path=args.token_path)
    print(f"[OK] Imported gcloud access token to: {saved_path}")
    print(json.dumps(token.redacted_summary(), indent=2))
    return 0


def _handle_import_token(args: argparse.Namespace) -> int:
    token_path = resolve_token_path(args.token_path)
    raw = os.getenv("COLAB_ACCESS_TOKEN", "").strip()
    if not raw:
        raw = getpass.getpass("Paste Google Colab OAuth2 access token (input hidden): ").strip()
    if not raw:
        print("[ERROR] Empty token provided; nothing was saved.", file=sys.stderr)
        return 2

    token = ColabOAuthToken(
        access_token=raw,
        token_type="Bearer",
        scope=COLAB_OAUTH_SCOPE,
        expires_at=datetime.now(UTC) + timedelta(minutes=55),
    )
    saved_path = save_stored_token(token, token_path)
    print(f"[OK] Saved Colab OAuth2 token outside repository: {saved_path}")
    print(json.dumps(token.redacted_summary(), indent=2))
    return 0


def _handle_check_token(args: argparse.Namespace) -> int:
    token_path = resolve_token_path(args.token_path)
    env_active = bool(os.getenv("COLAB_ACCESS_TOKEN", "").strip())
    token = load_stored_token(token_path)

    if token is None:
        print(
            f"[MISSING] No Colab OAuth2 token configured.\n"
            f"  Expected external path: {token_path}\n"
            f"  Env COLAB_ACCESS_TOKEN: not set\n"
            "Run `python scripts/colab_api_runner.py --login` "
            "(or `--use-gcloud` / `--import-token`)."
        )
        return 1

    summary = token.redacted_summary()
    summary["source"] = "env:COLAB_ACCESS_TOKEN" if env_active else str(token_path)
    summary["api_base_url"] = COLAB_API_BASE_URL
    summary["hosted_mcp_url"] = COLAB_HOSTED_MCP_URL
    print("[OK] Colab OAuth2 token metadata (redacted):")
    print(json.dumps(summary, indent=2))
    return 0 if not token.is_expired() else 1


def _handle_smoke_gpu(args: argparse.Namespace) -> int:
    spec = ColabRuntimeSpec(variant="VARIANT_GPU", accelerator=args.accelerator)
    client = ColabApiClient(token_path=args.token_path)
    t0 = time.perf_counter()
    try:
        specs = client.list_runtime_specs()
        print(f"[INFO] Colab API reachable: {len(specs)} runtime spec(s) listed.")
        print(
            f"[INFO] Provisioning Colab GPU runtime ({spec.variant} / {spec.accelerator}) "
            "with guaranteed cleanup..."
        )
        with client.managed_runtime(spec) as handle:
            print(f"[INFO] Runtime active: name={handle.name}, state={handle.state}")
            stdout, stderr = client.execute_python_on_runtime(
                handle,
                _GPU_SMOKE_CODE,
                timeout_s=120.0,
            )
            elapsed = time.perf_counter() - t0
            safe_stdout = redact_sensitive_text(stdout, secrets=(handle.connection_info.token,))
            safe_stderr = redact_sensitive_text(stderr, secrets=(handle.connection_info.token,))
            if safe_stdout.strip():
                print(safe_stdout.strip())
            if safe_stderr.strip():
                print("[STDERR]", safe_stderr.strip(), file=sys.stderr)
            if "FORMSYNTH_SMOKE_GPU_RESULT=" not in safe_stdout:
                print(
                    "[FAIL] Smoke GPU probe did not produce expected result marker.",
                    file=sys.stderr,
                )
                return 1
            print(
                f"[OK] Colab GPU smoke test completed in {elapsed:.1f}s "
                "(runtime will be deleted)."
            )
            return 0
    finally:
        client.close()


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint."""
    _configure_stdout()
    args = parse_args(argv)
    try:
        if args.login:
            return _handle_login(args)
        if args.use_gcloud:
            return _handle_use_gcloud(args)
        if args.import_token:
            return _handle_import_token(args)
        if args.check_token:
            return _handle_check_token(args)
        if args.smoke_gpu:
            return _handle_smoke_gpu(args)
    except (ValueError, TimeoutError, ColabWorkerError, ComputeBackendError) as exc:
        print(f"[ERROR] {redact_sensitive_text(str(exc))}", file=sys.stderr)
        return 1
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
