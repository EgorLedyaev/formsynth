"""Native Windows Google Colab REST API v1beta client and ComputeBackend.

Provides a strictly-typed, zero-torch-import client for Google Colab's REST API
``v1beta`` (``https://colaboratory.googleapis.com/v1beta``) with:

- OAuth2 PKCE Desktop flow (loopback ``127.0.0.1``) and ``gcloud`` token import,
  persisting credentials strictly outside the Git repository at
  ``%USERPROFILE%\\.config\\formsynth-colab\\token.json`` (or ``COLAB_OAUTH_TOKEN_PATH``).
- Runtime lifecycle management (``list_runtime_specs``, ``create_runtime``,
  ``delete_runtime``, and ``managed_runtime`` context manager that ALWAYS calls
  ``delete_runtime`` inside ``finally`` so GPU VMs are never leaked).
- Jupyter kernel execution over Colab Runtime Proxy REST + WebSocket channels
  (``httpx`` + ``websockets.sync.client``).
- Security and privacy guards: ``redact_sensitive_text`` and
  ``validate_no_pii_in_payload``.
- ``ColabApiComputeBackend(ComputeBackend)`` running ``TabPFN v2`` + ``BoTorch``
  remotely on a shared managed Colab GPU runtime with guaranteed cleanup.

CRITICAL INVARIANT: This module MUST NEVER import ``torch`` or ``torch.cuda``.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import logging
import os
import re
import secrets
import subprocess
import tarfile
import threading
import urllib.parse
import uuid
import webbrowser
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager, suppress
from datetime import UTC, datetime, timedelta
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any, Literal

import httpx
from pydantic import BaseModel, ConfigDict, Field, field_validator

from ml_core.contracts.compute_backend import ComputeBackend
from ml_core.contracts.errors import (
    ColabWorkerError,
    ComputeBackendUnavailableError,
)
from ml_core.schemas.common import ComputeBackendType, WorkerHealthResponse
from ml_core.schemas.formulation import (
    OptimizeRequest,
    OptimizeResponse,
    RetrotestRequest,
    RetrotestResponse,
)
from ml_core.schemas.molecules import MoleculeGenerateRequest, MoleculeGenerateResponse

logger = logging.getLogger(__name__)

COLAB_API_BASE_URL = "https://colaboratory.googleapis.com/v1beta"
COLAB_OAUTH_SCOPE = "https://www.googleapis.com/auth/colaboratory"
COLAB_HOSTED_MCP_URL = "https://colaboratory.googleapis.com/mcp"
GOOGLE_OAUTH_AUTH_URL = "https://accounts.google.com/o/oauth2/v2/auth"
GOOGLE_OAUTH_TOKEN_URL = "https://oauth2.googleapis.com/token"

DEFAULT_COLAB_TOKEN_PATH: Path = Path.home() / ".config" / "formsynth-colab" / "token.json"

COLAB_API_RETROTEST_MODEL_VERSION = "colab-api-tabpfn-catboost-mapie-v1"
COLAB_API_OPT_MODEL_VERSION = "colab-api-botorch-qnehvi-tabpfn-mapie-v1"
COLAB_API_MOLECULES_MODEL_VERSION = "local-cpu-rdkit-brics-esol-catboost-mapie-v1"

_JSON_RESULT_BEGIN = "__FORMSYNTH_COLAB_JSON_BEGIN__"
_JSON_RESULT_END = "__FORMSYNTH_COLAB_JSON_END__"
_DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[2]

FORBIDDEN_PII_AND_SECRET_KEYS: frozenset[str] = frozenset(
    {
        "tenant_id",
        "tenant_name",
        "tenant_secret",
        "organization",
        "organization_name",
        "company_name",
        "user_id",
        "user_email",
        "email",
        "phone",
        "full_name",
        "author_name",
        "operator_name",
        "pii",
        "password",
        "passwd",
        "authorization",
        "access_token",
        "refresh_token",
        "client_secret",
        "api_key",
        "secret_key",
        "bearer_token",
        "proxy_token",
        "x-colab-runtime-proxy-token",
    }
)

_YA29_TOKEN_RE = re.compile(r"ya29\.[A-Za-z0-9._\-]+")
_GOOGLE_REFRESH_TOKEN_RE = re.compile(r"1//[A-Za-z0-9._\-]+")
_BEARER_HEADER_RE = re.compile(r"(?i)(\bBearer\s+)[^\s\"',;\}]+")
_PROXY_HEADER_RE = re.compile(
    r"(?i)(X-Colab-Runtime-Proxy-Token[\"']?\s*[:=]\s*[\"']?)[^\s\"',;\}]+",
)
_JSON_SECRET_FIELD_RE = re.compile(
    r"(?i)(\"(?:access_token|refresh_token|client_secret|proxy_token|token|authorization|password)\""
    r"\s*:\s*\")[^\"]+(\")",
)
_EMAIL_VALUE_RE = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")


class ColabRuntimeSpec(BaseModel):
    """Specification for provisioning a Google Colab REST API v1beta runtime."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    variant: Literal["VARIANT_GPU", "VARIANT_CPU", "VARIANT_TPU"] = "VARIANT_GPU"
    accelerator: str = "T4"
    shape: str = "SHAPE_STANDARD"

    @field_validator("accelerator", "shape")
    @classmethod
    def _strip_fields(cls, value: str) -> str:
        return value.strip()


class ColabConnectionInfo(BaseModel):
    """Runtime proxy connection details returned by Colab REST API v1beta."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    url: str = Field(min_length=1)
    token: str = Field(min_length=1)
    expire_time: datetime | None = None

    @field_validator("url")
    @classmethod
    def _validate_url(cls, value: str) -> str:
        cleaned = value.strip().rstrip("/")
        if not (cleaned.startswith("https://") or cleaned.startswith("http://")):
            raise ValueError(
                f"ColabConnectionInfo.url must start with http:// or https:// (got {value!r})."
            )
        return cleaned

    @field_validator("token")
    @classmethod
    def _validate_token(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("ColabConnectionInfo.token must be non-empty.")
        return cleaned

    def is_expired(self, now: datetime | None = None) -> bool:
        """Return True if the proxy token expire_time is in the past (UTC)."""
        if self.expire_time is None:
            return False
        current = now if now is not None else datetime.now(UTC)
        if current.tzinfo is None:
            current = current.replace(tzinfo=UTC)
        expires = (
            self.expire_time
            if self.expire_time.tzinfo is not None
            else self.expire_time.replace(tzinfo=UTC)
        )
        return current >= expires

    def proxy_headers(self) -> dict[str, str]:
        """Return HTTP/WebSocket headers authenticating to the Colab Runtime Proxy."""
        return {"X-Colab-Runtime-Proxy-Token": self.token}

    def jupyter_ws_url(self, kernel_id: str) -> str:
        """Build the Jupyter channels WebSocket URL for the given kernel ID."""
        cleaned_kernel_id = kernel_id.strip()
        if not cleaned_kernel_id:
            raise ValueError("kernel_id must be a non-empty string.")
        if self.url.startswith("https://"):
            ws_base = "wss://" + self.url[len("https://") :]
        elif self.url.startswith("http://"):
            ws_base = "ws://" + self.url[len("http://") :]
        else:
            raise ValueError(f"Unsupported runtime proxy URL scheme: {self.url!r}")
        encoded_kernel_id = urllib.parse.quote(cleaned_kernel_id, safe="")
        return f"{ws_base}/api/kernels/{encoded_kernel_id}/channels"

    def __repr__(self) -> str:
        return (
            f"ColabConnectionInfo(url={self.url!r}, token='<REDACTED>', "
            f"expire_time={self.expire_time!r})"
        )

    def __str__(self) -> str:
        return self.__repr__()


class ColabRuntimeHandle(BaseModel):
    """Handle representing an active Google Colab runtime instance."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(min_length=1)
    state: str = Field(min_length=1)
    connection_info: ColabConnectionInfo


class ColabOAuthToken(BaseModel):
    """Stored Google OAuth2 token for Colab REST API v1beta."""

    model_config = ConfigDict(extra="ignore", frozen=True)

    access_token: str = Field(min_length=1)
    token_type: str = "Bearer"
    scope: str = COLAB_OAUTH_SCOPE
    refresh_token: str | None = None
    expires_at: datetime | None = None
    client_id: str | None = None

    def is_expired(self, now: datetime | None = None, *, skew_seconds: float = 60.0) -> bool:
        """Return True when the OAuth2 access token is expired or within skew_seconds."""
        if self.expires_at is None:
            return False
        current = now if now is not None else datetime.now(UTC)
        if current.tzinfo is None:
            current = current.replace(tzinfo=UTC)
        expires = (
            self.expires_at
            if self.expires_at.tzinfo is not None
            else self.expires_at.replace(tzinfo=UTC)
        )
        return current >= (expires - timedelta(seconds=skew_seconds))

    def redacted_summary(self) -> dict[str, object]:
        """Return safe non-secret token metadata suitable for CLI/log output."""
        return {
            "token_type": self.token_type,
            "scope": self.scope,
            "has_access_token": bool(self.access_token),
            "access_token_length": len(self.access_token),
            "has_refresh_token": bool(self.refresh_token),
            "expires_at": self.expires_at.isoformat() if self.expires_at is not None else None,
            "is_expired": self.is_expired(),
        }

    def __repr__(self) -> str:
        return (
            f"ColabOAuthToken(token_type={self.token_type!r}, scope={self.scope!r}, "
            f"access_token='<REDACTED>', has_refresh_token={bool(self.refresh_token)}, "
            f"expires_at={self.expires_at!r})"
        )

    def __str__(self) -> str:
        return self.__repr__()


def build_create_runtime_payload(spec: ColabRuntimeSpec) -> dict[str, object]:
    """Build the JSON request body for ``POST /v1beta/runtimes``.

    Google Colaboratory REST API v1beta expects a ``Runtime`` resource wrapping
    the hardware key inside ``runtimeSpec`` (matching ``key`` from ``GET /v1beta/runtimespecs``).
    """
    accelerator = (
        "NONE"
        if spec.variant == "VARIANT_CPU"
        else (spec.accelerator.strip() or "T4")
    )
    return {
        "runtimeSpec": {
            "variant": spec.variant,
            "accelerator": accelerator,
            "shape": spec.shape,
        }
    }


def _parse_iso_datetime(raw: object) -> datetime | None:
    if raw is None:
        return None
    if isinstance(raw, datetime):
        return raw if raw.tzinfo is not None else raw.replace(tzinfo=UTC)
    if not isinstance(raw, str):
        raise ValueError(f"Expected ISO-8601 timestamp string for expireTime, got {type(raw)}.")
    text = raw.strip()
    if not text:
        return None
    normalized = text[:-1] + "+00:00" if text.endswith("Z") else text
    # Truncate RFC3339 sub-microsecond fractional digits (e.g. 9-digit nanoseconds).
    normalized = re.sub(r"(\.\d{6})\d+", r"\1", normalized)
    try:
        parsed = datetime.fromisoformat(normalized)
    except ValueError as exc:
        raise ValueError(f"Invalid ISO-8601 expireTime value: {raw!r}") from exc
    return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=UTC)


def parse_runtime_response(payload: Mapping[str, object]) -> ColabRuntimeHandle:
    """Parse a Google Colab REST API v1beta runtime JSON payload into ``ColabRuntimeHandle``.

    Supports direct runtime objects (with optional ``state`` field, matching live v1beta responses)
    as well as Long-Running Operation envelopes containing a nested ``response`` object.
    Raises ``ValueError`` on malformed input.
    """
    if not isinstance(payload, Mapping):
        raise ValueError("Runtime response payload must be a JSON object.")

    source: Mapping[str, object] = payload
    nested_response = payload.get("response")
    if isinstance(nested_response, Mapping) and (
        "connectionInfo" in nested_response or "connection_info" in nested_response
    ):
        source = nested_response

    raw_name = source.get("name")
    if not isinstance(raw_name, str) or not raw_name.strip():
        raise ValueError("Runtime response is missing required non-empty 'name' field.")

    raw_state = source.get("state")
    if raw_state is None:
        resolved_state = "ACTIVE"
    elif isinstance(raw_state, str) and raw_state.strip():
        resolved_state = raw_state.strip()
    else:
        raise ValueError("Runtime response has invalid 'state' field.")

    raw_conn = source.get("connectionInfo")
    if raw_conn is None:
        raw_conn = source.get("connection_info")
    if not isinstance(raw_conn, Mapping):
        raise ValueError("Runtime response is missing required 'connectionInfo' object.")

    raw_url = raw_conn.get("url")
    raw_token = raw_conn.get("token")
    if not isinstance(raw_url, str) or not raw_url.strip():
        raise ValueError("Runtime connectionInfo is missing required non-empty 'url'.")
    if not isinstance(raw_token, str) or not raw_token.strip():
        raise ValueError("Runtime connectionInfo is missing required non-empty 'token'.")

    raw_expire = raw_conn.get("expireTime")
    if raw_expire is None:
        raw_expire = raw_conn.get("expire_time")
    expire_time = _parse_iso_datetime(raw_expire)

    conn_info = ColabConnectionInfo(
        url=raw_url,
        token=raw_token,
        expire_time=expire_time,
    )
    return ColabRuntimeHandle(
        name=raw_name.strip(),
        state=resolved_state,
        connection_info=conn_info,
    )


def build_jupyter_execute_message(
    code: str,
    msg_id: str,
    session_id: str,
) -> dict[str, object]:
    """Build a Jupyter Wire Protocol v5.3 ``execute_request`` message dictionary."""
    if not msg_id.strip():
        raise ValueError("msg_id must be non-empty.")
    if not session_id.strip():
        raise ValueError("session_id must be non-empty.")
    return {
        "channel": "shell",
        "header": {
            "msg_id": msg_id,
            "username": "formsynth",
            "session": session_id,
            "msg_type": "execute_request",
            "version": "5.3",
            "date": datetime.now(UTC).isoformat(),
        },
        "parent_header": {},
        "metadata": {},
        "content": {
            "code": code,
            "silent": False,
            "store_history": False,
            "user_expressions": {},
            "allow_stdin": False,
            "stop_on_error": True,
        },
        "buffers": [],
    }


def redact_sensitive_text(text: str, secrets: Sequence[str] = ()) -> str:
    """Strip OAuth tokens, Bearer headers, proxy tokens, and explicit secrets from text."""
    redacted = text
    for secret in sorted((s for s in secrets if s), key=len, reverse=True):
        redacted = redacted.replace(secret, "[REDACTED]")
    redacted = _YA29_TOKEN_RE.sub("[REDACTED_OAUTH_TOKEN]", redacted)
    redacted = _GOOGLE_REFRESH_TOKEN_RE.sub("[REDACTED_REFRESH_TOKEN]", redacted)
    redacted = _BEARER_HEADER_RE.sub(r"\1[REDACTED]", redacted)
    redacted = _PROXY_HEADER_RE.sub(r"\1[REDACTED]", redacted)
    redacted = _JSON_SECRET_FIELD_RE.sub(r"\1[REDACTED]\2", redacted)
    return redacted


def validate_no_pii_in_payload(payload: dict[str, object]) -> list[str]:
    """Recursively verify that an outgoing payload contains no forbidden PII or secret fields.

    Returns a list of violation descriptions; an empty list indicates a clean payload.
    """
    violations: list[str] = []

    def _walk(node: object, path: str) -> None:
        if isinstance(node, Mapping):
            for key, value in node.items():
                key_str = str(key)
                normalized = key_str.strip().lower()
                child_path = f"{path}.{key_str}"
                if normalized in FORBIDDEN_PII_AND_SECRET_KEYS:
                    violations.append(
                        f"Forbidden PII/secret key '{key_str}' detected at {child_path}"
                    )
                _walk(value, child_path)
        elif isinstance(node, list):
            for idx, item in enumerate(node):
                _walk(item, f"{path}[{idx}]")
        elif isinstance(node, str):
            if _YA29_TOKEN_RE.search(node) or _GOOGLE_REFRESH_TOKEN_RE.search(node):
                violations.append(f"OAuth token pattern detected in value at {path}")
            elif _BEARER_HEADER_RE.search(node):
                violations.append(f"Bearer credential detected in value at {path}")
            elif _EMAIL_VALUE_RE.search(node):
                violations.append(f"Email address PII pattern detected in value at {path}")

    _walk(payload, "$")
    return violations


def validate_token_path_outside_repo(
    path: Path | str,
    *,
    repo_root: Path | None = None,
) -> Path:
    """Resolve token path and raise ``ValueError`` if it resides inside the Git repository."""
    candidate = Path(path).expanduser().resolve()
    root = (repo_root if repo_root is not None else _DEFAULT_REPO_ROOT).resolve()
    try:
        inside_repo = candidate.is_relative_to(root)
    except ValueError:
        inside_repo = False
    if inside_repo:
        raise ValueError(
            "Security violation: Colab OAuth token path must be stored outside the Git "
            f"repository (got '{candidate}', repository root '{root}'). "
            f"Use default '{DEFAULT_COLAB_TOKEN_PATH}' or another user-config path."
        )
    return candidate


def resolve_token_path(
    token_path: Path | str | None = None,
    *,
    repo_root: Path | None = None,
) -> Path:
    """Resolve and validate the Colab OAuth token file path outside the repository."""
    raw: Path | str
    if token_path is not None:
        raw = token_path
    else:
        env_path = os.getenv("COLAB_OAUTH_TOKEN_PATH", "").strip()
        raw = env_path if env_path else DEFAULT_COLAB_TOKEN_PATH
    return validate_token_path_outside_repo(raw, repo_root=repo_root)


def load_stored_token(
    token_path: Path | str | None = None,
    *,
    repo_root: Path | None = None,
) -> ColabOAuthToken | None:
    """Load OAuth token from ``COLAB_ACCESS_TOKEN`` env var or external JSON token file."""
    env_token = os.getenv("COLAB_ACCESS_TOKEN", "").strip()
    if env_token:
        return ColabOAuthToken(access_token=env_token, scope=COLAB_OAUTH_SCOPE)

    resolved = resolve_token_path(token_path, repo_root=repo_root)
    if not resolved.exists():
        return None
    raw_data = json.loads(resolved.read_text(encoding="utf-8"))
    if not isinstance(raw_data, dict):
        raise ValueError(f"Token file '{resolved}' must contain a JSON object.")
    return ColabOAuthToken.model_validate(raw_data)


def save_stored_token(
    token: ColabOAuthToken,
    token_path: Path | str | None = None,
    *,
    repo_root: Path | None = None,
) -> Path:
    """Persist OAuth2 token strictly outside the Git repository."""
    resolved = resolve_token_path(token_path, repo_root=repo_root)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    payload = token.model_dump(mode="json")
    resolved.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    with suppress(OSError):
        # Windows ACLs handle user profile isolation; ignore POSIX chmod limitations.
        os.chmod(resolved, 0o600)
    return resolved


def generate_pkce_pair() -> tuple[str, str]:
    """Generate an RFC 7636 PKCE ``(code_verifier, code_challenge)`` S256 pair."""
    verifier = base64.urlsafe_b64encode(secrets.token_bytes(32)).rstrip(b"=").decode("ascii")
    digest = hashlib.sha256(verifier.encode("ascii")).digest()
    challenge = base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")
    return verifier, challenge


def build_oauth_authorize_url(
    *,
    client_id: str,
    redirect_uri: str,
    code_challenge: str,
    state: str,
    scope: str = COLAB_OAUTH_SCOPE,
) -> str:
    """Build the Google OAuth2 authorization URL for desktop PKCE login."""
    if not client_id.strip():
        raise ValueError("client_id must be non-empty for Google OAuth2 PKCE login.")
    params = {
        "client_id": client_id.strip(),
        "redirect_uri": redirect_uri,
        "response_type": "code",
        "scope": scope,
        "access_type": "offline",
        "prompt": "consent",
        "code_challenge": code_challenge,
        "code_challenge_method": "S256",
        "state": state,
    }
    return f"{GOOGLE_OAUTH_AUTH_URL}?{urllib.parse.urlencode(params)}"


def refresh_oauth_token(
    token: ColabOAuthToken,
    *,
    client_id: str | None = None,
    client_secret: str | None = None,
    timeout_s: float = 30.0,
) -> ColabOAuthToken:
    """Refresh an expired OAuth2 access token using its saved ``refresh_token``."""
    if not token.refresh_token:
        raise ComputeBackendUnavailableError(
            "Colab OAuth access token is expired and has no refresh_token. "
            "Run `python scripts/colab_api_runner.py --login` to re-authenticate."
        )
    resolved_client_id = (
        client_id or token.client_id or os.getenv("COLAB_OAUTH_CLIENT_ID") or ""
    ).strip()
    if not resolved_client_id:
        raise ComputeBackendUnavailableError(
            "COLAB_OAUTH_CLIENT_ID is required to refresh an expired Colab OAuth token."
        )
    resolved_secret = (
        client_secret if client_secret is not None else os.getenv("COLAB_OAUTH_CLIENT_SECRET", "")
    ).strip()

    form: dict[str, str] = {
        "grant_type": "refresh_token",
        "refresh_token": token.refresh_token,
        "client_id": resolved_client_id,
    }
    if resolved_secret:
        form["client_secret"] = resolved_secret

    try:
        response = httpx.post(GOOGLE_OAUTH_TOKEN_URL, data=form, timeout=timeout_s)
    except httpx.HTTPError as exc:
        raise ColabWorkerError(
            redact_sensitive_text(
                f"Failed to refresh Colab OAuth token: {exc}",
                secrets=(token.refresh_token, resolved_secret),
            )
        ) from exc

    if response.status_code >= 400:
        detail = redact_sensitive_text(
            response.text[:400],
            secrets=(token.refresh_token, resolved_secret),
        )
        raise ColabWorkerError(
            f"Google OAuth token refresh failed with HTTP {response.status_code}: {detail}",
            status_code=response.status_code,
        )

    data = response.json()
    expires_in = data.get("expires_in")
    expires_at = (
        datetime.now(UTC) + timedelta(seconds=float(expires_in))
        if isinstance(expires_in, (int, float))
        else None
    )
    return ColabOAuthToken(
        access_token=str(data["access_token"]),
        token_type=str(data.get("token_type", "Bearer")),
        scope=str(data.get("scope", token.scope)),
        refresh_token=str(data.get("refresh_token") or token.refresh_token),
        expires_at=expires_at,
        client_id=resolved_client_id,
    )


def run_oauth_pkce_login(
    *,
    client_id: str,
    client_secret: str | None = None,
    token_path: Path | str | None = None,
    open_browser: bool = True,
    timeout_s: float = 180.0,
) -> tuple[ColabOAuthToken, Path]:
    """Run an interactive Google OAuth2 Desktop PKCE login over localhost loopback."""
    resolved_path = resolve_token_path(token_path)
    verifier, challenge = generate_pkce_pair()
    expected_state = secrets.token_urlsafe(24)

    callback_result: dict[str, str] = {}
    callback_event = threading.Event()

    class _OAuthCallbackHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path != "/callback":
                self.send_response(404)
                self.end_headers()
                return
            query = urllib.parse.parse_qs(parsed.query)
            if "error" in query:
                callback_result["error"] = query["error"][0]
            if "code" in query:
                callback_result["code"] = query["code"][0]
            if "state" in query:
                callback_result["state"] = query["state"][0]
            callback_event.set()
            body = (
                b"<html><body><h2>FormSynth Colab OAuth2 complete</h2>"
                b"<p>You may close this browser tab and return to the terminal.</p>"
                b"</body></html>"
            )
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

    server = HTTPServer(("127.0.0.1", 0), _OAuthCallbackHandler)
    port = int(server.server_address[1])
    redirect_uri = f"http://127.0.0.1:{port}/callback"
    auth_url = build_oauth_authorize_url(
        client_id=client_id,
        redirect_uri=redirect_uri,
        code_challenge=challenge,
        state=expected_state,
    )

    server_thread = threading.Thread(target=server.serve_forever, daemon=True)
    server_thread.start()
    try:
        if open_browser:
            webbrowser.open(auth_url)
        else:
            logger.info("Open this URL in your browser to authorize Colab: %s", auth_url)

        if not callback_event.wait(timeout=timeout_s):
            raise TimeoutError(
                f"Timed out after {timeout_s:.0f}s waiting for Google OAuth2 browser callback."
            )
    finally:
        server.shutdown()
        server.server_close()

    if "error" in callback_result:
        raise ColabWorkerError(f"Google OAuth2 authorization failed: {callback_result['error']}")
    if callback_result.get("state") != expected_state:
        raise ColabWorkerError("Google OAuth2 state mismatch; aborting login.")
    auth_code = callback_result.get("code", "")
    if not auth_code:
        raise ColabWorkerError("Google OAuth2 callback did not include an authorization code.")

    form: dict[str, str] = {
        "grant_type": "authorization_code",
        "code": auth_code,
        "redirect_uri": redirect_uri,
        "client_id": client_id.strip(),
        "code_verifier": verifier,
    }
    cleaned_secret = (client_secret or "").strip()
    if cleaned_secret:
        form["client_secret"] = cleaned_secret

    response = httpx.post(GOOGLE_OAUTH_TOKEN_URL, data=form, timeout=30.0)
    if response.status_code >= 400:
        detail = redact_sensitive_text(
            response.text[:400],
            secrets=(verifier, auth_code, cleaned_secret),
        )
        raise ColabWorkerError(
            f"Google OAuth2 code exchange failed with HTTP {response.status_code}: {detail}",
            status_code=response.status_code,
        )

    data = response.json()
    expires_in = data.get("expires_in")
    expires_at = (
        datetime.now(UTC) + timedelta(seconds=float(expires_in))
        if isinstance(expires_in, (int, float))
        else None
    )
    token = ColabOAuthToken(
        access_token=str(data["access_token"]),
        token_type=str(data.get("token_type", "Bearer")),
        scope=str(data.get("scope", COLAB_OAUTH_SCOPE)),
        refresh_token=str(data["refresh_token"]) if data.get("refresh_token") else None,
        expires_at=expires_at,
        client_id=client_id.strip(),
    )
    saved = save_stored_token(token, resolved_path)
    return token, saved


def import_gcloud_access_token(
    *,
    token_path: Path | str | None = None,
) -> tuple[ColabOAuthToken, Path]:
    """Import a bearer token from ``gcloud auth print-access-token`` and save outside repo."""
    resolved_path = resolve_token_path(token_path)
    try:
        proc = subprocess.run(
            ["gcloud", "auth", "print-access-token"],
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        )
    except FileNotFoundError as exc:
        raise ComputeBackendUnavailableError(
            "gcloud CLI is not installed or not on PATH. Use --login or --import-token instead."
        ) from exc
    except subprocess.CalledProcessError as exc:
        err = redact_sensitive_text(exc.stderr.strip())
        raise ColabWorkerError(f"gcloud auth print-access-token failed: {err}") from exc

    raw_token = proc.stdout.strip()
    if not raw_token:
        raise ColabWorkerError("gcloud auth print-access-token returned an empty token.")

    token = ColabOAuthToken(
        access_token=raw_token,
        token_type="Bearer",
        scope=COLAB_OAUTH_SCOPE,
        expires_at=datetime.now(UTC) + timedelta(minutes=50),
    )
    saved = save_stored_token(token, resolved_path)
    return token, saved


def _normalize_runtime_resource_path(runtime_name: str) -> str:
    cleaned = runtime_name.strip().lstrip("/")
    if not cleaned:
        raise ValueError("runtime_name must be non-empty.")
    if cleaned.startswith("v1beta/"):
        cleaned = cleaned[len("v1beta/") :]
    return cleaned


class ColabApiClient:
    """Strictly-typed HTTP + WebSocket client for Google Colab REST API v1beta."""

    def __init__(
        self,
        *,
        access_token: str | None = None,
        token_path: Path | str | None = None,
        base_url: str = COLAB_API_BASE_URL,
        timeout_s: float = 60.0,
    ) -> None:
        self._explicit_access_token = access_token.strip() if access_token else None
        has_env_token = bool(os.getenv("COLAB_ACCESS_TOKEN", "").strip())
        self._token_path = (
            resolve_token_path(token_path)
            if self._explicit_access_token is None and not has_env_token
            else (validate_token_path_outside_repo(token_path) if token_path is not None else None)
        )
        self._base_url = base_url.strip().rstrip("/")
        self._timeout_s = timeout_s
        self._http = httpx.Client(timeout=timeout_s)
        self._cached_token: ColabOAuthToken | None = None

    def close(self) -> None:
        """Close the underlying synchronous HTTP client."""
        self._http.close()

    def _get_bearer_token(self) -> str:
        if self._explicit_access_token:
            return self._explicit_access_token

        env_token = os.getenv("COLAB_ACCESS_TOKEN", "").strip()
        if env_token:
            return env_token

        if self._cached_token is None:
            self._cached_token = load_stored_token(self._token_path)

        if self._cached_token is None:
            raise ComputeBackendUnavailableError(
                "No Google Colab OAuth token found. Run "
                "`python scripts/colab_api_runner.py --login` or set COLAB_ACCESS_TOKEN."
            )

        if self._cached_token.is_expired():
            refreshed = refresh_oauth_token(self._cached_token)
            if self._token_path is not None:
                save_stored_token(refreshed, self._token_path)
            self._cached_token = refreshed

        return self._cached_token.access_token

    def _auth_headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self._get_bearer_token()}",
            "Accept": "application/json",
            "Content-Type": "application/json",
        }

    def _request_api_json(
        self,
        method: str,
        path: str,
        *,
        json_body: dict[str, object] | None = None,
        allow_404: bool = False,
    ) -> dict[str, object]:
        token = self._get_bearer_token()
        url = f"{self._base_url}/{path.lstrip('/')}"
        try:
            response = self._http.request(
                method=method,
                url=url,
                headers={
                    "Authorization": f"Bearer {token}",
                    "Accept": "application/json",
                    "Content-Type": "application/json",
                },
                json=json_body,
                timeout=self._timeout_s,
            )
        except httpx.HTTPError as exc:
            raise ColabWorkerError(
                redact_sensitive_text(
                    f"Colab REST API {method} /{path.lstrip('/')} failed: {exc}",
                    secrets=(token,),
                )
            ) from exc

        if allow_404 and response.status_code == 404:
            return {}

        if response.status_code >= 400:
            detail = redact_sensitive_text(response.text[:600], secrets=(token,))
            raise ColabWorkerError(
                f"Colab REST API {method} /{path.lstrip('/')} returned "
                f"HTTP {response.status_code}: {detail}",
                status_code=response.status_code,
            )

        if not response.content:
            return {}

        try:
            data = response.json()
        except ValueError as exc:
            raise ColabWorkerError(
                f"Colab REST API {method} /{path.lstrip('/')} returned non-JSON body.",
                status_code=response.status_code,
            ) from exc

        if not isinstance(data, dict):
            return {"items": data}
        return data

    def list_runtime_specs(self) -> list[dict[str, object]]:
        """List available Google Colab runtime specifications (``GET /v1beta/runtimespecs``)."""
        data = self._request_api_json("GET", "runtimespecs")
        raw_specs = data.get("runtimeSpecs")
        if raw_specs is None:
            raw_specs = data.get("runtime_specs")
        if raw_specs is None:
            raw_specs = data.get("items")
        if not isinstance(raw_specs, list):
            return []
        return [item for item in raw_specs if isinstance(item, dict)]

    def create_runtime(
        self,
        spec: ColabRuntimeSpec | None = None,
        *,
        poll_timeout_s: float = 180.0,
        poll_interval_s: float = 2.0,
    ) -> ColabRuntimeHandle:
        """Provision a Google Colab runtime via Hosted Colab MCP ``create_runtime``.

        Uses Google's synchronous Hosted Colab MCP ``create_runtime`` RPC (backed by
        ``POST /v1beta/runtimes``) so provisioning returns immediately when ready and
        surfaces ``FAILED_PRECONDITION`` / ``RESOURCE_EXHAUSTED`` without blind polling.
        """
        _ = poll_interval_s
        resolved_spec = spec if spec is not None else ColabRuntimeSpec()
        payload = build_create_runtime_payload(resolved_spec)
        data = self._call_mcp_tool(
            "create_runtime",
            {
                "runtime": payload,
                "requestId": str(uuid.uuid4()),
            },
            timeout_s=max(poll_timeout_s, 60.0),
        )
        try:
            return parse_runtime_response(data)
        except Exception:
            maybe_name = data.get("name")
            if isinstance(maybe_name, str) and "runtimes/" in maybe_name:
                with suppress(Exception):
                    self.delete_runtime(maybe_name)
            raise

    def delete_runtime(self, runtime_name: str) -> None:
        """Terminate and release a Google Colab runtime (``DELETE /v1beta/{runtime_name}``)."""
        resource_path = _normalize_runtime_resource_path(runtime_name)
        self._request_api_json("DELETE", resource_path, allow_404=True)

    @contextmanager
    def managed_runtime(
        self,
        spec: ColabRuntimeSpec | None = None,
    ) -> Iterator[ColabRuntimeHandle]:
        """Provision a Colab runtime and ALWAYS call ``delete_runtime`` in ``finally``."""
        handle = self.create_runtime(spec)
        logger.info("Provisioned Colab runtime %s (state=%s)", handle.name, handle.state)
        try:
            yield handle
        finally:
            try:
                self.delete_runtime(handle.name)
                logger.info("Deleted Colab runtime %s", handle.name)
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "Failed to delete Colab runtime %s cleanly: %s",
                    handle.name,
                    redact_sensitive_text(
                        str(exc),
                        secrets=(handle.connection_info.token,),
                    ),
                )

    def _call_mcp_tool(
        self,
        tool_name: str,
        arguments: dict[str, object],
        *,
        timeout_s: float = 300.0,
    ) -> dict[str, object]:
        """Invoke a Google Hosted Colab MCP tool over pure HTTPS JSON-RPC."""
        token = self._get_bearer_token()
        rpc_body: dict[str, object] = {
            "jsonrpc": "2.0",
            "id": uuid.uuid4().hex,
            "method": "tools/call",
            "params": {
                "name": tool_name,
                "arguments": arguments,
            },
        }
        try:
            response = self._http.post(
                COLAB_HOSTED_MCP_URL,
                headers={
                    "Authorization": f"Bearer {token}",
                    "Content-Type": "application/json",
                    "Accept": "application/json, text/event-stream",
                },
                json=rpc_body,
                timeout=timeout_s,
            )
        except httpx.HTTPError as exc:
            raise ColabWorkerError(
                redact_sensitive_text(
                    f"Hosted Colab MCP call '{tool_name}' failed: {exc}",
                    secrets=(token,),
                )
            ) from exc

        if response.status_code >= 400:
            detail = redact_sensitive_text(response.text[:600], secrets=(token,))
            raise ColabWorkerError(
                f"Hosted Colab MCP '{tool_name}' returned HTTP {response.status_code}: {detail}",
                status_code=response.status_code,
            )

        content_type = response.headers.get("content-type", "").lower()
        payload: dict[str, object] | None = None
        if "text/event-stream" in content_type:
            for line in response.text.splitlines():
                if not line.startswith("data:"):
                    continue
                raw_data = line[5:].strip()
                if not raw_data or raw_data == "[DONE]":
                    continue
                try:
                    parsed = json.loads(raw_data)
                except ValueError:
                    continue
                if isinstance(parsed, dict) and ("result" in parsed or "error" in parsed):
                    payload = parsed
        else:
            parsed_body = response.json()
            if isinstance(parsed_body, dict):
                payload = parsed_body

        if payload is None:
            raise ColabWorkerError(
                f"Hosted Colab MCP '{tool_name}' returned no JSON-RPC result payload."
            )

        if "error" in payload and isinstance(payload["error"], dict):
            err_msg = redact_sensitive_text(str(payload["error"]), secrets=(token,))
            raise ColabWorkerError(f"Hosted Colab MCP '{tool_name}' RPC error: {err_msg}")

        result = payload.get("result")
        if not isinstance(result, dict):
            raise ColabWorkerError(
                f"Hosted Colab MCP '{tool_name}' returned malformed result envelope."
            )

        if result.get("isError") is True:
            err_detail = redact_sensitive_text(
                str(result.get("content", result))[:600],
                secrets=(token,),
            )
            raise ColabWorkerError(f"Hosted Colab MCP '{tool_name}' failed: {err_detail}")

        structured = result.get("structuredContent")
        if isinstance(structured, dict):
            return structured

        content_items = result.get("content")
        if isinstance(content_items, list):
            for item in content_items:
                if isinstance(item, dict) and isinstance(item.get("text"), str):
                    try:
                        parsed_text = json.loads(item["text"])
                        if isinstance(parsed_text, dict):
                            return parsed_text
                    except ValueError:
                        return {"stdout": item["text"]}
        return {}

    def create_session(self, runtime_name: str) -> str:
        """Create a persistent Jupyter kernel session via Hosted Colab MCP."""
        resource_path = _normalize_runtime_resource_path(runtime_name)
        data = self._call_mcp_tool(
            "create_session",
            {"parent": resource_path},
            timeout_s=60.0,
        )
        name = data.get("name")
        if not isinstance(name, str) or not name.strip():
            raise ColabWorkerError("Hosted Colab MCP create_session did not return a session name.")
        return name.strip()

    def delete_session(self, session_name: str) -> None:
        """Close a Jupyter kernel session via Hosted Colab MCP."""
        with suppress(ColabWorkerError):
            self._call_mcp_tool(
                "delete_session",
                {"name": session_name},
                timeout_s=30.0,
            )

    def execute_python_on_runtime(
        self,
        handle: ColabRuntimeHandle,
        code: str,
        *,
        timeout_s: float = 300.0,
        session_name: str | None = None,
    ) -> tuple[str, str]:
        """Execute Python code on an active Colab runtime via Hosted Colab MCP (pure HTTPS).

        Uses Google's Hosted Colab MCP ``execute_code`` tool over standard HTTPS JSON-RPC so
        execution works reliably on Windows and behind corporate HTTPS proxies without requiring
        WebSocket protocol upgrades.
        """
        resource_path = _normalize_runtime_resource_path(handle.name)
        args: dict[str, object] = {
            "code": code,
            "executionId": str(uuid.uuid4()),
        }
        created_ephemeral_session = False
        if session_name is not None:
            args["session"] = session_name
        else:
            args["runtime"] = resource_path
            created_ephemeral_session = True

        data = self._call_mcp_tool(
            "execute_code",
            args,
            timeout_s=max(timeout_s, 60.0),
        )

        returned_session = data.get("session")
        try:
            stdout = str(data.get("stdout", ""))
            stderr = str(data.get("stderr", ""))
            exec_err = data.get("executionError")
            if isinstance(exec_err, dict):
                tb = exec_err.get("traceback")
                if isinstance(tb, list) and tb:
                    stderr += "\n" + "\n".join(str(frame) for frame in tb) + "\n"
                else:
                    ename = str(exec_err.get("name", "ExecutionError"))
                    evalue = str(exec_err.get("value", ""))
                    stderr += f"\n{ename}: {evalue}\n"
            return stdout, stderr
        finally:
            if created_ephemeral_session and isinstance(returned_session, str) and returned_session:
                self.delete_session(returned_session)


def _archive_ml_core_b64(repo_root: Path = _DEFAULT_REPO_ROOT) -> str:
    """Pack local ``ml_core/`` and molecular benchmark assets as base64 tar.gz for Colab."""
    ml_core_dir = repo_root / "ml_core"
    if not ml_core_dir.is_dir():
        raise FileNotFoundError(f"ml_core directory not found at '{ml_core_dir}'.")

    benchmark_assets = (
        repo_root / "data" / "benchmarks" / "esol_solubility" / "delaney-processed.csv",
        repo_root / "data" / "benchmarks" / "esol_solubility" / "manifest.json",
        repo_root / "data" / "benchmarks" / "building_blocks_stock.csv",
    )

    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for file_path in sorted(ml_core_dir.rglob("*.py")):
            rel = file_path.relative_to(repo_root)
            if "tests" in rel.parts or "__pycache__" in rel.parts:
                continue
            tar.add(file_path, arcname=rel.as_posix())
        for asset_path in benchmark_assets:
            if asset_path.is_file():
                rel = asset_path.relative_to(repo_root)
                tar.add(asset_path, arcname=rel.as_posix())
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _extract_marked_json(stdout: str, stderr: str) -> dict[str, object]:
    """Extract delimited JSON object printed by remote Colab execution."""
    start = stdout.find(_JSON_RESULT_BEGIN)
    end = stdout.find(_JSON_RESULT_END)
    if start == -1 or end == -1 or end <= start:
        safe_stderr = redact_sensitive_text(stderr[-1000:])
        safe_stdout = redact_sensitive_text(stdout[-600:])
        raise ColabWorkerError(
            "Remote Colab execution did not return a valid JSON payload. "
            f"stderr={safe_stderr!r}, stdout_tail={safe_stdout!r}"
        )
    raw_json = stdout[start + len(_JSON_RESULT_BEGIN) : end].strip()
    parsed = json.loads(raw_json)
    if not isinstance(parsed, dict):
        raise ColabWorkerError("Remote Colab execution returned non-object JSON payload.")
    return parsed


class ColabApiComputeBackend(ComputeBackend):
    """ComputeBackend running FormSynth ML workloads on a managed Colab REST API GPU runtime."""

    def __init__(
        self,
        *,
        spec: ColabRuntimeSpec | None = None,
        client: ColabApiClient | None = None,
        token_path: Path | str | None = None,
        access_token: str | None = None,
        exec_timeout_s: float = 600.0,
    ) -> None:
        self._spec = spec if spec is not None else ColabRuntimeSpec()
        self._owns_client = client is None
        self._client = (
            client
            if client is not None
            else ColabApiClient(access_token=access_token, token_path=token_path)
        )
        self._exec_timeout_s = exec_timeout_s
        self._handle: ColabRuntimeHandle | None = None
        self._session_name: str | None = None
        self._bootstrapped = False

    @property
    def backend_type(self) -> ComputeBackendType:
        return ComputeBackendType.COLAB_API

    @property
    def runtime_spec(self) -> ColabRuntimeSpec:
        return self._spec

    @property
    def active_handle(self) -> ColabRuntimeHandle | None:
        return self._handle

    def __enter__(self) -> ColabApiComputeBackend:
        self.ensure_runtime()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: Any,
    ) -> None:
        self.close()

    def ensure_runtime(self) -> ColabRuntimeHandle:
        """Provision and bootstrap a shared Colab runtime and persistent session once."""
        if self._handle is None:
            self._handle = self._client.create_runtime(self._spec)
            self._session_name = self._client.create_session(self._handle.name)
            self._bootstrapped = False
        if not self._bootstrapped:
            self._bootstrap_runtime(self._handle)
            self._bootstrapped = True
        return self._handle

    def close(self) -> None:
        """Terminate active Colab runtime (always inside finally) and close HTTP client."""
        handle = self._handle
        session_name = self._session_name
        self._handle = None
        self._session_name = None
        self._bootstrapped = False
        try:
            if session_name is not None:
                self._client.delete_session(session_name)
            if handle is not None:
                self._client.delete_runtime(handle.name)
        finally:
            if self._owns_client:
                self._client.close()

    def _bootstrap_runtime(self, handle: ColabRuntimeHandle) -> None:
        """Install required GPU ML packages once and unpack ``ml_core`` into the remote VM."""
        archive_b64 = _archive_ml_core_b64()
        bootstrap_code = f"""
import base64, importlib.util, io, json, os, subprocess, sys, tarfile

work_dir = "/tmp/formsynth_colab_api"
os.makedirs(work_dir, exist_ok=True)
tar_bytes = base64.b64decode({archive_b64!r})
with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r:gz") as tar:
    tar.extractall(path=work_dir)
if work_dir not in sys.path:
    sys.path.insert(0, work_dir)

required = [
    ("tabpfn", "tabpfn>=2.0,<2.2"),
    ("catboost", "catboost>=1.2"),
    ("xgboost", "xgboost>=2.0"),
    ("mapie", "mapie>=1.0"),
    ("botorch", "botorch>=0.12"),
    ("gpytorch", "gpytorch>=1.13"),
    ("pydantic", "pydantic>=2.7"),
    ("rdkit", "rdkit>=2024.3"),
]
missing = [pkg_spec for mod, pkg_spec in required if importlib.util.find_spec(mod) is None]
if missing:
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", *missing],
        check=True,
    )

import torch
has_cuda = bool(torch.cuda.is_available())
gpu_name = str(torch.cuda.get_device_properties(0).name) if has_cuda else None
vram_gb = (
    round(float(torch.cuda.get_device_properties(0).total_memory) / (1024.0 ** 3), 2)
    if has_cuda
    else None
)
print({_JSON_RESULT_BEGIN!r})
print(json.dumps({{
    "ok": True,
    "device": "cuda" if has_cuda else "cpu",
    "gpu_name": gpu_name,
    "vram_gb": vram_gb,
}}))
print({_JSON_RESULT_END!r})
"""
        stdout, stderr = self._client.execute_python_on_runtime(
            handle,
            bootstrap_code,
            timeout_s=max(self._exec_timeout_s, 600.0),
            session_name=self._session_name,
        )
        _extract_marked_json(stdout, stderr)

    def health(self) -> WorkerHealthResponse:
        """Report remote Colab runtime readiness and GPU capabilities."""
        handle = self.ensure_runtime()
        probe_code = f"""
import json, torch
has_cuda = bool(torch.cuda.is_available())
gpu_name = str(torch.cuda.get_device_properties(0).name) if has_cuda else None
vram_gb = (
    round(float(torch.cuda.get_device_properties(0).total_memory) / (1024.0 ** 3), 2)
    if has_cuda
    else None
)
print({_JSON_RESULT_BEGIN!r})
print(json.dumps({{
    "status": "ok",
    "backend": "colab_api",
    "device": "cuda" if has_cuda else "cpu",
    "gpu_name": gpu_name,
    "vram_gb": vram_gb,
}}))
print({_JSON_RESULT_END!r})
"""
        stdout, stderr = self._client.execute_python_on_runtime(
            handle,
            probe_code,
            timeout_s=60.0,
            session_name=self._session_name,
        )
        data = _extract_marked_json(stdout, stderr)
        return WorkerHealthResponse.model_validate(data)

    def run_retrotest(self, request: RetrotestRequest) -> RetrotestResponse:
        """Execute blind retrotesting on the remote Colab GPU runtime using TabPFN v2."""
        serialized = request.model_dump(mode="json")
        violations = validate_no_pii_in_payload(serialized)
        if violations:
            raise ColabWorkerError(
                "Blocked outbound colab_api retrotest payload due to PII/secret violation(s): "
                + "; ".join(violations)
            )

        handle = self.ensure_runtime()
        payload_b64 = base64.b64encode(json.dumps(serialized).encode("utf-8")).decode("ascii")
        code = f"""
import base64, importlib.util, json, sys
if "/tmp/formsynth_colab_api" not in sys.path:
    sys.path.insert(0, "/tmp/formsynth_colab_api")
import torch
from ml_core.formulation.retrotest import run_blind_retrotest
from ml_core.schemas.formulation import RetrotestRequest

req_dict = json.loads(base64.b64decode({payload_b64!r}).decode("utf-8"))
req = RetrotestRequest.model_validate(req_dict)
has_cuda = bool(torch.cuda.is_available())
has_tabpfn = importlib.util.find_spec("tabpfn") is not None
resp = run_blind_retrotest(
    req,
    use_tabpfn=has_cuda and has_tabpfn,
    device="cuda" if has_cuda else "cpu",
    model_version={COLAB_API_RETROTEST_MODEL_VERSION!r} if (has_cuda and has_tabpfn) else None,
    allow_cpu_fallback=True,
)
print({_JSON_RESULT_BEGIN!r})
print(json.dumps(resp.model_dump(mode="json"), separators=(",", ":")))
print({_JSON_RESULT_END!r})
"""
        stdout, stderr = self._client.execute_python_on_runtime(
            handle,
            code,
            timeout_s=self._exec_timeout_s,
            session_name=self._session_name,
        )
        data = _extract_marked_json(stdout, stderr)
        return RetrotestResponse.model_validate(data)

    def run_optimize(self, request: OptimizeRequest) -> OptimizeResponse:
        """Execute multi-objective Pareto optimization on Colab GPU (BoTorch + TabPFN v2)."""
        serialized = request.model_dump(mode="json")
        violations = validate_no_pii_in_payload(serialized)
        if violations:
            raise ColabWorkerError(
                "Blocked outbound colab_api optimize payload due to PII/secret violation(s): "
                + "; ".join(violations)
            )

        handle = self.ensure_runtime()
        payload_b64 = base64.b64encode(json.dumps(serialized).encode("utf-8")).decode("ascii")
        code = f"""
import base64, importlib.util, json, sys
if "/tmp/formsynth_colab_api" not in sys.path:
    sys.path.insert(0, "/tmp/formsynth_colab_api")
import torch
from ml_core.formulation.optimizer import run_multi_objective_optimization
from ml_core.schemas.formulation import OptimizeRequest

req_dict = json.loads(base64.b64decode({payload_b64!r}).decode("utf-8"))
req = OptimizeRequest.model_validate(req_dict)
has_cuda = bool(torch.cuda.is_available())
has_tabpfn = importlib.util.find_spec("tabpfn") is not None
has_botorch = importlib.util.find_spec("botorch") is not None
model_ver = (
    {COLAB_API_OPT_MODEL_VERSION!r}
    if (has_cuda and has_botorch and has_tabpfn)
    else None
)
resp = run_multi_objective_optimization(
    req,
    use_botorch=has_cuda and has_botorch,
    use_tabpfn=has_cuda and has_tabpfn,
    device="cuda" if has_cuda else "cpu",
    model_version=model_ver,
    allow_cpu_fallback=True,
)
print({_JSON_RESULT_BEGIN!r})
print(json.dumps(resp.model_dump(mode="json"), separators=(",", ":")))
print({_JSON_RESULT_END!r})
"""
        stdout, stderr = self._client.execute_python_on_runtime(
            handle,
            code,
            timeout_s=self._exec_timeout_s,
            session_name=self._session_name,
        )
        data = _extract_marked_json(stdout, stderr)
        return OptimizeResponse.model_validate(data)

    def run_optimization(self, request: OptimizeRequest) -> OptimizeResponse:
        """Alias for ``run_optimize`` matching ComputeBackend optimization contract."""
        return self.run_optimize(request)

    def run_molecules_generate(
        self,
        request: MoleculeGenerateRequest,
    ) -> MoleculeGenerateResponse:
        """Execute Molecular Design Engine generation on the remote Colab GPU runtime."""
        serialized = request.model_dump(mode="json")
        violations = validate_no_pii_in_payload(serialized)
        if violations:
            raise ColabWorkerError(
                "Blocked outbound colab_api molecules payload due to PII/secret violation(s): "
                + "; ".join(violations)
            )

        handle = self.ensure_runtime()
        payload_b64 = base64.b64encode(json.dumps(serialized).encode("utf-8")).decode("ascii")
        code = f"""
import base64, json, sys
if "/tmp/formsynth_colab_api" not in sys.path:
    sys.path.insert(0, "/tmp/formsynth_colab_api")
import torch
from ml_core.molecules.generator import generate_molecular_candidates
from ml_core.schemas.molecules import MoleculeGenerateRequest

req_dict = json.loads(base64.b64decode({payload_b64!r}).decode("utf-8"))
req = MoleculeGenerateRequest.model_validate(req_dict)
has_cuda = bool(torch.cuda.is_available())
resp = generate_molecular_candidates(
    req,
    use_gpu_models=has_cuda,
    model_version={COLAB_API_MOLECULES_MODEL_VERSION!r},
)
print({_JSON_RESULT_BEGIN!r})
print(json.dumps(resp.model_dump(mode="json"), separators=(",", ":")))
print({_JSON_RESULT_END!r})
"""
        stdout, stderr = self._client.execute_python_on_runtime(
            handle,
            code,
            timeout_s=self._exec_timeout_s,
            session_name=self._session_name,
        )
        data = _extract_marked_json(stdout, stderr)
        return MoleculeGenerateResponse.model_validate(data)
