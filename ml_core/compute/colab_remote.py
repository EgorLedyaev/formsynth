"""Remote Google Colab GPU worker adapter (COMPUTE_BACKEND=colab_remote)."""

from __future__ import annotations

from typing import Any, TypeVar

import httpx
from pydantic import BaseModel, ValidationError
from tenacity import Retrying, retry_if_exception, stop_after_attempt, wait_exponential

from ml_core.contracts.compute_backend import ComputeBackend
from ml_core.contracts.errors import ColabWorkerError, ComputeBackendUnavailableError
from ml_core.schemas.common import ComputeBackendType, WorkerHealthResponse
from ml_core.schemas.formulation import (
    OptimizeRequest,
    OptimizeResponse,
    RetrotestRequest,
    RetrotestResponse,
)
from ml_core.schemas.molecules import MoleculeGenerateRequest, MoleculeGenerateResponse

_ResponseModelT = TypeVar("_ResponseModelT", bound=BaseModel)

_RETRYABLE_STATUS_CODES: frozenset[int] = frozenset({502, 503, 504})

FORBIDDEN_PII_KEYS: frozenset[str] = frozenset(
    {
        "tenant_id",
        "tenant_name",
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
    }
)


class _TransientColabError(ColabWorkerError):
    """Internal marker exception for retryable HTTP/network errors."""


def assert_payload_has_no_pii(payload: object) -> None:
    """Recursively verify that an outbound JSON payload contains zero PII keys."""
    if isinstance(payload, dict):
        for key, value in payload.items():
            normalized = str(key).strip().lower()
            if normalized in FORBIDDEN_PII_KEYS:
                raise ColabWorkerError(
                    f"Blocked outbound colab_remote payload containing forbidden PII key '{key}'."
                )
            assert_payload_has_no_pii(value)
    elif isinstance(payload, list):
        for item in payload:
            assert_payload_has_no_pii(item)


def _is_retryable_exception(exc: BaseException) -> bool:
    return isinstance(
        exc,
        (
            httpx.TimeoutException,
            httpx.ConnectError,
            httpx.NetworkError,
            _TransientColabError,
        ),
    )


class ColabRemoteBackend(ComputeBackend):
    """HTTP client delegating heavy ML tasks to a Google Colab GPU FastAPI worker."""

    def __init__(
        self,
        *,
        base_url: str,
        token: str,
        timeout_seconds: float = 180.0,
        max_attempts: int = 3,
        retry_wait_seconds: float = 0.5,
        client: httpx.Client | None = None,
    ) -> None:
        cleaned_url = base_url.strip().rstrip("/")
        if not cleaned_url or not (
            cleaned_url.startswith("http://") or cleaned_url.startswith("https://")
        ):
            raise ComputeBackendUnavailableError(
                "COLAB_WORKER_URL must be a valid http(s) URL when COMPUTE_BACKEND=colab_remote."
            )
        cleaned_token = token.strip()
        if not cleaned_token:
            raise ComputeBackendUnavailableError(
                "COLAB_WORKER_TOKEN must be set when COMPUTE_BACKEND=colab_remote."
            )
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive.")
        if max_attempts < 1:
            raise ValueError("max_attempts must be >= 1.")

        self._base_url = cleaned_url
        self._token = cleaned_token
        self._timeout_seconds = timeout_seconds
        self._max_attempts = max_attempts
        self._retry_wait_seconds = retry_wait_seconds
        self._owns_client = client is None
        self._client = (
            client
            if client is not None
            else httpx.Client(
                base_url=self._base_url,
                timeout=self._timeout_seconds,
            )
        )

    @property
    def backend_type(self) -> ComputeBackendType:
        return ComputeBackendType.COLAB_REMOTE

    def close(self) -> None:
        """Close the underlying httpx.Client if owned by this backend."""
        if self._owns_client:
            self._client.close()

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self._token}",
            "Accept": "application/json",
        }

    def _request_json(
        self,
        method: str,
        path: str,
        *,
        response_model: type[_ResponseModelT],
        payload_model: BaseModel | None = None,
    ) -> _ResponseModelT:
        json_body: dict[str, Any] | None = None
        if payload_model is not None:
            serialized = payload_model.model_dump(mode="json")
            assert_payload_has_no_pii(serialized)
            json_body = serialized

        url = f"{self._base_url}{path}"

        def _send_once() -> httpx.Response:
            response = self._client.request(
                method=method,
                url=url,
                headers=self._headers(),
                json=json_body,
                timeout=self._timeout_seconds,
            )
            if response.status_code in _RETRYABLE_STATUS_CODES:
                raise _TransientColabError(
                    f"Colab worker returned transient HTTP {response.status_code} on {path}.",
                    status_code=response.status_code,
                )
            return response

        try:
            retrying = Retrying(
                stop=stop_after_attempt(self._max_attempts),
                wait=wait_exponential(
                    multiplier=self._retry_wait_seconds,
                    min=self._retry_wait_seconds,
                    max=max(self._retry_wait_seconds * 8.0, 1.0),
                ),
                retry=retry_if_exception(_is_retryable_exception),
                reraise=True,
            )
            response = retrying(_send_once)
        except ColabWorkerError:
            raise
        except httpx.HTTPError as exc:
            raise ColabWorkerError(
                f"Failed to communicate with Colab worker at {path}: {exc}"
            ) from exc

        if response.status_code >= 400:
            detail = response.text[:500]
            raise ColabWorkerError(
                f"Colab worker returned HTTP {response.status_code} for {path}: {detail}",
                status_code=response.status_code,
            )

        try:
            data = response.json()
        except ValueError as exc:
            raise ColabWorkerError(
                f"Colab worker returned invalid JSON for {path}.",
                status_code=response.status_code,
            ) from exc

        try:
            return response_model.model_validate(data)
        except ValidationError as exc:
            raise ColabWorkerError(
                f"Colab worker response failed schema validation for {path}: {exc}",
                status_code=response.status_code,
            ) from exc

    def health(self) -> WorkerHealthResponse:
        return self._request_json(
            "GET",
            "/health",
            response_model=WorkerHealthResponse,
        )

    def run_retrotest(self, request: RetrotestRequest) -> RetrotestResponse:
        return self._request_json(
            "POST",
            "/v1/formulation/retrotest",
            response_model=RetrotestResponse,
            payload_model=request,
        )

    def run_optimize(self, request: OptimizeRequest) -> OptimizeResponse:
        return self._request_json(
            "POST",
            "/v1/formulation/optimize",
            response_model=OptimizeResponse,
            payload_model=request,
        )

    def run_molecules_generate(
        self,
        request: MoleculeGenerateRequest,
    ) -> MoleculeGenerateResponse:
        return self._request_json(
            "POST",
            "/v1/molecules/generate",
            response_model=MoleculeGenerateResponse,
            payload_model=request,
        )
