"""Live integration test for Google Colab REST API v1beta (ZERO MOCKS).

Executes a real runtime lifecycle against ``https://colaboratory.googleapis.com/v1beta``:
``list_runtime_specs()`` -> ``managed_runtime`` (``create_runtime`` ->
``execute_python_on_runtime`` -> guaranteed ``delete_runtime`` in ``finally``).

If no real Google Colab OAuth token is configured in the environment
(``COLAB_ACCESS_TOKEN`` or ``%USERPROFILE%\\.config\\formsynth-colab\\token.json`` /
``COLAB_OAUTH_TOKEN_PATH``), this test explicitly calls ``pytest.skip(...)``.
"""

from __future__ import annotations

import pytest

from ml_core.compute.colab_api import (
    ColabApiClient,
    ColabRuntimeSpec,
    load_stored_token,
)
from ml_core.contracts.errors import ColabWorkerError

_SKIP_REASON = (
    "Real Colab OAuth token not configured — run scripts/colab_api_runner.py --login"
)


def test_colab_api_live_runtime_lifecycle() -> None:
    try:
        token = load_stored_token()
    except PermissionError:
        pytest.skip("Colab OAuth token path is inaccessible in the current environment")
    if token is None:
        pytest.skip(_SKIP_REASON)
    if token.is_expired() and not token.refresh_token:
        pytest.skip(
            "Stored Colab OAuth token is expired with no refresh_token — "
            "run scripts/colab_api_runner.py --login"
        )

    client = ColabApiClient()
    try:
        specs = client.list_runtime_specs()
        assert isinstance(specs, list)
        assert len(specs) > 0

        candidate_specs = [
            ColabRuntimeSpec(
                variant="VARIANT_GPU",
                accelerator="T4",
                shape="SHAPE_STANDARD",
            ),
            ColabRuntimeSpec(
                variant="VARIANT_CPU",
                accelerator="NONE",
                shape="SHAPE_STANDARD",
            ),
        ]

        executed = False
        last_err: ColabWorkerError | None = None
        for runtime_spec in candidate_specs:
            try:
                with client.managed_runtime(runtime_spec) as handle:
                    assert handle.name
                    assert handle.connection_info.url.startswith("https://")
                    stdout, stderr = client.execute_python_on_runtime(
                        handle,
                        "print('FORMSYNTH_COLAB_LIVE_OK')",
                        timeout_s=120.0,
                    )
                    assert "FORMSYNTH_COLAB_LIVE_OK" in stdout, f"Unexpected stderr: {stderr!r}"
                    executed = True
                    break
            except ColabWorkerError as exc:
                last_err = exc
                if runtime_spec.variant == "VARIANT_GPU" and "Precondition check failed" in str(
                    exc
                ):
                    continue
                raise

        assert executed, f"Failed to provision any live Colab runtime: {last_err}"
    finally:
        client.close()
