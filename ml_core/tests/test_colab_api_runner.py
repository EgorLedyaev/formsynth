"""Pure unit tests for native Windows Google Colab REST API v1beta & Hosted MCP integration.

STRICT NO-MOCKS COMPLIANCE (GEMINI.md):
- Zero ``unittest.mock`` usage.
- Zero ``monkeypatch`` service/HTTP substitutions.
- Zero fake HTTP transports or stub servers.
All tests validate pure functions, real Pydantic models, real filesystem paths outside the repo,
and real static config artifacts.
"""

from __future__ import annotations

import base64
import hashlib
import json
import sys
import urllib.parse
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from scripts.run_benchmarks import (
    compute_retrotest_slices,
    merge_gpu_section_into_report,
    parse_template_filter,
)

from ml_core.compute.colab_api import (
    COLAB_API_BASE_URL,
    COLAB_HOSTED_MCP_URL,
    COLAB_OAUTH_SCOPE,
    DEFAULT_COLAB_TOKEN_PATH,
    ColabConnectionInfo,
    ColabOAuthToken,
    ColabRuntimeSpec,
    build_create_runtime_payload,
    build_jupyter_execute_message,
    build_oauth_authorize_url,
    generate_pkce_pair,
    load_stored_token,
    parse_runtime_response,
    redact_sensitive_text,
    save_stored_token,
    validate_no_pii_in_payload,
    validate_token_path_outside_repo,
)
from ml_core.schemas.common import SplitMode
from ml_core.schemas.formulation import RetrotestRequest

REPO_ROOT = Path(__file__).resolve().parents[2]
MCP_CONFIG_PATH = REPO_ROOT / "colab" / "mcp_config.example.json"


def test_colab_api_constants_and_zero_torch_import() -> None:
    assert COLAB_API_BASE_URL == "https://colaboratory.googleapis.com/v1beta"
    assert COLAB_OAUTH_SCOPE == "https://www.googleapis.com/auth/colaboratory"
    assert COLAB_HOSTED_MCP_URL == "https://colaboratory.googleapis.com/mcp"
    expected_default_path = Path.home() / ".config" / "formsynth-colab" / "token.json"
    assert expected_default_path == DEFAULT_COLAB_TOKEN_PATH
    assert "torch" not in sys.modules
    assert "torch.cuda" not in sys.modules


def test_build_create_runtime_payload_for_t4_l4_and_cpu() -> None:
    t4_payload = build_create_runtime_payload(
        ColabRuntimeSpec(variant="VARIANT_GPU", accelerator="T4", shape="SHAPE_STANDARD")
    )
    assert t4_payload == {
        "runtimeSpec": {
            "variant": "VARIANT_GPU",
            "accelerator": "T4",
            "shape": "SHAPE_STANDARD",
        }
    }

    l4_payload = build_create_runtime_payload(
        ColabRuntimeSpec(variant="VARIANT_GPU", accelerator="L4", shape="SHAPE_HIGHMEM")
    )
    assert l4_payload == {
        "runtimeSpec": {
            "variant": "VARIANT_GPU",
            "accelerator": "L4",
            "shape": "SHAPE_HIGHMEM",
        }
    }

    cpu_payload = build_create_runtime_payload(
        ColabRuntimeSpec(variant="VARIANT_CPU", accelerator="", shape="SHAPE_STANDARD")
    )
    assert cpu_payload == {
        "runtimeSpec": {
            "variant": "VARIANT_CPU",
            "accelerator": "NONE",
            "shape": "SHAPE_STANDARD",
        }
    }


def test_parse_runtime_response_and_connection_info_helpers() -> None:
    future_ts = (datetime.now(UTC) + timedelta(hours=1)).replace(microsecond=0)
    past_ts = (datetime.now(UTC) - timedelta(minutes=5)).replace(microsecond=0)

    payload: dict[str, object] = {
        "name": "projects/formsynth-dev/locations/us-central1/runtimes/rt-gpu-001",
        "state": "STATE_RUNNING",
        "connectionInfo": {
            "url": "https://abc123.colab.googleusercontent.com/",
            "token": "proxy-secret-value-xyz",
            "expireTime": future_ts.isoformat().replace("+00:00", "Z"),
        },
    }
    handle = parse_runtime_response(payload)

    assert handle.name == "projects/formsynth-dev/locations/us-central1/runtimes/rt-gpu-001"
    assert handle.state == "STATE_RUNNING"
    assert handle.connection_info.url == "https://abc123.colab.googleusercontent.com"
    assert handle.connection_info.proxy_headers() == {
        "X-Colab-Runtime-Proxy-Token": "proxy-secret-value-xyz"
    }
    assert handle.connection_info.jupyter_ws_url("kernel-42") == (
        "wss://abc123.colab.googleusercontent.com/api/kernels/kernel-42/channels"
    )
    assert handle.connection_info.is_expired(now=datetime.now(UTC)) is False
    assert handle.connection_info.is_expired(now=future_ts + timedelta(seconds=1)) is True
    # Ensure __repr__ / __str__ never expose the proxy token
    assert "proxy-secret-value-xyz" not in repr(handle.connection_info)
    assert "proxy-secret-value-xyz" not in str(handle.connection_info)

    # Also test Long-Running Operation wrapper with expired timestamp
    lro_payload: dict[str, object] = {
        "name": "operations/op-999",
        "done": True,
        "response": {
            "name": "runtimes/rt-lro-002",
            "state": "STATE_RUNNING",
            "connection_info": {
                "url": "http://127.0.0.1:8888",
                "token": "local-proxy-tok",
                "expire_time": past_ts.isoformat(),
            },
        },
    }
    lro_handle = parse_runtime_response(lro_payload)
    assert lro_handle.name == "runtimes/rt-lro-002"
    assert lro_handle.connection_info.is_expired() is True
    assert lro_handle.connection_info.jupyter_ws_url("k1") == (
        "ws://127.0.0.1:8888/api/kernels/k1/channels"
    )

    # Also test exact live Google Colab v1beta response shape (omitted state + 9-digit nanoseconds)
    live_v1beta_payload: dict[str, object] = {
        "name": "runtimes/r-fd16dfe0-70a7-491a-9bfc-64fe6f8b6f39",
        "runtimeSpec": {
            "variant": "VARIANT_GPU",
            "accelerator": "T4",
            "shape": "SHAPE_STANDARD",
        },
        "connectionInfo": {
            "url": "https://8080-gpu-t4-s-example.us-west4.prod.r.colab.dev",
            "token": "live-proxy-tok-example",
            "expireTime": "2027-12-13T00:45:26.820534559Z",
        },
    }
    live_handle = parse_runtime_response(live_v1beta_payload)
    assert live_handle.state == "ACTIVE"
    assert live_handle.connection_info.expire_time is not None
    assert live_handle.connection_info.expire_time.microsecond == 820534


@pytest.mark.parametrize(
    "bad_payload",
    [
        {},
        {"name": "runtimes/1"},
        {"name": "runtimes/1", "state": "STATE_RUNNING"},
        {
            "name": "runtimes/1",
            "state": "STATE_RUNNING",
            "connectionInfo": {"url": "ftp://invalid.example", "token": "tok"},
        },
        {
            "name": "runtimes/1",
            "state": "STATE_RUNNING",
            "connectionInfo": {"url": "https://ok.example", "token": "   "},
        },
        {
            "name": "runtimes/1",
            "state": "STATE_RUNNING",
            "connectionInfo": {
                "url": "https://ok.example",
                "token": "tok",
                "expireTime": "not-an-iso-timestamp",
            },
        },
    ],
)
def test_parse_runtime_response_rejects_malformed_payloads(bad_payload: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        parse_runtime_response(bad_payload)


def test_connection_info_rejects_blank_kernel_id() -> None:
    conn = ColabConnectionInfo(url="https://rt.colab.googleusercontent.com", token="tok-123")
    with pytest.raises(ValueError, match="kernel_id"):
        conn.jupyter_ws_url("   ")


def test_build_jupyter_execute_message_wire_protocol_structure() -> None:
    msg = build_jupyter_execute_message(
        code="print('hello')",
        msg_id="msg-001",
        session_id="sess-001",
    )
    assert msg["channel"] == "shell"
    header = msg["header"]
    content = msg["content"]
    assert isinstance(header, dict)
    assert isinstance(content, dict)
    assert header["msg_id"] == "msg-001"
    assert header["session"] == "sess-001"
    assert header["msg_type"] == "execute_request"
    assert header["version"] == "5.3"
    assert content["code"] == "print('hello')"
    assert content["silent"] is False
    assert content["allow_stdin"] is False
    assert content["stop_on_error"] is True
    assert msg["buffers"] == []

    with pytest.raises(ValueError):
        build_jupyter_execute_message(code="1+1", msg_id="", session_id="sess")
    with pytest.raises(ValueError):
        build_jupyter_execute_message(code="1+1", msg_id="msg", session_id="  ")


def test_redact_sensitive_text_strips_all_token_formats() -> None:
    raw_oauth = "ya29.a0AfH6SMBxFakeExampleTokenString1234567890"
    raw_refresh = "1//0gFakeRefreshTokenExample987654321"
    raw_proxy = "colab_proxy_tok_987654321"
    raw_explicit = "super-secret-custom-value"

    log_line = (
        f"Authorization: Bearer {raw_oauth}; "
        f"X-Colab-Runtime-Proxy-Token: {raw_proxy}; "
        f'body={{"refresh_token": "{raw_refresh}", "client_secret": "{raw_explicit}"}}'
    )
    redacted = redact_sensitive_text(log_line, secrets=(raw_explicit, raw_proxy))

    assert raw_oauth not in redacted
    assert raw_refresh not in redacted
    assert raw_proxy not in redacted
    assert raw_explicit not in redacted
    assert "ya29." not in redacted
    assert "1//" not in redacted
    assert "[REDACTED" in redacted


def test_validate_no_pii_in_payload_catches_forbidden_and_allows_clean_formulation() -> None:
    clean_req = RetrotestRequest(
        feature_names=["PP_01030", "TALC_MT", "POE_8150"],
        target_names=["impact_kj_m2"],
        X=[
            [70.0, 20.0, 10.0],
            [68.0, 22.0, 10.0],
            [72.0, 18.0, 10.0],
            [65.0, 25.0, 10.0],
            [75.0, 15.0, 10.0],
        ],
        y={"impact_kj_m2": [14.2, 13.8, 14.9, 12.6, 15.1]},
        mode=SplitMode.KFOLD,
        alpha=0.10,
        n_splits=5,
    )
    clean_payload = clean_req.model_dump(mode="json")
    assert validate_no_pii_in_payload(clean_payload) == []

    dirty_payload: dict[str, object] = {
        "feature_names": ["PP_01030"],
        "metadata": {
            "email": "chemist@example.com",
            "password": "hidden",
            "authorization": "Bearer abc",
            "access_token": "ya29.secretTokenValue",
            "refresh_token": "1//refreshTokenValue",
            "client_secret": "cs-123",
            "tenant_secret": "ts-456",
        },
    }
    violations = validate_no_pii_in_payload(dirty_payload)
    assert len(violations) >= 7
    joined = "\n".join(violations)
    for forbidden in (
        "email",
        "password",
        "authorization",
        "access_token",
        "refresh_token",
        "client_secret",
        "tenant_secret",
    ):
        assert forbidden in joined
    # Violations must never leak the raw secret value
    assert "ya29.secretTokenValue" not in joined
    assert "chemist@example.com" not in joined


def test_token_path_guard_blocks_repo_paths_and_allows_external_store(tmp_path: Path) -> None:
    # Default path outside repo passes
    validated_default = validate_token_path_outside_repo(
        DEFAULT_COLAB_TOKEN_PATH,
        repo_root=REPO_ROOT,
    )
    assert validated_default == DEFAULT_COLAB_TOKEN_PATH.resolve()

    # Paths inside repo MUST be rejected
    with pytest.raises(ValueError, match="outside the Git repository"):
        validate_token_path_outside_repo(REPO_ROOT / "token.json", repo_root=REPO_ROOT)

    with pytest.raises(ValueError, match="outside the Git repository"):
        validate_token_path_outside_repo(
            REPO_ROOT / "colab" / "token.json",
            repo_root=REPO_ROOT,
        )

    # Round-trip save/load strictly outside repo using pytest tmp_path
    external_token_file = tmp_path / "formsynth-colab" / "token.json"
    token = ColabOAuthToken(
        access_token="ya29.unit_test_roundtrip_token",
        refresh_token="1//unit_test_refresh_token",
        expires_at=datetime.now(UTC) + timedelta(hours=1),
        client_id="desktop-client-id-123",
    )
    saved_path = save_stored_token(token, external_token_file, repo_root=REPO_ROOT)
    assert saved_path == external_token_file.resolve()

    loaded = load_stored_token(external_token_file, repo_root=REPO_ROOT)
    assert loaded is not None
    assert loaded.access_token == token.access_token
    assert loaded.refresh_token == token.refresh_token
    assert loaded.is_expired() is False

    summary = loaded.redacted_summary()
    summary_json = json.dumps(summary)
    assert "ya29.unit_test_roundtrip_token" not in summary_json
    assert "1//unit_test_refresh_token" not in summary_json
    assert summary["has_access_token"] is True
    assert summary["has_refresh_token"] is True


def test_pkce_pair_and_oauth_authorize_url() -> None:
    verifier, challenge = generate_pkce_pair()
    expected_digest = hashlib.sha256(verifier.encode("ascii")).digest()
    expected_challenge = base64.urlsafe_b64encode(expected_digest).rstrip(b"=").decode("ascii")
    assert challenge == expected_challenge

    url = build_oauth_authorize_url(
        client_id="12345.apps.googleusercontent.com",
        redirect_uri="http://127.0.0.1:43210/callback",
        code_challenge=challenge,
        state="state-token-xyz",
    )
    parsed = urllib.parse.urlparse(url)
    query = urllib.parse.parse_qs(parsed.query)
    assert parsed.scheme == "https"
    assert parsed.netloc == "accounts.google.com"
    assert query["scope"] == [COLAB_OAUTH_SCOPE]
    assert query["code_challenge_method"] == ["S256"]
    assert query["code_challenge"] == [challenge]
    assert query["state"] == ["state-token-xyz"]


def test_mcp_config_example_json_is_valid_and_has_zero_secrets() -> None:
    assert MCP_CONFIG_PATH.exists(), f"Missing {MCP_CONFIG_PATH}"
    raw_text = MCP_CONFIG_PATH.read_text(encoding="utf-8")
    data = json.loads(raw_text)

    assert "mcpServers" in data
    colab_server = data["mcpServers"]["google-colab"]
    assert colab_server["url"] == COLAB_HOSTED_MCP_URL
    assert COLAB_OAUTH_SCOPE in colab_server["auth"]["scopes"]

    # Zero hardcoded OAuth/Google tokens
    assert "ya29." not in raw_text
    assert "1//" not in raw_text
    assert "GOCSPX-" not in raw_text


def test_benchmark_runner_pure_helpers() -> None:
    assert compute_retrotest_slices("concrete_compressive_uci", 1030) == [50, 80, 120]
    assert compute_retrotest_slices("new_dataset_small", 42) == [42]
    assert compute_retrotest_slices("new_dataset_medium", 95) == [50, 80, 95]
    assert compute_retrotest_slices("new_dataset_large", 400) == [50, 80, 120]

    assert parse_template_filter("a, b , a", ["c"]) == ["a", "b", "c"]
    assert parse_template_filter(None, None) is None

    base_md = "# Report\n\n- **Compute Backend:** `local_cpu`\n"
    gpu_block_v1 = (
        "<!-- FORMSYNTH_COLAB_GPU_SECTION_START -->\n"
        "GPU RUN 1\n"
        "<!-- FORMSYNTH_COLAB_GPU_SECTION_END -->\n"
    )
    merged_v1 = merge_gpu_section_into_report(base_md, gpu_block_v1)
    assert "`local_cpu`" in merged_v1
    assert "GPU RUN 1" in merged_v1

    gpu_block_v2 = (
        "<!-- FORMSYNTH_COLAB_GPU_SECTION_START -->\n"
        "GPU RUN 2\n"
        "<!-- FORMSYNTH_COLAB_GPU_SECTION_END -->\n"
    )
    merged_v2 = merge_gpu_section_into_report(merged_v1, gpu_block_v2)
    assert "`local_cpu`" in merged_v2
    assert "GPU RUN 1" not in merged_v2
    assert "GPU RUN 2" in merged_v2
