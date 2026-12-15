"""Live zero-mock test verifying non-blocking FastAPI eager dispatch and feature_contributions."""

from __future__ import annotations

import asyncio
import time
from typing import Any

import pytest
from httpx import AsyncClient

from tests.conftest import SeededTestEnv, login_headers


@pytest.mark.asyncio
async def test_eager_ml_dispatch_does_not_block_health_and_exposes_feature_contributions(
    test_env: tuple[AsyncClient, SeededTestEnv],
) -> None:
    """Concurrent /health stays fast (<500ms) during a real eager retrotest + optimization."""
    client, seeded_env = test_env
    headers = await login_headers(
        client,
        email=seeded_env.admin_a_email,
        password=seeded_env.password,
    )

    # 1. Create a real demo project (compact concrete_compressive_uci with 80 lab batches).
    demo_resp = await client.post(
        "/api/v1/projects/from-demo/concrete_compressive_uci",
        json={"run_retrotest": False, "run_optimization": False},
        headers=headers,
    )
    assert demo_resp.status_code == 201, demo_resp.text
    project_id = demo_resp.json()["project"]["id"]

    # 2. Launch a real eager retrotest concurrently with repeated /health probes.
    retro_task = asyncio.create_task(
        client.post(
            f"/api/v1/projects/{project_id}/retrotest",
            json={"mode": "time_split", "alpha": 0.10, "n_splits": 5},
            headers=headers,
        )
    )

    # Yield once so the retrotest request enters the route handler and offloads to threadpool.
    await asyncio.sleep(0.05)

    health_latencies_ms: list[float] = []
    probes_while_running = 0
    for _ in range(8):
        still_running = not retro_task.done()
        t0 = time.perf_counter()
        health_resp = await client.get("/health")
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert health_resp.status_code == 200
        assert health_resp.json()["status"] == "ok"
        health_latencies_ms.append(elapsed_ms)
        if still_running:
            probes_while_running += 1
        if retro_task.done():
            break
        await asyncio.sleep(0.05)

    retro_resp = await retro_task
    assert retro_resp.status_code == 202, retro_resp.text
    retro_body: dict[str, Any] = retro_resp.json()
    assert retro_body["status"] == "SUCCEEDED"

    # Event loop must have serviced /health concurrently with low latency (non-blocking!).
    assert probes_while_running >= 1, "Expected at least one /health probe while retrotest ran."
    assert max(health_latencies_ms) < 500.0, (
        f"/health blocked during eager ML task: latencies={health_latencies_ms}"
    )

    # 3. Run real optimization and verify feature_contributions are persisted and returned.
    opt_resp = await client.post(
        f"/api/v1/projects/{project_id}/optimizations",
        json={"n_candidates": 6, "alpha": 0.10},
        headers=headers,
    )
    assert opt_resp.status_code == 202, opt_resp.text
    opt_body = opt_resp.json()
    assert opt_body["status"] == "SUCCEEDED"
    run_id = opt_body["run_id"]

    detail_resp = await client.get(
        f"/api/v1/projects/{project_id}/optimizations/{run_id}",
        headers=headers,
    )
    assert detail_resp.status_code == 200, detail_resp.text
    detail = detail_resp.json()
    assert len(detail["candidates"]) == 6
    for cand in detail["candidates"]:
        assert abs(cand["mass_sum_pct"] - 100.0) <= 1e-4
        fc = cand.get("feature_contributions")
        assert isinstance(fc, dict) and len(fc) >= 1
        for prop_contribs in fc.values():
            assert isinstance(prop_contribs, dict) and len(prop_contribs) >= 1
            assert all(isinstance(v, (int, float)) for v in prop_contribs.values())
