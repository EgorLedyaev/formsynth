"""Stage 3.5 E2E tests for Demo Templates catalog, air-gapped import, ML runs, RBAC, and RLS."""

from __future__ import annotations

import math
import urllib.request
from typing import Any

import httpx
import pytest
from httpx import AsyncClient

from tests.conftest import SeededTestEnv, login_headers


def _block_outbound_http(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail immediately if any code attempts an outbound HTTP call (air-gapped guarantee)."""

    def _forbid(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError(
            f"Outbound HTTP request is forbidden in air-gapped mode: args={args}, kwargs={kwargs}"
        )

    async def _forbid_async(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError(
            f"Outbound async HTTP request is forbidden in air-gapped mode: "
            f"args={args}, kwargs={kwargs}"
        )

    monkeypatch.setattr(httpx.Client, "request", _forbid)
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", _forbid)
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", _forbid_async)
    monkeypatch.setattr(urllib.request, "urlopen", _forbid)


@pytest.mark.asyncio
async def test_list_demo_templates_provenance_and_auth(
    test_env: tuple[AsyncClient, SeededTestEnv],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """GET /api/v1/demo-templates returns all 4 local templates with honest provenance."""
    client, env = test_env
    _block_outbound_http(monkeypatch)

    # Unauthenticated request -> 401
    unauth_resp = await client.get("/api/v1/demo-templates")
    assert unauth_resp.status_code == 401

    # Viewer can read the demo templates catalog
    viewer_headers = await login_headers(
        client,
        email=env.viewer_a_email,
        password=env.password,
        tenant_slug=env.tenant_a_slug,
    )
    resp = await client.get("/api/v1/demo-templates", headers=viewer_headers)
    assert resp.status_code == 200, resp.text
    templates: list[dict[str, Any]] = resp.json()

    assert len(templates) == 4
    by_id = {tpl["template_id"]: tpl for tpl in templates}
    assert set(by_id.keys()) == {
        "concrete_compressive_uci",
        "wbm_drilling_fluids_zenodo",
        "concrete_slump_uci",
        "pp_compound_synthetic",
    }

    open_real = [t for t in templates if t["data_provenance"] == "open_real_lab"]
    synthetic = [t for t in templates if t["data_provenance"] == "synthetic_demo"]
    assert len(open_real) == 3
    assert len(synthetic) == 1

    for tpl in open_real:
        assert tpl["license"] == "CC BY 4.0"
        assert isinstance(tpl["source_url"], str) and tpl["source_url"].startswith("https://")
        assert tpl["n_batches_demo"] >= 80
        assert tpl["ingredient_count"] >= 7
        assert len(tpl["target_names"]) >= 1
        assert len(tpl["highlights"]) >= 1

    syn = synthetic[0]
    assert syn["template_id"] == "pp_compound_synthetic"
    assert syn["source_url"] is None
    assert syn["has_forbidden_pairs"] is True
    assert syn["n_batches_demo"] == 45
    assert syn["ingredient_count"] == 6


@pytest.mark.asyncio
@pytest.mark.parametrize(
    (
        "template_id",
        "expected_provenance",
        "expected_ingredients",
        "expected_batches",
        "expected_targets",
        "check_forbidden_pair",
    ),
    [
        ("concrete_compressive_uci", "open_real_lab", 7, 80, 2, False),
        ("wbm_drilling_fluids_zenodo", "open_real_lab", 12, 80, 4, False),
        ("pp_compound_synthetic", "synthetic_demo", 6, 45, 4, True),
    ],
)
async def test_create_demo_project_e2e_airgapped_with_retrotest_and_optimization(
    test_env: tuple[AsyncClient, SeededTestEnv],
    monkeypatch: pytest.MonkeyPatch,
    template_id: str,
    expected_provenance: str,
    expected_ingredients: int,
    expected_batches: int,
    expected_targets: int,
    check_forbidden_pair: bool,
) -> None:
    """One-click demo creation imports local data, runs retrotest + Pareto optimization."""
    client, env = test_env
    _block_outbound_http(monkeypatch)

    headers_tech = await login_headers(
        client,
        email=env.tech_a_email,
        password=env.password,
        tenant_slug=env.tenant_a_slug,
    )

    resp = await client.post(
        f"/api/v1/projects/from-demo/{template_id}",
        headers=headers_tech,
        json={
            "run_retrotest": True,
            "run_optimization": True,
            "retrotest_mode": "kfold",
            "n_candidates": 6,
        },
    )
    assert resp.status_code == 201, resp.text
    data = resp.json()

    assert data["template_id"] == template_id
    assert data["data_provenance"] == expected_provenance
    assert data["imported_ingredients"] == expected_ingredients
    assert data["imported_batches"] == expected_batches
    assert data["imported_targets"] == expected_targets

    project = data["project"]
    project_id: str = project["id"]
    assert project["tenant_id"] == str(env.tenant_a_id)

    # Verify persisted ingredients, targets, and batches
    ing_resp = await client.get(f"/api/v1/projects/{project_id}/ingredients", headers=headers_tech)
    assert ing_resp.status_code == 200
    assert len(ing_resp.json()) == expected_ingredients

    tgt_resp = await client.get(f"/api/v1/projects/{project_id}/targets", headers=headers_tech)
    assert tgt_resp.status_code == 200
    assert len(tgt_resp.json()) == expected_targets

    batch_resp = await client.get(
        f"/api/v1/projects/{project_id}/batches?limit=500",
        headers=headers_tech,
    )
    assert batch_resp.status_code == 200
    batches_payload = batch_resp.json()
    assert batches_payload["total"] == expected_batches
    batches = batches_payload["items"]

    if check_forbidden_pair:
        # Synthetic dirty compound log: verify 2 outliers auto-excluded -> 43 usable batches
        excluded_codes = {b["batch_code"] for b in batches if b["excluded_from_training"]}
        assert excluded_codes == {"PP-T-031", "PP-T-040"}
        outlier_codes = {b["batch_code"] for b in batches if b["outlier_suspect"]}
        assert outlier_codes == {"PP-T-031", "PP-T-040"}

        # Verify censored <4.0 preserved on PP-T-027
        by_code = {b["batch_code"]: b for b in batches}
        props_027 = {p["property_name"]: p for p in by_code["PP-T-027"]["properties"]}
        charpy_027 = props_027["Удар Шарпи, кДж/м2"]
        assert charpy_027["censored_flag"] == "lt"
        assert charpy_027["censored_limit"] == pytest.approx(4.0)
        assert charpy_027["value"] == pytest.approx(2.0)

        # Verify forbidden pair POE_8150 <-> POE_CN_815 persisted
        pairs_resp = await client.get(
            f"/api/v1/projects/{project_id}/constraints/forbidden-pairs",
            headers=headers_tech,
        )
        assert pairs_resp.status_code == 200
        pairs = pairs_resp.json()
        assert len(pairs) == 1
        assert {pairs[0]["ingredient_a_code"], pairs[0]["ingredient_b_code"]} == {
            "POE_8150",
            "POE_CN_815",
        }

    # Verify RetrotestRun finished SUCCEEDED with valid R2, MAE, RMSE, PICP
    rt_accepted = data["retrotest_run"]
    assert rt_accepted is not None
    assert rt_accepted["queue"] == "gpu_compute"
    assert rt_accepted["status"] == "SUCCEEDED"

    rt_detail_resp = await client.get(
        f"/api/v1/projects/{project_id}/retrotest/{rt_accepted['run_id']}",
        headers=headers_tech,
    )
    assert rt_detail_resp.status_code == 200, rt_detail_resp.text
    rt_detail = rt_detail_resp.json()
    assert rt_detail["status"] == "SUCCEEDED"
    assert len(rt_detail["metrics"]) >= 1
    for metric in rt_detail["metrics"]:
        assert math.isfinite(metric["r2"])
        assert math.isfinite(metric["mae"]) and metric["mae"] >= 0.0
        assert math.isfinite(metric["rmse"]) and metric["rmse"] >= 0.0
        assert 0.0 <= metric["picp"] <= 1.0

    # Verify OptimizationRun finished SUCCEEDED with 6 valid candidates
    opt_accepted = data["optimization_run"]
    assert opt_accepted is not None
    assert opt_accepted["queue"] == "gpu_compute"
    assert opt_accepted["status"] == "SUCCEEDED"

    opt_detail_resp = await client.get(
        f"/api/v1/projects/{project_id}/optimizations/{opt_accepted['run_id']}",
        headers=headers_tech,
    )
    assert opt_detail_resp.status_code == 200, opt_detail_resp.text
    opt_detail = opt_detail_resp.json()
    assert opt_detail["status"] == "SUCCEEDED"
    assert opt_detail["retrotest_run_id"] == rt_accepted["run_id"]

    candidates = opt_detail["candidates"]
    assert len(candidates) == 6
    for cand in candidates:
        shares: dict[str, float] = cand["ingredient_shares"]
        total_share = sum(shares.values())
        assert abs(total_share - 100.0) <= 1e-3, (
            f"Candidate {cand['candidate_code']} sum={total_share}"
        )
        assert abs(cand["mass_sum_pct"] - 100.0) <= 1e-3

        if check_forbidden_pair:
            poe_orig = shares.get("POE_8150", 0.0)
            poe_cn = shares.get("POE_CN_815", 0.0)
            assert not (poe_orig > 1e-6 and poe_cn > 1e-6), (
                f"Forbidden pair violation in {cand['candidate_code']}: "
                f"POE_8150={poe_orig}, POE_CN_815={poe_cn}"
            )


@pytest.mark.asyncio
async def test_demo_project_tenant_isolation_rbac_and_edge_cases(
    test_env: tuple[AsyncClient, SeededTestEnv],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify tenant isolation (404 / 0 rows), viewer 403, unknown template 404, optional flags."""
    client, env = test_env
    _block_outbound_http(monkeypatch)

    headers_tech_a = await login_headers(
        client,
        email=env.tech_a_email,
        password=env.password,
        tenant_slug=env.tenant_a_slug,
    )
    headers_viewer_a = await login_headers(
        client,
        email=env.viewer_a_email,
        password=env.password,
        tenant_slug=env.tenant_a_slug,
    )
    headers_tech_b = await login_headers(
        client,
        email=env.tech_b_email,
        password=env.password,
        tenant_slug=env.tenant_b_slug,
    )

    # Viewer role receives 403 Forbidden
    viewer_resp = await client.post(
        "/api/v1/projects/from-demo/concrete_compressive_uci",
        headers=headers_viewer_a,
        json={"run_retrotest": False, "run_optimization": False},
    )
    assert viewer_resp.status_code == 403

    # Unknown template_id receives 404 Not Found
    unknown_resp = await client.post(
        "/api/v1/projects/from-demo/unknown_template_xyz",
        headers=headers_tech_a,
        json={"run_retrotest": False, "run_optimization": False},
    )
    assert unknown_resp.status_code == 404

    # Tenant A creates concrete_slump_uci with custom project name and no immediate ML runs
    create_resp = await client.post(
        "/api/v1/projects/from-demo/concrete_slump_uci",
        headers=headers_tech_a,
        json={
            "project_name": "Кастомный стенд Slump UCI",
            "run_retrotest": False,
            "run_optimization": False,
        },
    )
    assert create_resp.status_code == 201, create_resp.text
    created = create_resp.json()
    project_id: str = created["project"]["id"]
    assert created["project"]["name"] == "Кастомный стенд Slump UCI"
    assert created["imported_ingredients"] == 7
    assert created["imported_batches"] == 103
    assert created["imported_targets"] == 4
    assert created["retrotest_run"] is None
    assert created["optimization_run"] is None

    # Tenant B MUST receive 404 / 0 records for Tenant A's demo project
    b_proj = await client.get(f"/api/v1/projects/{project_id}", headers=headers_tech_b)
    assert b_proj.status_code == 404

    b_batches = await client.get(f"/api/v1/projects/{project_id}/batches", headers=headers_tech_b)
    assert b_batches.status_code == 404

    b_opts = await client.get(
        f"/api/v1/projects/{project_id}/optimizations",
        headers=headers_tech_b,
    )
    assert b_opts.status_code == 404

    b_rt = await client.get(
        f"/api/v1/projects/{project_id}/retrotest",
        headers=headers_tech_b,
    )
    assert b_rt.status_code == 404

    b_list = await client.get("/api/v1/projects", headers=headers_tech_b)
    assert b_list.status_code == 200
    assert len(b_list.json()) == 0
