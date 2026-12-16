"""Stage 3.5 E2E tests for Demo Templates catalog, air-gapped import, ML runs, RBAC, and RLS."""

from __future__ import annotations

import ast
import json
import math
from pathlib import Path
from typing import Any

import pytest
from httpx import AsyncClient

from tests.conftest import SeededTestEnv, login_headers

_REPO_ROOT = Path(__file__).resolve().parents[2]
_MANIFEST_PATH = _REPO_ROOT / "data" / "benchmarks" / "manifest.json"
_DEMOS_MODULE_PATH = _REPO_ROOT / "backend" / "app" / "api" / "v1" / "demos.py"

_FORBIDDEN_HTTP_MODULES: frozenset[str] = frozenset(
    {
        "httpx",
        "requests",
        "urllib",
        "urllib3",
        "aiohttp",
        "http.client",
    }
)

_ALL_TEMPLATE_EXPECTATIONS: list[tuple[str, str, str, int, int, int, tuple[str, str] | None]] = [
    ("wbm_drilling_fluids_zenodo", "petrochem_specialties", "open_real_lab", 12, 80, 4, None),
    ("asphalt_binder_fatigue_zenodo", "petrochem_specialties", "open_real_lab", 9, 80, 4, None),
    ("oxide_glass_uci", "petrochem_specialties", "open_real_lab", 8, 100, 2, None),
    ("concrete_compressive_uci", "coatings_construction", "open_real_lab", 7, 80, 2, None),
    ("concrete_slump_uci", "coatings_construction", "open_real_lab", 7, 103, 4, None),
    ("scm_microsilica_concrete_zenodo", "coatings_construction", "open_real_lab", 8, 80, 2, None),
    ("boxcrete_sustainable_meta", "coatings_construction", "open_real_lab", 7, 80, 3, None),
    ("liquisolid_tablets_zenodo", "pharma_biotech", "open_real_lab", 4, 80, 4, None),
    ("mab_excipients_viscosity_zenodo", "pharma_biotech", "open_real_lab", 5, 58, 3, None),
    (
        "oleogel_emulsions_zenodo",
        "cosmetics_household",
        "open_real_lab",
        4,
        79,
        3,
        ("BEESWAX", "CARNAUBA_WAX"),
    ),
    ("surfactant_mixed_micelles_p2surf", "cosmetics_household", "open_real_lab", 7, 104, 2, None),
    ("npk_fertilizer_casebase_zenodo", "agrochem", "open_real_lab", 4, 80, 4, None),
    ("liion_electrolytes_zenodo", "petrochem_specialties", "open_real_lab", 4, 120, 2, None),
    ("steel_mechanical_mendeley", "petrochem_specialties", "open_real_lab", 18, 120, 4, None),
    ("geopolymer_concrete_zenodo", "coatings_construction", "open_real_lab", 7, 100, 3, None),
    ("wbm_drilling_fluids_v2_zenodo", "petrochem_specialties", "open_real_lab", 12, 80, 5, None),
    (
        "pp_compound_synthetic",
        "petrochem_specialties",
        "synthetic_demo",
        6,
        45,
        4,
        ("POE_8150", "POE_CN_815"),
    ),
]


def test_airgapped_demo_assets_and_zero_http_client_imports() -> None:
    """Verify demos.py imports no outbound HTTP client and all manifest assets exist locally."""
    source_text = _DEMOS_MODULE_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source_text, filename=str(_DEMOS_MODULE_PATH))

    imported_modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_modules.add(alias.name)
                imported_modules.add(alias.name.split(".", maxsplit=1)[0])
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            imported_modules.add(node.module)
            imported_modules.add(node.module.split(".", maxsplit=1)[0])

    forbidden_found = imported_modules.intersection(_FORBIDDEN_HTTP_MODULES)
    assert not forbidden_found, (
        f"Air-gapped demos.py must not import HTTP client libraries: {sorted(forbidden_found)}"
    )

    assert _MANIFEST_PATH.is_file(), f"Missing local manifest: {_MANIFEST_PATH}"
    manifest = json.loads(_MANIFEST_PATH.read_text(encoding="utf-8"))
    templates = manifest["templates"]
    assert len(templates) == 17

    root_resolved = _REPO_ROOT.resolve()
    for tpl in templates:
        files_block: dict[str, str | None] = tpl["files"]
        for key in (
            "raw",
            "normalized_batches",
            "demo_slice",
            "prices_limits",
            "targets",
            "ratio_constraints",
        ):
            rel_path = files_block.get(key)
            if rel_path is None:
                continue
            assert not rel_path.startswith(("http://", "https://")), (
                f"Remote URL forbidden in manifest files[{key!r}] for {tpl['template_id']}"
            )
            asset_path = (_REPO_ROOT / rel_path).resolve()
            asset_path.relative_to(root_resolved)
            assert asset_path.is_file(), (
                f"Local asset missing for {tpl['template_id']} ({key}): {asset_path}"
            )


@pytest.mark.asyncio
async def test_list_demo_templates_all_17_metadata_and_auth(
    test_env: tuple[AsyncClient, SeededTestEnv],
) -> None:
    """GET /api/v1/demo-templates returns all 17 local templates across 5 verticals."""
    client, env = test_env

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

    assert len(templates) == 17
    by_id = {tpl["template_id"]: tpl for tpl in templates}
    expected_ids = {row[0] for row in _ALL_TEMPLATE_EXPECTATIONS}
    assert set(by_id.keys()) == expected_ids

    verticals = {tpl["vertical"] for tpl in templates}
    assert verticals == {
        "petrochem_specialties",
        "coatings_construction",
        "pharma_biotech",
        "cosmetics_household",
        "agrochem",
    }

    open_real = [t for t in templates if t["data_provenance"] == "open_real_lab"]
    synthetic = [t for t in templates if t["data_provenance"] == "synthetic_demo"]
    assert len(open_real) == 16
    assert len(synthetic) == 1

    for tpl in templates:
        assert isinstance(tpl["vertical_label_ru"], str) and tpl["vertical_label_ru"].strip()
        assert isinstance(tpl["normalization_note"], str) and tpl["normalization_note"].strip()
        assert isinstance(tpl["tags"], list) and len(tpl["tags"]) >= 1
        assert all(isinstance(tag, str) and tag.strip() for tag in tpl["tags"])
        assert len(tpl["target_names"]) >= 1
        assert len(tpl["highlights"]) >= 1

    for tpl in open_real:
        assert tpl["license"] in {"CC BY 4.0", "MIT"}
        assert isinstance(tpl["source_url"], str) and tpl["source_url"].startswith("https://")
        assert tpl["n_batches_demo"] >= 58
        assert tpl["ingredient_count"] >= 4

    syn = synthetic[0]
    assert syn["template_id"] == "pp_compound_synthetic"
    assert syn["source_url"] is None
    assert syn["has_forbidden_pairs"] is True
    assert syn["n_batches_demo"] == 45
    assert syn["ingredient_count"] == 6

    assert by_id["oleogel_emulsions_zenodo"]["has_forbidden_pairs"] is True


@pytest.mark.asyncio
async def test_list_demo_templates_vertical_and_provenance_filtering(
    test_env: tuple[AsyncClient, SeededTestEnv],
) -> None:
    """GET /api/v1/demo-templates supports exact ?vertical=... and ?provenance=... filters."""
    client, env = test_env
    viewer_headers = await login_headers(
        client,
        email=env.viewer_a_email,
        password=env.password,
        tenant_slug=env.tenant_a_slug,
    )

    pharma_resp = await client.get(
        "/api/v1/demo-templates",
        params={"vertical": "pharma_biotech"},
        headers=viewer_headers,
    )
    assert pharma_resp.status_code == 200, pharma_resp.text
    pharma = pharma_resp.json()
    assert len(pharma) == 2
    assert {t["template_id"] for t in pharma} == {
        "liquisolid_tablets_zenodo",
        "mab_excipients_viscosity_zenodo",
    }

    cosmetics_resp = await client.get(
        "/api/v1/demo-templates",
        params={"vertical": "cosmetics_household"},
        headers=viewer_headers,
    )
    assert cosmetics_resp.status_code == 200, cosmetics_resp.text
    cosmetics = cosmetics_resp.json()
    assert len(cosmetics) == 2
    assert {t["template_id"] for t in cosmetics} == {
        "oleogel_emulsions_zenodo",
        "surfactant_mixed_micelles_p2surf",
    }

    agro_resp = await client.get(
        "/api/v1/demo-templates",
        params={"vertical": "agrochem"},
        headers=viewer_headers,
    )
    assert agro_resp.status_code == 200, agro_resp.text
    agro = agro_resp.json()
    assert len(agro) == 1
    assert agro[0]["template_id"] == "npk_fertilizer_casebase_zenodo"

    open_resp = await client.get(
        "/api/v1/demo-templates",
        params={"provenance": "open_real_lab"},
        headers=viewer_headers,
    )
    assert open_resp.status_code == 200, open_resp.text
    open_items = open_resp.json()
    assert len(open_items) == 16
    assert all(t["data_provenance"] == "open_real_lab" for t in open_items)

    syn_resp = await client.get(
        "/api/v1/demo-templates",
        params={"provenance": "synthetic_demo"},
        headers=viewer_headers,
    )
    assert syn_resp.status_code == 200, syn_resp.text
    syn_items = syn_resp.json()
    assert len(syn_items) == 1
    assert syn_items[0]["template_id"] == "pp_compound_synthetic"

    combined_resp = await client.get(
        "/api/v1/demo-templates",
        params={"vertical": "petrochem_specialties", "provenance": "open_real_lab"},
        headers=viewer_headers,
    )
    assert combined_resp.status_code == 200, combined_resp.text
    combined = combined_resp.json()
    assert len(combined) == 6
    assert {t["template_id"] for t in combined} == {
        "wbm_drilling_fluids_zenodo",
        "asphalt_binder_fatigue_zenodo",
        "oxide_glass_uci",
        "liion_electrolytes_zenodo",
        "steel_mechanical_mendeley",
        "wbm_drilling_fluids_v2_zenodo",
    }

    empty_resp = await client.get(
        "/api/v1/demo-templates",
        params={"vertical": "unknown_vertical"},
        headers=viewer_headers,
    )
    assert empty_resp.status_code == 200
    assert empty_resp.json() == []

    invalid_prov_resp = await client.get(
        "/api/v1/demo-templates",
        params={"provenance": "fabricated_source"},
        headers=viewer_headers,
    )
    assert invalid_prov_resp.status_code == 422


@pytest.mark.asyncio
async def test_instantiate_all_17_demo_templates_clean_import_and_simplex_balance(
    test_env: tuple[AsyncClient, SeededTestEnv],
) -> None:
    """All 17 templates instantiate cleanly with simplex balance, pairs, and ratio constraints."""
    client, env = test_env
    headers_tech = await login_headers(
        client,
        email=env.tech_a_email,
        password=env.password,
        tenant_slug=env.tenant_a_slug,
    )

    for (
        template_id,
        expected_vertical,
        expected_provenance,
        expected_ingredients,
        expected_batches,
        expected_targets,
        expected_forbidden_pair,
    ) in _ALL_TEMPLATE_EXPECTATIONS:
        resp = await client.post(
            f"/api/v1/projects/from-demo/{template_id}",
            headers=headers_tech,
            json={
                "run_retrotest": False,
                "run_optimization": False,
            },
        )
        assert resp.status_code == 201, f"{template_id} failed: {resp.text}"
        data = resp.json()

        assert data["template_id"] == template_id
        assert data["data_provenance"] == expected_provenance
        assert data["project"]["vertical"] == expected_vertical
        assert data["imported_ingredients"] == expected_ingredients
        assert data["imported_batches"] == expected_batches
        assert data["imported_targets"] == expected_targets
        assert data["retrotest_run"] is None
        assert data["optimization_run"] is None

        project_id: str = data["project"]["id"]

        ing_resp = await client.get(
            f"/api/v1/projects/{project_id}/ingredients",
            headers=headers_tech,
        )
        assert ing_resp.status_code == 200
        assert len(ing_resp.json()) == expected_ingredients

        tgt_resp = await client.get(
            f"/api/v1/projects/{project_id}/targets",
            headers=headers_tech,
        )
        assert tgt_resp.status_code == 200
        assert len(tgt_resp.json()) == expected_targets

        batch_resp = await client.get(
            f"/api/v1/projects/{project_id}/batches?limit=500",
            headers=headers_tech,
        )
        assert batch_resp.status_code == 200
        batches_payload = batch_resp.json()
        assert batches_payload["total"] == expected_batches
        batches: list[dict[str, Any]] = batches_payload["items"]
        assert len(batches) == expected_batches

        if expected_provenance == "open_real_lab":
            for batch in batches:
                assert batch["mass_balance_error"] is False, (
                    f"{template_id} batch {batch['batch_code']} flagged mass_balance_error"
                )
                share_sum = sum(float(item["effective_share_pct"]) for item in batch["ingredients"])
                assert abs(share_sum - 100.0) <= 0.01, (
                    f"{template_id} batch {batch['batch_code']} sum={share_sum}"
                )
                assert batch["mass_sum_pct"] is not None
                assert abs(float(batch["mass_sum_pct"]) - 100.0) <= 0.01
        else:
            clean_batches = [b for b in batches if not b["mass_balance_error"]]
            assert len(clean_batches) >= 40
            for batch in clean_batches:
                share_sum = sum(float(item["effective_share_pct"]) for item in batch["ingredients"])
                assert abs(share_sum - 100.0) <= 0.01, (
                    f"{template_id} clean batch {batch['batch_code']} sum={share_sum}"
                )

        pairs_resp = await client.get(
            f"/api/v1/projects/{project_id}/constraints/forbidden-pairs",
            headers=headers_tech,
        )
        assert pairs_resp.status_code == 200
        pairs = pairs_resp.json()
        if expected_forbidden_pair is not None:
            assert len(pairs) == 1, f"{template_id} expected 1 forbidden pair, got {pairs}"
            assert {pairs[0]["ingredient_a_code"], pairs[0]["ingredient_b_code"]} == set(
                expected_forbidden_pair
            )
        else:
            assert pairs == [], f"{template_id} expected no forbidden pairs, got {pairs}"

        ratio_resp = await client.get(
            f"/api/v1/projects/{project_id}/ratio-constraints",
            headers=headers_tech,
        )
        assert ratio_resp.status_code == 200
        ratios = ratio_resp.json()
        if template_id == "geopolymer_concrete_zenodo":
            assert len(ratios) == 2, f"{template_id} expected 2 ratio constraints, got {ratios}"
            ratio_pairs = {(r["numerator_code"], r["denominator_code"]) for r in ratios}
            assert ratio_pairs == {
                ("NA2SIO3_SOL", "NAOH_SOL"),
                ("NA2SIO3_SOL", "FLY_ASH"),
            }
        else:
            assert ratios == [], f"{template_id} expected no ratio constraints, got {ratios}"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    (
        "template_id",
        "expected_provenance",
        "expected_ingredients",
        "expected_batches",
        "expected_targets",
        "forbidden_pair",
    ),
    [
        ("concrete_compressive_uci", "open_real_lab", 7, 80, 2, None),
        ("wbm_drilling_fluids_zenodo", "open_real_lab", 12, 80, 4, None),
        ("liquisolid_tablets_zenodo", "open_real_lab", 4, 80, 4, None),
        (
            "oleogel_emulsions_zenodo",
            "open_real_lab",
            4,
            79,
            3,
            ("BEESWAX", "CARNAUBA_WAX"),
        ),
        ("npk_fertilizer_casebase_zenodo", "open_real_lab", 4, 80, 4, None),
        (
            "pp_compound_synthetic",
            "synthetic_demo",
            6,
            45,
            4,
            ("POE_8150", "POE_CN_815"),
        ),
    ],
)
async def test_create_demo_project_e2e_airgapped_with_retrotest_and_optimization(
    test_env: tuple[AsyncClient, SeededTestEnv],
    template_id: str,
    expected_provenance: str,
    expected_ingredients: int,
    expected_batches: int,
    expected_targets: int,
    forbidden_pair: tuple[str, str] | None,
) -> None:
    """One-click demo creation across all 5 verticals runs retrotest + Pareto optimization."""
    client, env = test_env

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

    batch_resp = await client.get(
        f"/api/v1/projects/{project_id}/batches?limit=500",
        headers=headers_tech,
    )
    assert batch_resp.status_code == 200
    batches = batch_resp.json()["items"]

    if template_id == "pp_compound_synthetic":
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

    if forbidden_pair is not None:
        pairs_resp = await client.get(
            f"/api/v1/projects/{project_id}/constraints/forbidden-pairs",
            headers=headers_tech,
        )
        assert pairs_resp.status_code == 200
        pairs = pairs_resp.json()
        assert len(pairs) == 1
        assert {pairs[0]["ingredient_a_code"], pairs[0]["ingredient_b_code"]} == set(forbidden_pair)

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

        if forbidden_pair is not None:
            code_a, code_b = forbidden_pair
            share_a = shares.get(code_a, 0.0)
            share_b = shares.get(code_b, 0.0)
            assert not (share_a > 1e-6 and share_b > 1e-6), (
                f"Forbidden pair violation in {cand['candidate_code']}: "
                f"{code_a}={share_a}, {code_b}={share_b}"
            )


@pytest.mark.asyncio
async def test_demo_project_tenant_isolation_rbac_and_edge_cases(
    test_env: tuple[AsyncClient, SeededTestEnv],
) -> None:
    """Verify tenant isolation (404 / 0 rows), viewer 403, unknown template 404, optional flags."""
    client, env = test_env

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
