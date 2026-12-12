"""API, JWT authentication, RBAC role enforcement, CRUD, and cross-tenant isolation tests."""

from __future__ import annotations

import pytest
from httpx import AsyncClient

from tests.conftest import SeededTestEnv, login_headers


@pytest.mark.asyncio
async def test_health_and_jwt_auth_lifecycle(
    test_env: tuple[AsyncClient, SeededTestEnv],
) -> None:
    """Verify /health, /auth/login, /auth/refresh, /auth/me, and invalid credentials."""
    client, env = test_env

    health = await client.get("/health")
    assert health.status_code == 200
    h_body = health.json()
    assert h_body["status"] == "ok"
    assert h_body["db"] == "ok"
    assert h_body["redis"] == "eager"
    assert h_body["compute_backend"] == "local_cpu"

    # Invalid password rejected with 401
    bad_login = await client.post(
        "/api/v1/auth/login",
        json={
            "email": env.admin_a_email,
            "password": "wrong-password",
            "tenant_slug": env.tenant_a_slug,
        },
    )
    assert bad_login.status_code == 401

    # Valid login issues access + refresh tokens
    login_resp = await client.post(
        "/api/v1/auth/login",
        json={
            "email": env.admin_a_email,
            "password": env.password,
            "tenant_slug": env.tenant_a_slug,
        },
    )
    assert login_resp.status_code == 200
    data = login_resp.json()
    assert data["token_type"] == "bearer"
    assert data["user"]["email"] == env.admin_a_email
    assert data["user"]["role"] == "admin"
    assert data["user"]["tenant_slug"] == env.tenant_a_slug

    # /auth/me returns profile
    me_resp = await client.get(
        "/api/v1/auth/me",
        headers={"Authorization": f"Bearer {data['access_token']}"},
    )
    assert me_resp.status_code == 200
    assert me_resp.json()["id"] == data["user"]["id"]

    # Refresh token cannot be used as access token
    wrong_type = await client.get(
        "/api/v1/auth/me",
        headers={"Authorization": f"Bearer {data['refresh_token']}"},
    )
    assert wrong_type.status_code == 401

    # /auth/refresh rotates tokens cleanly
    refresh_resp = await client.post(
        "/api/v1/auth/refresh",
        json={"refresh_token": data["refresh_token"]},
    )
    assert refresh_resp.status_code == 200
    refreshed = refresh_resp.json()
    assert refreshed["access_token"]
    assert refreshed["refresh_token"]


@pytest.mark.asyncio
async def test_rbac_enforcement_and_crud_and_cross_tenant_isolation(
    test_env: tuple[AsyncClient, SeededTestEnv],
) -> None:
    """Verify viewer is read-only (403 on writes), CRUD works, and Tenant B cannot see Tenant A."""
    client, env = test_env

    admin_headers = await login_headers(
        client, email=env.admin_a_email, password=env.password, tenant_slug=env.tenant_a_slug
    )
    tech_headers = await login_headers(
        client, email=env.tech_a_email, password=env.password, tenant_slug=env.tenant_a_slug
    )
    viewer_headers = await login_headers(
        client, email=env.viewer_a_email, password=env.password, tenant_slug=env.tenant_a_slug
    )
    tenant_b_headers = await login_headers(
        client, email=env.tech_b_email, password=env.password, tenant_slug=env.tenant_b_slug
    )

    # Viewer blocked from creating projects (403)
    viewer_create = await client.post(
        "/api/v1/projects",
        headers=viewer_headers,
        json={"name": "Blocked Project", "vertical": "agrochem"},
    )
    assert viewer_create.status_code == 403

    # Technologist creates project (201)
    proj_resp = await client.post(
        "/api/v1/projects",
        headers=tech_headers,
        json={"name": "Alpha Compound", "vertical": "petrochem_specialties"},
    )
    assert proj_resp.status_code == 201
    project_id = proj_resp.json()["id"]

    # Viewer CAN read projects
    viewer_list = await client.get("/api/v1/projects", headers=viewer_headers)
    assert viewer_list.status_code == 200
    assert len(viewer_list.json()) == 1

    # Ingredient CRUD + viewer blocked on writes
    ing_payload_1 = {
        "canonical_code": "RESIN_A",
        "canonical_name": "Base Resin A",
        "category": "Base",
        "price_rub_per_kg": 150.0,
        "min_pct": 50.0,
        "max_pct": 90.0,
        "synonyms": ["Resin-A", "Смола А"],
    }
    assert (
        await client.post(
            f"/api/v1/projects/{project_id}/ingredients",
            headers=viewer_headers,
            json=ing_payload_1,
        )
    ).status_code == 403

    ing1_resp = await client.post(
        f"/api/v1/projects/{project_id}/ingredients",
        headers=tech_headers,
        json=ing_payload_1,
    )
    assert ing1_resp.status_code == 201
    ing1_id = ing1_resp.json()["id"]
    assert set(ing1_resp.json()["synonyms"]) == {"Resin-A", "Смола А"}

    ing2_resp = await client.post(
        f"/api/v1/projects/{project_id}/ingredients",
        headers=admin_headers,
        json={
            "canonical_code": "FILLER_B",
            "canonical_name": "Filler B",
            "category": "Filler",
            "price_rub_per_kg": 45.0,
            "min_pct": 5.0,
            "max_pct": 30.0,
        },
    )
    assert ing2_resp.status_code == 201
    ing2_id = ing2_resp.json()["id"]

    # Update ingredient price & synonyms
    patch_ing = await client.patch(
        f"/api/v1/projects/{project_id}/ingredients/{ing1_id}",
        headers=tech_headers,
        json={"price_rub_per_kg": 165.0, "synonyms": ["Resin-A-New"]},
    )
    assert patch_ing.status_code == 200
    assert patch_ing.json()["price_rub_per_kg"] == 165.0
    assert patch_ing.json()["synonyms"] == ["Resin-A-New"]

    # Forbidden pair CRUD (order normalized regardless of input order)
    pair_resp = await client.post(
        f"/api/v1/projects/{project_id}/constraints/forbidden-pairs",
        headers=tech_headers,
        json={"ingredient_a_id": ing2_id, "ingredient_b_id": ing1_id, "reason": "Incompatible"},
    )
    assert pair_resp.status_code == 201
    pair_id = pair_resp.json()["id"]

    # Group constraint CRUD
    grp_resp = await client.post(
        f"/api/v1/projects/{project_id}/constraints/groups",
        headers=tech_headers,
        json={
            "name": "Total Fillers",
            "category": "Filler",
            "ingredient_ids": [ing2_id],
            "min_sum_pct": 5.0,
            "max_sum_pct": 30.0,
        },
    )
    assert grp_resp.status_code == 201
    group_id = grp_resp.json()["id"]

    # Target spec CRUD
    tgt_resp = await client.post(
        f"/api/v1/projects/{project_id}/targets",
        headers=tech_headers,
        json={
            "property_name": "Impact Strength",
            "unit": "kJ/m2",
            "min_limit": 12.0,
            "direction": "maximize",
        },
    )
    assert tgt_resp.status_code == 201
    tgt_id = tgt_resp.json()["id"]

    upd_tgt = await client.patch(
        f"/api/v1/projects/{project_id}/targets/{tgt_id}",
        headers=tech_headers,
        json={"min_limit": 14.0},
    )
    assert upd_tgt.status_code == 200
    assert upd_tgt.json()["min_limit"] == 14.0

    # Cross-tenant API isolation: Tenant B MUST see 0 projects of Tenant A and get 404
    b_projects = await client.get("/api/v1/projects", headers=tenant_b_headers)
    assert b_projects.status_code == 200
    assert b_projects.json() == []

    assert (
        await client.get(f"/api/v1/projects/{project_id}", headers=tenant_b_headers)
    ).status_code == 404
    assert (
        await client.get(f"/api/v1/projects/{project_id}/ingredients", headers=tenant_b_headers)
    ).status_code == 404
    assert (
        await client.get(f"/api/v1/projects/{project_id}/targets", headers=tenant_b_headers)
    ).status_code == 404

    # Delete constraints, target, and ingredient cleanly
    assert (
        await client.delete(
            f"/api/v1/projects/{project_id}/constraints/forbidden-pairs/{pair_id}",
            headers=admin_headers,
        )
    ).status_code == 204
    assert (
        await client.delete(
            f"/api/v1/projects/{project_id}/constraints/groups/{group_id}",
            headers=admin_headers,
        )
    ).status_code == 204
    assert (
        await client.delete(
            f"/api/v1/projects/{project_id}/targets/{tgt_id}",
            headers=admin_headers,
        )
    ).status_code == 204
    assert (
        await client.delete(
            f"/api/v1/projects/{project_id}/ingredients/{ing2_id}",
            headers=admin_headers,
        )
    ).status_code == 204
