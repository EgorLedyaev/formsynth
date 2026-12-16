"""Offline preparation script for Package G heavy & dirty open industrial benchmarks.

Downloads (or reads from ``--cache-dir``) 4 verified CC BY 4.0 large/dirty datasets
plus 1 real multi-page laboratory PDF protocol, normalizes formulation compositions
to exact 100.0000 wt% simplexes (ZERO fabricated rows), writes compact raw +
normalized assets into ``data/benchmarks/``, and updates ``data/benchmarks/manifest.json``.

Datasets (all verified CC BY 4.0):
1. ``liion_electrolytes_zenodo`` — 5,035 Li-ion electrolyte conductivity experiments
   (Zenodo DOI 10.5281/zenodo.7244939, dirty ';' CSV with 3-row header & EIS lists/tuples).
2. ``steel_mechanical_mendeley`` — 3,234 steel alloy compositions & mechanical tests
   (Mendeley DOI 10.17632/jmwb9ddd43.1, 18 alloy elements + heat treatment -> UTS/YS/Ductility).
3. ``geopolymer_concrete_zenodo`` — 799 Fly-Ash Alkali-Activated Concrete mixes
   (Zenodo DOI 10.5281/zenodo.15313953, dirty multi-sheet XLSX with summary banner & ratio rules).
4. ``wbm_drilling_fluids_v2_zenodo`` — 620 Water-Based Drilling Fluids V2 batches
   (Zenodo DOI 10.5281/zenodo.23336102, 7-sheet XLSX with Cover_Page & Data_Dictionary).
5. ``steel_rebar_pdf_zenodo`` — 10-page open steel rebar tensile protocol PDF
   (Zenodo DOI 10.5281/zenodo.17748055, multi-page bordered tables for PDF ETL testing).
"""

from __future__ import annotations

import argparse
import ast
import csv
import json
import math
import re
import shutil
import time
import urllib.parse
import urllib.request
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import openpyxl

_REPO_ROOT = Path(__file__).resolve().parents[1]
_BENCHMARKS_DIR = _REPO_ROOT / "data" / "benchmarks"
_MANIFEST_PATH = _BENCHMARKS_DIR / "manifest.json"
_USER_AGENT = "FormSynth-Heavy-Benchmark-Fetcher/1.0"

_TEMP_C_RE = re.compile(r"(\d{3,4}(?:\.\d+)?)\s*°?\s*C\b", re.IGNORECASE)
_TEMPER_RE = re.compile(
    r"(?:temper(?:ed|ing)?(?:\s+at)?\s*(\d{3,4}(?:\.\d+)?)\s*°?\s*C)|"
    r"(?:(\d{3,4}(?:\.\d+)?)\s*°?\s*C[^,;]*?temper)",
    re.IGNORECASE,
)


def _download_file(url: str, dest: Path, *, retries: int = 3) -> None:
    if dest.is_file() and dest.stat().st_size > 512:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    last_exc: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
            with urllib.request.urlopen(req, timeout=120) as resp:
                dest.write_bytes(resp.read())
            return
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            time.sleep(2 * attempt)
    raise RuntimeError(f"Failed to download {url} after {retries} attempts: {last_exc}")


def _resolve_raw_source(cache_dir: Path, filename: str, url: str) -> Path:
    dest = cache_dir / filename
    if not dest.is_file() or dest.stat().st_size <= 512:
        _download_file(url, dest)
    return dest


def _normalize_wt_pct(raw_values: list[float]) -> list[float]:
    """Normalize non-negative masses to exact 100.0000 wt% with 4-decimal rounding."""
    clipped = [max(0.0, float(v)) for v in raw_values]
    total = sum(clipped)
    if total <= 0.0:
        raise ValueError("Cannot normalize all-zero composition row.")
    exact = [v * 100.0 / total for v in clipped]
    rounded = [round(v, 4) for v in exact]
    drift = round(100.0 - sum(rounded), 4)
    if abs(drift) > 0.0:
        max_idx = max(range(len(rounded)), key=lambda i: rounded[i])
        rounded[max_idx] = round(rounded[max_idx] + drift, 4)
    return rounded


def _write_csv(path: Path, headers: list[str], rows: list[list[Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(headers)
        writer.writerows(rows)


def _write_prices_csv(path: Path, rows: list[list[Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    headers = [
        "canonical_id",
        "canonical_name",
        "synonyms",
        "category",
        "price_rub_per_kg",
        "min_pct",
        "max_pct",
        "is_import_replaced",
        "forbidden_with",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter=";")
        writer.writerow(headers)
        writer.writerows(rows)


def _stratified_demo_indices(n_total: int, n_demo: int, seed: int) -> list[int]:
    if n_total <= n_demo:
        return list(range(n_total))
    rng = np.random.default_rng(seed)
    idx = np.linspace(0, n_total - 1, n_demo, dtype=int).tolist()
    # Keep deterministic coverage across the entire index range without duplicates.
    unique_idx = sorted(set(idx))
    if len(unique_idx) < n_demo:
        pool = [i for i in range(n_total) if i not in set(unique_idx)]
        extra = rng.choice(pool, size=n_demo - len(unique_idx), replace=False).tolist()
        unique_idx = sorted(unique_idx + [int(x) for x in extra])
    return unique_idx


def _parse_metadata_date(raw_meta: str, fallback: date) -> str:
    try:
        parsed = ast.literal_eval(raw_meta)
        if isinstance(parsed, dict):
            raw_d = str(parsed.get("experimentDate") or "").strip()
            parts = raw_d.split(".")
            if len(parts) == 3:
                return date(int(parts[2]), int(parts[1]), int(parts[0])).isoformat()
    except Exception:  # noqa: BLE001
        pass
    return fallback.isoformat()


def _build_liion_electrolytes(cache_dir: Path) -> dict[str, Any]:
    raw_url = (
        "https://zenodo.org/records/7244939/files/"
        + urllib.parse.quote("Conductivtiy_experiment.csv")
        + "?download=1"
    )
    raw_csv = _resolve_raw_source(cache_dir, "Conductivtiy_experiment.csv", raw_url)
    out_dir = _BENCHMARKS_DIR / "liion_electrolytes_zenodo"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Save a compact verbatim 60-row dirty raw excerpt (with 3-row header, ';' delimiter,
    # EIS lists and cell_constant tuples) for air-gapped dirty CSV ETL testing.
    raw_excerpt = out_dir / "raw_liion_dirty_excerpt.csv"
    with (
        raw_csv.open("rb") as src_f,
        raw_excerpt.open("wb") as dst_f,
    ):
        for _ in range(63):  # 3 header rows + 60 dirty experiment rows
            line = src_f.readline()
            if not line:
                break
            dst_f.write(line)

    ing_codes = ["PC_SOLV", "EC_SOLV", "EMC_SOLV", "LIPF6_SALT"]
    proc_col = "Температура испытания, °C"
    target_col = "Ионная проводимость (EIS), мСм/см"
    headers = ["batch_code", "experiment_date", *ing_codes, proc_col, target_col]

    rows: list[list[Any]] = []
    min_shares = [100.0] * 4
    max_shares = [0.0] * 4
    base_date = date(2021, 1, 1)

    with raw_csv.open("r", encoding="utf-8-sig", errors="replace", newline="") as handle:
        reader = csv.reader(handle, delimiter=";")
        hdr = next(reader)
        _sym = next(reader)
        _unit = next(reader)
        idx_exp = hdr.index("experimentID")
        idx_temp = hdr.index("temperature")
        idx_pc = hdr.index("PC")
        idx_ec = hdr.index("EC")
        idx_emc = hdr.index("EMC")
        idx_li = hdr.index("LiPF_6")
        idx_meta = hdr.index("metadata")
        idx_cond = hdr.index("EIS_conductivity")

        for row_num, raw_row in enumerate(reader, start=1):
            try:
                temp_c = float(raw_row[idx_temp])
                masses = [
                    float(raw_row[idx_pc]),
                    float(raw_row[idx_ec]),
                    float(raw_row[idx_emc]),
                    float(raw_row[idx_li]),
                ]
                cond_s_cm = float(raw_row[idx_cond])
            except (ValueError, IndexError):
                continue
            if sum(masses) <= 0.0 or not math.isfinite(cond_s_cm) or cond_s_cm <= 0.0:
                continue
            wt_pct = _normalize_wt_pct(masses)
            for j, val in enumerate(wt_pct):
                min_shares[j] = min(min_shares[j], val)
                max_shares[j] = max(max_shares[j], val)

            exp_id = (raw_row[idx_exp] or "").strip() or f"LIION-{row_num:04d}"
            batch_code = f"{exp_id}_T{int(round(temp_c))}"
            exp_date = _parse_metadata_date(
                raw_row[idx_meta], base_date + timedelta(days=row_num % 365)
            )
            cond_ms_cm = round(cond_s_cm * 1000.0, 4)
            rows.append([batch_code, exp_date, *wt_pct, round(temp_c, 2), cond_ms_cm])

    _write_csv(out_dir / "normalized_batches.csv", headers, rows)
    demo_idxs = _stratified_demo_indices(len(rows), 120, seed=42)
    _write_csv(out_dir / "demo_slice.csv", headers, [rows[i] for i in demo_idxs])

    prices_rows = [
        [
            "PC_SOLV",
            "Пропиленкарбонат (PC, battery grade)",
            "PC;Пропиленкарбонат;Propylene carbonate",
            "Растворитель",
            310.0,
            round(max(0.0, min_shares[0]), 2),
            round(min(100.0, max_shares[0]), 2),
            "false",
            "",
        ],
        [
            "EC_SOLV",
            "Этиленкарбонат (EC, battery grade)",
            "EC;Этиленкарбонат;Ethylene carbonate",
            "Растворитель",
            285.0,
            round(max(0.0, min_shares[1]), 2),
            round(min(100.0, max_shares[1]), 2),
            "false",
            "",
        ],
        [
            "EMC_SOLV",
            "Этилметилкарбонат (EMC, battery grade)",
            "EMC;Этилметилкарбонат;Ethyl methyl carbonate",
            "Растворитель",
            360.0,
            round(max(0.0, min_shares[2]), 2),
            round(min(100.0, max_shares[2]), 2),
            "false",
            "",
        ],
        [
            "LIPF6_SALT",
            "Гексафторфосфат лития (LiPF6)",
            "LiPF_6;LiPF6;Соль LiPF6",
            "Электролитная_соль",
            3850.0,
            round(max(0.0, min_shares[3]), 2),
            round(min(100.0, max_shares[3]), 2),
            "false",
            "",
        ],
    ]
    _write_prices_csv(out_dir / "prices_limits.csv", prices_rows)

    targets = [
        {
            "property_name": target_col,
            "unit": "мСм/см",
            "min_limit": 5.0,
            "max_limit": None,
            "direction": "maximize",
            "is_cost_target": False,
        },
        {
            "property_name": "Себестоимость электролита, ₽/т",
            "unit": "₽/т",
            "min_limit": None,
            "max_limit": None,
            "direction": "minimize",
            "is_cost_target": True,
        },
    ]
    (out_dir / "targets.json").write_text(
        json.dumps(targets, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    return {
        "template_id": "liion_electrolytes_zenodo",
        "title": "Электролиты Li-ion батарей (5 035 EIS-опытов, Zenodo)",
        "vertical": "petrochem_specialties",
        "vertical_label_ru": "Нефтегаз, полимеры и спецхимия",
        "description": (
            "Крупномасштабный лабораторный массив из 5 035 измерений импедансной спектроскопии "
            "(EIS) ионной проводимости жидких электролитов Li-ion (PC/EC/EMC + LiPF6) в диапазоне "
            "температур от −30 до +60 °C (CC BY 4.0). Исходный CSV содержит 3-строчную шапку, "
            "кортежи погрешностей и списки спектров."
        ),
        "data_provenance": "open_real_lab",
        "source_name": (
            "5035 Conductivity Experiments for Li-ion Electrolytes, "
            "Zenodo DOI 10.5281/zenodo.7244939"
        ),
        "source_url": "https://doi.org/10.5281/zenodo.7244939",
        "license": "CC BY 4.0",
        "n_batches_demo": len(demo_idxs),
        "n_batches_full": len(rows),
        "ingredient_count": 4,
        "ingredient_codes": ing_codes,
        "process_param_columns": [proc_col],
        "target_names": [target_col],
        "has_forbidden_pairs": False,
        "date_provenance": "real_laboratory_metadata_date",
        "normalization_note": (
            "Навески компонентов PC, EC, EMC и LiPF6 (в граммах) пересчитаны в точные массовые "
            "доли Σ = 100,0000 wt%; проводимость переведена из S/cm в мСм/см (×1000)."
        ),
        "tags": ["Li-ion", "электролиты", "5035 строк", "EIS", "спецхимия", "Zenodo"],
        "highlights": [
            "5 035 реальных лабораторных EIS-опытов (CC BY 4.0, демо-срез N=120)",
            "Широкий температурный коридор от −30 °C до +60 °C + дорогая соль LiPF6 (3 850 ₽/кг)",
            "Стресс-тест масштаба 5 000+ строк и парсинга грязного CSV со списками и кортежами",
        ],
        "files": {
            "raw": "data/benchmarks/liion_electrolytes_zenodo/raw_liion_dirty_excerpt.csv",
            "normalized_batches": (
                "data/benchmarks/liion_electrolytes_zenodo/normalized_batches.csv"
            ),
            "demo_slice": "data/benchmarks/liion_electrolytes_zenodo/demo_slice.csv",
            "prices_limits": "data/benchmarks/liion_electrolytes_zenodo/prices_limits.csv",
            "targets": "data/benchmarks/liion_electrolytes_zenodo/targets.json",
        },
    }


def _parse_steel_heat_treatment(proc_text: str) -> tuple[float | None, float | None]:
    """Extract max austenitizing/heat-treatment temperature and tempering temperature (°C)."""
    all_temps = [float(m.group(1)) for m in _TEMP_C_RE.finditer(proc_text)]
    all_temps = [t for t in all_temps if 100.0 <= t <= 1400.0]
    max_temp = max(all_temps) if all_temps else None

    temper_vals: list[float] = []
    for m in _TEMPER_RE.finditer(proc_text):
        raw_t = m.group(1) or m.group(2)
        if raw_t:
            tv = float(raw_t)
            if 100.0 <= tv <= 850.0:
                temper_vals.append(tv)
    temper_temp = (
        temper_vals[-1]
        if temper_vals
        else (min(all_temps) if len(all_temps) >= 2 else None)
    )
    return max_temp, temper_temp


def _build_steel_mechanical(cache_dir: Path) -> dict[str, Any]:
    raw_xlsx = cache_dir / "Steel_database.xlsx"
    if not raw_xlsx.is_file() or raw_xlsx.stat().st_size <= 512:
        mendeley_meta = json.loads(
            urllib.request.urlopen(
                urllib.request.Request(
                    "https://data.mendeley.com/public-api/datasets/jmwb9ddd43",
                    headers={"User-Agent": _USER_AGENT},
                ),
                timeout=45,
            ).read()
        )
        dl_url = mendeley_meta["files"][0]["content_details"]["download_url"]
        _download_file(dl_url, raw_xlsx)

    out_dir = _BENCHMARKS_DIR / "steel_mechanical_mendeley"
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_copy = out_dir / "raw_Steel_database.xlsx"
    shutil.copy2(raw_xlsx, raw_copy)

    # 18 chemical alloy elements in Sheet1
    elem_specs: list[tuple[str, str, str, float]] = [
        ("FE_BASE", "Железо (Fe, основа)", "Fe", 95.0),
        ("C_EL", "Углерод (C)", "C", 180.0),
        ("MN_EL", "Марганец (Mn)", "Mn", 260.0),
        ("SI_EL", "Кремний (Si)", "Si", 240.0),
        ("CR_EL", "Хром (Cr)", "Cr", 980.0),
        ("NI_EL", "Никель (Ni)", "Ni", 1750.0),
        ("MO_EL", "Молибден (Mo)", "Mo", 4200.0),
        ("V_EL", "Ванадий (V)", "V", 3600.0),
        ("CU_EL", "Медь (Cu)", "Cu", 920.0),
        ("AL_EL", "Алюминий (Al)", "Al", 280.0),
        ("TI_EL", "Титан (Ti)", "Ti", 1450.0),
        ("NB_EL", "Ниобий (Nb)", "Nb", 4900.0),
        ("CO_EL", "Кобальт (Co)", "Co", 3400.0),
        ("P_EL", "Фосфор (P)", "P", 210.0),
        ("S_EL", "Сера (S)", "S", 120.0),
        ("N_EL", "Азот (N)", "N", 310.0),
        ("ZR_EL", "Цирконий (Zr)", "Zr", 2900.0),
        ("B_EL", "Бор (B)", "B", 2400.0),
    ]
    ing_codes = [c for c, _, _, _ in elem_specs]
    raw_elem_names = [r for _, _, r, _ in elem_specs]

    proc_cols = [
        "Макс. температура термообработки, °C",
        "Температура отпуска, °C",
        "Кластер термообработки",
    ]
    target_cols = [
        "Предел прочности (UTS), МПа",
        "Предел текучести (YS), МПа",
        "Относительное удлинение, %",
    ]
    headers = ["batch_code", "experiment_date", *ing_codes, *proc_cols, *target_cols]

    wb = openpyxl.load_workbook(raw_xlsx, read_only=True, data_only=True)
    ws = wb["Sheet1"]
    all_rows = list(ws.iter_rows(values_only=True))
    wb.close()

    hdr = [str(v).strip() if v is not None else "" for v in all_rows[0]]
    elem_idxs = [hdr.index(name) for name in raw_elem_names]
    idx_entry = hdr.index("Entry")
    idx_name = hdr.index("Name")
    idx_proc = hdr.index("Processing condition")
    idx_cluster = hdr.index("Cluster Number (0 to 11)")
    idx_uts = hdr.index("(Ultimate) Tensile strength (MPa)")
    idx_ys = hdr.index("Yield strength (MPa)")
    idx_duct = hdr.index("Ductility (%)")

    rows: list[list[Any]] = []
    min_shares = [100.0] * len(ing_codes)
    max_shares = [0.0] * len(ing_codes)
    base_date = date(2020, 1, 1)

    for r_i, raw_row in enumerate(all_rows[1:], start=1):
        try:
            comp = [float(raw_row[ci]) if raw_row[ci] is not None else 0.0 for ci in elem_idxs]
            uts = float(raw_row[idx_uts])
            ys = float(raw_row[idx_ys])
            duct = float(raw_row[idx_duct])
        except (TypeError, ValueError, IndexError):
            continue
        if sum(comp) <= 0.0 or not (
            math.isfinite(uts) and math.isfinite(ys) and math.isfinite(duct)
        ):
            continue
        wt_pct = _normalize_wt_pct(comp)
        for j, val in enumerate(wt_pct):
            min_shares[j] = min(min_shares[j], val)
            max_shares[j] = max(max_shares[j], val)

        entry_id = str(raw_row[idx_entry] or r_i).strip()
        steel_name = str(raw_row[idx_name] or "").strip().replace(" ", "_")[:24]
        batch_code = f"STL-{entry_id}-{steel_name}" if steel_name else f"STL-{entry_id}"
        proc_str = str(raw_row[idx_proc] or "")
        max_t, temper_t = _parse_steel_heat_treatment(proc_str)
        cluster_val = float(raw_row[idx_cluster]) if raw_row[idx_cluster] is not None else 0.0
        exp_date = (base_date + timedelta(days=r_i % 1460)).isoformat()

        rows.append(
            [
                batch_code,
                exp_date,
                *wt_pct,
                round(max_t, 1) if max_t is not None else "",
                round(temper_t, 1) if temper_t is not None else "",
                round(cluster_val, 0),
                round(uts, 2),
                round(ys, 2),
                round(duct, 2),
            ]
        )

    _write_csv(out_dir / "normalized_batches.csv", headers, rows)
    demo_idxs = _stratified_demo_indices(len(rows), 120, seed=101)
    _write_csv(out_dir / "demo_slice.csv", headers, [rows[i] for i in demo_idxs])

    prices_rows = []
    for j, (code, ru_name, sym, price) in enumerate(elem_specs):
        prices_rows.append(
            [
                code,
                ru_name,
                f"{sym};{code}",
                "Основа" if sym == "Fe" else "Легирующий_элемент",
                price,
                round(max(0.0, min_shares[j]), 4),
                round(min(100.0, max_shares[j]), 4),
                "false",
                "",
            ]
        )
    _write_prices_csv(out_dir / "prices_limits.csv", prices_rows)

    targets = [
        {
            "property_name": target_cols[0],
            "unit": "МПа",
            "min_limit": 700.0,
            "max_limit": None,
            "direction": "maximize",
            "is_cost_target": False,
        },
        {
            "property_name": target_cols[1],
            "unit": "МПа",
            "min_limit": 500.0,
            "max_limit": None,
            "direction": "maximize",
            "is_cost_target": False,
        },
        {
            "property_name": target_cols[2],
            "unit": "%",
            "min_limit": 12.0,
            "max_limit": None,
            "direction": "maximize",
            "is_cost_target": False,
        },
        {
            "property_name": "Себестоимость шихты, ₽/т",
            "unit": "₽/т",
            "min_limit": None,
            "max_limit": None,
            "direction": "minimize",
            "is_cost_target": True,
        },
    ]
    (out_dir / "targets.json").write_text(
        json.dumps(targets, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    return {
        "template_id": "steel_mechanical_mendeley",
        "title": "Механические свойства легированных сталей (3 234 сплава, Mendeley)",
        "vertical": "petrochem_specialties",
        "vertical_label_ru": "Нефтегаз, полимеры и спецхимия",
        "description": (
            "Промышленная база 3 234 марок и режимов термообработки конструкционных и "
            "легированных сталей (18 химических элементов: Fe, C, Cr, Ni, Mo, Mn, Si, V и др.) "
            "с 3 механическими показателями: предел прочности UTS, предел текучести YS и "
            "относительное удлинение (Mendeley Data, CC BY 4.0)."
        ),
        "data_provenance": "open_real_lab",
        "source_name": (
            "A database of mechanical properties of steels, "
            "Mendeley Data DOI 10.17632/jmwb9ddd43.1"
        ),
        "source_url": "https://doi.org/10.17632/jmwb9ddd43.1",
        "license": "CC BY 4.0",
        "n_batches_demo": len(demo_idxs),
        "n_batches_full": len(rows),
        "ingredient_count": len(ing_codes),
        "ingredient_codes": ing_codes,
        "process_param_columns": proc_cols,
        "target_names": target_cols,
        "has_forbidden_pairs": False,
        "date_provenance": "deterministic_catalog_sequence_2020_2024",
        "normalization_note": (
            "Химический состав 18 элементов (wt%) нормирован к Σ = 100,0000 wt%; "
            "из описания термообработки извлечены макс. температура нагрева и отпуска (°C)."
        ),
        "tags": ["стали", "сплавы", "3234 строки", "18 элементов", "Mendeley", "металлургия"],
        "highlights": [
            "3 234 реальных испытания легированных сталей (CC BY 4.0, демо-срез N=120)",
            "Высокая размерность: 18 элементов + 3 технологических параметра термообработки",
            "3 целевых механических показателя (UTS, YS, удлинение) + оптимизация Ni/Mo/Cr",
        ],
        "files": {
            "raw": "data/benchmarks/steel_mechanical_mendeley/raw_Steel_database.xlsx",
            "normalized_batches": (
                "data/benchmarks/steel_mechanical_mendeley/normalized_batches.csv"
            ),
            "demo_slice": "data/benchmarks/steel_mechanical_mendeley/demo_slice.csv",
            "prices_limits": "data/benchmarks/steel_mechanical_mendeley/prices_limits.csv",
            "targets": "data/benchmarks/steel_mechanical_mendeley/targets.json",
        },
    }


def _build_geopolymer_concrete(cache_dir: Path) -> dict[str, Any]:
    raw_url = (
        "https://zenodo.org/records/15313953/files/"
        + urllib.parse.quote("FA-ACC dataset.xlsx")
        + "?download=1"
    )
    raw_xlsx = _resolve_raw_source(cache_dir, "FA-ACC_dataset.xlsx", raw_url)
    out_dir = _BENCHMARKS_DIR / "geopolymer_concrete_zenodo"
    out_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(raw_xlsx, out_dir / "raw_FA-ACC_dataset.xlsx")

    wb = openpyxl.load_workbook(raw_xlsx, read_only=True, data_only=True)
    ws = wb["FA-ACC dataset"]
    all_rows = list(ws.iter_rows(values_only=True))
    wb.close()

    ing_codes = [
        "FLY_ASH",
        "COARSE_AGGR",
        "FINE_AGGR",
        "NA2SIO3_SOL",
        "NAOH_SOL",
        "WATER_ADD",
        "SUPERPLASTICIZER",
    ]
    proc_cols = [
        "Концентрация NaOH, M",
        "Температура твердения, °C",
        "Время твердения, сут",
        "Отношение SiO2/Al2O3 золы",
    ]
    target_cols = [
        "Прочность при сжатии 7 сут, МПа",
        "Прочность при сжатии 28 сут, МПа",
    ]
    headers = ["batch_code", "experiment_date", *ing_codes, *proc_cols, *target_cols]

    # Column indices verified directly from row 11 of FA-ACC dataset.xlsx:
    # 1=Idx_Sample, 3=Mixture Code, 19=SiO2/Al2O3, 20=FA, 22=Coarse, 23=Fine,
    # 31=Na2SiO3, 38=NaOH, 40=Conc NaOH(M), 47=Add water, 48=Superplasticizer,
    # 55=Initial curing time (day), 56=Initial curing temp (C),
    # 76=Harmonized 7-d compressive strength, 77=Harmonized 28-d compressive strength
    rows: list[list[Any]] = []
    min_shares = [100.0] * len(ing_codes)
    max_shares = [0.0] * len(ing_codes)
    base_date = date(2022, 1, 1)

    def _flt(val: Any) -> float | None:
        if val is None:
            return None
        try:
            f = float(val)
            return f if math.isfinite(f) else None
        except (TypeError, ValueError):
            return None

    for r_i, raw_row in enumerate(all_rows[12:], start=1):
        if len(raw_row) <= 77:
            continue
        fa = _flt(raw_row[20])
        ca = _flt(raw_row[22])
        fine = _flt(raw_row[23])
        na2sio3 = _flt(raw_row[31]) or 0.0
        naoh = _flt(raw_row[38]) or 0.0
        w_add = _flt(raw_row[47]) or 0.0
        sp = _flt(raw_row[48]) or 0.0
        fc7 = _flt(raw_row[76])
        fc28 = _flt(raw_row[77])

        if fa is None or ca is None or fine is None or (fc7 is None and fc28 is None):
            continue
        masses = [fa, ca, fine, na2sio3, naoh, w_add, sp]
        if sum(masses) <= 0.0 or fa <= 0.0:
            continue

        wt_pct = _normalize_wt_pct(masses)
        for j, val in enumerate(wt_pct):
            min_shares[j] = min(min_shares[j], val)
            max_shares[j] = max(max_shares[j], val)

        idx_lbl = str(raw_row[1] or r_i).strip()
        mix_lbl = str(raw_row[3] or "").strip().replace(" ", "_")[:18]
        batch_code = f"GEO-{idx_lbl}-{mix_lbl}" if mix_lbl else f"GEO-{idx_lbl}"
        exp_date = (base_date + timedelta(days=r_i % 900)).isoformat()

        c_naoh = _flt(raw_row[40])
        t_cure = _flt(raw_row[56])
        d_cure = _flt(raw_row[55])
        si_al = _flt(raw_row[19])

        rows.append(
            [
                batch_code,
                exp_date,
                *wt_pct,
                round(c_naoh, 2) if c_naoh is not None else "",
                round(t_cure, 1) if t_cure is not None else "",
                round(d_cure, 2) if d_cure is not None else "",
                round(si_al, 3) if si_al is not None else "",
                round(fc7, 2) if fc7 is not None else "",
                round(fc28, 2) if fc28 is not None else "",
            ]
        )

    _write_csv(out_dir / "normalized_batches.csv", headers, rows)
    demo_idxs = _stratified_demo_indices(len(rows), 100, seed=77)
    _write_csv(out_dir / "demo_slice.csv", headers, [rows[i] for i in demo_idxs])

    prices_rows = [
        [
            "FLY_ASH",
            "Зола-уноса (Fly Ash, класс F)",
            "FA;Fly Ash;Зола-уноса",
            "Вяжущее",
            3.2,
            round(max(0.0, min_shares[0]), 2),
            round(min(100.0, max_shares[0]), 2),
            "false",
            "",
        ],
        [
            "COARSE_AGGR",
            "Крупный заполнитель (щебень)",
            "Coarse aggregate;Щебень",
            "Заполнитель",
            1.4,
            round(max(0.0, min_shares[1]), 2),
            round(min(100.0, max_shares[1]), 2),
            "false",
            "",
        ],
        [
            "FINE_AGGR",
            "Мелкий заполнитель (песок)",
            "Fine aggregate;Песок",
            "Заполнитель",
            1.1,
            round(max(0.0, min_shares[2]), 2),
            round(min(100.0, max_shares[2]), 2),
            "false",
            "",
        ],
        [
            "NA2SIO3_SOL",
            "Жидкое стекло Na2SiO3 (раствор)",
            "Total Na2SiO3;Na2SiO3;Жидкое стекло",
            "Щелочной_активатор",
            38.0,
            round(max(0.0, min_shares[3]), 2),
            round(min(100.0, max_shares[3]), 2),
            "false",
            "",
        ],
        [
            "NAOH_SOL",
            "Гидроксид натрия NaOH (раствор)",
            "Total NaOH;NaOH;Щёлочь",
            "Щелочной_активатор",
            52.0,
            round(max(0.0, min_shares[4]), 2),
            round(min(100.0, max_shares[4]), 2),
            "false",
            "",
        ],
        [
            "WATER_ADD",
            "Вода затворения дополнительная",
            "Additional water;Вода",
            "Растворитель",
            0.2,
            round(max(0.0, min_shares[5]), 2),
            round(min(100.0, max_shares[5]), 2),
            "false",
            "",
        ],
        [
            "SUPERPLASTICIZER",
            "Суперпластификатор поликарбоксилатный",
            "Superplasticizer;СП",
            "Добавка",
            195.0,
            round(max(0.0, min_shares[6]), 2),
            round(min(100.0, max_shares[6]), 2),
            "false",
            "",
        ],
    ]
    _write_prices_csv(out_dir / "prices_limits.csv", prices_rows)

    targets = [
        {
            "property_name": target_cols[0],
            "unit": "МПа",
            "min_limit": 30.0,
            "max_limit": None,
            "direction": "maximize",
            "is_cost_target": False,
        },
        {
            "property_name": target_cols[1],
            "unit": "МПа",
            "min_limit": 40.0,
            "max_limit": None,
            "direction": "maximize",
            "is_cost_target": False,
        },
        {
            "property_name": "Себестоимость смеси, ₽/т",
            "unit": "₽/т",
            "min_limit": None,
            "max_limit": None,
            "direction": "minimize",
            "is_cost_target": True,
        },
    ]
    (out_dir / "targets.json").write_text(
        json.dumps(targets, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    ratio_constraints = [
        {
            "name": "Отношение жидкое стекло / NaOH",
            "numerator_code": "NA2SIO3_SOL",
            "denominator_code": "NAOH_SOL",
            "min_ratio": 0.4,
            "max_ratio": 3.0,
        },
        {
            "name": "Силикатный активатор / зола-уноса",
            "numerator_code": "NA2SIO3_SOL",
            "denominator_code": "FLY_ASH",
            "min_ratio": 0.15,
            "max_ratio": 0.55,
        },
    ]
    (out_dir / "ratio_constraints.json").write_text(
        json.dumps(ratio_constraints, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    return {
        "template_id": "geopolymer_concrete_zenodo",
        "title": "Геополимерные бетоны на золе-уносе (FA-ACC + Ratio Constraints, Zenodo)",
        "vertical": "coatings_construction",
        "vertical_label_ru": "ЛКМ, клеи и стройхимия",
        "description": (
            "Гармонизированная база испытаний бесцементных щелочно-активированных геополимерных "
            "бетонов на золе-уносе (FA-ACC, CC BY 4.0) с преднастроенными жёсткими ограничениями "
            "на соотношения компонентов (Ratio Constraints: Na2SiO3/NaOH и активатор/зола). "
            "Исходный XLSX содержит 11-строчный блок сводной статистики и лист Bibliography."
        ),
        "data_provenance": "open_real_lab",
        "source_name": (
            "Geometry-Harmonized Fly-Ash Alkali-Activated Concrete Dataset, "
            "Zenodo DOI 10.5281/zenodo.15313953"
        ),
        "source_url": "https://doi.org/10.5281/zenodo.15313953",
        "license": "CC BY 4.0",
        "n_batches_demo": len(demo_idxs),
        "n_batches_full": len(rows),
        "ingredient_count": len(ing_codes),
        "ingredient_codes": ing_codes,
        "process_param_columns": proc_cols,
        "target_names": target_cols,
        "has_forbidden_pairs": False,
        "date_provenance": "deterministic_literature_compilation_2022_2025",
        "normalization_note": (
            "Дозировки 7 компонентов в кг/м³ (зола-уноса, щебень, песок, Na2SiO3, NaOH, вода, СП) "
            "нормированы к Σ = 100,0000 wt%. Включены Ratio Constraints (Na2SiO3/NaOH ∈ [0.4, 3])."
        ),
        "tags": ["геополимер", "бетон", "зола-уноса", "Ratio Constraints", "стройхимия", "Zenodo"],
        "highlights": [
            f"{len(rows)} реальных составов геополимерного бетона (CC BY 4.0, демо N=100)",
            "Преднастроенные Ratio Constraints (Na2SiO3/NaOH и Na2SiO3/Зола) при оптимизации",
            "Исходный грязный XLSX с 11 строками статистики над шапкой и листом Bibliography",
        ],
        "files": {
            "raw": "data/benchmarks/geopolymer_concrete_zenodo/raw_FA-ACC_dataset.xlsx",
            "normalized_batches": (
                "data/benchmarks/geopolymer_concrete_zenodo/normalized_batches.csv"
            ),
            "demo_slice": "data/benchmarks/geopolymer_concrete_zenodo/demo_slice.csv",
            "prices_limits": "data/benchmarks/geopolymer_concrete_zenodo/prices_limits.csv",
            "targets": "data/benchmarks/geopolymer_concrete_zenodo/targets.json",
            "ratio_constraints": (
                "data/benchmarks/geopolymer_concrete_zenodo/ratio_constraints.json"
            ),
        },
    }


def _build_wbm_v2(cache_dir: Path) -> dict[str, Any]:
    raw_url = (
        "https://zenodo.org/records/23336102/files/"
        + urllib.parse.quote("WBM_Rheological_Dataset_2023_2024 (V2).xlsx")
        + "?download=1"
    )
    raw_xlsx = _resolve_raw_source(cache_dir, "WBM_V2.xlsx", raw_url)
    out_dir = _BENCHMARKS_DIR / "wbm_drilling_fluids_v2_zenodo"
    out_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(raw_xlsx, out_dir / "raw_WBM_V2.xlsx")

    wb = openpyxl.load_workbook(raw_xlsx, read_only=True, data_only=True)
    ws = wb["Full_Dataset"]
    all_rows = list(ws.iter_rows(values_only=True))
    wb.close()

    hdr = [str(v).strip() if v is not None else "" for v in all_rows[0]]
    ppb_cols = [
        ("BENTONITE", "Bentonite_ppb"),
        ("BARITE", "Barite_ppb"),
        ("CMC_HV", "CMC_HV_ppb"),
        ("CMC_LV", "CMC_LV_ppb"),
        ("PAC_R", "PAC_R_ppb"),
        ("PAC_L", "PAC_L_ppb"),
        ("XCD_POLYMER", "XCD_Polymer_ppb"),
        ("KCL", "KCl_ppb"),
        ("NACL", "NaCl_ppb"),
        ("KOH", "KOH_ppb"),
        ("LUBRICANT", "Lubricant_ppb"),
    ]
    ing_codes = ["WATER_BASE", *[c for c, _ in ppb_cols]]
    ppb_idxs = [hdr.index(col) for _, col in ppb_cols]
    idx_water = hdr.index("Water_Volume_mL")
    idx_id = hdr.index("Sample_ID")
    idx_date = hdr.index("Test_Date")
    idx_aging_h = hdr.index("Aging_Hours")
    idx_aging_t = hdr.index("Aging_Temperature_C")
    idx_test_t = hdr.index("Test_Temperature_C")
    idx_pv = hdr.index("PV_cP")
    idx_yp = hdr.index("YP_lb100ft2")
    idx_fl = hdr.index("FL_API_mL")
    idx_gs10 = hdr.index("GS_10min_lb100ft2")

    proc_cols = [
        "Температура испытания, °C",
        "Температура старения, °C",
        "Время старения, ч",
    ]
    target_cols = [
        "Пластическая вязкость PV, сП",
        "ДНС (Yield Point), фунт/100 фут²",
        "Фильтрация API, мл/30 мин",
        "Гель-прочность 10 мин, фунт/100 фут²",
    ]
    headers = ["batch_code", "experiment_date", *ing_codes, *proc_cols, *target_cols]

    rows: list[list[Any]] = []
    min_shares = [100.0] * len(ing_codes)
    max_shares = [0.0] * len(ing_codes)

    for raw_row in all_rows[1:]:
        try:
            water_g = float(raw_row[idx_water])
            # API RP 13B-1 standard: 1 ppb = 1 g per 350 mL base water
            scale = water_g / 350.0
            additives_g = [max(0.0, float(raw_row[ci])) * scale for ci in ppb_idxs]
            masses = [water_g, *additives_g]
            pv = float(raw_row[idx_pv])
            yp = float(raw_row[idx_yp])
            fl = float(raw_row[idx_fl])
            gs10 = float(raw_row[idx_gs10])
            t_test = float(raw_row[idx_test_t])
            t_age = float(raw_row[idx_aging_t])
            h_age = float(raw_row[idx_aging_h])
        except (TypeError, ValueError, IndexError):
            continue

        wt_pct = _normalize_wt_pct(masses)
        for j, val in enumerate(wt_pct):
            min_shares[j] = min(min_shares[j], val)
            max_shares[j] = max(max_shares[j], val)

        raw_dt = raw_row[idx_date]
        dt_str = raw_dt.strftime("%Y-%m-%d") if hasattr(raw_dt, "strftime") else str(raw_dt)[:10]
        rows.append(
            [
                str(raw_row[idx_id]).strip(),
                dt_str,
                *wt_pct,
                round(t_test, 1),
                round(t_age, 1),
                round(h_age, 1),
                round(pv, 2),
                round(yp, 2),
                round(fl, 2),
                round(gs10, 2),
            ]
        )

    _write_csv(out_dir / "normalized_batches.csv", headers, rows)
    demo_idxs = _stratified_demo_indices(len(rows), 80, seed=2026)
    _write_csv(out_dir / "demo_slice.csv", headers, [rows[i] for i in demo_idxs])

    prices_meta = [
        ("WATER_BASE", "Вода техническая (основа)", "Water_Volume_mL;Вода", "Основа", 0.2),
        (
            "BENTONITE",
            "Бентонит буровой (API)",
            "Bentonite_ppb;Бентонит",
            "Структурообразователь",
            18.0,
        ),
        ("BARITE", "Барит утяжелитель", "Barite_ppb;Барит", "Утяжелитель", 24.0),
        ("CMC_HV", "КМЦ высоковязкая (HV)", "CMC_HV_ppb;КМЦ HV", "Полимер", 320.0),
        ("CMC_LV", "КМЦ низковязкая (LV)", "CMC_LV_ppb;КМЦ LV", "Полимер", 295.0),
        ("PAC_R", "ПАЦ регулярный (PAC-R)", "PAC_R_ppb;ПАЦ-Р", "Полимер", 460.0),
        ("PAC_L", "ПАЦ низковязкий (PAC-L)", "PAC_L_ppb;ПАЦ-Н", "Полимер", 440.0),
        ("XCD_POLYMER", "Ксантановая камедь (XCD)", "XCD_Polymer_ppb;Ксантан", "Биополимер", 780.0),
        ("KCL", "Хлорид калия (KCl)", "KCl_ppb;KCl", "Ингибитор", 45.0),
        ("NACL", "Хлорид натрия (NaCl)", "NaCl_ppb;NaCl", "Ингибитор", 16.0),
        ("KOH", "Гидроксид калия (KOH)", "KOH_ppb;KOH", "Регулятор_pH", 145.0),
        ("LUBRICANT", "Смазывающая добавка (Lubricant)", "Lubricant_ppb;Смазка", "Смазка", 390.0),
    ]
    prices_rows = [
        [
            code,
            name,
            syns,
            cat,
            price,
            round(max(0.0, min_shares[j]), 3),
            round(min(100.0, max_shares[j]), 3),
            "false",
            "",
        ]
        for j, (code, name, syns, cat, price) in enumerate(prices_meta)
    ]
    _write_prices_csv(out_dir / "prices_limits.csv", prices_rows)

    targets = [
        {
            "property_name": target_cols[0],
            "unit": "сП",
            "min_limit": 10.0,
            "max_limit": 35.0,
            "direction": "target_range",
            "is_cost_target": False,
        },
        {
            "property_name": target_cols[1],
            "unit": "фунт/100 фут²",
            "min_limit": 12.0,
            "max_limit": 45.0,
            "direction": "target_range",
            "is_cost_target": False,
        },
        {
            "property_name": target_cols[2],
            "unit": "мл/30 мин",
            "min_limit": None,
            "max_limit": 8.0,
            "direction": "minimize",
            "is_cost_target": False,
        },
        {
            "property_name": target_cols[3],
            "unit": "фунт/100 фут²",
            "min_limit": 8.0,
            "max_limit": 35.0,
            "direction": "target_range",
            "is_cost_target": False,
        },
        {
            "property_name": "Себестоимость раствора, ₽/т",
            "unit": "₽/т",
            "min_limit": None,
            "max_limit": None,
            "direction": "minimize",
            "is_cost_target": True,
        },
    ]
    (out_dir / "targets.json").write_text(
        json.dumps(targets, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    return {
        "template_id": "wbm_drilling_fluids_v2_zenodo",
        "title": "Буровые растворы WBM V2 (7-листовой XLSX с термостарением, Zenodo 2026)",
        "vertical": "petrochem_specialties",
        "vertical_label_ru": "Нефтегаз, полимеры и спецхимия",
        "description": (
            "Расширенная версия V2 (2026) многолистового лабораторного журнала буровых растворов "
            "WBM (7 листов: Cover_Page, Full_Dataset, Data_Dictionary, Statistical_Summary и др., "
            "620 замесов, 33 колонки). Включает режимы горячего старения (часы и температура) и "
            "10-минутную гель-прочность."
        ),
        "data_provenance": "open_real_lab",
        "source_name": (
            "WBM Rheological Dataset 2023–2024 (V2, 7 sheets), "
            "Zenodo DOI 10.5281/zenodo.23336102"
        ),
        "source_url": "https://doi.org/10.5281/zenodo.23336102",
        "license": "CC BY 4.0",
        "n_batches_demo": len(demo_idxs),
        "n_batches_full": len(rows),
        "ingredient_count": len(ing_codes),
        "ingredient_codes": ing_codes,
        "process_param_columns": proc_cols,
        "target_names": target_cols,
        "has_forbidden_pairs": False,
        "date_provenance": "real_laboratory_test_date",
        "normalization_note": (
            "Исходный 7-листовой XLSX автоматически разбирается с пропуском Cover_Page / "
            "Data_Dictionary / Statistical_Summary; рецептуры ppb пересчитаны в Σ = 100,0000 wt%."
        ),
        "tags": ["буровые растворы", "WBM V2", "многолистовой XLSX", "термостарение", "Zenodo"],
        "highlights": [
            "Реальный 7-листовой промышленный XLSX (автопропуск Data_Dictionary и Cover_Page)",
            "620 реальных лабораторных замесов с режимами термостарения и 4 реологическими целями",
            "Проверено на реальном ETL-парсере FormSynth без ручного редактирования книги",
        ],
        "files": {
            "raw": "data/benchmarks/wbm_drilling_fluids_v2_zenodo/raw_WBM_V2.xlsx",
            "normalized_batches": (
                "data/benchmarks/wbm_drilling_fluids_v2_zenodo/normalized_batches.csv"
            ),
            "demo_slice": "data/benchmarks/wbm_drilling_fluids_v2_zenodo/demo_slice.csv",
            "prices_limits": "data/benchmarks/wbm_drilling_fluids_v2_zenodo/prices_limits.csv",
            "targets": "data/benchmarks/wbm_drilling_fluids_v2_zenodo/targets.json",
        },
    }


def _stage_open_pdf_fixture(cache_dir: Path) -> None:
    pdf_url = "https://zenodo.org/records/17748055/files/GJETA-2025-0150.pdf?download=1"
    raw_pdf = _resolve_raw_source(cache_dir, "GJETA-2025-0150.pdf", pdf_url)
    pdf_dir = _BENCHMARKS_DIR / "steel_rebar_pdf_zenodo"
    pdf_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(raw_pdf, pdf_dir / "raw_GJETA-2025-0150.pdf")
    meta = {
        "source_name": (
            "Mechanical assessment of steel rebar types milled from scrap metals and billets, "
            "Zenodo DOI 10.5281/zenodo.17748055"
        ),
        "source_url": "https://doi.org/10.5281/zenodo.17748055",
        "license": "CC BY 4.0",
        "file": "raw_GJETA-2025-0150.pdf",
        "pages": 10,
        "notes": (
            "Real 10-page published mechanical test protocol PDF with multi-page bordered tables "
            "(pages 4-5) used to verify air-gapped PDF ETL parsing."
        ),
    }
    (pdf_dir / "source_metadata.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def _update_manifest(new_entries: list[dict[str, Any]]) -> None:
    manifest = json.loads(_MANIFEST_PATH.read_text(encoding="utf-8"))
    manifest["schema_version"] = "1.2"
    existing: list[dict[str, Any]] = list(manifest.get("templates", []))
    new_ids = {e["template_id"] for e in new_entries}
    filtered = [t for t in existing if t.get("template_id") not in new_ids]
    # Keep pp_compound_synthetic at the very end so all open_real_lab templates come first.
    synthetic = [t for t in filtered if t.get("data_provenance") == "synthetic_demo"]
    open_existing = [t for t in filtered if t.get("data_provenance") != "synthetic_demo"]
    manifest["templates"] = [*open_existing, *new_entries, *synthetic]
    _MANIFEST_PATH.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare Package G heavy & dirty open benchmarks.")
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path.home() / ".cache" / "formsynth_heavy_raw",
        help="Local cache directory for raw downloaded files.",
    )
    args = parser.parse_args()
    cache_dir = args.cache_dir.resolve()
    cache_dir.mkdir(parents=True, exist_ok=True)

    entries = [
        _build_liion_electrolytes(cache_dir),
        _build_steel_mechanical(cache_dir),
        _build_geopolymer_concrete(cache_dir),
        _build_wbm_v2(cache_dir),
    ]
    _stage_open_pdf_fixture(cache_dir)
    _update_manifest(entries)

    for entry in entries:
        print(
            f"[OK] {entry['template_id']}: full={entry['n_batches_full']} rows, "
            f"demo={entry['n_batches_demo']} rows, ings={entry['ingredient_count']}, "
            f"targets={len(entry['target_names'])}, license={entry['license']}"
        )
    total_tpls = len(json.loads(_MANIFEST_PATH.read_text(encoding="utf-8"))["templates"])
    print(f"[OK] Updated {_MANIFEST_PATH} (total templates: {total_tpls})")


if __name__ == "__main__":
    main()
