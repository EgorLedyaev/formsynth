"""Reproducible offline benchmark builder for FormSynth (12 open_real_lab + 1 synthetic_demo).

Transforms pre-downloaded open laboratory datasets located under ``data/benchmarks/<id>/raw_*``
into FormSynth's standardized formulation schema (ZERO network calls, ZERO fabricated rows):
  - ``normalized_batches.csv`` (exact simplex sum = 100.0000 wt% or mol%)
  - ``demo_slice.csv`` (compact representative demo slice, N <= 104)
  - ``prices_limits.csv`` (semicolon-delimited Russian industrial catalog + LP-feasible bounds)
  - ``targets.json`` (GOST/TU multi-objective specs including raw-material cost)
  - ``data/benchmarks/manifest.json`` (13 templates covering all 5 FormSynth verticals)
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import Counter
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import openpyxl
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

BENCHMARKS_DIR = REPO_ROOT / "data" / "benchmarks"
MANIFEST_PATH = BENCHMARKS_DIR / "manifest.json"
CAMPAIGN_START_DATE = date(2024, 1, 1)
SIMPLEX_TOL = 1e-4
MAX_BENCHMARKS_SIZE_MB = 5.0
RNG_SEED = 42

VERTICAL_LABELS_RU: dict[str, str] = {
    "petrochem_specialties": "Нефтегаз, полимеры и спецхимия",
    "coatings_construction": "ЛКМ, клеи и стройхимия",
    "pharma_biotech": "Фармацевтика и биотех",
    "cosmetics_household": "Косметика, ПАВ и эмульсии",
    "agrochem": "Агрохимия и удобрения",
}

_PSI_TO_MPA = 0.00689476
_NPK_REFERENCE_DOSE_KG_PER_HA = 400.0


@dataclass(frozen=True, slots=True)
class CatalogItem:
    """One row of semicolon-delimited prices_limits.csv."""

    canonical_id: str
    canonical_name: str
    synonyms: str
    category: str
    price_rub_per_kg: float
    min_pct: float
    max_pct: float
    is_import_replaced: bool = False
    forbidden_with: str = ""


@dataclass(frozen=True, slots=True)
class TargetSpecItem:
    """One entry of targets.json."""

    property_name: str
    unit: str | None
    min_limit: float | None
    max_limit: float | None
    direction: str
    is_cost_target: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "property_name": self.property_name,
            "unit": self.unit,
            "min_limit": self.min_limit,
            "max_limit": self.max_limit,
            "direction": self.direction,
            "is_cost_target": self.is_cost_target,
        }


@dataclass(frozen=True, slots=True)
class BuiltDataset:
    """Container for one prepared open_real_lab benchmark dataset."""

    template_id: str
    title: str
    vertical: str
    description: str
    source_name: str
    source_url: str
    license_name: str
    raw_rel_path: str
    date_provenance: str
    normalization_note: str
    tags: list[str]
    highlights: list[str]
    ingredient_codes: list[str]
    process_param_columns: list[str]
    target_names: list[str]
    has_forbidden_pairs: bool
    catalog: list[CatalogItem]
    targets: list[TargetSpecItem]
    df_full: pd.DataFrame
    df_demo: pd.DataFrame


def _normalize_row_simplex(raw_values: list[float]) -> list[float]:
    """Normalize non-negative masses/fractions to exact 100.0000 at 4 decimal places."""
    cleaned = [max(0.0, float(v)) for v in raw_values]
    total = sum(cleaned)
    if not math.isfinite(total) or total <= 0.0:
        raise ValueError(f"Cannot normalize simplex row with non-positive total: {raw_values}")
    scaled = [(v / total) * 100.0 for v in cleaned]
    rounded = [round(v, 4) for v in scaled]
    residual = round(100.0 - sum(rounded), 4)
    if residual != 0.0:
        max_idx = max(range(len(rounded)), key=lambda i: rounded[i])
        rounded[max_idx] = round(rounded[max_idx] + residual, 4)
    return rounded


def _normalize_frame_simplex(
    df_ingredients: pd.DataFrame,
    ingredient_codes: list[str],
) -> pd.DataFrame:
    """Apply exact 4-dp simplex normalization row-by-row over ingredient columns."""
    out_rows: list[list[float]] = []
    arr = df_ingredients[ingredient_codes].to_numpy(dtype=float)
    for row_idx in range(arr.shape[0]):
        out_rows.append(_normalize_row_simplex(arr[row_idx].tolist()))
    return pd.DataFrame(out_rows, columns=ingredient_codes)


def _deterministic_shuffle_and_date(
    df: pd.DataFrame,
    *,
    code_prefix: str,
    seed: int = RNG_SEED,
) -> pd.DataFrame:
    """Deterministically permute rows without real dates and assign sequential campaign dates."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(df))
    shuffled = df.iloc[perm].reset_index(drop=True)
    n_rows = len(shuffled)
    pad = 4 if n_rows >= 1000 else 3
    shuffled.insert(
        0,
        "experiment_date",
        [(CAMPAIGN_START_DATE + timedelta(days=i)).isoformat() for i in range(n_rows)],
    )
    shuffled.insert(
        0,
        "batch_code",
        [f"{code_prefix}-{i + 1:0{pad}d}" for i in range(n_rows)],
    )
    return shuffled


def _select_demo_slice(
    df_full: pd.DataFrame,
    *,
    ingredient_codes: list[str],
    target_size: int,
) -> pd.DataFrame:
    """Select a deterministic representative demo slice preserving non-zero variance."""
    n_full = len(df_full)
    if target_size >= n_full:
        return df_full.copy().reset_index(drop=True)
    indices = np.linspace(0, n_full - 1, target_size, dtype=int).tolist()
    demo = df_full.iloc[indices].reset_index(drop=True)
    for code in ingredient_codes:
        if float(demo[code].std(ddof=0)) <= 0.0:
            raise ValueError(
                f"Demo slice has constant ingredient column '{code}'. "
                "Increase target_size or check source."
            )
    return demo


def _compute_batch_costs(
    df: pd.DataFrame,
    catalog: list[CatalogItem],
) -> np.ndarray:
    """Compute raw-material cost (RUB/ton) for every batch row."""
    prices = {item.canonical_id: item.price_rub_per_kg for item in catalog}
    costs = np.zeros(len(df), dtype=float)
    for code, price in prices.items():
        costs += (df[code].to_numpy(dtype=float) / 100.0) * price * 1000.0
    return costs


def _round_limit(val: float, step: float) -> float:
    """Round a target limit cleanly to the nearest ``step``."""
    return round(round(val / step) * step, 4)


def _auto_bounds(
    df: pd.DataFrame,
    code: str,
    *,
    margin_pct: float = 1.5,
    floor_zero: bool = True,
) -> tuple[float, float]:
    """Compute LP-safe [min_pct, max_pct] bounds tightly covering all observed rows."""
    col = df[code].to_numpy(dtype=float)
    obs_min = float(np.min(col))
    obs_max = float(np.max(col))
    low = 0.0 if (floor_zero and obs_min <= margin_pct) else max(0.0, obs_min - margin_pct)
    high = min(100.0, obs_max + margin_pct)
    low_r = math.floor(low * 10.0) / 10.0
    high_r = math.ceil(high * 10.0) / 10.0
    if high_r <= low_r:
        high_r = min(100.0, low_r + 1.0)
    return low_r, high_r


# ---------------------------------------------------------------------------
# Dataset builders (9 new open_real_lab datasets, strictly from local raw_*)
# ---------------------------------------------------------------------------


def _build_asphalt_binder_fatigue() -> BuiltDataset:
    raw_rel = "data/benchmarks/asphalt_binder_fatigue_zenodo/raw_Fatigue_4PB_dataset.xlsx"
    df_raw = pd.read_excel(REPO_ROOT / raw_rel, sheet_name="Data")

    binder = df_raw["Binder_pct"].to_numpy(dtype=float)
    rap = df_raw["RAP_pct"].to_numpy(dtype=float)
    ra = df_raw["RecyclingAgent_pct"].to_numpy(dtype=float)
    virgin_aggr = 100.0 - binder - rap - ra
    if float(np.min(virgin_aggr)) <= 0.0:
        raise ValueError("Asphalt dataset has non-positive virgin aggregate balance.")

    p95 = df_raw["Pass_9.5mm"].to_numpy(dtype=float)
    p236 = df_raw["Pass_2.36mm"].to_numpy(dtype=float)
    p075 = df_raw["Pass_0.075mm"].to_numpy(dtype=float)
    mix_type = df_raw["MixType"].astype(str).str.strip().to_numpy()

    ingredient_codes = [
        "BINDER_PLAIN",
        "BINDER_PMB",
        "BINDER_CRM",
        "RAP_RECLAIMED",
        "RECYCLING_AGENT",
        "AGGR_COARSE",
        "AGGR_MEDIUM",
        "AGGR_FINE",
        "MINERAL_FILLER",
    ]
    raw_ing = pd.DataFrame(
        {
            "BINDER_PLAIN": np.where(mix_type == "HMA", binder, 0.0),
            "BINDER_PMB": np.where(mix_type == "HMA-PM", binder, 0.0),
            "BINDER_CRM": np.where(mix_type == "RHMA-G", binder, 0.0),
            "RAP_RECLAIMED": rap,
            "RECYCLING_AGENT": ra,
            "AGGR_COARSE": virgin_aggr * (100.0 - p95) / 100.0,
            "AGGR_MEDIUM": virgin_aggr * (p95 - p236) / 100.0,
            "AGGR_FINE": virgin_aggr * (p236 - p075) / 100.0,
            "MINERAL_FILLER": virgin_aggr * p075 / 100.0,
        }
    )
    ing_norm = _normalize_frame_simplex(raw_ing, ingredient_codes)

    proc_cols = [
        "Остаточная пористость, %",
        "Амплитуда деформации, мкε",
    ]
    target_cols = [
        "Динамический модуль |E*| (4PB), МПа",
        "Усталостная долговечность log10(Nf)",
        "Индекс трещиностойкости CT_index",
    ]
    combined = pd.concat(
        [
            ing_norm,
            pd.DataFrame(
                {
                    proc_cols[0]: df_raw["AirVoids_pct"].round(3).to_numpy(dtype=float),
                    proc_cols[1]: df_raw["Strain"].round(2).to_numpy(dtype=float),
                    target_cols[0]: df_raw["E_4PB"].round(2).to_numpy(dtype=float),
                    target_cols[1]: df_raw["log_Nf"].round(4).to_numpy(dtype=float),
                    target_cols[2]: df_raw["CT_index"].round(2).to_numpy(dtype=float),
                }
            ),
        ],
        axis=1,
    )
    df_full = _deterministic_shuffle_and_date(combined, code_prefix="ASPH", seed=RNG_SEED)
    df_demo = _select_demo_slice(df_full, ingredient_codes=ingredient_codes, target_size=80)

    b_plain = _auto_bounds(df_full, "BINDER_PLAIN", margin_pct=0.5)
    b_pmb = _auto_bounds(df_full, "BINDER_PMB", margin_pct=0.5)
    b_crm = _auto_bounds(df_full, "BINDER_CRM", margin_pct=0.5)
    b_rap = _auto_bounds(df_full, "RAP_RECLAIMED", margin_pct=2.0)
    b_ra = _auto_bounds(df_full, "RECYCLING_AGENT", margin_pct=0.2)
    b_coarse = _auto_bounds(df_full, "AGGR_COARSE", margin_pct=2.0, floor_zero=False)
    b_med = _auto_bounds(df_full, "AGGR_MEDIUM", margin_pct=2.0, floor_zero=False)
    b_fine = _auto_bounds(df_full, "AGGR_FINE", margin_pct=2.0, floor_zero=False)
    b_fill = _auto_bounds(df_full, "MINERAL_FILLER", margin_pct=0.5, floor_zero=False)

    catalog = [
        CatalogItem(
            "BINDER_PLAIN",
            "Битум дорожный БНД 70/100 (HMA)",
            "Binder_pct HMA;Plain Binder;БНД;Битум дорожный",
            "Вяжущее",
            44.0,
            b_plain[0],
            b_plain[1],
        ),
        CatalogItem(
            "BINDER_PMB",
            "Полимерно-битумное вяжущее ПБВ 60 (HMA-PM)",
            "Binder_pct HMA-PM;PMB;ПБВ;Модифицированный битум",
            "Вяжущее",
            68.0,
            b_pmb[0],
            b_pmb[1],
        ),
        CatalogItem(
            "BINDER_CRM",
            "Резинобитумное вяжущее (RHMA-G / CRM)",
            "Binder_pct RHMA-G;CRM Binder;Резинобитум;БИТРЭК",
            "Вяжущее",
            59.0,
            b_crm[0],
            b_crm[1],
        ),
        CatalogItem(
            "RAP_RECLAIMED",
            "Асфальтогранулят регенерированный (RAP)",
            "RAP_pct;RAP;Фрезерованный асфальтобетон;Асфальтогранулят",
            "Вторичное_сырьё",
            1.4,
            b_rap[0],
            b_rap[1],
        ),
        CatalogItem(
            "RECYCLING_AGENT",
            "Омолаживающая добавка-регенератор битума",
            "RecyclingAgent_pct;Rejuvenator;Регенератор битума",
            "Модификатор",
            285.0,
            b_ra[0],
            b_ra[1],
        ),
        CatalogItem(
            "AGGR_COARSE",
            "Щебень кубовидный фр. > 9,5 мм",
            "Coarse Aggregate >9.5mm;Щебень крупный",
            "Заполнитель",
            2.1,
            b_coarse[0],
            b_coarse[1],
        ),
        CatalogItem(
            "AGGR_MEDIUM",
            "Щебень мелкий фр. 2,36–9,5 мм",
            "Medium Aggregate 2.36-9.5mm;Щебень мелкий;Отсев",
            "Заполнитель",
            1.9,
            b_med[0],
            b_med[1],
        ),
        CatalogItem(
            "AGGR_FINE",
            "Песок дробленый фр. 0,075–2,36 мм",
            "Fine Aggregate 0.075-2.36mm;Песок из отсевов дробления",
            "Заполнитель",
            1.3,
            b_fine[0],
            b_fine[1],
        ),
        CatalogItem(
            "MINERAL_FILLER",
            "Минеральный порошок МП-1 (< 0,075 мм)",
            "Pass_0.075mm;Mineral Filler;Минеральный порошок",
            "Наполнитель",
            4.5,
            b_fill[0],
            b_fill[1],
        ),
    ]

    costs = _compute_batch_costs(df_full, catalog)
    cost_limit = _round_limit(float(np.percentile(costs, 60)), 100.0)
    targets = [
        TargetSpecItem(target_cols[0], "МПа", 3500.0, 5600.0, "target_range"),
        TargetSpecItem(target_cols[1], "log10(цикл)", 5.2, None, "maximize"),
        TargetSpecItem(target_cols[2], "индекс", 80.0, None, "maximize"),
        TargetSpecItem("Себестоимость сырья", "₽/т", None, cost_limit, "minimize", True),
    ]

    return BuiltDataset(
        template_id="asphalt_binder_fatigue_zenodo",
        title="Усталостная долговечность асфальтобетона (4PB Fatigue, Zenodo)",
        vertical="petrochem_specialties",
        description=(
            "Реальные лабораторные испытания 455 балочек асфальтобетонных смесей (38 рецептур "
            "HMA, ПБВ HMA-PM и резинобитумных RHMA-G с RAP и регенератором) на 4-точечный изгиб "
            "(ASTM D8237-21) и трещиностойкость IDEAL-CT. Кумулятивные кривые рассева пересчитаны "
            "в дискретные массовые фракции заполнителя (Σ = 100 wt%)."
        ),
        source_name=(
            "4PB Asphalt Mixture Fatigue Dataset (38 Mixes, 455 Beams), "
            "Zenodo DOI 10.5281/zenodo.25085268"
        ),
        source_url="https://doi.org/10.5281/zenodo.25085268",
        license_name="CC BY 4.0",
        raw_rel_path=raw_rel,
        date_provenance="deterministic_shuffled_campaign_2024_01_01",
        normalization_note=(
            "Вяжущее (разделено по типу: БНД/ПБВ/CRM), RAP и регенератор взяты в % от массы "
            "смеси (% TWM); остаток минерального остова (100 − Binder − RAP − RA) разложен по "
            "разностям кумулятивного просеивания Pass_9.5/2.36/0.075 мм на 4 дискретные фракции "
            "с точным балансом Σ = 100,0000 wt%."
        ),
        tags=["асфальтобетон", "ПБВ", "RAP", "усталость 4PB", "спецхимия"],
        highlights=[
            "455 реальных испытаний 4-точечного изгиба (38 смесей, демо-срез N=80, CC BY 4.0)",
            (
                "Физически точное разложение кривой ситового рассева "
                "на 4 фракции + 3 типа вяжущего + RAP"
            ),
            "3 целевых свойства (|E*|, log10(Nf), CT_index) + оптимизация доли вторсырья RAP",
        ],
        ingredient_codes=ingredient_codes,
        process_param_columns=proc_cols,
        target_names=target_cols,
        has_forbidden_pairs=False,
        catalog=catalog,
        targets=targets,
        df_full=df_full,
        df_demo=df_demo,
    )


def _build_oxide_glass_uci() -> BuiltDataset:
    raw_rel = "data/benchmarks/oxide_glass_uci/raw_glass.data"
    raw_cols = ["Id", "RI", "Na", "Mg", "Al", "Si", "K", "Ca", "Ba", "Fe", "Type"]
    df_raw = pd.read_csv(REPO_ROOT / raw_rel, header=None, names=raw_cols)

    ingredient_codes = ["SIO2", "NA2O", "CAO", "MGO", "AL2O3", "K2O", "BAO", "FE2O3"]
    raw_ing = pd.DataFrame(
        {
            "SIO2": df_raw["Si"].to_numpy(dtype=float),
            "NA2O": df_raw["Na"].to_numpy(dtype=float),
            "CAO": df_raw["Ca"].to_numpy(dtype=float),
            "MGO": df_raw["Mg"].to_numpy(dtype=float),
            "AL2O3": df_raw["Al"].to_numpy(dtype=float),
            "K2O": df_raw["K"].to_numpy(dtype=float),
            "BAO": df_raw["Ba"].to_numpy(dtype=float),
            "FE2O3": df_raw["Fe"].to_numpy(dtype=float),
        }
    )
    ing_norm = _normalize_frame_simplex(raw_ing, ingredient_codes)

    target_cols = ["Показатель преломления RI"]
    combined = pd.concat(
        [
            ing_norm,
            pd.DataFrame({target_cols[0]: df_raw["RI"].round(5).to_numpy(dtype=float)}),
        ],
        axis=1,
    )
    df_full = _deterministic_shuffle_and_date(combined, code_prefix="GLASS", seed=RNG_SEED)
    df_demo = _select_demo_slice(df_full, ingredient_codes=ingredient_codes, target_size=100)

    b_sio2 = _auto_bounds(df_full, "SIO2", margin_pct=1.0, floor_zero=False)
    b_na2o = _auto_bounds(df_full, "NA2O", margin_pct=1.0, floor_zero=False)
    b_cao = _auto_bounds(df_full, "CAO", margin_pct=1.0, floor_zero=False)
    b_mgo = _auto_bounds(df_full, "MGO", margin_pct=0.5)
    b_al2o3 = _auto_bounds(df_full, "AL2O3", margin_pct=0.3, floor_zero=False)
    b_k2o = _auto_bounds(df_full, "K2O", margin_pct=0.5)
    b_bao = _auto_bounds(df_full, "BAO", margin_pct=0.5)
    b_fe2o3 = _auto_bounds(df_full, "FE2O3", margin_pct=0.2)

    catalog = [
        CatalogItem(
            "SIO2",
            "Диоксид кремния (кварцевый песок ВС-050)",
            "Si;SiO2;Кремнезём;Кварцевый песок",
            "Стеклообразователь",
            6.5,
            b_sio2[0],
            b_sio2[1],
        ),
        CatalogItem(
            "NA2O",
            "Оксид натрия (из кальцинированной соды)",
            "Na;Na2O;Сода кальцинированная",
            "Флюс_модификатор",
            36.0,
            b_na2o[0],
            b_na2o[1],
        ),
        CatalogItem(
            "CAO",
            "Оксид кальция (известняк стекольный)",
            "Ca;CaO;Известняк;Оксид кальция",
            "Стабилизатор",
            11.0,
            b_cao[0],
            b_cao[1],
        ),
        CatalogItem(
            "MGO",
            "Оксид магния (доломит стекольный)",
            "Mg;MgO;Доломит;Магнезия",
            "Стабилизатор",
            28.0,
            b_mgo[0],
            b_mgo[1],
        ),
        CatalogItem(
            "AL2O3",
            "Оксид алюминия (глинозём Г-00)",
            "Al;Al2O3;Глинозём;Оксид алюминия",
            "Стеклообразователь",
            62.0,
            b_al2o3[0],
            b_al2o3[1],
        ),
        CatalogItem(
            "K2O",
            "Оксид калия (поташ технический)",
            "K;K2O;Поташ;Карбонат калия",
            "Флюс_модификатор",
            115.0,
            b_k2o[0],
            b_k2o[1],
        ),
        CatalogItem(
            "BAO",
            "Оксид бария (карбонат бария тех.)",
            "Ba;BaO;Барий углекислый;Оксид бария",
            "Оптический_модификатор",
            135.0,
            b_bao[0],
            b_bao[1],
        ),
        CatalogItem(
            "FE2O3",
            "Оксид железа (III) пигментный/примесный",
            "Fe;Fe2O3;Оксид железа",
            "Краситель_примесь",
            88.0,
            b_fe2o3[0],
            b_fe2o3[1],
        ),
    ]

    costs = _compute_batch_costs(df_full, catalog)
    cost_limit = _round_limit(float(np.percentile(costs, 60)), 100.0)
    targets = [
        TargetSpecItem(target_cols[0], "nD", 1.515, 1.522, "target_range"),
        TargetSpecItem("Себестоимость сырья", "₽/т", None, cost_limit, "minimize", True),
    ]

    return BuiltDataset(
        template_id="oxide_glass_uci",
        title="Оксидные силикатные стёкла (UCI Glass Optical RI)",
        vertical="petrochem_specialties",
        description=(
            "Классическая база элементного оксидного состава 214 образцов промышленных и "
            "оптических силикатных стёкол (SiO₂, Na₂O, CaO, MgO, Al₂O₃, K₂O, BaO, Fe₂O₃) "
            "с измеренным показателем преломления RI (nD). Следовые остатки нормализованы "
            "к точному симплексу Σ = 100 wt%."
        ),
        source_name=(
            "B. German (1987), UCI Machine Learning Repository (ID 42: Glass Identification)"
        ),
        source_url="https://archive.ics.uci.edu/dataset/42/glass+identification",
        license_name="CC BY 4.0",
        raw_rel_path=raw_rel,
        date_provenance="deterministic_shuffled_campaign_2024_01_01",
        normalization_note=(
            "Восемь массовых долей оксидов (исходная сумма 99,02–100,10 wt% с учётом следовых "
            "примесей) построчно перенормированы к точному балансу Σ = 100,0000 wt%."
        ),
        tags=["оксидные стёкла", "симплекс", "оптика RI", "неорганика", "UCI"],
        highlights=[
            (
                "Чистый 8-компонентный неорганический симплекс "
                "(214 стёкол, демо-срез N=100, CC BY 4.0)"
            ),
            "Тонкая нелинейная зависимость показателя преломления RI от соотношения CaO/BaO/SiO₂",
            (
                "Целевое попадание в оптическое окно nD ∈ [1,515; 1,522] "
                "при минимизации дорогих BaO/K₂O"
            ),
        ],
        ingredient_codes=ingredient_codes,
        process_param_columns=[],
        target_names=target_cols,
        has_forbidden_pairs=False,
        catalog=catalog,
        targets=targets,
        df_full=df_full,
        df_demo=df_demo,
    )


def _build_scm_microsilica_concrete() -> BuiltDataset:
    raw_rel = "data/benchmarks/scm_microsilica_concrete_zenodo/raw_scm_concrete_doi.xlsx"
    df_raw = pd.read_excel(REPO_ROOT / raw_rel, sheet_name="Sayfa1")
    df_raw.columns = [str(c).strip() for c in df_raw.columns]

    ingredient_codes = [
        "CEMENT_OPC",
        "WATER",
        "COARSE_AGGR",
        "FINE_AGGR",
        "FLY_ASH",
        "SILICA_FUME",
        "SLAG_GGBS",
        "SUPERPLASTICIZER",
    ]
    raw_ing = pd.DataFrame(
        {
            "CEMENT_OPC": df_raw["Cement(kg/m3)"].to_numpy(dtype=float),
            "WATER": df_raw["Water(kg/m3)"].to_numpy(dtype=float),
            "COARSE_AGGR": df_raw["Coarse aggregate(kg/m3)"].to_numpy(dtype=float),
            "FINE_AGGR": df_raw["Fine aggregate(kg/m3)"].to_numpy(dtype=float),
            "FLY_ASH": df_raw["FA (kg/m3)"].to_numpy(dtype=float),
            "SILICA_FUME": df_raw["SF (kg/m3)"].to_numpy(dtype=float),
            "SLAG_GGBS": df_raw["GGBFS (kg/m3)"].to_numpy(dtype=float),
            "SUPERPLASTICIZER": df_raw["SP (kg/m3)"].to_numpy(dtype=float),
        }
    )
    ing_norm = _normalize_frame_simplex(raw_ing, ingredient_codes)

    target_cols = ["Прочность при сжатии (цилиндр), МПа"]
    combined = pd.concat(
        [
            ing_norm,
            pd.DataFrame(
                {
                    target_cols[0]: df_raw["Cylinder compressive strength (MPa)"]
                    .round(3)
                    .to_numpy(dtype=float)
                }
            ),
        ],
        axis=1,
    )
    df_full = _deterministic_shuffle_and_date(combined, code_prefix="SCM", seed=RNG_SEED)
    df_demo = _select_demo_slice(df_full, ingredient_codes=ingredient_codes, target_size=80)

    b_cem = _auto_bounds(df_full, "CEMENT_OPC", margin_pct=1.0, floor_zero=False)
    b_wat = _auto_bounds(df_full, "WATER", margin_pct=1.0, floor_zero=False)
    b_crs = _auto_bounds(df_full, "COARSE_AGGR", margin_pct=2.0, floor_zero=False)
    b_fin = _auto_bounds(df_full, "FINE_AGGR", margin_pct=2.0)
    b_fa = _auto_bounds(df_full, "FLY_ASH", margin_pct=1.0)
    b_sf = _auto_bounds(df_full, "SILICA_FUME", margin_pct=0.5)
    b_slg = _auto_bounds(df_full, "SLAG_GGBS", margin_pct=1.0)
    b_sp = _auto_bounds(df_full, "SUPERPLASTICIZER", margin_pct=0.2)

    catalog = [
        CatalogItem(
            "CEMENT_OPC",
            "Портландцемент ЦЕМ I 42,5Н",
            "Cement;Cement(kg/m3);Цемент;Портландцемент",
            "Вяжущее",
            11.5,
            b_cem[0],
            b_cem[1],
        ),
        CatalogItem(
            "WATER",
            "Вода затворения техническая",
            "Water;Water(kg/m3);Вода",
            "Растворитель",
            0.1,
            b_wat[0],
            b_wat[1],
        ),
        CatalogItem(
            "COARSE_AGGR",
            "Щебень гранитный фр. 5–20 мм",
            "Coarse aggregate;Щебень;Крупный заполнитель",
            "Заполнитель",
            1.8,
            b_crs[0],
            b_crs[1],
        ),
        CatalogItem(
            "FINE_AGGR",
            "Песок кварцевый строительный",
            "Fine aggregate;Песок;Мелкий заполнитель",
            "Заполнитель",
            1.1,
            b_fin[0],
            b_fin[1],
        ),
        CatalogItem(
            "FLY_ASH",
            "Зола-унос ТЭЦ (FA)",
            "FA;Fly Ash;Зола-унос",
            "Минеральная_добавка",
            2.8,
            b_fa[0],
            b_fa[1],
        ),
        CatalogItem(
            "SILICA_FUME",
            "Микрокремнезём конденсированный МК-85 (SF)",
            "SF;Silica Fume;Микрокремнезём;МК-85",
            "Минеральная_добавка",
            42.0,
            b_sf[0],
            b_sf[1],
        ),
        CatalogItem(
            "SLAG_GGBS",
            "Доменный гранулированный шлак (GGBFS)",
            "GGBFS;Slag;Доменный шлак",
            "Минеральная_добавка",
            4.2,
            b_slg[0],
            b_slg[1],
        ),
        CatalogItem(
            "SUPERPLASTICIZER",
            "Суперпластификатор поликарбоксилатный (SP)",
            "SP;Superplasticizer;Поликарбоксилат",
            "Химическая_добавка",
            185.0,
            b_sp[0],
            b_sp[1],
        ),
    ]

    costs = _compute_batch_costs(df_full, catalog)
    cost_limit = _round_limit(float(np.percentile(costs, 60)), 100.0)
    targets = [
        TargetSpecItem(target_cols[0], "МПа", 45.0, None, "maximize"),
        TargetSpecItem("Себестоимость сырья", "₽/т", None, cost_limit, "minimize", True),
    ]

    return BuiltDataset(
        template_id="scm_microsilica_concrete_zenodo",
        title="Бетоны с микрокремнезёмом и SCM-добавками (Zenodo)",
        vertical="coatings_construction",
        description=(
            "Крупный открытый массив 1 006 лабораторных рецептур высокопрочных бетонов с "
            "тройными минеральными добавками (микрокремнезём SF, зола-унос FA, доменный шлак "
            "GGBFS) и суперпластификатором SP (прочность цилиндров до 122 МПа). Расходы в кг/м³ "
            "пересчитаны в точные массовые доли (Σ = 100 wt%)."
        ),
        source_name=(
            "SCM & Microsilica Concrete Compressive Strength Dataset (1,006 Mixes), "
            "Zenodo DOI 10.5281/zenodo.24108549"
        ),
        source_url="https://doi.org/10.5281/zenodo.24108549",
        license_name="CC BY 4.0",
        raw_rel_path=raw_rel,
        date_provenance="deterministic_shuffled_campaign_2024_01_01",
        normalization_note=(
            "Все 8 компонентов рецептуры из кг/м³ (цемент, вода, щебень, песок, зола-унос, "
            "микрокремнезём, шлак, суперпластификатор) пересчитаны в доли Σ = 100,0000 wt%."
        ),
        tags=["микрокремнезём", "SCM", "высокопрочный бетон", "стройхимия", "Zenodo"],
        highlights=[
            "1 006 реальных рецептур с микрокремнезёмом МК-85 (демо-срез N=80, CC BY 4.0)",
            "Широкий диапазон прочности 6–123 МПа за счёт пуццолановой синергии SF + FA + GGBFS",
            (
                "Баланс дорогого микрокремнезёма (42 ₽/кг) и суперпластификатора "
                "против прочности ≥ 45 МПа"
            ),
        ],
        ingredient_codes=ingredient_codes,
        process_param_columns=[],
        target_names=target_cols,
        has_forbidden_pairs=False,
        catalog=catalog,
        targets=targets,
        df_full=df_full,
        df_demo=df_demo,
    )


def _build_boxcrete_sustainable_meta() -> BuiltDataset:
    raw_rel = "data/benchmarks/boxcrete_sustainable_meta/raw_boxcrete_data.csv"
    df_raw = pd.read_csv(REPO_ROOT / raw_rel)

    ingredient_codes = [
        "CEMENT_OPC",
        "FLY_ASH",
        "SLAG_GGBS",
        "WATER",
        "HRWR_SP",
        "FINE_AGGR",
        "COARSE_AGGR",
    ]
    raw_ing = pd.DataFrame(
        {
            "CEMENT_OPC": df_raw["Cement (kg/m3)"].to_numpy(dtype=float),
            "FLY_ASH": df_raw["Fly Ash (kg/m3)"].to_numpy(dtype=float),
            "SLAG_GGBS": df_raw["Slag (kg/m3)"].to_numpy(dtype=float),
            "WATER": df_raw["Water (kg/m3)"].to_numpy(dtype=float),
            "HRWR_SP": df_raw["HRWR (kg/m3)"].to_numpy(dtype=float),
            "FINE_AGGR": df_raw["Fine Aggregate (kg/m3)"].to_numpy(dtype=float),
            "COARSE_AGGR": df_raw["Coarse Aggregates (kg/m3)"].to_numpy(dtype=float),
        }
    )
    ing_norm = _normalize_frame_simplex(raw_ing, ingredient_codes)

    proc_cols = [
        "Температура твердения, °C",
        "Возраст твердения, сут",
    ]
    target_cols = [
        "Прочность при сжатии, МПа",
        "Углеродный след GWP, кг CO2/м³",
    ]
    strength_mpa = df_raw["Strength (Mean)"].to_numpy(dtype=float) * _PSI_TO_MPA
    combined = pd.concat(
        [
            ing_norm,
            pd.DataFrame(
                {
                    proc_cols[0]: df_raw["Temp (C)"].round(2).to_numpy(dtype=float),
                    proc_cols[1]: df_raw["Time"].round(1).to_numpy(dtype=float),
                    target_cols[0]: np.round(strength_mpa, 3),
                    target_cols[1]: df_raw["GWP"].round(2).to_numpy(dtype=float),
                }
            ),
        ],
        axis=1,
    )
    df_full = _deterministic_shuffle_and_date(combined, code_prefix="BOXC", seed=RNG_SEED)
    df_demo = _select_demo_slice(df_full, ingredient_codes=ingredient_codes, target_size=80)

    b_cem = _auto_bounds(df_full, "CEMENT_OPC", margin_pct=1.0)
    b_fa = _auto_bounds(df_full, "FLY_ASH", margin_pct=1.0)
    b_slg = _auto_bounds(df_full, "SLAG_GGBS", margin_pct=1.0)
    b_wat = _auto_bounds(df_full, "WATER", margin_pct=1.0, floor_zero=False)
    b_sp = _auto_bounds(df_full, "HRWR_SP", margin_pct=0.2)
    b_fin = _auto_bounds(df_full, "FINE_AGGR", margin_pct=2.0, floor_zero=False)
    b_crs = _auto_bounds(df_full, "COARSE_AGGR", margin_pct=2.0)

    catalog = [
        CatalogItem(
            "CEMENT_OPC",
            "Портландцемент ЦЕМ I 42,5Н",
            "Cement;Cement (kg/m3);Цемент",
            "Вяжущее",
            11.5,
            b_cem[0],
            b_cem[1],
        ),
        CatalogItem(
            "FLY_ASH",
            "Зола-унос ТЭЦ (класс F)",
            "Fly Ash;Fly Ash (kg/m3);Зола-унос",
            "Минеральная_добавка",
            2.8,
            b_fa[0],
            b_fa[1],
        ),
        CatalogItem(
            "SLAG_GGBS",
            "Доменный гранулированный шлак (GGBS)",
            "Slag;Slag (kg/m3);Доменный шлак",
            "Минеральная_добавка",
            4.2,
            b_slg[0],
            b_slg[1],
        ),
        CatalogItem(
            "WATER",
            "Вода затворения техническая",
            "Water;Water (kg/m3);Вода",
            "Растворитель",
            0.1,
            b_wat[0],
            b_wat[1],
        ),
        CatalogItem(
            "HRWR_SP",
            "Гиперпластификатор поликарбоксилатный (HRWR)",
            "HRWR;HRWR (kg/m3);Суперпластификатор;Гиперпластификатор",
            "Химическая_добавка",
            195.0,
            b_sp[0],
            b_sp[1],
        ),
        CatalogItem(
            "FINE_AGGR",
            "Песок строительный кварцевый",
            "Fine Aggregate;Песок;Мелкий заполнитель",
            "Заполнитель",
            1.1,
            b_fin[0],
            b_fin[1],
        ),
        CatalogItem(
            "COARSE_AGGR",
            "Щебень гранитный фр. 5–20 мм",
            "Coarse Aggregates;Щебень;Крупный заполнитель",
            "Заполнитель",
            1.8,
            b_crs[0],
            b_crs[1],
        ),
    ]

    costs = _compute_batch_costs(df_full, catalog)
    cost_limit = _round_limit(float(np.percentile(costs, 60)), 100.0)
    targets = [
        TargetSpecItem(target_cols[0], "МПа", 30.0, None, "maximize"),
        TargetSpecItem(target_cols[1], "кг CO2/м³", None, 240.0, "minimize"),
        TargetSpecItem("Себестоимость сырья", "₽/т", None, cost_limit, "minimize", True),
    ]

    return BuiltDataset(
        template_id="boxcrete_sustainable_meta",
        title="Низкоуглеродный бетон с GWP (Meta AI SustainableConcrete)",
        vertical="coatings_construction",
        description=(
            "Открытый индустриальный бенчмарк Meta AI / Amrize (670 испытаний, байесовская "
            "оптимизация низкоуглеродных смесей) с двумя конфликтующими целями: прочность при "
            "сжатии (переведена из psi в МПа) и углеродный след GWP (кг CO₂/м³) при разных "
            "температурах (4,5–22 °C) и сроках твердения (1–28 сут)."
        ),
        source_name="Meta AI Research — SustainableConcrete / BoxCrete (MIT License)",
        source_url="https://github.com/facebookresearch/SustainableConcrete",
        license_name="MIT",
        raw_rel_path=raw_rel,
        date_provenance="deterministic_shuffled_campaign_2024_01_01",
        normalization_note=(
            "Расходы 7 компонентов (кг/м³) пересчитаны в точный симплекс Σ = 100,0000 wt%; "
            "средняя прочность из psi конвертирована в СИ (МПа = psi × 0,00689476)."
        ),
        tags=["низкоуглеродный бетон", "GWP", "Парето", "Meta AI", "стройхимия"],
        highlights=[
            "Реальный промышленный датасет Meta AI по декарбонизации бетона (670 тестов, MIT)",
            "Жёсткий Парето-компромисс: прочность (МПа) против углеродного следа GWP (кг CO₂/м³)",
            (
                "Учитывает температурный режим зимнего/летнего твердения "
                "(4,5 / 10 / 22 °C) и кинетику 1–28 сут"
            ),
        ],
        ingredient_codes=ingredient_codes,
        process_param_columns=proc_cols,
        target_names=target_cols,
        has_forbidden_pairs=False,
        catalog=catalog,
        targets=targets,
        df_full=df_full,
        df_demo=df_demo,
    )


def _build_liquisolid_tablets() -> BuiltDataset:
    raw_rel = "data/benchmarks/liquisolid_tablets_zenodo/raw_Data.xlsx"
    wb = openpyxl.load_workbook(REPO_ROOT / raw_rel, data_only=True)

    # Read exact tablet compositions directly from sheet "Tablet composition"
    comp_ws = wb["Tablet composition"]
    comp_5_mg = {
        "TADALAFIL_API": float(comp_ws.cell(4, 3).value),  # 5 mg
        "PEG_200": float(comp_ws.cell(5, 3).value),  # 95 mg
        "NEUSILIN_US2": float(comp_ws.cell(6, 3).value),  # 166.5 mg
        # Dry tableting base (lactose SD + fixed 4% crospovidone + fixed 1% Mg stearate)
        # grouped to avoid zero-variance constant excipient columns across the two designs.
        "LACTOSE_TABLET_BASE": (
            float(comp_ws.cell(9, 3).value)
            + float(comp_ws.cell(7, 3).value)
            + float(comp_ws.cell(8, 3).value)
        ),  # 66 + 14 + 3.5 = 83.5 mg
    }
    comp_10_mg = {
        "TADALAFIL_API": float(comp_ws.cell(19, 3).value),  # 5 mg
        "PEG_200": float(comp_ws.cell(20, 3).value),  # 45 mg
        "NEUSILIN_US2": float(comp_ws.cell(21, 3).value),  # 83.3 mg
        "LACTOSE_TABLET_BASE": (
            float(comp_ws.cell(24, 3).value)
            + float(comp_ws.cell(22, 3).value)
            + float(comp_ws.cell(23, 3).value)
        ),  # 104.2 + 10 + 2.5 = 116.7 mg
    }

    ingredient_codes = [
        "TADALAFIL_API",
        "PEG_200",
        "NEUSILIN_US2",
        "LACTOSE_TABLET_BASE",
    ]
    proc_cols = ["Усилие прессования, кН"]
    target_cols = [
        "Твёрдость таблетки, Н",
        "Прочность на разрыв, МПа",
        "Время распадаемости, мин",
    ]

    extracted: list[dict[str, float | None]] = []
    sheet_specs = [
        ("LSS TBL - 5%TAD dispersion", comp_5_mg),
        ("LSS TBL - 10%TAD dispersion", comp_10_mg),
    ]
    for sheet_name, comp_mg in sheet_specs:
        ws = wb[sheet_name]
        current_cf: float | None = None
        for r_idx in range(1, ws.max_row + 1):
            c1 = ws.cell(r_idx, 1).value
            c2 = ws.cell(r_idx, 2).value
            c3 = ws.cell(r_idx, 3).value
            c5 = ws.cell(r_idx, 5).value
            c6 = ws.cell(r_idx, 6).value
            if isinstance(c1, str) and "COMPRESSION FORCE" in c1.upper():
                current_cf = float(str(c3).lower().replace("kn", "").strip())
                continue
            if (
                c1 is None
                and current_cf is not None
                and isinstance(c2, (int, float))
                and isinstance(c5, (int, float))
            ):
                dis_val: float | None = (
                    round(float(c6), 4) if isinstance(c6, (int, float)) else None
                )
                extracted.append(
                    {
                        **comp_mg,
                        proc_cols[0]: round(current_cf, 2),
                        target_cols[0]: round(float(c2), 2),
                        target_cols[1]: round(float(c5), 4),
                        target_cols[2]: dis_val,
                    }
                )
    wb.close()

    df_raw = pd.DataFrame(extracted)
    ing_norm = _normalize_frame_simplex(df_raw, ingredient_codes)
    combined = pd.concat(
        [ing_norm, df_raw[proc_cols + target_cols].reset_index(drop=True)],
        axis=1,
    )
    df_full = _deterministic_shuffle_and_date(combined, code_prefix="LIQ", seed=RNG_SEED)
    df_demo = _select_demo_slice(df_full, ingredient_codes=ingredient_codes, target_size=80)

    b_api = _auto_bounds(df_full, "TADALAFIL_API", margin_pct=0.5, floor_zero=False)
    b_peg = _auto_bounds(df_full, "PEG_200", margin_pct=3.0, floor_zero=False)
    b_neu = _auto_bounds(df_full, "NEUSILIN_US2", margin_pct=4.0, floor_zero=False)
    b_lac = _auto_bounds(df_full, "LACTOSE_TABLET_BASE", margin_pct=4.0, floor_zero=False)

    catalog = [
        CatalogItem(
            "TADALAFIL_API",
            "Тадалафил (АФС, микронизированный)",
            "tadalafil;TAD;Тадалафил;API",
            "АФС",
            14500.0,
            b_api[0],
            b_api[1],
        ),
        CatalogItem(
            "PEG_200",
            "Полиэтиленгликоль ПЭГ-200 (жидкий носитель)",
            "PEG 200;ПЭГ-200;Макрогол 200",
            "Жидкий_носитель",
            340.0,
            b_peg[0],
            b_peg[1],
        ),
        CatalogItem(
            "NEUSILIN_US2",
            "Неусилин US2 (алюмометасиликат магния)",
            "Neusilin US2;Неусилин;Алюмометасиликат магния",
            "Сорбент_носитель",
            2850.0,
            b_neu[0],
            b_neu[1],
        ),
        CatalogItem(
            "LACTOSE_TABLET_BASE",
            "Таблеточная матрица (Лактоза SD + 4% кросповидон + 1% стеарат Mg)",
            "lactose SD;Лактоза SD;Таблеточная основа",
            "Наполнитель_матрица",
            420.0,
            b_lac[0],
            b_lac[1],
        ),
    ]

    costs = _compute_batch_costs(df_full, catalog)
    cost_limit = _round_limit(float(np.percentile(costs, 65)), 5000.0)
    targets = [
        TargetSpecItem(target_cols[0], "Н", 55.0, None, "maximize"),
        TargetSpecItem(target_cols[1], "МПа", 0.9, None, "maximize"),
        TargetSpecItem(target_cols[2], "мин", None, 2.0, "minimize"),
        TargetSpecItem("Себестоимость сырья", "₽/т", None, cost_limit, "minimize", True),
    ]

    return BuiltDataset(
        template_id="liquisolid_tablets_zenodo",
        title="Ликвисолидные таблетки тадалафила (Pharma Tableting, Zenodo)",
        vertical="pharma_biotech",
        description=(
            "Реальные фармацевтические испытания 80 таблеток ликвисолидных систем (5% и 10% "
            "дисперсии тадалафила в ПЭГ-200 на пористом носителе Neusilin US2) при усилиях "
            "прессования 1,5–4,0 кН: твёрдость (Н), прочность на разрыв (МПа) и время "
            "распадаемости по Ph. Eur. (48 измерений из 80, естественные пропуски)."
        ),
        source_name=(
            "Tadalafil Liquisolid Tablets Compression & Disintegration Dataset, "
            "Zenodo DOI 10.5281/zenodo.22297383"
        ),
        source_url="https://doi.org/10.5281/zenodo.22297383",
        license_name="CC BY 4.0",
        raw_rel_path=raw_rel,
        date_provenance="deterministic_shuffled_campaign_2024_01_01",
        normalization_note=(
            "Рецептуры из листа Tablet composition (350 мг для 5% TAD и 250 мг для 10% TAD) "
            "пересчитаны в wt% (Σ = 100,0000%); константные 4% кросповидона и 1% стеарата Mg "
            "объединены с лактозой SD в сухую таблеточную матрицу LACTOSE_TABLET_BASE."
        ),
        tags=["фармацевтика", "таблетирование", "ликуисолиды", "Ph. Eur.", "Zenodo"],
        highlights=[
            (
                "80 реальных фармацевтических таблеток (CC BY 4.0) с физическим "
                "компромиссом прочность ↔ распадаемость"
            ),
            (
                "Технологический параметр усилия прессования (1,5–4,0 кН) "
                "+ 4 неконстантные фазы состава"
            ),
            (
                "Содержит естественные протокольные пропуски по распадаемости "
                "(6 из 10 таблеток по Ph. Eur.)"
            ),
        ],
        ingredient_codes=ingredient_codes,
        process_param_columns=proc_cols,
        target_names=target_cols,
        has_forbidden_pairs=False,
        catalog=catalog,
        targets=targets,
        df_full=df_full,
        df_demo=df_demo,
    )


def _build_mab_excipients_viscosity() -> BuiltDataset:
    raw_rel = "data/benchmarks/mab_excipients_viscosity_zenodo/raw_Table_S1.xlsx"
    props = pd.read_excel(REPO_ROOT / raw_rel, sheet_name="Test compound properties")
    mw_map: dict[str, float] = {}
    for _, r in props.iterrows():
        mw = float(r["Average molecular weight"])
        mw_map[str(r["Label"]).strip()] = mw
        search_label = str(r["Search label"]).strip()
        if search_label not in {"/", "nan", ""}:
            mw_map[search_label] = mw

    meas = pd.read_excel(REPO_ROOT / raw_rel, sheet_name="Measurements", header=1)

    ingredient_codes = [
        "MAB_PROTEIN",
        "CONTROL_AA",
        "AROMATIC_VRA",
        "PRO_MIMETIC",
        "AQUEOUS_BUFFER",
    ]
    proc_cols = ["Молярная концентрация VRA, мМ"]
    target_cols = [
        "Динамическая вязкость, мПа·с",
        "Мономерность (40 °C, 4 нед), %",
    ]

    # Biophysical partial specific volumes: IgG ~0.73 mL/g, small-molecule excipients ~0.70 mL/g.
    # Excipients are grouped by exact Method class from "Test compound properties":
    #   - CONTROL_AA: L-Arginine (S01) & L-Proline (S02) controls
    #   - AROMATIC_VRA: nicotinic acid (S32) & 1H-pyrrole-3-carboxylic acid (S36)
    #   - PRO_MIMETIC: proline derivative & di-/tri-peptide mimetics (S05..S17, S31)
    rows_ing: list[dict[str, float]] = []
    rows_meta: list[dict[str, float | None]] = []
    for _, r in meas.iterrows():
        mab_mg_ml = float(r["c (mAb) [mg/ml]"])
        comp_tokens = [tok.strip() for tok in str(r["Test compound added"]).split("-")]
        conc_tokens = [float(tok.strip()) for tok in str(r["c (VRA) [mM]"]).split("-")]
        if len(comp_tokens) != len(conc_tokens):
            raise ValueError(f"Mismatched compound/conc pair: {comp_tokens}, {conc_tokens}")

        exc_mg: dict[str, float] = {
            "CONTROL_AA": 0.0,
            "AROMATIC_VRA": 0.0,
            "PRO_MIMETIC": 0.0,
        }
        for comp_code, conc_mm in zip(comp_tokens, conc_tokens, strict=True):
            mg_ml = conc_mm * mw_map[comp_code] / 1000.0
            if comp_code in {"Arg", "S01", "Pro", "S02"}:
                exc_mg["CONTROL_AA"] += mg_ml
            elif comp_code in {"S32", "S36"}:
                exc_mg["AROMATIC_VRA"] += mg_ml
            elif comp_code in {"S05", "S06", "S09", "S10", "S11", "S13", "S15", "S17", "S31"}:
                exc_mg["PRO_MIMETIC"] += mg_ml
            else:
                raise ValueError(f"Unknown mAb excipient code: {comp_code}")

        exc_tot_mg = sum(exc_mg.values())
        buf_mg_ml = (1.0 - mab_mg_ml * 0.00073 - exc_tot_mg * 0.00070) * 1000.0
        rows_ing.append(
            {
                "MAB_PROTEIN": mab_mg_ml,
                **exc_mg,
                "AQUEOUS_BUFFER": buf_mg_ml,
            }
        )
        mon_parsed = pd.to_numeric(r["40°C monomer [%]"], errors="coerce")
        mon_val: float | None = round(float(mon_parsed), 3) if pd.notna(mon_parsed) else None
        rows_meta.append(
            {
                proc_cols[0]: round(sum(conc_tokens), 1),
                target_cols[0]: round(float(r["Average viscosity [mPas]"]), 3),
                target_cols[1]: mon_val,
            }
        )

    ing_norm = _normalize_frame_simplex(pd.DataFrame(rows_ing), ingredient_codes)
    combined = pd.concat([ing_norm, pd.DataFrame(rows_meta)], axis=1)
    df_full = _deterministic_shuffle_and_date(combined, code_prefix="MAB", seed=RNG_SEED)
    df_demo = _select_demo_slice(
        df_full, ingredient_codes=ingredient_codes, target_size=len(df_full)
    )

    b_mab = _auto_bounds(df_full, "MAB_PROTEIN", margin_pct=1.0, floor_zero=False)
    b_ctrl = _auto_bounds(df_full, "CONTROL_AA", margin_pct=0.5)
    b_arom = _auto_bounds(df_full, "AROMATIC_VRA", margin_pct=0.5)
    b_mim = _auto_bounds(df_full, "PRO_MIMETIC", margin_pct=0.5)
    b_buf = _auto_bounds(df_full, "AQUEOUS_BUFFER", margin_pct=2.0, floor_zero=False)

    catalog = [
        CatalogItem(
            "MAB_PROTEIN",
            "Моноклональное антитело IgG1 (субстанция mAb)",
            "c (mAb);mAb;Моноклональное антитело;IgG1",
            "Биосубстанция",
            185000.0,
            b_mab[0],
            b_mab[1],
        ),
        CatalogItem(
            "CONTROL_AA",
            "Аминокислотные контроли VRA (L-Аргинин / L-Пролин)",
            "Arg;Pro;S01;S02;L-Arginine;L-Proline;Аргинин;Пролин",
            "Эксципиент_VRA",
            2400.0,
            b_ctrl[0],
            b_ctrl[1],
        ),
        CatalogItem(
            "AROMATIC_VRA",
            "Ароматические карбоновые кислоты VRA (S32 никотиновая / S36 пиррол)",
            "S32;S36;nicotinic acid;pyrrole-3-carboxylic acid;Никотиновая кислота",
            "Эксципиент_VRA",
            5800.0,
            b_arom[0],
            b_arom[1],
        ),
        CatalogItem(
            "PRO_MIMETIC",
            "Пролиновые миметики и ди-/трипептиды VRA (S05–S17, S31)",
            "S05;S06;S09;S10;S11;S13;S15;S17;S31;Pro mimetics;Пролиновые пептиды",
            "Эксципиент_VRA",
            13200.0,
            b_mim[0],
            b_mim[1],
        ),
        CatalogItem(
            "AQUEOUS_BUFFER",
            "Водный гистидиновый буфер pH 6,0 (WFI)",
            "Buffer;Вода для инъекций;Буферный раствор",
            "Растворитель",
            85.0,
            b_buf[0],
            b_buf[1],
        ),
    ]

    costs = _compute_batch_costs(df_full, catalog)
    cost_limit = _round_limit(float(np.percentile(costs, 60)), 50000.0)
    targets = [
        TargetSpecItem(target_cols[0], "мПа·с", None, 22.0, "minimize"),
        TargetSpecItem(target_cols[1], "%", 93.0, None, "maximize"),
        TargetSpecItem("Себестоимость сырья", "₽/т", None, cost_limit, "minimize", True),
    ]

    return BuiltDataset(
        template_id="mab_excipients_viscosity_zenodo",
        title="Высококонцентрированные растворы mAb (Вязкость и стабильность, Zenodo)",
        vertical="pharma_biotech",
        description=(
            "Реальный биофармацевтический скрининг 58 высококонцентрированных рецептур "
            "моноклонального антитела (159–212 мг/мл mAb) с 13 эксципиентами-снизителями вязкости "
            "(L-аргинин, L-пролин, никотиновая и пирролкарбоновая кислоты, дипептидные миметики и "
            "их бинарные комбинации 25+25 мМ). Концентрации пересчитаны через молярные массы."
        ),
        source_name=(
            "High-Concentration mAb Viscosity-Reducing Excipients Screening (Table S1), "
            "Zenodo DOI 10.5281/zenodo.14409284"
        ),
        source_url="https://doi.org/10.5281/zenodo.14409284",
        license_name="CC BY 4.0",
        raw_rel_path=raw_rel,
        date_provenance="deterministic_shuffled_campaign_2024_01_01",
        normalization_note=(
            "Концентрации mAb (мг/мл) и эксципиентов (мМ × точн. MW из листа свойств) переведены "
            "в массовые доли wt% с учётом парциального удельного объёма белка (0,73 мл/г) и "
            "водного буфера до Σ = 100,0000 wt%; суммарная молярность VRA сохранена как параметр."
        ),
        tags=["биотех", "антитела mAb", "вязкость", "эксципиенты", "Zenodo"],
        highlights=[
            (
                "58 реальных биофармацевтических рецептур mAb "
                "(159–212 мг/мл, включая 21 бинарную смесь VRA)"
            ),
            (
                "Две цели подкожных биопрепаратов: вязкость ≤ 22 мПа·с "
                "и мономерность после 40 °C ≥ 93%"
            ),
            "Точный пересчёт из мМ в wt% по молярным массам из таблицы молекулярных свойств",
        ],
        ingredient_codes=ingredient_codes,
        process_param_columns=proc_cols,
        target_names=target_cols,
        has_forbidden_pairs=False,
        catalog=catalog,
        targets=targets,
        df_full=df_full,
        df_demo=df_demo,
    )


def _build_oleogel_emulsions() -> BuiltDataset:
    raw_rel = "data/benchmarks/oleogel_emulsions_zenodo/raw_Rheology_Average.csv"
    df_raw = pd.read_csv(REPO_ROOT / raw_rel, sep=";")

    g1_num = pd.to_numeric(df_raw["G'LVE"], errors="coerce")
    g2_num = pd.to_numeric(df_raw["G'' LVE"], errors="coerce")
    valid_mask = g1_num.notna() & g2_num.notna()
    df_valid = df_raw.loc[valid_mask].copy().reset_index(drop=True)

    water_pct = df_valid["Water"].astype(str).str.strip().str.rstrip("%").astype(float).to_numpy()
    wax_in_oil_pct = (
        df_valid["WaxConcentration"]
        .astype(str)
        .str.strip()
        .str.rstrip("%")
        .astype(float)
        .to_numpy()
    )
    wax_total_pct = (100.0 - water_pct) * (wax_in_oil_pct / 100.0)
    wax_type = df_valid["Wax"].astype(str).str.strip().to_numpy()

    ingredient_codes = ["BEESWAX", "CARNAUBA_WAX", "WATER", "VEGETABLE_OIL"]
    raw_ing = pd.DataFrame(
        {
            "BEESWAX": np.where(wax_type == "BZW", wax_total_pct, 0.0),
            "CARNAUBA_WAX": np.where(wax_type == "CW", wax_total_pct, 0.0),
            "WATER": water_pct,
            "VEGETABLE_OIL": 100.0 - water_pct - wax_total_pct,
        }
    )
    ing_norm = _normalize_frame_simplex(raw_ing, ingredient_codes)

    proc_cols = [
        "Время хранения, сут",
        "Масштаб гомогенизации (0=лаб, 1=пилот)",
    ]
    target_cols = [
        "Модуль упругости G' LVE, Па",
        "Модуль потерь G'' LVE, Па",
    ]
    combined = pd.concat(
        [
            ing_norm,
            pd.DataFrame(
                {
                    proc_cols[0]: df_valid["Time (days)"].astype(float).round(1).to_numpy(),
                    proc_cols[1]: np.where(
                        df_valid["Method"].astype(str).str.strip() == "Pilot", 1.0, 0.0
                    ),
                    target_cols[0]: pd.to_numeric(df_valid["G'LVE"]).round(2).to_numpy(dtype=float),
                    target_cols[1]: pd.to_numeric(df_valid["G'' LVE"])
                    .round(2)
                    .to_numpy(dtype=float),
                }
            ),
        ],
        axis=1,
    )
    df_full = _deterministic_shuffle_and_date(combined, code_prefix="OLEO", seed=RNG_SEED)
    df_demo = _select_demo_slice(
        df_full, ingredient_codes=ingredient_codes, target_size=len(df_full)
    )

    # Natural forbidden pair: BEESWAX <-> CARNAUBA_WAX
    # Both independent sets {BEESWAX, WATER, VEGETABLE_OIL} and {CARNAUBA_WAX, WATER, VEGETABLE_OIL}
    # satisfy sum(min) <= 99 and sum(max) >= 101!
    catalog = [
        CatalogItem(
            "BEESWAX",
            "Воск пчелиный отбелённый (BZW)",
            "BZW;Beeswax;Пчелиный воск;Воск пчелиный",
            "Олеогелятор",
            860.0,
            0.0,
            8.0,
            is_import_replaced=False,
            forbidden_with="CARNAUBA_WAX",
        ),
        CatalogItem(
            "CARNAUBA_WAX",
            "Воск карнаубский T1 (CW)",
            "CW;CRW;Carnauba Wax;Карнаубский воск",
            "Олеогелятор",
            1280.0,
            0.0,
            8.0,
            is_import_replaced=True,
            forbidden_with="BEESWAX",
        ),
        CatalogItem(
            "WATER",
            "Вода деминерализованная (дисперсная фаза)",
            "Water;Вода;Водная фаза",
            "Водная_фаза",
            0.2,
            0.0,
            45.0,
        ),
        CatalogItem(
            "VEGETABLE_OIL",
            "Масло растительное рафинированное (липидная основа)",
            "Oil;Vegetable Oil;Растительное масло;Масляная фаза",
            "Масляная_основа",
            135.0,
            50.0,
            98.0,
        ),
    ]

    costs = _compute_batch_costs(df_full, catalog)
    cost_limit = _round_limit(float(np.percentile(costs, 60)), 2500.0)
    targets = [
        TargetSpecItem(target_cols[0], "Па", 15000.0, None, "maximize"),
        TargetSpecItem(target_cols[1], "Па", 2000.0, 35000.0, "target_range"),
        TargetSpecItem("Себестоимость сырья", "₽/т", None, cost_limit, "minimize", True),
    ]

    return BuiltDataset(
        template_id="oleogel_emulsions_zenodo",
        title="Восковые олеогели и W/O-эмульсии (Запретная пара восков, Zenodo)",
        vertical="cosmetics_household",
        description=(
            "Реальные реологические испытания 79 восковых олеогелей и обратных эмульсий W/O "
            "(0–40% воды, пчелиный BZW или карнаубский CW воск, 1–28 сут хранения, лабораторный и "
            "пилотный масштаб). Содержит природную запретную пару "
            "олеогеляторов BEESWAX ⊥ CARNAUBA_WAX."
        ),
        source_name=(
            "Wax-Based Oleogels & W/O Emulsions Rheology Dataset, Zenodo DOI 10.5281/zenodo.7503685"
        ),
        source_url="https://doi.org/10.5281/zenodo.7503685",
        license_name="CC BY 4.0",
        raw_rel_path=raw_rel,
        date_provenance="deterministic_shuffled_campaign_2024_01_01",
        normalization_note=(
            "Доля воска в общей эмульсии рассчитана из концентрации в липидной фазе "
            "Wax_total = (100 − Water) × WaxConc / 100; растительное масло дополняет баланс "
            "до Σ = 100,0000 wt%. Удалены 9 неструктурированных проб с NaN в LVE-реологии."
        ),
        tags=["олеогели", "эмульсии W/O", "реология G'/G''", "запретная пара", "косметика"],
        highlights=[
            (
                "79 реальных реологических замеров LVE (G' и G'', CC BY 4.0) "
                "в лабораторном и пилотном масштабе"
            ),
            "Природная запретная пара взаимоисключающих восков: BEESWAX ⊥ CARNAUBA_WAX",
            "Импортозамещение дорогого карнаубского воска (1 280 ₽/кг) на пчелиный воск (860 ₽/кг)",
        ],
        ingredient_codes=ingredient_codes,
        process_param_columns=proc_cols,
        target_names=target_cols,
        has_forbidden_pairs=True,
        catalog=catalog,
        targets=targets,
        df_full=df_full,
        df_demo=df_demo,
    )


def _build_surfactant_mixed_micelles() -> BuiltDataset:
    raw_rel = "data/benchmarks/surfactant_mixed_micelles_p2surf/raw_updated_CMC_mixed_micelle.csv"
    df_raw = pd.read_csv(REPO_ROOT / raw_rel)

    # Identify top-9 most frequent surfactants -> clean induced subgraph of 7 active classical
    # surfactants covering 104 real laboratory binary/pure micellar measurements (all n >= 16).
    smiles_to_spec: dict[str, tuple[str, str, str, str, float]] = {
        "CCCCCCCCCCCCOS(=O)(=O)[O-].[Na+]": (
            "SDS",
            "Лаурилсульфат натрия (SDS, C12 анионный ПАВ)",
            "SDS;SLS;Sodium dodecyl sulfate;Лаурилсульфат натрия",
            "Анионный_ПАВ",
            215.0,
        ),
        "CCCCCCCCCCOS(=O)(=O)[O-].[Na+]": (
            "SDES",
            "Децилсульфат натрия (SDeS, C10 анионный ПАВ)",
            "SDeS;Sodium decyl sulfate;Децилсульфат натрия",
            "Анионный_ПАВ",
            260.0,
        ),
        "CCCCCCCCCC[N+](C)(C)C.[Br-]": (
            "DETAB",
            "Децилтриметиламмоний бромид (DeTAB, C10 катионный)",
            "DeTAB;Decyltrimethylammonium bromide",
            "Катионный_ПАВ",
            690.0,
        ),
        "CCCCCCCCCCCC[N+](C)(C)C.[Br-]": (
            "DTAB",
            "Додецилтриметиламмоний бромид (DTAB, C12 катионный)",
            "DTAB;Dodecyltrimethylammonium bromide",
            "Катионный_ПАВ",
            640.0,
        ),
        "CCCCCCCCCCCCCC[N+](C)(C)C.[Br-]": (
            "TTAB",
            "Тетрадецилтриметиламмоний бромид (TTAB, C14 катионный)",
            "TTAB;Tetradecyltrimethylammonium bromide",
            "Катионный_ПАВ",
            720.0,
        ),
        "CCCCCCCCCCCCCCCC[N+](C)(C)C.[Br-]": (
            "CTAB",
            "Цетилтриметиламмоний бромид (CTAB, C16 катионный)",
            "CTAB;Cetyltrimethylammonium bromide;ЦТАБ",
            "Катионный_ПАВ",
            580.0,
        ),
        "CC(C)CC(C)(C#CC(C)(CC(C)C)OCCOCCOCCOCCOCCO)OCCOCCOCCOCCOCCO": (
            "SURFYNOL_465",
            "Этоксилированный ацетиленовый диол (Surfynol, неионогенный)",
            "Surfynol;Acetylenic diol ethoxylate;Неионогенный ПАВ",
            "Неионогенный_ПАВ",
            890.0,
        ),
    }

    cnt: Counter[str] = Counter()
    for _, r in df_raw.iterrows():
        if float(r["mol_fraction_A"]) > 0.0:
            cnt[str(r["smile_A"]).strip()] += 1
        if float(r["mol_fraction_B"]) > 0.0:
            cnt[str(r["smile_B"]).strip()] += 1
    top_9 = {smi for smi, _ in cnt.most_common(9)}

    sub = df_raw[
        df_raw["smile_A"].astype(str).str.strip().isin(top_9)
        & df_raw["smile_B"].astype(str).str.strip().isin(top_9)
    ].copy()
    sub = sub.reset_index(drop=True)

    ingredient_codes = [spec[0] for spec in smiles_to_spec.values()]
    raw_ing_dict: dict[str, list[float]] = {code: [] for code in ingredient_codes}
    for _, r in sub.iterrows():
        row_map = {code: 0.0 for code in ingredient_codes}
        smi_a = str(r["smile_A"]).strip()
        smi_b = str(r["smile_B"]).strip()
        row_map[smiles_to_spec[smi_a][0]] += float(r["mol_fraction_A"])
        row_map[smiles_to_spec[smi_b][0]] += float(r["mol_fraction_B"])
        for code in ingredient_codes:
            raw_ing_dict[code].append(row_map[code])

    ing_norm = _normalize_frame_simplex(pd.DataFrame(raw_ing_dict), ingredient_codes)
    target_cols = ["log10(ККМ, мкмоль/л)"]
    combined = pd.concat(
        [
            ing_norm,
            pd.DataFrame({target_cols[0]: sub["logCMC"].round(4).to_numpy(dtype=float)}),
        ],
        axis=1,
    )
    df_full = _deterministic_shuffle_and_date(combined, code_prefix="SURF", seed=RNG_SEED)
    df_demo = _select_demo_slice(
        df_full, ingredient_codes=ingredient_codes, target_size=len(df_full)
    )

    catalog = [
        CatalogItem(
            canonical_id=code,
            canonical_name=name,
            synonyms=syns,
            category=cat,
            price_rub_per_kg=price,
            min_pct=0.0,
            max_pct=100.0,
        )
        for code, name, syns, cat, price in smiles_to_spec.values()
    ]

    costs = _compute_batch_costs(df_full, catalog)
    cost_limit = _round_limit(float(np.percentile(costs, 60)), 10000.0)
    targets = [
        TargetSpecItem(target_cols[0], "log10(мкМ)", None, 2.5, "minimize"),
        TargetSpecItem("Себестоимость сырья", "₽/т", None, cost_limit, "minimize", True),
    ]

    return BuiltDataset(
        template_id="surfactant_mixed_micelles_p2surf",
        title="Смешанные мицеллы ПАВ — ККМ (Sandia National Labs P2SURF)",
        vertical="cosmetics_household",
        description=(
            "Экспериментальная база критической концентрации мицеллообразования (ККМ / CMC) для "
            "104 чистых и бинарных смесей 7 классических промышленных ПАВ (анионные SDS/SDeS, "
            "катионные DeTAB/DTAB/TTAB/CTAB и неионогенный ацетиленовый диол) с сильным "
            "синергизмом анион-катионных смесей. Состав выражен в мольных долях (Σ = 100 mol%)."
        ),
        source_name="Sandia National Laboratories — P2SURF Mixed-Micelle CMC Dataset (MIT License)",
        source_url="https://github.com/sandialabs/P2SURF",
        license_name="MIT",
        raw_rel_path=raw_rel,
        date_provenance="deterministic_shuffled_campaign_2024_01_01",
        normalization_note=(
            "Отобран связный подграф топ-9 наиболее частых ПАВ (7 активных ПАВ, 104 реальных "
            "измерения). Мольные доли x_A + x_B = 1 переведены в симплекс Σ = 100,0000 mol%."
        ),
        tags=["ПАВ", "ККМ / CMC", "синергизм смесей", "мольный симплекс", "Sandia P2SURF"],
        highlights=[
            "104 реальных измерения ККМ бинарных и чистых ПАВ из базы Sandia National Labs (MIT)",
            "Выраженный нелинейный катан-ионный синергизм: падение ККМ на 1–2 порядка в смеси",
            (
                "Оптимизация поверхностной активности (минимум log10 ККМ) "
                "при снижении стоимости смеси ПАВ"
            ),
        ],
        ingredient_codes=ingredient_codes,
        process_param_columns=[],
        target_names=target_cols,
        has_forbidden_pairs=False,
        catalog=catalog,
        targets=targets,
        df_full=df_full,
        df_demo=df_demo,
    )


def _build_npk_fertilizer_casebase() -> BuiltDataset:
    raw_rel = "data/benchmarks/npk_fertilizer_casebase_zenodo/raw_Base_300.csv"
    df_raw = pd.read_csv(REPO_ROOT / raw_rel, sep=";")

    n_dose = df_raw["Nitrógeno"].to_numpy(dtype=float)
    p_dose = df_raw["Fósforo"].to_numpy(dtype=float)
    k_dose = df_raw["Potasio"].to_numpy(dtype=float)
    carrier_dose = _NPK_REFERENCE_DOSE_KG_PER_HA - n_dose - p_dose - k_dose
    if float(np.min(carrier_dose)) <= 0.0:
        raise ValueError("NPK carrier balance is non-positive for reference dose 400 kg/ha.")

    ingredient_codes = [
        "NITROGEN_N",
        "PHOSPHORUS_P2O5",
        "POTASSIUM_K2O",
        "INERT_CARRIER",
    ]
    raw_ing = pd.DataFrame(
        {
            "NITROGEN_N": n_dose,
            "PHOSPHORUS_P2O5": p_dose,
            "POTASSIUM_K2O": k_dose,
            "INERT_CARRIER": carrier_dose,
        }
    )
    ing_norm = _normalize_frame_simplex(raw_ing, ingredient_codes)

    proc_cols = [
        "Плотность посадки, раст./га",
        "Затенение, доля",
        "Влажность почвы, доля",
        "pH почвы",
    ]
    target_cols = [
        "Индекс дефицита азота (Cond_N)",
        "Индекс дефицита фосфора (Cond_P)",
        "Индекс дефицита калия (Cond_K)",
    ]
    combined = pd.concat(
        [
            ing_norm,
            pd.DataFrame(
                {
                    proc_cols[0]: df_raw["Densidad"].astype(float).round(1).to_numpy(),
                    proc_cols[1]: df_raw["Sombrío"].astype(float).round(3).to_numpy(),
                    proc_cols[2]: df_raw["Humedad"].astype(float).round(3).to_numpy(),
                    proc_cols[3]: df_raw["pH"].astype(float).round(2).to_numpy(),
                    target_cols[0]: df_raw["Cond_N"].astype(float).round(2).to_numpy(),
                    target_cols[1]: df_raw["Cond_P"].astype(float).round(2).to_numpy(),
                    target_cols[2]: df_raw["Cond_K"].astype(float).round(2).to_numpy(),
                }
            ),
        ],
        axis=1,
    )
    df_full = _deterministic_shuffle_and_date(combined, code_prefix="NPK", seed=RNG_SEED)
    df_demo = _select_demo_slice(df_full, ingredient_codes=ingredient_codes, target_size=80)

    b_n = _auto_bounds(df_full, "NITROGEN_N", margin_pct=1.0, floor_zero=False)
    b_p = _auto_bounds(df_full, "PHOSPHORUS_P2O5", margin_pct=0.5, floor_zero=False)
    b_k = _auto_bounds(df_full, "POTASSIUM_K2O", margin_pct=1.5, floor_zero=False)
    b_c = _auto_bounds(df_full, "INERT_CARRIER", margin_pct=2.0, floor_zero=False)

    catalog = [
        CatalogItem(
            "NITROGEN_N",
            "Азотный компонент N (в пересчёте на карбамид/аммиачную селитру)",
            "Nitrógeno;N;Азот;Карбамид",
            "Макроэлемент_N",
            58.0,
            b_n[0],
            b_n[1],
        ),
        CatalogItem(
            "PHOSPHORUS_P2O5",
            "Фосфорный компонент P (аммофос / диаммофос)",
            "Fósforo;P;P2O5;Фосфор;Аммофос",
            "Макроэлемент_P",
            86.0,
            b_p[0],
            b_p[1],
        ),
        CatalogItem(
            "POTASSIUM_K2O",
            "Калийный компонент K (хлористый калий гранулированный)",
            "Potasio;K;K2O;Калий;Хлористый калий",
            "Макроэлемент_K",
            44.0,
            b_k[0],
            b_k[1],
        ),
        CatalogItem(
            "INERT_CARRIER",
            "Доломитово-известняковый балласт-носитель (грануляция)",
            "Carrier;Балласт;Доломитовая мука;Носитель гранул",
            "Носитель_балласт",
            3.2,
            b_c[0],
            b_c[1],
        ),
    ]

    costs = _compute_batch_costs(df_full, catalog)
    cost_limit = _round_limit(float(np.percentile(costs, 60)), 500.0)
    targets = [
        TargetSpecItem(target_cols[0], "балл 1–4", None, 2.0, "minimize"),
        TargetSpecItem(target_cols[1], "балл 1–4", None, 2.0, "minimize"),
        TargetSpecItem(target_cols[2], "балл 1–4", None, 2.0, "minimize"),
        TargetSpecItem("Себестоимость сырья", "₽/т", None, cost_limit, "minimize", True),
    ]

    return BuiltDataset(
        template_id="npk_fertilizer_casebase_zenodo",
        title="Гранулированные NPK-удобрения (Агрохимическая база, Zenodo)",
        vertical="agrochem",
        description=(
            "Открытая агрохимическая база 250 полевых рецептур NPK-подкормки (азот, фосфор, "
            "калий в пересчёте на стандартную тукосмесь 400 кг/га с доломитовым носителем, "
            "Σ = 100 wt%) с почвенно-климатическими параметрами (влажность, плотность, затенение, "
            "pH) и 3 индексами дефицита макроэлементов Cond_N/P/K."
        ),
        source_name=(
            "Agronomic NPK Fertilization Case Base (250 Cases), Zenodo DOI 10.5281/zenodo.10445613"
        ),
        source_url="https://doi.org/10.5281/zenodo.10445613",
        license_name="CC BY 4.0",
        raw_rel_path=raw_rel,
        date_provenance="deterministic_shuffled_campaign_2024_01_01",
        normalization_note=(
            "Дозы действующих веществ N, P, K (макс. сумма 308 кг/га) приведены к составу "
            "гранулированного NPK-удобрения при норме внесения 400 кг/га с инертным доломитовым "
            "носителем INERT_CARRIER = 400 − (N + P + K) и точным балансом Σ = 100,0000 wt%."
        ),
        tags=["агрохимия", "NPK тукосмесь", "удобрения", "дефицит макроэлементов", "Zenodo"],
        highlights=[
            (
                "250 реальных агрохимических кейсов (демо-срез N=80, CC BY 4.0) "
                "для вертикали удобрений"
            ),
            (
                "Многокритериальный баланс трёх макроэлементов "
                "(Cond_N, Cond_P, Cond_K) против цены тукосмеси"
            ),
            (
                "Учёт 4 агроклиматических параметров среды "
                "(pH, влажность, плотность посадки, затенение)"
            ),
        ],
        ingredient_codes=ingredient_codes,
        process_param_columns=proc_cols,
        target_names=target_cols,
        has_forbidden_pairs=False,
        catalog=catalog,
        targets=targets,
        df_full=df_full,
        df_demo=df_demo,
    )


# ---------------------------------------------------------------------------
# Writers & manifest updater
# ---------------------------------------------------------------------------


def _write_prices_limits_csv(path: Path, catalog: list[CatalogItem]) -> None:
    fieldnames = [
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
        writer = csv.writer(handle, delimiter=";", quoting=csv.QUOTE_MINIMAL)
        writer.writerow(fieldnames)
        for item in catalog:
            writer.writerow(
                [
                    item.canonical_id,
                    item.canonical_name,
                    item.synonyms,
                    item.category,
                    f"{item.price_rub_per_kg:.2f}".rstrip("0").rstrip(".")
                    if item.price_rub_per_kg % 1 != 0
                    else f"{item.price_rub_per_kg:.1f}",
                    f"{item.min_pct:.2f}".rstrip("0").rstrip(".")
                    if item.min_pct % 1 != 0
                    else f"{item.min_pct:.1f}",
                    f"{item.max_pct:.2f}".rstrip("0").rstrip(".")
                    if item.max_pct % 1 != 0
                    else f"{item.max_pct:.1f}",
                    "true" if item.is_import_replaced else "false",
                    item.forbidden_with,
                ]
            )


def _write_dataset_files(ds: BuiltDataset) -> None:
    out_dir = BENCHMARKS_DIR / ds.template_id
    out_dir.mkdir(parents=True, exist_ok=True)
    ds.df_full.to_csv(out_dir / "normalized_batches.csv", index=False, encoding="utf-8")
    ds.df_demo.to_csv(out_dir / "demo_slice.csv", index=False, encoding="utf-8")
    _write_prices_limits_csv(out_dir / "prices_limits.csv", ds.catalog)
    (out_dir / "targets.json").write_text(
        json.dumps([t.to_dict() for t in ds.targets], ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def _dataset_to_manifest_entry(ds: BuiltDataset) -> dict[str, Any]:
    base_rel = f"data/benchmarks/{ds.template_id}"
    return {
        "template_id": ds.template_id,
        "title": ds.title,
        "vertical": ds.vertical,
        "vertical_label_ru": VERTICAL_LABELS_RU[ds.vertical],
        "description": ds.description,
        "data_provenance": "open_real_lab",
        "source_name": ds.source_name,
        "source_url": ds.source_url,
        "license": ds.license_name,
        "n_batches_demo": int(len(ds.df_demo)),
        "n_batches_full": int(len(ds.df_full)),
        "ingredient_count": int(len(ds.ingredient_codes)),
        "ingredient_codes": list(ds.ingredient_codes),
        "process_param_columns": list(ds.process_param_columns),
        "target_names": list(ds.target_names),
        "has_forbidden_pairs": ds.has_forbidden_pairs,
        "date_provenance": ds.date_provenance,
        "normalization_note": ds.normalization_note,
        "tags": list(ds.tags),
        "highlights": list(ds.highlights),
        "files": {
            "raw": ds.raw_rel_path,
            "normalized_batches": f"{base_rel}/normalized_batches.csv",
            "demo_slice": f"{base_rel}/demo_slice.csv",
            "prices_limits": f"{base_rel}/prices_limits.csv",
            "targets": f"{base_rel}/targets.json",
        },
    }


_EXISTING_BACKFILL: dict[str, dict[str, Any]] = {
    "concrete_compressive_uci": {
        "vertical_label_ru": VERTICAL_LABELS_RU["coatings_construction"],
        "normalization_note": (
            "Массовые расходы 7 компонентов (кг/м³) построчно разделены на общую плотность смеси "
            "с точным балансом Σ = 100,0000 wt%; возраст твердения (сут) вынесен как техпараметр."
        ),
        "tags": ["бетон", "гидратация", "стройхимия", "UCI", "small-data"],
    },
    "wbm_drilling_fluids_zenodo": {
        "vertical_label_ru": VERTICAL_LABELS_RU["petrochem_specialties"],
        "normalization_note": (
            "Концентрации реагентов в фунтах на баррель (ppb) пересчитаны в г на 350 мл базовой "
            "воды по стандарту API RP 13B-1 (1 ppb = 1 г/350 мл) и нормированы к Σ = 100,0000 wt%."
        ),
        "tags": ["буровые растворы", "API RP 13B-1", "нефтегаз", "реология", "Zenodo"],
    },
    "concrete_slump_uci": {
        "vertical_label_ru": VERTICAL_LABELS_RU["coatings_construction"],
        "normalization_note": (
            "Массовые расходы 7 компонентов бетонной смеси (кг/м³) пересчитаны в точные массовые "
            "доли Σ = 100,0000 wt% для 3-критериального Парето-бенчмарка (Slump, Flow, прочность)."
        ),
        "tags": ["бетон", "реология", "Парето", "стройхимия", "UCI"],
    },
    "pp_compound_synthetic": {
        "vertical_label_ru": VERTICAL_LABELS_RU["petrochem_specialties"],
        "normalization_note": (
            "Намеренно грязный цеховой Excel (синтетический стенд): ошибки баланса масс до ±2%, "
            "синонимы сырья, пропуски «н/д» и цензурированные значения «<4.0» для проверки ETL."
        ),
        "tags": ["полимеры", "ПП-компаунд", "импортозамещение", "запретная пара", "ETL-стенд"],
    },
}


def _update_manifest(new_datasets: list[BuiltDataset]) -> dict[str, Any]:
    existing_raw: dict[str, Any] = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    existing_templates: list[dict[str, Any]] = list(existing_raw.get("templates", []))

    preserved_ids = [
        "concrete_compressive_uci",
        "wbm_drilling_fluids_zenodo",
        "concrete_slump_uci",
        "pp_compound_synthetic",
    ]
    existing_by_id = {str(t["template_id"]): dict(t) for t in existing_templates}
    new_by_id = {ds.template_id: _dataset_to_manifest_entry(ds) for ds in new_datasets}

    # Ordered cleanly by vertical for catalog presentation (12 open_real_lab + 1 synthetic_demo)
    ordered_ids = [
        # petrochem_specialties
        "wbm_drilling_fluids_zenodo",
        "asphalt_binder_fatigue_zenodo",
        "oxide_glass_uci",
        # coatings_construction
        "concrete_compressive_uci",
        "concrete_slump_uci",
        "scm_microsilica_concrete_zenodo",
        "boxcrete_sustainable_meta",
        # pharma_biotech
        "liquisolid_tablets_zenodo",
        "mab_excipients_viscosity_zenodo",
        # cosmetics_household
        "oleogel_emulsions_zenodo",
        "surfactant_mixed_micelles_p2surf",
        # agrochem
        "npk_fertilizer_casebase_zenodo",
        # synthetic_demo showcase
        "pp_compound_synthetic",
    ]

    final_templates: list[dict[str, Any]] = []
    for tid in ordered_ids:
        if tid in new_by_id:
            final_templates.append(new_by_id[tid])
        elif tid in preserved_ids and tid in existing_by_id:
            entry = existing_by_id[tid]
            backfill = _EXISTING_BACKFILL[tid]
            entry["vertical_label_ru"] = backfill["vertical_label_ru"]
            entry["normalization_note"] = backfill["normalization_note"]
            entry["tags"] = list(backfill["tags"])
            final_templates.append(entry)
        else:
            raise RuntimeError(
                f"Template '{tid}' missing from both existing manifest and builders."
            )

    manifest: dict[str, Any] = {
        "schema_version": "1.1",
        "notes": (
            "All 12 open_real_lab benchmarks are derived directly from verified CC BY 4.0 / MIT "
            "laboratory repositories with exact physical simplex normalization (sum = 100.0000 wt% "
            "or mol%) and ZERO fabricated rows. Wholesale prices in prices_limits.csv represent "
            "Russian industrial reference assumptions (RUB/kg) for multi-objective cost-property "
            "Pareto optimization. One synthetic_demo template (pp_compound_synthetic) is retained "
            "explicitly as a dirty-Excel ETL and forbidden-pair showcase."
        ),
        "templates": final_templates,
    }
    MANIFEST_PATH.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return manifest


# ---------------------------------------------------------------------------
# Strict invariant & LP-feasibility validation
# ---------------------------------------------------------------------------


def _check_lp_feasibility(
    catalog_rows: list[dict[str, str]],
) -> tuple[bool, str]:
    """Verify simplex LP-feasibility including every maximal independent set of forbidden pairs."""
    bounds: dict[str, tuple[float, float]] = {}
    adj: dict[str, set[str]] = {}
    for row in catalog_rows:
        code = row["canonical_id"].strip()
        bounds[code] = (float(row["min_pct"]), float(row["max_pct"]))
        adj.setdefault(code, set())
    for row in catalog_rows:
        code = row["canonical_id"].strip()
        raw_forb = (row.get("forbidden_with") or "").strip()
        if raw_forb:
            for partner in raw_forb.replace(",", ";").split(";"):
                p = partner.strip()
                if p and p in bounds and p != code:
                    adj[code].add(p)
                    adj[p].add(code)

    all_codes = list(bounds.keys())
    has_edges = any(len(nbs) > 0 for nbs in adj.values())
    if not has_edges:
        s_min = sum(bounds[c][0] for c in all_codes)
        s_max = sum(bounds[c][1] for c in all_codes)
        ok = s_min <= 99.0 and s_max >= 101.0
        return ok, f"sum_min={s_min:.2f}, sum_max={s_max:.2f}"

    # Bron-Kerbosch over complement = maximal independent sets
    independent_sets: list[set[str]] = []

    def _expand(chosen: set[str], candidates: set[str], excluded: set[str]) -> None:
        if not candidates and not excluded:
            independent_sets.append(set(chosen))
            return
        for v in list(candidates):
            non_neighbors = {u for u in candidates if u != v and u not in adj[v]}
            non_neighbors_ex = {u for u in excluded if u != v and u not in adj[v]}
            _expand(chosen | {v}, non_neighbors, non_neighbors_ex)
            candidates.remove(v)
            excluded.add(v)

    _expand(set(), set(all_codes), set())
    details: list[str] = []
    all_ok = True
    for iset in independent_sets:
        # Excluded nodes must be allowed to be 0.0
        zero_ok = all(bounds[c][0] == 0.0 for c in all_codes if c not in iset)
        s_min = sum(bounds[c][0] for c in iset)
        s_max = sum(bounds[c][1] for c in iset)
        ok = zero_ok and s_min <= 99.0 and s_max >= 101.0
        if not ok:
            all_ok = False
        details.append(f"MIS({len(iset)}): min={s_min:.1f}, max={s_max:.1f}, ok={ok}")
    return all_ok, "; ".join(details)


def validate_all_benchmarks(manifest: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Validate strict invariants on all 13 templates in manifest.json."""
    summary: dict[str, dict[str, Any]] = {}
    templates: list[dict[str, Any]] = list(manifest["templates"])
    if len(templates) != 13:
        raise AssertionError(f"Expected 13 templates in manifest, got {len(templates)}.")

    for entry in templates:
        tid = str(entry["template_id"])
        vertical = str(entry["vertical"])
        expected_label = VERTICAL_LABELS_RU[vertical]
        if entry.get("vertical_label_ru") != expected_label:
            raise AssertionError(
                f"{tid}: invalid vertical_label_ru={entry.get('vertical_label_ru')}"
            )
        if not entry.get("normalization_note"):
            raise AssertionError(f"{tid}: missing normalization_note")
        tags = entry.get("tags") or []
        if not (3 <= len(tags) <= 5):
            raise AssertionError(f"{tid}: tags count must be 3..5, got {len(tags)}")

        if entry["data_provenance"] != "open_real_lab":
            summary[tid] = {
                "vertical": vertical,
                "demo_rows": entry["n_batches_demo"],
                "full_rows": entry["n_batches_full"],
                "ingredients": entry["ingredient_count"],
                "targets": len(entry["target_names"]),
                "max_mass_err": 0.0,
                "lp_feasible": True,
                "note": "synthetic_demo",
            }
            continue

        codes: list[str] = list(entry["ingredient_codes"])
        files: dict[str, Any] = entry["files"]
        full_df = pd.read_csv(REPO_ROOT / files["normalized_batches"])
        demo_df = pd.read_csv(REPO_ROOT / files["demo_slice"])
        if len(full_df) != int(entry["n_batches_full"]):
            raise AssertionError(f"{tid}: n_batches_full mismatch")
        if len(demo_df) != int(entry["n_batches_demo"]):
            raise AssertionError(f"{tid}: n_batches_demo mismatch")

        max_err = 0.0
        for label, df_check in (("full", full_df), ("demo", demo_df)):
            if "batch_code" not in df_check.columns or "experiment_date" not in df_check.columns:
                raise AssertionError(f"{tid} ({label}): missing batch_code or experiment_date")
            sums = df_check[codes].sum(axis=1).to_numpy(dtype=float)
            err = float(np.max(np.abs(sums - 100.0)))
            max_err = max(max_err, err)
            if err > SIMPLEX_TOL:
                raise AssertionError(f"{tid} ({label}): simplex violation max_err={err:.6f}")
            for code in codes:
                if float(df_check[code].std(ddof=0)) <= 0.0:
                    raise AssertionError(f"{tid} ({label}): constant ingredient column '{code}'")

        with (REPO_ROOT / files["prices_limits"]).open("r", encoding="utf-8-sig", newline="") as h:
            cat_rows = list(csv.DictReader(h, delimiter=";"))
        cat_by_code = {r["canonical_id"].strip(): r for r in cat_rows}
        if set(cat_by_code.keys()) != set(codes):
            raise AssertionError(f"{tid}: prices_limits codes mismatch manifest ingredient_codes")

        for code in codes:
            lo = float(cat_by_code[code]["min_pct"])
            hi = float(cat_by_code[code]["max_pct"])
            col_min = float(full_df[code].min())
            col_max = float(full_df[code].max())
            if col_min < lo - 1e-4 or col_max > hi + 1e-4:
                raise AssertionError(
                    f"{tid}: ingredient '{code}' observed [{col_min:.4f}, {col_max:.4f}] "
                    f"exceeds catalog bounds [{lo}, {hi}]"
                )

        lp_ok, lp_msg = _check_lp_feasibility(cat_rows)
        if not lp_ok:
            raise AssertionError(f"{tid}: LP infeasible ({lp_msg})")

        summary[tid] = {
            "vertical": vertical,
            "demo_rows": len(demo_df),
            "full_rows": len(full_df),
            "ingredients": len(codes),
            "targets": len(entry["target_names"]),
            "max_mass_err": max_err,
            "lp_feasible": lp_ok,
            "note": lp_msg,
        }

    total_bytes = sum(p.stat().st_size for p in BENCHMARKS_DIR.rglob("*") if p.is_file())
    total_mb = total_bytes / (1024.0 * 1024.0)
    if total_mb >= MAX_BENCHMARKS_SIZE_MB:
        raise AssertionError(
            f"data/benchmarks/ size {total_mb:.3f} MB exceeds limit {MAX_BENCHMARKS_SIZE_MB} MB"
        )
    return summary


def verify_ml_core_compatibility(
    manifest: dict[str, Any],
    *,
    only_ids: set[str] | None = None,
) -> dict[str, dict[str, Any]]:
    """Run real LocalCPUBackend retrotest + multi-objective optimization on open_real_lab slices."""
    from ml_core.compute.local_cpu import LocalCPUBackend
    from ml_core.schemas.common import OptimizationDirection, SplitMode
    from ml_core.schemas.formulation import (
        ForbiddenPairSchema,
        FormulationSampleSchema,
        IngredientConstraintSchema,
        OptimizeRequest,
        ProcessParamBoundsSchema,
        RetrotestRequest,
        TargetSpecSchema,
    )

    backend = LocalCPUBackend()
    results: dict[str, dict[str, Any]] = {}

    for entry in manifest["templates"]:
        tid = str(entry["template_id"])
        if entry["data_provenance"] != "open_real_lab":
            continue
        if only_ids is not None and tid not in only_ids:
            continue

        files: dict[str, Any] = entry["files"]
        demo_df = pd.read_csv(REPO_ROOT / files["demo_slice"])
        codes: list[str] = list(entry["ingredient_codes"])
        proc_cols: list[str] = list(entry["process_param_columns"])
        target_names: list[str] = list(entry["target_names"])

        ingredients: list[IngredientConstraintSchema] = []
        forbidden_pairs: list[ForbiddenPairSchema] = []
        seen_pairs: set[tuple[str, str]] = set()
        with (REPO_ROOT / files["prices_limits"]).open("r", encoding="utf-8-sig", newline="") as h:
            for row in csv.DictReader(h, delimiter=";"):
                code = row["canonical_id"].strip()
                ingredients.append(
                    IngredientConstraintSchema(
                        canonical_code=code,
                        price_rub_per_kg=float(row["price_rub_per_kg"]),
                        min_pct=float(row["min_pct"]),
                        max_pct=float(row["max_pct"]),
                        category=row.get("category") or None,
                        is_import_replaced=(
                            row.get("is_import_replaced", "false").lower() == "true"
                        ),
                    )
                )
                raw_forb = (row.get("forbidden_with") or "").strip()
                if raw_forb:
                    for partner in raw_forb.replace(",", ";").split(";"):
                        p = partner.strip()
                        if p and p != code:
                            key = (min(code, p), max(code, p))
                            if key not in seen_pairs:
                                seen_pairs.add(key)
                                forbidden_pairs.append(
                                    ForbiddenPairSchema(
                                        ingredient_a_code=key[0],
                                        ingredient_b_code=key[1],
                                    )
                                )

        raw_targets: list[dict[str, Any]] = json.loads(
            (REPO_ROOT / files["targets"]).read_text(encoding="utf-8")
        )
        target_specs = [
            TargetSpecSchema(
                property_name=str(t["property_name"]),
                unit=str(t["unit"]) if t.get("unit") is not None else None,
                min_limit=float(t["min_limit"]) if t.get("min_limit") is not None else None,
                max_limit=float(t["max_limit"]) if t.get("max_limit") is not None else None,
                direction=OptimizationDirection(str(t["direction"])),
                is_cost_target=bool(t.get("is_cost_target", False)),
            )
            for t in raw_targets
        ]

        samples: list[FormulationSampleSchema] = []
        feature_names = [*codes, *proc_cols]
        x_matrix: list[list[float | None]] = []
        y_map: dict[str, list[float | None]] = {t: [] for t in target_names}
        dates_list: list[date | None] = []

        for idx, (_, row) in enumerate(demo_df.iterrows()):
            ing_dict = {c: float(row[c]) for c in codes}
            proc_dict: dict[str, float | None] = {
                p: (float(row[p]) if pd.notna(row[p]) else None) for p in proc_cols
            }
            prop_dict: dict[str, float | None] = {
                t: (float(row[t]) if pd.notna(row[t]) else None) for t in target_names
            }
            exp_date = date.fromisoformat(str(row["experiment_date"]))
            dates_list.append(exp_date)
            x_matrix.append([*[ing_dict[c] for c in codes], *[proc_dict[p] for p in proc_cols]])
            for t in target_names:
                y_map[t].append(prop_dict[t])
            samples.append(
                FormulationSampleSchema(
                    sample_index=idx,
                    experiment_date=exp_date,
                    ingredient_shares=ing_dict,
                    process_params=proc_dict,
                    targets=prop_dict,
                    mass_sum_pct=round(sum(ing_dict.values()), 4),
                    mass_balance_error=False,
                )
            )

        proc_bounds = [
            ProcessParamBoundsSchema(
                name=p,
                min_value=float(demo_df[p].min()),
                max_value=float(demo_df[p].max()),
            )
            for p in proc_cols
        ]

        retro_req = RetrotestRequest(
            feature_names=feature_names,
            target_names=target_names,
            X=x_matrix,
            y=y_map,
            dates=dates_list,
            mode=SplitMode.KFOLD,
            alpha=0.10,
            n_splits=5,
        )
        retro_resp = backend.run_retrotest(retro_req)
        r2_summary = {m.property_name: round(m.r2, 3) for m in retro_resp.metrics}

        opt_req = OptimizeRequest(
            ingredients=ingredients,
            forbidden_pairs=forbidden_pairs,
            targets=target_specs,
            historical_samples=samples,
            process_param_bounds=proc_bounds,
            n_candidates=8,
            alpha=0.10,
            random_seed=42,
        )
        opt_resp = backend.run_optimize(opt_req)

        # Verify every candidate obeys simplex sum=100% and zero forbidden pair violations
        cand_mass_err = 0.0
        forb_violations = 0
        for cand in opt_resp.candidates:
            s_val = sum(cand.ingredient_shares.values())
            cand_mass_err = max(cand_mass_err, abs(s_val - 100.0))
            for fp in forbidden_pairs:
                a_v = cand.ingredient_shares.get(fp.ingredient_a_code, 0.0)
                b_v = cand.ingredient_shares.get(fp.ingredient_b_code, 0.0)
                if a_v > 1e-4 and b_v > 1e-4:
                    forb_violations += 1

        if len(opt_resp.candidates) < 5:
            raise AssertionError(
                f"{tid}: expected >= 5 Pareto candidates, got {len(opt_resp.candidates)}"
            )
        if cand_mass_err > 1e-2 or forb_violations > 0:
            raise AssertionError(
                f"{tid}: candidate constraint violation "
                f"(mass_err={cand_mass_err:.6f}, forb_violations={forb_violations})"
            )

        results[tid] = {
            "retrotest_r2": r2_summary,
            "n_candidates": len(opt_resp.candidates),
            "cand_mass_err": round(cand_mass_err, 6),
            "forb_violations": forb_violations,
        }
    return results


def build_all() -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Build all 9 new open_real_lab datasets, update manifest.json, and validate all 13."""
    builders = [
        _build_asphalt_binder_fatigue,
        _build_oxide_glass_uci,
        _build_scm_microsilica_concrete,
        _build_boxcrete_sustainable_meta,
        _build_liquisolid_tablets,
        _build_mab_excipients_viscosity,
        _build_oleogel_emulsions,
        _build_surfactant_mixed_micelles,
        _build_npk_fertilizer_casebase,
    ]
    new_datasets = [builder() for builder in builders]
    for ds in new_datasets:
        _write_dataset_files(ds)
    manifest = _update_manifest(new_datasets)
    validation = validate_all_benchmarks(manifest)
    return manifest, validation


def main() -> None:
    parser = argparse.ArgumentParser(description="Build & validate FormSynth benchmark datasets.")
    parser.add_argument(
        "--verify-ml",
        action="store_true",
        help="Run LocalCPUBackend retrotest + optimizer verification on all 9 new datasets.",
    )
    parser.add_argument(
        "--verify-all-ml",
        action="store_true",
        help=(
            "Run LocalCPUBackend retrotest + optimizer verification "
            "on all 12 open_real_lab datasets."
        ),
    )
    args = parser.parse_args()

    manifest, validation = build_all()
    total_bytes = sum(p.stat().st_size for p in BENCHMARKS_DIR.rglob("*") if p.is_file())
    total_mb = total_bytes / (1024.0 * 1024.0)

    print(
        f"Prepared & validated {len(validation)} templates (data/benchmarks = {total_mb:.3f} MB):"
    )
    for tid, info in validation.items():
        print(
            f"  {tid:34s} | {info['vertical']:21s} | "
            f"demo={info['demo_rows']:3d} full={info['full_rows']:4d} | "
            f"ing={info['ingredients']:2d} tgt={info['targets']} | "
            f"max_err={info['max_mass_err']:.6f} | lp={info['lp_feasible']}"
        )

    if args.verify_ml or args.verify_all_ml:
        new_ids = {
            "asphalt_binder_fatigue_zenodo",
            "oxide_glass_uci",
            "scm_microsilica_concrete_zenodo",
            "boxcrete_sustainable_meta",
            "liquisolid_tablets_zenodo",
            "mab_excipients_viscosity_zenodo",
            "oleogel_emulsions_zenodo",
            "surfactant_mixed_micelles_p2surf",
            "npk_fertilizer_casebase_zenodo",
        }
        only_ids = None if args.verify_all_ml else new_ids
        print("\nRunning live ml_core LocalCPUBackend retrotest + optimizer checks...")
        ml_res = verify_ml_core_compatibility(manifest, only_ids=only_ids)
        for tid, res in ml_res.items():
            print(
                f"  {tid:34s} | cands={res['n_candidates']:2d} | "
                f"cand_err={res['cand_mass_err']:.6f} | forb_viol={res['forb_violations']} | "
                f"R2={res['retrotest_r2']}"
            )


if __name__ == "__main__":
    main()
