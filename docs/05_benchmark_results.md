# FormSynth Stage 3.6 — Реальные бенчмарки Core 1 (12 Open Lab + Synthetic)

> **Политика честности данных:** все метрики в этом документе получены прямым запуском `.venv\Scripts\python.exe scripts/run_benchmarks.py --backend local_cpu --output docs/05_benchmark_results.md` на реальных открытых лабораторных датасетах и явно отделённом синтетическом стенде `pp_compound_synthetic`. Ни одна строка и ни одна цифра не сфабрикованы.

## Метаданные прогона

- **Дата прогона (UTC):** `2026-12-15 17:09:35 UTC`
- **Compute Backend:** `local_cpu`
- **Количество датасетов:** `13`
- **Модель ретро-теста:** `local-cpu-catboost-et-hgb-mapie-v1` (actual_engine: `catboost_et_hgb_cpu`)
- **Модель оптимизации:** `local-cpu-catboost-et-hgb-mapie-pareto-v1` (actual_engine: `catboost_pareto_cpu`)
- **Среда выполнения:** Python `3.11.8` на `Windows 10` (`AMD64`)
- **Воспроизводимость:** `python scripts/run_benchmarks.py --backend local_cpu --output docs/05_benchmark_results.md`

---

## 1. Происхождение данных, лицензии и нормализация (Provenance & License)

| `template_id` | Происхождение (`data_provenance`) | Источник и лицензия | Полный N / Демо N | Ингредиенты / Процесс / Цели | Нормализация масс и даты |
| --- | --- | --- | ---: | ---: | --- |
| `wbm_drilling_fluids_zenodo` | `open_real_lab` (Реальная лаб. база) | [RIPI & PUT Laboratory Campaign (2023–2024), Zenodo DOI 10.5281/zenodo.21868871](https://doi.org/10.5281/zenodo.21868871) — **CC BY 4.0** | 620 / 80 | 12 / 1 / 3 | API RP 13B-1: 1 ppb = 0.99855 г / 350 мл воды → wt% (Σ = 100.0000%); реальные `Test_Date` (2023–2024) |
| `asphalt_binder_fatigue_zenodo` | `open_real_lab` (Реальная лаб. база) | [4PB Asphalt Mixture Fatigue Dataset (38 Mixes, 455 Beams), Zenodo DOI 10.5281/zenodo.25085268](https://doi.org/10.5281/zenodo.25085268) — **CC BY 4.0** | 455 / 80 | 9 / 2 / 3 | wt% нормализация (Σ = 100.0000%); даты: `deterministic_shuffled_campaign_2024_01_01` |
| `oxide_glass_uci` | `open_real_lab` (Реальная лаб. база) | [B. German (1987), UCI Machine Learning Repository (ID 42: Glass Identification)](https://archive.ics.uci.edu/dataset/42/glass+identification) — **CC BY 4.0** | 214 / 100 | 8 / 0 / 1 | wt% нормализация (Σ = 100.0000%); даты: `deterministic_shuffled_campaign_2024_01_01` |
| `concrete_compressive_uci` | `open_real_lab` (Реальная лаб. база) | [I-Cheng Yeh (1998), UCI Machine Learning Repository (ID 165)](https://archive.ics.uci.edu/dataset/165/concrete+compressive+strength) — **CC BY 4.0** | 1030 / 80 | 7 / 1 / 1 | кг/м³ → точные wt% (Σ = 100.0000%); детерминированный индекс дат с 2024-01-01 |
| `concrete_slump_uci` | `open_real_lab` (Реальная лаб. база) | [I-Cheng Yeh (2007), UCI Machine Learning Repository (ID 182)](https://archive.ics.uci.edu/dataset/182/concrete+slump+test) — **CC BY 4.0** | 103 / 103 | 7 / 0 / 3 | кг/м³ → точные wt% (Σ = 100.0000%); детерминированный индекс дат с 2024-01-01 |
| `scm_microsilica_concrete_zenodo` | `open_real_lab` (Реальная лаб. база) | [SCM & Microsilica Concrete Compressive Strength Dataset (1,006 Mixes), Zenodo DOI 10.5281/zenodo.24108549](https://doi.org/10.5281/zenodo.24108549) — **CC BY 4.0** | 1006 / 80 | 8 / 0 / 1 | wt% нормализация (Σ = 100.0000%); даты: `deterministic_shuffled_campaign_2024_01_01` |
| `boxcrete_sustainable_meta` | `open_real_lab` (Реальная лаб. база) | [Meta AI Research — SustainableConcrete / BoxCrete (MIT License)](https://github.com/facebookresearch/SustainableConcrete) — **MIT** | 670 / 80 | 7 / 2 / 2 | wt% нормализация (Σ = 100.0000%); даты: `deterministic_shuffled_campaign_2024_01_01` |
| `liquisolid_tablets_zenodo` | `open_real_lab` (Реальная лаб. база) | [Tadalafil Liquisolid Tablets Compression & Disintegration Dataset, Zenodo DOI 10.5281/zenodo.22297383](https://doi.org/10.5281/zenodo.22297383) — **CC BY 4.0** | 80 / 80 | 4 / 1 / 3 | wt% нормализация (Σ = 100.0000%); даты: `deterministic_shuffled_campaign_2024_01_01` |
| `mab_excipients_viscosity_zenodo` | `open_real_lab` (Реальная лаб. база) | [High-Concentration mAb Viscosity-Reducing Excipients Screening (Table S1), Zenodo DOI 10.5281/zenodo.14409284](https://doi.org/10.5281/zenodo.14409284) — **CC BY 4.0** | 58 / 58 | 5 / 1 / 2 | wt% нормализация (Σ = 100.0000%); даты: `deterministic_shuffled_campaign_2024_01_01` |
| `oleogel_emulsions_zenodo` | `open_real_lab` (Реальная лаб. база) | [Wax-Based Oleogels & W/O Emulsions Rheology Dataset, Zenodo DOI 10.5281/zenodo.7503685](https://doi.org/10.5281/zenodo.7503685) — **CC BY 4.0** | 79 / 79 | 4 / 2 / 2 | wt% нормализация (Σ = 100.0000%); даты: `deterministic_shuffled_campaign_2024_01_01` |
| `surfactant_mixed_micelles_p2surf` | `open_real_lab` (Реальная лаб. база) | [Sandia National Laboratories — P2SURF Mixed-Micelle CMC Dataset (MIT License)](https://github.com/sandialabs/P2SURF) — **MIT** | 104 / 104 | 7 / 0 / 1 | wt% нормализация (Σ = 100.0000%); даты: `deterministic_shuffled_campaign_2024_01_01` |
| `npk_fertilizer_casebase_zenodo` | `open_real_lab` (Реальная лаб. база) | [Agronomic NPK Fertilization Case Base (250 Cases), Zenodo DOI 10.5281/zenodo.10445613](https://doi.org/10.5281/zenodo.10445613) — **CC BY 4.0** | 250 / 80 | 4 / 4 / 3 | wt% нормализация (Σ = 100.0000%); даты: `deterministic_shuffled_campaign_2024_01_01` |
| `pp_compound_synthetic` | `synthetic_demo` (Синтетический стенд) | FormSynth Internal ETL & Constraint Showcase Fixture — **Internal Demo Fixture** | 45 / 43 | 6 / 2 / 3 | 45 строк Excel → 43 валидных замеса (исключены 2 протокольных выброса `PP-T-031`, `PP-T-040`); нормализация ошибок баланса |

*Примечание по ценам:* оптовые цены сырья (`₽/кг`) в `prices_limits.csv` для открытых датасетов заданы как реалистичные российские промышленные ориентиры для расчёта Парето-фронта «себестоимость vs свойства», поскольку исходные научные публикации не содержат прайс-листов.

---

## 2. Слепой ретро-тест (Zero-Leakage Blind Retrotest: Ensemble + MAPIE v1 vs Ridge)

Во всех прогонах импутация медианой, масштабирование, обучение ансамбля `FormulationEnsembleRegressor` внутри `MAPIE v1 CV+` (`α = 0.10`, целевое покрытие 90%), линейный бейзлайн `Ridge(α = 1.0)` и детектор области применимости `LedoitWolfKnnOODDetector` обучались строго внутри каждого train-фолда без утечки данных.

### 2.1. 5-Fold Cross-Validation (`kfold`, `n_splits=5`, `α=0.10`)

| Датасет | Provenance | N (eval) | Целевое свойство | R² (Ens) | Ridge R² | Δ R² | MAE (Ens) | Ridge MAE | RMSE | PICP 90% | OOD (In/Bdr/High) | Время, с |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| `wbm_drilling_fluids_zenodo` | `open_real_lab` | 50 (50) | Пластическая вязкость PV, сП | 0.950 | 0.950 | **+0.001** | 1.58 | 1.60 | 1.91 | 98.0% | 39/5/6 | 36.95 |
| `wbm_drilling_fluids_zenodo` | `open_real_lab` | 50 (50) | ДНС (Yield Point), фунт/100 фут² | 0.956 | 0.956 | **-0.001** | 1.87 | 1.90 | 2.35 | 88.0% | 39/5/6 | 36.95 |
| `wbm_drilling_fluids_zenodo` | `open_real_lab` | 50 (50) | Фильтрация API, мл/30 мин | 0.550 | 0.587 | **-0.037** | 1.88 | 1.78 | 2.64 | 92.0% | 39/5/6 | 36.95 |
| `wbm_drilling_fluids_zenodo` | `open_real_lab` | 80 (80) | Пластическая вязкость PV, сП | 0.951 | 0.948 | **+0.003** | 1.36 | 1.42 | 1.75 | 92.5% | 63/12/5 | 44.91 |
| `wbm_drilling_fluids_zenodo` | `open_real_lab` | 80 (80) | ДНС (Yield Point), фунт/100 фут² | 0.955 | 0.948 | **+0.007** | 2.08 | 2.22 | 2.53 | 93.8% | 63/12/5 | 44.91 |
| `wbm_drilling_fluids_zenodo` | `open_real_lab` | 80 (80) | Фильтрация API, мл/30 мин | 0.672 | 0.654 | **+0.018** | 1.68 | 1.77 | 2.47 | 91.2% | 63/12/5 | 44.91 |
| `wbm_drilling_fluids_zenodo` | `open_real_lab` | 120 (120) | Пластическая вязкость PV, сП | 0.959 | 0.944 | **+0.015** | 1.10 | 1.31 | 1.46 | 91.7% | 101/13/6 | 57.20 |
| `wbm_drilling_fluids_zenodo` | `open_real_lab` | 120 (120) | ДНС (Yield Point), фунт/100 фут² | 0.946 | 0.936 | **+0.010** | 2.07 | 2.26 | 2.51 | 95.0% | 101/13/6 | 57.20 |
| `wbm_drilling_fluids_zenodo` | `open_real_lab` | 120 (120) | Фильтрация API, мл/30 мин | 0.745 | 0.694 | **+0.051** | 1.35 | 1.51 | 2.00 | 93.3% | 101/13/6 | 57.20 |
| `asphalt_binder_fatigue_zenodo` | `open_real_lab` | 50 (50) | Динамический модуль |E*| (4PB), МПа | 0.895 | 0.830 | **+0.066** | 353.22 | 481.58 | 458.03 | 94.0% | 43/3/4 | 34.21 |
| `asphalt_binder_fatigue_zenodo` | `open_real_lab` | 50 (50) | Усталостная долговечность log10(Nf) | 0.350 | 0.311 | **+0.039** | 0.29 | 0.30 | 0.38 | 94.0% | 43/3/4 | 34.21 |
| `asphalt_binder_fatigue_zenodo` | `open_real_lab` | 50 (50) | Индекс трещиностойкости CT_index | 0.774 | 0.764 | **+0.010** | 29.98 | 33.08 | 45.77 | 96.0% | 43/3/4 | 34.21 |
| `asphalt_binder_fatigue_zenodo` | `open_real_lab` | 80 (80) | Динамический модуль |E*| (4PB), МПа | 0.917 | 0.864 | **+0.053** | 275.46 | 370.77 | 384.74 | 93.8% | 72/7/1 | 42.13 |
| `asphalt_binder_fatigue_zenodo` | `open_real_lab` | 80 (80) | Усталостная долговечность log10(Nf) | 0.106 | 0.165 | **-0.059** | 0.31 | 0.30 | 0.41 | 91.2% | 72/7/1 | 42.13 |
| `asphalt_binder_fatigue_zenodo` | `open_real_lab` | 80 (80) | Индекс трещиностойкости CT_index | 0.767 | 0.591 | **+0.176** | 32.04 | 43.40 | 56.83 | 91.2% | 72/7/1 | 42.13 |
| `asphalt_binder_fatigue_zenodo` | `open_real_lab` | 120 (120) | Динамический модуль |E*| (4PB), МПа | 0.898 | 0.781 | **+0.117** | 258.97 | 433.93 | 381.97 | 91.7% | 107/9/4 | 49.40 |
| `asphalt_binder_fatigue_zenodo` | `open_real_lab` | 120 (120) | Усталостная долговечность log10(Nf) | 0.125 | 0.109 | **+0.016** | 0.36 | 0.37 | 0.46 | 91.7% | 107/9/4 | 49.40 |
| `asphalt_binder_fatigue_zenodo` | `open_real_lab` | 120 (120) | Индекс трещиностойкости CT_index | 0.924 | 0.589 | **+0.335** | 19.77 | 49.26 | 32.73 | 98.3% | 107/9/4 | 49.40 |
| `oxide_glass_uci` | `open_real_lab` | 50 (50) | Показатель преломления RI | 0.748 | 0.770 | **-0.022** | 0.00 | 0.00 | 0.00 | 92.0% | 43/4/3 | 11.79 |
| `oxide_glass_uci` | `open_real_lab` | 80 (80) | Показатель преломления RI | 0.775 | 0.787 | **-0.013** | 0.00 | 0.00 | 0.00 | 95.0% | 70/5/5 | 15.21 |
| `oxide_glass_uci` | `open_real_lab` | 120 (120) | Показатель преломления RI | 0.883 | 0.888 | **-0.004** | 0.00 | 0.00 | 0.00 | 91.7% | 106/9/5 | 16.15 |
| `concrete_compressive_uci` | `open_real_lab` | 50 (50) | Прочность при сжатии, МПа | 0.688 | 0.451 | **+0.236** | 8.31 | 11.01 | 10.31 | 92.0% | 42/4/4 | 12.31 |
| `concrete_compressive_uci` | `open_real_lab` | 80 (80) | Прочность при сжатии, МПа | 0.793 | 0.587 | **+0.206** | 6.14 | 9.03 | 8.06 | 92.5% | 68/7/5 | 14.75 |
| `concrete_compressive_uci` | `open_real_lab` | 120 (120) | Прочность при сжатии, МПа | 0.857 | 0.617 | **+0.240** | 5.15 | 8.61 | 6.72 | 93.3% | 105/9/6 | 15.14 |
| `concrete_slump_uci` | `open_real_lab` | 50 (50) | Прочность при сжатии (28 сут), МПа | 0.905 | 0.861 | **+0.044** | 1.81 | 2.23 | 2.37 | 86.0% | 40/6/4 | 35.88 |
| `concrete_slump_uci` | `open_real_lab` | 50 (50) | Осадка конуса (Slump), см | 0.291 | 0.249 | **+0.042** | 6.31 | 6.67 | 7.59 | 96.0% | 40/6/4 | 35.88 |
| `concrete_slump_uci` | `open_real_lab` | 50 (50) | Расплыв конуса (Flow), см | 0.421 | 0.379 | **+0.042** | 11.51 | 12.35 | 14.20 | 92.0% | 40/6/4 | 35.88 |
| `concrete_slump_uci` | `open_real_lab` | 80 (80) | Прочность при сжатии (28 сут), МПа | 0.934 | 0.853 | **+0.081** | 1.55 | 2.30 | 1.95 | 90.0% | 69/3/8 | 41.47 |
| `concrete_slump_uci` | `open_real_lab` | 80 (80) | Осадка конуса (Slump), см | 0.302 | 0.222 | **+0.080** | 5.49 | 5.94 | 7.05 | 92.5% | 69/3/8 | 41.47 |
| `concrete_slump_uci` | `open_real_lab` | 80 (80) | Расплыв конуса (Flow), см | 0.344 | 0.367 | **-0.023** | 11.31 | 11.17 | 13.87 | 91.2% | 69/3/8 | 41.47 |
| `concrete_slump_uci` | `open_real_lab` | 103 (103) | Прочность при сжатии (28 сут), МПа | 0.944 | 0.870 | **+0.075** | 1.39 | 2.12 | 1.84 | 90.3% | 90/4/9 | 48.54 |
| `concrete_slump_uci` | `open_real_lab` | 103 (103) | Осадка конуса (Slump), см | 0.325 | 0.200 | **+0.125** | 5.60 | 6.45 | 7.16 | 92.2% | 90/4/9 | 48.54 |
| `concrete_slump_uci` | `open_real_lab` | 103 (103) | Расплыв конуса (Flow), см | 0.388 | 0.380 | **+0.009** | 10.75 | 11.37 | 13.67 | 89.3% | 90/4/9 | 48.54 |
| `scm_microsilica_concrete_zenodo` | `open_real_lab` | 50 (50) | Прочность при сжатии (цилиндр), МПа | 0.708 | 0.695 | **+0.013** | 8.57 | 8.71 | 11.16 | 94.0% | 43/4/3 | 12.70 |
| `scm_microsilica_concrete_zenodo` | `open_real_lab` | 80 (80) | Прочность при сжатии (цилиндр), МПа | 0.565 | 0.446 | **+0.119** | 10.03 | 11.51 | 13.72 | 96.2% | 71/3/6 | 15.42 |
| `scm_microsilica_concrete_zenodo` | `open_real_lab` | 120 (120) | Прочность при сжатии (цилиндр), МПа | 0.653 | 0.456 | **+0.197** | 8.56 | 11.46 | 11.67 | 90.0% | 106/7/7 | 16.06 |
| `boxcrete_sustainable_meta` | `open_real_lab` | 50 (50) | Прочность при сжатии, МПа | 0.358 | 0.247 | **+0.111** | 12.74 | 13.93 | 17.02 | 94.0% | 42/2/6 | 22.45 |
| `boxcrete_sustainable_meta` | `open_real_lab` | 50 (50) | Углеродный след GWP, кг CO2/м³ | 0.999 | 0.996 | **+0.003** | 3.61 | 5.80 | 5.02 | 96.0% | 42/2/6 | 22.45 |
| `boxcrete_sustainable_meta` | `open_real_lab` | 80 (80) | Прочность при сжатии, МПа | 0.643 | 0.530 | **+0.113** | 7.74 | 9.65 | 11.45 | 92.5% | 70/5/5 | 27.13 |
| `boxcrete_sustainable_meta` | `open_real_lab` | 80 (80) | Углеродный след GWP, кг CO2/м³ | 1.000 | 0.998 | **+0.001** | 1.93 | 4.08 | 2.72 | 95.0% | 70/5/5 | 27.13 |
| `boxcrete_sustainable_meta` | `open_real_lab` | 120 (120) | Прочность при сжатии, МПа | 0.760 | 0.570 | **+0.190** | 6.07 | 8.68 | 8.50 | 93.3% | 107/5/8 | 30.32 |
| `boxcrete_sustainable_meta` | `open_real_lab` | 120 (120) | Углеродный след GWP, кг CO2/м³ | 0.999 | 0.998 | **+0.001** | 2.70 | 4.72 | 3.65 | 95.8% | 107/5/8 | 30.32 |
| `liquisolid_tablets_zenodo` | `open_real_lab` | 50 (50) | Твёрдость таблетки, Н | 0.932 | 0.895 | **+0.037** | 4.88 | 6.78 | 6.74 | 90.0% | 45/3/2 | 33.95 |
| `liquisolid_tablets_zenodo` | `open_real_lab` | 50 (50) | Прочность на разрыв, МПа | 0.830 | 0.790 | **+0.040** | 0.09 | 0.11 | 0.12 | 94.0% | 45/3/2 | 33.95 |
| `liquisolid_tablets_zenodo` | `open_real_lab` | 50 (26) | Время распадаемости, мин | 0.977 | 0.941 | **+0.036** | 0.11 | 0.19 | 0.15 | 96.2% | 45/3/2 | 33.95 |
| `liquisolid_tablets_zenodo` | `open_real_lab` | 80 (80) | Твёрдость таблетки, Н | 0.935 | 0.903 | **+0.033** | 4.55 | 6.06 | 6.28 | 92.5% | 71/9/0 | 33.27 |
| `liquisolid_tablets_zenodo` | `open_real_lab` | 80 (80) | Прочность на разрыв, МПа | 0.867 | 0.818 | **+0.050** | 0.07 | 0.10 | 0.10 | 92.5% | 71/9/0 | 33.27 |
| `liquisolid_tablets_zenodo` | `open_real_lab` | 80 (48) | Время распадаемости, мин | 0.974 | 0.923 | **+0.051** | 0.10 | 0.21 | 0.15 | 91.7% | 71/9/0 | 33.27 |
| `mab_excipients_viscosity_zenodo` | `open_real_lab` | 50 (50) | Динамическая вязкость, мПа·с | 0.247 | 0.216 | **+0.030** | 4.83 | 4.87 | 6.32 | 86.0% | 41/5/4 | 24.39 |
| `mab_excipients_viscosity_zenodo` | `open_real_lab` | 50 (42) | Мономерность (40 °C, 4 нед), % | 0.579 | -0.076 | **+0.656** | 1.08 | 2.04 | 1.62 | 92.9% | 41/5/4 | 24.39 |
| `oleogel_emulsions_zenodo` | `open_real_lab` | 50 (50) | Модуль упругости G' LVE, Па | 0.694 | 0.605 | **+0.089** | 13018.07 | 14725.20 | 21812.17 | 92.0% | 44/3/3 | 23.78 |
| `oleogel_emulsions_zenodo` | `open_real_lab` | 50 (50) | Модуль потерь G'' LVE, Па | 0.708 | 0.616 | **+0.092** | 4991.15 | 6423.42 | 7570.45 | 94.0% | 44/3/3 | 23.78 |
| `oleogel_emulsions_zenodo` | `open_real_lab` | 79 (79) | Модуль упругости G' LVE, Па | 0.849 | 0.604 | **+0.246** | 8889.22 | 18431.60 | 16157.45 | 91.1% | 70/5/4 | 24.48 |
| `oleogel_emulsions_zenodo` | `open_real_lab` | 79 (79) | Модуль потерь G'' LVE, Па | 0.827 | 0.551 | **+0.276** | 3414.34 | 8025.25 | 6432.88 | 88.6% | 70/5/4 | 24.48 |
| `surfactant_mixed_micelles_p2surf` | `open_real_lab` | 50 (50) | log10(ККМ, мкмоль/л) | 0.646 | 0.209 | **+0.438** | 0.50 | 0.74 | 0.65 | 90.0% | 44/1/5 | 12.17 |
| `surfactant_mixed_micelles_p2surf` | `open_real_lab` | 80 (80) | log10(ККМ, мкмоль/л) | 0.790 | 0.446 | **+0.344** | 0.37 | 0.57 | 0.44 | 98.8% | 66/12/2 | 13.17 |
| `surfactant_mixed_micelles_p2surf` | `open_real_lab` | 104 (104) | log10(ККМ, мкмоль/л) | 0.775 | 0.427 | **+0.349** | 0.37 | 0.58 | 0.46 | 91.3% | 95/6/3 | 12.50 |
| `npk_fertilizer_casebase_zenodo` | `open_real_lab` | 50 (50) | Индекс дефицита азота (Cond_N) | 0.560 | 0.365 | **+0.195** | 0.45 | 0.55 | 0.55 | 94.0% | 39/0/11 | 33.45 |
| `npk_fertilizer_casebase_zenodo` | `open_real_lab` | 50 (50) | Индекс дефицита фосфора (Cond_P) | 0.450 | 0.376 | **+0.074** | 0.49 | 0.53 | 0.60 | 90.0% | 39/0/11 | 33.45 |
| `npk_fertilizer_casebase_zenodo` | `open_real_lab` | 50 (50) | Индекс дефицита калия (Cond_K) | 0.623 | 0.560 | **+0.064** | 0.49 | 0.54 | 0.58 | 92.0% | 39/0/11 | 33.45 |
| `npk_fertilizer_casebase_zenodo` | `open_real_lab` | 80 (80) | Индекс дефицита азота (Cond_N) | 0.583 | 0.488 | **+0.095** | 0.48 | 0.54 | 0.59 | 93.8% | 65/8/7 | 38.03 |
| `npk_fertilizer_casebase_zenodo` | `open_real_lab` | 80 (80) | Индекс дефицита фосфора (Cond_P) | 0.734 | 0.658 | **+0.076** | 0.40 | 0.45 | 0.49 | 91.2% | 65/8/7 | 38.03 |
| `npk_fertilizer_casebase_zenodo` | `open_real_lab` | 80 (80) | Индекс дефицита калия (Cond_K) | 0.766 | 0.711 | **+0.056** | 0.40 | 0.46 | 0.48 | 93.8% | 65/8/7 | 38.03 |
| `npk_fertilizer_casebase_zenodo` | `open_real_lab` | 120 (120) | Индекс дефицита азота (Cond_N) | 0.639 | 0.533 | **+0.106** | 0.39 | 0.46 | 0.49 | 94.2% | 104/8/8 | 43.85 |
| `npk_fertilizer_casebase_zenodo` | `open_real_lab` | 120 (120) | Индекс дефицита фосфора (Cond_P) | 0.701 | 0.614 | **+0.087** | 0.40 | 0.47 | 0.49 | 95.8% | 104/8/8 | 43.85 |
| `npk_fertilizer_casebase_zenodo` | `open_real_lab` | 120 (120) | Индекс дефицита калия (Cond_K) | 0.754 | 0.610 | **+0.145** | 0.38 | 0.50 | 0.45 | 95.8% | 104/8/8 | 43.85 |
| `pp_compound_synthetic` | `synthetic_demo` | 43 (43) | Удар Шарпи, кДж/м2 | 0.849 | 0.848 | **+0.001** | 0.90 | 0.96 | 1.55 | 95.3% | 31/5/7 | 30.93 |
| `pp_compound_synthetic` | `synthetic_demo` | 43 (42) | ПТР, г/10мин | 0.904 | 0.910 | **-0.007** | 0.59 | 0.58 | 0.73 | 95.2% | 31/5/7 | 30.93 |
| `pp_compound_synthetic` | `synthetic_demo` | 43 (42) | Модуль изгиба, МПа | 0.983 | 0.979 | **+0.003** | 44.93 | 47.93 | 61.06 | 92.9% | 31/5/7 | 30.93 |

### 2.2. Хронологический сплит (`time_split`, 80/20 hold-out, `α=0.10`)

| Датасет | Provenance | N (eval) | Целевое свойство | R² (Ens) | Ridge R² | Δ R² | MAE (Ens) | Ridge MAE | RMSE | PICP 90% | OOD (In/Bdr/High) | Время, с |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| `wbm_drilling_fluids_zenodo` | `open_real_lab` | 50 (10) | Пластическая вязкость PV, сП | 0.922 | 0.913 | **+0.009** | 1.88 | 1.94 | 2.25 | 100.0% | 8/2/0 | 8.35 |
| `wbm_drilling_fluids_zenodo` | `open_real_lab` | 50 (10) | ДНС (Yield Point), фунт/100 фут² | 0.941 | 0.947 | **-0.006** | 2.31 | 2.15 | 2.71 | 100.0% | 8/2/0 | 8.35 |
| `wbm_drilling_fluids_zenodo` | `open_real_lab` | 50 (10) | Фильтрация API, мл/30 мин | 0.468 | 0.472 | **-0.005** | 2.05 | 1.90 | 2.57 | 100.0% | 8/2/0 | 8.35 |
| `wbm_drilling_fluids_zenodo` | `open_real_lab` | 80 (16) | Пластическая вязкость PV, сП | 0.966 | 0.962 | **+0.004** | 0.94 | 0.99 | 1.17 | 100.0% | 13/3/0 | 8.70 |
| `wbm_drilling_fluids_zenodo` | `open_real_lab` | 80 (16) | ДНС (Yield Point), фунт/100 фут² | 0.957 | 0.954 | **+0.003** | 1.73 | 1.88 | 2.08 | 100.0% | 13/3/0 | 8.70 |
| `wbm_drilling_fluids_zenodo` | `open_real_lab` | 80 (16) | Фильтрация API, мл/30 мин | 0.457 | 0.491 | **-0.034** | 1.77 | 1.65 | 2.48 | 100.0% | 13/3/0 | 8.70 |
| `wbm_drilling_fluids_zenodo` | `open_real_lab` | 120 (24) | Пластическая вязкость PV, сП | 0.968 | 0.954 | **+0.014** | 0.82 | 1.00 | 1.04 | 100.0% | 22/2/0 | 12.69 |
| `wbm_drilling_fluids_zenodo` | `open_real_lab` | 120 (24) | ДНС (Yield Point), фунт/100 фут² | 0.949 | 0.939 | **+0.010** | 1.82 | 1.94 | 2.16 | 100.0% | 22/2/0 | 12.69 |
| `wbm_drilling_fluids_zenodo` | `open_real_lab` | 120 (24) | Фильтрация API, мл/30 мин | 0.702 | 0.633 | **+0.068** | 1.52 | 1.72 | 2.11 | 91.7% | 22/2/0 | 12.69 |
| `asphalt_binder_fatigue_zenodo` | `open_real_lab` | 50 (10) | Динамический модуль |E*| (4PB), МПа | 0.900 | 0.868 | **+0.032** | 287.18 | 390.14 | 438.19 | 100.0% | 9/0/1 | 7.55 |
| `asphalt_binder_fatigue_zenodo` | `open_real_lab` | 50 (10) | Усталостная долговечность log10(Nf) | 0.227 | 0.084 | **+0.144** | 0.25 | 0.27 | 0.36 | 90.0% | 9/0/1 | 7.55 |
| `asphalt_binder_fatigue_zenodo` | `open_real_lab` | 50 (10) | Индекс трещиностойкости CT_index | 0.865 | 0.910 | **-0.046** | 33.72 | 31.36 | 42.92 | 100.0% | 9/0/1 | 7.55 |
| `asphalt_binder_fatigue_zenodo` | `open_real_lab` | 80 (16) | Динамический модуль |E*| (4PB), МПа | 0.966 | 0.939 | **+0.027** | 208.14 | 281.00 | 272.20 | 100.0% | 13/3/0 | 7.61 |
| `asphalt_binder_fatigue_zenodo` | `open_real_lab` | 80 (16) | Усталостная долговечность log10(Nf) | 0.308 | 0.376 | **-0.068** | 0.35 | 0.33 | 0.45 | 87.5% | 13/3/0 | 7.61 |
| `asphalt_binder_fatigue_zenodo` | `open_real_lab` | 80 (16) | Индекс трещиностойкости CT_index | 0.506 | 0.575 | **-0.069** | 44.58 | 45.38 | 73.87 | 87.5% | 13/3/0 | 7.61 |
| `asphalt_binder_fatigue_zenodo` | `open_real_lab` | 120 (24) | Динамический модуль |E*| (4PB), МПа | 0.959 | 0.898 | **+0.061** | 182.48 | 276.26 | 220.20 | 100.0% | 21/3/0 | 9.36 |
| `asphalt_binder_fatigue_zenodo` | `open_real_lab` | 120 (24) | Усталостная долговечность log10(Nf) | 0.058 | -0.006 | **+0.064** | 0.32 | 0.34 | 0.40 | 87.5% | 21/3/0 | 9.36 |
| `asphalt_binder_fatigue_zenodo` | `open_real_lab` | 120 (24) | Индекс трещиностойкости CT_index | 0.974 | 0.734 | **+0.240** | 12.07 | 39.80 | 16.92 | 100.0% | 21/3/0 | 9.36 |
| `oxide_glass_uci` | `open_real_lab` | 50 (10) | Показатель преломления RI | 0.489 | 0.544 | **-0.055** | 0.00 | 0.00 | 0.00 | 100.0% | 10/0/0 | 2.36 |
| `oxide_glass_uci` | `open_real_lab` | 80 (16) | Показатель преломления RI | 0.480 | 0.487 | **-0.006** | 0.00 | 0.00 | 0.00 | 87.5% | 15/1/0 | 2.57 |
| `oxide_glass_uci` | `open_real_lab` | 120 (24) | Показатель преломления RI | 0.656 | 0.655 | **+0.001** | 0.00 | 0.00 | 0.00 | 91.7% | 21/1/2 | 3.45 |
| `concrete_compressive_uci` | `open_real_lab` | 50 (10) | Прочность при сжатии, МПа | 0.198 | -0.673 | **+0.872** | 7.31 | 11.09 | 9.11 | 100.0% | 8/2/0 | 2.78 |
| `concrete_compressive_uci` | `open_real_lab` | 80 (16) | Прочность при сжатии, МПа | 0.402 | 0.486 | **-0.084** | 9.42 | 7.47 | 10.62 | 87.5% | 10/5/1 | 2.57 |
| `concrete_compressive_uci` | `open_real_lab` | 120 (24) | Прочность при сжатии, МПа | 0.438 | 0.621 | **-0.183** | 8.61 | 6.50 | 10.01 | 62.5% | 16/3/5 | 3.50 |
| `concrete_slump_uci` | `open_real_lab` | 50 (10) | Прочность при сжатии (28 сут), МПа | 0.484 | 0.462 | **+0.021** | 3.63 | 3.73 | 4.27 | 80.0% | 4/2/4 | 8.54 |
| `concrete_slump_uci` | `open_real_lab` | 50 (10) | Осадка конуса (Slump), см | 0.445 | 0.651 | **-0.206** | 6.75 | 5.79 | 8.06 | 100.0% | 4/2/4 | 8.54 |
| `concrete_slump_uci` | `open_real_lab` | 50 (10) | Расплыв конуса (Flow), см | 0.589 | 0.781 | **-0.193** | 13.69 | 9.52 | 15.29 | 100.0% | 4/2/4 | 8.54 |
| `concrete_slump_uci` | `open_real_lab` | 80 (16) | Прочность при сжатии (28 сут), МПа | 0.849 | 0.758 | **+0.092** | 2.22 | 2.88 | 2.69 | 87.5% | 6/1/9 | 7.66 |
| `concrete_slump_uci` | `open_real_lab` | 80 (16) | Осадка конуса (Slump), см | 0.262 | 0.361 | **-0.100** | 8.19 | 7.41 | 9.51 | 93.8% | 6/1/9 | 7.66 |
| `concrete_slump_uci` | `open_real_lab` | 80 (16) | Расплыв конуса (Flow), см | 0.606 | 0.683 | **-0.077** | 12.80 | 11.55 | 14.36 | 100.0% | 6/1/9 | 7.66 |
| `concrete_slump_uci` | `open_real_lab` | 103 (21) | Прочность при сжатии (28 сут), МПа | 0.832 | 0.773 | **+0.059** | 2.19 | 2.56 | 2.70 | 90.5% | 9/3/9 | 9.53 |
| `concrete_slump_uci` | `open_real_lab` | 103 (21) | Осадка конуса (Slump), см | 0.369 | 0.470 | **-0.101** | 7.71 | 6.66 | 8.72 | 100.0% | 9/3/9 | 9.53 |
| `concrete_slump_uci` | `open_real_lab` | 103 (21) | Расплыв конуса (Flow), см | 0.651 | 0.722 | **-0.071** | 12.11 | 10.51 | 13.41 | 100.0% | 9/3/9 | 9.53 |
| `scm_microsilica_concrete_zenodo` | `open_real_lab` | 50 (10) | Прочность при сжатии (цилиндр), МПа | 0.781 | 0.717 | **+0.064** | 9.13 | 10.16 | 11.86 | 90.0% | 8/0/2 | 2.59 |
| `scm_microsilica_concrete_zenodo` | `open_real_lab` | 80 (16) | Прочность при сжатии (цилиндр), МПа | 0.656 | 0.606 | **+0.050** | 11.47 | 12.57 | 15.66 | 87.5% | 12/2/2 | 3.08 |
| `scm_microsilica_concrete_zenodo` | `open_real_lab` | 120 (24) | Прочность при сжатии (цилиндр), МПа | 0.705 | 0.512 | **+0.193** | 8.46 | 11.98 | 11.52 | 91.7% | 23/0/1 | 3.20 |
| `boxcrete_sustainable_meta` | `open_real_lab` | 50 (10) | Прочность при сжатии, МПа | -0.207 | -0.010 | **-0.196** | 7.33 | 6.33 | 9.03 | 100.0% | 10/0/0 | 4.79 |
| `boxcrete_sustainable_meta` | `open_real_lab` | 50 (10) | Углеродный след GWP, кг CO2/м³ | 0.998 | 0.999 | **-0.002** | 4.74 | 2.74 | 5.57 | 100.0% | 10/0/0 | 4.79 |
| `boxcrete_sustainable_meta` | `open_real_lab` | 80 (16) | Прочность при сжатии, МПа | 0.436 | 0.262 | **+0.174** | 7.06 | 8.88 | 9.15 | 87.5% | 14/2/0 | 4.97 |
| `boxcrete_sustainable_meta` | `open_real_lab` | 80 (16) | Углеродный след GWP, кг CO2/м³ | 1.000 | 0.999 | **+0.001** | 1.34 | 3.13 | 1.70 | 100.0% | 14/2/0 | 4.97 |
| `boxcrete_sustainable_meta` | `open_real_lab` | 120 (24) | Прочность при сжатии, МПа | 0.749 | 0.506 | **+0.243** | 5.64 | 8.32 | 6.93 | 95.8% | 24/0/0 | 6.40 |
| `boxcrete_sustainable_meta` | `open_real_lab` | 120 (24) | Углеродный след GWP, кг CO2/м³ | 0.999 | 0.996 | **+0.003** | 2.91 | 5.42 | 3.66 | 95.8% | 24/0/0 | 6.40 |
| `liquisolid_tablets_zenodo` | `open_real_lab` | 50 (10) | Твёрдость таблетки, Н | 0.874 | 0.867 | **+0.007** | 4.38 | 4.95 | 5.62 | 90.0% | 8/0/2 | 6.68 |
| `liquisolid_tablets_zenodo` | `open_real_lab` | 50 (10) | Прочность на разрыв, МПа | 0.324 | 0.302 | **+0.022** | 0.09 | 0.10 | 0.15 | 90.0% | 8/0/2 | 6.68 |
| `liquisolid_tablets_zenodo` | `open_real_lab` | 50 (5) | Время распадаемости, мин | 0.998 | 0.993 | **+0.005** | 0.03 | 0.07 | 0.04 | 100.0% | 8/0/2 | 6.68 |
| `liquisolid_tablets_zenodo` | `open_real_lab` | 80 (16) | Твёрдость таблетки, Н | 0.903 | 0.929 | **-0.027** | 5.51 | 4.87 | 6.68 | 87.5% | 13/4/0 | 7.32 |
| `liquisolid_tablets_zenodo` | `open_real_lab` | 80 (16) | Прочность на разрыв, МПа | 0.668 | 0.740 | **-0.072** | 0.10 | 0.09 | 0.14 | 87.5% | 13/4/0 | 7.32 |
| `liquisolid_tablets_zenodo` | `open_real_lab` | 80 (10) | Время распадаемости, мин | 0.948 | 0.965 | **-0.017** | 0.11 | 0.12 | 0.18 | 90.0% | 13/4/0 | 7.32 |
| `mab_excipients_viscosity_zenodo` | `open_real_lab` | 50 (10) | Динамическая вязкость, мПа·с | 0.561 | 0.583 | **-0.022** | 3.09 | 2.96 | 3.98 | 100.0% | 10/0/0 | 4.55 |
| `mab_excipients_viscosity_zenodo` | `open_real_lab` | 50 (8) | Мономерность (40 °C, 4 нед), % | 0.934 | 0.214 | **+0.720** | 0.42 | 1.72 | 0.53 | 100.0% | 10/0/0 | 4.55 |
| `oleogel_emulsions_zenodo` | `open_real_lab` | 50 (10) | Модуль упругости G' LVE, Па | -0.564 | -0.902 | **+0.337** | 14735.99 | 16490.51 | 23213.63 | 80.0% | 9/0/1 | 4.27 |
| `oleogel_emulsions_zenodo` | `open_real_lab` | 50 (10) | Модуль потерь G'' LVE, Па | -1.108 | -1.350 | **+0.242** | 5613.97 | 7288.97 | 8410.63 | 70.0% | 9/0/1 | 4.27 |
| `oleogel_emulsions_zenodo` | `open_real_lab` | 79 (16) | Модуль упругости G' LVE, Па | 0.854 | 0.350 | **+0.503** | 7447.89 | 19590.52 | 11616.16 | 93.8% | 15/0/1 | 4.17 |
| `oleogel_emulsions_zenodo` | `open_real_lab` | 79 (16) | Модуль потерь G'' LVE, Па | 0.826 | 0.298 | **+0.528** | 3335.97 | 9795.43 | 5701.09 | 81.2% | 15/0/1 | 4.17 |
| `surfactant_mixed_micelles_p2surf` | `open_real_lab` | 50 (10) | log10(ККМ, мкмоль/л) | 0.796 | 0.392 | **+0.404** | 0.46 | 0.80 | 0.55 | 90.0% | 9/1/0 | 2.25 |
| `surfactant_mixed_micelles_p2surf` | `open_real_lab` | 80 (16) | log10(ККМ, мкмоль/л) | 0.730 | 0.405 | **+0.325** | 0.44 | 0.64 | 0.53 | 87.5% | 12/4/0 | 2.74 |
| `surfactant_mixed_micelles_p2surf` | `open_real_lab` | 104 (21) | log10(ККМ, мкмоль/л) | 0.778 | 0.240 | **+0.538** | 0.37 | 0.69 | 0.45 | 95.2% | 16/4/1 | 2.30 |
| `npk_fertilizer_casebase_zenodo` | `open_real_lab` | 50 (10) | Индекс дефицита азота (Cond_N) | 0.505 | 0.310 | **+0.195** | 0.60 | 0.73 | 0.69 | 100.0% | 5/3/2 | 6.22 |
| `npk_fertilizer_casebase_zenodo` | `open_real_lab` | 50 (10) | Индекс дефицита фосфора (Cond_P) | 0.545 | 0.483 | **+0.062** | 0.65 | 0.72 | 0.70 | 90.0% | 5/3/2 | 6.22 |
| `npk_fertilizer_casebase_zenodo` | `open_real_lab` | 50 (10) | Индекс дефицита калия (Cond_K) | 0.725 | 0.637 | **+0.088** | 0.44 | 0.54 | 0.53 | 100.0% | 5/3/2 | 6.22 |
| `npk_fertilizer_casebase_zenodo` | `open_real_lab` | 80 (16) | Индекс дефицита азота (Cond_N) | 0.563 | 0.367 | **+0.195** | 0.41 | 0.52 | 0.52 | 100.0% | 16/0/0 | 9.06 |
| `npk_fertilizer_casebase_zenodo` | `open_real_lab` | 80 (16) | Индекс дефицита фосфора (Cond_P) | 0.588 | 0.497 | **+0.091** | 0.50 | 0.58 | 0.60 | 81.2% | 16/0/0 | 9.06 |
| `npk_fertilizer_casebase_zenodo` | `open_real_lab` | 80 (16) | Индекс дефицита калия (Cond_K) | 0.617 | 0.674 | **-0.057** | 0.42 | 0.40 | 0.56 | 87.5% | 16/0/0 | 9.06 |
| `npk_fertilizer_casebase_zenodo` | `open_real_lab` | 120 (24) | Индекс дефицита азота (Cond_N) | 0.538 | 0.380 | **+0.158** | 0.40 | 0.45 | 0.49 | 91.7% | 22/1/1 | 8.07 |
| `npk_fertilizer_casebase_zenodo` | `open_real_lab` | 120 (24) | Индекс дефицита фосфора (Cond_P) | 0.737 | 0.629 | **+0.109** | 0.39 | 0.48 | 0.48 | 95.8% | 22/1/1 | 8.07 |
| `npk_fertilizer_casebase_zenodo` | `open_real_lab` | 120 (24) | Индекс дефицита калия (Cond_K) | 0.774 | 0.682 | **+0.092** | 0.33 | 0.43 | 0.43 | 91.7% | 22/1/1 | 8.07 |
| `pp_compound_synthetic` | `synthetic_demo` | 43 (9) | Удар Шарпи, кДж/м2 | 0.922 | 0.888 | **+0.034** | 0.74 | 0.96 | 1.03 | 100.0% | 7/0/2 | 6.23 |
| `pp_compound_synthetic` | `synthetic_demo` | 43 (8) | ПТР, г/10мин | 0.864 | 0.873 | **-0.009** | 0.63 | 0.61 | 0.68 | 100.0% | 7/0/2 | 6.23 |
| `pp_compound_synthetic` | `synthetic_demo` | 43 (8) | Модуль изгиба, МПа | 0.978 | 0.968 | **+0.010** | 48.73 | 58.83 | 62.80 | 87.5% | 7/0/2 | 6.23 |

---

## 3. Многокритериальная Парето-оптимизация и экономия себестоимости

Запуск `ComputeBackend.run_optimize(n_candidates=8, alpha=0.10)` на демо-срезе каждого датасета относительно медианной исторической себестоимости выборки.

| Датасет | Provenance | N train | Медианная база, ₽/т | Лучший кандидат (₽/т) | Экономия, ₽/т (%) | ГОСТ PASS / 8 | max \|Σxᵢ−100%\| | Запр. пары | OOD (In/Bdr/High) | Время, с |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| `wbm_drilling_fluids_zenodo` | `open_real_lab` | 80 | 17 709 | `BM-WBM_-001`: 8 379 | 9 330 (+52.7%) | 8/8 | 0.00000% | 0 | 6/2/0 | 16.72 |
| `asphalt_binder_fatigue_zenodo` | `open_real_lab` | 80 | 4 426 | `BM-ASPH-006`: 4 012 | 414 (+9.4%) | 8/8 | 0.00000% | 0 | 5/3/0 | 15.78 |
| `oxide_glass_uci` | `open_real_lab` | 100 | 12 898 | `BM-OXID-003`: 11 243 | 1 655 (+12.8%) | 8/8 | 0.00000% | 0 | 2/6/0 | 7.62 |
| `concrete_compressive_uci` | `open_real_lab` | 80 | 3 225 | `BM-CONC-001`: 2 790 | 435 (+13.5%) | 8/8 | 0.00000% | 0 | 1/7/0 | 7.07 |
| `concrete_slump_uci` | `open_real_lab` | 103 | 3 277 | `BM-CONC-004`: 2 539 | 737 (+22.5%) | 8/8 | 0.00000% | 0 | 3/5/0 | 15.91 |
| `scm_microsilica_concrete_zenodo` | `open_real_lab` | 80 | 3 995 | `BM-SCM_-001`: 3 582 | 414 (+10.4%) | 8/8 | 0.00000% | 0 | 3/5/0 | 5.35 |
| `boxcrete_sustainable_meta` | `open_real_lab` | 80 | 2 544 | `BM-BOXC-001`: 2 182 | 363 (+14.2%) | 8/8 | 0.00000% | 0 | 6/2/0 | 10.16 |
| `liquisolid_tablets_zenodo` | `open_real_lab` | 80 | 1 626 147 | `BM-LIQU-001`: 1 555 076 | 71 071 (+4.4%) | 8/8 | 0.00000% | 0 | 8/0/0 | 12.78 |
| `mab_excipients_viscosity_zenodo` | `open_real_lab` | 58 | 30 276 319 | `BM-MAB_-001`: 26 401 086 (risk) | 3 875 233 (+12.8%) | 0/8 | 0.00000% | 0 | 3/5/0 | 9.65 |
| `oleogel_emulsions_zenodo` | `open_real_lab` | 79 | 137 040 | `BM-OLEO-001`: 99 856 | 37 184 (+27.1%) | 7/8 | 0.00000% | 0 | 2/6/0 | 8.28 |
| `surfactant_mixed_micelles_p2surf` | `open_real_lab` | 104 | 595 909 | `BM-SURF-001`: 315 930 | 279 979 (+47.0%) | 8/8 | 0.00000% | 0 | 8/0/0 | 5.21 |
| `npk_fertilizer_casebase_zenodo` | `open_real_lab` | 80 | 28 668 | `BM-NPK_-001`: 36 526 | -7 859 (-27.4%) | 8/8 | 0.00000% | 0 | 7/1/0 | 13.38 |
| `pp_compound_synthetic` | `synthetic_demo` | 43 | 150 194 | `BM-PP_C-001`: 147 176 | 3 019 (+2.0%) | 7/8 | 0.00000% | 0 | 5/2/1 | 11.18 |

---

## 4. Честные инженерные выводы по результатам прогона

1. **Ансамбль против линейного бейзлайна Ridge на реальных открытых данных:** в режиме 5-fold CV ансамбль `FormulationEnsembleRegressor` превзошёл `Ridge` по R² в **59 из 66** замеров на открытых лабораторных датасетах (в `time_split`: **43 из 66**).
   - Наибольший прирост точности над линейной моделью зафиксирован на `mab_excipients_viscosity_zenodo` (`Мономерность (40 °C, 4 нед), %`, N=50, `kfold`): **R² = 0.579** против Ridge **-0.076** (**Δ R² = +0.656**).
   - Наименьший/отрицательный перевес над Ridge на 5-fold CV наблюдался на `asphalt_binder_fatigue_zenodo` (`Усталостная долговечность log10(Nf)`, N=80): R² = 0.106 vs Ridge 0.165 (Δ R² = -0.059).
2. **Калибровка конформных интервалов MAPIE v1 (цель 90% при α = 0.10):** среднее наблюдаемое покрытие на открытых данных составило **92.8%** в `kfold` и **93.2%** в `time_split`.
   - На хронологическом hold-out зафиксированы кейсы просадки покрытия ниже 75%: `concrete_compressive_uci`/Прочность при сжатии, МПа N=120 (PICP 62.5%), `oleogel_emulsions_zenodo`/Модуль потерь G'' LVE, Па N=50 (PICP 70.0%).
3. **Физические инварианты и Парето-оптимизация:** на всех 13 датасетах соблюдены жёсткий симплекс-баланс (`max |Σxᵢ − 100%| <= 0.001%`) и **0 нарушений запретных пар**. Строгий конформный критерий `ГОСТ PASS` выполнен у **94 из 104** кандидатов.
4. **Наблюдаемые ограничения на реальном шуме:** в отдельных срезах зафиксирован отрицательный R² (`boxcrete_sustainable_meta` time_split N=50 `Прочность при сжатии, МПа` (R²=-0.207), `oleogel_emulsions_zenodo` time_split N=50 `Модуль упругости G' LVE, Па` (R²=-0.564), `oleogel_emulsions_zenodo` time_split N=50 `Модуль потерь G'' LVE, Па` (R²=-1.108)). Для GPU-ускорения используйте `--backend colab_api` (`TabPFN v2 + BoTorch qNEHVI`).

---

## 5. Ядро 2 (Molecular Design Engine): сравнение «ДО / ПОСЛЕ» (Пакет Б)

Честный замер в одном окружении (`local_cpu`, Windows 11, Python 3.11.8, RDKit, CatBoost + MAPIE v1) на фиксированном наборе из **20 реальных промышленных молекул** (ПАВ, ингибиторы коррозии, фармсубстанции, агрохимия, мономеры/эпоксиды, пластификаторы, эфиры фосфорной кислоты, пищевые и косметические добавки) и открытом датасете растворимости **MoleculeNet ESOL** (`data/benchmarks/esol_solubility/delaney-processed.csv`, 1 128 записей, 1 117 уникальных `InChIKey`).

### 5.1. Сводные метрики «ДО / ПОСЛЕ»

| Метрика | ДО (`d288545`) | ПОСЛЕ (Пакет Б) | Изменение |
| --- | ---: | ---: | ---: |
| Именных SMARTS-шаблонов ретросинтеза | 14 | **48** | +34 (+242.9%) |
| Локальный сток реагентов (`building_blocks_stock.csv`) | 177 | **722** | +545 (+307.9%) |
| Решённых маршрутов (`is_solved=True`) из 20 молекул | 10 / 20 (50.0%) | **20 / 20 (100.0%)** | **+10 (+50.0 п.п.)** |
| Доля именных SMARTS-шагов (без `BRICS`-fallback) | 25 / 32 (78.1%) | **29 / 29 (100.0%)** | **+21.9 п.п. (0 BRICS)** |
| Медианное / макс. время ретросинтеза (на молекулу) | 5.87 / 30.73 мс | **6.95 / 268.46 мс** | +1.08 мс медиана |
| ESOL 5-fold GroupKFold (`InChIKey`): `R²` | 0.9067 | **0.9067** | 0.0000 (без деградации) |
| ESOL 5-fold GroupKFold (`InChIKey`): `MAE` / `RMSE` | 0.4786 / 0.6402 | **0.4786 / 0.6402** | 0.0000 |
| ESOL 5-fold GroupKFold (`InChIKey`): `PICP` (MAPIE 90%) | 91.49% | **91.49%** | 0.00 п.п. |
| ESOL Tanimoto OOD (ECFP4 2048 бит) | отсутствовал | **включён (`IN_DOMAIN` / `BORDERLINE` / `OUT_OF_DOMAIN`)** | пороги 0.45 / 0.25 |
| ESOL холодный старт (обучение с нуля, CPU) | 6.725 с | 7.099 с | +0.374 с (сохранение FP + дампа) |
| ESOL тёплый старт (свежий процесс, дисковый кэш) | — (переобучение 6.73 с) | **0.050 с** | **~142× быстрее** (`< 1.5 с`) |

### 5.2. Детализация ретросинтеза по 20 промышленным молекулам

| Молекула | Категория | ДО (`is_solved`, шаги, BRICS) | ПОСЛЕ (`is_solved`, шаги, BRICS) | Основные SMARTS-реакции (ПОСЛЕ) |
| --- | --- | --- | --- | --- |
| Sodium dodecyl sulfate (SDS) | ПАВ | SOLVED (2, BRICS=0) | **SOLVED (2, BRICS=0)** | Salt neutralization + Sulfate ester hydrolysis |
| Sodium laureth-2 sulfate (SLES-2) | ПАВ | SOLVED (3, BRICS=0) | **SOLVED (3, BRICS=0)** | Salt neutralization + Sulfate ester + Williamson ether |
| Cocamidopropyl betaine (C12 CAPB) | ПАВ | UNSOLVED (BRICS=1) | **SOLVED (2, BRICS=0)** | Carboxymethyl betaine + Amide (acid + amine) |
| Benzalkonium chloride (C12 BAC) | ПАВ | UNSOLVED (BRICS=1) | **SOLVED (2, BRICS=0)** | Salt neutralization + Quaternary ammonium N-benzylation |
| Lauramide MEA | Нефтехимия | SOLVED (1, BRICS=0) | **SOLVED (1, BRICS=0)** | Amide bond disconnection (acid + amine) |
| 2-Phenylbenzimidazole | Ингибитор коррозии | UNSOLVED (BRICS=1) | **SOLVED (1, BRICS=0)** | Benzimidazole synthesis (o-phenylenediamine + acid) |
| N,N'-Diphenylurea (Carbanilide) | Спецхимия | UNSOLVED (BRICS=0) | **SOLVED (1, BRICS=0)** | Urea disconnection (isocyanate + amine) |
| Paracetamol (Acetaminophen) | Фарма | SOLVED (1, BRICS=0) | **SOLVED (1, BRICS=0)** | Amide bond disconnection (acid + amine) |
| Benzocaine | Фарма | SOLVED (2, BRICS=1) | **SOLVED (1, BRICS=0)** | Nitro group reduction (FGI) |
| Lidocaine | Фарма | UNSOLVED (BRICS=0) | **SOLVED (1, BRICS=0)** | Amine N-alkylation disconnection |
| Ibuprofen | Фарма | SOLVED (1, BRICS=0) | **SOLVED (1, BRICS=0)** | Alpha-aryl propionic acid disconnection |
| 2,4-D | Агрохимия | UNSOLVED (BRICS=0) | **SOLVED (1, BRICS=0)** | Aryl-alkyl ether cleavage (Williamson, halide) |
| Propanil | Агрохимия | UNSOLVED (BRICS=0) | **SOLVED (1, BRICS=0)** | Amide bond disconnection (acid + amine) |
| Diuron | Агрохимия | UNSOLVED (BRICS=0) | **SOLVED (1, BRICS=0)** | Urea disconnection (isocyanate + amine) |
| BADGE (DGEBA epoxy) | Мономер / эпоксид | SOLVED (4, BRICS=2) | **SOLVED (2, BRICS=0)** | 2× Aryl-alkyl ether cleavage (Williamson, halide) |
| Bis(2-ethylhexyl) adipate (DOA) | Пластификатор | SOLVED (2, BRICS=0) | **SOLVED (2, BRICS=0)** | 2× Transesterification (methyl ester + alcohol) |
| Tributyl phosphate (TBP) | Эфир фосфорной к-ты | UNSOLVED (0 шагов) | **SOLVED (3, BRICS=0)** | 3× Phosphate ester hydrolysis |
| Propyl gallate (E310) | Пищевая добавка | UNSOLVED (BRICS=1) | **SOLVED (1, BRICS=0)** | Carboxylic ester hydrolysis |
| Methylparaben (E218) | Пищевая добавка | SOLVED (1, BRICS=0) | **SOLVED (1, BRICS=0)** | Carboxylic ester hydrolysis |
| Isopropyl myristate (IPM) | Косметический эфир | SOLVED (1, BRICS=0) | **SOLVED (1, BRICS=0)** | Carboxylic ester hydrolysis |

### 5.3. Калибровка домена применимости ESOL (Tanimoto ECFP4, 2048 бит)

| Контрольная молекула | Класс химии | `max_tanimoto_esol` | `esol_ood_status` |
| --- | --- | ---: | --- |
| Paracetamol / Phenol / Caffeine / Naphthalene | Органика ESOL | 1.0000 | `IN_DOMAIN` (`>= 0.45`) |
| Benzoic acid / Salicylic acid / Ibuprofen | Ароматические кислоты | 0.6471 / 0.6087 / 0.5000 | `IN_DOMAIN` (`>= 0.45`) |
| Aspirin (ацетилсалициловая кислота) | Сложный эфир фенола | 0.4000 | `BORDERLINE` (`0.25–0.45`) |
| PFOS / PDMS-олигомер / Перфтордекалин | Перфторированные и силоксаны | 0.1628 / 0.1875 / 0.0909 | `OUT_OF_DOMAIN` (`< 0.25`) |

---

## 6. Крупномасштабные и «грязные» промышленные кейсы (Пакет Г → Пакет Д: честный 3-уровневый `GroupKFold`)

Стресс-тест масштабирования (`scripts/run_heavy_scale_benchmarks.py`, `local_cpu`, Windows 11, Python 3.11.8) на **4 открытых промышленных датасетах** (`CC BY 4.0`, от 620 до 5 035 реальных строк) с автоматическим 3-уровневым `GroupKFold` по уникальной рецептуре (`retrotest.py` → `MapieConformalPredictor` → `FormulationEnsembleRegressor` + групповой `RidgeCV`) при наличии повторов составов (`n_unique < n_samples`).

Для ускорения крупных массивов (`N >= 800`) без изменения поведения на малых выборках (`N < 800`) включены адаптивная многопоточность базовых моделей (`thread_count <= 4`), 3-фолдовый внутренний CV+ (`n_train >= 1200`, строго корректный по конечной выборке при `n_cal >> 1/α`) и блочный расчёт квантилей CV+ для ограничения пикового RSS.

### 6.1. Честные метрики точности (`GroupKFold` по уникальным рецептурам), Парето-оптимизации, времени и памяти RSS

| Датасет (исходник, лицензия) | Строк / Уник. рецептур / Призн. | Схема сплита | Целевое свойство | `R²` ансамбль | `R²` Ridge | `Δ R²` | `MAE` | `PICP 90%` | Экономия Парето (₽/т, %) | Наруш. огр. / `max \|Σ−100\|` | Время (ретро + опт), с | Пик RSS, МБ |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- | ---: | ---: |
| `liion_electrolytes_zenodo` (CSV `;`, CC BY 4.0) | 5 035 / **109** / 5 | `group_kfold` | Ионная проводимость (EIS), мСм/см | **0.9223** | 0.7836 | **+0.1387** | 0.6091 | **91.5%** | 194 705 (+26.9%, 8/8 PASS) | 0 / 0.0000% | 38.21 (30.39 + 7.82) | 340.8 |
| `steel_mechanical_mendeley` (XLSX, CC BY 4.0) | 3 234 / **346** / 21 | `group_kfold` | Предел прочности (UTS), МПа | **0.6891** | -0.3328 | **+1.0219** | 115.033 | **93.6%** | 9 968 (+8.7%, 8/8 PASS) | 0 / 0.0000% | 112.83 (92.28 + 20.55) | 354.7 |
| `steel_mechanical_mendeley` (XLSX, CC BY 4.0) | 3 234 / **346** / 21 | `group_kfold` | Предел текучести (YS), МПа | **0.7149** | -0.3292 | **+1.0441** | 121.059 | **93.7%** | *(общий многокрит. фронт)* | 0 / 0.0000% | *(входит в 112.83 с)* | 354.7 |
| `steel_mechanical_mendeley` (XLSX, CC BY 4.0) | 3 234 / **346** / 21 | `group_kfold` | Относительное удлинение, % | **0.5137** | -0.6748 | **+1.1885** | 2.911 | **92.6%** | *(общий многокрит. фронт)* | 0 / 0.0000% | *(входит в 112.83 с)* | 354.7 |
| `geopolymer_concrete_zenodo` (XLSX + 2 Ratio, CC BY 4.0) | 642 / **278** / 11 | `group_kfold` | Прочность при сжатии 7 сут, МПа | **0.5914** | 0.1472 | **+0.4442** | 6.558 | **93.4%** | 691 (+14.2%, 2 Ratio Constr.) | 0 / 0.0000% | 113.52 (92.73 + 20.79) | 354.7 |
| `geopolymer_concrete_zenodo` (XLSX, CC BY 4.0) | 642 / **278** / 11 | `group_kfold` | Прочность при сжатии 28 сут, МПа | **0.3911** | 0.0622 | **+0.3289** | 5.610 | **91.2%** | *(общий многокрит. фронт)* | 0 / 0.0000% | *(входит в 113.52 с)* | 354.7 |
| `wbm_drilling_fluids_v2_zenodo` (7-sheet XLSX, CC BY 4.0) | 620 / **620** / 15 | `kfold` (0 повторов) | Пластическая вязкость PV, сП | **0.9751** | 0.9548 | **+0.0203** | 0.879 | **91.1%** | 11 420 (+55.6%, 8/8 PASS) | 0 / 0.0000% | 156.01 (126.27 + 29.74) | 357.8 |
| `wbm_drilling_fluids_v2_zenodo` (7-sheet XLSX, CC BY 4.0) | 620 / **620** / 15 | `kfold` (0 повторов) | ДНС (Yield Point), фунт/100 фут² | **0.9695** | 0.9491 | **+0.0204** | 1.509 | **91.3%** | *(общий многокрит. фронт)* | 0 / 0.0000% | *(входит в 156.01 с)* | 357.8 |
| `wbm_drilling_fluids_v2_zenodo` (7-sheet XLSX, CC BY 4.0) | 620 / **620** / 15 | `kfold` (0 повторов) | Фильтрация API, мл/30 мин | **0.8601** | 0.7188 | **+0.1413** | 1.240 | **91.3%** | *(общий многокрит. фронт)* | 0 / 0.0000% | *(входит в 156.01 с)* | 357.8 |
| `wbm_drilling_fluids_v2_zenodo` (7-sheet XLSX, CC BY 4.0) | 620 / **620** / 15 | `kfold` (0 повторов) | Гель-прочность 10 мин, фунт/100 фут² | **0.9376** | 0.9122 | **+0.0254** | 2.736 | **92.1%** | *(общий многокрит. фронт)* | 0 / 0.0000% | *(входит в 156.01 с)* | 357.8 |

### 6.2. Контрольные замеры Cold-Start DoE, пользовательского QSAR и многостраничного PDF ETL

- **Cold-Start DoE (`geopolymer_concrete_zenodo`, 16 стартовых варок, 2 Ratio Constraints):** `391.6 мс`, `min_pairwise_distance = 0.9754`, `space_filling_score = 0.8068`, **`0` нарушений ограничений**, `max |Σxᵢ − 100%| = 0.0000%`.
- **Пользовательский QSAR по CSV (`CustomMolecularQsarPredictor`, 150 реальных молекул, 5-fold `InChIKey GroupKFold` + групповой внутренний CV+, нативный кэш без `pickle`):** `cv_r2 = 0.8605`, `cv_mae = 0.6186`, `cv_picp = 94.0%`, время обучения + 5-fold CV = `14.92 с`.
- **Реальный многостраничный PDF-протокол (`data/benchmarks/steel_rebar_pdf_zenodo/raw_GJETA-2025-0150.pdf`, 10 стр., CC BY 4.0):** `parse_pdf` извлёк все 18 строк испытаний с 2 страниц таблиц (`стр. 4–5`, 10 колонок), автоматически удалив дублирующуюся шапку на стр. 5 и текстовые сноски.

---

## 7. Аудит утечек ML: сравнение «ДО (случайный KFold) / ПОСЛЕ (3-уровневый GroupKFold)» (Пакет Д)

На датасетах с многократными испытаниями одних и тех же составов (разные температуры, сроки твердения, режимы термообработки или повторные образцы) обычный `KFold` делил копии одной рецептуры между train и test, искусственно завышая `R²`. Автоматическая сквозная группировка по уникальной рецептуре (`compute_formulation_groups`, `decimals=4`) на всех 3 уровнях CV (`retrotest.py` → `conformal.py` → `ensemble.py`) полностью устранила эту утечку (`overlap_formulations_pct = 0.0%`), сохранив калибровку MAPIE 90% (`PICP 87.3%–95.8%`).

### 7.1. Крупномасштабные датасеты с повторами составов (полные массивы)

| Датасет | Строк (Уник. рецептур) | Целевое свойство | ДО `R²` (`KFold`) | ПОСЛЕ `R²` (`GroupKFold`) | ПОСЛЕ `R²` Ridge | `Δ R²` vs Ridge | ПОСЛЕ `PICP 90%` |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| `liion_electrolytes_zenodo` | 5 035 (**109**) | Ионная проводимость (EIS), мСм/см | 0.9342 | **0.9223** | 0.7836 | +0.1387 | **91.5%** |
| `steel_mechanical_mendeley` | 3 234 (**346**) | Предел прочности (UTS), МПа | 0.8579 | **0.6891** | -0.3328 | +1.0219 | **93.6%** |
| `steel_mechanical_mendeley` | 3 234 (**346**) | Предел текучести (YS), МПа | 0.8197 | **0.7149** | -0.3292 | +1.0441 | **93.7%** |
| `steel_mechanical_mendeley` | 3 234 (**346**) | Относительное удлинение, % | 0.6912 | **0.5137** | -0.6748 | +1.1885 | **92.6%** |
| `geopolymer_concrete_zenodo` | 642 (**278**) | Прочность при сжатии 7 сут, МПа | 0.6795 | **0.5914** | 0.1472 | +0.4442 | **93.4%** |
| `geopolymer_concrete_zenodo` | 642 (**278**) | Прочность при сжатии 28 сут, МПа | 0.4490 | **0.3911** | 0.0622 | +0.3289 | **91.2%** |
| `wbm_drilling_fluids_v2_zenodo` | 620 (**620**, 0 дублей) | Пластическая вязкость PV, сП | 0.9751 | **0.9751** (`kfold`) | 0.9548 | +0.0203 | **91.1%** |

### 7.2. Затронутые базовые датасеты из Раздела 2 (срезы N=79..120 с повторами рецептур)

| Датасет | Срез N (Уник. рецептур) | Целевое свойство | ДО `R²` (`KFold`) | ПОСЛЕ `R²` (`GroupKFold`) | ПОСЛЕ `R²` Ridge | ПОСЛЕ `PICP 90%` |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| `asphalt_binder_fatigue_zenodo` | 120 (**30**) | Динамический модуль \|E*\| (4PB), МПа | 0.898 | **0.5922** | 0.4664 | **95.8%** |
| `asphalt_binder_fatigue_zenodo` | 120 (**30**) | Усталостная долговечность log10(Nf) | 0.125 | **-0.0650** | -0.7898 | **90.0%** |
| `asphalt_binder_fatigue_zenodo` | 120 (**30**) | Индекс трещиностойкости CT_index | 0.924 | **0.1883** | 0.0373 | **88.3%** |
| `concrete_compressive_uci` | 120 (**104**) | Прочность при сжатии, МПа | 0.857 | **0.7831** | 0.5594 | **90.8%** |
| `boxcrete_sustainable_meta` | 120 (**86**) | Прочность при сжатии, МПа | 0.760 | **0.7139** | 0.5206 | **94.2%** |
| `boxcrete_sustainable_meta` | 120 (**86**) | Углеродный след GWP, кг CO2/м³ | 0.999 | **0.9991** | 0.9977 | **92.5%** |
| `oleogel_emulsions_zenodo` | 79 (**12**) | Модуль упругости G' LVE, Па | 0.849 | **0.0453** | 0.3233 | **94.9%** |
| `oleogel_emulsions_zenodo` | 79 (**12**) | Модуль потерь G'' LVE, Па | 0.827 | **0.1574** | 0.4326 | **87.3%** |
| `surfactant_mixed_micelles_p2surf` | 104 (**78**) | log10(ККМ, мкмоль/л) | 0.775 | **0.6195** | 0.1884 | **88.5%** |
| `npk_fertilizer_casebase_zenodo` | 120 (**112**) | Индекс дефицита азота (Cond_N) | 0.639 | **0.6787** | 0.5692 | **90.8%** |
| `npk_fertilizer_casebase_zenodo` | 120 (**112**) | Индекс дефицита фосфора (Cond_P) | 0.701 | **0.7193** | 0.6325 | **94.2%** |
| `npk_fertilizer_casebase_zenodo` | 120 (**112**) | Индекс дефицита калия (Cond_K) | 0.754 | **0.7831** | 0.6495 | **94.2%** |

> **Вывод форензика:** честный `GroupKFold` снимает иллюзию завышенного `R²` там, где в данных всего 12–30 уникальных рецептур (`oleogel_emulsions_zenodo`, `asphalt_binder_fatigue_zenodo`), и при этом показывает реальный перевес нелинейного ансамбля FormSynth над линейным `Ridge` на новых неизведанных составах (на сталях `R² = +0.689 / +0.715 / +0.514` против коллапса Ridge `-0.333 / -0.329 / -0.675`, на бетонах `+0.783` против `+0.559`, на геополимерах `+0.591` против `+0.147`).


