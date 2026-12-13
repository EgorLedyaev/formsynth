# FormSynth Stage 3.6 — Реальные бенчмарки Core 1 (12 Open Lab Datasets + Synthetic Fixture)

> **Политика честности данных:** все метрики в этом документе получены прямым запуском `.venv\Scripts\python.exe scripts/run_benchmarks.py --backend local_cpu --output docs/05_benchmark_results.md` на реальных открытых лабораторных датасетах и явно отделённом синтетическом стенде `pp_compound_synthetic`. Ни одна строка и ни одна цифра не сфабрикованы.

## Метаданные прогона

- **Дата прогона (UTC):** `2026-12-12 23:07:19 UTC`
- **Compute Backend:** `local_cpu`
- **Количество датасетов:** `13`
- **Модель ретро-теста:** `local-cpu-catboost-et-hgb-mapie-v1`
- **Модель оптимизации:** `local-cpu-catboost-et-hgb-mapie-pareto-v1`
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
| `wbm_drilling_fluids_zenodo` | `open_real_lab` | 50 (50) | Пластическая вязкость PV, сП | 0.951 | 0.950 | **+0.001** | 1.58 | 1.60 | 1.90 | 92.0% | 39/5/6 | 20.89 |
| `wbm_drilling_fluids_zenodo` | `open_real_lab` | 50 (50) | ДНС (Yield Point), фунт/100 фут² | 0.956 | 0.956 | **-0.000** | 1.87 | 1.90 | 2.34 | 92.0% | 39/5/6 | 20.89 |
| `wbm_drilling_fluids_zenodo` | `open_real_lab` | 50 (50) | Фильтрация API, мл/30 мин | 0.507 | 0.499 | **+0.008** | 2.20 | 2.20 | 2.77 | 94.0% | 39/5/6 | 20.89 |
| `wbm_drilling_fluids_zenodo` | `open_real_lab` | 80 (80) | Пластическая вязкость PV, сП | 0.949 | 0.948 | **+0.002** | 1.39 | 1.42 | 1.77 | 92.5% | 63/12/5 | 23.79 |
| `wbm_drilling_fluids_zenodo` | `open_real_lab` | 80 (80) | ДНС (Yield Point), фунт/100 фут² | 0.954 | 0.948 | **+0.006** | 2.10 | 2.22 | 2.55 | 92.5% | 63/12/5 | 23.79 |
| `wbm_drilling_fluids_zenodo` | `open_real_lab` | 80 (80) | Фильтрация API, мл/30 мин | 0.607 | 0.532 | **+0.075** | 2.10 | 2.37 | 2.70 | 91.2% | 63/12/5 | 23.79 |
| `wbm_drilling_fluids_zenodo` | `open_real_lab` | 120 (120) | Пластическая вязкость PV, сП | 0.956 | 0.944 | **+0.013** | 1.14 | 1.31 | 1.50 | 90.0% | 101/13/6 | 28.01 |
| `wbm_drilling_fluids_zenodo` | `open_real_lab` | 120 (120) | ДНС (Yield Point), фунт/100 фут² | 0.946 | 0.936 | **+0.010** | 2.06 | 2.26 | 2.51 | 95.8% | 101/13/6 | 28.01 |
| `wbm_drilling_fluids_zenodo` | `open_real_lab` | 120 (120) | Фильтрация API, мл/30 мин | 0.685 | 0.614 | **+0.071** | 1.72 | 1.95 | 2.22 | 91.7% | 101/13/6 | 28.01 |
| `asphalt_binder_fatigue_zenodo` | `open_real_lab` | 50 (50) | Динамический модуль |E*| (4PB), МПа | 0.902 | 0.830 | **+0.073** | 337.10 | 481.58 | 442.07 | 94.0% | 43/3/4 | 17.36 |
| `asphalt_binder_fatigue_zenodo` | `open_real_lab` | 50 (50) | Усталостная долговечность log10(Nf) | 0.374 | 0.311 | **+0.063** | 0.29 | 0.30 | 0.37 | 92.0% | 43/3/4 | 17.36 |
| `asphalt_binder_fatigue_zenodo` | `open_real_lab` | 50 (50) | Индекс трещиностойкости CT_index | 0.777 | 0.764 | **+0.012** | 29.03 | 33.08 | 45.55 | 94.0% | 43/3/4 | 17.36 |
| `asphalt_binder_fatigue_zenodo` | `open_real_lab` | 80 (80) | Динамический модуль |E*| (4PB), МПа | 0.916 | 0.864 | **+0.053** | 278.65 | 370.77 | 386.80 | 96.2% | 72/7/1 | 18.08 |
| `asphalt_binder_fatigue_zenodo` | `open_real_lab` | 80 (80) | Усталостная долговечность log10(Nf) | 0.072 | 0.165 | **-0.093** | 0.31 | 0.30 | 0.41 | 92.5% | 72/7/1 | 18.08 |
| `asphalt_binder_fatigue_zenodo` | `open_real_lab` | 80 (80) | Индекс трещиностойкости CT_index | 0.767 | 0.591 | **+0.176** | 32.98 | 43.40 | 56.88 | 88.8% | 72/7/1 | 18.08 |
| `asphalt_binder_fatigue_zenodo` | `open_real_lab` | 120 (120) | Динамический модуль |E*| (4PB), МПа | 0.889 | 0.781 | **+0.108** | 277.17 | 433.93 | 398.73 | 90.0% | 107/9/4 | 18.68 |
| `asphalt_binder_fatigue_zenodo` | `open_real_lab` | 120 (120) | Усталостная долговечность log10(Nf) | 0.207 | 0.109 | **+0.098** | 0.35 | 0.37 | 0.44 | 95.8% | 107/9/4 | 18.68 |
| `asphalt_binder_fatigue_zenodo` | `open_real_lab` | 120 (120) | Индекс трещиностойкости CT_index | 0.901 | 0.589 | **+0.311** | 24.75 | 49.26 | 37.56 | 94.2% | 107/9/4 | 18.68 |
| `oxide_glass_uci` | `open_real_lab` | 50 (50) | Показатель преломления RI | 0.764 | 0.770 | **-0.006** | 0.00 | 0.00 | 0.00 | 96.0% | 43/4/3 | 5.69 |
| `oxide_glass_uci` | `open_real_lab` | 80 (80) | Показатель преломления RI | 0.765 | 0.787 | **-0.022** | 0.00 | 0.00 | 0.00 | 95.0% | 70/5/5 | 6.20 |
| `oxide_glass_uci` | `open_real_lab` | 120 (120) | Показатель преломления RI | 0.878 | 0.888 | **-0.009** | 0.00 | 0.00 | 0.00 | 91.7% | 106/9/5 | 6.88 |
| `concrete_compressive_uci` | `open_real_lab` | 50 (50) | Прочность при сжатии, МПа | 0.650 | 0.451 | **+0.199** | 8.33 | 11.01 | 10.91 | 92.0% | 42/4/4 | 5.73 |
| `concrete_compressive_uci` | `open_real_lab` | 80 (80) | Прочность при сжатии, МПа | 0.773 | 0.587 | **+0.187** | 6.40 | 9.03 | 8.44 | 88.8% | 68/7/5 | 6.14 |
| `concrete_compressive_uci` | `open_real_lab` | 120 (120) | Прочность при сжатии, МПа | 0.835 | 0.617 | **+0.218** | 5.46 | 8.61 | 7.21 | 93.3% | 105/9/6 | 6.72 |
| `concrete_slump_uci` | `open_real_lab` | 50 (50) | Прочность при сжатии (28 сут), МПа | 0.910 | 0.861 | **+0.048** | 1.79 | 2.23 | 2.31 | 88.0% | 40/6/4 | 17.32 |
| `concrete_slump_uci` | `open_real_lab` | 50 (50) | Осадка конуса (Slump), см | 0.305 | 0.249 | **+0.057** | 6.33 | 6.67 | 7.52 | 96.0% | 40/6/4 | 17.32 |
| `concrete_slump_uci` | `open_real_lab` | 50 (50) | Расплыв конуса (Flow), см | 0.423 | 0.379 | **+0.044** | 11.19 | 12.35 | 14.17 | 94.0% | 40/6/4 | 17.32 |
| `concrete_slump_uci` | `open_real_lab` | 80 (80) | Прочность при сжатии (28 сут), МПа | 0.932 | 0.853 | **+0.079** | 1.59 | 2.30 | 1.97 | 92.5% | 69/3/8 | 19.19 |
| `concrete_slump_uci` | `open_real_lab` | 80 (80) | Осадка конуса (Slump), см | 0.272 | 0.222 | **+0.049** | 5.60 | 5.94 | 7.20 | 88.8% | 69/3/8 | 19.19 |
| `concrete_slump_uci` | `open_real_lab` | 80 (80) | Расплыв конуса (Flow), см | 0.342 | 0.367 | **-0.025** | 11.18 | 11.17 | 13.90 | 90.0% | 69/3/8 | 19.19 |
| `concrete_slump_uci` | `open_real_lab` | 103 (103) | Прочность при сжатии (28 сут), МПа | 0.940 | 0.870 | **+0.070** | 1.47 | 2.12 | 1.92 | 92.2% | 90/4/9 | 20.79 |
| `concrete_slump_uci` | `open_real_lab` | 103 (103) | Осадка конуса (Slump), см | 0.322 | 0.200 | **+0.123** | 5.57 | 6.45 | 7.17 | 92.2% | 90/4/9 | 20.79 |
| `concrete_slump_uci` | `open_real_lab` | 103 (103) | Расплыв конуса (Flow), см | 0.405 | 0.380 | **+0.026** | 10.55 | 11.37 | 13.48 | 88.3% | 90/4/9 | 20.79 |
| `scm_microsilica_concrete_zenodo` | `open_real_lab` | 50 (50) | Прочность при сжатии (цилиндр), МПа | 0.706 | 0.695 | **+0.011** | 8.65 | 8.71 | 11.19 | 96.0% | 43/4/3 | 5.88 |
| `scm_microsilica_concrete_zenodo` | `open_real_lab` | 80 (80) | Прочность при сжатии (цилиндр), МПа | 0.543 | 0.446 | **+0.097** | 10.15 | 11.51 | 14.06 | 92.5% | 71/3/6 | 6.41 |
| `scm_microsilica_concrete_zenodo` | `open_real_lab` | 120 (120) | Прочность при сжатии (цилиндр), МПа | 0.641 | 0.456 | **+0.185** | 8.75 | 11.46 | 11.88 | 89.2% | 106/7/7 | 7.33 |
| `boxcrete_sustainable_meta` | `open_real_lab` | 50 (50) | Прочность при сжатии, МПа | 0.396 | 0.247 | **+0.149** | 12.11 | 13.93 | 16.51 | 92.0% | 42/2/6 | 11.43 |
| `boxcrete_sustainable_meta` | `open_real_lab` | 50 (50) | Углеродный след GWP, кг CO2/м³ | 0.997 | 0.996 | **+0.001** | 4.92 | 5.80 | 7.74 | 94.0% | 42/2/6 | 11.43 |
| `boxcrete_sustainable_meta` | `open_real_lab` | 80 (80) | Прочность при сжатии, МПа | 0.673 | 0.530 | **+0.143** | 7.44 | 9.65 | 10.95 | 91.2% | 70/5/5 | 12.17 |
| `boxcrete_sustainable_meta` | `open_real_lab` | 80 (80) | Углеродный след GWP, кг CO2/м³ | 0.999 | 0.998 | **+0.001** | 2.94 | 4.08 | 4.34 | 96.2% | 70/5/5 | 12.17 |
| `boxcrete_sustainable_meta` | `open_real_lab` | 120 (120) | Прочность при сжатии, МПа | 0.757 | 0.570 | **+0.186** | 6.13 | 8.68 | 8.56 | 90.8% | 107/5/8 | 13.16 |
| `boxcrete_sustainable_meta` | `open_real_lab` | 120 (120) | Углеродный след GWP, кг CO2/м³ | 0.999 | 0.998 | **+0.001** | 3.25 | 4.72 | 4.46 | 92.5% | 107/5/8 | 13.16 |
| `liquisolid_tablets_zenodo` | `open_real_lab` | 50 (50) | Твёрдость таблетки, Н | 0.931 | 0.895 | **+0.036** | 4.95 | 6.78 | 6.80 | 90.0% | 48/2/0 | 13.97 |
| `liquisolid_tablets_zenodo` | `open_real_lab` | 50 (50) | Прочность на разрыв, МПа | 0.834 | 0.790 | **+0.044** | 0.08 | 0.11 | 0.12 | 90.0% | 48/2/0 | 13.97 |
| `liquisolid_tablets_zenodo` | `open_real_lab` | 50 (26) | Время распадаемости, мин | 0.983 | 0.941 | **+0.043** | 0.10 | 0.19 | 0.12 | 92.3% | 48/2/0 | 13.97 |
| `liquisolid_tablets_zenodo` | `open_real_lab` | 80 (80) | Твёрдость таблетки, Н | 0.935 | 0.903 | **+0.032** | 4.54 | 6.06 | 6.29 | 92.5% | 63/17/0 | 14.23 |
| `liquisolid_tablets_zenodo` | `open_real_lab` | 80 (80) | Прочность на разрыв, МПа | 0.867 | 0.818 | **+0.049** | 0.07 | 0.10 | 0.10 | 88.8% | 63/17/0 | 14.23 |
| `liquisolid_tablets_zenodo` | `open_real_lab` | 80 (48) | Время распадаемости, мин | 0.974 | 0.923 | **+0.051** | 0.10 | 0.21 | 0.15 | 95.8% | 63/17/0 | 14.23 |
| `mab_excipients_viscosity_zenodo` | `open_real_lab` | 50 (50) | Динамическая вязкость, мПа·с | 0.190 | 0.216 | **-0.026** | 4.98 | 4.87 | 6.56 | 92.0% | 43/4/3 | 10.73 |
| `mab_excipients_viscosity_zenodo` | `open_real_lab` | 50 (42) | Мономерность (40 °C, 4 нед), % | 0.428 | -0.076 | **+0.504** | 1.28 | 2.04 | 1.88 | 92.9% | 43/4/3 | 10.73 |
| `oleogel_emulsions_zenodo` | `open_real_lab` | 50 (50) | Модуль упругости G' LVE, Па | 0.696 | 0.605 | **+0.091** | 12999.63 | 14725.20 | 21736.68 | 92.0% | 44/3/3 | 9.99 |
| `oleogel_emulsions_zenodo` | `open_real_lab` | 50 (50) | Модуль потерь G'' LVE, Па | 0.714 | 0.616 | **+0.098** | 5281.63 | 6423.42 | 7484.11 | 94.0% | 44/3/3 | 9.99 |
| `oleogel_emulsions_zenodo` | `open_real_lab` | 79 (79) | Модуль упругости G' LVE, Па | 0.829 | 0.604 | **+0.225** | 10962.82 | 18431.60 | 17230.94 | 91.1% | 70/5/4 | 10.23 |
| `oleogel_emulsions_zenodo` | `open_real_lab` | 79 (79) | Модуль потерь G'' LVE, Па | 0.781 | 0.551 | **+0.230** | 4524.91 | 8025.25 | 7241.09 | 92.4% | 70/5/4 | 10.23 |
| `surfactant_mixed_micelles_p2surf` | `open_real_lab` | 50 (50) | log10(ККМ, мкмоль/л) | 0.640 | 0.209 | **+0.431** | 0.49 | 0.74 | 0.65 | 90.0% | 44/1/5 | 5.05 |
| `surfactant_mixed_micelles_p2surf` | `open_real_lab` | 80 (80) | log10(ККМ, мкмоль/л) | 0.776 | 0.446 | **+0.330** | 0.39 | 0.57 | 0.46 | 98.8% | 66/12/2 | 5.19 |
| `surfactant_mixed_micelles_p2surf` | `open_real_lab` | 104 (104) | log10(ККМ, мкмоль/л) | 0.749 | 0.427 | **+0.322** | 0.40 | 0.58 | 0.49 | 96.2% | 95/6/3 | 5.25 |
| `npk_fertilizer_casebase_zenodo` | `open_real_lab` | 50 (50) | Индекс дефицита азота (Cond_N) | 0.551 | 0.365 | **+0.186** | 0.46 | 0.55 | 0.56 | 96.0% | 39/0/11 | 16.47 |
| `npk_fertilizer_casebase_zenodo` | `open_real_lab` | 50 (50) | Индекс дефицита фосфора (Cond_P) | 0.465 | 0.376 | **+0.088** | 0.48 | 0.53 | 0.60 | 94.0% | 39/0/11 | 16.47 |
| `npk_fertilizer_casebase_zenodo` | `open_real_lab` | 50 (50) | Индекс дефицита калия (Cond_K) | 0.610 | 0.560 | **+0.051** | 0.49 | 0.54 | 0.59 | 92.0% | 39/0/11 | 16.47 |
| `npk_fertilizer_casebase_zenodo` | `open_real_lab` | 80 (80) | Индекс дефицита азота (Cond_N) | 0.569 | 0.488 | **+0.081** | 0.49 | 0.54 | 0.60 | 93.8% | 65/8/7 | 17.44 |
| `npk_fertilizer_casebase_zenodo` | `open_real_lab` | 80 (80) | Индекс дефицита фосфора (Cond_P) | 0.730 | 0.658 | **+0.072** | 0.41 | 0.45 | 0.49 | 91.2% | 65/8/7 | 17.44 |
| `npk_fertilizer_casebase_zenodo` | `open_real_lab` | 80 (80) | Индекс дефицита калия (Cond_K) | 0.759 | 0.711 | **+0.049** | 0.41 | 0.46 | 0.49 | 96.2% | 65/8/7 | 17.44 |
| `npk_fertilizer_casebase_zenodo` | `open_real_lab` | 120 (120) | Индекс дефицита азота (Cond_N) | 0.633 | 0.533 | **+0.100** | 0.39 | 0.46 | 0.50 | 90.8% | 104/8/8 | 17.88 |
| `npk_fertilizer_casebase_zenodo` | `open_real_lab` | 120 (120) | Индекс дефицита фосфора (Cond_P) | 0.703 | 0.614 | **+0.089** | 0.40 | 0.47 | 0.49 | 94.2% | 104/8/8 | 17.88 |
| `npk_fertilizer_casebase_zenodo` | `open_real_lab` | 120 (120) | Индекс дефицита калия (Cond_K) | 0.744 | 0.610 | **+0.134** | 0.39 | 0.50 | 0.46 | 95.0% | 104/8/8 | 17.88 |
| `pp_compound_synthetic` | `synthetic_demo` | 43 (43) | Удар Шарпи, кДж/м2 | 0.842 | 0.848 | **-0.006** | 0.97 | 0.96 | 1.59 | 95.3% | 35/3/5 | 16.72 |
| `pp_compound_synthetic` | `synthetic_demo` | 43 (42) | ПТР, г/10мин | 0.903 | 0.910 | **-0.007** | 0.60 | 0.58 | 0.74 | 95.2% | 35/3/5 | 16.72 |
| `pp_compound_synthetic` | `synthetic_demo` | 43 (42) | Модуль изгиба, МПа | 0.978 | 0.979 | **-0.001** | 50.24 | 47.93 | 68.34 | 92.9% | 35/3/5 | 16.72 |

### 2.2. Хронологический сплит (`time_split`, 80/20 hold-out, `α=0.10`)

| Датасет | Provenance | N (eval) | Целевое свойство | R² (Ens) | Ridge R² | Δ R² | MAE (Ens) | Ridge MAE | RMSE | PICP 90% | OOD (In/Bdr/High) | Время, с |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| `wbm_drilling_fluids_zenodo` | `open_real_lab` | 50 (10) | Пластическая вязкость PV, сП | 0.927 | 0.913 | **+0.014** | 1.83 | 1.94 | 2.18 | 100.0% | 8/2/0 | 4.18 |
| `wbm_drilling_fluids_zenodo` | `open_real_lab` | 50 (10) | ДНС (Yield Point), фунт/100 фут² | 0.945 | 0.947 | **-0.002** | 2.21 | 2.15 | 2.62 | 100.0% | 8/2/0 | 4.18 |
| `wbm_drilling_fluids_zenodo` | `open_real_lab` | 50 (10) | Фильтрация API, мл/30 мин | 0.474 | 0.471 | **+0.003** | 2.04 | 1.94 | 2.55 | 100.0% | 8/2/0 | 4.18 |
| `wbm_drilling_fluids_zenodo` | `open_real_lab` | 80 (16) | Пластическая вязкость PV, сП | 0.960 | 0.962 | **-0.002** | 0.98 | 0.99 | 1.26 | 100.0% | 13/3/0 | 4.73 |
| `wbm_drilling_fluids_zenodo` | `open_real_lab` | 80 (16) | ДНС (Yield Point), фунт/100 фут² | 0.951 | 0.954 | **-0.003** | 1.82 | 1.88 | 2.22 | 100.0% | 13/3/0 | 4.73 |
| `wbm_drilling_fluids_zenodo` | `open_real_lab` | 80 (16) | Фильтрация API, мл/30 мин | 0.394 | 0.312 | **+0.082** | 2.16 | 2.23 | 2.62 | 100.0% | 13/3/0 | 4.73 |
| `wbm_drilling_fluids_zenodo` | `open_real_lab` | 120 (24) | Пластическая вязкость PV, сП | 0.965 | 0.954 | **+0.011** | 0.85 | 1.00 | 1.09 | 95.8% | 22/2/0 | 5.62 |
| `wbm_drilling_fluids_zenodo` | `open_real_lab` | 120 (24) | ДНС (Yield Point), фунт/100 фут² | 0.947 | 0.939 | **+0.008** | 1.86 | 1.94 | 2.20 | 95.8% | 22/2/0 | 5.62 |
| `wbm_drilling_fluids_zenodo` | `open_real_lab` | 120 (24) | Фильтрация API, мл/30 мин | 0.662 | 0.604 | **+0.058** | 1.81 | 1.98 | 2.24 | 100.0% | 22/2/0 | 5.62 |
| `asphalt_binder_fatigue_zenodo` | `open_real_lab` | 50 (10) | Динамический модуль |E*| (4PB), МПа | 0.922 | 0.868 | **+0.054** | 288.86 | 390.14 | 386.60 | 100.0% | 9/0/1 | 3.45 |
| `asphalt_binder_fatigue_zenodo` | `open_real_lab` | 50 (10) | Усталостная долговечность log10(Nf) | 0.068 | 0.084 | **-0.015** | 0.28 | 0.27 | 0.40 | 90.0% | 9/0/1 | 3.45 |
| `asphalt_binder_fatigue_zenodo` | `open_real_lab` | 50 (10) | Индекс трещиностойкости CT_index | 0.893 | 0.910 | **-0.018** | 31.82 | 31.36 | 38.24 | 100.0% | 9/0/1 | 3.45 |
| `asphalt_binder_fatigue_zenodo` | `open_real_lab` | 80 (16) | Динамический модуль |E*| (4PB), МПа | 0.964 | 0.939 | **+0.025** | 210.80 | 281.00 | 278.12 | 100.0% | 13/3/0 | 3.63 |
| `asphalt_binder_fatigue_zenodo` | `open_real_lab` | 80 (16) | Усталостная долговечность log10(Nf) | 0.343 | 0.376 | **-0.032** | 0.32 | 0.33 | 0.44 | 87.5% | 13/3/0 | 3.63 |
| `asphalt_binder_fatigue_zenodo` | `open_real_lab` | 80 (16) | Индекс трещиностойкости CT_index | 0.530 | 0.575 | **-0.045** | 43.84 | 45.38 | 72.08 | 87.5% | 13/3/0 | 3.63 |
| `asphalt_binder_fatigue_zenodo` | `open_real_lab` | 120 (24) | Динамический модуль |E*| (4PB), МПа | 0.952 | 0.898 | **+0.054** | 195.13 | 276.26 | 238.40 | 100.0% | 21/3/0 | 3.75 |
| `asphalt_binder_fatigue_zenodo` | `open_real_lab` | 120 (24) | Усталостная долговечность log10(Nf) | 0.027 | -0.006 | **+0.033** | 0.32 | 0.34 | 0.41 | 95.8% | 21/3/0 | 3.75 |
| `asphalt_binder_fatigue_zenodo` | `open_real_lab` | 120 (24) | Индекс трещиностойкости CT_index | 0.961 | 0.734 | **+0.227** | 16.69 | 39.80 | 20.68 | 95.8% | 21/3/0 | 3.75 |
| `oxide_glass_uci` | `open_real_lab` | 50 (10) | Показатель преломления RI | 0.082 | 0.544 | **-0.462** | 0.00 | 0.00 | 0.00 | 100.0% | 10/0/0 | 1.15 |
| `oxide_glass_uci` | `open_real_lab` | 80 (16) | Показатель преломления RI | 0.491 | 0.487 | **+0.005** | 0.00 | 0.00 | 0.00 | 87.5% | 15/1/0 | 1.25 |
| `oxide_glass_uci` | `open_real_lab` | 120 (24) | Показатель преломления RI | 0.640 | 0.655 | **-0.015** | 0.00 | 0.00 | 0.00 | 83.3% | 21/1/2 | 1.38 |
| `concrete_compressive_uci` | `open_real_lab` | 50 (10) | Прочность при сжатии, МПа | 0.090 | -0.673 | **+0.763** | 7.71 | 11.09 | 9.70 | 100.0% | 8/2/0 | 1.14 |
| `concrete_compressive_uci` | `open_real_lab` | 80 (16) | Прочность при сжатии, МПа | 0.502 | 0.486 | **+0.016** | 8.50 | 7.47 | 9.69 | 93.8% | 10/5/1 | 1.21 |
| `concrete_compressive_uci` | `open_real_lab` | 120 (24) | Прочность при сжатии, МПа | 0.496 | 0.621 | **-0.125** | 8.00 | 6.50 | 9.48 | 87.5% | 16/3/5 | 1.32 |
| `concrete_slump_uci` | `open_real_lab` | 50 (10) | Прочность при сжатии (28 сут), МПа | 0.556 | 0.462 | **+0.094** | 3.33 | 3.73 | 3.96 | 50.0% | 4/2/4 | 3.48 |
| `concrete_slump_uci` | `open_real_lab` | 50 (10) | Осадка конуса (Slump), см | 0.581 | 0.651 | **-0.070** | 6.00 | 5.79 | 7.01 | 100.0% | 4/2/4 | 3.48 |
| `concrete_slump_uci` | `open_real_lab` | 50 (10) | Расплыв конуса (Flow), см | 0.754 | 0.781 | **-0.027** | 9.67 | 9.52 | 11.82 | 100.0% | 4/2/4 | 3.48 |
| `concrete_slump_uci` | `open_real_lab` | 80 (16) | Прочность при сжатии (28 сут), МПа | 0.857 | 0.758 | **+0.099** | 2.24 | 2.88 | 2.62 | 87.5% | 6/1/9 | 3.82 |
| `concrete_slump_uci` | `open_real_lab` | 80 (16) | Осадка конуса (Slump), см | 0.312 | 0.361 | **-0.049** | 8.03 | 7.41 | 9.18 | 87.5% | 6/1/9 | 3.82 |
| `concrete_slump_uci` | `open_real_lab` | 80 (16) | Расплыв конуса (Flow), см | 0.621 | 0.683 | **-0.063** | 12.66 | 11.55 | 14.09 | 100.0% | 6/1/9 | 3.82 |
| `concrete_slump_uci` | `open_real_lab` | 103 (21) | Прочность при сжатии (28 сут), МПа | 0.828 | 0.773 | **+0.056** | 2.24 | 2.56 | 2.73 | 85.7% | 9/3/9 | 4.14 |
| `concrete_slump_uci` | `open_real_lab` | 103 (21) | Осадка конуса (Slump), см | 0.496 | 0.470 | **+0.027** | 7.02 | 6.66 | 7.79 | 100.0% | 9/3/9 | 4.14 |
| `concrete_slump_uci` | `open_real_lab` | 103 (21) | Расплыв конуса (Flow), см | 0.708 | 0.722 | **-0.014** | 10.93 | 10.51 | 12.26 | 100.0% | 9/3/9 | 4.14 |
| `scm_microsilica_concrete_zenodo` | `open_real_lab` | 50 (10) | Прочность при сжатии (цилиндр), МПа | 0.743 | 0.717 | **+0.025** | 9.86 | 10.16 | 12.86 | 90.0% | 8/0/2 | 1.19 |
| `scm_microsilica_concrete_zenodo` | `open_real_lab` | 80 (16) | Прочность при сжатии (цилиндр), МПа | 0.666 | 0.606 | **+0.060** | 11.25 | 12.57 | 15.44 | 87.5% | 12/2/2 | 1.27 |
| `scm_microsilica_concrete_zenodo` | `open_real_lab` | 120 (24) | Прочность при сжатии (цилиндр), МПа | 0.683 | 0.512 | **+0.170** | 8.64 | 11.98 | 11.95 | 91.7% | 23/0/1 | 1.44 |
| `boxcrete_sustainable_meta` | `open_real_lab` | 50 (10) | Прочность при сжатии, МПа | -0.012 | -0.010 | **-0.002** | 6.43 | 6.33 | 8.27 | 100.0% | 10/0/0 | 2.28 |
| `boxcrete_sustainable_meta` | `open_real_lab` | 50 (10) | Углеродный след GWP, кг CO2/м³ | 0.999 | 0.999 | **-0.000** | 3.06 | 2.74 | 3.69 | 100.0% | 10/0/0 | 2.28 |
| `boxcrete_sustainable_meta` | `open_real_lab` | 80 (16) | Прочность при сжатии, МПа | 0.498 | 0.262 | **+0.236** | 6.50 | 8.88 | 8.63 | 100.0% | 14/2/0 | 2.45 |
| `boxcrete_sustainable_meta` | `open_real_lab` | 80 (16) | Углеродный след GWP, кг CO2/м³ | 1.000 | 0.999 | **+0.000** | 2.09 | 3.13 | 2.64 | 100.0% | 14/2/0 | 2.45 |
| `boxcrete_sustainable_meta` | `open_real_lab` | 120 (24) | Прочность при сжатии, МПа | 0.709 | 0.506 | **+0.203** | 5.98 | 8.32 | 7.46 | 100.0% | 24/0/0 | 2.59 |
| `boxcrete_sustainable_meta` | `open_real_lab` | 120 (24) | Углеродный след GWP, кг CO2/м³ | 0.999 | 0.996 | **+0.002** | 3.28 | 5.42 | 4.32 | 95.8% | 24/0/0 | 2.59 |
| `liquisolid_tablets_zenodo` | `open_real_lab` | 50 (10) | Твёрдость таблетки, Н | 0.840 | 0.867 | **-0.028** | 4.64 | 4.95 | 6.34 | 100.0% | 8/0/2 | 2.79 |
| `liquisolid_tablets_zenodo` | `open_real_lab` | 50 (10) | Прочность на разрыв, МПа | 0.221 | 0.302 | **-0.081** | 0.10 | 0.10 | 0.16 | 90.0% | 8/0/2 | 2.79 |
| `liquisolid_tablets_zenodo` | `open_real_lab` | 50 (5) | Время распадаемости, мин | 0.996 | 0.993 | **+0.003** | 0.05 | 0.07 | 0.05 | 100.0% | 8/0/2 | 2.79 |
| `liquisolid_tablets_zenodo` | `open_real_lab` | 80 (16) | Твёрдость таблетки, Н | 0.908 | 0.929 | **-0.021** | 5.35 | 4.87 | 6.48 | 93.8% | 16/1/0 | 2.89 |
| `liquisolid_tablets_zenodo` | `open_real_lab` | 80 (16) | Прочность на разрыв, МПа | 0.681 | 0.740 | **-0.060** | 0.10 | 0.09 | 0.14 | 93.8% | 16/1/0 | 2.89 |
| `liquisolid_tablets_zenodo` | `open_real_lab` | 80 (10) | Время распадаемости, мин | 0.951 | 0.965 | **-0.015** | 0.11 | 0.12 | 0.18 | 90.0% | 16/1/0 | 2.89 |
| `mab_excipients_viscosity_zenodo` | `open_real_lab` | 50 (10) | Динамическая вязкость, мПа·с | 0.557 | 0.583 | **-0.025** | 3.04 | 2.96 | 4.00 | 100.0% | 10/0/0 | 2.12 |
| `mab_excipients_viscosity_zenodo` | `open_real_lab` | 50 (8) | Мономерность (40 °C, 4 нед), % | 0.925 | 0.214 | **+0.711** | 0.40 | 1.72 | 0.56 | 100.0% | 10/0/0 | 2.12 |
| `oleogel_emulsions_zenodo` | `open_real_lab` | 50 (10) | Модуль упругости G' LVE, Па | -0.309 | -0.902 | **+0.593** | 13890.39 | 16490.51 | 21235.93 | 80.0% | 9/0/1 | 2.01 |
| `oleogel_emulsions_zenodo` | `open_real_lab` | 50 (10) | Модуль потерь G'' LVE, Па | -0.964 | -1.350 | **+0.386** | 5618.14 | 7288.97 | 8118.02 | 100.0% | 9/0/1 | 2.01 |
| `oleogel_emulsions_zenodo` | `open_real_lab` | 79 (16) | Модуль упругости G' LVE, Па | 0.823 | 0.350 | **+0.473** | 9085.28 | 19590.52 | 12781.14 | 100.0% | 15/0/1 | 2.06 |
| `oleogel_emulsions_zenodo` | `open_real_lab` | 79 (16) | Модуль потерь G'' LVE, Па | 0.793 | 0.298 | **+0.495** | 4584.25 | 9795.43 | 6220.86 | 100.0% | 15/0/1 | 2.06 |
| `surfactant_mixed_micelles_p2surf` | `open_real_lab` | 50 (10) | log10(ККМ, мкмоль/л) | 0.781 | 0.392 | **+0.389** | 0.48 | 0.80 | 0.57 | 90.0% | 9/1/0 | 1.02 |
| `surfactant_mixed_micelles_p2surf` | `open_real_lab` | 80 (16) | log10(ККМ, мкмоль/л) | 0.678 | 0.405 | **+0.273** | 0.48 | 0.64 | 0.57 | 87.5% | 12/4/0 | 1.03 |
| `surfactant_mixed_micelles_p2surf` | `open_real_lab` | 104 (21) | log10(ККМ, мкмоль/л) | 0.723 | 0.240 | **+0.483** | 0.42 | 0.69 | 0.50 | 90.5% | 16/4/1 | 1.04 |
| `npk_fertilizer_casebase_zenodo` | `open_real_lab` | 50 (10) | Индекс дефицита азота (Cond_N) | 0.462 | 0.310 | **+0.152** | 0.62 | 0.73 | 0.72 | 100.0% | 5/3/2 | 3.32 |
| `npk_fertilizer_casebase_zenodo` | `open_real_lab` | 50 (10) | Индекс дефицита фосфора (Cond_P) | 0.546 | 0.483 | **+0.063** | 0.68 | 0.72 | 0.70 | 90.0% | 5/3/2 | 3.32 |
| `npk_fertilizer_casebase_zenodo` | `open_real_lab` | 50 (10) | Индекс дефицита калия (Cond_K) | 0.721 | 0.637 | **+0.084** | 0.44 | 0.54 | 0.53 | 100.0% | 5/3/2 | 3.32 |
| `npk_fertilizer_casebase_zenodo` | `open_real_lab` | 80 (16) | Индекс дефицита азота (Cond_N) | 0.518 | 0.367 | **+0.151** | 0.43 | 0.52 | 0.55 | 100.0% | 16/0/0 | 3.43 |
| `npk_fertilizer_casebase_zenodo` | `open_real_lab` | 80 (16) | Индекс дефицита фосфора (Cond_P) | 0.591 | 0.497 | **+0.095** | 0.49 | 0.58 | 0.60 | 81.2% | 16/0/0 | 3.43 |
| `npk_fertilizer_casebase_zenodo` | `open_real_lab` | 80 (16) | Индекс дефицита калия (Cond_K) | 0.634 | 0.674 | **-0.040** | 0.41 | 0.40 | 0.55 | 87.5% | 16/0/0 | 3.43 |
| `npk_fertilizer_casebase_zenodo` | `open_real_lab` | 120 (24) | Индекс дефицита азота (Cond_N) | 0.520 | 0.380 | **+0.140** | 0.41 | 0.45 | 0.50 | 91.7% | 22/1/1 | 3.66 |
| `npk_fertilizer_casebase_zenodo` | `open_real_lab` | 120 (24) | Индекс дефицита фосфора (Cond_P) | 0.730 | 0.629 | **+0.101** | 0.39 | 0.48 | 0.49 | 95.8% | 22/1/1 | 3.66 |
| `npk_fertilizer_casebase_zenodo` | `open_real_lab` | 120 (24) | Индекс дефицита калия (Cond_K) | 0.772 | 0.682 | **+0.090** | 0.34 | 0.43 | 0.43 | 95.8% | 22/1/1 | 3.66 |
| `pp_compound_synthetic` | `synthetic_demo` | 43 (9) | Удар Шарпи, кДж/м2 | 0.882 | 0.888 | **-0.005** | 0.92 | 0.96 | 1.27 | 100.0% | 7/0/2 | 3.38 |
| `pp_compound_synthetic` | `synthetic_demo` | 43 (8) | ПТР, г/10мин | 0.859 | 0.873 | **-0.014** | 0.63 | 0.61 | 0.69 | 100.0% | 7/0/2 | 3.38 |
| `pp_compound_synthetic` | `synthetic_demo` | 43 (8) | Модуль изгиба, МПа | 0.969 | 0.968 | **+0.001** | 59.98 | 58.83 | 74.87 | 100.0% | 7/0/2 | 3.38 |

---

## 3. Многокритериальная Парето-оптимизация и экономия себестоимости

Запуск `ComputeBackend.run_optimize(n_candidates=8, alpha=0.10)` на демо-срезе каждого датасета относительно медианной исторической себестоимости выборки.

| Датасет | Provenance | N train | Медианная база, ₽/т | Лучший кандидат (₽/т) | Экономия, ₽/т (%) | ГОСТ PASS / 8 | max \|Σxᵢ−100%\| | Запр. пары | OOD (In/Bdr/High) | Время, с |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| `wbm_drilling_fluids_zenodo` | `open_real_lab` | 80 | 17 709 | `BM-WBM_-001`: 11 151 | 6 559 (+37.0%) | 5/8 | 0.00000% | 0 | 6/2/0 | 6.27 |
| `asphalt_binder_fatigue_zenodo` | `open_real_lab` | 80 | 4 426 | `BM-ASPH-001`: 4 419 (risk) | 7 (+0.2%) | 0/8 | 0.00000% | 0 | 7/1/0 | 4.63 |
| `oxide_glass_uci` | `open_real_lab` | 100 | 12 898 | `BM-OXID-005`: 12 118 | 780 (+6.0%) | 6/8 | 0.00000% | 0 | 4/4/0 | 2.33 |
| `concrete_compressive_uci` | `open_real_lab` | 80 | 3 225 | `BM-CONC-006`: 3 070 | 155 (+4.8%) | 3/8 | 0.00000% | 0 | 5/3/0 | 1.97 |
| `concrete_slump_uci` | `open_real_lab` | 103 | 3 277 | `BM-CONC-005`: 2 683 | 593 (+18.1%) | 5/8 | 0.00000% | 0 | 4/4/0 | 5.28 |
| `scm_microsilica_concrete_zenodo` | `open_real_lab` | 80 | 3 995 | `BM-SCM_-001`: 3 764 (risk) | 231 (+5.8%) | 0/8 | 0.00000% | 0 | 3/5/0 | 2.04 |
| `boxcrete_sustainable_meta` | `open_real_lab` | 80 | 2 544 | `BM-BOXC-001`: 2 507 | 37 (+1.4%) | 1/8 | 0.00000% | 0 | 7/1/0 | 3.25 |
| `liquisolid_tablets_zenodo` | `open_real_lab` | 80 | 1 626 147 | `BM-LIQU-001`: 1 243 430 | 382 717 (+23.5%) | 4/8 | 0.00000% | 0 | 0/0/8 | 3.70 |
| `mab_excipients_viscosity_zenodo` | `open_real_lab` | 58 | 30 276 319 | `BM-MAB_-004`: 26 449 163 | 3 827 156 (+12.6%) | 2/8 | 0.00000% | 0 | 3/5/0 | 2.86 |
| `oleogel_emulsions_zenodo` | `open_real_lab` | 79 | 137 040 | `BM-OLEO-003`: 95 760 | 41 280 (+30.1%) | 3/8 | 0.00000% | 0 | 2/6/0 | 2.91 |
| `surfactant_mixed_micelles_p2surf` | `open_real_lab` | 104 | 595 909 | `BM-SURF-001`: 277 580 | 318 329 (+53.4%) | 7/8 | 0.00000% | 0 | 7/1/0 | 1.72 |
| `npk_fertilizer_casebase_zenodo` | `open_real_lab` | 80 | 28 668 | `BM-NPK_-001`: 28 107 (risk) | 560 (+2.0%) | 0/8 | 0.00000% | 0 | 4/4/0 | 4.51 |
| `pp_compound_synthetic` | `synthetic_demo` | 43 | 150 194 | `BM-PP_C-001`: 151 460 (risk) | -1 266 (-0.8%) | 0/8 | 0.00000% | 0 | 5/2/1 | 4.40 |

---

## 4. Честные инженерные выводы по результатам прогона

1. **Ансамбль против линейного бейзлайна Ridge на реальных открытых данных:** в режиме 5-fold CV ансамбль `FormulationEnsembleRegressor` превзошёл `Ridge` по R² в **59 из 66** замеров на открытых лабораторных датасетах (в `time_split`: **42 из 66**).
   - Наибольший прирост точности над линейной моделью зафиксирован на `mab_excipients_viscosity_zenodo` (`Мономерность (40 °C, 4 нед), %`, N=50, `kfold`): **R² = 0.428** против Ridge **-0.076** (**Δ R² = +0.504**).
   - Наименьший/отрицательный перевес над Ridge на 5-fold CV наблюдался на `asphalt_binder_fatigue_zenodo` (`Усталостная долговечность log10(Nf)`, N=80): R² = 0.072 vs Ridge 0.165 (Δ R² = -0.093).
2. **Калибровка конформных интервалов MAPIE v1 (цель 90% при α = 0.10):** среднее наблюдаемое покрытие на открытых данных составило **92.6%** в `kfold` и **94.4%** в `time_split`.
   - На хронологическом hold-out зафиксированы кейсы просадки покрытия ниже 75%: `concrete_slump_uci`/Прочность при сжатии (28 сут), МПа N=50 (PICP 50.0%).
3. **Физические инварианты и Парето-оптимизация:** на всех 13 датасетах соблюдены жёсткий симплекс-баланс (`max |Σxᵢ − 100%| <= 0.001%`) и **0 нарушений запретных пар**. Строгий конформный критерий `ГОСТ PASS` выполнен у **36 из 104** кандидатов.
4. **Наблюдаемые ограничения на реальном шуме:** в отдельных срезах зафиксирован отрицательный R² (`boxcrete_sustainable_meta` time_split N=50 `Прочность при сжатии, МПа` (R²=-0.012), `oleogel_emulsions_zenodo` time_split N=50 `Модуль упругости G' LVE, Па` (R²=-0.309), `oleogel_emulsions_zenodo` time_split N=50 `Модуль потерь G'' LVE, Па` (R²=-0.964)). Для GPU-ускорения используйте `--backend colab_api` (`TabPFN v2 + BoTorch qNEHVI`).
