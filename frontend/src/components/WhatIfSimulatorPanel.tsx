import { useEffect, useMemo, useRef, useState } from "react";
import { ApiError, apiClient } from "../api/client";
import type {
  BatchOut,
  IngredientOut,
  ProjectOut,
  TargetSpecOut,
  WhatIfPredictResponse,
} from "../api/types";
import { FeatureContributionBars } from "./FeatureContributionBars";
import { OodStatusBadge, WhatIfComplianceBadge } from "./StatusBadges";

export interface WhatIfSeed {
  label: string;
  shares: Record<string, number>;
  processParams: Record<string, number>;
  nonce: number;
}

interface WhatIfSimulatorPanelProps {
  project: ProjectOut;
  ingredients: IngredientOut[];
  batches: BatchOut[];
  targets: TargetSpecOut[];
  baselineBatch: BatchOut | null;
  ingredientNameMap: Map<string, string>;
  externalSeed: WhatIfSeed | null;
  onClose: () => void;
}

function formatNum(value: number | null | undefined, digits = 2): string {
  if (value === null || value === undefined || !Number.isFinite(value)) {
    return "—";
  }
  return value.toLocaleString("ru-RU", {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  });
}

function buildBaselineState(
  ingredients: IngredientOut[],
  baselineBatch: BatchOut | null,
  allBatches: BatchOut[],
): { shares: Record<string, number>; proc: Record<string, number> } {
  const shares: Record<string, number> = {};
  for (const ing of ingredients) {
    shares[ing.canonical_code] = 0;
  }
  if (baselineBatch) {
    for (const bi of baselineBatch.ingredients) {
      shares[bi.canonical_code] = Number(bi.effective_share_pct.toFixed(2));
    }
  } else if (ingredients.length > 0) {
    const equal = Number((100 / ingredients.length).toFixed(2));
    for (const ing of ingredients) {
      shares[ing.canonical_code] = equal;
    }
  }

  const proc: Record<string, number> = {};
  const procNames = new Set<string>();
  for (const b of allBatches) {
    for (const bp of b.process_params) {
      procNames.add(bp.name);
    }
  }
  for (const pName of procNames) {
    const fromBase = baselineBatch?.process_params.find(
      (bp) => bp.name === pName && !bp.is_missing && bp.value !== null,
    );
    if (fromBase && fromBase.value !== null) {
      proc[pName] = Number(fromBase.value.toFixed(2));
      continue;
    }
    const vals = allBatches
      .flatMap((b) => b.process_params)
      .filter((bp) => bp.name === pName && !bp.is_missing && bp.value !== null)
      .map((bp) => bp.value as number)
      .sort((a, b) => a - b);
    proc[pName] = vals.length > 0 ? Number(vals[Math.floor(vals.length / 2)].toFixed(2)) : 0;
  }

  return { shares, proc };
}

export function WhatIfSimulatorPanel({
  project,
  ingredients,
  batches,
  targets,
  baselineBatch,
  ingredientNameMap,
  externalSeed,
  onClose,
}: WhatIfSimulatorPanelProps) {
  const initialState = useMemo(
    () => buildBaselineState(ingredients, baselineBatch, batches),
    [ingredients, baselineBatch, batches],
  );

  const [shares, setShares] = useState<Record<string, number>>(initialState.shares);
  const [procParams, setProcParams] = useState<Record<string, number>>(initialState.proc);
  const [seedLabel, setSeedLabel] = useState<string>(
    baselineBatch ? `База (${baselineBatch.batch_code})` : "Исходный состав",
  );
  const [prediction, setPrediction] = useState<WhatIfPredictResponse | null>(null);
  const [predicting, setPredicting] = useState<boolean>(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const requestSeqRef = useRef<number>(0);

  // Sync external seed when user clicks "Открыть в симуляторе" from Candidate Inspector
  useEffect(() => {
    if (!externalSeed) {
      return;
    }
    const nextShares: Record<string, number> = {};
    for (const ing of ingredients) {
      nextShares[ing.canonical_code] = Number(
        (externalSeed.shares[ing.canonical_code] ?? 0).toFixed(2),
      );
    }
    setShares(nextShares);
    setProcParams((prev) => ({ ...prev, ...externalSeed.processParams }));
    setSeedLabel(externalSeed.label);
  }, [externalSeed, ingredients]);

  // Process parameter min/max ranges observed across historical batches
  const procBounds = useMemo(() => {
    const map = new Map<string, { min: number; max: number; unit: string | null }>();
    for (const b of batches) {
      for (const bp of b.process_params) {
        if (bp.is_missing || bp.value === null || !Number.isFinite(bp.value)) {
          continue;
        }
        const cur = map.get(bp.name);
        if (!cur) {
          map.set(bp.name, { min: bp.value, max: bp.value, unit: bp.unit });
        } else {
          cur.min = Math.min(cur.min, bp.value);
          cur.max = Math.max(cur.max, bp.value);
        }
      }
    }
    return map;
  }, [batches]);

  const targetSpecMap = useMemo(() => {
    const map = new Map<string, TargetSpecOut>();
    for (const t of targets) {
      map.set(t.property_name, t);
    }
    return map;
  }, [targets]);

  const totalSum = useMemo(() => {
    let s = 0;
    for (const val of Object.values(shares)) {
      if (Number.isFinite(val)) {
        s += val;
      }
    }
    return s;
  }, [shares]);

  const sumOk = Math.abs(totalSum - 100) <= project.mass_balance_epsilon;

  function handleLoadBaseline(): void {
    const base = buildBaselineState(ingredients, baselineBatch, batches);
    setShares(base.shares);
    setProcParams(base.proc);
    setSeedLabel(
      baselineBatch ? `База (${baselineBatch.batch_code})` : "Исходный состав",
    );
  }

  function handleNormalize(): void {
    if (totalSum <= 1e-6) {
      return;
    }
    const entries = Object.entries(shares);
    const next: Record<string, number> = {};
    let running = 0;
    entries.forEach(([code, val], idx) => {
      if (idx === entries.length - 1) {
        next[code] = Math.max(0, Number((100 - running).toFixed(2)));
      } else {
        const scaled = Number(((val / totalSum) * 100).toFixed(2));
        next[code] = scaled;
        running += scaled;
      }
    });
    setShares(next);
  }

  // Debounced (250 ms) live call to /optimizations/predict-single
  useEffect(() => {
    if (ingredients.length === 0) {
      return;
    }
    const seq = requestSeqRef.current + 1;
    requestSeqRef.current = seq;
    const timer = window.setTimeout(() => {
      setPredicting(true);
      setErrorMsg(null);
      void apiClient
        .predictSingleFormulation(project.id, {
          ingredient_shares: shares,
          process_params: procParams,
          baseline_batch_id: baselineBatch?.id ?? null,
          alpha: 0.1,
        })
        .then((res) => {
          if (requestSeqRef.current === seq) {
            setPrediction(res);
          }
        })
        .catch((err: unknown) => {
          if (requestSeqRef.current === seq) {
            setErrorMsg(
              err instanceof ApiError
                ? err.detail
                : "Не удалось рассчитать прогноз «Что если».",
            );
          }
        })
        .finally(() => {
          if (requestSeqRef.current === seq) {
            setPredicting(false);
          }
        });
    }, 250);

    return () => window.clearTimeout(timer);
  }, [project.id, shares, procParams, baselineBatch?.id, ingredients.length]);

  const procEntries = Object.entries(procParams);

  return (
    <section className="surface" aria-label="Симулятор Что если">
      <div className="surface-header">
        <div className="inline-row">
          <h2>Симулятор «Что если»</h2>
          <span className="count-muted">{seedLabel}</span>
          <span
            className={`status-tag mono ${sumOk ? "is-ok" : "is-err"}`}
            title={`Допуск баланса масс ±${project.mass_balance_epsilon}%`}
          >
            Сумма: {formatNum(totalSum, 2)}%
          </span>
        </div>

        <div className="inline-row">
          <button
            type="button"
            className="btn-secondary btn-xs"
            onClick={handleLoadBaseline}
          >
            Загрузить из базовой
          </button>
          <button
            type="button"
            className="btn-secondary btn-xs"
            disabled={totalSum <= 1e-6 || Math.abs(totalSum - 100) < 0.005}
            onClick={handleNormalize}
          >
            Нормализовать к 100%
          </button>
          <button
            type="button"
            className="btn-ghost btn-xs"
            onClick={onClose}
          >
            Свернуть
          </button>
        </div>
      </div>

      <div className="surface-body whatif-grid">
        {/* LEFT: Interactive Sliders */}
        <div className="stack-sm">
          <div className="inspector-section-title">
            <span>Доли компонентов, %</span>
            <span className="muted" style={{ fontWeight: 400 }}>
              границы min–max
            </span>
          </div>
          <div className="surface surface-body" style={{ padding: "6px 12px" }}>
            {ingredients.map((ing) => {
              const val = shares[ing.canonical_code] ?? 0;
              const sliderMax = Math.max(ing.max_pct, val, 1);
              return (
                <div key={ing.id} className="whatif-slider-row">
                  <div style={{ minWidth: 0 }}>
                    <div
                      className="cell-primary"
                      style={{
                        overflow: "hidden",
                        textOverflow: "ellipsis",
                        whiteSpace: "nowrap",
                      }}
                      title={`${ing.canonical_name} (${ing.canonical_code})`}
                    >
                      {ing.canonical_name}
                    </div>
                    <div className="cell-sub mono">
                      {ing.canonical_code} · {formatNum(ing.min_pct, 1)}–
                      {formatNum(ing.max_pct, 1)}%
                    </div>
                  </div>
                  <input
                    type="range"
                    className="whatif-range"
                    aria-label={`Доля ${ing.canonical_code}, %`}
                    min={0}
                    max={sliderMax}
                    step={0.5}
                    value={val}
                    onChange={(e) => {
                      const nextVal = Number(e.target.value);
                      setShares((prev) => ({
                        ...prev,
                        [ing.canonical_code]: Number.isFinite(nextVal) ? nextVal : 0,
                      }));
                    }}
                  />
                  <input
                    type="number"
                    className="input input-sm mono"
                    min={0}
                    max={100}
                    step={0.5}
                    value={val}
                    onChange={(e) => {
                      const parsed = Number(e.target.value);
                      setShares((prev) => ({
                        ...prev,
                        [ing.canonical_code]:
                          Number.isFinite(parsed) && parsed >= 0 ? parsed : 0,
                      }));
                    }}
                  />
                </div>
              );
            })}
          </div>

          {procEntries.length > 0 && (
            <>
              <div className="inspector-section-title" style={{ marginTop: 4 }}>
                <span>Технологические параметры</span>
              </div>
              <div className="surface surface-body" style={{ padding: "6px 12px" }}>
                {procEntries.map(([pName, pVal]) => {
                  const b = procBounds.get(pName);
                  const lo = b ? Math.min(b.min, pVal) : 0;
                  const hi = b ? Math.max(b.max, pVal, lo + 1) : Math.max(pVal * 2, 100);
                  const step = hi - lo <= 10 ? 0.1 : 1;
                  return (
                    <div key={pName} className="whatif-slider-row">
                      <div style={{ minWidth: 0 }}>
                        <div className="cell-primary">{pName}</div>
                        {b?.unit && <div className="cell-sub">{b.unit}</div>}
                      </div>
                      <input
                        type="range"
                        className="whatif-range"
                        aria-label={pName}
                        min={lo}
                        max={hi}
                        step={step}
                        value={pVal}
                        onChange={(e) => {
                          const v = Number(e.target.value);
                          setProcParams((prev) => ({
                            ...prev,
                            [pName]: Number.isFinite(v) ? v : 0,
                          }));
                        }}
                      />
                      <input
                        type="number"
                        className="input input-sm mono"
                        step={step}
                        value={pVal}
                        onChange={(e) => {
                          const v = Number(e.target.value);
                          setProcParams((prev) => ({
                            ...prev,
                            [pName]: Number.isFinite(v) ? v : 0,
                          }));
                        }}
                      />
                    </div>
                  );
                })}
              </div>
            </>
          )}
        </div>

        {/* RIGHT: Live Prediction, Cost, OOD, Violations & Contributions */}
        <div className="stack-sm">
          {errorMsg !== null && (
            <div className="banner banner-err" role="alert">
              <span>{errorMsg}</span>
            </div>
          )}

          {prediction !== null && (
            <>
              <div className="trust-strip" style={{ padding: "8px 12px" }}>
                <div className="trust-metrics" style={{ gap: 14 }}>
                  <div className="trust-metric">
                    <span className="trust-label">Себестоимость</span>
                    <span className="trust-value">
                      {Math.round(prediction.cost_per_ton_rub).toLocaleString("ru-RU")} ₽/т
                    </span>
                  </div>
                  {prediction.savings_vs_baseline_rub !== null && (
                    <>
                      <div className="trust-divider" aria-hidden="true" />
                      <div className="trust-metric">
                        <span className="trust-label">К базе</span>
                        <span
                          className={`trust-value ${
                            prediction.savings_vs_baseline_rub > 0
                              ? "delta-pos"
                              : prediction.savings_vs_baseline_rub < 0
                                ? "delta-neg"
                                : ""
                          }`}
                        >
                          {prediction.savings_vs_baseline_rub > 0
                            ? "−"
                            : prediction.savings_vs_baseline_rub < 0
                              ? "+"
                              : ""}
                          {Math.round(
                            Math.abs(prediction.savings_vs_baseline_rub),
                          ).toLocaleString("ru-RU")}{" "}
                          ₽/т
                          {prediction.savings_pct !== null &&
                          prediction.savings_pct !== undefined
                            ? ` (${prediction.savings_pct > 0 ? "−" : "+"}${Math.abs(
                                prediction.savings_pct,
                              ).toFixed(1)}%)`
                            : ""}
                        </span>
                      </div>
                    </>
                  )}
                  <div className="trust-divider" aria-hidden="true" />
                  <div className="trust-metric">
                    <span className="trust-label" title="Зона применимости модели">
                      Зона
                    </span>
                    <OodStatusBadge status={prediction.ood_status} />
                  </div>
                </div>
                {predicting && (
                  <span className="muted" style={{ fontSize: 11.5 }}>
                    Пересчёт…
                  </span>
                )}
              </div>

              {prediction.constraint_violations.length > 0 && (
                <div className="banner banner-warn">
                  <span>
                    Нарушения ограничений ({prediction.constraint_violations.length}):{" "}
                    {prediction.constraint_violations.slice(0, 3).join("; ")}
                  </span>
                </div>
              )}

              <div className="surface">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Показатель</th>
                      <th className="num">Прогноз</th>
                      <th className="num">Интервал 90%</th>
                      <th>ГОСТ/ТУ</th>
                    </tr>
                  </thead>
                  <tbody>
                    {Object.entries(prediction.predictions).map(([propName, item]) => {
                      const spec = targetSpecMap.get(propName);
                      return (
                        <tr key={propName}>
                          <td>
                            <div className="cell-primary">{propName}</div>
                            {spec?.unit && (
                              <div className="cell-sub">{spec.unit}</div>
                            )}
                          </td>
                          <td className="num mono cell-primary">
                            {formatNum(item.y_hat, 2)}
                          </td>
                          <td className="num mono muted">
                            [{formatNum(item.y_low, 2)}; {formatNum(item.y_high, 2)}]
                          </td>
                          <td>
                            <WhatIfComplianceBadge status={item.status} />
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>

              <FeatureContributionBars
                contributionsByTarget={prediction.feature_contributions}
                ingredientNameMap={ingredientNameMap}
              />
            </>
          )}

          {prediction === null && errorMsg === null && (
            <div className="empty-inline">
              {predicting
                ? "Подготовка модели и расчёт прогноза…"
                : "Измените доли компонентов для мгновенного прогноза."}
            </div>
          )}
        </div>
      </div>
    </section>
  );
}
