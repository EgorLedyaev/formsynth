import { useId, useMemo, useState } from "react";
import type {
  OptimizationCandidateOut,
  ParetoPointOut,
  TargetDirection,
} from "../api/types";
import { GoalComplianceBadge, OodStatusBadge } from "./StatusBadges";

export interface ParetoFrontChartProps {
  paretoPoints: readonly ParetoPointOut[];
  candidates: readonly OptimizationCandidateOut[];
  primaryPropertyName: string;
  primaryUnit?: string | null;
  primaryDirection?: TargetDirection | null;
  highlightedCandidateCode?: string | null;
  onHoverCandidate?: (candidateCode: string | null) => void;
  onSelectCandidate?: (candidateCode: string) => void;
}

interface LinearScale {
  min: number;
  max: number;
  ticks: number[];
  step: number;
}

interface EnrichedParetoPoint {
  point: ParetoPointOut;
  candidate: OptimizationCandidateOut | null;
  rank: number | null;
  key: string;
  isOnFrontier: boolean;
}

const MARGIN_TOP = 28;
const MARGIN_RIGHT = 36;
const MARGIN_BOTTOM = 58;
const MARGIN_LEFT = 76;
const PLOT_WIDTH = 620;
const PLOT_HEIGHT = 330;
const VIEWBOX_WIDTH = MARGIN_LEFT + PLOT_WIDTH + MARGIN_RIGHT;
const VIEWBOX_HEIGHT = MARGIN_TOP + PLOT_HEIGHT + MARGIN_BOTTOM;

function niceStep(roughStep: number): number {
  if (!Number.isFinite(roughStep) || roughStep <= 0) {
    return 1;
  }
  const exponent = Math.floor(Math.log10(roughStep));
  const fraction = roughStep / 10 ** exponent;
  let niceFraction = 1;
  if (fraction <= 1.2) {
    niceFraction = 1;
  } else if (fraction <= 2.4) {
    niceFraction = 2;
  } else if (fraction <= 3.5) {
    niceFraction = 2.5;
  } else if (fraction <= 6.5) {
    niceFraction = 5;
  } else {
    niceFraction = 10;
  }
  return niceFraction * 10 ** exponent;
}

function computeLinearScale(values: readonly number[], targetTicks: number): LinearScale {
  const finite = values.filter((v) => Number.isFinite(v));
  if (finite.length === 0) {
    return { min: 0, max: 1, ticks: [0, 0.25, 0.5, 0.75, 1], step: 0.25 };
  }

  let rawMin = Math.min(...finite);
  let rawMax = Math.max(...finite);
  const rawSpan = rawMax - rawMin;

  if (rawSpan < 1e-9) {
    const pad = Math.abs(rawMin) > 1e-6 ? Math.abs(rawMin) * 0.12 : 1;
    rawMin -= pad;
    rawMax += pad;
  } else {
    const pad = rawSpan * 0.1;
    rawMin -= pad;
    rawMax += pad;
  }

  const step = niceStep((rawMax - rawMin) / Math.max(2, targetTicks));
  const min = Math.floor(rawMin / step) * step;
  const max = Math.ceil(rawMax / step) * step;

  const ticks: number[] = [];
  const count = Math.min(12, Math.max(2, Math.round((max - min) / step)));
  for (let i = 0; i <= count; i += 1) {
    const val = min + i * step;
    if (val <= max + step * 1e-6) {
      ticks.push(Math.abs(val) < 1e-12 ? 0 : Number(val.toPrecision(10)));
    }
  }

  return {
    min,
    max: max > min ? max : min + 1,
    ticks,
    step,
  };
}

function formatCostTick(value: number): string {
  return Math.round(value).toLocaleString("ru-RU");
}

function formatRubPerTon(value: number): string {
  return `${Math.round(value).toLocaleString("ru-RU")} ₽/т`;
}

function formatPropTick(value: number, step: number): string {
  const absStep = Math.abs(step);
  let maxDecimals = 0;
  if (absStep < 0.01) {
    maxDecimals = 3;
  } else if (absStep < 0.1) {
    maxDecimals = 2;
  } else if (absStep < 1) {
    maxDecimals = 1;
  }
  return value.toLocaleString("ru-RU", {
    minimumFractionDigits: 0,
    maximumFractionDigits: maxDecimals,
  });
}

function formatNum(value: number | null, digits = 2): string {
  if (value === null || !Number.isFinite(value)) {
    return "—";
  }
  return value.toLocaleString("ru-RU", {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  });
}

function computeNonDominatedIds(
  points: readonly ParetoPointOut[],
  direction: TargetDirection | null,
): Set<string> {
  const candidatesOnly = points.filter((p) => !p.is_baseline);
  const minimizeY = direction === "minimize";
  const nonDominated = new Set<string>();

  for (let i = 0; i < candidatesOnly.length; i += 1) {
    const a = candidatesOnly[i];
    let dominated = false;
    for (let j = 0; j < candidatesOnly.length; j += 1) {
      if (i === j) {
        continue;
      }
      const b = candidatesOnly[j];
      const costBetterOrEq = b.cost_per_ton_rub <= a.cost_per_ton_rub + 1e-9;
      const costStrictlyBetter = b.cost_per_ton_rub < a.cost_per_ton_rub - 1e-9;
      const propBetterOrEq = minimizeY
        ? b.primary_property_value <= a.primary_property_value + 1e-9
        : b.primary_property_value >= a.primary_property_value - 1e-9;
      const propStrictlyBetter = minimizeY
        ? b.primary_property_value < a.primary_property_value - 1e-9
        : b.primary_property_value > a.primary_property_value + 1e-9;

      if (costBetterOrEq && propBetterOrEq && (costStrictlyBetter || propStrictlyBetter)) {
        dominated = true;
        break;
      }
    }
    if (!dominated) {
      nonDominated.add(a.candidate_id);
    }
  }

  return nonDominated;
}

export function ParetoFrontChart({
  paretoPoints,
  candidates,
  primaryPropertyName,
  primaryUnit = null,
  primaryDirection = null,
  highlightedCandidateCode = null,
  onHoverCandidate,
  onSelectCandidate,
}: ParetoFrontChartProps) {
  const clipPathId = useId();
  const [hoveredKey, setHoveredKey] = useState<string | null>(null);

  const candidateLookup = useMemo(() => {
    const map = new Map<string, OptimizationCandidateOut>();
    for (const c of candidates) {
      map.set(c.candidate_code, c);
      map.set(c.id, c);
    }
    return map;
  }, [candidates]);

  const effectivePropertyName = useMemo(() => {
    if (primaryPropertyName.trim().length > 0) {
      return primaryPropertyName;
    }
    const first = paretoPoints[0]?.primary_property_name;
    return first && first.trim().length > 0 ? first : "Ключевое свойство";
  }, [primaryPropertyName, paretoPoints]);

  const frontierIds = useMemo(
    () => computeNonDominatedIds(paretoPoints, primaryDirection),
    [paretoPoints, primaryDirection],
  );

  const enrichedPoints = useMemo<EnrichedParetoPoint[]>(() => {
    return paretoPoints.map((pt, idx) => {
      const matched = pt.is_baseline
        ? null
        : (candidateLookup.get(pt.candidate_id) ?? null);
      const key = pt.is_baseline
        ? `baseline-${pt.candidate_id}-${idx}`
        : matched?.candidate_code ?? pt.candidate_id;
      return {
        point: pt,
        candidate: matched,
        rank: matched?.rank ?? null,
        key,
        isOnFrontier: !pt.is_baseline && frontierIds.has(pt.candidate_id),
      };
    });
  }, [paretoPoints, candidateLookup, frontierIds]);

  const xScale = useMemo(
    () => computeLinearScale(paretoPoints.map((p) => p.cost_per_ton_rub), 5),
    [paretoPoints],
  );

  const yScale = useMemo(
    () => computeLinearScale(paretoPoints.map((p) => p.primary_property_value), 5),
    [paretoPoints],
  );

  const toX = (cost: number): number => {
    const ratio = (cost - xScale.min) / (xScale.max - xScale.min);
    return MARGIN_LEFT + ratio * PLOT_WIDTH;
  };

  const toY = (val: number): number => {
    const ratio = (val - yScale.min) / (yScale.max - yScale.min);
    return MARGIN_TOP + PLOT_HEIGHT - ratio * PLOT_HEIGHT;
  };

  const frontierSorted = useMemo(() => {
    const minimizeY = primaryDirection === "minimize";
    return enrichedPoints
      .filter((ep) => ep.isOnFrontier)
      .sort((a, b) => {
        const diffX = a.point.cost_per_ton_rub - b.point.cost_per_ton_rub;
        if (Math.abs(diffX) > 1e-6) {
          return diffX;
        }
        return minimizeY
          ? a.point.primary_property_value - b.point.primary_property_value
          : b.point.primary_property_value - a.point.primary_property_value;
      });
  }, [enrichedPoints, primaryDirection]);

  const frontierPolyline = useMemo(() => {
    return frontierSorted
      .map((ep) => `${toX(ep.point.cost_per_ton_rub)},${toY(ep.point.primary_property_value)}`)
      .join(" ");
  }, [frontierSorted, xScale, yScale]);

  const frontierStepPath = useMemo(() => {
    if (frontierSorted.length < 2) {
      return "";
    }
    const minimizeY = primaryDirection === "minimize";
    const parts: string[] = [];
    for (let i = 0; i < frontierSorted.length; i += 1) {
      const currX = toX(frontierSorted[i].point.cost_per_ton_rub);
      const currY = toY(frontierSorted[i].point.primary_property_value);
      if (i === 0) {
        parts.push(`M ${currX} ${currY}`);
      } else {
        const prevX = toX(frontierSorted[i - 1].point.cost_per_ton_rub);
        const prevY = toY(frontierSorted[i - 1].point.primary_property_value);
        if (minimizeY) {
          parts.push(`L ${currX} ${prevY} L ${currX} ${currY}`);
        } else {
          parts.push(`L ${prevX} ${currY} L ${currX} ${currY}`);
        }
      }
    }
    return parts.join(" ");
  }, [frontierSorted, primaryDirection, xScale, yScale]);

  const activeEnriched = useMemo<EnrichedParetoPoint | null>(() => {
    if (hoveredKey !== null) {
      return enrichedPoints.find((ep) => ep.key === hoveredKey) ?? null;
    }
    if (highlightedCandidateCode !== null) {
      return (
        enrichedPoints.find(
          (ep) =>
            !ep.point.is_baseline &&
            (ep.key === highlightedCandidateCode ||
              ep.point.candidate_id === highlightedCandidateCode),
        ) ?? null
      );
    }
    return null;
  }, [hoveredKey, highlightedCandidateCode, enrichedPoints]);

  const baselinePoints = useMemo(
    () => enrichedPoints.filter((ep) => ep.point.is_baseline),
    [enrichedPoints],
  );

  const orderedCandidatePoints = useMemo(() => {
    const oodPriority = {
      IN_DOMAIN: 0,
      BORDERLINE: 1,
      OOD_HIGH_RISK: 2,
    } as const;

    return enrichedPoints
      .filter((ep) => !ep.point.is_baseline)
      .sort((a, b) => {
        const aActive = activeEnriched?.key === a.key ? 1 : 0;
        const bActive = activeEnriched?.key === b.key ? 1 : 0;
        if (aActive !== bActive) {
          return aActive - bActive;
        }
        const aFront = a.isOnFrontier ? 1 : 0;
        const bFront = b.isOnFrontier ? 1 : 0;
        if (aFront !== bFront) {
          return aFront - bFront;
        }
        return oodPriority[a.point.ood_status] - oodPriority[b.point.ood_status];
      });
  }, [enrichedPoints, activeEnriched]);

  if (paretoPoints.length === 0) {
    return (
      <div className="empty-state">
        Нет точек Парето-фронта для текущего запуска оптимизации.
      </div>
    );
  }

  const tooltipAnchor =
    activeEnriched !== null
      ? {
          leftPct: (toX(activeEnriched.point.cost_per_ton_rub) / VIEWBOX_WIDTH) * 100,
          topPct: (toY(activeEnriched.point.primary_property_value) / VIEWBOX_HEIGHT) * 100,
          alignRight:
            toX(activeEnriched.point.cost_per_ton_rub) > MARGIN_LEFT + PLOT_WIDTH * 0.56,
          placeBelow:
            toY(activeEnriched.point.primary_property_value) <
            MARGIN_TOP + PLOT_HEIGHT * 0.38,
        }
      : null;

  const yAxisTitle = primaryUnit
    ? `${effectivePropertyName} (${primaryUnit})`
    : effectivePropertyName;

  const directionHint =
    primaryDirection === "minimize"
      ? "Оптимум: меньше себестоимость, меньше свойство (влево-вниз)"
      : "Оптимум: меньше себестоимость, выше свойство (влево-вверх)";

  const activePred =
    activeEnriched?.candidate?.predictions[effectivePropertyName] ?? null;
  const activeCompliance =
    activeEnriched?.candidate?.compliance[effectivePropertyName] ?? null;

  return (
    <div className="pareto-chart-wrap">
      <div className="parity-chart-head">
        <div>
          <h3 className="parity-chart-title">
            Парето-фронт: Ключевое свойство против Себестоимости сырья (₽/т)
          </h3>
          <p className="panel-subtitle">
            Ось Y: {yAxisTitle} · {directionHint}
          </p>
        </div>

        <div className="chip-group">
          <span className="chip chip-mono">
            Кандидатов: {orderedCandidatePoints.length}
          </span>
          <span className="chip chip-mono chip-accent">
            На Парето-фронте: {frontierSorted.length}
          </span>
          {baselinePoints.length > 0 && (
            <span className="chip chip-mono">
              База: {formatRubPerTon(baselinePoints[0].point.cost_per_ton_rub)}
            </span>
          )}
        </div>
      </div>

      <div className="pareto-chart-stage">
        <svg
          className="pareto-chart-svg"
          viewBox={`0 0 ${VIEWBOX_WIDTH} ${VIEWBOX_HEIGHT}`}
          role="img"
          aria-label={`Парето-фронт: ${yAxisTitle} против себестоимости сырья (руб/т), кандидатов ${orderedCandidatePoints.length}`}
        >
          <defs>
            <clipPath id={clipPathId}>
              <rect
                x={MARGIN_LEFT}
                y={MARGIN_TOP}
                width={PLOT_WIDTH}
                height={PLOT_HEIGHT}
              />
            </clipPath>
          </defs>

          {/* Plot frame */}
          <rect
            x={MARGIN_LEFT}
            y={MARGIN_TOP}
            width={PLOT_WIDTH}
            height={PLOT_HEIGHT}
            fill="#fcfdfe"
            stroke="#d8dde6"
            strokeWidth={1}
          />

          {/* X-axis gridlines & ticks */}
          {xScale.ticks.map((tick) => {
            const x = toX(tick);
            return (
              <g key={`xtick-${tick}`}>
                <line
                  x1={x}
                  y1={MARGIN_TOP}
                  x2={x}
                  y2={MARGIN_TOP + PLOT_HEIGHT}
                  stroke="#e7ebf1"
                  strokeWidth={1}
                />
                <line
                  x1={x}
                  y1={MARGIN_TOP + PLOT_HEIGHT}
                  x2={x}
                  y2={MARGIN_TOP + PLOT_HEIGHT + 5}
                  stroke="#94a3b8"
                  strokeWidth={1}
                />
                <text
                  x={x}
                  y={MARGIN_TOP + PLOT_HEIGHT + 19}
                  textAnchor="middle"
                  className="parity-tick-label"
                >
                  {formatCostTick(tick)}
                </text>
              </g>
            );
          })}

          {/* Y-axis gridlines & ticks */}
          {yScale.ticks.map((tick) => {
            const y = toY(tick);
            return (
              <g key={`ytick-${tick}`}>
                <line
                  x1={MARGIN_LEFT}
                  y1={y}
                  x2={MARGIN_LEFT + PLOT_WIDTH}
                  y2={y}
                  stroke="#e7ebf1"
                  strokeWidth={1}
                />
                <line
                  x1={MARGIN_LEFT - 5}
                  y1={y}
                  x2={MARGIN_LEFT}
                  y2={y}
                  stroke="#94a3b8"
                  strokeWidth={1}
                />
                <text
                  x={MARGIN_LEFT - 9}
                  y={y + 4}
                  textAnchor="end"
                  className="parity-tick-label"
                >
                  {formatPropTick(tick, yScale.step)}
                </text>
              </g>
            );
          })}

          {/* Clipped frontier & baseline crosshairs */}
          <g clipPath={`url(#${clipPathId})`}>
            {/* Baseline dashed crosshairs */}
            {baselinePoints.map((bp) => {
              const bx = toX(bp.point.cost_per_ton_rub);
              const by = toY(bp.point.primary_property_value);
              return (
                <g key={`crosshair-${bp.key}`}>
                  <line
                    x1={bx}
                    y1={MARGIN_TOP}
                    x2={bx}
                    y2={MARGIN_TOP + PLOT_HEIGHT}
                    stroke="#434e61"
                    strokeWidth={1.25}
                    strokeDasharray="5 4"
                    opacity={0.75}
                  />
                  <line
                    x1={MARGIN_LEFT}
                    y1={by}
                    x2={MARGIN_LEFT + PLOT_WIDTH}
                    y2={by}
                    stroke="#434e61"
                    strokeWidth={1.25}
                    strokeDasharray="5 4"
                    opacity={0.75}
                  />
                </g>
              );
            })}

            {/* Step envelope guide */}
            {frontierStepPath.length > 0 && (
              <path
                d={frontierStepPath}
                fill="none"
                stroke="#93c5fd"
                strokeWidth={1.25}
                strokeDasharray="3 3"
              />
            )}

            {/* Connecting Pareto frontier polyline */}
            {frontierSorted.length >= 2 && (
              <polyline
                points={frontierPolyline}
                fill="none"
                stroke="#1d4ed8"
                strokeWidth={2}
                strokeLinejoin="round"
                strokeLinecap="round"
                opacity={0.88}
              />
            )}
          </g>

          {/* Baseline markers + pill label */}
          {baselinePoints.map((bp) => {
            const bx = toX(bp.point.cost_per_ton_rub);
            const by = toY(bp.point.primary_property_value);
            const isActive = activeEnriched?.key === bp.key;
            const placeLeft = bx > MARGIN_LEFT + PLOT_WIDTH * 0.62;
            const placeBelow = by < MARGIN_TOP + 34;
            const labelOffsetX = placeLeft ? -136 : 12;
            const labelOffsetY = placeBelow ? 10 : -26;

            return (
              <g
                key={bp.key}
                transform={`translate(${bx}, ${by})`}
                className="parity-point-group"
                tabIndex={0}
                role="button"
                aria-label={`Базовая рецептура ${bp.point.candidate_id}: себестоимость ${formatRubPerTon(bp.point.cost_per_ton_rub)}, ${effectivePropertyName} ${formatNum(bp.point.primary_property_value, 2)}`}
                onMouseEnter={() => {
                  setHoveredKey(bp.key);
                  onHoverCandidate?.(null);
                }}
                onMouseLeave={() => {
                  setHoveredKey(null);
                }}
                onFocus={() => {
                  setHoveredKey(bp.key);
                  onHoverCandidate?.(null);
                }}
                onBlur={() => {
                  setHoveredKey(null);
                }}
              >
                <circle r={13} fill="transparent" />
                {isActive && (
                  <circle
                    r={13}
                    fill="#141923"
                    fillOpacity={0.12}
                    stroke="#141923"
                    strokeWidth={1.25}
                  />
                )}
                <polygon
                  points={isActive ? "0,-9 9,0 0,9 -9,0" : "0,-7.5 7.5,0 0,7.5 -7.5,0"}
                  fill="#141923"
                  stroke="#ffffff"
                  strokeWidth={1.6}
                />
                <circle r={2.2} fill="#ffffff" />

                <g transform={`translate(${labelOffsetX}, ${labelOffsetY})`}>
                  <rect
                    x={0}
                    y={0}
                    width={124}
                    height={19}
                    rx={3}
                    fill="#141923"
                    fillOpacity={0.92}
                  />
                  <text
                    x={62}
                    y={13}
                    textAnchor="middle"
                    className="pareto-baseline-label"
                  >
                    Базовая рецептура
                  </text>
                </g>
              </g>
            );
          })}

          {/* Recommended candidates (color + shape + rank) */}
          {orderedCandidatePoints.map((ep) => {
            const cx = toX(ep.point.cost_per_ton_rub);
            const cy = toY(ep.point.primary_property_value);
            const isActive = activeEnriched?.key === ep.key;
            const labelLeft = cx > MARGIN_LEFT + PLOT_WIDTH - 48;
            const rankText = ep.rank !== null ? `#${ep.rank}` : ep.point.candidate_id;

            return (
              <g
                key={ep.key}
                transform={`translate(${cx}, ${cy})`}
                className="parity-point-group"
                tabIndex={0}
                role="button"
                aria-label={`Кандидат ${rankText} (${ep.point.candidate_id}): себестоимость ${formatRubPerTon(ep.point.cost_per_ton_rub)}, ${effectivePropertyName} ${formatNum(ep.point.primary_property_value, 2)}, статус OOD ${ep.point.ood_status}`}
                onMouseEnter={() => {
                  setHoveredKey(ep.key);
                  onHoverCandidate?.(ep.key);
                }}
                onMouseLeave={() => {
                  setHoveredKey(null);
                  onHoverCandidate?.(null);
                }}
                onFocus={() => {
                  setHoveredKey(ep.key);
                  onHoverCandidate?.(ep.key);
                }}
                onBlur={() => {
                  setHoveredKey(null);
                  onHoverCandidate?.(null);
                }}
                onClick={() => {
                  setHoveredKey(ep.key);
                  onSelectCandidate?.(ep.key);
                }}
                onKeyDown={(e) => {
                  if (e.key === "Enter" || e.key === " ") {
                    e.preventDefault();
                    onSelectCandidate?.(ep.key);
                  }
                }}
              >
                {/* Hit target */}
                <circle r={12} fill="transparent" />

                {/* Active highlight halo */}
                {isActive && (
                  <circle
                    r={12.5}
                    fill="#1d4ed8"
                    fillOpacity={0.14}
                    stroke="#1d4ed8"
                    strokeWidth={1.4}
                  />
                )}

                {/* Subtle frontier halo for non-dominated points */}
                {ep.isOnFrontier && !isActive && (
                  <circle
                    r={8.5}
                    fill="none"
                    stroke="#1d4ed8"
                    strokeOpacity={0.35}
                    strokeWidth={1.2}
                  />
                )}

                {/* OOD double-encoded marker */}
                {ep.point.ood_status === "IN_DOMAIN" && (
                  <circle
                    r={isActive ? 6.4 : 5.3}
                    fill="#1d4ed8"
                    stroke="#ffffff"
                    strokeWidth={1.5}
                  />
                )}

                {ep.point.ood_status === "BORDERLINE" && (
                  <g>
                    <polygon
                      points={
                        isActive
                          ? "0,-7.8 7.8,0 0,7.8 -7.8,0"
                          : "0,-6.4 6.4,0 0,6.4 -6.4,0"
                      }
                      fill="#f59e0b"
                      stroke="#92400e"
                      strokeWidth={1.4}
                    />
                    <circle r={1.8} fill="#fffbeb" />
                  </g>
                )}

                {ep.point.ood_status === "OOD_HIGH_RISK" && (
                  <g>
                    <rect
                      x={isActive ? -6 : -5}
                      y={isActive ? -6 : -5}
                      width={isActive ? 12 : 10}
                      height={isActive ? 12 : 10}
                      rx={1}
                      fill="#dc2626"
                      stroke="#7f1d1d"
                      strokeWidth={1.3}
                    />
                    <line
                      x1={-2.8}
                      y1={-2.8}
                      x2={2.8}
                      y2={2.8}
                      stroke="#ffffff"
                      strokeWidth={1.35}
                    />
                    <line
                      x1={2.8}
                      y1={-2.8}
                      x2={-2.8}
                      y2={2.8}
                      stroke="#ffffff"
                      strokeWidth={1.35}
                    />
                  </g>
                )}

                {/* Rank tag directly beside marker */}
                <text
                  x={labelLeft ? -10 : 10}
                  y={-7}
                  textAnchor={labelLeft ? "end" : "start"}
                  className={`pareto-rank-label ${isActive ? "is-active" : ""}`}
                >
                  {rankText}
                </text>
              </g>
            );
          })}

          {/* Axis Titles */}
          <text
            x={MARGIN_LEFT + PLOT_WIDTH / 2}
            y={VIEWBOX_HEIGHT - 12}
            textAnchor="middle"
            className="parity-axis-label"
          >
            Себестоимость сырья (₽/т)
          </text>

          <text
            x={19}
            y={MARGIN_TOP + PLOT_HEIGHT / 2}
            textAnchor="middle"
            transform={`rotate(-90 19 ${MARGIN_TOP + PLOT_HEIGHT / 2})`}
            className="parity-axis-label"
          >
            {yAxisTitle}
          </text>
        </svg>

        {/* Interactive Tooltip */}
        {activeEnriched !== null && tooltipAnchor !== null && (
          <div
            className={`parity-tooltip ${tooltipAnchor.alignRight ? "is-left" : "is-right"} ${
              tooltipAnchor.placeBelow ? "is-below" : "is-above"
            }`}
            style={{
              left: `${tooltipAnchor.leftPct}%`,
              top: `${tooltipAnchor.topPct}%`,
            }}
            role="status"
            aria-live="polite"
          >
            <div className="parity-tooltip-head">
              <span className="mono" style={{ fontWeight: 600 }}>
                {activeEnriched.point.candidate_id}
              </span>
              {activeEnriched.point.is_baseline ? (
                <span className="chip">Базовая рецептура</span>
              ) : (
                <span className="chip chip-mono chip-accent">
                  {activeEnriched.rank !== null ? `Ранг #${activeEnriched.rank}` : "Кандидат"}
                </span>
              )}
            </div>

            <dl className="parity-tooltip-dl">
              <dt>Себестоимость</dt>
              <dd className="mono" style={{ fontWeight: 600 }}>
                {formatRubPerTon(activeEnriched.point.cost_per_ton_rub)}
              </dd>

              {activeEnriched.candidate !== null &&
                activeEnriched.candidate.savings_rub_per_ton !== null && (
                  <>
                    <dt>Экономия</dt>
                    <dd
                      className="mono"
                      style={{
                        color:
                          activeEnriched.candidate.savings_rub_per_ton >= 0
                            ? "var(--pass-text)"
                            : "var(--err-text)",
                        fontWeight: 600,
                      }}
                    >
                      {activeEnriched.candidate.savings_rub_per_ton >= 0 ? "−" : "+"}
                      {formatRubPerTon(
                        Math.abs(activeEnriched.candidate.savings_rub_per_ton),
                      )}
                      {activeEnriched.candidate.savings_pct !== null
                        ? ` (${activeEnriched.candidate.savings_pct >= 0 ? "−" : "+"}${Math.abs(activeEnriched.candidate.savings_pct).toFixed(1)}%)`
                        : ""}
                    </dd>
                  </>
                )}

              <dt>{effectivePropertyName}</dt>
              <dd className="mono">
                {formatNum(activeEnriched.point.primary_property_value, 2)}
                {primaryUnit ? ` ${primaryUnit}` : ""}
                {activePred !== null && (
                  <span className="parity-tooltip-interval">
                    [{formatNum(activePred.y_low, 2)}; {formatNum(activePred.y_high, 2)}]
                  </span>
                )}
              </dd>

              {activeCompliance !== null && (
                <>
                  <dt>Допуск ГОСТ/ТУ</dt>
                  <dd>
                    <GoalComplianceBadge status={activeCompliance} />
                  </dd>
                </>
              )}

              <dt>OOD статус</dt>
              <dd className="parity-tooltip-ood">
                <OodStatusBadge status={activeEnriched.point.ood_status} />
                {activeEnriched.candidate !== null && (
                  <span
                    className="mono"
                    style={{ fontSize: 11, color: "var(--ink-muted)" }}
                  >
                    d = {formatNum(activeEnriched.candidate.ood_distance, 2)}
                  </span>
                )}
              </dd>
            </dl>
          </div>
        )}
      </div>

      {/* Inline Legend */}
      <div className="parity-legend" aria-label="Условные обозначения Парето-фронта">
        <div className="parity-legend-item">
          <svg width="16" height="16" viewBox="0 0 16 16" aria-hidden="true">
            <polygon
              points="8,1.5 14.5,8 8,14.5 1.5,8"
              fill="#141923"
              stroke="#ffffff"
              strokeWidth="1.2"
            />
            <circle cx="8" cy="8" r="1.8" fill="#ffffff" />
          </svg>
          <span>Базовая рецептура</span>
        </div>

        <div className="parity-legend-item">
          <svg width="22" height="16" viewBox="0 0 22 16" aria-hidden="true">
            <line
              x1="2"
              y1="12"
              x2="11"
              y2="6"
              stroke="#1d4ed8"
              strokeWidth="2"
            />
            <line
              x1="11"
              y1="6"
              x2="20"
              y2="4"
              stroke="#1d4ed8"
              strokeWidth="2"
            />
          </svg>
          <span>Линия Парето-фронта</span>
        </div>

        <div className="parity-legend-item">
          <svg width="16" height="16" viewBox="0 0 16 16" aria-hidden="true">
            <circle
              cx="8"
              cy="8"
              r="4.8"
              fill="#1d4ed8"
              stroke="#ffffff"
              strokeWidth="1.3"
            />
          </svg>
          <span>IN_DOMAIN</span>
        </div>

        <div className="parity-legend-item">
          <svg width="16" height="16" viewBox="0 0 16 16" aria-hidden="true">
            <polygon
              points="8,2 14,8 8,14 2,8"
              fill="#f59e0b"
              stroke="#92400e"
              strokeWidth="1.3"
            />
            <circle cx="8" cy="8" r="1.6" fill="#fffbeb" />
          </svg>
          <span>BORDERLINE</span>
        </div>

        <div className="parity-legend-item">
          <svg width="16" height="16" viewBox="0 0 16 16" aria-hidden="true">
            <rect
              x="3.2"
              y="3.2"
              width="9.6"
              height="9.6"
              rx="1"
              fill="#dc2626"
              stroke="#7f1d1d"
              strokeWidth="1.2"
            />
            <line
              x1="5.6"
              y1="5.6"
              x2="10.4"
              y2="10.4"
              stroke="#ffffff"
              strokeWidth="1.3"
            />
            <line
              x1="10.4"
              y1="5.6"
              x2="5.6"
              y2="10.4"
              stroke="#ffffff"
              strokeWidth="1.3"
            />
          </svg>
          <span>OOD_HIGH_RISK</span>
        </div>
      </div>
    </div>
  );
}
