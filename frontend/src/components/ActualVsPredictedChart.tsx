import { useId, useMemo, useState } from "react";
import type { RetrotestMetricOut, RetrotestPointOut } from "../api/types";
import { OodStatusBadge } from "./StatusBadges";

export interface ActualVsPredictedChartProps {
  propertyName: string;
  points: readonly RetrotestPointOut[];
  alpha: number;
  metric?: RetrotestMetricOut | null;
  highlightedRowIndex?: number | null;
  onSelectPoint?: (point: RetrotestPointOut | null) => void;
}

type PointCategory = "nominal" | "borderline" | "critical";

const MARGIN_TOP = 24;
const MARGIN_RIGHT = 28;
const MARGIN_BOTTOM = 56;
const MARGIN_LEFT = 68;
const PLOT_SIZE = 420;
const VIEWBOX_WIDTH = MARGIN_LEFT + PLOT_SIZE + MARGIN_RIGHT;
const VIEWBOX_HEIGHT = MARGIN_TOP + PLOT_SIZE + MARGIN_BOTTOM;

function classifyPoint(point: RetrotestPointOut): PointCategory {
  if (point.ood_status === "OOD_HIGH_RISK" || !point.inside_interval) {
    return "critical";
  }
  if (point.ood_status === "BORDERLINE") {
    return "borderline";
  }
  return "nominal";
}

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

function computeSharedScale(points: readonly RetrotestPointOut[]): {
  min: number;
  max: number;
  ticks: number[];
} {
  if (points.length === 0) {
    return { min: 0, max: 1, ticks: [0, 0.25, 0.5, 0.75, 1] };
  }

  let rawMin = Number.POSITIVE_INFINITY;
  let rawMax = Number.NEGATIVE_INFINITY;

  for (const pt of points) {
    const candidates = [pt.y_true, pt.y_hat, pt.y_low, pt.y_high];
    for (const value of candidates) {
      if (Number.isFinite(value)) {
        if (value < rawMin) {
          rawMin = value;
        }
        if (value > rawMax) {
          rawMax = value;
        }
      }
    }
  }

  if (!Number.isFinite(rawMin) || !Number.isFinite(rawMax)) {
    return { min: 0, max: 1, ticks: [0, 0.25, 0.5, 0.75, 1] };
  }

  const rawSpan = rawMax - rawMin;
  if (rawSpan < 1e-9) {
    const pad = Math.abs(rawMin) > 1e-6 ? Math.abs(rawMin) * 0.15 : 1;
    rawMin -= pad;
    rawMax += pad;
  } else {
    const pad = rawSpan * 0.06;
    rawMin -= pad;
    rawMax += pad;
  }

  const step = niceStep((rawMax - rawMin) / 5);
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

  return { min, max: max > min ? max : min + 1, ticks };
}

function formatTick(value: number, step: number): string {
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

function formatNum(value: number | null, digits = 3): string {
  if (value === null || !Number.isFinite(value)) {
    return "—";
  }
  return value.toLocaleString("ru-RU", {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  });
}

function formatShortDate(raw: string | null): string {
  if (!raw) {
    return "Дата не указана";
  }
  const parsed = new Date(raw);
  if (Number.isNaN(parsed.getTime())) {
    return raw;
  }
  return parsed.toLocaleDateString("ru-RU", {
    day: "2-digit",
    month: "2-digit",
    year: "numeric",
  });
}

export function ActualVsPredictedChart({
  propertyName,
  points,
  alpha,
  metric = null,
  highlightedRowIndex = null,
  onSelectPoint,
}: ActualVsPredictedChartProps) {
  const clipPathId = useId();
  const [hoveredPoint, setHoveredPoint] = useState<RetrotestPointOut | null>(null);

  const confidencePct = Math.round((1 - alpha) * 100);

  const scale = useMemo(() => computeSharedScale(points), [points]);
  const tickStep = useMemo(() => {
    if (scale.ticks.length >= 2) {
      return scale.ticks[1] - scale.ticks[0];
    }
    return 1;
  }, [scale.ticks]);

  const toX = (val: number): number => {
    const ratio = (val - scale.min) / (scale.max - scale.min);
    return MARGIN_LEFT + ratio * PLOT_SIZE;
  };

  const toY = (val: number): number => {
    const ratio = (val - scale.min) / (scale.max - scale.min);
    return MARGIN_TOP + PLOT_SIZE - ratio * PLOT_SIZE;
  };

  const activePoint = useMemo(() => {
    if (hoveredPoint !== null) {
      return hoveredPoint;
    }
    if (highlightedRowIndex !== null) {
      return points.find((pt) => pt.row_index === highlightedRowIndex) ?? null;
    }
    return null;
  }, [hoveredPoint, highlightedRowIndex, points]);

  const orderedPoints = useMemo(() => {
    const priority: Record<PointCategory, number> = {
      nominal: 0,
      borderline: 1,
      critical: 2,
    };
    return [...points].sort((a, b) => {
      const aActive = activePoint?.row_index === a.row_index ? 1 : 0;
      const bActive = activePoint?.row_index === b.row_index ? 1 : 0;
      if (aActive !== bActive) {
        return aActive - bActive;
      }
      return priority[classifyPoint(a)] - priority[classifyPoint(b)];
    });
  }, [points, activePoint]);

  if (points.length === 0) {
    return (
      <div className="empty-state">
        Нет оценочных точек для свойства «{propertyName}».
      </div>
    );
  }

  const parityX1 = toX(scale.min);
  const parityY1 = toY(scale.min);
  const parityX2 = toX(scale.max);
  const parityY2 = toY(scale.max);

  const tooltipAnchor =
    activePoint !== null
      ? {
          leftPct: (toX(activePoint.y_true) / VIEWBOX_WIDTH) * 100,
          topPct: (toY(activePoint.y_hat) / VIEWBOX_HEIGHT) * 100,
          alignRight: toX(activePoint.y_true) > MARGIN_LEFT + PLOT_SIZE * 0.56,
          placeBelow: toY(activePoint.y_hat) < MARGIN_TOP + PLOT_SIZE * 0.36,
        }
      : null;

  const insideCount = points.filter((p) => p.inside_interval).length;

  return (
    <div className="parity-chart-wrap">
      <div className="parity-chart-head">
        <div>
          <h3 className="parity-chart-title">
            Факт против Прогноза · {propertyName}
          </h3>
          <p className="panel-subtitle">
            Равномасштабная диаграмма паритета с конформными интервалами MAPIE ({confidencePct}%)
          </p>
        </div>

        <div className="chip-group">
          <span className="chip chip-mono">Точек: {points.length}</span>
          <span className="chip chip-mono chip-accent">
            В ИД: {insideCount}/{points.length} (
            {((insideCount / points.length) * 100).toFixed(1)}%)
          </span>
          {metric !== null && (
            <span className="chip chip-mono">R² = {formatNum(metric.r2, 3)}</span>
          )}
        </div>
      </div>

      <div className="parity-chart-stage">
        <svg
          className="parity-chart-svg"
          viewBox={`0 0 ${VIEWBOX_WIDTH} ${VIEWBOX_HEIGHT}`}
          role="img"
          aria-label={`Диаграмма паритета Факт против Прогноза для свойства ${propertyName}, ${points.length} точек`}
        >
          <defs>
            <clipPath id={clipPathId}>
              <rect
                x={MARGIN_LEFT}
                y={MARGIN_TOP}
                width={PLOT_SIZE}
                height={PLOT_SIZE}
              />
            </clipPath>
          </defs>

          {/* Plot canvas */}
          <rect
            x={MARGIN_LEFT}
            y={MARGIN_TOP}
            width={PLOT_SIZE}
            height={PLOT_SIZE}
            fill="#fcfdfe"
            stroke="#d8dde6"
            strokeWidth={1}
          />

          {/* Gridlines & tick labels */}
          {scale.ticks.map((tick) => {
            const x = toX(tick);
            const y = toY(tick);
            const label = formatTick(tick, tickStep);
            return (
              <g key={`tick-${tick}`}>
                <line
                  x1={x}
                  y1={MARGIN_TOP}
                  x2={x}
                  y2={MARGIN_TOP + PLOT_SIZE}
                  stroke="#e7ebf1"
                  strokeWidth={1}
                />
                <line
                  x1={MARGIN_LEFT}
                  y1={y}
                  x2={MARGIN_LEFT + PLOT_SIZE}
                  y2={y}
                  stroke="#e7ebf1"
                  strokeWidth={1}
                />
                <line
                  x1={x}
                  y1={MARGIN_TOP + PLOT_SIZE}
                  x2={x}
                  y2={MARGIN_TOP + PLOT_SIZE + 5}
                  stroke="#94a3b8"
                  strokeWidth={1}
                />
                <text
                  x={x}
                  y={MARGIN_TOP + PLOT_SIZE + 19}
                  textAnchor="middle"
                  className="parity-tick-label"
                >
                  {label}
                </text>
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
                  {label}
                </text>
              </g>
            );
          })}

          {/* Parity line y = x */}
          <line
            x1={parityX1}
            y1={parityY1}
            x2={parityX2}
            y2={parityY2}
            stroke="#667387"
            strokeWidth={1.5}
            strokeDasharray="6 4"
          />
          <g transform={`translate(${MARGIN_LEFT + PLOT_SIZE - 44}, ${MARGIN_TOP + 18})`}>
            <rect
              x={-18}
              y={-11}
              width={36}
              height={17}
              rx={3}
              fill="#ffffff"
              fillOpacity={0.92}
              stroke="#d8dde6"
              strokeWidth={1}
            />
            <text
              x={0}
              y={1}
              textAnchor="middle"
              className="parity-line-label"
            >
              y = x
            </text>
          </g>

          {/* Clipped error bars */}
          <g clipPath={`url(#${clipPathId})`}>
            {orderedPoints.map((pt) => {
              const cx = toX(pt.y_true);
              const yLow = toY(pt.y_low);
              const yHigh = toY(pt.y_high);
              const category = classifyPoint(pt);
              const isActive = activePoint?.row_index === pt.row_index;

              let barStroke = "#94a3b8";
              if (category === "critical") {
                barStroke = "#dc2626";
              } else if (category === "borderline") {
                barStroke = "#d97706";
              } else if (isActive) {
                barStroke = "#1d4ed8";
              }

              const capHalf = isActive ? 5 : 3.5;

              return (
                <g
                  key={`eb-${pt.row_index}-${pt.batch_code}`}
                  opacity={isActive ? 0.95 : 0.6}
                >
                  <line
                    x1={cx}
                    y1={yHigh}
                    x2={cx}
                    y2={yLow}
                    stroke={barStroke}
                    strokeWidth={isActive ? 2 : 1.25}
                  />
                  <line
                    x1={cx - capHalf}
                    y1={yHigh}
                    x2={cx + capHalf}
                    y2={yHigh}
                    stroke={barStroke}
                    strokeWidth={isActive ? 1.8 : 1.15}
                  />
                  <line
                    x1={cx - capHalf}
                    y1={yLow}
                    x2={cx + capHalf}
                    y2={yLow}
                    stroke={barStroke}
                    strokeWidth={isActive ? 1.8 : 1.15}
                  />
                </g>
              );
            })}
          </g>

          {/* Data markers (double encoding: color + shape) */}
          {orderedPoints.map((pt) => {
            const cx = toX(pt.y_true);
            const cy = toY(pt.y_hat);
            const category = classifyPoint(pt);
            const isActive = activePoint?.row_index === pt.row_index;

            return (
              <g
                key={`pt-${pt.row_index}-${pt.batch_code}`}
                transform={`translate(${cx}, ${cy})`}
                className="parity-point-group"
                tabIndex={0}
                role="button"
                aria-label={`Замес ${pt.batch_code}: факт ${formatNum(pt.y_true, 2)}, прогноз ${formatNum(pt.y_hat, 2)}, интервал от ${formatNum(pt.y_low, 2)} до ${formatNum(pt.y_high, 2)}`}
                onMouseEnter={() => {
                  setHoveredPoint(pt);
                  onSelectPoint?.(pt);
                }}
                onMouseLeave={() => {
                  setHoveredPoint(null);
                  onSelectPoint?.(null);
                }}
                onFocus={() => {
                  setHoveredPoint(pt);
                  onSelectPoint?.(pt);
                }}
                onBlur={() => {
                  setHoveredPoint(null);
                  onSelectPoint?.(null);
                }}
                onClick={() => {
                  setHoveredPoint(pt);
                  onSelectPoint?.(pt);
                }}
              >
                {/* Invisible hit area for ergonomic hovering */}
                <circle r={11} fill="transparent" />

                {/* Active halo */}
                {isActive && (
                  <circle
                    r={11.5}
                    fill="#1d4ed8"
                    fillOpacity={0.12}
                    stroke="#1d4ed8"
                    strokeWidth={1.25}
                  />
                )}

                {/* Censored measurement dashed outer ring */}
                {pt.is_censored && (
                  <circle
                    r={9}
                    fill="none"
                    stroke="#141923"
                    strokeWidth={1.3}
                    strokeDasharray="2.6 2"
                  />
                )}

                {/* Category marker */}
                {category === "nominal" && (
                  <circle
                    r={isActive ? 5.6 : 4.6}
                    fill="#1d4ed8"
                    stroke="#ffffff"
                    strokeWidth={1.35}
                  />
                )}

                {category === "borderline" && (
                  <g>
                    <polygon
                      points={
                        isActive
                          ? "0,-7 7,0 0,7 -7,0"
                          : "0,-5.8 5.8,0 0,5.8 -5.8,0"
                      }
                      fill="#f59e0b"
                      stroke="#92400e"
                      strokeWidth={1.4}
                    />
                    <circle r={1.8} fill="#fffbeb" />
                  </g>
                )}

                {category === "critical" && (
                  <g>
                    <rect
                      x={isActive ? -5.5 : -4.6}
                      y={isActive ? -5.5 : -4.6}
                      width={isActive ? 11 : 9.2}
                      height={isActive ? 11 : 9.2}
                      rx={1}
                      fill="#dc2626"
                      stroke="#7f1d1d"
                      strokeWidth={1.3}
                    />
                    <line
                      x1={-2.6}
                      y1={-2.6}
                      x2={2.6}
                      y2={2.6}
                      stroke="#ffffff"
                      strokeWidth={1.35}
                    />
                    <line
                      x1={2.6}
                      y1={-2.6}
                      x2={-2.6}
                      y2={2.6}
                      stroke="#ffffff"
                      strokeWidth={1.35}
                    />
                  </g>
                )}
              </g>
            );
          })}

          {/* Axis labels */}
          <text
            x={MARGIN_LEFT + PLOT_SIZE / 2}
            y={VIEWBOX_HEIGHT - 12}
            textAnchor="middle"
            className="parity-axis-label"
          >
            Факт (лаборатория)
          </text>

          <text
            x={18}
            y={MARGIN_TOP + PLOT_SIZE / 2}
            textAnchor="middle"
            transform={`rotate(-90 18 ${MARGIN_TOP + PLOT_SIZE / 2})`}
            className="parity-axis-label"
          >
            Прогноз модели (MAPIE {confidencePct}%)
          </text>
        </svg>

        {activePoint !== null && tooltipAnchor !== null && (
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
                {activePoint.batch_code}
              </span>
              <span className="parity-tooltip-date">
                {formatShortDate(activePoint.experiment_date)}
              </span>
            </div>

            <dl className="parity-tooltip-dl">
              <dt>Факт</dt>
              <dd className="mono">{formatNum(activePoint.y_true, 3)}</dd>

              <dt>Прогноз</dt>
              <dd className="mono">
                {formatNum(activePoint.y_hat, 3)}{" "}
                <span className="parity-tooltip-interval">
                  [{formatNum(activePoint.y_low, 3)}; {formatNum(activePoint.y_high, 3)}]
                </span>
              </dd>

              <dt>Ошибка</dt>
              <dd className="mono">
                ±{formatNum(activePoint.abs_error, 3)}
                {activePoint.rel_error_pct !== null
                  ? ` (${activePoint.rel_error_pct.toFixed(1)}%)`
                  : ""}
              </dd>

              <dt>Покрытие MAPIE</dt>
              <dd>
                <span
                  className={`chip ${
                    activePoint.inside_interval ? "chip-pass" : "chip-err"
                  }`}
                >
                  {activePoint.inside_interval ? "Да" : "Нет"}
                </span>
              </dd>

              <dt>OOD статус</dt>
              <dd className="parity-tooltip-ood">
                {activePoint.ood_status !== null ? (
                  <OodStatusBadge status={activePoint.ood_status} />
                ) : (
                  <span className="chip">н/д</span>
                )}
                {activePoint.ood_distance !== null && (
                  <span className="mono" style={{ fontSize: 11, color: "var(--ink-muted)" }}>
                    d = {formatNum(activePoint.ood_distance, 3)}
                  </span>
                )}
              </dd>
            </dl>

            {activePoint.is_censored && (
              <div className="parity-tooltip-censored">
                <span className="chip chip-warn">Цензурированное измерение</span>
              </div>
            )}
          </div>
        )}
      </div>

      {/* Inline legend */}
      <div className="parity-legend" aria-label="Условные обозначения диаграммы">
        <div className="parity-legend-item">
          <svg width="16" height="16" viewBox="0 0 16 16" aria-hidden="true">
            <circle cx="8" cy="8" r="4.6" fill="#1d4ed8" stroke="#ffffff" strokeWidth="1.2" />
          </svg>
          <span>В ИД и IN_DOMAIN</span>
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
          <span>BORDERLINE (граница области)</span>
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
            <line x1="5.6" y1="5.6" x2="10.4" y2="10.4" stroke="#ffffff" strokeWidth="1.3" />
            <line x1="10.4" y1="5.6" x2="5.6" y2="10.4" stroke="#ffffff" strokeWidth="1.3" />
          </svg>
          <span>OOD_HIGH_RISK или вне ИД</span>
        </div>

        <div className="parity-legend-item">
          <svg width="16" height="16" viewBox="0 0 16 16" aria-hidden="true">
            <circle
              cx="8"
              cy="8"
              r="6.2"
              fill="none"
              stroke="#141923"
              strokeWidth="1.3"
              strokeDasharray="2.6 2"
            />
            <circle cx="8" cy="8" r="2.5" fill="#667387" />
          </svg>
          <span>Цензурированное измерение</span>
        </div>

        <div className="parity-legend-item">
          <svg width="16" height="16" viewBox="0 0 16 16" aria-hidden="true">
            <line x1="8" y1="2.5" x2="8" y2="13.5" stroke="#64748b" strokeWidth="1.4" />
            <line x1="4.5" y1="2.5" x2="11.5" y2="2.5" stroke="#64748b" strokeWidth="1.4" />
            <line x1="4.5" y1="13.5" x2="11.5" y2="13.5" stroke="#64748b" strokeWidth="1.4" />
          </svg>
          <span>MAPIE {confidencePct}% интервал</span>
        </div>

        <div className="parity-legend-item">
          <svg width="20" height="16" viewBox="0 0 20 16" aria-hidden="true">
            <line
              x1="2"
              y1="13"
              x2="18"
              y2="3"
              stroke="#667387"
              strokeWidth="1.5"
              strokeDasharray="4 3"
            />
          </svg>
          <span>Паритет y = x</span>
        </div>
      </div>
    </div>
  );
}
