import { useEffect, useMemo, useState } from "react";

interface FeatureContributionBarsProps {
  contributionsByTarget: Record<string, Record<string, number>> | undefined;
  ingredientNameMap: Map<string, string>;
  defaultTarget?: string;
}

function formatSigned(val: number): string {
  const sign = val > 0.0005 ? "+" : val < -0.0005 ? "−" : "";
  return `${sign}${Math.abs(val).toLocaleString("ru-RU", {
    minimumFractionDigits: 2,
    maximumFractionDigits: 2,
  })}`;
}

export function FeatureContributionBars({
  contributionsByTarget,
  ingredientNameMap,
  defaultTarget,
}: FeatureContributionBarsProps) {
  const targetNames = useMemo(
    () => Object.keys(contributionsByTarget ?? {}),
    [contributionsByTarget],
  );
  const [selectedTarget, setSelectedTarget] = useState<string>(
    defaultTarget && targetNames.includes(defaultTarget)
      ? defaultTarget
      : (targetNames[0] ?? ""),
  );

  useEffect(() => {
    if (targetNames.length === 0) {
      setSelectedTarget("");
      return;
    }
    setSelectedTarget((prev) => {
      if (prev && targetNames.includes(prev)) {
        return prev;
      }
      if (defaultTarget && targetNames.includes(defaultTarget)) {
        return defaultTarget;
      }
      return targetNames[0];
    });
  }, [targetNames, defaultTarget]);

  const rows = useMemo(() => {
    const map = contributionsByTarget?.[selectedTarget];
    if (!map) {
      return [];
    }
    return Object.entries(map)
      .map(([code, val]) => ({
        code,
        name: ingredientNameMap.get(code) ?? code,
        value: Number.isFinite(val) ? val : 0,
      }))
      .sort((a, b) => Math.abs(b.value) - Math.abs(a.value));
  }, [contributionsByTarget, selectedTarget, ingredientNameMap]);

  const maxAbs = useMemo(() => {
    let best = 0;
    for (const r of rows) {
      if (Math.abs(r.value) > best) {
        best = Math.abs(r.value);
      }
    }
    return best;
  }, [rows]);

  if (targetNames.length === 0 || rows.length === 0) {
    return null;
  }

  return (
    <div className="inspector-section">
      <div className="inspector-section-title">
        <span>Вклад компонентов к базе</span>
        {targetNames.length > 1 ? (
          <select
            aria-label="Свойство для анализа вклада"
            className="select select-sm select-auto"
            style={{ minWidth: 165, maxWidth: 240 }}
            value={selectedTarget}
            onChange={(e) => setSelectedTarget(e.target.value)}
          >
            {targetNames.map((t) => (
              <option key={t} value={t}>
                {t}
              </option>
            ))}
          </select>
        ) : (
          <span className="muted" style={{ fontWeight: 400 }}>
            {selectedTarget}
          </span>
        )}
      </div>

      <div className="surface surface-body">
        {maxAbs <= 1e-6 ? (
          <div className="muted" style={{ fontSize: 12.5 }}>
            Состав совпадает с базовой рецептурой — сдвиг по свойству равен 0.
          </div>
        ) : (
          <div className="contrib-list">
            {rows
              .filter((r) => Math.abs(r.value) > 1e-4)
              .slice(0, 10)
              .map((row) => {
                const widthPct = Math.min(50, (Math.abs(row.value) / maxAbs) * 50);
                const isPos = row.value >= 0;
                return (
                  <div
                    key={row.code}
                    className="contrib-row"
                    title={`${row.name} (${row.code}): ${formatSigned(row.value)}`}
                  >
                    <span className="contrib-name">{row.name}</span>
                    <div className="contrib-track" aria-hidden="true">
                      <div className="contrib-midline" />
                      <div
                        className={`contrib-bar ${isPos ? "is-pos" : "is-neg"}`}
                        style={{ width: `${widthPct.toFixed(1)}%` }}
                      />
                    </div>
                    <span
                      className={`num mono ${
                        row.value > 0.0005
                          ? "delta-pos"
                          : row.value < -0.0005
                            ? "delta-neg"
                            : "delta-zero"
                      }`}
                      style={{ textAlign: "right" }}
                    >
                      {formatSigned(row.value)}
                    </span>
                  </div>
                );
              })}
          </div>
        )}
      </div>
    </div>
  );
}
