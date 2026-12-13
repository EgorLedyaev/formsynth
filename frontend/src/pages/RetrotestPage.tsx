import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { ApiError, apiClient } from "../api/client";
import type {
  ProjectOut,
  RetrotestMetricOut,
  RetrotestPointOut,
  RetrotestRunDetailOut,
  RetrotestRunSummaryOut,
  SplitMode,
} from "../api/types";
import { ActualVsPredictedChart } from "../components/ActualVsPredictedChart";
import {
  ComputeBackendBadge,
  JobStatusBadge,
  OodStatusBadge,
} from "../components/StatusBadges";

interface RetrotestPageProps {
  project: ProjectOut;
  onJobsUpdated: () => Promise<void>;
}

interface ConfidenceOption {
  alpha: number;
  label: string;
}

const CONFIDENCE_OPTIONS: readonly ConfidenceOption[] = [
  { alpha: 0.1, label: "90% (α = 0.10)" },
  { alpha: 0.2, label: "80% (α = 0.20)" },
  { alpha: 0.05, label: "95% (α = 0.05)" },
] as const;

const MODE_LABELS: Record<SplitMode, string> = {
  kfold: "K-Fold (5 фолдов)",
  time_split: "Time-Split (80/20)",
};

function formatNumber(value: number | null, digits = 3): string {
  if (value === null || !Number.isFinite(value)) {
    return "—";
  }
  return value.toLocaleString("ru-RU", {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  });
}

function formatPercent(ratio: number | null, digits = 1): string {
  if (ratio === null || !Number.isFinite(ratio)) {
    return "—";
  }
  return `${(ratio * 100).toLocaleString("ru-RU", {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  })}%`;
}

function formatDeltaR2(delta: number): string {
  const sign = delta >= 0 ? "+" : "−";
  return `${sign}${Math.abs(delta).toLocaleString("ru-RU", {
    minimumFractionDigits: 3,
    maximumFractionDigits: 3,
  })}`;
}

function formatDateTime(iso: string): string {
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) {
    return iso;
  }
  return date.toLocaleString("ru-RU", {
    day: "2-digit",
    month: "2-digit",
    year: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
  });
}

function formatShortDate(raw: string | null): string {
  if (!raw) {
    return "—";
  }
  const date = new Date(raw);
  if (Number.isNaN(date.getTime())) {
    return raw;
  }
  return date.toLocaleDateString("ru-RU", {
    day: "2-digit",
    month: "2-digit",
    year: "numeric",
  });
}

function runStatusShort(status: RetrotestRunSummaryOut["status"]): string {
  if (status === "SUCCEEDED") {
    return "Готов";
  }
  if (status === "RUNNING") {
    return "Выполняется";
  }
  if (status === "PENDING") {
    return "В очереди";
  }
  return "Ошибка";
}

function getPicpTone(picp: number, nominal: number): "is-pass" | "is-warn" | "is-err" {
  const diff = Math.abs(picp - nominal);
  if (diff <= 0.07) {
    return "is-pass";
  }
  if (diff <= 0.14) {
    return "is-warn";
  }
  return "is-err";
}

function collectPropertyNames(run: RetrotestRunDetailOut | null): string[] {
  if (run === null) {
    return [];
  }
  const seen = new Set<string>();
  const ordered: string[] = [];

  for (const name of run.target_names) {
    if (!seen.has(name)) {
      seen.add(name);
      ordered.push(name);
    }
  }
  for (const metric of run.metrics) {
    if (!seen.has(metric.property_name)) {
      seen.add(metric.property_name);
      ordered.push(metric.property_name);
    }
  }
  for (const key of Object.keys(run.predictions)) {
    if (!seen.has(key)) {
      seen.add(key);
      ordered.push(key);
    }
  }
  return ordered;
}

export function RetrotestPage({ project, onJobsUpdated }: RetrotestPageProps) {
  const [mode, setMode] = useState<SplitMode>("kfold");
  const [alpha, setAlpha] = useState<number>(0.1);
  const [excludeMassBalanceErrors, setExcludeMassBalanceErrors] = useState<boolean>(false);

  const [runs, setRuns] = useState<RetrotestRunSummaryOut[]>([]);
  const [selectedRunId, setSelectedRunId] = useState<string | null>(null);
  const [activeRun, setActiveRun] = useState<RetrotestRunDetailOut | null>(null);
  const [selectedProperty, setSelectedProperty] = useState<string>("");
  const [highlightedRowIndex, setHighlightedRowIndex] = useState<number | null>(null);

  const [loadingRuns, setLoadingRuns] = useState<boolean>(true);
  const [loadingDetail, setLoadingDetail] = useState<boolean>(false);
  const [startingRun, setStartingRun] = useState<boolean>(false);
  const [exportingFormat, setExportingFormat] = useState<"xlsx" | "pdf" | null>(null);

  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [infoMessage, setInfoMessage] = useState<string | null>(null);

  const detailReqSeqRef = useRef<number>(0);

  const loadRunDetail = useCallback(
    async (
      runId: string,
      silent = false,
      rethrow = false,
    ): Promise<RetrotestRunDetailOut | null> => {
      const seq = detailReqSeqRef.current + 1;
      detailReqSeqRef.current = seq;
      if (!silent) {
        setLoadingDetail(true);
      }
      try {
        const detail = await apiClient.getRetrotest(project.id, runId);
        if (detailReqSeqRef.current !== seq) {
          return null;
        }
        setActiveRun(detail);
        setRuns((prev) =>
          prev.map((item) =>
            item.id === detail.id
              ? {
                  id: detail.id,
                  project_id: detail.project_id,
                  job_id: detail.job_id,
                  mode: detail.mode,
                  alpha: detail.alpha,
                  n_splits: detail.n_splits,
                  compute_backend: detail.compute_backend,
                  actual_engine: detail.actual_engine,
                  model_version: detail.model_version,
                  status: detail.status,
                  n_batches_used: detail.n_batches_used,
                  n_excluded_batches: detail.n_excluded_batches,
                  target_names: detail.target_names,
                  metrics: detail.metrics,
                  error_message: detail.error_message,
                  created_at: detail.created_at,
                  updated_at: detail.updated_at,
                }
              : item,
          ),
        );
        return detail;
      } catch (err: unknown) {
        if (rethrow) {
          throw err;
        }
        if (!silent) {
          if (err instanceof ApiError) {
            setErrorMessage(err.detail);
          } else {
            setErrorMessage("Не удалось загрузить детали прогона ретро-теста.");
          }
        }
        return null;
      } finally {
        if (!silent && detailReqSeqRef.current === seq) {
          setLoadingDetail(false);
        }
      }
    },
    [project.id],
  );

  const loadRunsHistory = useCallback(
    async (preferredRunId?: string | null): Promise<void> => {
      setLoadingRuns(true);
      try {
        const list = await apiClient.listRetrotests(project.id);
        setRuns(list);

        const targetId =
          preferredRunId && list.some((r) => r.id === preferredRunId)
            ? preferredRunId
            : list[0]?.id ?? null;

        setSelectedRunId(targetId);
        if (targetId !== null) {
          await loadRunDetail(targetId);
        } else {
          setActiveRun(null);
        }
      } catch (err: unknown) {
        if (err instanceof ApiError) {
          setErrorMessage(err.detail);
        } else {
          setErrorMessage("Не удалось загрузить историю слепых ретро-тестов.");
        }
      } finally {
        setLoadingRuns(false);
      }
    },
    [project.id, loadRunDetail],
  );

  useEffect(() => {
    setErrorMessage(null);
    setInfoMessage(null);
    setRuns([]);
    setSelectedRunId(null);
    setActiveRun(null);
    setSelectedProperty("");
    setHighlightedRowIndex(null);
    void loadRunsHistory();
  }, [project.id, loadRunsHistory]);

  const propertyNames = useMemo(() => collectPropertyNames(activeRun), [activeRun]);

  useEffect(() => {
    if (propertyNames.length === 0) {
      setSelectedProperty("");
      return;
    }
    setSelectedProperty((prev) =>
      prev && propertyNames.includes(prev) ? prev : propertyNames[0],
    );
    setHighlightedRowIndex(null);
  }, [propertyNames]);

  const activeRunId = activeRun?.id ?? null;
  const activeRunStatus = activeRun?.status ?? null;

  useEffect(() => {
    if (
      activeRunId === null ||
      (activeRunStatus !== "PENDING" && activeRunStatus !== "RUNNING")
    ) {
      return;
    }

    let cancelled = false;
    let consecutiveFailures = 0;

    const timerId = window.setInterval(() => {
      void (async () => {
        try {
          const updated = await loadRunDetail(activeRunId, true, true);
          if (cancelled) {
            return;
          }
          consecutiveFailures = 0;
          void onJobsUpdated();
          if (
            updated !== null &&
            (updated.status === "SUCCEEDED" || updated.status === "FAILED")
          ) {
            window.clearInterval(timerId);
            try {
              const refreshedList = await apiClient.listRetrotests(project.id);
              if (!cancelled) {
                setRuns(refreshedList);
              }
            } catch {
              // Keep existing list on transient error
            }
            if (!cancelled) {
              if (updated.status === "SUCCEEDED") {
                setInfoMessage(
                  `Слепой ретро-тест завершён (${updated.n_batches_used} замесов, ${updated.metrics.length} свойств).`,
                );
                setErrorMessage(null);
              } else {
                setErrorMessage(
                  updated.error_message ??
                    "Выполнение слепого ретро-теста завершилось ошибкой.",
                );
              }
            }
          }
        } catch (err: unknown) {
          if (cancelled) {
            return;
          }
          consecutiveFailures += 1;
          if (consecutiveFailures >= 5) {
            window.clearInterval(timerId);
            const detail =
              err instanceof ApiError
                ? err.detail
                : "Нет ответа от сервера при опросе статуса ретро-теста.";
            setErrorMessage(
              `Опрос статуса ретро-теста остановлен после 5 ошибок подряд: ${detail}`,
            );
          }
        }
      })();
    }, 1800);

    return () => {
      cancelled = true;
      window.clearInterval(timerId);
    };
  }, [activeRunId, activeRunStatus, loadRunDetail, onJobsUpdated, project.id]);

  async function handleStartRetrotest(): Promise<void> {
    setErrorMessage(null);
    setInfoMessage(null);
    setStartingRun(true);
    try {
      const accepted = await apiClient.startRetrotest(project.id, {
        mode,
        alpha,
        n_splits: 5,
        exclude_mass_balance_errors: excludeMassBalanceErrors,
      });
      setInfoMessage(
        `Ретро-тест поставлен в очередь ${accepted.queue} (run ${accepted.run_id.slice(0, 8)}).`,
      );
      await Promise.all([loadRunsHistory(accepted.run_id), onJobsUpdated()]);
    } catch (err: unknown) {
      if (err instanceof ApiError) {
        setErrorMessage(err.detail);
      } else {
        setErrorMessage("Не удалось запустить слепой ретро-тест.");
      }
    } finally {
      setStartingRun(false);
    }
  }

  function handleSelectRun(runId: string): void {
    setErrorMessage(null);
    setInfoMessage(null);
    setSelectedRunId(runId);
    setHighlightedRowIndex(null);
    void loadRunDetail(runId);
  }

  async function handleExport(format: "xlsx" | "pdf"): Promise<void> {
    if (activeRun === null || activeRun.status !== "SUCCEEDED") {
      return;
    }
    setErrorMessage(null);
    setExportingFormat(format);
    try {
      const blob = await apiClient.downloadRetrotestReport(
        project.id,
        activeRun.id,
        format,
      );
      const url = window.URL.createObjectURL(blob);
      const link = document.createElement("a");
      link.href = url;
      link.download = `retrotest_${activeRun.id.slice(0, 8)}.${format}`;
      document.body.appendChild(link);
      link.click();
      link.remove();
      window.URL.revokeObjectURL(url);
    } catch (err: unknown) {
      if (err instanceof ApiError) {
        setErrorMessage(err.detail);
      } else {
        setErrorMessage(`Не удалось скачать отчёт ${format.toUpperCase()}.`);
      }
    } finally {
      setExportingFormat(null);
    }
  }

  const activeConfidencePct = activeRun !== null ? Math.round((1 - activeRun.alpha) * 100) : 90;
  const activeNominalCoverage = activeRun !== null ? 1 - activeRun.alpha : 0.9;

  const summaryKpi = useMemo(() => {
    if (activeRun === null || activeRun.metrics.length === 0) {
      return null;
    }
    const n = activeRun.metrics.length;
    const avgR2 = activeRun.metrics.reduce((acc, m) => acc + m.r2, 0) / n;
    const avgBaselineR2 =
      activeRun.metrics.reduce((acc, m) => acc + m.baseline_r2, 0) / n;
    const avgPicp = activeRun.metrics.reduce((acc, m) => acc + m.picp, 0) / n;
    return {
      avgR2,
      avgDeltaR2: avgR2 - avgBaselineR2,
      avgPicp,
    };
  }, [activeRun]);

  const activeMetric: RetrotestMetricOut | null = useMemo(() => {
    if (activeRun === null || !selectedProperty) {
      return null;
    }
    return (
      activeRun.metrics.find((m) => m.property_name === selectedProperty) ?? null
    );
  }, [activeRun, selectedProperty]);

  const activePoints: RetrotestPointOut[] = useMemo(() => {
    if (activeRun === null || !selectedProperty) {
      return [];
    }
    return activeRun.predictions[selectedProperty] ?? [];
  }, [activeRun, selectedProperty]);

  const topErrorsRows: RetrotestPointOut[] = useMemo(() => {
    if (activeRun === null || !selectedProperty) {
      return [];
    }
    const raw =
      activeRun.top_errors[selectedProperty] &&
      activeRun.top_errors[selectedProperty].length > 0
        ? activeRun.top_errors[selectedProperty]
        : activeRun.predictions[selectedProperty] ?? [];
    return [...raw].sort((a, b) => b.abs_error - a.abs_error);
  }, [activeRun, selectedProperty]);

  const oodSummary = activeRun?.ood_summary ?? null;
  const oodTotal = oodSummary
    ? oodSummary.in_domain_count +
      oodSummary.borderline_count +
      oodSummary.ood_high_risk_count
    : 0;

  const canExport = activeRun !== null && activeRun.status === "SUCCEEDED";

  return (
    <>
      {/* Controls Panel */}
      <section className="panel" aria-label="Параметры слепого ретро-теста">
        <div className="panel-header">
          <div>
            <h2 className="panel-title">Запуск слепого ретро-теста (Валидация доверия)</h2>
            <p className="panel-subtitle">
              Оценка точности ансамбля против Ridge-бейзлайна, конформных интервалов MAPIE и выхода за область применимости (OOD)
            </p>
          </div>

          <div className="inline-actions">
            <button
              type="button"
              className="btn btn-sm"
              disabled={!canExport || exportingFormat !== null}
              onClick={() => void handleExport("xlsx")}
            >
              {exportingFormat === "xlsx" ? "Экспорт XLSX..." : "Скачать XLSX"}
            </button>
            <button
              type="button"
              className="btn btn-sm"
              disabled={!canExport || exportingFormat !== null}
              onClick={() => void handleExport("pdf")}
            >
              {exportingFormat === "pdf" ? "Экспорт PDF..." : "Скачать PDF"}
            </button>
          </div>
        </div>

        <div className="panel-body">
          {errorMessage !== null && (
            <div className="alert alert-err" role="alert" style={{ marginBottom: 14 }}>
              <span>{errorMessage}</span>
              <button
                type="button"
                className="btn btn-sm"
                onClick={() => setErrorMessage(null)}
              >
                Скрыть
              </button>
            </div>
          )}

          {infoMessage !== null && (
            <div className="alert alert-pass" role="status" style={{ marginBottom: 14 }}>
              <span>{infoMessage}</span>
              <button
                type="button"
                className="btn btn-sm"
                onClick={() => setInfoMessage(null)}
              >
                Скрыть
              </button>
            </div>
          )}

          <div className="retrotest-controls-grid">
            <div className="field">
              <span className="field-label">Схема разбиения выборки</span>
              <div
                className="segmented-control"
                role="group"
                aria-label="Схема разбиения выборки"
              >
                <button
                  type="button"
                  className={`segmented-btn ${mode === "kfold" ? "is-active" : ""}`}
                  aria-pressed={mode === "kfold"}
                  onClick={() => setMode("kfold")}
                >
                  K-Fold (5 фолдов)
                </button>
                <button
                  type="button"
                  className={`segmented-btn ${mode === "time_split" ? "is-active" : ""}`}
                  aria-pressed={mode === "time_split"}
                  onClick={() => setMode("time_split")}
                >
                  Time-Split (80/20 по дате)
                </button>
              </div>
            </div>

            <div className="field">
              <label htmlFor="retrotest-alpha" className="field-label">
                Уровень доверия MAPIE
              </label>
              <select
                id="retrotest-alpha"
                className="select"
                value={String(alpha)}
                onChange={(e) => setAlpha(Number(e.target.value))}
              >
                {CONFIDENCE_OPTIONS.map((opt) => (
                  <option key={opt.alpha} value={String(opt.alpha)}>
                    {opt.label}
                  </option>
                ))}
              </select>
            </div>

            <div className="field">
              <label htmlFor="retrotest-history-select" className="field-label">
                История прогонов ({runs.length})
              </label>
              <select
                id="retrotest-history-select"
                className="select"
                value={selectedRunId ?? ""}
                onChange={(e) => {
                  if (e.target.value) {
                    handleSelectRun(e.target.value);
                  }
                }}
                disabled={runs.length === 0 || loadingRuns}
              >
                {runs.length === 0 ? (
                  <option value="">Нет завершённых прогонов</option>
                ) : (
                  runs.map((run, idx) => (
                    <option key={run.id} value={run.id}>
                      #{runs.length - idx} · {MODE_LABELS[run.mode]} · α={run.alpha.toFixed(2)} ·{" "}
                      {formatDateTime(run.created_at)} · {runStatusShort(run.status)}
                    </option>
                  ))
                )}
              </select>
            </div>

            <div className="field" style={{ justifyContent: "flex-end" }}>
              <button
                type="button"
                className="btn btn-primary"
                onClick={() => void handleStartRetrotest()}
                disabled={startingRun}
                aria-busy={startingRun}
              >
                {startingRun ? "Запуск прогона..." : "Запустить слепой ретро-тест"}
              </button>
            </div>
          </div>

          <div className="retrotest-options-row">
            <label className="checkbox-row">
              <input
                type="checkbox"
                checked={excludeMassBalanceErrors}
                onChange={(e) => setExcludeMassBalanceErrors(e.target.checked)}
              />
              <span>Исключить строки с ошибкой баланса масс</span>
            </label>

            <span className="field-hint">
              Бракованные замесы сохраняются в обучении и проверке; строки с флагом «Исключить из обучения» отбрасываются автоматически.
            </span>
          </div>
        </div>
      </section>

      {/* Loading / Empty states */}
      {loadingRuns && activeRun === null && (
        <section className="panel">
          <div className="empty-state">Загрузка истории прогонов ретро-теста...</div>
        </section>
      )}

      {!loadingRuns && activeRun === null && (
        <section className="panel">
          <div className="empty-state">
            Для проекта «{project.name}» ещё не запускался слепой ретро-тест. Выберите схему разбиения и нажмите «Запустить слепой ретро-тест», чтобы проверить точность модели и калибровку доверительных интервалов MAPIE.
          </div>
        </section>
      )}

      {/* Active run results */}
      {activeRun !== null && (
        <>
          {/* Running / Failed banner */}
          {(activeRun.status === "PENDING" || activeRun.status === "RUNNING") && (
            <div className="alert alert-warn" role="status" aria-live="polite">
              <div className="inline-actions">
                <JobStatusBadge status={activeRun.status} />
                <span>
                  Выполняется слепой ретро-тест ({MODE_LABELS[activeRun.mode]}, α ={" "}
                  {activeRun.alpha.toFixed(2)}). Результаты обновятся автоматически.
                </span>
              </div>
              <span className="mono" style={{ fontSize: 12 }}>
                run: {activeRun.id.slice(0, 8)}
              </span>
            </div>
          )}

          {activeRun.status === "FAILED" && (
            <div className="alert alert-err" role="alert">
              <div className="inline-actions">
                <JobStatusBadge status="FAILED" />
                <span>
                  {activeRun.error_message ??
                    "Прогон ретро-теста завершился с ошибкой. Проверьте объём данных и наличие целевых свойств."}
                </span>
              </div>
            </div>
          )}

          {/* Run metadata bar + KPI strip */}
          <section className="panel" aria-label="Сводка прогона">
            <div className="panel-header">
              <div className="inline-actions">
                <h2 className="panel-title">Сводка прогона</h2>
                <JobStatusBadge status={activeRun.status} />
                <span className="chip chip-mono">{MODE_LABELS[activeRun.mode]}</span>
                <span className="chip chip-mono">ИД {activeConfidencePct}%</span>
              </div>

              <div className="chip-group">
                <ComputeBackendBadge mode={activeRun.compute_backend} />
                <span
                  className={`chip chip-mono ${
                    (activeRun.actual_engine ?? "").toLowerCase().includes("gpu")
                      ? "chip-pass"
                      : "chip-accent"
                  }`}
                  title="Фактически выполненный вычислительный движок"
                >
                  Фактический движок: {activeRun.actual_engine ?? activeRun.model_version ?? "—"}
                </span>
                <span className="chip chip-mono" title="Версия ансамбля моделей">
                  Модель: {activeRun.model_version ?? "н/д"}
                </span>
                <span className="chip chip-mono">
                  Замесов: {activeRun.n_batches_used}
                  {activeRun.n_excluded_batches > 0
                    ? ` (искл. ${activeRun.n_excluded_batches})`
                    : ""}
                </span>
                <span className="chip chip-mono">
                  Признаков: {activeRun.feature_names.length}
                </span>
              </div>
            </div>

            <div className="panel-body">
              <div className="kpi-strip">
                <div
                  className={`kpi-cell ${
                    summaryKpi === null
                      ? ""
                      : summaryKpi.avgR2 >= 0.7
                        ? "is-pass"
                        : summaryKpi.avgR2 >= 0.4
                          ? "is-warn"
                          : "is-err"
                  }`}
                >
                  <div className="kpi-label">Средний R² ансамбля</div>
                  <div className="kpi-value">
                    {summaryKpi !== null ? formatNumber(summaryKpi.avgR2, 3) : "—"}
                  </div>
                  {summaryKpi !== null && (
                    <div className="kpi-sub mono">
                      Δ к Ridge: {formatDeltaR2(summaryKpi.avgDeltaR2)}
                    </div>
                  )}
                </div>

                <div
                  className={`kpi-cell ${
                    summaryKpi !== null
                      ? getPicpTone(summaryKpi.avgPicp, activeNominalCoverage)
                      : ""
                  }`}
                >
                  <div className="kpi-label">
                    Средний PICP (цель {activeConfidencePct}%)
                  </div>
                  <div className="kpi-value">
                    {summaryKpi !== null ? formatPercent(summaryKpi.avgPicp, 1) : "—"}
                  </div>
                  <div className="kpi-sub">Эмпирическое покрытие ИД MAPIE</div>
                </div>

                <div className="kpi-cell">
                  <div className="kpi-label">Замесов в оценке</div>
                  <div className="kpi-value">{activeRun.n_batches_used}</div>
                  <div className="kpi-sub">
                    Исключено: {activeRun.n_excluded_batches}
                  </div>
                </div>

                <div
                  className={`kpi-cell ${
                    oodSummary === null
                      ? ""
                      : oodSummary.ood_high_risk_count > 0
                        ? "is-err"
                        : oodSummary.borderline_count > 0
                          ? "is-warn"
                          : "is-pass"
                  }`}
                >
                  <div className="kpi-label">OOD высокого риска</div>
                  <div className="kpi-value">
                    {oodSummary !== null ? oodSummary.ood_high_risk_count : "—"}
                  </div>
                  <div className="kpi-sub">
                    {oodSummary !== null
                      ? `BORDERLINE: ${oodSummary.borderline_count}`
                      : "Нет оценки OOD"}
                  </div>
                </div>
              </div>

              {/* OOD Distribution Strip */}
              {oodSummary !== null && (
                <div className="ood-strip" aria-label="Распределение применимости OOD">
                  <div className="split-row">
                    <div className="chip-group">
                      <span className="field-label" style={{ marginRight: 4 }}>
                        Область применимости (OOD):
                      </span>
                      <span className="chip chip-mono chip-pass">
                        IN_DOMAIN: {oodSummary.in_domain_count}
                        {oodTotal > 0
                          ? ` (${((oodSummary.in_domain_count / oodTotal) * 100).toFixed(0)}%)`
                          : ""}
                      </span>
                      <span className="chip chip-mono chip-warn">
                        BORDERLINE: {oodSummary.borderline_count}
                        {oodTotal > 0
                          ? ` (${((oodSummary.borderline_count / oodTotal) * 100).toFixed(0)}%)`
                          : ""}
                      </span>
                      <span className="chip chip-mono chip-err">
                        OOD_HIGH_RISK: {oodSummary.ood_high_risk_count}
                        {oodTotal > 0
                          ? ` (${((oodSummary.ood_high_risk_count / oodTotal) * 100).toFixed(0)}%)`
                          : ""}
                      </span>
                    </div>

                    <div className="ood-thresholds mono">
                      <span>p90 = {formatNumber(oodSummary.p90_threshold, 3)}</span>
                      <span>p97 = {formatNumber(oodSummary.p97_threshold, 3)}</span>
                    </div>
                  </div>

                  {oodTotal > 0 && (
                    <div className="ood-bar" aria-hidden="true">
                      {oodSummary.in_domain_count > 0 && (
                        <div
                          className="ood-bar-seg is-in-domain"
                          style={{
                            width: `${(oodSummary.in_domain_count / oodTotal) * 100}%`,
                          }}
                        />
                      )}
                      {oodSummary.borderline_count > 0 && (
                        <div
                          className="ood-bar-seg is-borderline"
                          style={{
                            width: `${(oodSummary.borderline_count / oodTotal) * 100}%`,
                          }}
                        />
                      )}
                      {oodSummary.ood_high_risk_count > 0 && (
                        <div
                          className="ood-bar-seg is-high-risk"
                          style={{
                            width: `${(oodSummary.ood_high_risk_count / oodTotal) * 100}%`,
                          }}
                        />
                      )}
                    </div>
                  )}
                </div>
              )}
            </div>
          </section>

          {/* Metrics Comparison Table vs Ridge */}
          <section className="panel" aria-label="Сравнение ансамбля с Ridge-бейзлайном">
            <div className="panel-header">
              <div>
                <h2 className="panel-title">Метрики точности: ансамбль против Ridge-бейзлайна</h2>
                <p className="panel-subtitle">
                  Нажмите на строку свойства, чтобы переключить диаграмму паритета и таблицу ошибок ниже
                </p>
              </div>
              {loadingDetail && (
                <span className="chip chip-mono">Обновление...</span>
              )}
            </div>

            {activeRun.metrics.length === 0 ? (
              <div className="empty-state">
                Метрики появятся после завершения расчёта ретро-теста.
              </div>
            ) : (
              <div className="table-wrap">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Целевое свойство</th>
                      <th className="num">R² (ансамбль)</th>
                      <th className="num">R² (Ridge)</th>
                      <th className="num">Δ R²</th>
                      <th className="num">MAE (ансамбль)</th>
                      <th className="num">MAE (Ridge)</th>
                      <th className="num">RMSE</th>
                      <th className="num">PICP (покрытие {activeConfidencePct}% ИД)</th>
                      <th className="num">Оценено (n)</th>
                    </tr>
                  </thead>
                  <tbody>
                    {activeRun.metrics.map((metric) => {
                      const deltaR2 = metric.r2 - metric.baseline_r2;
                      const isSelected = metric.property_name === selectedProperty;
                      const picpTone = getPicpTone(metric.picp, activeNominalCoverage);
                      const picpChipCls =
                        picpTone === "is-pass"
                          ? "chip-pass"
                          : picpTone === "is-warn"
                            ? "chip-warn"
                            : "chip-err";

                      return (
                        <tr
                          key={metric.property_name}
                          className={isSelected ? "row-selected" : ""}
                          style={{ cursor: "pointer" }}
                          onClick={() => setSelectedProperty(metric.property_name)}
                        >
                          <td style={{ fontWeight: isSelected ? 600 : 500 }}>
                            {metric.property_name}
                          </td>
                          <td className="num mono" style={{ fontWeight: 600 }}>
                            {formatNumber(metric.r2, 3)}
                          </td>
                          <td className="num mono" style={{ color: "var(--ink-secondary)" }}>
                            {formatNumber(metric.baseline_r2, 3)}
                          </td>
                          <td className="num">
                            <span
                              className={`chip chip-mono delta-chip ${
                                deltaR2 >= 0 ? "chip-pass" : "chip-err"
                              }`}
                            >
                              {formatDeltaR2(deltaR2)}
                            </span>
                          </td>
                          <td className="num mono">{formatNumber(metric.mae, 3)}</td>
                          <td className="num mono" style={{ color: "var(--ink-secondary)" }}>
                            {formatNumber(metric.baseline_mae, 3)}
                          </td>
                          <td className="num mono">{formatNumber(metric.rmse, 3)}</td>
                          <td className="num">
                            <span className={`chip chip-mono ${picpChipCls}`}>
                              {formatPercent(metric.picp, 1)}
                            </span>
                          </td>
                          <td className="num mono">{metric.n_evaluated}</td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            )}
          </section>

          {/* Property Tabs + Actual vs Predicted Chart + Top Errors Table */}
          {propertyNames.length > 0 && (
            <section className="panel" aria-label="Диаграмма паритета и топ ошибок">
              <div className="property-tabs-header">
                <div className="tabs-bar" role="tablist" aria-label="Целевые свойства">
                  {propertyNames.map((propName) => {
                    const isActive = propName === selectedProperty;
                    const propMetric = activeRun.metrics.find(
                      (m) => m.property_name === propName,
                    );
                    return (
                      <button
                        key={propName}
                        type="button"
                        role="tab"
                        aria-selected={isActive}
                        className={`tab-btn ${isActive ? "is-active" : ""}`}
                        onClick={() => {
                          setSelectedProperty(propName);
                          setHighlightedRowIndex(null);
                        }}
                      >
                        <span>{propName}</span>
                        {propMetric !== undefined && (
                          <span className="tab-metric-pill mono">
                            R² {formatNumber(propMetric.r2, 2)}
                          </span>
                        )}
                      </button>
                    );
                  })}
                </div>
              </div>

              <div className="panel-body">
                <ActualVsPredictedChart
                  propertyName={selectedProperty}
                  points={activePoints}
                  alpha={activeRun.alpha}
                  metric={activeMetric}
                  highlightedRowIndex={highlightedRowIndex}
                  onSelectPoint={(pt) =>
                    setHighlightedRowIndex(pt !== null ? pt.row_index : null)
                  }
                />
              </div>

              {/* Top Errors Table */}
              <div className="retrotest-errors-section">
                <div className="panel-header" style={{ borderTop: "1px solid var(--border-subtle)" }}>
                  <div>
                    <h3 className="panel-title">
                      Топ ошибок по замесам · {selectedProperty}
                    </h3>
                    <p className="panel-subtitle">
                      Отсортировано по убыванию абсолютной ошибки |Факт − Прогноз|. Наведите строку для подсветки точки на графике.
                    </p>
                  </div>
                  <span className="chip chip-mono">
                    Показано строк: {topErrorsRows.length}
                  </span>
                </div>

                {topErrorsRows.length === 0 ? (
                  <div className="empty-state">
                    Нет данных по ошибкам для свойства «{selectedProperty}».
                  </div>
                ) : (
                  <div className="table-wrap">
                    <table className="data-table">
                      <thead>
                        <tr>
                          <th>Код замеса</th>
                          <th>Дата</th>
                          <th className="num">Факт</th>
                          <th className="num">Прогноз [нижн.; верхн.]</th>
                          <th className="num">|Ошибка|</th>
                          <th className="num">Отн. %</th>
                          <th>В {activeConfidencePct}% ИД</th>
                          <th>OOD</th>
                          <th>Цензура</th>
                        </tr>
                      </thead>
                      <tbody>
                        {topErrorsRows.map((pt) => {
                          const isHighlighted = highlightedRowIndex === pt.row_index;
                          let rowClass = "";
                          if (isHighlighted) {
                            rowClass = "row-selected";
                          } else if (pt.ood_status === "OOD_HIGH_RISK" || !pt.inside_interval) {
                            rowClass = "row-error";
                          } else if (pt.ood_status === "BORDERLINE") {
                            rowClass = "row-warning";
                          }

                          return (
                            <tr
                              key={`${pt.row_index}-${pt.batch_code}`}
                              className={rowClass}
                              onMouseEnter={() => setHighlightedRowIndex(pt.row_index)}
                              onMouseLeave={() => setHighlightedRowIndex(null)}
                            >
                              <td className="mono" style={{ fontWeight: 600 }}>
                                {pt.batch_code}
                              </td>
                              <td className="mono" style={{ color: "var(--ink-secondary)" }}>
                                {formatShortDate(pt.experiment_date)}
                              </td>
                              <td className="num mono">{formatNumber(pt.y_true, 3)}</td>
                              <td className="num mono">
                                <span style={{ fontWeight: 600 }}>
                                  {formatNumber(pt.y_hat, 3)}
                                </span>{" "}
                                <span style={{ color: "var(--ink-muted)", fontSize: 12 }}>
                                  [{formatNumber(pt.y_low, 2)}; {formatNumber(pt.y_high, 2)}]
                                </span>
                              </td>
                              <td className="num mono" style={{ fontWeight: 600 }}>
                                {formatNumber(pt.abs_error, 3)}
                              </td>
                              <td className="num mono">
                                {pt.rel_error_pct !== null
                                  ? `${pt.rel_error_pct.toFixed(1)}%`
                                  : "—"}
                              </td>
                              <td>
                                <span
                                  className={`chip ${
                                    pt.inside_interval ? "chip-pass" : "chip-err"
                                  }`}
                                >
                                  {pt.inside_interval ? "Да" : "Нет"}
                                </span>
                              </td>
                              <td>
                                {pt.ood_status !== null ? (
                                  <div className="inline-actions" style={{ gap: 6 }}>
                                    <OodStatusBadge status={pt.ood_status} />
                                    {pt.ood_distance !== null && (
                                      <span
                                        className="mono"
                                        style={{ fontSize: 11, color: "var(--ink-muted)" }}
                                      >
                                        {formatNumber(pt.ood_distance, 2)}
                                      </span>
                                    )}
                                  </div>
                                ) : (
                                  <span style={{ color: "var(--ink-muted)" }}>—</span>
                                )}
                              </td>
                              <td>
                                {pt.is_censored ? (
                                  <span className="chip chip-warn">Да</span>
                                ) : (
                                  <span style={{ color: "var(--ink-muted)" }}>—</span>
                                )}
                              </td>
                            </tr>
                          );
                        })}
                      </tbody>
                    </table>
                  </div>
                )}
              </div>
            </section>
          )}
        </>
      )}
    </>
  );
}
