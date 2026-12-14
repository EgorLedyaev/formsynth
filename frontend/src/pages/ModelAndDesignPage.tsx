import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { FormEvent } from "react";
import { ApiError, apiClient } from "../api/client";
import type {
  BatchOut,
  GoalComplianceStatus,
  IngredientOut,
  OptimizationCandidateOut,
  OptimizationRunDetailOut,
  OptimizationRunSummaryOut,
  ProjectOut,
  RetrotestRunDetailOut,
  RetrotestRunSummaryOut,
  SplitMode,
  TargetSpecOut,
} from "../api/types";
import { ActualVsPredictedChart } from "../components/ActualVsPredictedChart";
import type { AppRoute } from "../components/AppShell";
import { ParetoFrontChart } from "../components/ParetoFrontChart";
import {
  formatActualEngine,
  GoalComplianceBadge,
  OodStatusBadge,
} from "../components/StatusBadges";
import {
  useArrowListNavigation,
  useEscapeKey,
} from "../components/useEscapeKey";

interface ModelAndDesignPageProps {
  project: ProjectOut;
  onJobsUpdated: () => Promise<void>;
  onNavigate: (route: AppRoute) => void;
}

function waitMs(ms: number): Promise<void> {
  return new Promise((resolve) => {
    window.setTimeout(resolve, ms);
  });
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

function formatRub(value: number | null | undefined): string {
  if (value === null || value === undefined || !Number.isFinite(value)) {
    return "—";
  }
  return `${Math.round(value).toLocaleString("ru-RU")} ₽/т`;
}

function triggerBlobDownload(blob: Blob, filename: string): void {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function propertyContainsUnit(
  propertyName: string,
  unit: string | null | undefined,
): boolean {
  if (!unit) {
    return false;
  }
  const cleanUnit = unit.trim().toLowerCase();
  if (cleanUnit.length === 0) {
    return false;
  }
  return propertyName.toLowerCase().includes(cleanUnit);
}

function cleanWarningItem(raw: string): string {
  let text = raw.trim();
  const hasBoundaryWord = /границ/i.test(text);
  text = text.replace(
    /\s*\(BORDERLINE\)/gi,
    hasBoundaryWord ? "" : " (на границе области)",
  );
  text = text.replace(/\bBORDERLINE\b/gi, "на границе области");
  const hasOutOfDomainWord = /вне\s+области/i.test(text);
  text = text.replace(
    /\s*\(OOD_HIGH_RISK\)/gi,
    hasOutOfDomainWord ? "" : " (вне области OOD)",
  );
  text = text.replace(/\bOOD_HIGH_RISK\b/gi, "вне области OOD");
  text = text.replace(/\s*\(IN_DOMAIN\)/gi, "");
  text = text.replace(/\s+/g, " ").replace(/[.·;\s]+$/g, "").trim();
  return text;
}

function formatWarningsBanner(warnings: readonly string[]): string {
  return warnings
    .map(cleanWarningItem)
    .filter((item) => item.length > 0)
    .join(" · ");
}

function overallCompliance(
  compliance: Record<string, GoalComplianceStatus>,
): GoalComplianceStatus {
  const values = Object.values(compliance);
  if (values.length === 0) {
    return "PASS";
  }
  return values.every((v) => v === "PASS") ? "PASS" : "RISK";
}

export function ModelAndDesignPage({
  project,
  onJobsUpdated,
  onNavigate,
}: ModelAndDesignPageProps) {
  const feedbackFileRef = useRef<HTMLInputElement | null>(null);

  const [batches, setBatches] = useState<BatchOut[]>([]);
  const [ingredients, setIngredients] = useState<IngredientOut[]>([]);
  const [targets, setTargets] = useState<TargetSpecOut[]>([]);
  const [retroRuns, setRetroRuns] = useState<RetrotestRunSummaryOut[]>([]);
  const [retroDetail, setRetroDetail] = useState<RetrotestRunDetailOut | null>(null);
  const [optRuns, setOptRuns] = useState<OptimizationRunSummaryOut[]>([]);
  const [optDetail, setOptDetail] = useState<OptimizationRunDetailOut | null>(null);

  const [loading, setLoading] = useState<boolean>(true);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);

  // Retrotest controls & collapsible parity panel
  const [splitMode, setSplitMode] = useState<SplitMode>("kfold");
  const [runningRetro, setRunningRetro] = useState<boolean>(false);
  const [parityExpanded, setParityExpanded] = useState<boolean>(false);
  const [selectedRetroProp, setSelectedRetroProp] = useState<string>("");
  const [highlightedRetroRow, setHighlightedRetroRow] = useState<number | null>(null);

  // Optimization controls
  const [baselineBatchId, setBaselineBatchId] = useState<string>("");
  const [nCandidates, setNCandidates] = useState<number>(8);
  const [primaryProp, setPrimaryProp] = useState<string>("");
  const [runningOpt, setRunningOpt] = useState<boolean>(false);
  const [downloadingFormat, setDownloadingFormat] = useState<string | null>(null);

  // Pareto / table / inspector sync
  const [hoveredCandidateCode, setHoveredCandidateCode] = useState<string | null>(null);
  const [inspectedCode, setInspectedCode] = useState<string | null>(null);

  // Active Learning inside Candidate Inspector
  const [measuredValues, setMeasuredValues] = useState<Record<string, string>>({});
  const [feedbackNote, setFeedbackNote] = useState<string>("");
  const [triggerNextIter, setTriggerNextIter] = useState<boolean>(true);
  const [submittingFeedback, setSubmittingFeedback] = useState<boolean>(false);
  const [uploadingFeedbackXlsx, setUploadingFeedbackXlsx] = useState<boolean>(false);

  const loadRetroDetail = useCallback(
    async (runId: string): Promise<void> => {
      const detail = await apiClient.getRetrotest(project.id, runId);
      setRetroDetail(detail);
      if (detail.target_names.length > 0) {
        setSelectedRetroProp((prev) =>
          detail.target_names.includes(prev) ? prev : detail.target_names[0],
        );
      }
    },
    [project.id],
  );

  const loadOptDetail = useCallback(
    async (runId: string): Promise<void> => {
      const detail = await apiClient.getOptimization(project.id, runId);
      setOptDetail(detail);
      if (detail.primary_property_name) {
        setPrimaryProp(detail.primary_property_name);
      }
    },
    [project.id],
  );

  const loadAll = useCallback(async (): Promise<void> => {
    setLoading(true);
    setErrorMessage(null);
    try {
      const [batchList, ingList, specList, rList, oList] = await Promise.all([
        apiClient.listBatches(project.id),
        apiClient.listIngredients(project.id),
        apiClient.listTargets(project.id),
        apiClient.listRetrotests(project.id),
        apiClient.listOptimizations(project.id),
      ]);
      setBatches(batchList.items);
      setIngredients(ingList);
      setTargets(specList);
      setRetroRuns(rList);
      setOptRuns(oList);

      const nonExcluded = batchList.items.filter((b) => !b.excluded_from_training);
      if (nonExcluded.length > 0) {
        setBaselineBatchId((prev) =>
          prev && nonExcluded.some((b) => b.id === prev) ? prev : nonExcluded[0].id,
        );
      }
      if (specList.length > 0) {
        setPrimaryProp((prev) =>
          prev && specList.some((t) => t.property_name === prev)
            ? prev
            : specList[0].property_name,
        );
      }

      const latestRetro = rList.find((r) => r.status === "SUCCEEDED") ?? rList[0] ?? null;
      if (latestRetro) {
        await loadRetroDetail(latestRetro.id);
      } else {
        setRetroDetail(null);
      }

      const latestOpt = oList.find((o) => o.status === "SUCCEEDED") ?? oList[0] ?? null;
      if (latestOpt) {
        await loadOptDetail(latestOpt.id);
      } else {
        setOptDetail(null);
      }
    } catch (err: unknown) {
      setErrorMessage(
        err instanceof ApiError
          ? err.detail
          : "Не удалось загрузить данные модели и подбора.",
      );
    } finally {
      setLoading(false);
    }
  }, [project.id, loadRetroDetail, loadOptDetail]);

  useEffect(() => {
    setInspectedCode(null);
    setParityExpanded(false);
    setNotice(null);
    void loadAll();
  }, [loadAll]);

  const candidates = optDetail?.candidates ?? [];

  const inspectedCandidate = useMemo<OptimizationCandidateOut | null>(() => {
    if (inspectedCode === null) {
      return null;
    }
    return candidates.find((c) => c.candidate_code === inspectedCode) ?? null;
  }, [candidates, inspectedCode]);

  // Reset Active Learning form when switching candidate in inspector
  useEffect(() => {
    if (inspectedCandidate === null) {
      return;
    }
    const initial: Record<string, string> = {};
    for (const propName of Object.keys(inspectedCandidate.predictions)) {
      initial[propName] = "";
    }
    setMeasuredValues(initial);
    setFeedbackNote("");
  }, [inspectedCandidate?.id]);

  const closeInspector = useCallback((): void => {
    setInspectedCode(null);
  }, []);

  useEscapeKey(inspectedCandidate !== null, closeInspector);

  const getCandidateKey = useCallback(
    (c: OptimizationCandidateOut): string => c.candidate_code,
    [],
  );
  const handleSelectCandidateObj = useCallback(
    (c: OptimizationCandidateOut): void => {
      setInspectedCode(c.candidate_code);
      setHoveredCandidateCode(c.candidate_code);
    },
    [],
  );

  useArrowListNavigation(
    candidates,
    inspectedCode,
    getCandidateKey,
    handleSelectCandidateObj,
    candidates.length > 0,
  );

  const baselineBatch = useMemo<BatchOut | null>(() => {
    const id = optDetail?.baseline_batch_id ?? baselineBatchId;
    return batches.find((b) => b.id === id) ?? batches[0] ?? null;
  }, [batches, optDetail?.baseline_batch_id, baselineBatchId]);

  const ingredientNameMap = useMemo(() => {
    const map = new Map<string, string>();
    for (const ing of ingredients) {
      map.set(ing.canonical_code, ing.canonical_name);
    }
    return map;
  }, [ingredients]);

  const targetSpecMap = useMemo(() => {
    const map = new Map<string, TargetSpecOut>();
    for (const spec of targets) {
      map.set(spec.property_name, spec);
    }
    return map;
  }, [targets]);

  async function handleRunRetrotest(): Promise<void> {
    setRunningRetro(true);
    setErrorMessage(null);
    setNotice(null);
    try {
      const accepted = await apiClient.startRetrotest(project.id, {
        mode: splitMode,
        alpha: 0.1,
        n_splits: 5,
        exclude_mass_balance_errors: true,
      });
      await onJobsUpdated();

      for (let i = 0; i < 60; i += 1) {
        const detail = await apiClient.getRetrotest(project.id, accepted.run_id);
        if (detail.status === "SUCCEEDED") {
          setRetroDetail(detail);
          if (detail.target_names.length > 0) {
            setSelectedRetroProp(detail.target_names[0]);
          }
          const updatedList = await apiClient.listRetrotests(project.id);
          setRetroRuns(updatedList);
          await onJobsUpdated();
          setNotice("Слепая проверка модели завершена.");
          return;
        }
        if (detail.status === "FAILED") {
          throw new Error(detail.error_message ?? "Проверка модели завершилась с ошибкой.");
        }
        await waitMs(500);
      }
    } catch (err: unknown) {
      setErrorMessage(
        err instanceof ApiError
          ? err.detail
          : err instanceof Error
            ? err.message
            : "Не удалось выполнить проверку модели.",
      );
    } finally {
      setRunningRetro(false);
    }
  }

  async function handleRunOptimization(): Promise<void> {
    setRunningOpt(true);
    setErrorMessage(null);
    setNotice(null);
    try {
      const accepted = await apiClient.startOptimization(project.id, {
        baseline_batch_id: baselineBatchId || null,
        n_candidates: nCandidates,
        alpha: 0.1,
        retrotest_run_id:
          retroDetail && retroDetail.status === "SUCCEEDED" ? retroDetail.id : null,
        primary_property_name: primaryProp || null,
        exclude_mass_balance_errors: true,
      });
      await onJobsUpdated();

      for (let i = 0; i < 60; i += 1) {
        const detail = await apiClient.getOptimization(project.id, accepted.run_id);
        if (detail.status === "SUCCEEDED") {
          setOptDetail(detail);
          const updatedList = await apiClient.listOptimizations(project.id);
          setOptRuns(updatedList);
          await onJobsUpdated();
          setNotice(
            `Итерация #${detail.iteration_number}: подобрано рецептур — ${detail.candidates.length}.`,
          );
          return;
        }
        if (detail.status === "FAILED") {
          throw new Error(detail.error_message ?? "Подбор рецептур завершился с ошибкой.");
        }
        await waitMs(500);
      }
    } catch (err: unknown) {
      setErrorMessage(
        err instanceof ApiError
          ? err.detail
          : err instanceof Error
            ? err.message
            : "Не удалось выполнить подбор рецептур.",
      );
    } finally {
      setRunningOpt(false);
    }
  }

  async function handleDownloadPassport(format: "pdf" | "xlsx"): Promise<void> {
    if (!optDetail) {
      return;
    }
    setDownloadingFormat(`passport-${format}`);
    setErrorMessage(null);
    try {
      const blob = await apiClient.downloadOptimizationPassport(
        project.id,
        optDetail.id,
        format,
      );
      triggerBlobDownload(
        blob,
        `formsynth_passport_iter${optDetail.iteration_number}.${format}`,
      );
    } catch (err: unknown) {
      setErrorMessage(
        err instanceof ApiError
          ? err.detail
          : `Не удалось скачать ${format.toUpperCase()}.`,
      );
    } finally {
      setDownloadingFormat(null);
    }
  }

  async function handleDownloadRetroReport(format: "pdf" | "xlsx"): Promise<void> {
    if (!retroDetail) {
      return;
    }
    setDownloadingFormat(`retro-${format}`);
    setErrorMessage(null);
    try {
      const blob = await apiClient.downloadRetrotestReport(
        project.id,
        retroDetail.id,
        format,
      );
      triggerBlobDownload(blob, `formsynth_retrotest.${format}`);
    } catch (err: unknown) {
      setErrorMessage(
        err instanceof ApiError
          ? err.detail
          : `Не удалось скачать отчёт ${format.toUpperCase()}.`,
      );
    } finally {
      setDownloadingFormat(null);
    }
  }

  async function handleSubmitFeedback(e: FormEvent<HTMLFormElement>): Promise<void> {
    e.preventDefault();
    if (!optDetail || !inspectedCandidate) {
      return;
    }
    const measured: Record<string, number | string | null> = {};
    let filledCount = 0;
    for (const [key, raw] of Object.entries(measuredValues)) {
      const trimmed = raw.trim().replace(",", ".");
      if (trimmed.length > 0) {
        const parsed = Number(trimmed);
        measured[key] = Number.isFinite(parsed) ? parsed : trimmed;
        filledCount += 1;
      }
    }
    if (filledCount === 0) {
      setErrorMessage("Введите хотя бы одно фактическое значение испытания.");
      return;
    }

    setSubmittingFeedback(true);
    setErrorMessage(null);
    setNotice(null);
    try {
      const res = await apiClient.submitOptimizationFeedback(
        project.id,
        optDetail.id,
        {
          items: [
            {
              candidate_code: inspectedCandidate.candidate_code,
              measured_properties: measured,
              technologist_note: feedbackNote.trim() || null,
            },
          ],
          trigger_next_iteration: triggerNextIter,
        },
      );
      await onJobsUpdated();
      if (res.next_run) {
        for (let i = 0; i < 60; i += 1) {
          const nextDetail = await apiClient.getOptimization(
            project.id,
            res.next_run.run_id,
          );
          if (nextDetail.status === "SUCCEEDED") {
            setOptDetail(nextDetail);
            const list = await apiClient.listOptimizations(project.id);
            setOptRuns(list);
            setInspectedCode(null);
            setNotice(
              `Факт записан. Завершена новая итерация #${nextDetail.iteration_number}.`,
            );
            return;
          }
          if (nextDetail.status === "FAILED") {
            break;
          }
          await waitMs(500);
        }
      }
      await loadOptDetail(optDetail.id);
      setNotice(`Факт лаборатории по ${inspectedCandidate.candidate_code} сохранён.`);
    } catch (err: unknown) {
      setErrorMessage(
        err instanceof ApiError
          ? err.detail
          : "Не удалось сохранить лабораторный замер.",
      );
    } finally {
      setSubmittingFeedback(false);
    }
  }

  async function handleUploadFeedbackXlsx(file: File | null): Promise<void> {
    if (!file || !optDetail) {
      return;
    }
    setUploadingFeedbackXlsx(true);
    setErrorMessage(null);
    setNotice(null);
    try {
      const res = await apiClient.uploadOptimizationFeedbackXlsx(
        project.id,
        optDetail.id,
        file,
        triggerNextIter,
      );
      await onJobsUpdated();
      if (res.next_run) {
        for (let i = 0; i < 60; i += 1) {
          const nextDetail = await apiClient.getOptimization(
            project.id,
            res.next_run.run_id,
          );
          if (nextDetail.status === "SUCCEEDED") {
            setOptDetail(nextDetail);
            const list = await apiClient.listOptimizations(project.id);
            setOptRuns(list);
            setInspectedCode(null);
            setNotice(
              `Загружено замеров: ${res.recorded_batches}. Готова итерация #${nextDetail.iteration_number}.`,
            );
            return;
          }
          if (nextDetail.status === "FAILED") {
            break;
          }
          await waitMs(500);
        }
      }
      await loadOptDetail(optDetail.id);
      setNotice(`Загружено фактических замеров из бланка: ${res.recorded_batches}.`);
    } catch (err: unknown) {
      setErrorMessage(
        err instanceof ApiError
          ? err.detail
          : "Не удалось загрузить бланк лаборатории XLSX.",
      );
    } finally {
      setUploadingFeedbackXlsx(false);
    }
  }

  // Active retrotest metric (selected property or first)
  const activeRetroMetric = useMemo(() => {
    if (!retroDetail || retroDetail.metrics.length === 0) {
      return null;
    }
    return (
      retroDetail.metrics.find((m) => m.property_name === selectedRetroProp) ??
      retroDetail.metrics[0]
    );
  }, [retroDetail, selectedRetroProp]);

  const activeRetroPoints = useMemo(() => {
    if (!retroDetail || !activeRetroMetric) {
      return [];
    }
    return retroDetail.predictions[activeRetroMetric.property_name] ?? [];
  }, [retroDetail, activeRetroMetric]);

  const activeTopErrors = useMemo(() => {
    if (!retroDetail || !activeRetroMetric) {
      return [];
    }
    return retroDetail.top_errors[activeRetroMetric.property_name] ?? [];
  }, [retroDetail, activeRetroMetric]);

  // Baseline comparison rows for inspected candidate
  const comparisonRows = useMemo(() => {
    if (!inspectedCandidate) {
      return [];
    }
    const baseShares = new Map<string, number>();
    if (baselineBatch) {
      for (const ing of baselineBatch.ingredients) {
        baseShares.set(ing.canonical_code, ing.effective_share_pct);
      }
    }
    const allCodes = new Set<string>([
      ...baseShares.keys(),
      ...Object.keys(inspectedCandidate.ingredient_shares),
    ]);
    return Array.from(allCodes)
      .map((code) => {
        const base = baseShares.get(code) ?? 0;
        const cand = inspectedCandidate.ingredient_shares[code] ?? 0;
        return {
          code,
          name: ingredientNameMap.get(code) ?? code,
          base,
          cand,
          delta: cand - base,
        };
      })
      .filter((row) => row.base > 0.001 || row.cand > 0.001)
      .sort((a, b) => b.cand - a.cand);
  }, [inspectedCandidate, baselineBatch, ingredientNameMap]);

  const primaryPropEffective =
    optDetail?.primary_property_name ?? primaryProp ?? targets[0]?.property_name ?? "";
  const primarySpec = targetSpecMap.get(primaryPropEffective) ?? null;

  const inspectedIndex =
    inspectedCandidate !== null
      ? candidates.findIndex((c) => c.candidate_code === inspectedCandidate.candidate_code)
      : -1;

  if (loading) {
    return (
      <div className="surface">
        <div className="empty-block">
          <p>Загрузка модели и результатов подбора…</p>
        </div>
      </div>
    );
  }

  if (batches.length === 0) {
    return (
      <div className="stack">
        <div className="page-bar">
          <div className="page-bar-title">
            <h1>Модель и подбор</h1>
          </div>
        </div>
        <div className="surface">
          <div className="empty-block">
            <p>
              Для обучения модели и подбора рецептур нужны исторические замесы.
              Загрузите журнал испытаний в разделе «Журнал замесов».
            </p>
            <button
              type="button"
              className="btn-primary btn-sm"
              onClick={() => onNavigate("batches")}
            >
              Перейти в журнал замесов
            </button>
          </div>
        </div>
      </div>
    );
  }

  return (
    <div className="stack">
      <div className="page-bar">
        <div className="page-bar-title">
          <h1>Модель и подбор</h1>
          {optDetail && (
            <span className="count-muted">
              итерация {optDetail.iteration_number} · обучение на {optDetail.n_training_samples} замесах
            </span>
          )}
        </div>

        {optDetail && optDetail.status === "SUCCEEDED" && (
          <div className="inline-row">
            <button
              type="button"
              className="btn-secondary btn-sm"
              disabled={downloadingFormat !== null}
              onClick={() => void handleDownloadPassport("pdf")}
            >
              {downloadingFormat === "passport-pdf" ? "Формирование…" : "Паспорт PDF"}
            </button>
            <button
              type="button"
              className="btn-secondary btn-sm"
              disabled={downloadingFormat !== null}
              onClick={() => void handleDownloadPassport("xlsx")}
            >
              {downloadingFormat === "passport-xlsx" ? "Формирование…" : "Бланк XLSX"}
            </button>
          </div>
        )}
      </div>

      {errorMessage !== null && (
        <div className="banner banner-err" role="alert">
          <span>{errorMessage}</span>
        </div>
      )}

      {notice !== null && (
        <div className="banner banner-ok" role="status">
          <span>{notice}</span>
        </div>
      )}

      {/* TOP STRIP: Model Trust Strip (Retrotest summary + collapsible Parity Chart) */}
      <section className="trust-strip" aria-label="Точность модели">
        {retroDetail && activeRetroMetric ? (
          <div className="trust-metrics">
            {retroDetail.metrics.length > 1 && (
              <select
                aria-label="Показатель проверки"
                className="select select-sm select-auto"
                style={{ minWidth: 185, maxWidth: 320 }}
                value={activeRetroMetric.property_name}
                onChange={(e) => setSelectedRetroProp(e.target.value)}
              >
                {retroDetail.metrics.map((m) => (
                  <option key={m.property_name} value={m.property_name}>
                    {m.property_name}
                  </option>
                ))}
              </select>
            )}

            <div className="trust-metric">
              <span className="trust-label">Точность R²</span>
              <span className="trust-value">
                {formatNum(activeRetroMetric.r2, 3)}
                <span
                  className={`trust-delta ${
                    activeRetroMetric.r2 >= activeRetroMetric.baseline_r2
                      ? "delta-pos"
                      : "delta-neg"
                  }`}
                >
                  {activeRetroMetric.r2 - activeRetroMetric.baseline_r2 >= 0 ? "+" : ""}
                  {formatNum(
                    activeRetroMetric.r2 - activeRetroMetric.baseline_r2,
                    2,
                  )}{" "}
                  к Ridge
                </span>
              </span>
            </div>

            <div className="trust-divider" aria-hidden="true" />

            <div className="trust-metric">
              <span className="trust-label">Средняя ошибка MAE</span>
              <span className="trust-value">{formatNum(activeRetroMetric.mae, 3)}</span>
            </div>

            <div className="trust-divider" aria-hidden="true" />

            <div className="trust-metric">
              <span className="trust-label">Покрытие MAPIE 90%</span>
              <span className="trust-value">
                {(activeRetroMetric.picp * 100).toFixed(1)}%
              </span>
            </div>

            <div className="trust-divider" aria-hidden="true" />

            <div className="trust-metric">
              <span className="trust-label">Движок расчёта</span>
              <span className="trust-value" style={{ fontSize: 13 }}>
                {formatActualEngine(
                  retroDetail.actual_engine,
                  retroDetail.compute_backend,
                )}
              </span>
            </div>
          </div>
        ) : (
          <div className="secondary">
            Слепая проверка точности ещё не запускалась.
          </div>
        )}

        <div className="inline-row">
          {retroDetail && activeRetroMetric && (
            <button
              type="button"
              className="btn-ghost btn-sm"
              onClick={() => setParityExpanded((prev) => !prev)}
            >
              {parityExpanded ? "Скрыть Факт / Прогноз ▴" : "Факт / Прогноз ▾"}
            </button>
          )}
          <select
            aria-label="Схема проверки модели"
            className="select select-sm select-auto"
            style={{ minWidth: 185 }}
            value={splitMode}
            disabled={runningRetro}
            onChange={(e) => setSplitMode(e.target.value as SplitMode)}
          >
            <option value="kfold">Кросс-валидация (5)</option>
            <option value="time_split">По времени (80/20)</option>
          </select>
          <button
            type="button"
            className="btn-secondary btn-sm"
            disabled={runningRetro}
            onClick={() => void handleRunRetrotest()}
          >
            {runningRetro ? "Проверка…" : "Проверить модель"}
          </button>
        </div>
      </section>

      {/* COLLAPSIBLE: Fact vs Predicted Chart & Top Errors */}
      {parityExpanded && retroDetail && activeRetroMetric && (
        <section className="surface" aria-label="Диаграмма Факт против Прогноза">
          <div className="surface-header">
            <div className="inline-row">
              <h2>Слепая проверка модели</h2>
              {retroRuns.length > 1 && (
                <select
                  aria-label="История проверок"
                  className="select select-sm select-auto"
                  style={{ minWidth: 175 }}
                  value={retroDetail.id}
                  onChange={(e) => void loadRetroDetail(e.target.value)}
                >
                  {retroRuns.map((r, idx) => (
                    <option key={r.id} value={r.id}>
                      Запуск #{retroRuns.length - idx} ({r.mode === "time_split" ? "время" : "5-fold"})
                    </option>
                  ))}
                </select>
              )}
            </div>

            <div className="inline-row">
              <button
                type="button"
                className="btn-ghost btn-xs"
                disabled={downloadingFormat !== null}
                onClick={() => void handleDownloadRetroReport("xlsx")}
              >
                Отчёт XLSX
              </button>
              <button
                type="button"
                className="btn-ghost btn-xs"
                disabled={downloadingFormat !== null}
                onClick={() => void handleDownloadRetroReport("pdf")}
              >
                Отчёт PDF
              </button>
            </div>
          </div>

          <div className="surface-body split-48-52">
            <ActualVsPredictedChart
              propertyName={activeRetroMetric.property_name}
              points={activeRetroPoints}
              alpha={retroDetail.alpha}
              metric={activeRetroMetric}
              highlightedRowIndex={highlightedRetroRow}
              onSelectPoint={(pt) =>
                setHighlightedRetroRow(pt ? pt.row_index : null)
              }
            />

            <div className="stack-sm">
              <div className="inspector-section-title">
                Наибольшие расхождения ({activeRetroMetric.property_name})
              </div>
              <div className="surface">
                <div className="table-scroll">
                  <table className="data-table">
                    <thead>
                      <tr>
                        <th>Замес</th>
                        <th className="num">Факт</th>
                        <th className="num">Прогноз</th>
                        <th className="num">Ошибка</th>
                        <th>OOD</th>
                      </tr>
                    </thead>
                    <tbody>
                      {activeTopErrors.slice(0, 8).map((pt) => (
                        <tr
                          key={`${pt.row_index}-${pt.batch_code}`}
                          className={`is-clickable ${
                            highlightedRetroRow === pt.row_index ? "is-selected" : ""
                          }`}
                          onMouseEnter={() => setHighlightedRetroRow(pt.row_index)}
                          onMouseLeave={() => setHighlightedRetroRow(null)}
                        >
                          <td className="mono cell-primary nowrap">{pt.batch_code}</td>
                          <td className="num mono">{formatNum(pt.y_true, 2)}</td>
                          <td className="num mono">{formatNum(pt.y_hat, 2)}</td>
                          <td className="num mono delta-neg">
                            ±{formatNum(pt.abs_error, 2)}
                          </td>
                          <td>
                            {pt.ood_status ? (
                              <OodStatusBadge status={pt.ood_status} />
                            ) : (
                              <span className="muted">—</span>
                            )}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            </div>
          </div>
        </section>
      )}

      {/* OPTIMIZATION TOOLBAR */}
      <div className="toolbar">
        <div className="inline-row">
          {optRuns.length > 1 && optDetail && (
            <select
              aria-label="Итерация подбора"
              className="select select-sm select-auto"
              style={{ minWidth: 145 }}
              value={optDetail.id}
              onChange={(e) => {
                setInspectedCode(null);
                void loadOptDetail(e.target.value);
              }}
            >
              {optRuns.map((r) => (
                <option key={r.id} value={r.id}>
                  Итерация #{r.iteration_number}
                </option>
              ))}
            </select>
          )}

          <select
            aria-label="Базовая рецептура"
            className="select select-sm select-auto"
            style={{ minWidth: 185, maxWidth: 280 }}
            value={baselineBatchId}
            disabled={runningOpt}
            onChange={(e) => setBaselineBatchId(e.target.value)}
          >
            {batches
              .filter((b) => !b.excluded_from_training)
              .map((b) => (
                <option key={b.id} value={b.id}>
                  База: {b.batch_code}
                </option>
              ))}
          </select>

          {targets.length > 0 && (
            <select
              aria-label="Ключевое свойство для Парето"
              className="select select-sm select-auto"
              style={{ minWidth: 220, maxWidth: 360 }}
              value={primaryProp}
              disabled={runningOpt}
              onChange={(e) => setPrimaryProp(e.target.value)}
            >
              {targets.map((t) => (
                <option key={t.id} value={t.property_name}>
                  Ось Y: {t.property_name}
                </option>
              ))}
            </select>
          )}

          <select
            aria-label="Количество кандидатов"
            className="select select-sm select-auto"
            style={{ minWidth: 145 }}
            value={nCandidates}
            disabled={runningOpt}
            onChange={(e) => setNCandidates(Number(e.target.value))}
          >
            <option value={5}>5 кандидатов</option>
            <option value={8}>8 кандидатов</option>
            <option value={10}>10 кандидатов</option>
            <option value={15}>15 кандидатов</option>
          </select>
        </div>

        <button
          type="button"
          className="btn-primary btn-sm"
          disabled={runningOpt}
          onClick={() => void handleRunOptimization()}
        >
          {runningOpt ? "Подбор рецептур…" : "Подобрать рецептуры"}
        </button>
      </div>

      {/* MAIN WORKSPACE: Pareto Front + Ranked Candidates Table */}
      {optDetail === null || candidates.length === 0 ? (
        <section className="surface">
          <div className="empty-block">
            <p>
              Кандидаты ещё не рассчитаны. Запустите многокритериальный подбор, чтобы
              получить фронт Парето и рецептуры с интервалами MAPIE 90%.
            </p>
            <button
              type="button"
              className="btn-primary btn-sm"
              disabled={runningOpt}
              onClick={() => void handleRunOptimization()}
            >
              {runningOpt ? "Подбор…" : "Подобрать рецептуры"}
            </button>
          </div>
        </section>
      ) : (
        <>
          {optDetail.warnings.length > 0 && (
            <div className="banner banner-warn">
              <span>{formatWarningsBanner(optDetail.warnings)}</span>
            </div>
          )}

          <div className="split-48-52">
            {/* LEFT: Pareto Front Chart */}
            <section className="surface">
              <div className="surface-body">
                <ParetoFrontChart
                  paretoPoints={optDetail.pareto_points}
                  candidates={candidates}
                  primaryPropertyName={primaryPropEffective}
                  primaryUnit={primarySpec?.unit ?? null}
                  primaryDirection={primarySpec?.direction ?? null}
                  highlightedCandidateCode={inspectedCode ?? hoveredCandidateCode}
                  hideTooltip={inspectedCandidate !== null}
                  onHoverCandidate={setHoveredCandidateCode}
                  onSelectCandidate={(code) => setInspectedCode(code)}
                />
              </div>
            </section>

            {/* RIGHT: Ranked Candidates Table */}
            <section className="surface" aria-label="Ранжированный список кандидатов">
              <div className="surface-header">
                <h2>Кандидаты ({candidates.length})</h2>
                <span className="muted" style={{ fontSize: 12 }}>
                  Клик или ↑/↓ — открыть состав и дельту к базе
                </span>
              </div>

              <div className="table-scroll">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th className="num">№</th>
                      <th>Код</th>
                      <th>ГОСТ/ТУ</th>
                      <th className="num">Себестоимость</th>
                      <th className="num">К базе</th>
                      <th>OOD</th>
                    </tr>
                  </thead>
                  <tbody>
                    {candidates.map((cand) => {
                      const status = overallCompliance(cand.compliance);
                      const isSelected =
                        inspectedCode === cand.candidate_code ||
                        hoveredCandidateCode === cand.candidate_code;
                      const savings = cand.savings_rub_per_ton;
                      const savingsPct = cand.savings_pct;
                      const costDiffSign =
                        savings !== null && savings > 0
                          ? "-"
                          : savings !== null && savings < 0
                            ? "+"
                            : "";
                      const pctDiffSign =
                        savingsPct !== null && savingsPct > 0
                          ? "-"
                          : savingsPct !== null && savingsPct < 0
                            ? "+"
                            : "";
                      return (
                        <tr
                          key={cand.id}
                          className={`is-clickable ${isSelected ? "is-selected" : ""}`}
                          onMouseEnter={() => setHoveredCandidateCode(cand.candidate_code)}
                          onMouseLeave={() => setHoveredCandidateCode(null)}
                          onClick={() => setInspectedCode(cand.candidate_code)}
                        >
                          <td className="num mono muted">{cand.rank}</td>
                          <td className="nowrap">
                            <div className="mono cell-primary nowrap">
                              {cand.candidate_code}
                            </div>
                            {cand.feedback_batch_id && (
                              <div className="cell-sub">Факт внесён</div>
                            )}
                          </td>
                          <td>
                            <GoalComplianceBadge status={status} compact />
                          </td>
                          <td className="num mono">
                            {formatRub(cand.cost_per_ton_rub)}
                          </td>
                          <td
                            className={`num mono nowrap ${
                              savings !== null && savings > 0
                                ? "delta-pos"
                                : savings !== null && savings < 0
                                  ? "delta-neg"
                                  : "muted"
                            }`}
                          >
                            {savings !== null
                              ? `${costDiffSign}${Math.round(
                                  Math.abs(savings),
                                ).toLocaleString("ru-RU")} ₽`
                              : "—"}
                            {savingsPct !== null && (
                              <span style={{ marginLeft: 4 }}>
                                ({pctDiffSign}
                                {Math.abs(savingsPct).toFixed(1)}%)
                              </span>
                            )}
                          </td>
                          <td>
                            <OodStatusBadge status={cand.ood_status} />
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </section>
          </div>
        </>
      )}

      {/* SLIDE-OVER: Инспектор кандидата (Delta vs Baseline + MAPIE + Active Learning) */}
      {inspectedCandidate !== null && optDetail !== null && (
        <div
          className="overlay-backdrop"
          role="presentation"
          onClick={closeInspector}
        >
          <aside
            className="slide-over"
            role="dialog"
            aria-modal="true"
            aria-label={`Инспектор кандидата ${inspectedCandidate.candidate_code}`}
            onClick={(e) => e.stopPropagation()}
          >
            <div className="slide-over-header">
              <div>
                <div className="inline-row" style={{ gap: 8 }}>
                  <h2 className="mono">
                    №{inspectedCandidate.rank} · {inspectedCandidate.candidate_code}
                  </h2>
                  <GoalComplianceBadge
                    status={overallCompliance(inspectedCandidate.compliance)}
                    compact
                  />
                  <OodStatusBadge status={inspectedCandidate.ood_status} />
                </div>
                <div className="cell-sub">
                  Себестоимость {formatRub(inspectedCandidate.cost_per_ton_rub)}
                  {inspectedCandidate.savings_rub_per_ton !== null
                    ? ` · ${
                        inspectedCandidate.savings_rub_per_ton >= 0
                          ? `экономия ${formatRub(inspectedCandidate.savings_rub_per_ton)}`
                          : `дороже на ${formatRub(Math.abs(inspectedCandidate.savings_rub_per_ton))}`
                      }`
                    : ""}
                </div>
              </div>

              <div className="inline-row" style={{ gap: 4 }}>
                <button
                  type="button"
                  className="btn-ghost btn-xs"
                  aria-label="Предыдущий кандидат"
                  disabled={inspectedIndex <= 0}
                  onClick={() => {
                    if (inspectedIndex > 0) {
                      setInspectedCode(candidates[inspectedIndex - 1].candidate_code);
                    }
                  }}
                >
                  ↑
                </button>
                <button
                  type="button"
                  className="btn-ghost btn-xs"
                  aria-label="Следующий кандидат"
                  disabled={
                    inspectedIndex === -1 || inspectedIndex >= candidates.length - 1
                  }
                  onClick={() => {
                    if (inspectedIndex < candidates.length - 1) {
                      setInspectedCode(candidates[inspectedIndex + 1].candidate_code);
                    }
                  }}
                >
                  ↓
                </button>
                <button
                  type="button"
                  className="icon-close-btn"
                  aria-label="Закрыть инспектор"
                  onClick={closeInspector}
                >
                  ×
                </button>
              </div>
            </div>

            <div className="slide-over-body">
              {/* 1. Recipe comparison with baseline */}
              <div className="inspector-section">
                <div className="inspector-section-title">
                  <span>
                    Состав относительно базы
                    {baselineBatch ? ` (${baselineBatch.batch_code})` : ""}
                  </span>
                  <span className="mono muted">
                    Сумма {formatNum(inspectedCandidate.mass_sum_pct, 2)}%
                  </span>
                </div>
                <div className="surface">
                  <table className="data-table">
                    <thead>
                      <tr>
                        <th>Компонент</th>
                        <th className="num">База, %</th>
                        <th className="num">Кандидат, %</th>
                        <th className="num">Дельта, %</th>
                      </tr>
                    </thead>
                    <tbody>
                      {comparisonRows.map((row) => (
                        <tr key={row.code}>
                          <td>
                            <div className="cell-primary">{row.name}</div>
                            <div className="cell-sub mono">{row.code}</div>
                          </td>
                          <td className="num mono muted">{formatNum(row.base, 2)}</td>
                          <td className="num mono cell-primary">
                            {formatNum(row.cand, 2)}
                          </td>
                          <td
                            className={`num mono ${
                              row.delta > 0.05
                                ? "delta-pos"
                                : row.delta < -0.05
                                  ? "delta-neg"
                                  : "delta-zero"
                            }`}
                          >
                            {row.delta > 0.005 ? "+" : ""}
                            {formatNum(row.delta, 2)}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>

              {/* Process parameters if present */}
              {Object.keys(inspectedCandidate.process_params).length > 0 && (
                <div className="inspector-section">
                  <div className="inspector-section-title">Технологические параметры</div>
                  <div className="surface">
                    <table className="data-table">
                      <tbody>
                        {Object.entries(inspectedCandidate.process_params).map(
                          ([key, val]) => (
                            <tr key={key}>
                              <td>{key}</td>
                              <td className="num mono">{formatNum(val, 2)}</td>
                            </tr>
                          ),
                        )}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}

              {/* 2. Predicted properties with MAPIE 90% */}
              <div className="inspector-section">
                <div className="inspector-section-title">
                  <span>Прогноз свойств (MAPIE 90%)</span>
                </div>
                <div className="surface">
                  <table className="data-table">
                    <thead>
                      <tr>
                        <th>Показатель</th>
                        <th className="num">Прогноз</th>
                        <th className="num">MAPIE 90%</th>
                        <th>Статус</th>
                      </tr>
                    </thead>
                    <tbody>
                      {Object.entries(inspectedCandidate.predictions).map(
                        ([propName, interval]) => {
                          const comp = inspectedCandidate.compliance[propName] ?? "PASS";
                          const spec = targetSpecMap.get(propName);
                          return (
                            <tr key={propName}>
                              <td>
                                <div className="cell-primary">{propName}</div>
                                {spec?.unit && !propertyContainsUnit(propName, spec.unit) && (
                                  <div className="cell-sub">{spec.unit}</div>
                                )}
                              </td>
                              <td className="num mono cell-primary">
                                {formatNum(interval.y_hat, 2)}
                              </td>
                              <td className="num mono muted">
                                [{formatNum(interval.y_low, 2)};{" "}
                                {formatNum(interval.y_high, 2)}]
                              </td>
                              <td>
                                <GoalComplianceBadge status={comp} compact />
                              </td>
                            </tr>
                          );
                        },
                      )}
                    </tbody>
                  </table>
                </div>
              </div>

              {/* 3. Active Learning Lab Feedback */}
              <div className="inspector-section">
                <div className="inspector-section-title">
                  <span>Факт лаборатории</span>
                  <div>
                    <input
                      ref={feedbackFileRef}
                      type="file"
                      accept=".xlsx"
                      className="file-input-hidden"
                      onChange={(e) => {
                        const f = e.target.files?.[0] ?? null;
                        void handleUploadFeedbackXlsx(f);
                        e.target.value = "";
                      }}
                    />
                    <button
                      type="button"
                      className="btn-ghost btn-xs"
                      disabled={uploadingFeedbackXlsx}
                      onClick={() => feedbackFileRef.current?.click()}
                    >
                      {uploadingFeedbackXlsx ? "Загрузка…" : "Загрузить бланк XLSX"}
                    </button>
                  </div>
                </div>

                <form
                  className="surface surface-body stack-sm"
                  onSubmit={(e) => void handleSubmitFeedback(e)}
                >
                  <div className="form-grid-2">
                    {Object.keys(inspectedCandidate.predictions).map((propName) => (
                      <div key={propName} className="field">
                        <label className="field-label">{propName} (факт)</label>
                        <input
                          type="text"
                          className="input input-sm mono"
                          placeholder={formatNum(
                            inspectedCandidate.predictions[propName].y_hat,
                            2,
                          )}
                          value={measuredValues[propName] ?? ""}
                          onChange={(e) =>
                            setMeasuredValues((prev) => ({
                              ...prev,
                              [propName]: e.target.value,
                            }))
                          }
                        />
                      </div>
                    ))}
                  </div>

                  <div className="field">
                    <label className="field-label">Примечание технолога</label>
                    <input
                      type="text"
                      className="input input-sm"
                      placeholder="Наблюдения при замесе или испытании"
                      value={feedbackNote}
                      onChange={(e) => setFeedbackNote(e.target.value)}
                    />
                  </div>

                  <div className="toolbar">
                    <label className="checkbox-row">
                      <input
                        type="checkbox"
                        checked={triggerNextIter}
                        onChange={(e) => setTriggerNextIter(e.target.checked)}
                      />
                      Пересчитать следующую итерацию
                    </label>
                    <button
                      type="submit"
                      className="btn-primary btn-sm"
                      disabled={submittingFeedback}
                    >
                      {submittingFeedback ? "Сохранение…" : "Внести факт"}
                    </button>
                  </div>
                </form>
              </div>
            </div>

            <div className="slide-over-footer">
              <button
                type="button"
                className="btn-secondary btn-sm"
                disabled={downloadingFormat !== null}
                onClick={() => void handleDownloadPassport("pdf")}
              >
                Паспорт PDF
              </button>
              <button
                type="button"
                className="btn-secondary btn-sm"
                disabled={downloadingFormat !== null}
                onClick={() => void handleDownloadPassport("xlsx")}
              >
                Бланк XLSX
              </button>
            </div>
          </aside>
        </div>
      )}
    </div>
  );
}
