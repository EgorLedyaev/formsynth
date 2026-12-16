import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { FormEvent } from "react";
import { ApiError, apiClient } from "../api/client";
import type {
  BatchOut,
  GoalComplianceStatus,
  OptimizationCandidateOut,
  OptimizationRunDetailOut,
  ProjectOut,
  RetrotestRunDetailOut,
  SplitMode,
  TargetSpecOut,
} from "../api/types";
import { ActualVsPredictedChart } from "../components/ActualVsPredictedChart";
import type { AppRoute } from "../components/AppShell";
import { DoeGeneratorModal } from "../components/DoeGeneratorModal";
import { FeatureContributionBars } from "../components/FeatureContributionBars";
import { ParetoFrontChart } from "../components/ParetoFrontChart";
import {
  formatActualEngine,
  GoalComplianceBadge,
  OodStatusBadge,
} from "../components/StatusBadges";
import {
  useArrowListNavigation,
  useBodyScrollLock,
  useEscapeKey,
} from "../components/useEscapeKey";
import { WhatIfSimulatorPanel } from "../components/WhatIfSimulatorPanel";
import type { WhatIfSeed } from "../components/WhatIfSimulatorPanel";
import { useProjectCache } from "../state/projectCache";

interface ModelAndDesignPageProps {
  project: ProjectOut;
  onJobsUpdated: () => Promise<void>;
  onNavigate: (route: AppRoute, projectId?: string) => void;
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
  const cache = useProjectCache();
  const entry = cache.getEntry(project.id);

  const batches = entry.batches ?? [];
  const ingredients = entry.ingredients ?? [];
  const targets = entry.targets ?? [];
  const retroRuns = entry.retroRuns ?? [];
  const optRuns = entry.optRuns ?? [];

  const [selectedRetroRunId, setSelectedRetroRunId] = useState<string | null>(null);
  const [selectedOptRunId, setSelectedOptRunId] = useState<string | null>(null);

  const effectiveRetroRunId = useMemo(() => {
    if (selectedRetroRunId && retroRuns.some((r) => r.id === selectedRetroRunId)) {
      return selectedRetroRunId;
    }
    return (
      retroRuns.find((r) => r.status === "SUCCEEDED")?.id ??
      retroRuns[0]?.id ??
      null
    );
  }, [selectedRetroRunId, retroRuns]);

  const effectiveOptRunId = useMemo(() => {
    if (selectedOptRunId && optRuns.some((r) => r.id === selectedOptRunId)) {
      return selectedOptRunId;
    }
    return (
      optRuns.find((r) => r.status === "SUCCEEDED")?.id ??
      optRuns[0]?.id ??
      null
    );
  }, [selectedOptRunId, optRuns]);

  const retroDetail: RetrotestRunDetailOut | null =
    effectiveRetroRunId !== null
      ? (entry.retroDetails[effectiveRetroRunId] ?? null)
      : null;

  const optDetail: OptimizationRunDetailOut | null =
    effectiveOptRunId !== null
      ? (entry.optDetails[effectiveOptRunId] ?? null)
      : null;

  const isInitialCached = cache.hasScopes(project.id, [
    "batches",
    "materials",
    "retrotest",
    "optimization",
  ]);
  const [loading, setLoading] = useState<boolean>(!isInitialCached);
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

  // Side-by-side comparison (up to 2 candidates)
  const [compareCodes, setCompareCodes] = useState<string[]>([]);
  const [compareModalOpen, setCompareModalOpen] = useState<boolean>(false);

  // Interactive What-If simulator panel
  const [whatIfOpen, setWhatIfOpen] = useState<boolean>(false);
  const [whatIfSeed, setWhatIfSeed] = useState<WhatIfSeed | null>(null);

  // Cold-Start DoE modal
  const [doeOpen, setDoeOpen] = useState<boolean>(false);

  // Lab weigh-out calculator inside Candidate Inspector (grams)
  const [weighGramsStr, setWeighGramsStr] = useState<string>("1000");

  // Active Learning inside Candidate Inspector
  const [measuredValues, setMeasuredValues] = useState<Record<string, string>>({});
  const [feedbackNote, setFeedbackNote] = useState<string>("");
  const [triggerNextIter, setTriggerNextIter] = useState<boolean>(true);
  const [submittingFeedback, setSubmittingFeedback] = useState<boolean>(false);
  const [uploadingFeedbackXlsx, setUploadingFeedbackXlsx] = useState<boolean>(false);

  const loadRetroDetail = useCallback(
    async (runId: string, force = false): Promise<void> => {
      setSelectedRetroRunId(runId);
      const detail = await cache.loadRetroDetail(project.id, runId, force);
      if (detail.target_names.length > 0) {
        setSelectedRetroProp((prev) =>
          detail.target_names.includes(prev) ? prev : detail.target_names[0],
        );
      }
    },
    [cache, project.id],
  );

  const loadOptDetail = useCallback(
    async (runId: string, force = false): Promise<void> => {
      setSelectedOptRunId(runId);
      const detail = await cache.loadOptDetail(project.id, runId, force);
      if (detail.primary_property_name) {
        setPrimaryProp(detail.primary_property_name);
      }
      if (detail.baseline_batch_id) {
        setBaselineBatchId(detail.baseline_batch_id);
      }
    },
    [cache, project.id],
  );

  const loadAll = useCallback(
    async (force = false): Promise<void> => {
      if (
        force ||
        !cache.hasScopes(project.id, [
          "batches",
          "materials",
          "retrotest",
          "optimization",
        ])
      ) {
        setLoading(true);
      }
      setErrorMessage(null);
      try {
        await cache.ensureScopes(
          project.id,
          ["batches", "materials", "retrotest", "optimization"],
          force,
        );
      } catch (err: unknown) {
        setErrorMessage(
          err instanceof ApiError
            ? err.detail
            : "Не удалось загрузить данные модели и подбора.",
        );
      } finally {
        setLoading(false);
      }
    },
    [cache, project.id],
  );

  useEffect(() => {
    setInspectedCode(null);
    setCompareCodes([]);
    setCompareModalOpen(false);
    setWhatIfOpen(false);
    setWhatIfSeed(null);
    setDoeOpen(false);
    setParityExpanded(false);
    setNotice(null);
    setSelectedRetroRunId(null);
    setSelectedOptRunId(null);
    void loadAll(false);
  }, [loadAll]);

  // Keep toolbar baseline selector synchronized with active optimization run's baseline_batch_id
  useEffect(() => {
    const nonExcluded = batches.filter((b) => !b.excluded_from_training);
    if (
      optDetail?.baseline_batch_id &&
      batches.some((b) => b.id === optDetail.baseline_batch_id)
    ) {
      setBaselineBatchId(optDetail.baseline_batch_id);
      return;
    }
    if (nonExcluded.length > 0) {
      setBaselineBatchId((prev) =>
        prev && nonExcluded.some((b) => b.id === prev) ? prev : nonExcluded[0].id,
      );
    }
  }, [batches, optDetail?.id, optDetail?.baseline_batch_id]);

  // Keep primary property selector synchronized with active optimization run / targets
  useEffect(() => {
    if (optDetail?.primary_property_name) {
      setPrimaryProp(optDetail.primary_property_name);
      return;
    }
    if (targets.length > 0) {
      setPrimaryProp((prev) =>
        prev && targets.some((t) => t.property_name === prev)
          ? prev
          : targets[0].property_name,
      );
    }
  }, [targets, optDetail?.id, optDetail?.primary_property_name]);

  // Keep selected retrotest property valid
  useEffect(() => {
    if (retroDetail && retroDetail.target_names.length > 0) {
      setSelectedRetroProp((prev) =>
        retroDetail.target_names.includes(prev) ? prev : retroDetail.target_names[0],
      );
    }
  }, [retroDetail]);

  // Ensure detail is loaded if user switches to a run not yet cached
  useEffect(() => {
    if (effectiveRetroRunId && !entry.retroDetails[effectiveRetroRunId]) {
      void cache.loadRetroDetail(project.id, effectiveRetroRunId, false);
    }
  }, [cache, project.id, effectiveRetroRunId, entry.retroDetails]);

  useEffect(() => {
    if (effectiveOptRunId && !entry.optDetails[effectiveOptRunId]) {
      void cache.loadOptDetail(project.id, effectiveOptRunId, false);
    }
  }, [cache, project.id, effectiveOptRunId, entry.optDetails]);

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
    setCompareModalOpen(false);
  }, []);

  useEscapeKey(
    (inspectedCandidate !== null || compareModalOpen) && !doeOpen,
    closeInspector,
  );
  useBodyScrollLock(inspectedCandidate !== null || compareModalOpen);

  const comparedCandidates = useMemo<OptimizationCandidateOut[]>(() => {
    return compareCodes
      .map((code) => candidates.find((c) => c.candidate_code === code))
      .filter((c): c is OptimizationCandidateOut => c !== undefined);
  }, [compareCodes, candidates]);

  function toggleCompareCode(code: string): void {
    setCompareCodes((prev) => {
      if (prev.includes(code)) {
        return prev.filter((item) => item !== code);
      }
      if (prev.length >= 2) {
        return [prev[1], code];
      }
      return [...prev, code];
    });
  }

  function handleOpenInWhatIf(cand: OptimizationCandidateOut): void {
    setWhatIfSeed({
      label: `Кандидат ${cand.candidate_code}`,
      shares: { ...cand.ingredient_shares },
      processParams: { ...cand.process_params },
      nonce: Date.now(),
    });
    setWhatIfOpen(true);
    setInspectedCode(null);
  }

  const handleSelectCandidateCode = useCallback((code: string): void => {
    setInspectedCode(code);
  }, []);

  const handleSelectRetroPoint = useCallback(
    (pt: { row_index: number } | null): void => {
      setHighlightedRetroRow(pt ? pt.row_index : null);
    },
    [],
  );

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
    candidates.length > 0 && !doeOpen,
  );

  const activeBatchCount = useMemo(
    () => batches.filter((b) => !b.excluded_from_training).length,
    [batches],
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
          const updatedList = await apiClient.listRetrotests(project.id);
          cache.updateEntry(project.id, (prev) => ({
            ...prev,
            retroRuns: updatedList,
            retroDetails: { ...prev.retroDetails, [detail.id]: detail },
          }));
          setSelectedRetroRunId(detail.id);
          if (detail.target_names.length > 0) {
            setSelectedRetroProp(detail.target_names[0]);
          }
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
          const updatedList = await apiClient.listOptimizations(project.id);
          cache.updateEntry(project.id, (prev) => ({
            ...prev,
            optRuns: updatedList,
            optDetails: { ...prev.optDetails, [detail.id]: detail },
          }));
          setSelectedOptRunId(detail.id);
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

  async function handleDownloadBatchSheet(
    cand: OptimizationCandidateOut,
    batchMassG: number,
  ): Promise<void> {
    if (!optDetail) {
      return;
    }
    const resolvedMass =
      Number.isFinite(batchMassG) && batchMassG > 0 ? batchMassG : 1000;
    setDownloadingFormat("batch-sheet");
    setErrorMessage(null);
    try {
      const blob = await apiClient.downloadCandidateBatchSheet(
        project.id,
        optDetail.id,
        cand.id,
        resolvedMass,
      );
      triggerBlobDownload(
        blob,
        `batch_sheet_${cand.candidate_code}_${Math.round(resolvedMass)}g.xlsx`,
      );
    } catch (err: unknown) {
      setErrorMessage(
        err instanceof ApiError
          ? err.detail
          : "Не удалось сформировать карту варки XLSX.",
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
      cache.invalidateScopes(project.id, ["batches"]);
      if (res.next_run) {
        for (let i = 0; i < 60; i += 1) {
          const nextDetail = await apiClient.getOptimization(
            project.id,
            res.next_run.run_id,
          );
          if (nextDetail.status === "SUCCEEDED") {
            const list = await apiClient.listOptimizations(project.id);
            cache.updateEntry(project.id, (prev) => ({
              ...prev,
              optRuns: list,
              optDetails: { ...prev.optDetails, [nextDetail.id]: nextDetail },
            }));
            setSelectedOptRunId(nextDetail.id);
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
      await loadOptDetail(optDetail.id, true);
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
      cache.invalidateScopes(project.id, ["batches"]);
      if (res.next_run) {
        for (let i = 0; i < 60; i += 1) {
          const nextDetail = await apiClient.getOptimization(
            project.id,
            res.next_run.run_id,
          );
          if (nextDetail.status === "SUCCEEDED") {
            const list = await apiClient.listOptimizations(project.id);
            cache.updateEntry(project.id, (prev) => ({
              ...prev,
              optRuns: list,
              optDetails: { ...prev.optDetails, [nextDetail.id]: nextDetail },
            }));
            setSelectedOptRunId(nextDetail.id);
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
      await loadOptDetail(optDetail.id, true);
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
              В проекте нет исторических замесов (для обучения модели требуется минимум 5
              активных варок). Сформируйте стартовый план эксперимента (DoE) с равномерным
              покрытием допустимой области рецептур или загрузите лабораторный журнал.
            </p>
            <div className="inline-row">
              <button
                type="button"
                className="btn-primary btn-sm"
                onClick={() => setDoeOpen(true)}
              >
                Стартовый план эксперимента (DoE)
              </button>
              <button
                type="button"
                className="btn-secondary btn-sm"
                onClick={() => onNavigate("batches")}
              >
                Перейти в журнал замесов
              </button>
            </div>
          </div>
        </div>

        <DoeGeneratorModal
          open={doeOpen}
          project={project}
          ingredients={ingredients}
          onClose={() => setDoeOpen(false)}
        />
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

      {activeBatchCount < 5 && (
        <div className="banner banner-warn cold-start-banner" role="status">
          <span>
            Недостаточно данных для обучения: активных замесов {activeBatchCount} из
            минимум 5. Сгенерируйте стартовый план эксперимента (DoE) или пополните
            лабораторный журнал.
          </span>
          <div className="inline-row">
            <button
              type="button"
              className="btn-primary btn-sm"
              onClick={() => setDoeOpen(true)}
            >
              Стартовый план эксперимента (DoE)
            </button>
            <button
              type="button"
              className="btn-secondary btn-sm"
              onClick={() => onNavigate("batches")}
            >
              Перейти в журнал замесов
            </button>
          </div>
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
              <span
                className="trust-label"
                title={
                  retroDetail
                    ? `Конформная калибровка интервала · движок: ${formatActualEngine(
                        retroDetail.actual_engine,
                        retroDetail.compute_backend,
                      )}`
                    : "Фактическая доля замеров, попавших в 90% доверительный интервал"
                }
              >
                Надёжность интервала (цель 90%)
              </span>
              <span className="trust-value">
                {(activeRetroMetric.picp * 100).toFixed(1)}%
              </span>
            </div>

            {retroDetail.split_strategy_applied === "group_kfold_by_formulation" &&
              retroDetail.n_unique_formulations !== null &&
              retroDetail.n_unique_formulations !== undefined && (
                <>
                  <div className="trust-divider" aria-hidden="true" />
                  <div className="trust-metric">
                    <span className="trust-label">Схема проверки</span>
                    <span className="cell-sub" style={{ color: "var(--text-primary)" }}>
                      Групповая проверка по {retroDetail.n_unique_formulations} уник. рецептурам
                      (без утечки повторов)
                    </span>
                  </div>
                </>
              )}

            {retroDetail.mode === "time_split" &&
              retroDetail.overlap_formulations_pct !== null &&
              retroDetail.overlap_formulations_pct !== undefined &&
              retroDetail.overlap_formulations_pct > 0 && (
                <>
                  <div className="trust-divider" aria-hidden="true" />
                  <div className="trust-metric">
                    <span className="trust-label">Повторы в тесте</span>
                    <span className="cell-sub mono">
                      {retroDetail.overlap_formulations_pct.toFixed(1)}% составов из истории
                    </span>
                  </div>
                </>
              )}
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
              <span className="count-muted">
                {formatActualEngine(
                  retroDetail.actual_engine,
                  retroDetail.compute_backend,
                )}
              </span>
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
              onSelectPoint={handleSelectRetroPoint}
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
                        <th title="Зона применимости модели">Зона</th>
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

        <div className="inline-row">
          <button
            type="button"
            className={`btn-secondary btn-sm ${whatIfOpen ? "is-active" : ""}`}
            onClick={() => setWhatIfOpen((prev) => !prev)}
          >
            {whatIfOpen ? "Скрыть «Что если»" : "Симулятор «Что если»"}
          </button>
          <button
            type="button"
            className="btn-primary btn-sm"
            disabled={runningOpt}
            onClick={() => void handleRunOptimization()}
          >
            {runningOpt ? "Подбор рецептур…" : "Подобрать рецептуры"}
          </button>
        </div>
      </div>

      {/* INTERACTIVE WHAT-IF SIMULATOR */}
      {whatIfOpen && (
        <WhatIfSimulatorPanel
          project={project}
          ingredients={ingredients}
          batches={batches}
          targets={targets}
          baselineBatch={baselineBatch}
          ingredientNameMap={ingredientNameMap}
          externalSeed={whatIfSeed}
          onClose={() => setWhatIfOpen(false)}
        />
      )}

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
                  onSelectCandidate={handleSelectCandidateCode}
                />
              </div>
            </section>

            {/* RIGHT: Ranked Candidates Table */}
            <section className="surface" aria-label="Ранжированный список кандидатов">
              <div className="surface-header">
                <h2>Кандидаты ({candidates.length})</h2>
                <div className="inline-row" style={{ gap: 6 }}>
                  {compareCodes.length > 0 && (
                    <>
                      <button
                        type="button"
                        className="btn-secondary btn-xs"
                        disabled={comparedCandidates.length !== 2}
                        onClick={() => setCompareModalOpen(true)}
                      >
                        Сравнить ({comparedCandidates.length}/2)
                      </button>
                      <button
                        type="button"
                        className="btn-ghost btn-xs"
                        onClick={() => setCompareCodes([])}
                      >
                        Сбросить
                      </button>
                    </>
                  )}
                  <span className="muted" style={{ fontSize: 12 }}>
                    Клик или ↑/↓ — открыть состав
                  </span>
                </div>
              </div>

              <div className="table-scroll">
                <table className="data-table candidates-table">
                  <thead>
                    <tr>
                      <th className="compare-check-cell" aria-label="Выбор для сравнения" />
                      <th className="num">№</th>
                      <th>Код</th>
                      <th>ГОСТ/ТУ</th>
                      <th className="num">Себестоимость</th>
                      <th className="num">К базе</th>
                      <th title="Зона применимости модели">Зона</th>
                    </tr>
                  </thead>
                  <tbody>
                    {candidates.map((cand) => {
                      const status = overallCompliance(cand.compliance);
                      const isSelected =
                        inspectedCode === cand.candidate_code ||
                        hoveredCandidateCode === cand.candidate_code;
                      const isCompared = compareCodes.includes(cand.candidate_code);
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
                          <td
                            className="compare-check-cell"
                            onClick={(e) => e.stopPropagation()}
                          >
                            <input
                              type="checkbox"
                              aria-label={`Выбрать ${cand.candidate_code} для сравнения`}
                              checked={isCompared}
                              onChange={() => toggleCompareCode(cand.candidate_code)}
                            />
                          </td>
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
              {/* 1. Recipe comparison with baseline + Lab Weigh-Out Calculator */}
              {(() => {
                const parsedWeigh = Number(weighGramsStr.replace(",", "."));
                const weighGrams =
                  Number.isFinite(parsedWeigh) && parsedWeigh > 0 ? parsedWeigh : 0;
                return (
                  <div className="inspector-section">
                    <div className="inspector-section-title">
                      <span>
                        Состав относительно базы
                        {baselineBatch ? ` (${baselineBatch.batch_code})` : ""}
                      </span>
                      <div className="inline-row" style={{ gap: 6 }}>
                        <label className="weigh-control">
                          <span>Навеска, г</span>
                          <input
                            type="number"
                            min={1}
                            step={50}
                            aria-label="Навеска для лаборатории, г"
                            className="weigh-input mono"
                            value={weighGramsStr}
                            onChange={(e) => setWeighGramsStr(e.target.value)}
                          />
                        </label>
                        <button
                          type="button"
                          className="btn-secondary btn-xs"
                          disabled={downloadingFormat !== null || weighGrams <= 0}
                          onClick={() =>
                            void handleDownloadBatchSheet(inspectedCandidate, weighGrams)
                          }
                        >
                          {downloadingFormat === "batch-sheet"
                            ? "Формирование…"
                            : "Карта варки (XLSX)"}
                        </button>
                      </div>
                    </div>
                    <div className="surface">
                      <table className="data-table">
                        <thead>
                          <tr>
                            <th>Компонент</th>
                            <th className="num">База, %</th>
                            <th className="num">Кандидат, %</th>
                            <th className="num">Навеска, г</th>
                            <th className="num">Дельта, %</th>
                          </tr>
                        </thead>
                        <tbody>
                          {comparisonRows.map((row) => {
                            const grams = (row.cand / 100) * weighGrams;
                            const gramDigits = grams > 0 && grams < 10 ? 2 : 1;
                            return (
                              <tr key={row.code}>
                                <td>
                                  <div className="cell-primary">{row.name}</div>
                                  <div className="cell-sub mono">{row.code}</div>
                                </td>
                                <td className="num mono muted">
                                  {formatNum(row.base, 2)}
                                </td>
                                <td className="num mono cell-primary">
                                  {formatNum(row.cand, 2)}
                                </td>
                                <td className="num mono">
                                  {weighGrams > 0 ? formatNum(grams, gramDigits) : "—"}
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
                            );
                          })}
                        </tbody>
                        <tfoot>
                          <tr>
                            <td>Итого</td>
                            <td className="num mono muted">100,00</td>
                            <td className="num mono">
                              {formatNum(inspectedCandidate.mass_sum_pct, 2)}
                            </td>
                            <td className="num mono">
                              {weighGrams > 0 ? formatNum(weighGrams, 1) : "—"}
                            </td>
                            <td className="num mono muted">—</td>
                          </tr>
                        </tfoot>
                      </table>
                    </div>
                  </div>
                );
              })()}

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

              {/* 2. Predicted properties with 90% interval */}
              <div className="inspector-section">
                <div className="inspector-section-title">
                  <span>Прогноз свойств (интервал 90%)</span>
                </div>
                <div className="surface">
                  <table className="data-table">
                    <thead>
                      <tr>
                        <th>Показатель</th>
                        <th className="num">Прогноз</th>
                        <th className="num">Интервал 90%</th>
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

              {/* 2b. Per-ingredient explainability vs baseline */}
              <FeatureContributionBars
                contributionsByTarget={inspectedCandidate.feature_contributions}
                ingredientNameMap={ingredientNameMap}
                defaultTarget={primaryPropEffective}
              />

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
                          placeholder={`Прогноз: ${formatNum(
                            inspectedCandidate.predictions[propName].y_hat,
                            2,
                          )}`}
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
                className="btn-primary btn-sm"
                onClick={() => handleOpenInWhatIf(inspectedCandidate)}
              >
                Открыть в симуляторе
              </button>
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

      {/* MODAL: Сравнение 2 кандидатов бок о бок */}
      {compareModalOpen && comparedCandidates.length === 2 && (
        <div
          className="overlay-backdrop is-center"
          role="presentation"
          onClick={() => setCompareModalOpen(false)}
        >
          <div
            className="modal-dialog modal-wide"
            role="dialog"
            aria-modal="true"
            aria-label="Сравнение двух кандидатов"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="modal-header">
              <h2 className="mono">
                Сравнение: {comparedCandidates[0].candidate_code} vs{" "}
                {comparedCandidates[1].candidate_code}
              </h2>
              <button
                type="button"
                className="icon-close-btn"
                aria-label="Закрыть сравнение"
                onClick={() => setCompareModalOpen(false)}
              >
                ×
              </button>
            </div>

            <div className="modal-body">
              {(() => {
                const [cA, cB] = comparedCandidates;
                const allIngCodes = Array.from(
                  new Set([
                    ...Object.keys(cA.ingredient_shares),
                    ...Object.keys(cB.ingredient_shares),
                  ]),
                ).filter(
                  (code) =>
                    (cA.ingredient_shares[code] ?? 0) > 0.001 ||
                    (cB.ingredient_shares[code] ?? 0) > 0.001,
                );
                const allProps = Array.from(
                  new Set([
                    ...Object.keys(cA.predictions),
                    ...Object.keys(cB.predictions),
                  ]),
                );
                const costDelta = cB.cost_per_ton_rub - cA.cost_per_ton_rub;
                return (
                  <div className="stack">
                    <div className="surface">
                      <table className="data-table">
                        <thead>
                          <tr>
                            <th>Параметр</th>
                            <th className="num mono">{cA.candidate_code}</th>
                            <th className="num mono">{cB.candidate_code}</th>
                            <th className="num">Разница (2 − 1)</th>
                          </tr>
                        </thead>
                        <tbody>
                          <tr>
                            <td className="cell-primary">Себестоимость</td>
                            <td className="num mono">
                              {formatRub(cA.cost_per_ton_rub)}
                            </td>
                            <td className="num mono">
                              {formatRub(cB.cost_per_ton_rub)}
                            </td>
                            <td
                              className={`num mono ${
                                costDelta < -1
                                  ? "delta-pos"
                                  : costDelta > 1
                                    ? "delta-neg"
                                    : "delta-zero"
                              }`}
                            >
                              {costDelta > 0 ? "+" : costDelta < 0 ? "−" : ""}
                              {Math.round(Math.abs(costDelta)).toLocaleString("ru-RU")}{" "}
                              ₽/т
                            </td>
                          </tr>
                          <tr>
                            <td className="cell-primary">ГОСТ/ТУ</td>
                            <td className="num">
                              <GoalComplianceBadge
                                status={overallCompliance(cA.compliance)}
                                compact
                              />
                            </td>
                            <td className="num">
                              <GoalComplianceBadge
                                status={overallCompliance(cB.compliance)}
                                compact
                              />
                            </td>
                            <td className="num muted">—</td>
                          </tr>
                          <tr>
                            <td className="cell-primary">Зона применимости</td>
                            <td className="num">
                              <OodStatusBadge status={cA.ood_status} />
                            </td>
                            <td className="num">
                              <OodStatusBadge status={cB.ood_status} />
                            </td>
                            <td className="num muted">—</td>
                          </tr>
                        </tbody>
                      </table>
                    </div>

                    <div className="inspector-section">
                      <div className="inspector-section-title">Состав рецептур, %</div>
                      <div className="surface">
                        <table className="data-table">
                          <thead>
                            <tr>
                              <th>Компонент</th>
                              <th className="num mono">{cA.candidate_code}, %</th>
                              <th className="num mono">{cB.candidate_code}, %</th>
                              <th className="num">Δ, %</th>
                            </tr>
                          </thead>
                          <tbody>
                            {allIngCodes.map((code) => {
                              const va = cA.ingredient_shares[code] ?? 0;
                              const vb = cB.ingredient_shares[code] ?? 0;
                              const diff = vb - va;
                              return (
                                <tr key={code}>
                                  <td>
                                    <div className="cell-primary">
                                      {ingredientNameMap.get(code) ?? code}
                                    </div>
                                    <div className="cell-sub mono">{code}</div>
                                  </td>
                                  <td className="num mono">{formatNum(va, 2)}</td>
                                  <td className="num mono">{formatNum(vb, 2)}</td>
                                  <td
                                    className={`num mono ${
                                      diff > 0.05
                                        ? "delta-pos"
                                        : diff < -0.05
                                          ? "delta-neg"
                                          : "delta-zero"
                                    }`}
                                  >
                                    {diff > 0.005 ? "+" : ""}
                                    {formatNum(diff, 2)}
                                  </td>
                                </tr>
                              );
                            })}
                          </tbody>
                        </table>
                      </div>
                    </div>

                    <div className="inspector-section">
                      <div className="inspector-section-title">
                        Прогноз свойств (интервал 90%)
                      </div>
                      <div className="surface">
                        <table className="data-table">
                          <thead>
                            <tr>
                              <th>Показатель</th>
                              <th className="num mono">{cA.candidate_code}</th>
                              <th className="num mono">{cB.candidate_code}</th>
                              <th className="num">Δ прогноза</th>
                            </tr>
                          </thead>
                          <tbody>
                            {allProps.map((prop) => {
                              const ivA = cA.predictions[prop];
                              const ivB = cB.predictions[prop];
                              const dProp =
                                ivA && ivB ? ivB.y_hat - ivA.y_hat : null;
                              return (
                                <tr key={prop}>
                                  <td className="cell-primary">{prop}</td>
                                  <td className="num mono">
                                    {ivA ? (
                                      <>
                                        <div>{formatNum(ivA.y_hat, 2)}</div>
                                        <div className="cell-sub">
                                          [{formatNum(ivA.y_low, 2)};{" "}
                                          {formatNum(ivA.y_high, 2)}]
                                        </div>
                                      </>
                                    ) : (
                                      "—"
                                    )}
                                  </td>
                                  <td className="num mono">
                                    {ivB ? (
                                      <>
                                        <div>{formatNum(ivB.y_hat, 2)}</div>
                                        <div className="cell-sub">
                                          [{formatNum(ivB.y_low, 2)};{" "}
                                          {formatNum(ivB.y_high, 2)}]
                                        </div>
                                      </>
                                    ) : (
                                      "—"
                                    )}
                                  </td>
                                  <td className="num mono">
                                    {dProp !== null
                                      ? `${dProp > 0 ? "+" : ""}${formatNum(dProp, 2)}`
                                      : "—"}
                                  </td>
                                </tr>
                              );
                            })}
                          </tbody>
                        </table>
                      </div>
                    </div>
                  </div>
                );
              })()}
            </div>

            <div className="modal-footer">
              <button
                type="button"
                className="btn-secondary btn-sm"
                onClick={() => setCompareModalOpen(false)}
              >
                Закрыть
              </button>
            </div>
          </div>
        </div>
      )}

      <DoeGeneratorModal
        open={doeOpen}
        project={project}
        ingredients={ingredients}
        onClose={() => setDoeOpen(false)}
      />
    </div>
  );
}
