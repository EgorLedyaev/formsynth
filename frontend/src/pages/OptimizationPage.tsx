import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { DragEvent, FormEvent } from "react";
import { ApiError, apiClient } from "../api/client";
import type {
  ActiveLearningFeedbackOut,
  BatchOut,
  OptimizationCandidateOut,
  OptimizationRunCreate,
  OptimizationRunDetailOut,
  OptimizationRunSummaryOut,
  ProjectOut,
  TargetSpecOut,
} from "../api/types";
import { ParetoFrontChart } from "../components/ParetoFrontChart";
import {
  ComputeBackendBadge,
  GoalComplianceBadge,
  JobStatusBadge,
  OodStatusBadge,
} from "../components/StatusBadges";

interface OptimizationPageProps {
  project: ProjectOut;
  onJobsUpdated: () => Promise<void>;
}

interface ConfidenceOption {
  alpha: number;
  label: string;
}

type FeedbackTab = "manual" | "xlsx";

const CONFIDENCE_OPTIONS: readonly ConfidenceOption[] = [
  { alpha: 0.1, label: "90% (α = 0.10)" },
  { alpha: 0.2, label: "80% (α = 0.20)" },
  { alpha: 0.05, label: "95% (α = 0.05)" },
] as const;

const CANDIDATE_COUNTS: readonly number[] = [5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15] as const;

function todayIsoDate(): string {
  const now = new Date();
  const year = now.getFullYear();
  const month = String(now.getMonth() + 1).padStart(2, "0");
  const day = String(now.getDate()).padStart(2, "0");
  return `${year}-${month}-${day}`;
}

function formatNumber(value: number | null, digits = 2): string {
  if (value === null || !Number.isFinite(value)) {
    return "—";
  }
  return value.toLocaleString("ru-RU", {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  });
}

function formatRubPerTon(value: number | null): string {
  if (value === null || !Number.isFinite(value)) {
    return "—";
  }
  return `${Math.round(value).toLocaleString("ru-RU")} ₽/т`;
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

function runStatusShort(status: OptimizationRunSummaryOut["status"]): string {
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

function isFullPassCandidate(candidate: OptimizationCandidateOut): boolean {
  const values = Object.values(candidate.compliance);
  return values.length > 0 && values.every((status) => status === "PASS");
}

function parseMeasuredPropertyValue(raw: string): number | string | null {
  const trimmed = raw.trim();
  if (trimmed.length === 0) {
    return null;
  }
  if (trimmed.startsWith("<") || trimmed.startsWith(">")) {
    return trimmed;
  }
  const normalized = trimmed.replace(/\s+/g, "").replace(",", ".");
  const parsed = Number(normalized);
  if (!Number.isNaN(parsed) && Number.isFinite(parsed)) {
    return parsed;
  }
  return trimmed;
}

function collectCandidateProperties(
  run: OptimizationRunDetailOut | null,
  targets: readonly TargetSpecOut[],
): string[] {
  const seen = new Set<string>();
  const ordered: string[] = [];

  if (run?.primary_property_name && !seen.has(run.primary_property_name)) {
    seen.add(run.primary_property_name);
    ordered.push(run.primary_property_name);
  }
  for (const target of targets) {
    if (!target.is_cost_target && !seen.has(target.property_name)) {
      seen.add(target.property_name);
      ordered.push(target.property_name);
    }
  }
  if (run !== null) {
    for (const candidate of run.candidates) {
      for (const propName of Object.keys(candidate.predictions)) {
        if (!seen.has(propName)) {
          seen.add(propName);
          ordered.push(propName);
        }
      }
      for (const propName of Object.keys(candidate.compliance)) {
        if (!seen.has(propName)) {
          seen.add(propName);
          ordered.push(propName);
        }
      }
    }
  }
  return ordered;
}

function formatTargetBoundsHint(target: TargetSpecOut | undefined): string {
  if (!target) {
    return "";
  }
  const unitSuffix = target.unit ? ` ${target.unit}` : "";
  if (target.min_limit !== null && target.max_limit !== null) {
    return `ГОСТ/ТУ: ${target.min_limit}…${target.max_limit}${unitSuffix}`;
  }
  if (target.min_limit !== null) {
    return `ГОСТ/ТУ: ≥ ${target.min_limit}${unitSuffix}`;
  }
  if (target.max_limit !== null) {
    return `ГОСТ/ТУ: ≤ ${target.max_limit}${unitSuffix}`;
  }
  return target.unit ? `Ед.: ${target.unit}` : "";
}

export function OptimizationPage({ project, onJobsUpdated }: OptimizationPageProps) {
  // Context data (batches for baseline, targets for primary property & units)
  const [batches, setBatches] = useState<BatchOut[]>([]);
  const [targets, setTargets] = useState<TargetSpecOut[]>([]);
  const [loadingContext, setLoadingContext] = useState<boolean>(true);

  // Optimization run creation form state
  const [baselineBatchId, setBaselineBatchId] = useState<string>("");
  const [manualBaselineCost, setManualBaselineCost] = useState<string>("");
  const [nCandidates, setNCandidates] = useState<number>(10);
  const [primaryPropertyInput, setPrimaryPropertyInput] = useState<string>("");
  const [alpha, setAlpha] = useState<number>(0.1);
  const [excludeMassBalanceErrors, setExcludeMassBalanceErrors] = useState<boolean>(false);

  // Runs history & active run detail
  const [runs, setRuns] = useState<OptimizationRunSummaryOut[]>([]);
  const [selectedRunId, setSelectedRunId] = useState<string | null>(null);
  const [activeRun, setActiveRun] = useState<OptimizationRunDetailOut | null>(null);
  const [loadingRuns, setLoadingRuns] = useState<boolean>(true);
  const [loadingDetail, setLoadingDetail] = useState<boolean>(false);
  const [startingRun, setStartingRun] = useState<boolean>(false);
  const [downloadingFormat, setDownloadingFormat] = useState<"pdf" | "xlsx" | null>(null);

  // Chart <-> Table synchronization
  const [hoveredCandidateCode, setHoveredCandidateCode] = useState<string | null>(null);
  const [selectedCandidateCode, setSelectedCandidateCode] = useState<string | null>(null);

  // Active Learning feedback state
  const [feedbackTab, setFeedbackTab] = useState<FeedbackTab>("manual");
  const [feedbackCandidateCode, setFeedbackCandidateCode] = useState<string>("");
  const [feedbackDate, setFeedbackDate] = useState<string>(() => todayIsoDate());
  const [measuredInputs, setMeasuredInputs] = useState<Record<string, string>>({});
  const [actualParamInputs, setActualParamInputs] = useState<Record<string, string>>({});
  const [technologistNote, setTechnologistNote] = useState<string>("");
  const [triggerNextManual, setTriggerNextManual] = useState<boolean>(true);
  const [submittingManual, setSubmittingManual] = useState<boolean>(false);

  const [xlsxFile, setXlsxFile] = useState<File | null>(null);
  const [xlsxDragOver, setXlsxDragOver] = useState<boolean>(false);
  const [triggerNextXlsx, setTriggerNextXlsx] = useState<boolean>(true);
  const [uploadingXlsx, setUploadingXlsx] = useState<boolean>(false);

  // Page notifications
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [infoMessage, setInfoMessage] = useState<string | null>(null);

  const detailReqSeqRef = useRef<number>(0);
  const feedbackSectionRef = useRef<HTMLElement | null>(null);
  const xlsxInputRef = useRef<HTMLInputElement | null>(null);

  const nonCostTargets = useMemo(
    () => targets.filter((t) => !t.is_cost_target),
    [targets],
  );

  const targetByName = useMemo(() => {
    const map = new Map<string, TargetSpecOut>();
    for (const t of targets) {
      map.set(t.property_name, t);
    }
    return map;
  }, [targets]);

  const loadRunDetail = useCallback(
    async (
      runId: string,
      silent = false,
      rethrow = false,
    ): Promise<OptimizationRunDetailOut | null> => {
      const seq = detailReqSeqRef.current + 1;
      detailReqSeqRef.current = seq;
      if (!silent) {
        setLoadingDetail(true);
      }
      try {
        const detail = await apiClient.getOptimization(project.id, runId);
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
                  retrotest_run_id: detail.retrotest_run_id,
                  parent_run_id: detail.parent_run_id,
                  iteration_number: detail.iteration_number,
                  baseline_batch_id: detail.baseline_batch_id,
                  baseline_cost_per_ton_rub: detail.baseline_cost_per_ton_rub,
                  n_candidates: detail.n_candidates,
                  alpha: detail.alpha,
                  compute_backend: detail.compute_backend,
                  actual_engine: detail.actual_engine,
                  model_version: detail.model_version,
                  status: detail.status,
                  n_training_samples: detail.n_training_samples,
                  candidate_count: detail.candidate_count,
                  feedback_count: detail.feedback_count,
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
            setErrorMessage("Не удалось загрузить детали запуска оптимизации.");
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
        const list = await apiClient.listOptimizations(project.id);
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
          setErrorMessage("Не удалось загрузить историю итераций оптимизации.");
        }
      } finally {
        setLoadingRuns(false);
      }
    },
    [project.id, loadRunDetail],
  );

  const loadProjectContext = useCallback(async (): Promise<void> => {
    setLoadingContext(true);
    try {
      const [batchList, targetList] = await Promise.all([
        apiClient.listBatches(project.id),
        apiClient.listTargets(project.id),
      ]);
      setBatches(batchList.items);
      setTargets(targetList);
      const firstPrimary = targetList.find((t) => !t.is_cost_target)?.property_name ?? "";
      setPrimaryPropertyInput((prev) =>
        prev && targetList.some((t) => t.property_name === prev)
          ? prev
          : firstPrimary,
      );
    } catch (err: unknown) {
      setBatches([]);
      setTargets([]);
      if (err instanceof ApiError) {
        setErrorMessage(err.detail);
      } else {
        setErrorMessage(
          "Не удалось загрузить замесы и целевые допуски проекта.",
        );
      }
    } finally {
      setLoadingContext(false);
    }
  }, [project.id]);

  // Reset & reload on project switch
  useEffect(() => {
    setErrorMessage(null);
    setInfoMessage(null);
    setRuns([]);
    setSelectedRunId(null);
    setActiveRun(null);
    setBaselineBatchId("");
    setManualBaselineCost("");
    setPrimaryPropertyInput("");
    setHoveredCandidateCode(null);
    setSelectedCandidateCode(null);
    setFeedbackCandidateCode("");
    setMeasuredInputs({});
    setActualParamInputs({});
    setTechnologistNote("");
    setXlsxFile(null);

    void Promise.all([loadProjectContext(), loadRunsHistory()]);
  }, [project.id, loadProjectContext, loadRunsHistory]);

  // Keep feedback candidate selection aligned with active run candidates
  useEffect(() => {
    if (activeRun === null || activeRun.candidates.length === 0) {
      setFeedbackCandidateCode("");
      return;
    }
    setFeedbackCandidateCode((prev) => {
      if (prev && activeRun.candidates.some((c) => c.candidate_code === prev)) {
        return prev;
      }
      const firstUntested = activeRun.candidates.find(
        (c) => c.feedback_batch_id === null,
      );
      return (firstUntested ?? activeRun.candidates[0]).candidate_code;
    });
  }, [activeRun]);

  const activeRunId = activeRun?.id ?? null;
  const activeRunStatus = activeRun?.status ?? null;

  // Poll active run while PENDING or RUNNING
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
              const refreshedList = await apiClient.listOptimizations(project.id);
              if (!cancelled) {
                setRuns(refreshedList);
              }
            } catch {
              // Keep existing list on transient error
            }
            if (!cancelled) {
              if (updated.status === "SUCCEEDED") {
                setInfoMessage(
                  `Итерация #${updated.iteration_number} завершена: сформировано ${updated.candidates.length} кандидатов на Парето-фронте.`,
                );
                setErrorMessage(null);
              } else {
                setErrorMessage(
                  updated.error_message ??
                    "Выполнение байесовской оптимизации завершилось ошибкой.",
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
                : "Нет ответа от сервера при опросе статуса оптимизации.";
            setErrorMessage(
              `Опрос статуса оптимизации остановлен после 5 ошибок подряд: ${detail}`,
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

  const selectedBaselineBatch = useMemo(
    () => batches.find((b) => b.id === baselineBatchId) ?? null,
    [batches, baselineBatchId],
  );

  const candidateProperties = useMemo(
    () => collectCandidateProperties(activeRun, targets),
    [activeRun, targets],
  );

  const selectedFeedbackCandidate = useMemo(() => {
    if (activeRun === null || !feedbackCandidateCode) {
      return null;
    }
    return (
      activeRun.candidates.find((c) => c.candidate_code === feedbackCandidateCode) ??
      null
    );
  }, [activeRun, feedbackCandidateCode]);

  const activePrimaryPropertyName = useMemo(() => {
    if (activeRun?.primary_property_name) {
      return activeRun.primary_property_name;
    }
    const fromPareto = activeRun?.pareto_points[0]?.primary_property_name;
    if (fromPareto) {
      return fromPareto;
    }
    return candidateProperties[0] ?? "Ключевое свойство";
  }, [activeRun, candidateProperties]);

  const activePrimaryTarget = targetByName.get(activePrimaryPropertyName);

  const kpiStats = useMemo(() => {
    if (activeRun === null) {
      return null;
    }
    const candidates = activeRun.candidates;
    let bestSavingsRub: number | null = null;
    let bestSavingsPct: number | null = null;
    let fullPassCount = 0;
    let linkedCount = 0;

    for (const c of candidates) {
      if (isFullPassCandidate(c)) {
        fullPassCount += 1;
      }
      if (c.feedback_batch_id !== null) {
        linkedCount += 1;
      }
      if (
        c.savings_rub_per_ton !== null &&
        Number.isFinite(c.savings_rub_per_ton) &&
        (bestSavingsRub === null || c.savings_rub_per_ton > bestSavingsRub)
      ) {
        bestSavingsRub = c.savings_rub_per_ton;
        bestSavingsPct = c.savings_pct;
      }
    }

    return {
      bestSavingsRub,
      bestSavingsPct,
      fullPassCount,
      totalCandidates: candidates.length,
      linkedCount,
    };
  }, [activeRun]);

  async function handleStartOptimization(): Promise<void> {
    setErrorMessage(null);
    setInfoMessage(null);

    let parsedManualCost: number | null = null;
    const trimmedCost = manualBaselineCost.trim();
    if (trimmedCost.length > 0) {
      const val = Number(trimmedCost.replace(/\s+/g, "").replace(",", "."));
      if (Number.isNaN(val) || !Number.isFinite(val) || val <= 0) {
        setErrorMessage("Базовая себестоимость (₽/т) должна быть положительным числом.");
        return;
      }
      parsedManualCost = val;
    }

    const payload: OptimizationRunCreate = {
      baseline_batch_id: baselineBatchId.length > 0 ? baselineBatchId : null,
      baseline_cost_per_ton_rub: parsedManualCost,
      n_candidates: nCandidates,
      alpha,
      primary_property_name:
        primaryPropertyInput.length > 0 ? primaryPropertyInput : null,
      exclude_mass_balance_errors: excludeMassBalanceErrors,
    };

    setStartingRun(true);
    try {
      const accepted = await apiClient.startOptimization(project.id, payload);
      setInfoMessage(
        `Оптимизация (Итерация #${accepted.iteration_number}) поставлена в очередь ${accepted.queue} (run ${accepted.run_id.slice(0, 8)}).`,
      );
      setSelectedCandidateCode(null);
      setHoveredCandidateCode(null);
      await Promise.all([loadRunsHistory(accepted.run_id), onJobsUpdated()]);
    } catch (err: unknown) {
      if (err instanceof ApiError) {
        setErrorMessage(err.detail);
      } else {
        setErrorMessage("Не удалось запустить байесовскую оптимизацию.");
      }
    } finally {
      setStartingRun(false);
    }
  }

  function handleSelectRun(runId: string): void {
    setErrorMessage(null);
    setInfoMessage(null);
    setSelectedRunId(runId);
    setHoveredCandidateCode(null);
    setSelectedCandidateCode(null);
    void loadRunDetail(runId);
  }

  async function handleDownloadPassport(format: "pdf" | "xlsx"): Promise<void> {
    if (activeRun === null || activeRun.status !== "SUCCEEDED") {
      return;
    }
    setErrorMessage(null);
    setDownloadingFormat(format);
    try {
      const blob = await apiClient.downloadOptimizationPassport(
        project.id,
        activeRun.id,
        format,
      );
      const url = window.URL.createObjectURL(blob);
      const link = document.createElement("a");
      link.href = url;
      link.download = `passport_iter${activeRun.iteration_number}_${activeRun.id.slice(0, 8)}.${format}`;
      document.body.appendChild(link);
      link.click();
      link.remove();
      window.URL.revokeObjectURL(url);
    } catch (err: unknown) {
      if (err instanceof ApiError) {
        setErrorMessage(err.detail);
      } else {
        setErrorMessage(`Не удалось скачать Паспорт кандидатов (${format.toUpperCase()}).`);
      }
    } finally {
      setDownloadingFormat(null);
    }
  }

  function openFeedbackForCandidate(candidateCode: string): void {
    setFeedbackTab("manual");
    setFeedbackCandidateCode(candidateCode);
    setSelectedCandidateCode(candidateCode);
    setMeasuredInputs({});
    setActualParamInputs({});
    setTechnologistNote("");
    feedbackSectionRef.current?.scrollIntoView({ behavior: "smooth", block: "start" });
  }

  async function handleFeedbackSuccess(result: ActiveLearningFeedbackOut): Promise<void> {
    const linkedList =
      result.linked_candidate_codes.length > 0
        ? ` (${result.linked_candidate_codes.join(", ")})`
        : "";
    if (result.next_run !== null) {
      setInfoMessage(
        `Записано лабораторных замеров: ${result.recorded_batches}${linkedList}. Запущена следующая итерация #${result.next_run.iteration_number}.`,
      );
      await Promise.all([
        loadRunsHistory(result.next_run.run_id),
        loadProjectContext(),
        onJobsUpdated(),
      ]);
    } else {
      setInfoMessage(
        `Записано лабораторных замеров: ${result.recorded_batches}${linkedList}. Обучающая выборка обновлена.`,
      );
      await Promise.all([
        loadRunsHistory(activeRun?.id ?? null),
        loadProjectContext(),
        onJobsUpdated(),
      ]);
    }
  }

  async function handleSubmitManualFeedback(
    event: FormEvent<HTMLFormElement>,
  ): Promise<void> {
    event.preventDefault();
    if (activeRun === null) {
      return;
    }
    setErrorMessage(null);
    setInfoMessage(null);

    if (!feedbackCandidateCode) {
      setErrorMessage("Выберите кандидата для внесения лабораторных замеров.");
      return;
    }

    const measuredProperties: Record<string, number | string | null> = {};
    let filledPropCount = 0;
    for (const propName of candidateProperties) {
      const rawVal = measuredInputs[propName] ?? "";
      const parsed = parseMeasuredPropertyValue(rawVal);
      if (parsed !== null) {
        measuredProperties[propName] = parsed;
        filledPropCount += 1;
      }
    }

    if (filledPropCount === 0) {
      setErrorMessage(
        "Введите фактическое лабораторное значение хотя бы для одного целевого свойства.",
      );
      return;
    }

    const actualProcessParams: Record<string, number | null> = {};
    let hasActualParams = false;
    if (selectedFeedbackCandidate !== null) {
      for (const paramName of Object.keys(selectedFeedbackCandidate.process_params)) {
        const raw = (actualParamInputs[paramName] ?? "").trim();
        if (raw.length > 0) {
          const parsedNum = Number(raw.replace(/\s+/g, "").replace(",", "."));
          if (Number.isNaN(parsedNum) || !Number.isFinite(parsedNum)) {
            setErrorMessage(
              `Некорректное числовое значение технологического параметра «${paramName}».`,
            );
            return;
          }
          actualProcessParams[paramName] = parsedNum;
          hasActualParams = true;
        }
      }
    }

    setSubmittingManual(true);
    try {
      const result = await apiClient.submitOptimizationFeedback(
        project.id,
        activeRun.id,
        {
          items: [
            {
              candidate_code: feedbackCandidateCode,
              experiment_date: feedbackDate.trim().length > 0 ? feedbackDate : null,
              measured_properties: measuredProperties,
              actual_process_params: hasActualParams ? actualProcessParams : undefined,
              technologist_note:
                technologistNote.trim().length > 0 ? technologistNote.trim() : null,
            },
          ],
          trigger_next_iteration: triggerNextManual,
        },
      );
      setMeasuredInputs({});
      setActualParamInputs({});
      setTechnologistNote("");
      await handleFeedbackSuccess(result);
    } catch (err: unknown) {
      if (err instanceof ApiError) {
        setErrorMessage(err.detail);
      } else {
        setErrorMessage("Не удалось сохранить лабораторные замеры.");
      }
    } finally {
      setSubmittingManual(false);
    }
  }

  async function handleSubmitXlsxFeedback(
    event: FormEvent<HTMLFormElement>,
  ): Promise<void> {
    event.preventDefault();
    if (activeRun === null) {
      return;
    }
    setErrorMessage(null);
    setInfoMessage(null);

    if (xlsxFile === null) {
      setErrorMessage(
        "Выберите заполненный XLSX-файл с вкладкой «2_Бланк_лаборатории».",
      );
      return;
    }

    setUploadingXlsx(true);
    try {
      const result = await apiClient.uploadOptimizationFeedbackXlsx(
        project.id,
        activeRun.id,
        xlsxFile,
        triggerNextXlsx,
      );
      setXlsxFile(null);
      if (xlsxInputRef.current !== null) {
        xlsxInputRef.current.value = "";
      }
      await handleFeedbackSuccess(result);
    } catch (err: unknown) {
      if (err instanceof ApiError) {
        setErrorMessage(err.detail);
      } else {
        setErrorMessage("Не удалось загрузить заполненный бланк лаборатории (XLSX).");
      }
    } finally {
      setUploadingXlsx(false);
    }
  }

  function handleXlsxDrop(event: DragEvent<HTMLDivElement>): void {
    event.preventDefault();
    setXlsxDragOver(false);
    const file = event.dataTransfer.files[0];
    if (file) {
      setXlsxFile(file);
    }
  }

  const canDownloadPassport = activeRun !== null && activeRun.status === "SUCCEEDED";
  const highlightedCandidate = hoveredCandidateCode ?? selectedCandidateCode;
  const activeConfidencePct =
    activeRun !== null ? Math.round((1 - activeRun.alpha) * 100) : 90;
  const nextIterationNumber =
    activeRun !== null ? activeRun.iteration_number + 1 : 2;

  return (
    <>
      {/* Optimization Controls Bar */}
      <section className="panel" aria-label="Параметры байесовской оптимизации">
        <div className="panel-header">
          <div>
            <h2 className="panel-title">
              Многокритериальная байесовская оптимизация и Паспорт кандидатов
            </h2>
            <p className="panel-subtitle">
              Генерация 5–15 рецептур на Парето-фронте с соблюдением баланса масс 100%, ГОСТ/ТУ, запрещённых пар и контролем OOD
            </p>
          </div>

          <div className="inline-actions">
            <button
              type="button"
              className="btn btn-sm"
              disabled={!canDownloadPassport || downloadingFormat !== null}
              onClick={() => void handleDownloadPassport("pdf")}
            >
              {downloadingFormat === "pdf" ? "Формирование PDF..." : "Паспорт PDF"}
            </button>
            <button
              type="button"
              className="btn btn-sm"
              disabled={!canDownloadPassport || downloadingFormat !== null}
              onClick={() => void handleDownloadPassport("xlsx")}
            >
              {downloadingFormat === "xlsx"
                ? "Формирование XLSX..."
                : "Паспорт XLSX (3 вкладки)"}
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

          <div className="opt-controls-grid">
            <div className="field">
              <label htmlFor="opt-baseline-batch" className="field-label">
                Базовая рецептура (замес)
              </label>
              <select
                id="opt-baseline-batch"
                className="select"
                value={baselineBatchId}
                onChange={(e) => setBaselineBatchId(e.target.value)}
                disabled={loadingContext}
              >
                <option value="">Без привязки к замесу (ручная цена)</option>
                {batches.map((batch) => (
                  <option key={batch.id} value={batch.id}>
                    {batch.batch_code} ·{" "}
                    {batch.cost_per_ton_rub !== null
                      ? formatRubPerTon(batch.cost_per_ton_rub)
                      : "цена н/д"}
                  </option>
                ))}
              </select>
            </div>

            <div className="field">
              <label htmlFor="opt-baseline-cost" className="field-label">
                Базовая себестоимость (₽/т)
              </label>
              <input
                id="opt-baseline-cost"
                type="text"
                inputMode="decimal"
                className="input input-num"
                placeholder={
                  selectedBaselineBatch?.cost_per_ton_rub !== null &&
                  selectedBaselineBatch?.cost_per_ton_rub !== undefined
                    ? `${Math.round(selectedBaselineBatch.cost_per_ton_rub).toLocaleString("ru-RU")} (из замеса)`
                    : "Например: 158 000"
                }
                value={manualBaselineCost}
                onChange={(e) => setManualBaselineCost(e.target.value)}
              />
            </div>

            <div className="field">
              <label htmlFor="opt-n-candidates" className="field-label">
                Кандидатов
              </label>
              <select
                id="opt-n-candidates"
                className="select"
                value={String(nCandidates)}
                onChange={(e) => setNCandidates(Number(e.target.value))}
              >
                {CANDIDATE_COUNTS.map((cnt) => (
                  <option key={cnt} value={String(cnt)}>
                    {cnt} составов
                  </option>
                ))}
              </select>
            </div>

            <div className="field">
              <label htmlFor="opt-primary-prop" className="field-label">
                Ключевое свойство (ось Y Парето)
              </label>
              <select
                id="opt-primary-prop"
                className="select"
                value={primaryPropertyInput}
                onChange={(e) => setPrimaryPropertyInput(e.target.value)}
                disabled={loadingContext}
              >
                <option value="">Автовыбор по цели</option>
                {nonCostTargets.map((target) => (
                  <option key={target.id} value={target.property_name}>
                    {target.property_name}
                    {target.unit ? ` (${target.unit})` : ""}
                  </option>
                ))}
              </select>
            </div>

            <div className="field">
              <label htmlFor="opt-history-select" className="field-label">
                История итераций ({runs.length})
              </label>
              <select
                id="opt-history-select"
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
                  <option value="">Нет запусков оптимизации</option>
                ) : (
                  runs.map((run) => (
                    <option key={run.id} value={run.id}>
                      Итерация #{run.iteration_number} · выборка: {run.n_training_samples} · замеров:{" "}
                      {run.feedback_count} · {runStatusShort(run.status)} ·{" "}
                      {formatDateTime(run.created_at)}
                    </option>
                  ))
                )}
              </select>
            </div>

            <div className="field" style={{ justifyContent: "flex-end" }}>
              <button
                type="button"
                className="btn btn-primary"
                onClick={() => void handleStartOptimization()}
                disabled={startingRun}
                aria-busy={startingRun}
              >
                {startingRun ? "Запуск..." : "Запустить оптимизацию Парето"}
              </button>
            </div>
          </div>

          <div className="retrotest-options-row">
            <div className="inline-actions" style={{ gap: 16 }}>
              <label className="checkbox-row">
                <input
                  type="checkbox"
                  checked={excludeMassBalanceErrors}
                  onChange={(e) => setExcludeMassBalanceErrors(e.target.checked)}
                />
                <span>Исключить строки с ошибкой баланса масс</span>
              </label>

              <label
                className="inline-actions"
                style={{ gap: 6, fontSize: 12.5, color: "var(--ink-secondary)" }}
              >
                <span>Доверие MAPIE:</span>
                <select
                  className="select select-sm"
                  style={{ width: "auto" }}
                  value={String(alpha)}
                  onChange={(e) => setAlpha(Number(e.target.value))}
                  aria-label="Уровень доверия MAPIE"
                >
                  {CONFIDENCE_OPTIONS.map((opt) => (
                    <option key={opt.alpha} value={String(opt.alpha)}>
                      {opt.label}
                    </option>
                  ))}
                </select>
              </label>
            </div>

            {canDownloadPassport && (
              <button
                type="button"
                className="btn btn-sm"
                onClick={() =>
                  feedbackSectionRef.current?.scrollIntoView({
                    behavior: "smooth",
                    block: "start",
                  })
                }
              >
                Перейти к контуру активного обучения
              </button>
            )}
          </div>
        </div>
      </section>

      {/* Loading / Empty states */}
      {loadingRuns && activeRun === null && (
        <section className="panel">
          <div className="empty-state">Загрузка истории итераций оптимизации...</div>
        </section>
      )}

      {!loadingRuns && activeRun === null && (
        <section className="panel">
          <div className="empty-state">
            Для проекта «{project.name}» оптимизация ещё не запускалась. Выберите базовую рецептуру (или введите базовую себестоимость) и нажмите «Запустить оптимизацию Парето», чтобы получить 5–15 кандидатов и Паспорт рецептур.
          </div>
        </section>
      )}

      {/* Active Optimization Run */}
      {activeRun !== null && (
        <>
          {(activeRun.status === "PENDING" || activeRun.status === "RUNNING") && (
            <div className="alert alert-warn" role="status" aria-live="polite">
              <div className="inline-actions">
                <JobStatusBadge status={activeRun.status} />
                <span>
                  Выполняется байесовская оптимизация (Итерация #{activeRun.iteration_number},
                  кандидатов: {activeRun.n_candidates}). Результаты и Паспорт обновятся автоматически.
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
                    "Запуск оптимизации завершился ошибкой. Проверьте справочник сырья, ограничения и целевые свойства."}
                </span>
              </div>
            </div>
          )}

          {/* KPI Strip + Technologist Warnings Banner */}
          <section className="panel" aria-label="Сводка итерации оптимизации">
            <div className="panel-header">
              <div className="inline-actions">
                <h2 className="panel-title">
                  Сводка итерации #{activeRun.iteration_number}
                </h2>
                <JobStatusBadge status={activeRun.status} />
                <span className="chip chip-mono">ИД {activeConfidencePct}%</span>
                {activeRun.baseline_cost_per_ton_rub !== null && (
                  <span className="chip chip-mono">
                    База: {formatRubPerTon(activeRun.baseline_cost_per_ton_rub)}
                  </span>
                )}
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
                <span className="chip chip-mono">
                  Модель: {activeRun.model_version ?? "н/д"}
                </span>
                {loadingDetail && (
                  <span className="chip chip-mono">Обновление...</span>
                )}
              </div>
            </div>

            <div className="panel-body">
              <div className="kpi-strip">
                <div className="kpi-cell">
                  <div className="kpi-label">Итерация</div>
                  <div className="kpi-value">#{activeRun.iteration_number}</div>
                  <div className="kpi-sub mono">
                    {formatDateTime(activeRun.created_at)}
                  </div>
                </div>

                <div className="kpi-cell">
                  <div className="kpi-label">Обучающая выборка</div>
                  <div className="kpi-value">{activeRun.n_training_samples}</div>
                  <div className="kpi-sub">
                    Кандидатов: {activeRun.candidates.length}
                  </div>
                </div>

                <div
                  className={`kpi-cell ${
                    kpiStats?.bestSavingsRub !== null &&
                    kpiStats?.bestSavingsRub !== undefined
                      ? kpiStats.bestSavingsRub > 0
                        ? "is-pass"
                        : "is-warn"
                      : ""
                  }`}
                >
                  <div className="kpi-label">Лучшая экономия сырья</div>
                  <div className="kpi-value">
                    {kpiStats?.bestSavingsRub !== null &&
                    kpiStats?.bestSavingsRub !== undefined
                      ? `${kpiStats.bestSavingsRub >= 0 ? "−" : "+"}${formatRubPerTon(Math.abs(kpiStats.bestSavingsRub))}`
                      : "—"}
                  </div>
                  <div className="kpi-sub mono">
                    {kpiStats?.bestSavingsPct !== null &&
                    kpiStats?.bestSavingsPct !== undefined
                      ? `${kpiStats.bestSavingsPct >= 0 ? "−" : "+"}${Math.abs(kpiStats.bestSavingsPct).toFixed(1)}% к базе`
                      : "Базовая цена не задана"}
                  </div>
                </div>

                <div
                  className={`kpi-cell ${
                    kpiStats === null || kpiStats.totalCandidates === 0
                      ? ""
                      : kpiStats.fullPassCount > 0
                        ? "is-pass"
                        : "is-warn"
                  }`}
                >
                  <div className="kpi-label">Полный ГОСТ/ТУ PASS</div>
                  <div className="kpi-value">
                    {kpiStats !== null
                      ? `${kpiStats.fullPassCount} / ${kpiStats.totalCandidates}`
                      : "—"}
                  </div>
                  <div className="kpi-sub">Все свойства в допуске</div>
                </div>

                <div
                  className={`kpi-cell ${
                    activeRun.feedback_count > 0 ? "is-pass" : ""
                  }`}
                >
                  <div className="kpi-label">Лабораторные замеры</div>
                  <div className="kpi-value">{activeRun.feedback_count}</div>
                  <div className="kpi-sub">
                    {kpiStats !== null
                      ? `Проверено кандидатов: ${kpiStats.linkedCount}/${kpiStats.totalCandidates}`
                      : "Активное обучение"}
                  </div>
                </div>
              </div>

              {activeRun.warnings.length > 0 && (
                <div
                  className="opt-warnings-banner"
                  role="note"
                  aria-label="Предупреждения технологу"
                >
                  <div className="opt-warnings-title">
                    Предупреждения технологу ({activeRun.warnings.length})
                  </div>
                  <ul className="opt-warnings-list">
                    {activeRun.warnings.map((warning, idx) => (
                      <li key={`warn-${idx}`}>{warning}</li>
                    ))}
                  </ul>
                </div>
              )}
            </div>
          </section>

          {/* Pareto Front Chart */}
          {activeRun.status === "SUCCEEDED" && (
            <section className="panel" aria-label="Диаграмма Парето-фронта">
              <div className="panel-body">
                <ParetoFrontChart
                  paretoPoints={activeRun.pareto_points}
                  candidates={activeRun.candidates}
                  primaryPropertyName={activePrimaryPropertyName}
                  primaryUnit={activePrimaryTarget?.unit ?? null}
                  primaryDirection={activePrimaryTarget?.direction ?? null}
                  highlightedCandidateCode={highlightedCandidate}
                  onHoverCandidate={setHoveredCandidateCode}
                  onSelectCandidate={(code) =>
                    setSelectedCandidateCode((prev) => (prev === code ? null : code))
                  }
                />
              </div>
            </section>
          )}

          {/* Ranked Candidates Table */}
          <section className="panel" aria-label="Ранжированная таблица рецептур-кандидатов">
            <div className="panel-header">
              <div>
                <h2 className="panel-title">
                  Рекомендованные рецептуры-кандидаты ({activeRun.candidates.length})
                </h2>
                <p className="panel-subtitle">
                  Наведите или нажмите строку для синхронной подсветки точки на Парето-фронте. Баланс масс проверяется с точностью 100.00%.
                </p>
              </div>
              {selectedCandidateCode !== null && (
                <button
                  type="button"
                  className="btn btn-sm"
                  onClick={() => setSelectedCandidateCode(null)}
                >
                  Снять выделение ({selectedCandidateCode})
                </button>
              )}
            </div>

            {activeRun.candidates.length === 0 ? (
              <div className="empty-state">
                {activeRun.status === "SUCCEEDED"
                  ? "Оптимизатор не сформировал допустимых кандидатов. Проверьте коридоры min/max сырья и запрещённые пары."
                  : "Список кандидатов появится после завершения оптимизации."}
              </div>
            ) : (
              <div className="table-wrap">
                <table className="data-table opt-candidates-table">
                  <thead>
                    <tr>
                      <th>Rank</th>
                      <th>Candidate ID</th>
                      <th>Состав (% масс.)</th>
                      <th>Тех. параметры</th>
                      <th>Прогнозы (MAPIE {activeConfidencePct}%) и ГОСТ/ТУ</th>
                      <th className="num">Себестоимость / Экономия</th>
                      <th>OOD</th>
                      <th>Лаб. проверка</th>
                    </tr>
                  </thead>
                  <tbody>
                    {activeRun.candidates.map((cand) => {
                      const isHighlighted = highlightedCandidate === cand.candidate_code;
                      const isMassOk = Math.abs(cand.mass_sum_pct - 100) <= 0.05;
                      const sortedIngredients = Object.entries(cand.ingredient_shares)
                        .filter(([, share]) => share > 0.0001)
                        .sort((a, b) => b[1] - a[1]);
                      const processEntries = Object.entries(cand.process_params);
                      const propEntries = Object.entries(cand.predictions);

                      let rowClass = "";
                      if (isHighlighted) {
                        rowClass = "row-selected";
                      } else if (cand.ood_status === "OOD_HIGH_RISK") {
                        rowClass = "row-error";
                      } else if (cand.ood_status === "BORDERLINE") {
                        rowClass = "row-warning";
                      }

                      return (
                        <tr
                          key={cand.id}
                          className={rowClass}
                          style={{ cursor: "pointer" }}
                          onMouseEnter={() => setHoveredCandidateCode(cand.candidate_code)}
                          onMouseLeave={() => setHoveredCandidateCode(null)}
                          onClick={() =>
                            setSelectedCandidateCode((prev) =>
                              prev === cand.candidate_code ? null : cand.candidate_code,
                            )
                          }
                        >
                          <td className="mono" style={{ fontWeight: 700 }}>
                            #{cand.rank}
                          </td>

                          <td>
                            <div className="mono" style={{ fontWeight: 600 }}>
                              {cand.candidate_code}
                            </div>
                            {isFullPassCandidate(cand) && (
                              <span
                                className="chip chip-pass"
                                style={{ marginTop: 4 }}
                              >
                                ГОСТ PASS
                              </span>
                            )}
                          </td>

                          <td>
                            <div className="opt-composition-cell">
                              <div className="opt-ingredients-list">
                                {sortedIngredients.map(([code, share]) => (
                                  <span
                                    key={code}
                                    className="opt-ing-pill mono"
                                  >
                                    <span className="opt-ing-code">{code}</span>
                                    <span>{share.toFixed(2)}%</span>
                                  </span>
                                ))}
                              </div>
                              <div className="opt-mass-sum">
                                <span
                                  className={`chip chip-mono ${
                                    isMassOk ? "chip-pass" : "chip-warn"
                                  }`}
                                >
                                  Σ {cand.mass_sum_pct.toFixed(2)}%
                                </span>
                              </div>
                            </div>
                          </td>

                          <td>
                            {processEntries.length === 0 ? (
                              <span style={{ color: "var(--ink-muted)" }}>—</span>
                            ) : (
                              <div className="opt-params-list">
                                {processEntries.map(([name, val]) => (
                                  <div key={name} className="opt-param-row">
                                    <span className="opt-param-name">{name}:</span>
                                    <span className="mono">{formatNumber(val, 2)}</span>
                                  </div>
                                ))}
                              </div>
                            )}
                          </td>

                          <td>
                            {propEntries.length === 0 ? (
                              <span style={{ color: "var(--ink-muted)" }}>—</span>
                            ) : (
                              <div className="opt-predictions-list">
                                {propEntries.map(([propName, interval]) => {
                                  const compStatus = cand.compliance[propName];
                                  const unit = targetByName.get(propName)?.unit;
                                  return (
                                    <div key={propName} className="opt-pred-row">
                                      <span className="opt-pred-name">
                                        {propName}
                                        {unit ? ` (${unit})` : ""}
                                      </span>
                                      <span className="opt-pred-val mono">
                                        <strong>{formatNumber(interval.y_hat, 2)}</strong>{" "}
                                        <span className="opt-pred-ci">
                                          [{formatNumber(interval.y_low, 2)};{" "}
                                          {formatNumber(interval.y_high, 2)}]
                                        </span>
                                      </span>
                                      <span className="opt-pred-status">
                                        {compStatus !== undefined ? (
                                          <GoalComplianceBadge status={compStatus} />
                                        ) : (
                                          <span className="chip">—</span>
                                        )}
                                      </span>
                                    </div>
                                  );
                                })}
                              </div>
                            )}
                          </td>

                          <td className="num">
                            <div className="mono" style={{ fontWeight: 600 }}>
                              {formatRubPerTon(cand.cost_per_ton_rub)}
                            </div>
                            {cand.savings_rub_per_ton !== null && (
                              <div style={{ marginTop: 4 }}>
                                <span
                                  className={`chip chip-mono ${
                                    cand.savings_rub_per_ton > 0
                                      ? "chip-pass"
                                      : cand.savings_rub_per_ton < 0
                                        ? "chip-err"
                                        : ""
                                  }`}
                                >
                                  {cand.savings_rub_per_ton >= 0 ? "−" : "+"}
                                  {Math.round(
                                    Math.abs(cand.savings_rub_per_ton),
                                  ).toLocaleString("ru-RU")}{" "}
                                  ₽/т
                                  {cand.savings_pct !== null
                                    ? ` (${cand.savings_pct >= 0 ? "−" : "+"}${Math.abs(cand.savings_pct).toFixed(1)}%)`
                                    : ""}
                                </span>
                              </div>
                            )}
                          </td>

                          <td>
                            <div className="opt-ood-cell">
                              <OodStatusBadge status={cand.ood_status} />
                              <span
                                className="mono"
                                style={{ fontSize: 11, color: "var(--ink-muted)" }}
                              >
                                d = {formatNumber(cand.ood_distance, 2)}
                              </span>
                            </div>
                          </td>

                          <td onClick={(e) => e.stopPropagation()}>
                            {cand.feedback_batch_id !== null ? (
                              <div className="opt-feedback-cell">
                                <span className="chip chip-pass">Замер внесен</span>
                                <button
                                  type="button"
                                  className="btn btn-sm"
                                  onClick={() =>
                                    openFeedbackForCandidate(cand.candidate_code)
                                  }
                                >
                                  Дополнить
                                </button>
                              </div>
                            ) : (
                              <button
                                type="button"
                                className="btn btn-sm"
                                onClick={() =>
                                  openFeedbackForCandidate(cand.candidate_code)
                                }
                              >
                                Внести замер
                              </button>
                            )}
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            )}
          </section>

          {/* Active Learning Feedback Panel */}
          {activeRun.status === "SUCCEEDED" && activeRun.candidates.length > 0 && (
            <section
              ref={feedbackSectionRef}
              className="panel opt-feedback-panel"
              aria-label="Контур активного обучения"
            >
              <div className="panel-header">
                <div>
                  <h2 className="panel-title">
                    Контур активного обучения (Лабораторная обратная связь)
                  </h2>
                  <p className="panel-subtitle">
                    Внесите фактические результаты испытаний кандидатов итерации #{activeRun.iteration_number} вручную или загрузите заполненную вкладку «2_Бланк_лаборатории» из XLSX-паспорта
                  </p>
                </div>
                <span className="chip chip-mono chip-accent">
                  Следующая итерация: #{nextIterationNumber}
                </span>
              </div>

              <div className="property-tabs-header">
                <div
                  className="tabs-bar"
                  role="tablist"
                  aria-label="Способ ввода лабораторных замеров"
                >
                  <button
                    type="button"
                    role="tab"
                    aria-selected={feedbackTab === "manual"}
                    className={`tab-btn ${feedbackTab === "manual" ? "is-active" : ""}`}
                    onClick={() => setFeedbackTab("manual")}
                  >
                    Ручной ввод лабораторных замеров (JSON)
                  </button>
                  <button
                    type="button"
                    role="tab"
                    aria-selected={feedbackTab === "xlsx"}
                    className={`tab-btn ${feedbackTab === "xlsx" ? "is-active" : ""}`}
                    onClick={() => setFeedbackTab("xlsx")}
                  >
                    Загрузка заполненного «2_Бланк_лаборатории» (XLSX)
                  </button>
                </div>
              </div>

              <div className="panel-body">
                {feedbackTab === "manual" ? (
                  <form
                    className="opt-feedback-form"
                    onSubmit={(e) => void handleSubmitManualFeedback(e)}
                    noValidate
                  >
                    <div className="form-grid">
                      <div className="field">
                        <label
                          htmlFor="al-candidate-select"
                          className="field-label"
                        >
                          Рецептура-кандидат
                        </label>
                        <select
                          id="al-candidate-select"
                          className="select"
                          value={feedbackCandidateCode}
                          onChange={(e) => {
                            setFeedbackCandidateCode(e.target.value);
                            setActualParamInputs({});
                          }}
                        >
                          {activeRun.candidates.map((cand) => (
                            <option key={cand.id} value={cand.candidate_code}>
                              #{cand.rank} · {cand.candidate_code} ·{" "}
                              {formatRubPerTon(cand.cost_per_ton_rub)}
                              {cand.feedback_batch_id !== null ? " · Замер внесен" : ""}
                            </option>
                          ))}
                        </select>
                      </div>

                      <div className="field" style={{ maxWidth: 220 }}>
                        <label htmlFor="al-exp-date" className="field-label">
                          Дата испытания
                        </label>
                        <input
                          id="al-exp-date"
                          type="date"
                          className="input mono"
                          value={feedbackDate}
                          onChange={(e) => setFeedbackDate(e.target.value)}
                        />
                      </div>
                    </div>

                    <div>
                      <div className="field-label" style={{ marginBottom: 8 }}>
                        Фактические значения свойств (поддерживаются запятые «12,4» и цензура «&lt;0.5», «&gt;100»)
                      </div>
                      <div className="opt-measured-grid">
                        {candidateProperties.map((propName) => {
                          const targetSpec = targetByName.get(propName);
                          const pred =
                            selectedFeedbackCandidate?.predictions[propName] ?? null;
                          const boundsHint = formatTargetBoundsHint(targetSpec);

                          return (
                            <div key={propName} className="field opt-measured-card">
                              <label
                                htmlFor={`al-prop-${propName}`}
                                className="field-label"
                              >
                                {propName}
                                {targetSpec?.unit ? ` (${targetSpec.unit})` : ""}
                              </label>
                              <input
                                id={`al-prop-${propName}`}
                                type="text"
                                className="input input-num"
                                placeholder={
                                  pred !== null
                                    ? `Прогноз: ${formatNumber(pred.y_hat, 2)}`
                                    : "Введите замер"
                                }
                                value={measuredInputs[propName] ?? ""}
                                onChange={(e) =>
                                  setMeasuredInputs((prev) => ({
                                    ...prev,
                                    [propName]: e.target.value,
                                  }))
                                }
                              />
                              <span className="field-hint mono">
                                {pred !== null
                                  ? `ИД: [${formatNumber(pred.y_low, 2)}; ${formatNumber(pred.y_high, 2)}]`
                                  : ""}
                                {pred !== null && boundsHint ? " · " : ""}
                                {boundsHint}
                              </span>
                            </div>
                          );
                        })}
                      </div>
                    </div>

                    {selectedFeedbackCandidate !== null &&
                      Object.keys(selectedFeedbackCandidate.process_params).length > 0 && (
                        <div>
                          <div className="field-label" style={{ marginBottom: 8 }}>
                            Фактические тех. параметры (опционально — заполните, если режим отличался от планового)
                          </div>
                          <div className="opt-measured-grid">
                            {Object.entries(
                              selectedFeedbackCandidate.process_params,
                            ).map(([paramName, plannedVal]) => (
                              <div key={paramName} className="field">
                                <label
                                  htmlFor={`al-param-${paramName}`}
                                  className="field-label"
                                >
                                  {paramName}
                                </label>
                                <input
                                  id={`al-param-${paramName}`}
                                  type="text"
                                  inputMode="decimal"
                                  className="input input-num"
                                  placeholder={`План: ${formatNumber(plannedVal, 2)}`}
                                  value={actualParamInputs[paramName] ?? ""}
                                  onChange={(e) =>
                                    setActualParamInputs((prev) => ({
                                      ...prev,
                                      [paramName]: e.target.value,
                                    }))
                                  }
                                />
                              </div>
                            ))}
                          </div>
                        </div>
                      )}

                    <div className="field">
                      <label htmlFor="al-note" className="field-label">
                        Комментарий технолога (опционально)
                      </label>
                      <textarea
                        id="al-note"
                        className="textarea"
                        placeholder="Например: расслоение отсутствует, время перемешивания 15 мин, температура расплава стабильна..."
                        value={technologistNote}
                        onChange={(e) => setTechnologistNote(e.target.value)}
                      />
                    </div>

                    <div className="opt-feedback-footer">
                      <label className="checkbox-row">
                        <input
                          type="checkbox"
                          checked={triggerNextManual}
                          onChange={(e) => setTriggerNextManual(e.target.checked)}
                        />
                        <span>
                          Сразу пересчитать следующую итерацию (Итерация #
                          {nextIterationNumber})
                        </span>
                      </label>

                      <button
                        type="submit"
                        className="btn btn-primary"
                        disabled={submittingManual}
                        aria-busy={submittingManual}
                      >
                        {submittingManual
                          ? "Сохранение замера..."
                          : triggerNextManual
                            ? `Сохранить и запустить Итерацию #${nextIterationNumber}`
                            : "Сохранить лабораторный замер"}
                      </button>
                    </div>
                  </form>
                ) : (
                  <form
                    className="opt-feedback-form"
                    onSubmit={(e) => void handleSubmitXlsxFeedback(e)}
                    noValidate
                  >
                    <div
                      className={`dropzone ${xlsxDragOver ? "is-dragover" : ""}`}
                      onDragOver={(e) => {
                        e.preventDefault();
                        setXlsxDragOver(true);
                      }}
                      onDragLeave={() => setXlsxDragOver(false)}
                      onDrop={handleXlsxDrop}
                      onClick={() => xlsxInputRef.current?.click()}
                      role="button"
                      tabIndex={0}
                      onKeyDown={(e) => {
                        if (e.key === "Enter" || e.key === " ") {
                          e.preventDefault();
                          xlsxInputRef.current?.click();
                        }
                      }}
                    >
                      <input
                        ref={xlsxInputRef}
                        type="file"
                        accept=".xlsx,application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
                        style={{ display: "none" }}
                        onChange={(e) => {
                          const picked = e.target.files?.[0] ?? null;
                          setXlsxFile(picked);
                        }}
                      />
                      <div className="dropzone-title">
                        {xlsxFile !== null
                          ? `Выбран файл: ${xlsxFile.name}`
                          : "Перетащите заполненный «Паспорт XLSX» или нажмите для выбора файла"}
                      </div>
                      <div className="dropzone-sub">
                        {xlsxFile !== null
                          ? `Размер: ${(xlsxFile.size / 1024).toFixed(1)} КБ · Нажмите для замены`
                          : "Система автоматически считает фактические замеры из вкладки «2_Бланк_лаборатории» и привяжет их по Candidate ID"}
                      </div>
                    </div>

                    {xlsxFile !== null && (
                      <div className="inline-actions">
                        <span className="chip chip-mono chip-accent">
                          {xlsxFile.name}
                        </span>
                        <button
                          type="button"
                          className="btn btn-sm"
                          onClick={() => {
                            setXlsxFile(null);
                            if (xlsxInputRef.current !== null) {
                              xlsxInputRef.current.value = "";
                            }
                          }}
                        >
                          Очистить файл
                        </button>
                      </div>
                    )}

                    <div className="opt-feedback-footer">
                      <label className="checkbox-row">
                        <input
                          type="checkbox"
                          checked={triggerNextXlsx}
                          onChange={(e) => setTriggerNextXlsx(e.target.checked)}
                        />
                        <span>
                          Сразу пересчитать следующую итерацию (Итерация #
                          {nextIterationNumber})
                        </span>
                      </label>

                      <button
                        type="submit"
                        className="btn btn-primary"
                        disabled={uploadingXlsx || xlsxFile === null}
                        aria-busy={uploadingXlsx}
                      >
                        {uploadingXlsx
                          ? "Загрузка и разбор XLSX..."
                          : triggerNextXlsx
                            ? `Загрузить бланк и запустить Итерацию #${nextIterationNumber}`
                            : "Загрузить заполненный бланк (XLSX)"}
                      </button>
                    </div>
                  </form>
                )}
              </div>
            </section>
          )}
        </>
      )}
    </>
  );
}
