import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { FormEvent } from "react";
import { ApiError, apiClient } from "../api/client";
import type {
  ConformalInterval,
  MolecularCandidateOut,
  MolecularDesignRunCreateRequest,
  MolecularDesignRunDetailOut,
  MolecularDesignRunSummaryOut,
  MoleculeValidateResponse,
  ProjectOut,
} from "../api/types";
import { RetrosynthesisTree } from "../components/RetrosynthesisTree";
import { SafeSvgImage, isValidSvgMarkup } from "../components/SafeSvgImage";
import { ComputeBackendBadge, JobStatusBadge } from "../components/StatusBadges";

interface MolecularDesignPageProps {
  project: ProjectOut;
  onJobsUpdated: () => Promise<void>;
}

interface MoleculePreset {
  id: string;
  label: string;
  category: string;
  smiles: string;
}

interface ConfidenceOption {
  alpha: number;
  label: string;
}

const INDUSTRIAL_PRESETS: readonly MoleculePreset[] = [
  {
    id: "sds",
    label: "ПАВ: Додецилсульфат натрия (SDS)",
    category: "ПАВ",
    smiles: "CCCCCCCCCCCCOS(=O)(=O)[O-].[Na+]",
  },
  {
    id: "lae2",
    label: "ПАВ: Лаурилэтоксилат (LAE-2)",
    category: "ПАВ",
    smiles: "CCCCCCCCCCCCOCCOCCO",
  },
  {
    id: "bht",
    label: "Присадка: Антиоксидант BHT",
    category: "Присадка",
    smiles: "Cc1cc(C(C)(C)C)c(O)c(C(C)(C)C)c1",
  },
  {
    id: "ibuprofen",
    label: "Фарма / Эксципиент: Ибупрофен",
    category: "Фарма",
    smiles: "CC(C)Cc1ccc(C(C)C(=O)O)cc1",
  },
] as const;

const CONFIDENCE_OPTIONS: readonly ConfidenceOption[] = [
  { alpha: 0.1, label: "90% (α = 0.10)" },
  { alpha: 0.2, label: "80% (α = 0.20)" },
  { alpha: 0.05, label: "95% (α = 0.05)" },
] as const;

const CANDIDATE_COUNT_OPTIONS: readonly number[] = [
  4, 6, 8, 10, 12, 14, 16, 18, 20,
] as const;

function parseSmilesLines(raw: string): string[] {
  return raw
    .split(/[\r\n]+/)
    .map((line) => line.trim())
    .filter((line) => line.length > 0);
}

function parseOptionalNumber(raw: string): { value: number | null; valid: boolean } {
  const trimmed = raw.trim();
  if (trimmed.length === 0) {
    return { value: null, valid: true };
  }
  const parsed = Number(trimmed.replace(/\s+/g, "").replace(",", "."));
  if (Number.isNaN(parsed) || !Number.isFinite(parsed)) {
    return { value: null, valid: false };
  }
  return { value: parsed, valid: true };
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

function runStatusShort(status: MolecularDesignRunSummaryOut["status"]): string {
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

function formatPropertyLabel(propKey: string): string {
  const lower = propKey.toLowerCase();
  if (lower === "logs") {
    return "logS (растворимость, log моль/л)";
  }
  if (lower === "logp") {
    return "LogP";
  }
  if (lower === "mw") {
    return "MW (Da)";
  }
  return propKey;
}

function copyTextToClipboard(text: string): Promise<boolean> {
  if (navigator.clipboard && typeof navigator.clipboard.writeText === "function") {
    return navigator.clipboard
      .writeText(text)
      .then(() => true)
      .catch(() => false);
  }
  try {
    const textarea = document.createElement("textarea");
    textarea.value = text;
    textarea.setAttribute("readonly", "");
    textarea.style.position = "fixed";
    textarea.style.opacity = "0";
    document.body.appendChild(textarea);
    textarea.select();
    const ok = document.execCommand("copy");
    textarea.remove();
    return Promise.resolve(ok);
  } catch {
    return Promise.resolve(false);
  }
}

function MoleculeSvgCanvas({
  svgMarkup,
  altLabel,
  compact = false,
}: {
  svgMarkup: string | null;
  altLabel: string;
  compact?: boolean;
}) {
  if (!isValidSvgMarkup(svgMarkup)) {
    return (
      <div
        className={`mol-svg-canvas is-placeholder ${compact ? "is-compact" : ""}`}
        role="img"
        aria-label={altLabel}
      >
        <span>2D-структура RDKit недоступна</span>
      </div>
    );
  }

  return (
    <div className={`mol-svg-canvas ${compact ? "is-compact" : ""}`}>
      <SafeSvgImage svgMarkup={svgMarkup} alt={altLabel} className="mol-svg-img" />
    </div>
  );
}

function PredictedIntervalsStrip({
  predictions,
}: {
  predictions: Record<string, ConformalInterval>;
}) {
  const entries = Object.entries(predictions);
  if (entries.length === 0) {
    return null;
  }

  return (
    <div className="mol-pred-strip">
      {entries.map(([propKey, interval]) => {
        const confPct = Math.round((1 - interval.alpha) * 100);
        return (
          <div key={propKey} className="mol-pred-item">
            <span className="mol-pred-key">{formatPropertyLabel(propKey)}</span>
            <span className="mol-pred-val mono">
              <strong>{formatNum(interval.y_hat, 2)}</strong>{" "}
              <span className="mol-pred-ci">
                [{formatNum(interval.y_low, 2)} .. {formatNum(interval.y_high, 2)}]
              </span>
            </span>
            <span className="chip chip-mono mol-pred-conf">MAPIE {confPct}%</span>
          </div>
        );
      })}
    </div>
  );
}

interface CandidateCardProps {
  candidate: MolecularCandidateOut;
  copiedId: string | null;
  onCopy: (text: string, key: string) => void;
}

function CandidateMoleculeCard({ candidate, copiedId, onCopy }: CandidateCardProps) {
  const [routeOpen, setRouteOpen] = useState<boolean>(false);

  const smilesCopyKey = `cand-smiles-${candidate.id}`;
  const isSmilesCopied = copiedId === smilesCopyKey;
  const painsCount = candidate.pains_alerts.length;
  const brenkCount = candidate.brenk_alerts.length;

  const synthesisLabel = candidate.is_solved
    ? candidate.synthesis_steps !== null && candidate.synthesis_steps > 0
      ? `Синтезируем: ${candidate.synthesis_steps} ст.`
      : "Синтезируем: 0 ст. (в каталоге)"
    : "Требует маршрута";

  return (
    <article className="mol-candidate-card" aria-label={`Кандидат ${candidate.candidate_code}`}>
      <div className="mol-card-header">
        <div className="mol-card-title-row">
          <span className="mol-rank-pill mono">#{candidate.rank}</span>
          <span className="mol-code mono">{candidate.candidate_code}</span>
          <span
            className="chip chip-mono chip-accent"
            title="Композитный индекс качества кандидата"
          >
            Score: {formatNum(candidate.composite_score, 3)}
          </span>
        </div>

        <div className="chip-group">
          <span
            className={`chip ${candidate.is_solved ? "chip-pass" : "chip-warn"}`}
            title={
              candidate.is_solved
                ? "Найден маршрут ретросинтеза до коммерческих прекурсоров"
                : "Полный маршрут до каталога прекурсоров не найден"
            }
          >
            {synthesisLabel}
          </span>

          <span
            className={`chip ${candidate.novelty_passed ? "chip-pass" : "chip-err"}`}
            title={
              candidate.max_tanimoto_excluded !== null
                ? `Макс. Tanimoto к исключённым патентам: ${formatNum(candidate.max_tanimoto_excluded, 3)}`
                : "Проверка патентной новизны"
            }
          >
            {candidate.novelty_passed ? "Патентно чист" : "Близко к исключённым"}
          </span>

          <span
            className={`chip chip-mono ${painsCount === 0 ? "chip-pass" : "chip-err"}`}
            title={
              painsCount === 0
                ? "Структурные алерты PAINS отсутствуют"
                : `Алерты PAINS: ${candidate.pains_alerts.join(", ")}`
            }
          >
            PAINS: {painsCount}
          </span>

          {brenkCount > 0 && (
            <span
              className="chip chip-mono chip-warn"
              title={`Алерты Brenk: ${candidate.brenk_alerts.join(", ")}`}
            >
              Brenk: {brenkCount}
            </span>
          )}
        </div>
      </div>

      <div className="mol-card-body">
        <MoleculeSvgCanvas
          svgMarkup={candidate.svg_markup}
          altLabel={`2D структура ${candidate.candidate_code}`}
        />

        <div className="mol-identifiers">
          <div className="mol-id-row">
            <span className="mol-id-label">SMILES</span>
            <code className="mol-smiles-code mono" title={candidate.canonical_smiles}>
              {candidate.canonical_smiles}
            </code>
            <button
              type="button"
              className="btn btn-sm mol-copy-btn"
              onClick={() => onCopy(candidate.canonical_smiles, smilesCopyKey)}
            >
              {isSmilesCopied ? "Скопировано" : "Копировать"}
            </button>
          </div>
          <div className="mol-id-row">
            <span className="mol-id-label">InChIKey</span>
            <span className="mol-inchikey mono">{candidate.inchikey}</span>
          </div>
        </div>

        {candidate.descriptors !== null && (
          <div className="mol-metrics-grid">
            <div className="mol-metric-cell">
              <span className="mol-metric-label">MW (Da)</span>
              <span className="mol-metric-val mono">
                {formatNum(candidate.descriptors.mw, 1)}
              </span>
            </div>
            <div className="mol-metric-cell">
              <span className="mol-metric-label">LogP</span>
              <span className="mol-metric-val mono">
                {formatNum(candidate.descriptors.logp, 2)}
              </span>
            </div>
            <div className="mol-metric-cell">
              <span className="mol-metric-label">TPSA (Å²)</span>
              <span className="mol-metric-val mono">
                {formatNum(candidate.descriptors.tpsa, 1)}
              </span>
            </div>
            <div className="mol-metric-cell">
              <span className="mol-metric-label">QED</span>
              <span className="mol-metric-val mono">
                {formatNum(candidate.descriptors.qed, 2)}
              </span>
            </div>
            <div className="mol-metric-cell">
              <span className="mol-metric-label">SA_Score</span>
              <span
                className={`mol-metric-val mono ${
                  candidate.descriptors.sa_score <= 4.5
                    ? "is-good"
                    : candidate.descriptors.sa_score <= 6.5
                      ? "is-mid"
                      : "is-bad"
                }`}
              >
                {formatNum(candidate.descriptors.sa_score, 2)}
              </span>
            </div>
            <div className="mol-metric-cell">
              <span className="mol-metric-label">Tanimoto (Seed)</span>
              <span className="mol-metric-val mono">
                {formatNum(candidate.tanimoto_to_seed, 3)}
              </span>
            </div>
          </div>
        )}

        <div className="mol-secondary-chips">
          {candidate.descriptors !== null && (
            <>
              <span className="chip chip-mono">
                HBD/HBA: {candidate.descriptors.hbd}/{candidate.descriptors.hba}
              </span>
              <span className="chip chip-mono">
                RotB: {candidate.descriptors.rotatable_bonds}
              </span>
            </>
          )}
          {candidate.max_tanimoto_excluded !== null && (
            <span
              className={`chip chip-mono ${
                candidate.novelty_passed ? "" : "chip-err"
              }`}
            >
              Max Tan. (искл.): {formatNum(candidate.max_tanimoto_excluded, 3)}
            </span>
          )}
        </div>

        <PredictedIntervalsStrip predictions={candidate.predicted_properties} />
      </div>

      <div className="mol-card-retro-footer">
        <button
          type="button"
          className="mol-retro-toggle"
          aria-expanded={routeOpen}
          onClick={() => setRouteOpen((prev) => !prev)}
        >
          <span className="mol-retro-toggle-title">
            <svg
              width="12"
              height="12"
              viewBox="0 0 12 12"
              aria-hidden="true"
              className={`retro-chevron ${routeOpen ? "is-open" : ""}`}
            >
              <path
                d="M 4 2.5 L 8 6 L 4 9.5"
                fill="none"
                stroke="currentColor"
                strokeWidth="1.6"
                strokeLinecap="round"
                strokeLinejoin="round"
              />
            </svg>
            <span>Маршрут ретросинтеза</span>
          </span>
          <span className="mol-retro-toggle-meta mono">
            {candidate.synthesis_steps !== null
              ? `${candidate.synthesis_steps} ст.`
              : "н/д"}{" "}
            · прекурсоров: {candidate.precursors.length}
          </span>
        </button>

        {routeOpen && (
          <div className="mol-retro-drawer">
            <RetrosynthesisTree node={candidate.route_tree} defaultExpanded={true} />

            {candidate.precursors.length > 0 && (
              <div className="mol-precursors-box">
                <div className="mol-precursors-title">
                  Конечные прекурсоры ({candidate.precursors.length})
                </div>
                <div className="mol-precursors-list">
                  {candidate.precursors.map((prec, idx) => {
                    const precKey = `prec-${candidate.id}-${idx}`;
                    const isPrecCopied = copiedId === precKey;
                    return (
                      <button
                        key={`${prec}-${idx}`}
                        type="button"
                        className="mol-precursor-pill mono"
                        title={`Скопировать SMILES прекурсора: ${prec}`}
                        onClick={() => onCopy(prec, precKey)}
                      >
                        <span>{prec}</span>
                        <span className="mol-precursor-copy">
                          {isPrecCopied ? "✓" : "коп."}
                        </span>
                      </button>
                    );
                  })}
                </div>
              </div>
            )}
          </div>
        )}
      </div>
    </article>
  );
}

export function MolecularDesignPage({
  project,
  onJobsUpdated,
}: MolecularDesignPageProps) {
  // Seed molecule & live validator state
  const [primarySmiles, setPrimarySmiles] = useState<string>(INDUSTRIAL_PRESETS[0].smiles);
  const [extraSeedsText, setExtraSeedsText] = useState<string>("");
  const [excludedSmilesText, setExcludedSmilesText] = useState<string>("");
  const [showAdvancedSeeds, setShowAdvancedSeeds] = useState<boolean>(false);

  const [validating, setValidating] = useState<boolean>(false);
  const [validationResult, setValidationResult] = useState<MoleculeValidateResponse | null>(
    null,
  );
  const [validationApiError, setValidationApiError] = useState<string | null>(null);

  // Design parameters state
  const [nCandidates, setNCandidates] = useState<number>(8);
  const [minTanimoto, setMinTanimoto] = useState<number>(0.2);
  const [maxTanimoto, setMaxTanimoto] = useState<number>(0.9);
  const [maxSaScore, setMaxSaScore] = useState<number>(6.0);
  const [noveltyThreshold, setNoveltyThreshold] = useState<number>(0.85);
  const [alpha, setAlpha] = useState<number>(0.1);
  const [applyPainsFilter, setApplyPainsFilter] = useState<boolean>(true);
  const [applyBrenkFilter, setApplyBrenkFilter] = useState<boolean>(false);

  // Optional target bounds (LogP, MW, logS)
  const [logpMinInput, setLogpMinInput] = useState<string>("");
  const [logpMaxInput, setLogpMaxInput] = useState<string>("");
  const [mwMinInput, setMwMinInput] = useState<string>("");
  const [mwMaxInput, setMwMaxInput] = useState<string>("");
  const [logsMinInput, setLogsMinInput] = useState<string>("");
  const [logsMaxInput, setLogsMaxInput] = useState<string>("");

  // Runs history & active run detail
  const [runs, setRuns] = useState<MolecularDesignRunSummaryOut[]>([]);
  const [selectedRunId, setSelectedRunId] = useState<string | null>(null);
  const [activeRun, setActiveRun] = useState<MolecularDesignRunDetailOut | null>(null);
  const [loadingRuns, setLoadingRuns] = useState<boolean>(true);
  const [loadingDetail, setLoadingDetail] = useState<boolean>(false);
  const [startingRun, setStartingRun] = useState<boolean>(false);
  const [downloadingFormat, setDownloadingFormat] = useState<"pdf" | "xlsx" | null>(null);

  // Candidate grid local filters
  const [onlySolved, setOnlySolved] = useState<boolean>(false);
  const [onlyNovel, setOnlyNovel] = useState<boolean>(false);
  const [candidateSearch, setCandidateSearch] = useState<string>("");

  // Clipboard & page notifications
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [infoMessage, setInfoMessage] = useState<string | null>(null);

  const detailReqSeqRef = useRef<number>(0);
  const validateSeqRef = useRef<number>(0);
  const copyTimerRef = useRef<number | null>(null);

  useEffect(() => {
    return () => {
      if (copyTimerRef.current !== null) {
        window.clearTimeout(copyTimerRef.current);
      }
    };
  }, []);

  const handleCopyText = useCallback((text: string, key: string): void => {
    void copyTextToClipboard(text).then((ok) => {
      if (!ok) {
        return;
      }
      setCopiedId(key);
      if (copyTimerRef.current !== null) {
        window.clearTimeout(copyTimerRef.current);
      }
      copyTimerRef.current = window.setTimeout(() => {
        setCopiedId(null);
      }, 1500);
    });
  }, []);

  const runLiveValidation = useCallback(
    async (
      smilesToCheck: string,
      excludedRaw: string,
      alphaVal: number,
    ): Promise<void> => {
      const cleaned = smilesToCheck.trim();
      if (cleaned.length === 0) {
        setValidationResult(null);
        setValidationApiError("Введите SMILES исходной молекулы для проверки.");
        return;
      }

      const seq = validateSeqRef.current + 1;
      validateSeqRef.current = seq;
      setValidating(true);
      setValidationApiError(null);

      try {
        const excludedList = parseSmilesLines(excludedRaw);
        const result = await apiClient.validateMolecule({
          smiles: cleaned,
          excluded_smiles: excludedList.length > 0 ? excludedList : undefined,
          predict_properties: true,
          alpha: alphaVal,
        });
        if (validateSeqRef.current !== seq) {
          return;
        }
        setValidationResult(result);
      } catch (err: unknown) {
        if (validateSeqRef.current !== seq) {
          return;
        }
        if (err instanceof ApiError) {
          setValidationApiError(err.detail);
        } else {
          setValidationApiError("Не удалось выполнить валидацию SMILES в RDKit.");
        }
      } finally {
        if (validateSeqRef.current === seq) {
          setValidating(false);
        }
      }
    },
    [],
  );

  // Initial live validation of default preset on mount
  useEffect(() => {
    void runLiveValidation(INDUSTRIAL_PRESETS[0].smiles, "", 0.1);
  }, [runLiveValidation]);

  const loadRunDetail = useCallback(
    async (
      runId: string,
      silent = false,
      rethrow = false,
    ): Promise<MolecularDesignRunDetailOut | null> => {
      const seq = detailReqSeqRef.current + 1;
      detailReqSeqRef.current = seq;
      if (!silent) {
        setLoadingDetail(true);
      }
      try {
        const detail = await apiClient.getMolecularDesignRun(project.id, runId);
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
                  status: detail.status,
                  compute_backend: detail.compute_backend,
                  actual_engine: detail.actual_engine,
                  model_version: detail.model_version,
                  seed_smiles: detail.seed_smiles,
                  n_candidates: detail.n_candidates,
                  candidate_count: detail.candidate_count,
                  solved_count: detail.solved_count,
                  apply_pains_filter: detail.apply_pains_filter,
                  apply_brenk_filter: detail.apply_brenk_filter,
                  min_tanimoto: detail.min_tanimoto,
                  max_tanimoto: detail.max_tanimoto,
                  novelty_tanimoto_threshold: detail.novelty_tanimoto_threshold,
                  max_sa_score: detail.max_sa_score,
                  esol_cv_r2: detail.esol_cv_r2,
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
            setErrorMessage("Не удалось загрузить результаты запуска Ядра 2.");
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
        const list = await apiClient.listMolecularDesignRuns(project.id);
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
          setErrorMessage("Не удалось загрузить историю запусков молекулярного дизайна.");
        }
      } finally {
        setLoadingRuns(false);
      }
    },
    [project.id, loadRunDetail],
  );

  // Reset & reload on project switch
  useEffect(() => {
    setErrorMessage(null);
    setInfoMessage(null);
    setRuns([]);
    setSelectedRunId(null);
    setActiveRun(null);
    setOnlySolved(false);
    setOnlyNovel(false);
    setCandidateSearch("");
    void loadRunsHistory();
  }, [project.id, loadRunsHistory]);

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
              const refreshedList = await apiClient.listMolecularDesignRuns(project.id);
              if (!cancelled) {
                setRuns(refreshedList);
              }
            } catch {
              // Keep current list on transient error
            }
            if (!cancelled) {
              if (updated.status === "SUCCEEDED") {
                setInfoMessage(
                  `Генерация Ядра 2 завершена: получено ${updated.candidate_count} аналогов, синтезируемых маршрутов — ${updated.solved_count}.`,
                );
                setErrorMessage(null);
              } else {
                setErrorMessage(
                  updated.error_message ??
                    "Генерация молекулярных аналогов завершилась ошибкой.",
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
                : "Нет ответа от сервера при опросе статуса Ядра 2.";
            setErrorMessage(
              `Опрос статуса Ядра 2 остановлен после 5 ошибок подряд: ${detail}`,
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

  function handleSelectPreset(preset: MoleculePreset): void {
    setPrimarySmiles(preset.smiles);
    setErrorMessage(null);
    void runLiveValidation(preset.smiles, excludedSmilesText, alpha);
  }

  function handleValidateSubmit(event: FormEvent<HTMLFormElement>): void {
    event.preventDefault();
    void runLiveValidation(primarySmiles, excludedSmilesText, alpha);
  }

  async function handleStartDesign(): Promise<void> {
    setErrorMessage(null);
    setInfoMessage(null);

    const primaryClean = primarySmiles.trim();
    const extraSeeds = parseSmilesLines(extraSeedsText);
    const seedSmilesSet = new Set<string>();
    const seedSmiles: string[] = [];

    if (primaryClean.length > 0) {
      seedSmilesSet.add(primaryClean);
      seedSmiles.push(primaryClean);
    }
    for (const extra of extraSeeds) {
      if (!seedSmilesSet.has(extra)) {
        seedSmilesSet.add(extra);
        seedSmiles.push(extra);
      }
    }

    if (seedSmiles.length === 0) {
      setErrorMessage("Укажите хотя бы один исходный SMILES (Seed) перед запуском генерации.");
      return;
    }

    if (minTanimoto > maxTanimoto) {
      setErrorMessage(
        `Нижняя граница Tanimoto (${formatNum(minTanimoto, 2)}) не может превышать верхнюю (${formatNum(maxTanimoto, 2)}).`,
      );
      return;
    }

    const boundDefinitions: readonly {
      key: string;
      label: string;
      minRaw: string;
      maxRaw: string;
    }[] = [
      { key: "LogP", label: "LogP", minRaw: logpMinInput, maxRaw: logpMaxInput },
      { key: "MW", label: "MW", minRaw: mwMinInput, maxRaw: mwMaxInput },
      { key: "logS", label: "logS", minRaw: logsMinInput, maxRaw: logsMaxInput },
    ];

    const targetConstraints: Record<string, [number | null, number | null]> = {};
    for (const def of boundDefinitions) {
      const lowParsed = parseOptionalNumber(def.minRaw);
      const highParsed = parseOptionalNumber(def.maxRaw);
      if (!lowParsed.valid || !highParsed.valid) {
        setErrorMessage(
          `Некорректное числовое значение в ограничении свойства «${def.label}».`,
        );
        return;
      }
      if (
        lowParsed.value !== null &&
        highParsed.value !== null &&
        lowParsed.value > highParsed.value
      ) {
        setErrorMessage(
          `Для свойства «${def.label}» минимум (${lowParsed.value}) не может быть больше максимума (${highParsed.value}).`,
        );
        return;
      }
      if (lowParsed.value !== null || highParsed.value !== null) {
        targetConstraints[def.key] = [lowParsed.value, highParsed.value];
      }
    }

    const excludedSmiles = parseSmilesLines(excludedSmilesText);

    const payload: MolecularDesignRunCreateRequest = {
      seed_smiles: seedSmiles,
      n_candidates: nCandidates,
      target_constraints: targetConstraints,
      excluded_smiles: excludedSmiles,
      apply_pains_filter: applyPainsFilter,
      apply_brenk_filter: applyBrenkFilter,
      min_tanimoto: minTanimoto,
      max_tanimoto: maxTanimoto,
      novelty_tanimoto_threshold: noveltyThreshold,
      max_sa_score: maxSaScore,
      alpha,
    };

    setStartingRun(true);
    try {
      const started = await apiClient.startMolecularDesign(project.id, payload);
      setInfoMessage(
        `Генерация молекулярных аналогов запущена (run ${started.run.id.slice(0, 8)}, кандидатов: ${started.run.n_candidates}).`,
      );
      setOnlySolved(false);
      setOnlyNovel(false);
      setCandidateSearch("");
      await Promise.all([loadRunsHistory(started.run.id), onJobsUpdated()]);
    } catch (err: unknown) {
      if (err instanceof ApiError) {
        setErrorMessage(err.detail);
      } else {
        setErrorMessage("Не удалось запустить генерацию молекулярных аналогов (Ядро 2).");
      }
    } finally {
      setStartingRun(false);
    }
  }

  function handleSelectRun(runId: string): void {
    setErrorMessage(null);
    setInfoMessage(null);
    setSelectedRunId(runId);
    void loadRunDetail(runId);
  }

  async function handleDownloadExport(format: "pdf" | "xlsx"): Promise<void> {
    if (activeRun === null || activeRun.status !== "SUCCEEDED") {
      return;
    }
    setErrorMessage(null);
    setDownloadingFormat(format);
    try {
      const blob = await apiClient.downloadMolecularExport(
        project.id,
        activeRun.id,
        format,
      );
      const url = window.URL.createObjectURL(blob);
      const link = document.createElement("a");
      link.href = url;
      link.download = `molecular_design_${activeRun.id.slice(0, 8)}.${format}`;
      document.body.appendChild(link);
      link.click();
      link.remove();
      window.URL.revokeObjectURL(url);
    } catch (err: unknown) {
      if (err instanceof ApiError) {
        setErrorMessage(err.detail);
      } else {
        setErrorMessage(
          `Не удалось скачать экспорт молекулярного дизайна (${format.toUpperCase()}).`,
        );
      }
    } finally {
      setDownloadingFormat(null);
    }
  }

  const canExport = activeRun !== null && activeRun.status === "SUCCEEDED";

  const filteredCandidates = useMemo(() => {
    if (activeRun === null) {
      return [];
    }
    const query = candidateSearch.trim().toLowerCase();
    return activeRun.candidates.filter((candidate) => {
      if (onlySolved && !candidate.is_solved) {
        return false;
      }
      if (onlyNovel && !candidate.novelty_passed) {
        return false;
      }
      if (query.length > 0) {
        const matchCode = candidate.candidate_code.toLowerCase().includes(query);
        const matchSmiles = candidate.canonical_smiles.toLowerCase().includes(query);
        const matchInchi = candidate.inchikey.toLowerCase().includes(query);
        if (!matchCode && !matchSmiles && !matchInchi) {
          return false;
        }
      }
      return true;
    });
  }, [activeRun, onlySolved, onlyNovel, candidateSearch]);

  const novelPassedCount = useMemo(() => {
    if (activeRun === null) {
      return 0;
    }
    return activeRun.candidates.filter((c) => c.novelty_passed).length;
  }, [activeRun]);

  const activePresetId =
    INDUSTRIAL_PRESETS.find((preset) => preset.smiles === primarySmiles.trim())?.id ??
    null;

  return (
    <>
      {/* Section 1: Seed Molecule Input & Live RDKit Validator */}
      <section className="panel" aria-label="Исходная молекула и валидатор RDKit">
        <div className="panel-header">
          <div>
            <h2 className="panel-title">
              Исходная молекула (Seed SMILES) и живой валидатор RDKit
            </h2>
            <p className="panel-subtitle">
              Локальная канонизация, расчёт дескрипторов, проверка алертов PAINS/Brenk и конформный прогноз растворимости logS (MAPIE)
            </p>
          </div>
          <span className="chip chip-mono chip-pass">100% Air-Gapped · RDKit SVG</span>
        </div>

        <div className="panel-body">
          {/* Quick Industrial Presets */}
          <div className="mol-presets-bar" role="group" aria-label="Промышленные пресеты молекул">
            <span className="mol-presets-label">Пресеты:</span>
            {INDUSTRIAL_PRESETS.map((preset) => (
              <button
                key={preset.id}
                type="button"
                className={`demo-filter-pill ${
                  activePresetId === preset.id ? "is-active" : ""
                }`}
                onClick={() => handleSelectPreset(preset)}
              >
                {preset.label}
              </button>
            ))}
          </div>

          <div className="mol-validator-grid">
            {/* Left column: SMILES input & optional multi-seed / patent exclusions */}
            <div className="mol-validator-inputs">
              <form className="mol-smiles-form" onSubmit={handleValidateSubmit}>
                <div className="field">
                  <label htmlFor="mol-primary-smiles" className="field-label">
                    Основной Seed SMILES
                  </label>
                  <div className="mol-smiles-input-row">
                    <input
                      id="mol-primary-smiles"
                      type="text"
                      className="input mono"
                      value={primarySmiles}
                      onChange={(e) => setPrimarySmiles(e.target.value)}
                      placeholder="Например: CCCCCCCCCCCCOS(=O)(=O)[O-].[Na+]"
                      spellCheck={false}
                      autoComplete="off"
                    />
                    <button
                      type="submit"
                      className="btn"
                      disabled={validating}
                      aria-busy={validating}
                    >
                      {validating ? "Проверка..." : "Проверить SMILES"}
                    </button>
                  </div>
                  <span className="field-hint">
                    Введите SMILES целевого ПАВ, присадки, мономера или АФС — расчёт выполняется локально без внешних сервисов.
                  </span>
                </div>
              </form>

              <div className="mol-advanced-toggle-row">
                <button
                  type="button"
                  className="btn btn-sm"
                  aria-expanded={showAdvancedSeeds}
                  onClick={() => setShowAdvancedSeeds((prev) => !prev)}
                >
                  {showAdvancedSeeds
                    ? "Скрыть доп. Seed и патентные исключения"
                    : "Доп. Seed SMILES и исключённые патенты"}
                  {(parseSmilesLines(extraSeedsText).length > 0 ||
                    parseSmilesLines(excludedSmilesText).length > 0) && (
                    <span className="chip chip-mono chip-accent">
                      {parseSmilesLines(extraSeedsText).length +
                        parseSmilesLines(excludedSmilesText).length}
                    </span>
                  )}
                </button>
              </div>

              {showAdvancedSeeds && (
                <div className="mol-extra-textareas">
                  <div className="field">
                    <label htmlFor="mol-extra-seeds" className="field-label">
                      Дополнительные Seed SMILES (по одному на строку, опционально)
                    </label>
                    <textarea
                      id="mol-extra-seeds"
                      className="textarea mono"
                      rows={3}
                      value={extraSeedsText}
                      onChange={(e) => setExtraSeedsText(e.target.value)}
                      placeholder={"CCCCCCCCCCCCOCCOCCO\nCCCCCCCCCCOS(=O)(=O)[O-].[Na+]"}
                      spellCheck={false}
                    />
                  </div>

                  <div className="field">
                    <label htmlFor="mol-excluded-smiles" className="field-label">
                      Исключённые патентные SMILES (проверка новизны по Tanimoto)
                    </label>
                    <textarea
                      id="mol-excluded-smiles"
                      className="textarea mono"
                      rows={3}
                      value={excludedSmilesText}
                      onChange={(e) => setExcludedSmilesText(e.target.value)}
                      placeholder="Укажите структуры из патентной формулы (по одной на строку), чтобы отсеивать близкие аналоги"
                      spellCheck={false}
                    />
                  </div>
                </div>
              )}
            </div>

            {/* Right column: Live Validation Output */}
            <div className="mol-validator-preview">
              {validationApiError !== null && (
                <div className="alert alert-err" role="alert">
                  <span>{validationApiError}</span>
                </div>
              )}

              {validationApiError === null && validating && validationResult === null && (
                <div className="empty-state">Выполняется валидация структуры в RDKit...</div>
              )}

              {validationResult !== null && !validationResult.valid && (
                <div className="alert alert-err" role="alert">
                  <div>
                    <strong>Некорректный SMILES:</strong>{" "}
                    {validationResult.error_message ??
                      "RDKit не смог распознать введённую химическую структуру."}
                  </div>
                </div>
              )}

              {validationResult !== null && validationResult.valid && (
                <div className="mol-preview-card">
                  <div className="mol-preview-top">
                    <MoleculeSvgCanvas
                      svgMarkup={validationResult.svg_markup}
                      altLabel={`2D структура исходной молекулы ${validationResult.canonical_smiles ?? primarySmiles}`}
                      compact={true}
                    />

                    <div className="mol-preview-meta">
                      <div className="mol-id-row">
                        <span className="mol-id-label">Canonical</span>
                        <code
                          className="mol-smiles-code mono"
                          title={validationResult.canonical_smiles ?? ""}
                        >
                          {validationResult.canonical_smiles ?? "—"}
                        </code>
                        {validationResult.canonical_smiles !== null && (
                          <button
                            type="button"
                            className="btn btn-sm mol-copy-btn"
                            onClick={() =>
                              handleCopyText(
                                validationResult.canonical_smiles ?? "",
                                "seed-canonical",
                              )
                            }
                          >
                            {copiedId === "seed-canonical" ? "Скопировано" : "Коп."}
                          </button>
                        )}
                      </div>

                      <div className="mol-id-row">
                        <span className="mol-id-label">InChIKey</span>
                        <span className="mol-inchikey mono">
                          {validationResult.inchikey ?? "—"}
                        </span>
                      </div>

                      {/* PAINS & Brenk Alert Badges */}
                      <div className="chip-group" style={{ marginTop: 4 }}>
                        {validationResult.pains_alerts.length === 0 ? (
                          <span className="chip chip-pass">PAINS: Чисто</span>
                        ) : (
                          <span
                            className="chip chip-err"
                            title={validationResult.pains_alerts.join(", ")}
                          >
                            PAINS ({validationResult.pains_alerts.length}):{" "}
                            {validationResult.pains_alerts.slice(0, 2).join(", ")}
                            {validationResult.pains_alerts.length > 2 ? "…" : ""}
                          </span>
                        )}

                        {validationResult.brenk_alerts.length === 0 ? (
                          <span className="chip chip-pass">Brenk: Чисто</span>
                        ) : (
                          <span
                            className="chip chip-err"
                            title={validationResult.brenk_alerts.join(", ")}
                          >
                            Brenk ({validationResult.brenk_alerts.length}):{" "}
                            {validationResult.brenk_alerts.slice(0, 2).join(", ")}
                            {validationResult.brenk_alerts.length > 2 ? "…" : ""}
                          </span>
                        )}

                        {validationResult.max_tanimoto_excluded !== null && (
                          <span className="chip chip-mono chip-warn">
                            Max Tan. искл.:{" "}
                            {formatNum(validationResult.max_tanimoto_excluded, 3)}
                          </span>
                        )}
                      </div>

                      {/* Descriptor Chips */}
                      {validationResult.descriptors !== null && (
                        <div className="chip-group" style={{ marginTop: 6 }}>
                          <span className="chip chip-mono">
                            MW: {formatNum(validationResult.descriptors.mw, 1)}
                          </span>
                          <span className="chip chip-mono">
                            LogP: {formatNum(validationResult.descriptors.logp, 2)}
                          </span>
                          <span className="chip chip-mono">
                            TPSA: {formatNum(validationResult.descriptors.tpsa, 1)}
                          </span>
                          <span className="chip chip-mono">
                            HBD/HBA: {validationResult.descriptors.hbd}/
                            {validationResult.descriptors.hba}
                          </span>
                          <span className="chip chip-mono">
                            RotB: {validationResult.descriptors.rotatable_bonds}
                          </span>
                          <span className="chip chip-mono">
                            QED: {formatNum(validationResult.descriptors.qed, 2)}
                          </span>
                          <span className="chip chip-mono">
                            SA_Score: {formatNum(validationResult.descriptors.sa_score, 2)}
                          </span>
                        </div>
                      )}
                    </div>
                  </div>

                  <PredictedIntervalsStrip
                    predictions={validationResult.predicted_properties}
                  />
                </div>
              )}
            </div>
          </div>
        </div>
      </section>

      {/* Section 2: Design Parameters & Launch Controls */}
      <section className="panel" aria-label="Параметры генерации аналогов Ядра 2">
        <div className="panel-header">
          <div>
            <h2 className="panel-title">
              Параметры генерации аналогов и фильтры синтезируемости
            </h2>
            <p className="panel-subtitle">
              Многокритериальный отбор структур с контролем сходства Tanimoto, сложности синтеза (SA_Score), новизны и дерева ретросинтеза
            </p>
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

          <div className="mol-params-grid">
            <div className="field">
              <label htmlFor="mol-n-candidates" className="field-label">
                Количество аналогов (4–20)
              </label>
              <select
                id="mol-n-candidates"
                className="select"
                value={String(nCandidates)}
                onChange={(e) => setNCandidates(Number(e.target.value))}
              >
                {CANDIDATE_COUNT_OPTIONS.map((cnt) => (
                  <option key={cnt} value={String(cnt)}>
                    {cnt} кандидатов
                  </option>
                ))}
              </select>
            </div>

            <div className="field">
              <label htmlFor="mol-min-tanimoto" className="field-label">
                Мин. Tanimoto к Seed:{" "}
                <span className="mono">{formatNum(minTanimoto, 2)}</span>
              </label>
              <input
                id="mol-min-tanimoto"
                type="range"
                className="mol-range"
                min={0.05}
                max={0.95}
                step={0.05}
                value={minTanimoto}
                onChange={(e) => setMinTanimoto(Number(e.target.value))}
              />
            </div>

            <div className="field">
              <label htmlFor="mol-max-tanimoto" className="field-label">
                Макс. Tanimoto к Seed:{" "}
                <span className="mono">{formatNum(maxTanimoto, 2)}</span>
              </label>
              <input
                id="mol-max-tanimoto"
                type="range"
                className="mol-range"
                min={0.1}
                max={1.0}
                step={0.05}
                value={maxTanimoto}
                onChange={(e) => setMaxTanimoto(Number(e.target.value))}
              />
            </div>

            <div className="field">
              <label htmlFor="mol-max-sa" className="field-label">
                Макс. SA_Score:{" "}
                <span className="mono">{formatNum(maxSaScore, 1)}</span>
              </label>
              <input
                id="mol-max-sa"
                type="range"
                className="mol-range"
                min={2.0}
                max={10.0}
                step={0.5}
                value={maxSaScore}
                onChange={(e) => setMaxSaScore(Number(e.target.value))}
              />
            </div>

            <div className="field">
              <label htmlFor="mol-novelty-thresh" className="field-label">
                Порог новизны Tanimoto:{" "}
                <span className="mono">{formatNum(noveltyThreshold, 2)}</span>
              </label>
              <input
                id="mol-novelty-thresh"
                type="range"
                className="mol-range"
                min={0.5}
                max={0.99}
                step={0.05}
                value={noveltyThreshold}
                onChange={(e) => setNoveltyThreshold(Number(e.target.value))}
              />
            </div>

            <div className="field">
              <label htmlFor="mol-alpha-select" className="field-label">
                Доверие MAPIE (logS)
              </label>
              <select
                id="mol-alpha-select"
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
          </div>

          {/* Optional Target Bounds (LogP, MW, logS) */}
          <div className="mol-bounds-section">
            <div className="mol-bounds-header">
              Целевые диапазоны свойств (опционально)
            </div>
            <div className="mol-bounds-grid">
              <div className="mol-bound-pair">
                <span className="field-label">LogP</span>
                <div className="mol-bound-inputs">
                  <input
                    type="text"
                    inputMode="decimal"
                    className="input input-sm input-num"
                    placeholder="мин"
                    aria-label="LogP минимум"
                    value={logpMinInput}
                    onChange={(e) => setLogpMinInput(e.target.value)}
                  />
                  <span className="mol-bound-sep">…</span>
                  <input
                    type="text"
                    inputMode="decimal"
                    className="input input-sm input-num"
                    placeholder="макс"
                    aria-label="LogP максимум"
                    value={logpMaxInput}
                    onChange={(e) => setLogpMaxInput(e.target.value)}
                  />
                </div>
              </div>

              <div className="mol-bound-pair">
                <span className="field-label">MW (Da)</span>
                <div className="mol-bound-inputs">
                  <input
                    type="text"
                    inputMode="decimal"
                    className="input input-sm input-num"
                    placeholder="мин"
                    aria-label="MW минимум"
                    value={mwMinInput}
                    onChange={(e) => setMwMinInput(e.target.value)}
                  />
                  <span className="mol-bound-sep">…</span>
                  <input
                    type="text"
                    inputMode="decimal"
                    className="input input-sm input-num"
                    placeholder="макс"
                    aria-label="MW максимум"
                    value={mwMaxInput}
                    onChange={(e) => setMwMaxInput(e.target.value)}
                  />
                </div>
              </div>

              <div className="mol-bound-pair">
                <span className="field-label">logS (растворимость)</span>
                <div className="mol-bound-inputs">
                  <input
                    type="text"
                    inputMode="decimal"
                    className="input input-sm input-num"
                    placeholder="мин"
                    aria-label="logS минимум"
                    value={logsMinInput}
                    onChange={(e) => setLogsMinInput(e.target.value)}
                  />
                  <span className="mol-bound-sep">…</span>
                  <input
                    type="text"
                    inputMode="decimal"
                    className="input input-sm input-num"
                    placeholder="макс"
                    aria-label="logS максимум"
                    value={logsMaxInput}
                    onChange={(e) => setLogsMaxInput(e.target.value)}
                  />
                </div>
              </div>
            </div>
          </div>

          <div className="retrotest-options-row">
            <div className="inline-actions" style={{ gap: 18 }}>
              <label className="checkbox-row">
                <input
                  type="checkbox"
                  checked={applyPainsFilter}
                  onChange={(e) => setApplyPainsFilter(e.target.checked)}
                />
                <span>Фильтр PAINS</span>
              </label>

              <label className="checkbox-row">
                <input
                  type="checkbox"
                  checked={applyBrenkFilter}
                  onChange={(e) => setApplyBrenkFilter(e.target.checked)}
                />
                <span>Фильтр Brenk</span>
              </label>
            </div>

            <button
              type="button"
              className="btn btn-primary"
              disabled={startingRun}
              aria-busy={startingRun}
              onClick={() => void handleStartDesign()}
            >
              {startingRun && <span className="btn-spinner" aria-hidden="true" />}
              <span>
                {startingRun
                  ? "Запуск генерации..."
                  : "Сгенерировать аналоги (Ядро 2)"}
              </span>
            </button>
          </div>
        </div>
      </section>

      {/* Section 3: Run Selector, Metadata & Export Bar */}
      <section className="panel" aria-label="История запусков Ядра 2 и экспорт">
        <div className="panel-header">
          <div className="mol-run-selector-head">
            <label htmlFor="mol-run-select" className="panel-title">
              Запуски проекта ({runs.length})
            </label>
            <select
              id="mol-run-select"
              className="select select-sm mol-run-select"
              value={selectedRunId ?? ""}
              disabled={runs.length === 0 || loadingRuns}
              onChange={(e) => {
                if (e.target.value) {
                  handleSelectRun(e.target.value);
                }
              }}
            >
              {runs.length === 0 ? (
                <option value="">Нет выполненных запусков</option>
              ) : (
                runs.map((run) => {
                  const seedPreview = run.seed_smiles[0]
                    ? run.seed_smiles[0].length > 26
                      ? `${run.seed_smiles[0].slice(0, 25)}…`
                      : run.seed_smiles[0]
                    : "—";
                  return (
                    <option key={run.id} value={run.id}>
                      {formatDateTime(run.created_at)} · {runStatusShort(run.status)} ·{" "}
                      синтез {run.solved_count}/{run.candidate_count} · {seedPreview}
                    </option>
                  );
                })
              )}
            </select>
          </div>

          <div className="inline-actions">
            <button
              type="button"
              className="btn btn-sm"
              disabled={!canExport || downloadingFormat !== null}
              onClick={() => void handleDownloadExport("pdf")}
            >
              {downloadingFormat === "pdf"
                ? "Формирование PDF..."
                : "Скачать отчёт PDF"}
            </button>
            <button
              type="button"
              className="btn btn-sm"
              disabled={!canExport || downloadingFormat !== null}
              onClick={() => void handleDownloadExport("xlsx")}
            >
              {downloadingFormat === "xlsx"
                ? "Формирование XLSX..."
                : "Скачать таблицу XLSX"}
            </button>
          </div>
        </div>

        <div className="panel-body">
          {loadingRuns && activeRun === null && (
            <div className="empty-state">Загрузка истории запусков Ядра 2...</div>
          )}

          {!loadingRuns && activeRun === null && (
            <div className="empty-state">
              Для проекта «{project.name}» генерация аналогов ещё не выполнялась. Выберите пресет или введите Seed SMILES и нажмите «Сгенерировать аналоги (Ядро 2)».
            </div>
          )}

          {activeRun !== null && (
            <>
              {(activeRun.status === "PENDING" || activeRun.status === "RUNNING") && (
                <div
                  className="alert alert-warn"
                  role="status"
                  aria-live="polite"
                  style={{ marginBottom: 14 }}
                >
                  <div className="inline-actions">
                    <JobStatusBadge status={activeRun.status} />
                    <span>
                      Выполняется генерация аналогов, оценка QSAR (MAPIE) и поиск маршрутов ретросинтеза. Карточки появятся автоматически.
                    </span>
                  </div>
                  <span className="mono" style={{ fontSize: 12 }}>
                    run: {activeRun.id.slice(0, 8)}
                  </span>
                </div>
              )}

              {activeRun.status === "FAILED" && (
                <div className="alert alert-err" role="alert" style={{ marginBottom: 14 }}>
                  <div className="inline-actions">
                    <JobStatusBadge status="FAILED" />
                    <span>
                      {activeRun.error_message ??
                        "Запуск молекулярного дизайна завершился ошибкой."}
                    </span>
                  </div>
                </div>
              )}

              <div className="split-row" style={{ marginBottom: 14 }}>
                <div className="chip-group">
                  <JobStatusBadge status={activeRun.status} />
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
                  {activeRun.esol_cv_r2 !== null && (
                    <span
                      className={`chip chip-mono ${
                        activeRun.esol_cv_r2 >= 0.75
                          ? "chip-pass"
                          : activeRun.esol_cv_r2 >= 0.55
                            ? "chip-warn"
                            : "chip-err"
                      }`}
                      title="Коэффициент детерминации кросс-валидации QSAR-модели ESOL (logS)"
                    >
                      ESOL CV R²: {formatNum(activeRun.esol_cv_r2, 3)}
                    </span>
                  )}
                  <span className="chip chip-mono">
                    Синтез: {activeRun.solved_count} / {activeRun.candidate_count}
                  </span>
                  {loadingDetail && (
                    <span className="chip chip-mono">Обновление...</span>
                  )}
                </div>

                <span className="mono" style={{ fontSize: 11.5, color: "var(--ink-muted)" }}>
                  ID: {activeRun.id.slice(0, 8)} · {formatDateTime(activeRun.created_at)}
                </span>
              </div>

              <div className="kpi-strip">
                <div className="kpi-cell">
                  <div className="kpi-label">Кандидатов сгенерировано</div>
                  <div className="kpi-value">{activeRun.candidate_count}</div>
                  <div className="kpi-sub">
                    Запрошено: {activeRun.n_candidates} · Seed: {activeRun.seed_smiles.length}
                  </div>
                </div>

                <div
                  className={`kpi-cell ${
                    activeRun.solved_count > 0 ? "is-pass" : "is-warn"
                  }`}
                >
                  <div className="kpi-label">Синтезируемо (ретросинтез)</div>
                  <div className="kpi-value">
                    {activeRun.solved_count} / {activeRun.candidate_count}
                  </div>
                  <div className="kpi-sub">
                    {activeRun.candidate_count > 0
                      ? `${Math.round((activeRun.solved_count / activeRun.candidate_count) * 100)}% до каталога прекурсоров`
                      : "Нет кандидатов"}
                  </div>
                </div>

                <div
                  className={`kpi-cell ${
                    activeRun.candidates.length > 0 &&
                    novelPassedCount === activeRun.candidates.length
                      ? "is-pass"
                      : ""
                  }`}
                >
                  <div className="kpi-label">Патентная чистота</div>
                  <div className="kpi-value">
                    {novelPassedCount} / {activeRun.candidates.length}
                  </div>
                  <div className="kpi-sub">
                    Порог Tanimoto ≤ {formatNum(activeRun.novelty_tanimoto_threshold, 2)}
                  </div>
                </div>

                <div
                  className={`kpi-cell ${
                    activeRun.esol_cv_r2 !== null
                      ? activeRun.esol_cv_r2 >= 0.75
                        ? "is-pass"
                        : "is-warn"
                      : ""
                  }`}
                >
                  <div className="kpi-label">QSAR ESOL CV R²</div>
                  <div className="kpi-value">
                    {activeRun.esol_cv_r2 !== null
                      ? formatNum(activeRun.esol_cv_r2, 3)
                      : "—"}
                  </div>
                  <div className="kpi-sub">
                    Tanimoto: {formatNum(activeRun.min_tanimoto, 2)}…
                    {formatNum(activeRun.max_tanimoto, 2)} · SA ≤{" "}
                    {formatNum(activeRun.max_sa_score, 1)}
                  </div>
                </div>
              </div>

              {activeRun.warnings.length > 0 && (
                <div className="opt-warnings-banner" role="status">
                  <div className="opt-warnings-title">
                    Замечания генератора ({activeRun.warnings.length})
                  </div>
                  <ul className="opt-warnings-list">
                    {activeRun.warnings.map((warning, idx) => (
                      <li key={idx}>{warning}</li>
                    ))}
                  </ul>
                </div>
              )}
            </>
          )}
        </div>
      </section>

      {/* Section 4: Candidate Molecular Cards Grid */}
      {activeRun !== null && activeRun.candidates.length > 0 && (
        <section className="panel" aria-label="Карточки молекулярных кандидатов">
          <div className="panel-header">
            <div>
              <h2 className="panel-title">
                Сгенерированные аналоги ({filteredCandidates.length} из{" "}
                {activeRun.candidates.length})
              </h2>
              <p className="panel-subtitle">
                Отсортированы по композитному индексу; нажмите «Маршрут ретросинтеза» для просмотра дерева реакций и прекурсоров
              </p>
            </div>

            <div className="inline-actions">
              <label className="checkbox-row" style={{ fontSize: 12.5 }}>
                <input
                  type="checkbox"
                  checked={onlySolved}
                  onChange={(e) => setOnlySolved(e.target.checked)}
                />
                <span>Только синтезируемые</span>
              </label>

              <label className="checkbox-row" style={{ fontSize: 12.5 }}>
                <input
                  type="checkbox"
                  checked={onlyNovel}
                  onChange={(e) => setOnlyNovel(e.target.checked)}
                />
                <span>Только патентно чистые</span>
              </label>

              <input
                type="search"
                className="input input-sm"
                style={{ width: 210 }}
                placeholder="Поиск кода / SMILES..."
                aria-label="Поиск по коду кандидата, SMILES или InChIKey"
                value={candidateSearch}
                onChange={(e) => setCandidateSearch(e.target.value)}
              />
            </div>
          </div>

          <div className="panel-body">
            {filteredCandidates.length === 0 ? (
              <div className="empty-state">
                По выбранным фильтрам кандидатов не найдено. Сбросьте фильтры, чтобы увидеть все {activeRun.candidates.length} структур.
              </div>
            ) : (
              <div className="mol-candidates-grid">
                {filteredCandidates.map((candidate) => (
                  <CandidateMoleculeCard
                    key={candidate.id}
                    candidate={candidate}
                    copiedId={copiedId}
                    onCopy={handleCopyText}
                  />
                ))}
              </div>
            )}
          </div>
        </section>
      )}
    </>
  );
}
