import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { FormEvent } from "react";
import { ApiError, apiClient } from "../api/client";
import type {
  CustomQsarPredictionOut,
  MolecularCandidateOut,
  MolecularDesignRunDetailOut,
  MoleculeValidateResponse,
  ProjectOut,
} from "../api/types";
import { RetrosynthesisTree } from "../components/RetrosynthesisTree";
import { SafeSvgImage } from "../components/SafeSvgImage";
import { EsolOodBadge, formatActualEngine } from "../components/StatusBadges";
import {
  useArrowListNavigation,
  useBodyScrollLock,
  useEscapeKey,
} from "../components/useEscapeKey";
import { useProjectCache } from "../state/projectCache";

interface MolecularDesignPageProps {
  project: ProjectOut;
  onJobsUpdated: () => Promise<void>;
}

const PRESETS: readonly { label: string; smiles: string }[] = [
  { label: "ПАВ (лаурилсульфат)", smiles: "CCCCCCCCCCCCOS(=O)(=O)O" },
  { label: "Присадка (ионол BHT)", smiles: "Cc1cc(C(C)(C)C)c(O)c(C(C)(C)C)c1" },
  { label: "Эксципиент / АФС (ибупрофен)", smiles: "CC(C)Cc1ccc(C(C)C(=O)O)cc1" },
];

function getDefaultPresetForProject(project: ProjectOut): string {
  if (project.vertical === "pharma_biotech") {
    return PRESETS[2].smiles;
  }
  const titleLower = `${project.name} ${project.description ?? ""}`.toLowerCase();
  if (
    project.vertical === "coatings_construction" ||
    /полимер|компаунд|пп-|пэ-|смол|лкм|краск|клей|адгезив/.test(titleLower)
  ) {
    return PRESETS[1].smiles;
  }
  return PRESETS[0].smiles;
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

const OBVIOUS_SMILES_COLUMNS = new Set<string>([
  "smiles",
  "canonical_smiles",
  "smi",
  "structure",
  "mol_smiles",
  "isomeric_smiles",
]);

function isSmilesColumnName(name: string): boolean {
  const lower = name.trim().toLowerCase();
  if (OBVIOUS_SMILES_COLUMNS.has(lower)) {
    return true;
  }
  return lower.includes("smiles");
}

function splitCsvLine(line: string, delimiter: string): string[] {
  const fields: string[] = [];
  let current = "";
  let inQuotes = false;
  for (let i = 0; i < line.length; i += 1) {
    const ch = line[i];
    if (ch === '"') {
      if (inQuotes && line[i + 1] === '"') {
        current += '"';
        i += 1;
      } else {
        inQuotes = !inQuotes;
      }
    } else if (ch === delimiter && !inQuotes) {
      fields.push(current.trim());
      current = "";
    } else {
      current += ch;
    }
  }
  fields.push(current.trim());
  return fields.filter((col) => col.length > 0);
}

function parseCsvHeaders(snippet: string): {
  targetCandidates: string[];
  detectedSmilesColumn: string | null;
} {
  const clean = snippet.replace(/^\uFEFF/, "");
  const firstLine = clean
    .split(/\r?\n/)
    .map((line) => line.trim())
    .find((line) => line.length > 0);
  if (!firstLine) {
    return { targetCandidates: [], detectedSmilesColumn: null };
  }

  let bestCols: string[] = [];
  for (const delim of [";", ",", "\t"]) {
    const cols = splitCsvLine(firstLine, delim);
    if (cols.length > bestCols.length) {
      bestCols = cols;
    }
  }

  const detectedSmilesColumn =
    bestCols.find((col) => isSmilesColumnName(col)) ?? null;
  const targetCandidates = bestCols.filter((col) => !isSmilesColumnName(col));
  return { targetCandidates, detectedSmilesColumn };
}

export function MolecularDesignPage({
  project,
  onJobsUpdated,
}: MolecularDesignPageProps) {
  const cache = useProjectCache();
  const entry = cache.getEntry(project.id);
  const runs = entry.molRuns ?? [];
  const customQsarModels = entry.customQsarModels ?? [];
  const qsarFileInputRef = useRef<HTMLInputElement | null>(null);

  const [seedSmiles, setSeedSmiles] = useState<string>(() =>
    getDefaultPresetForProject(project),
  );
  const [validation, setValidation] = useState<MoleculeValidateResponse | null>(null);
  const [validating, setValidating] = useState<boolean>(false);

  const [nCandidates, setNCandidates] = useState<number>(8);
  const [minTanimoto, setMinTanimoto] = useState<string>("0.25");
  const [maxTanimoto, setMaxTanimoto] = useState<string>("0.85");
  const [maxSa, setMaxSa] = useState<string>("5.5");
  const [applyPains, setApplyPains] = useState<boolean>(true);
  const [applyBrenk, setApplyBrenk] = useState<boolean>(false);
  const [excludedRaw, setExcludedRaw] = useState<string>("");

  const [selectedRunId, setSelectedRunId] = useState<string | null>(null);
  const effectiveRunId = useMemo(() => {
    if (selectedRunId && runs.some((r) => r.id === selectedRunId)) {
      return selectedRunId;
    }
    return runs.find((r) => r.status === "SUCCEEDED")?.id ?? runs[0]?.id ?? null;
  }, [selectedRunId, runs]);

  const activeRun: MolecularDesignRunDetailOut | null =
    effectiveRunId !== null ? (entry.molDetails[effectiveRunId] ?? null) : null;

  const isInitialCached = cache.hasScopes(project.id, ["molecules"]);
  const [loadingRuns, setLoadingRuns] = useState<boolean>(!isInitialCached);
  const [generating, setGenerating] = useState<boolean>(false);
  const [downloadingFormat, setDownloadingFormat] = useState<string | null>(null);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);

  const [inspectedCode, setInspectedCode] = useState<string | null>(null);
  const [copiedSmiles, setCopiedSmiles] = useState<boolean>(false);

  // Custom QSAR CSV training state
  const [qsarFile, setQsarFile] = useState<File | null>(null);
  const [qsarColumns, setQsarColumns] = useState<string[]>([]);
  const [qsarSmilesCol, setQsarSmilesCol] = useState<string | null>(null);
  const [qsarTargetCol, setQsarTargetCol] = useState<string>("");
  const [qsarPropName, setQsarPropName] = useState<string>("");
  const [qsarUnit, setQsarUnit] = useState<string>("");
  const [qsarTraining, setQsarTraining] = useState<boolean>(false);
  const [qsarError, setQsarError] = useState<string | null>(null);
  const [qsarNotice, setQsarNotice] = useState<string | null>(null);

  const validateCurrentSmiles = useCallback(
    async (smilesToCheck: string): Promise<void> => {
      const trimmed = smilesToCheck.trim();
      if (!trimmed) {
        setValidation(null);
        return;
      }
      setValidating(true);
      try {
        const res = await apiClient.validateMolecule({
          smiles: trimmed,
          project_id: project.id,
          predict_properties: true,
          alpha: 0.1,
        });
        setValidation(res);
      } catch {
        setValidation(null);
      } finally {
        setValidating(false);
      }
    },
    [project.id],
  );

  const loadRunDetail = useCallback(
    async (runId: string, force = false): Promise<void> => {
      setSelectedRunId(runId);
      await cache.loadMolDetail(project.id, runId, force);
    },
    [cache, project.id],
  );

  const loadRuns = useCallback(
    async (force = false): Promise<void> => {
      if (force || !cache.hasScopes(project.id, ["molecules"])) {
        setLoadingRuns(true);
      }
      setErrorMessage(null);
      try {
        await cache.ensureScopes(project.id, ["molecules"], force);
      } catch (err: unknown) {
        setErrorMessage(
          err instanceof ApiError
            ? err.detail
            : "Не удалось загрузить историю молекулярного подбора.",
        );
      } finally {
        setLoadingRuns(false);
      }
    },
    [cache, project.id],
  );

  useEffect(() => {
    setInspectedCode(null);
    setSelectedRunId(null);
    setQsarFile(null);
    setQsarColumns([]);
    setQsarSmilesCol(null);
    setQsarTargetCol("");
    setQsarPropName("");
    setQsarUnit("");
    setQsarError(null);
    setQsarNotice(null);
    setSeedSmiles(getDefaultPresetForProject(project));
    void loadRuns(false);
  }, [project.id, project.vertical, project.name, project.description, loadRuns]);

  useEffect(() => {
    if (effectiveRunId && !entry.molDetails[effectiveRunId]) {
      void cache.loadMolDetail(project.id, effectiveRunId, false);
    }
  }, [cache, project.id, effectiveRunId, entry.molDetails]);

  useEffect(() => {
    const timer = window.setTimeout(() => {
      void validateCurrentSmiles(seedSmiles);
    }, 260);
    return () => window.clearTimeout(timer);
  }, [seedSmiles, validateCurrentSmiles]);

  const candidates = activeRun?.candidates ?? [];

  const inspectedCandidate = useMemo<MolecularCandidateOut | null>(() => {
    if (inspectedCode === null) {
      return null;
    }
    return candidates.find((c) => c.candidate_code === inspectedCode) ?? null;
  }, [candidates, inspectedCode]);

  const closeInspector = useCallback((): void => {
    setInspectedCode(null);
  }, []);

  useEscapeKey(inspectedCandidate !== null, closeInspector);
  useBodyScrollLock(inspectedCandidate !== null);

  const getCandKey = useCallback(
    (c: MolecularCandidateOut): string => c.candidate_code,
    [],
  );
  const handleSelectCand = useCallback((c: MolecularCandidateOut): void => {
    setInspectedCode(c.candidate_code);
  }, []);

  useArrowListNavigation(
    candidates,
    inspectedCode,
    getCandKey,
    handleSelectCand,
    candidates.length > 0,
  );

  async function handleGenerate(e: FormEvent<HTMLFormElement>): Promise<void> {
    e.preventDefault();
    const trimmed = seedSmiles.trim();
    if (!trimmed) {
      setErrorMessage("Укажите исходную структуру в формате SMILES.");
      return;
    }

    const minT = Number(minTanimoto.replace(",", "."));
    const maxT = Number(maxTanimoto.replace(",", "."));
    const saLim = Number(maxSa.replace(",", "."));

    setGenerating(true);
    setErrorMessage(null);
    try {
      const excluded = excludedRaw
        .split(/[\n,;]+/)
        .map((s) => s.trim())
        .filter((s) => s.length > 0);

      const started = await apiClient.startMolecularDesign(project.id, {
        seed_smiles: [trimmed],
        n_candidates: nCandidates,
        target_constraints: {},
        excluded_smiles: excluded,
        apply_pains_filter: applyPains,
        apply_brenk_filter: applyBrenk,
        min_tanimoto: Number.isFinite(minT) ? minT : 0.25,
        max_tanimoto: Number.isFinite(maxT) ? maxT : 0.85,
        novelty_tanimoto_threshold: 0.85,
        max_sa_score: Number.isFinite(saLim) ? saLim : 5.5,
        alpha: 0.1,
      });

      await onJobsUpdated();
      for (let i = 0; i < 60; i += 1) {
        const detail = await apiClient.getMolecularDesignRun(
          project.id,
          started.run.id,
        );
        if (detail.status === "SUCCEEDED") {
          const list = await apiClient.listMolecularDesignRuns(project.id);
          cache.updateEntry(project.id, (prev) => ({
            ...prev,
            molRuns: list,
            molDetails: { ...prev.molDetails, [detail.id]: detail },
          }));
          setSelectedRunId(detail.id);
          await onJobsUpdated();
          return;
        }
        if (detail.status === "FAILED") {
          throw new Error(detail.error_message ?? "Генерация аналогов завершилась с ошибкой.");
        }
        await waitMs(500);
      }
    } catch (err: unknown) {
      setErrorMessage(
        err instanceof ApiError
          ? err.detail
          : err instanceof Error
            ? err.message
            : "Не удалось запустить подбор аналогов.",
      );
    } finally {
      setGenerating(false);
    }
  }

  async function handleExport(format: "pdf" | "xlsx"): Promise<void> {
    if (!activeRun) {
      return;
    }
    setDownloadingFormat(format);
    setErrorMessage(null);
    try {
      const blob = await apiClient.downloadMolecularExport(
        project.id,
        activeRun.id,
        format,
      );
      triggerBlobDownload(blob, `formsynth_molecules.${format}`);
    } catch (err: unknown) {
      setErrorMessage(
        err instanceof ApiError
          ? err.detail
          : `Не удалось экспортировать ${format.toUpperCase()}.`,
      );
    } finally {
      setDownloadingFormat(null);
    }
  }

  function handleCopySmiles(smiles: string): void {
    if (navigator.clipboard && typeof navigator.clipboard.writeText === "function") {
      void navigator.clipboard.writeText(smiles).then(() => {
        setCopiedSmiles(true);
        window.setTimeout(() => setCopiedSmiles(false), 1400);
      });
    }
  }

  async function handleSelectQsarFile(file: File | null): Promise<void> {
    setQsarError(null);
    setQsarNotice(null);
    if (!file) {
      setQsarFile(null);
      setQsarColumns([]);
      setQsarSmilesCol(null);
      setQsarTargetCol("");
      return;
    }
    try {
      const snippet = await file.slice(0, 10240).text();
      const { targetCandidates, detectedSmilesColumn } = parseCsvHeaders(snippet);
      if (targetCandidates.length === 0) {
        setQsarFile(null);
        setQsarColumns([]);
        setQsarSmilesCol(null);
        setQsarTargetCol("");
        setQsarError(
          "Не удалось определить столбцы в CSV. Проверьте наличие заголовка (разделитель «,», «;» или Tab).",
        );
        return;
      }
      setQsarFile(file);
      setQsarColumns(targetCandidates);
      setQsarSmilesCol(detectedSmilesColumn);
      setQsarTargetCol(targetCandidates[0]);
      setQsarPropName(targetCandidates[0]);
    } catch {
      setQsarError("Не удалось прочитать заголовки CSV-файла.");
    }
  }

  async function handleTrainQsar(e: FormEvent<HTMLFormElement>): Promise<void> {
    e.preventDefault();
    if (!qsarFile) {
      setQsarError("Выберите CSV-файл с колонкой SMILES и целевым свойством.");
      return;
    }
    if (!qsarTargetCol) {
      setQsarError("Выберите целевой столбец.");
      return;
    }
    const cleanPropName = qsarPropName.trim();
    if (!cleanPropName) {
      setQsarError("Укажите название свойства.");
      return;
    }

    setQsarTraining(true);
    setQsarError(null);
    setQsarNotice(null);
    try {
      const formData = new FormData();
      formData.append("file", qsarFile);
      formData.append("target_column", qsarTargetCol);
      formData.append("property_name", cleanPropName);
      if (qsarUnit.trim().length > 0) {
        formData.append("unit", qsarUnit.trim());
      }
      if (qsarSmilesCol !== null) {
        formData.append("smiles_column", qsarSmilesCol);
      }

      const trained = await apiClient.trainCustomQsar(project.id, formData);
      const updatedModels = await apiClient
        .listCustomQsarModels(project.id)
        .catch(() => [
          trained,
          ...customQsarModels.filter((m) => m.model_id !== trained.model_id),
        ]);
      cache.updateEntry(project.id, (prev) => ({
        ...prev,
        customQsarModels: updatedModels,
      }));
      setQsarFile(null);
      setQsarColumns([]);
      setQsarSmilesCol(null);
      setQsarTargetCol("");
      setQsarPropName("");
      setQsarUnit("");
      setQsarNotice(
        `Модель «${trained.property_name}» обучена (R² ${formatNum(trained.cv_r2, 3)}, n = ${trained.n_samples}).`,
      );
      void validateCurrentSmiles(seedSmiles);
    } catch (err: unknown) {
      setQsarError(
        err instanceof ApiError
          ? err.detail
          : "Не удалось обучить QSAR-модель на выбранном CSV.",
      );
    } finally {
      setQsarTraining(false);
    }
  }

  const liveCustomQsarEntries: [string, CustomQsarPredictionOut][] = useMemo(() => {
    if (!validation?.custom_qsar_predictions) {
      return [];
    }
    return Object.entries(validation.custom_qsar_predictions);
  }, [validation]);

  const inspectedCustomQsarEntries: [string, CustomQsarPredictionOut][] = useMemo(() => {
    if (!inspectedCandidate?.custom_qsar_predictions) {
      return [];
    }
    return Object.entries(inspectedCandidate.custom_qsar_predictions);
  }, [inspectedCandidate]);

  const inspectedIndex =
    inspectedCandidate !== null
      ? candidates.findIndex((c) => c.candidate_code === inspectedCandidate.candidate_code)
      : -1;

  return (
    <div className="stack">
      <div className="page-bar">
        <div className="page-bar-title">
          <h1>Молекулы</h1>
          {activeRun && (
            <span className="count-muted">
              синтезируемых {activeRun.solved_count} из {activeRun.candidate_count}
            </span>
          )}
        </div>

        {activeRun && activeRun.status === "SUCCEEDED" && (
          <div className="inline-row">
            <button
              type="button"
              className="btn-secondary btn-sm"
              disabled={downloadingFormat !== null}
              onClick={() => void handleExport("pdf")}
            >
              {downloadingFormat === "pdf" ? "Формирование…" : "Отчёт PDF"}
            </button>
            <button
              type="button"
              className="btn-secondary btn-sm"
              disabled={downloadingFormat !== null}
              onClick={() => void handleExport("xlsx")}
            >
              {downloadingFormat === "xlsx" ? "Формирование…" : "Таблица XLSX"}
            </button>
          </div>
        )}
      </div>

      {errorMessage !== null && (
        <div className="banner banner-err" role="alert">
          <span>{errorMessage}</span>
        </div>
      )}

      <div className="split-36-64">
        {/* LEFT PANE (36%): Seed SMILES + Live 2D Preview + Search Parameters + Custom QSAR */}
        <div className="stack">
          <section className="surface" aria-label="Исходная структура и параметры поиска">
          <div className="surface-header">
            <h2>Исходная структура</h2>
            {validating && <span className="muted" style={{ fontSize: 12 }}>Проверка…</span>}
          </div>

          <form className="surface-body stack" onSubmit={(e) => void handleGenerate(e)}>
            <div className="stack-sm">
              <div className="inline-row" style={{ gap: 6 }}>
                {PRESETS.map((preset) => (
                  <button
                    key={preset.label}
                    type="button"
                    className={`btn-secondary btn-xs ${
                      seedSmiles.trim() === preset.smiles ? "is-active" : ""
                    }`}
                    onClick={() => setSeedSmiles(preset.smiles)}
                  >
                    {preset.label}
                  </button>
                ))}
              </div>

              <div className="field">
                <label htmlFor="seed-smiles-input" className="field-label">
                  SMILES
                </label>
                <input
                  id="seed-smiles-input"
                  type="text"
                  className="input mono"
                  value={seedSmiles}
                  onChange={(e) => setSeedSmiles(e.target.value)}
                  placeholder="Введите SMILES…"
                  required
                />
              </div>
            </div>

            {validation !== null && !validation.valid && (
              <div className="banner banner-err">
                <span>{validation.error_message ?? "Некорректная запись SMILES."}</span>
              </div>
            )}

            {validation !== null && validation.valid && (
              <div className="stack-sm">
                <div className="mol-preview-box">
                  <SafeSvgImage
                    svgMarkup={validation.svg_markup}
                    alt={`2D-структура ${validation.canonical_smiles ?? seedSmiles}`}
                    className="mol-preview-svg"
                  />
                </div>

                {validation.descriptors && (
                  <div className="kv-grid">
                    <div className="kv-item">
                      <div className="kv-label">Мол. масса</div>
                      <div className="kv-val">{formatNum(validation.descriptors.mw, 1)}</div>
                    </div>
                    <div className="kv-item">
                      <div className="kv-label">LogP</div>
                      <div className="kv-val">{formatNum(validation.descriptors.logp, 2)}</div>
                    </div>
                    <div className="kv-item">
                      <div className="kv-label">SA-индекс</div>
                      <div className="kv-val">
                        {formatNum(validation.descriptors.sa_score, 2)}
                      </div>
                    </div>
                    <div className="kv-item">
                      <div className="kv-label">TPSA</div>
                      <div className="kv-val">{formatNum(validation.descriptors.tpsa, 1)}</div>
                    </div>
                    <div className="kv-item">
                      <div className="kv-label">QED</div>
                      <div className="kv-val">{formatNum(validation.descriptors.qed, 2)}</div>
                    </div>
                    <div className="kv-item">
                      <div className="kv-label">PAINS</div>
                      <div className="kv-val">{validation.pains_alerts.length}</div>
                    </div>
                  </div>
                )}

                {Object.entries(validation.predicted_properties).map(([prop, iv]) => (
                  <div
                    key={prop}
                    className="inline-row"
                    style={{ justifyContent: "space-between", fontSize: 12.5 }}
                  >
                    <span className="secondary">{prop} (90% интервал)</span>
                    <span className="mono">
                      {formatNum(iv.y_hat, 2)}{" "}
                      <span className="muted">
                        [{formatNum(iv.y_low, 2)}; {formatNum(iv.y_high, 2)}]
                      </span>
                    </span>
                  </div>
                ))}

                {validation.esol_ood_status && (
                  <div
                    className="inline-row"
                    style={{ justifyContent: "space-between", fontSize: 12.5 }}
                  >
                    <span className="secondary">Домен ESOL</span>
                    <EsolOodBadge
                      status={validation.esol_ood_status}
                      maxTanimoto={validation.max_tanimoto_esol}
                    />
                  </div>
                )}

                {validation.esol_ood_status === "OUT_OF_DOMAIN" && (
                  <div className="banner banner-warn">
                    <span>
                      Вне домена ESOL: прогноз растворимости ориентировочный (max Tanimoto{" "}
                      {formatNum(validation.max_tanimoto_esol, 2)}).
                    </span>
                  </div>
                )}

                {liveCustomQsarEntries.length > 0 && (
                  <div className="qsar-pred-list">
                    <div className="field-label">Свои QSAR-модели (90% интервал)</div>
                    {liveCustomQsarEntries.map(([key, pred]) => (
                      <div key={key} className="qsar-pred-item">
                        <div className="qsar-pred-row">
                          <span className="cell-primary">
                            {pred.property_name}
                            {pred.unit ? `, ${pred.unit}` : ""}
                          </span>
                          <span className="mono">
                            {formatNum(pred.interval.y_hat, 2)}{" "}
                            <span className="muted">
                              [{formatNum(pred.interval.y_low, 2)};{" "}
                              {formatNum(pred.interval.y_high, 2)}]
                            </span>
                          </span>
                        </div>
                        <div className="qsar-pred-row">
                          <span className="cell-sub">Область применимости</span>
                          <EsolOodBadge
                            status={pred.ood_status}
                            maxTanimoto={pred.max_tanimoto}
                            domainLabel="QSAR"
                          />
                        </div>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            )}

            <div className="form-grid-2">
              <div className="field">
                <label htmlFor="mol-n" className="field-label">
                  Аналогов
                </label>
                <select
                  id="mol-n"
                  className="select select-sm mono"
                  value={nCandidates}
                  onChange={(e) => setNCandidates(Number(e.target.value))}
                >
                  <option value={5}>5</option>
                  <option value={8}>8</option>
                  <option value={12}>12</option>
                  <option value={16}>16</option>
                </select>
              </div>
              <div className="field">
                <label htmlFor="mol-sa" className="field-label">
                  Макс. SA-индекс
                </label>
                <input
                  id="mol-sa"
                  type="text"
                  className="input input-sm mono"
                  value={maxSa}
                  onChange={(e) => setMaxSa(e.target.value)}
                />
              </div>
              <div className="field">
                <label htmlFor="mol-tmin" className="field-label">
                  Tanimoto от
                </label>
                <input
                  id="mol-tmin"
                  type="text"
                  className="input input-sm mono"
                  value={minTanimoto}
                  onChange={(e) => setMinTanimoto(e.target.value)}
                />
              </div>
              <div className="field">
                <label htmlFor="mol-tmax" className="field-label">
                  Tanimoto до
                </label>
                <input
                  id="mol-tmax"
                  type="text"
                  className="input input-sm mono"
                  value={maxTanimoto}
                  onChange={(e) => setMaxTanimoto(e.target.value)}
                />
              </div>
            </div>

            <div className="inline-row" style={{ gap: 14 }}>
              <label className="checkbox-row">
                <input
                  type="checkbox"
                  checked={applyPains}
                  onChange={(e) => setApplyPains(e.target.checked)}
                />
                Фильтр PAINS
              </label>
              <label className="checkbox-row">
                <input
                  type="checkbox"
                  checked={applyBrenk}
                  onChange={(e) => setApplyBrenk(e.target.checked)}
                />
                Фильтр Brenk
              </label>
            </div>

            <details className="surface">
              <summary className="disclosure-summary">
                <span>Исключённые SMILES (патенты)</span>
                <span className="muted">Опционально</span>
              </summary>
              <div className="surface-body">
                <textarea
                  className="textarea mono"
                  placeholder="По одному SMILES в строке"
                  value={excludedRaw}
                  onChange={(e) => setExcludedRaw(e.target.value)}
                />
              </div>
            </details>

            <button
              type="submit"
              className="btn-primary"
              disabled={generating || (validation !== null && !validation.valid)}
            >
              {generating ? "Подбор аналогов…" : "Подобрать аналоги"}
            </button>
          </form>
        </section>

          {/* Custom QSAR (CSV) card */}
          <section className="surface" aria-label="Своя QSAR-модель (CSV)">
            <div className="surface-header">
              <h2>Своя QSAR-модель (CSV)</h2>
              <span className="count-muted">
                {customQsarModels.length > 0 ? `${customQsarModels.length} шт.` : "0"}
              </span>
            </div>

            <div className="surface-body stack">
              <form className="stack-sm" onSubmit={(e) => void handleTrainQsar(e)}>
                <input
                  ref={qsarFileInputRef}
                  type="file"
                  accept=".csv,text/csv"
                  className="file-input-hidden"
                  onChange={(e) => {
                    const f = e.target.files?.[0] ?? null;
                    void handleSelectQsarFile(f);
                    e.target.value = "";
                  }}
                />
                <div className="file-drop">
                  <div className="stack-sm" style={{ gap: 2 }}>
                    <span className="cell-primary">
                      {qsarFile ? qsarFile.name : "Загрузить CSV (SMILES + свойство)"}
                    </span>
                    <span className="cell-sub">
                      {qsarFile
                        ? `Найдено столбцов: ${qsarColumns.length}${
                            qsarSmilesCol ? ` · SMILES: ${qsarSmilesCol}` : ""
                          }`
                        : "Минимум 15 строк, 5-fold GroupKFold по InChIKey"}
                    </span>
                  </div>
                  <button
                    type="button"
                    className="btn-secondary btn-xs"
                    disabled={qsarTraining}
                    onClick={() => qsarFileInputRef.current?.click()}
                  >
                    {qsarFile ? "Другой файл" : "Выбрать CSV"}
                  </button>
                </div>

                {qsarColumns.length > 0 && (
                  <>
                    <div className="field">
                      <label htmlFor="qsar-target-col" className="field-label">
                        Целевой столбец
                      </label>
                      <select
                        id="qsar-target-col"
                        className="select select-sm"
                        value={qsarTargetCol}
                        disabled={qsarTraining}
                        onChange={(e) => {
                          const nextCol = e.target.value;
                          setQsarTargetCol(nextCol);
                          setQsarPropName((prev) =>
                            prev.trim() === "" || prev === qsarTargetCol ? nextCol : prev,
                          );
                        }}
                      >
                        {qsarColumns.map((col) => (
                          <option key={col} value={col}>
                            {col}
                          </option>
                        ))}
                      </select>
                    </div>

                    <div className="form-grid-2">
                      <div className="field">
                        <label htmlFor="qsar-prop-name" className="field-label">
                          Название свойства
                        </label>
                        <input
                          id="qsar-prop-name"
                          type="text"
                          className="input input-sm"
                          placeholder="Напр. Ткип"
                          value={qsarPropName}
                          disabled={qsarTraining}
                          onChange={(e) => setQsarPropName(e.target.value)}
                          required
                        />
                      </div>
                      <div className="field">
                        <label htmlFor="qsar-unit" className="field-label">
                          Ед. изм.
                        </label>
                        <input
                          id="qsar-unit"
                          type="text"
                          className="input input-sm"
                          placeholder="°C, МПа…"
                          value={qsarUnit}
                          disabled={qsarTraining}
                          onChange={(e) => setQsarUnit(e.target.value)}
                        />
                      </div>
                    </div>

                    <button
                      type="submit"
                      className="btn-secondary btn-sm"
                      disabled={qsarTraining || !qsarFile || !qsarTargetCol || !qsarPropName.trim()}
                    >
                      {qsarTraining ? "Обучение QSAR…" : "Обучить QSAR"}
                    </button>
                  </>
                )}

                {qsarError !== null && (
                  <div className="banner banner-err" role="alert">
                    <span>{qsarError}</span>
                  </div>
                )}

                {qsarNotice !== null && (
                  <div className="banner banner-ok" role="status">
                    <span>{qsarNotice}</span>
                  </div>
                )}
              </form>

              {customQsarModels.length > 0 && (
                <div className="stack-sm">
                  <div className="field-label">Обученные модели проекта</div>
                  <div className="qsar-model-list">
                    {customQsarModels.map((model) => (
                      <div key={model.model_id} className="qsar-model-card">
                        <div className="qsar-model-head">
                          <span className="cell-primary">
                            {model.property_name}
                            {model.unit ? `, ${model.unit}` : ""}
                          </span>
                          <span className="inline-badge mono">n = {model.n_samples}</span>
                        </div>
                        <div className="qsar-model-metrics mono">
                          <span>R² {formatNum(model.cv_r2, 3)}</span>
                          <span>MAE {formatNum(model.cv_mae, 3)}</span>
                          <span>
                            Надёжность интервала {(model.cv_picp * 100).toFixed(1)}%
                          </span>
                        </div>
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </div>
          </section>
        </div>

        {/* RIGHT PANE (64%): Analogues Table */}
        <section className="surface" aria-label="Подобранные аналоги">
          <div className="surface-header">
            <div className="inline-row">
              <h2>Аналоги ({candidates.length})</h2>
              {runs.length > 1 && activeRun && (
                <select
                  aria-label="История запусков"
                  className="select select-sm select-auto"
                  style={{ minWidth: 165 }}
                  value={activeRun.id}
                  onChange={(e) => {
                    setInspectedCode(null);
                    void loadRunDetail(e.target.value);
                  }}
                >
                  {runs.map((r, idx) => (
                    <option key={r.id} value={r.id}>
                      Запуск #{runs.length - idx} ({r.candidate_count})
                    </option>
                  ))}
                </select>
              )}
            </div>

            {activeRun && (
              <span className="muted" style={{ fontSize: 12 }}>
                {formatActualEngine(
                  activeRun.actual_engine,
                  activeRun.compute_backend,
                )}
                {activeRun.esol_cv_r2 !== null
                  ? ` · ESOL R² ${formatNum(activeRun.esol_cv_r2, 2)}`
                  : ""}
              </span>
            )}
          </div>

          {loadingRuns ? (
            <div className="empty-block">
              <p>Загрузка результатов…</p>
            </div>
          ) : candidates.length === 0 ? (
            <div className="empty-block">
              <p>
                Аналоги ещё не сгенерированы. Введите SMILES слева и запустите подбор
                структур с проверкой ретросинтеза.
              </p>
            </div>
          ) : (
            <div className="table-scroll">
              <table className="data-table">
                <thead>
                  <tr>
                    <th className="num">№</th>
                    <th>Структура</th>
                    <th>Код</th>
                    <th className="num">MW</th>
                    <th className="num">LogP</th>
                    <th className="num">SA</th>
                    <th className="num">Tanimoto</th>
                    <th>Домен ESOL</th>
                    <th>PAINS</th>
                    <th>Синтез</th>
                    <th className="num">Сырьё, ₽/кг</th>
                  </tr>
                </thead>
                <tbody>
                  {candidates.map((cand) => {
                    const isSelected = inspectedCode === cand.candidate_code;
                    return (
                      <tr
                        key={cand.id}
                        className={`is-clickable ${isSelected ? "is-selected" : ""}`}
                        onClick={() => setInspectedCode(cand.candidate_code)}
                      >
                        <td className="num mono muted">{cand.rank}</td>
                        <td>
                          <SafeSvgImage
                            svgMarkup={cand.svg_markup}
                            alt={cand.candidate_code}
                            className="mol-thumb-svg"
                          />
                        </td>
                        <td className="nowrap">
                          <div className="mono cell-primary nowrap">{cand.candidate_code}</div>
                          <div
                            className="cell-sub mono"
                            style={{
                              maxWidth: 160,
                              overflow: "hidden",
                              textOverflow: "ellipsis",
                              whiteSpace: "nowrap",
                            }}
                            title={cand.canonical_smiles}
                          >
                            {cand.canonical_smiles}
                          </div>
                        </td>
                        <td className="num mono">
                          {formatNum(cand.descriptors?.mw, 1)}
                        </td>
                        <td className="num mono">
                          {formatNum(cand.descriptors?.logp, 2)}
                        </td>
                        <td className="num mono">
                          {formatNum(cand.descriptors?.sa_score, 2)}
                        </td>
                        <td className="num mono">
                          {formatNum(cand.tanimoto_to_seed, 2)}
                        </td>
                        <td>
                          <EsolOodBadge
                            status={cand.esol_ood_status}
                            maxTanimoto={cand.max_tanimoto_esol}
                            compact
                          />
                        </td>
                        <td>
                          {cand.pains_alerts.length === 0 ? (
                            <span className="status-tag is-ok">Чисто</span>
                          ) : (
                            <span className="status-tag is-err">
                              {cand.pains_alerts.length}
                            </span>
                          )}
                        </td>
                        <td>
                          {cand.is_solved ? (
                            <span className="status-tag is-ok">
                              <span className="status-dot" aria-hidden="true" />
                              {cand.synthesis_steps !== null
                                ? `${cand.synthesis_steps} ст.`
                                : "Решён"}
                            </span>
                          ) : (
                            <span className="status-tag is-warn">
                              <span className="status-dot" aria-hidden="true" />
                              Сложный
                            </span>
                          )}
                        </td>
                        <td className="num mono nowrap">
                          {cand.is_solved &&
                          cand.precursor_cost_rub_per_kg !== null &&
                          cand.precursor_cost_rub_per_kg !== undefined
                            ? `${Math.round(cand.precursor_cost_rub_per_kg).toLocaleString("ru-RU")} ₽`
                            : "—"}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          )}
        </section>
      </div>

      {/* SLIDE-OVER: Инспектор молекулы и дерево ретросинтеза */}
      {inspectedCandidate !== null && (
        <div
          className="overlay-backdrop"
          role="presentation"
          onClick={closeInspector}
        >
          <aside
            className="slide-over"
            role="dialog"
            aria-modal="true"
            aria-label={`Инспектор молекулы ${inspectedCandidate.candidate_code}`}
            onClick={(e) => e.stopPropagation()}
          >
            <div className="slide-over-header">
              <div>
                <h2 className="mono">
                  №{inspectedCandidate.rank} · {inspectedCandidate.candidate_code}
                </h2>
                <div className="cell-sub mono">
                  Индекс {formatNum(inspectedCandidate.composite_score, 3)} · Tanimoto{" "}
                  {formatNum(inspectedCandidate.tanimoto_to_seed, 2)}
                </div>
              </div>

              <div className="inline-row" style={{ gap: 4 }}>
                <button
                  type="button"
                  className="btn-ghost btn-xs"
                  aria-label="Предыдущий аналог"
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
                  aria-label="Следующий аналог"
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
                  aria-label="Закрыть инспектор молекулы"
                  onClick={closeInspector}
                >
                  ×
                </button>
              </div>
            </div>

            <div className="slide-over-body">
              <div className="mol-preview-box">
                <SafeSvgImage
                  svgMarkup={inspectedCandidate.svg_markup}
                  alt={inspectedCandidate.candidate_code}
                  className="mol-inspector-svg"
                />
              </div>

              <div className="stack-sm">
                <div className="inline-row" style={{ justifyContent: "space-between" }}>
                  <span className="field-label">Канонический SMILES</span>
                  <button
                    type="button"
                    className="btn-ghost btn-xs"
                    onClick={() =>
                      handleCopySmiles(inspectedCandidate.canonical_smiles)
                    }
                  >
                    {copiedSmiles ? "Скопировано" : "Копировать"}
                  </button>
                </div>
                <div className="mono" style={{ wordBreak: "break-all", fontSize: 12 }}>
                  {inspectedCandidate.canonical_smiles}
                </div>
                <div className="cell-sub mono">
                  InChIKey: {inspectedCandidate.inchikey}
                </div>
              </div>

              {inspectedCandidate.descriptors && (
                <div className="kv-grid">
                  <div className="kv-item">
                    <div className="kv-label">Мол. масса</div>
                    <div className="kv-val">
                      {formatNum(inspectedCandidate.descriptors.mw, 1)}
                    </div>
                  </div>
                  <div className="kv-item">
                    <div className="kv-label">LogP</div>
                    <div className="kv-val">
                      {formatNum(inspectedCandidate.descriptors.logp, 2)}
                    </div>
                  </div>
                  <div className="kv-item">
                    <div className="kv-label">SA-индекс</div>
                    <div className="kv-val">
                      {formatNum(inspectedCandidate.descriptors.sa_score, 2)}
                    </div>
                  </div>
                  <div className="kv-item">
                    <div className="kv-label">TPSA</div>
                    <div className="kv-val">
                      {formatNum(inspectedCandidate.descriptors.tpsa, 1)}
                    </div>
                  </div>
                  <div className="kv-item">
                    <div className="kv-label">QED</div>
                    <div className="kv-val">
                      {formatNum(inspectedCandidate.descriptors.qed, 2)}
                    </div>
                  </div>
                  <div className="kv-item">
                    <div className="kv-label">Новизна</div>
                    <div className="kv-val">
                      {inspectedCandidate.novelty_passed ? "Да" : "Риск"}
                    </div>
                  </div>
                </div>
              )}

              {Object.keys(inspectedCandidate.predicted_properties).length > 0 && (
                <div className="inspector-section">
                  <div className="inspector-section-title">
                    <span>Прогноз свойств (90% интервал)</span>
                    <EsolOodBadge
                      status={inspectedCandidate.esol_ood_status}
                      maxTanimoto={inspectedCandidate.max_tanimoto_esol}
                    />
                  </div>
                  {inspectedCandidate.esol_ood_status === "OUT_OF_DOMAIN" && (
                    <div className="banner banner-warn">
                      <span>
                        Вне домена ESOL: прогноз растворимости ориентировочный (max Tanimoto{" "}
                        {formatNum(inspectedCandidate.max_tanimoto_esol, 2)}).
                      </span>
                    </div>
                  )}
                  <div className="surface">
                    <table className="data-table">
                      <tbody>
                        {Object.entries(inspectedCandidate.predicted_properties).map(
                          ([prop, iv]) => (
                            <tr key={prop}>
                              <td>{prop}</td>
                              <td className="num mono cell-primary">
                                {formatNum(iv.y_hat, 2)}
                              </td>
                              <td className="num mono muted">
                                [{formatNum(iv.y_low, 2)}; {formatNum(iv.y_high, 2)}]
                              </td>
                            </tr>
                          ),
                        )}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}

              {inspectedCustomQsarEntries.length > 0 && (
                <div className="inspector-section">
                  <div className="inspector-section-title">
                    <span>Свои QSAR-модели (90% интервал)</span>
                  </div>
                  <div className="surface">
                    <table className="data-table">
                      <thead>
                        <tr>
                          <th>Свойство</th>
                          <th className="num">Прогноз</th>
                          <th className="num">Интервал 90%</th>
                          <th>Домен</th>
                        </tr>
                      </thead>
                      <tbody>
                        {inspectedCustomQsarEntries.map(([key, pred]) => (
                          <tr key={key}>
                            <td>
                              <div className="cell-primary">{pred.property_name}</div>
                              {pred.unit && <div className="cell-sub">{pred.unit}</div>}
                            </td>
                            <td className="num mono cell-primary">
                              {formatNum(pred.interval.y_hat, 2)}
                            </td>
                            <td className="num mono muted">
                              [{formatNum(pred.interval.y_low, 2)};{" "}
                              {formatNum(pred.interval.y_high, 2)}]
                            </td>
                            <td>
                              <EsolOodBadge
                                status={pred.ood_status}
                                maxTanimoto={pred.max_tanimoto}
                                domainLabel="QSAR"
                                compact
                              />
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}

              {(inspectedCandidate.pains_alerts.length > 0 ||
                inspectedCandidate.brenk_alerts.length > 0) && (
                <div className="banner banner-warn">
                  <span>
                    Предупреждения:{" "}
                    {[
                      ...inspectedCandidate.pains_alerts.map((a) => `PAINS: ${a}`),
                      ...inspectedCandidate.brenk_alerts.map((a) => `Brenk: ${a}`),
                    ].join(", ")}
                  </span>
                </div>
              )}

              <div className="inspector-section">
                <div className="inspector-section-title">
                  <span>Дерево ретросинтеза</span>
                  <span className="muted" style={{ fontWeight: 400 }}>
                    {inspectedCandidate.is_solved
                      ? `Стадий: ${inspectedCandidate.synthesis_steps ?? 0}${
                          inspectedCandidate.precursor_cost_rub_per_kg !== null &&
                          inspectedCandidate.precursor_cost_rub_per_kg !== undefined
                            ? ` · Сырьё ~${Math.round(
                                inspectedCandidate.precursor_cost_rub_per_kg,
                              ).toLocaleString("ru-RU")} ₽/кг`
                            : ""
                        }`
                      : "Маршрут не завершён"}
                  </span>
                </div>
                <RetrosynthesisTree node={inspectedCandidate.route_tree} />
              </div>
            </div>
          </aside>
        </div>
      )}
    </div>
  );
}
