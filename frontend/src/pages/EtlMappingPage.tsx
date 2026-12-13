import { useCallback, useEffect, useRef, useState } from "react";
import type { ChangeEvent, DragEvent } from "react";
import { ApiError, apiClient } from "../api/client";
import type {
  BackgroundJobOut,
  BatchOut,
  ColumnMappingItem,
  ColumnRole,
  EtlSummaryOut,
  IngredientOut,
  ProjectOut,
  UploadPreviewOut,
} from "../api/types";
import {
  CensoredBadge,
  JobStatusBadge,
  MassBalanceBadge,
  MatchMethodBadge,
  OutlierBadge,
  SpecStatusBadge,
} from "../components/StatusBadges";

interface EtlMappingPageProps {
  project: ProjectOut;
  onJobsUpdated: () => Promise<void>;
}

type BatchFilter = "all" | "mass_error" | "outliers" | "failed_spec" | "excluded";

const COLUMN_ROLE_OPTIONS: readonly { value: ColumnRole; label: string }[] = [
  { value: "batch_code", label: "Код замеса" },
  { value: "experiment_date", label: "Дата опыта" },
  { value: "ingredient", label: "Сырьё (% масс.)" },
  { value: "process_param", label: "Параметр процесса" },
  { value: "target_property", label: "Целевое свойство" },
  { value: "note", label: "Комментарий технолога" },
  { value: "ignore", label: "Игнорировать" },
];

function formatNumber(val: number | null, digits = 2): string {
  if (val === null) {
    return "—";
  }
  return val.toLocaleString("ru-RU", {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  });
}

function getSampleValues(
  rows: Record<string, string | number | null>[],
  columnName: string,
): string {
  const values: string[] = [];
  for (const row of rows) {
    const raw = row[columnName];
    if (raw !== null && raw !== undefined && String(raw).trim() !== "") {
      values.push(String(raw));
    }
    if (values.length >= 3) {
      break;
    }
  }
  return values.length > 0 ? values.join(" · ") : "пусто";
}

export function EtlMappingPage({ project, onJobsUpdated }: EtlMappingPageProps) {
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const [ingredients, setIngredients] = useState<IngredientOut[]>([]);
  const [etlSummary, setEtlSummary] = useState<EtlSummaryOut | null>(null);
  const [batches, setBatches] = useState<BatchOut[]>([]);
  const [totalBatches, setTotalBatches] = useState<number>(0);
  const [loadingData, setLoadingData] = useState<boolean>(true);

  const [dragOver, setDragOver] = useState<boolean>(false);
  const [uploading, setUploading] = useState<boolean>(false);
  const [refreshingPreview, setRefreshingPreview] = useState<boolean>(false);
  const [preview, setPreview] = useState<UploadPreviewOut | null>(null);
  const [selectedSheet, setSelectedSheet] = useState<string>("");
  const [headerRowIndex, setHeaderRowIndex] = useState<number>(0);
  const [mapping, setMapping] = useState<ColumnMappingItem[]>([]);
  const [importDetectedTargets, setImportDetectedTargets] = useState<boolean>(true);
  const [epsilonOverride, setEpsilonOverride] = useState<string>(
    String(project.mass_balance_epsilon),
  );
  const [gtMultiplier, setGtMultiplier] = useState<string>("1.1");

  const previewReqSeqRef = useRef<number>(0);

  const [committing, setCommitting] = useState<boolean>(false);
  const [activeEtlJob, setActiveEtlJob] = useState<BackgroundJobOut | null>(null);

  const [batchFilter, setBatchFilter] = useState<BatchFilter>("all");
  const [expandedBatchIds, setExpandedBatchIds] = useState<Record<string, boolean>>({});
  const [updatingBatchIds, setUpdatingBatchIds] = useState<Record<string, boolean>>({});

  const [auditDrawerOpen, setAuditDrawerOpen] = useState<boolean>(false);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [infoMessage, setInfoMessage] = useState<string | null>(null);

  const loadWorkspaceData = useCallback(async (): Promise<void> => {
    setLoadingData(true);
    try {
      const [ingList, summary, batchResp] = await Promise.all([
        apiClient.listIngredients(project.id),
        apiClient.getEtlSummary(project.id),
        apiClient.listBatches(project.id),
      ]);
      setIngredients(ingList);
      setEtlSummary(summary);
      setBatches(batchResp.items);
      setTotalBatches(batchResp.total);
    } catch (err: unknown) {
      if (err instanceof ApiError) {
        setErrorMessage(err.detail);
      } else {
        setErrorMessage("Не удалось загрузить ETL-данные проекта.");
      }
    } finally {
      setLoadingData(false);
    }
  }, [project.id]);

  useEffect(() => {
    previewReqSeqRef.current += 1;
    setPreview(null);
    setRefreshingPreview(false);
    setActiveEtlJob(null);
    setErrorMessage(null);
    setInfoMessage(null);
    setEpsilonOverride(String(project.mass_balance_epsilon));
    void loadWorkspaceData();
  }, [project.id, project.mass_balance_epsilon, loadWorkspaceData]);

  const activeEtlJobId = activeEtlJob?.id ?? null;
  const activeEtlJobStatus = activeEtlJob?.status ?? null;

  useEffect(() => {
    if (
      activeEtlJobId === null ||
      (activeEtlJobStatus !== "PENDING" && activeEtlJobStatus !== "RUNNING")
    ) {
      return;
    }

    let cancelled = false;
    let consecutiveFailures = 0;

    const timerId = window.setInterval(() => {
      void (async () => {
        try {
          const updated = await apiClient.getJob(activeEtlJobId);
          if (cancelled) {
            return;
          }
          consecutiveFailures = 0;
          setActiveEtlJob(updated);
          if (updated.status === "SUCCEEDED" || updated.status === "FAILED") {
            window.clearInterval(timerId);
            await loadWorkspaceData();
            await onJobsUpdated();
            if (!cancelled && updated.status === "SUCCEEDED") {
              setInfoMessage("ETL-импорт завершён. Таблица замесов и диагностика обновлены.");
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
                : "Нет ответа от сервера при проверке статуса ETL.";
            setErrorMessage(
              `Опрос статуса ETL остановлен после 5 ошибок подряд: ${detail}`,
            );
          }
        }
      })();
    }, 1800);

    return () => {
      cancelled = true;
      window.clearInterval(timerId);
    };
  }, [activeEtlJobId, activeEtlJobStatus, loadWorkspaceData, onJobsUpdated]);

  async function refreshUploadPreview(
    uploadId: string,
    nextSheet: string | null,
    nextHeaderRow: number | null,
  ): Promise<void> {
    const seq = previewReqSeqRef.current + 1;
    previewReqSeqRef.current = seq;
    setRefreshingPreview(true);
    setErrorMessage(null);
    try {
      const updated = await apiClient.previewUpload(
        project.id,
        uploadId,
        nextSheet,
        nextHeaderRow,
      );
      if (previewReqSeqRef.current !== seq) {
        return;
      }
      setPreview(updated);
      setSelectedSheet(updated.selected_sheet ?? nextSheet ?? updated.sheets[0] ?? "");
      setHeaderRowIndex(updated.detected_header_row);
      setMapping(updated.suggested_mapping);
      setImportDetectedTargets(updated.detected_targets.length > 0);
      setInfoMessage(
        `Предпросмотр обновлён: лист «${updated.selected_sheet ?? "по умолчанию"}», строка заголовков ${updated.detected_header_row} (${updated.columns.length} колонок).`,
      );
    } catch (err: unknown) {
      if (previewReqSeqRef.current !== seq) {
        return;
      }
      if (err instanceof ApiError) {
        setErrorMessage(err.detail);
      } else {
        setErrorMessage("Не удалось обновить предпросмотр листа и заголовков.");
      }
    } finally {
      if (previewReqSeqRef.current === seq) {
        setRefreshingPreview(false);
      }
    }
  }

  async function processSelectedFile(file: File): Promise<void> {
    setErrorMessage(null);
    setInfoMessage(null);
    setUploading(true);
    try {
      const result = await apiClient.uploadFilePreview(project.id, file);
      setPreview(result);
      setSelectedSheet(result.selected_sheet ?? result.sheets[0] ?? "");
      setHeaderRowIndex(result.detected_header_row);
      setMapping(result.suggested_mapping);
      setImportDetectedTargets(result.detected_targets.length > 0);
      setInfoMessage(
        `Файл «${result.filename}» разобран (${result.columns.length} колонок). Проверьте маппинг перед загрузкой.`,
      );
    } catch (err: unknown) {
      if (err instanceof ApiError) {
        setErrorMessage(err.detail);
      } else {
        setErrorMessage("Ошибка разбора загружаемого файла.");
      }
    } finally {
      setUploading(false);
    }
  }

  function handleFileInputChange(event: ChangeEvent<HTMLInputElement>): void {
    const file = event.target.files?.[0];
    if (file) {
      void processSelectedFile(file);
    }
    event.target.value = "";
  }

  function handleDrop(event: DragEvent<HTMLDivElement>): void {
    event.preventDefault();
    setDragOver(false);
    const file = event.dataTransfer.files?.[0];
    if (file) {
      void processSelectedFile(file);
    }
  }

  function handleRoleChange(columnName: string, nextRole: ColumnRole): void {
    setMapping((prev) =>
      prev.map((item) => {
        if (item.column_name !== columnName) {
          return item;
        }
        if (nextRole !== "ingredient") {
          return {
            ...item,
            role: nextRole,
            canonical_ingredient_id: null,
            canonical_code: null,
          };
        }
        return {
          ...item,
          role: nextRole,
        };
      }),
    );
  }

  function handleCanonicalIngredientChange(
    columnName: string,
    ingredientId: string,
  ): void {
    const ing = ingredients.find((i) => i.id === ingredientId) ?? null;
    setMapping((prev) =>
      prev.map((item) => {
        if (item.column_name !== columnName) {
          return item;
        }
        return {
          ...item,
          canonical_ingredient_id: ing ? ing.id : null,
          canonical_code: ing ? ing.canonical_code : null,
          match_method: ing ? "manual" : null,
          confidence: ing ? 1.0 : null,
        };
      }),
    );
  }

  function handleUnitChange(columnName: string, unitValue: string): void {
    setMapping((prev) =>
      prev.map((item) =>
        item.column_name === columnName
          ? { ...item, unit: unitValue.trim().length > 0 ? unitValue : null }
          : item,
      ),
    );
  }

  async function handleCommitUpload(): Promise<void> {
    if (preview === null || refreshingPreview) {
      return;
    }
    setErrorMessage(null);
    setInfoMessage(null);

    const trimmedEps = epsilonOverride.trim();
    const parsedEps =
      trimmedEps.length > 0 ? Number(trimmedEps.replace(/\s+/g, "").replace(",", ".")) : Number.NaN;
    if (trimmedEps.length > 0 && (Number.isNaN(parsedEps) || !Number.isFinite(parsedEps) || parsedEps <= 0 || parsedEps > 5)) {
      setErrorMessage("Допуск баланса масс ε должен быть в диапазоне (0; 5] %.");
      return;
    }

    const trimmedGt = gtMultiplier.trim();
    const parsedGt =
      trimmedGt.length > 0 ? Number(trimmedGt.replace(/\s+/g, "").replace(",", ".")) : Number.NaN;
    if (trimmedGt.length > 0 && (Number.isNaN(parsedGt) || !Number.isFinite(parsedGt) || parsedGt < 1.0)) {
      setErrorMessage("Множитель для «>предела» должен быть не меньше 1.0.");
      return;
    }

    setCommitting(true);
    try {
      const resp = await apiClient.commitUpload(project.id, preview.upload_id, {
        sheet_name: selectedSheet.length > 0 ? selectedSheet : null,
        header_row_index: headerRowIndex,
        column_mapping: mapping,
        import_detected_targets: importDetectedTargets,
        mass_balance_epsilon:
          !Number.isNaN(parsedEps) && parsedEps > 0 ? parsedEps : undefined,
        gt_multiplier:
          !Number.isNaN(parsedGt) && parsedGt >= 1.0 ? parsedGt : undefined,
      });

      const job = await apiClient.getJob(resp.job_id);
      setActiveEtlJob(job);
      await onJobsUpdated();

      if (job.status === "SUCCEEDED") {
        await loadWorkspaceData();
        setInfoMessage("ETL-импорт выполнен синхронно. Замесы загружены в БД.");
      } else {
        setInfoMessage(
          `Задача ETL поставлена в очередь ${resp.queue} (ID: ${resp.job_id.slice(0, 8)}).`,
        );
      }
    } catch (err: unknown) {
      if (err instanceof ApiError) {
        setErrorMessage(err.detail);
      } else {
        setErrorMessage("Не удалось запустить ETL-импорт.");
      }
    } finally {
      setCommitting(false);
    }
  }

  async function handleNormalizeBatch(batch: BatchOut): Promise<void> {
    setErrorMessage(null);
    setUpdatingBatchIds((prev) => ({ ...prev, [batch.id]: true }));
    try {
      const updated = await apiClient.updateBatch(project.id, batch.id, {
        normalize_mass_balance: true,
      });
      setBatches((prev) => prev.map((b) => (b.id === updated.id ? updated : b)));
      const summary = await apiClient.getEtlSummary(project.id);
      setEtlSummary(summary);
      setInfoMessage(`Замес ${updated.batch_code} нормализован до 100,00%.`);
    } catch (err: unknown) {
      if (err instanceof ApiError) {
        setErrorMessage(err.detail);
      } else {
        setErrorMessage("Не удалось нормализовать баланс масс.");
      }
    } finally {
      setUpdatingBatchIds((prev) => ({ ...prev, [batch.id]: false }));
    }
  }

  async function handleToggleExclude(batch: BatchOut): Promise<void> {
    setErrorMessage(null);
    setUpdatingBatchIds((prev) => ({ ...prev, [batch.id]: true }));
    try {
      const updated = await apiClient.updateBatch(project.id, batch.id, {
        excluded_from_training: !batch.excluded_from_training,
      });
      setBatches((prev) => prev.map((b) => (b.id === updated.id ? updated : b)));
      const summary = await apiClient.getEtlSummary(project.id);
      setEtlSummary(summary);
    } catch (err: unknown) {
      if (err instanceof ApiError) {
        setErrorMessage(err.detail);
      } else {
        setErrorMessage("Не удалось обновить статус исключения замеса.");
      }
    } finally {
      setUpdatingBatchIds((prev) => ({ ...prev, [batch.id]: false }));
    }
  }

  function toggleExpandBatch(batchId: string): void {
    setExpandedBatchIds((prev) => ({ ...prev, [batchId]: !prev[batchId] }));
  }

  const filteredBatches = batches.filter((batch) => {
    if (batchFilter === "mass_error") {
      return batch.mass_balance_error;
    }
    if (batchFilter === "outliers") {
      return batch.outlier_suspect;
    }
    if (batchFilter === "failed_spec") {
      return batch.passed_spec === false;
    }
    if (batchFilter === "excluded") {
      return batch.excluded_from_training;
    }
    return true;
  });

  const missingColumnsEntries = etlSummary
    ? Object.entries(etlSummary.missing_ratio_by_column).sort((a, b) => b[1] - a[1])
    : [];

  return (
    <>
      {errorMessage !== null && (
        <div className="alert alert-err" role="alert">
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
        <div className="alert alert-pass" role="status">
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

      {/* KPI Summary Bar */}
      <section aria-label="Сводка качества данных ETL">
        <div className="kpi-strip">
          <div className="kpi-cell">
            <div className="kpi-label">Всего замесов</div>
            <div className="kpi-value">{etlSummary?.total_batches ?? totalBatches}</div>
          </div>
          <div
            className={`kpi-cell ${
              (etlSummary?.mass_balance_error_count ?? 0) > 0 ? "is-err" : "is-pass"
            }`}
          >
            <div className="kpi-label">Ошибки баланса масс</div>
            <div className="kpi-value">
              {etlSummary?.mass_balance_error_count ?? 0}
            </div>
          </div>
          <div
            className={`kpi-cell ${
              (etlSummary?.outlier_suspect_count ?? 0) > 0 ? "is-warn" : ""
            }`}
          >
            <div className="kpi-label">Подозрения на выброс</div>
            <div className="kpi-value">
              {etlSummary?.outlier_suspect_count ?? 0}
            </div>
          </div>
          <div className="kpi-cell">
            <div className="kpi-label">Брак ГОСТ/ТУ (в обучении)</div>
            <div className="kpi-value">
              {etlSummary?.failed_spec_batches ?? 0}
            </div>
          </div>
          <div className="kpi-cell">
            <div className="kpi-label">Цензурированные (&lt; / &gt;)</div>
            <div className="kpi-value">
              {etlSummary?.censored_value_count ?? 0}
            </div>
          </div>
          <div className="kpi-cell">
            <div className="kpi-label">Исключено технологом</div>
            <div className="kpi-value">
              {etlSummary?.excluded_from_training_count ?? 0}
            </div>
          </div>
        </div>
      </section>

      {/* File Upload Dropzone & Mapping */}
      <section className="panel">
        <div className="panel-header">
          <div>
            <h2 className="panel-title">Загрузка исторического журнала испытаний</h2>
            <p className="panel-subtitle">
              Поддержка «грязных» Excel (.xlsx), CSV и табличных PDF с плавающими шапками, запятыми и синонимами сырья
            </p>
          </div>
          <div className="inline-actions">
            <button
              type="button"
              className="btn btn-sm"
              onClick={() => setAuditDrawerOpen(true)}
            >
              Аудит синонимов и пропусков ({etlSummary?.synonym_audit.length ?? 0})
            </button>
          </div>
        </div>

        <div className="panel-body">
          <input
            ref={fileInputRef}
            type="file"
            accept=".xlsx,.csv,.pdf"
            style={{ display: "none" }}
            onChange={handleFileInputChange}
          />

          <div
            className={`dropzone ${dragOver ? "is-dragover" : ""}`}
            role="button"
            tabIndex={0}
            aria-label="Загрузить журнал испытаний Excel, CSV или PDF"
            onClick={() => fileInputRef.current?.click()}
            onKeyDown={(e) => {
              if (e.key === "Enter" || e.key === " ") {
                e.preventDefault();
                fileInputRef.current?.click();
              }
            }}
            onDragOver={(e) => {
              e.preventDefault();
              setDragOver(true);
            }}
            onDragLeave={() => setDragOver(false)}
            onDrop={handleDrop}
          >
            <div className="dropzone-title">
              {uploading
                ? "Разбор структуры файла и поиск синонимов..."
                : "Перетащите файл журнала сюда или нажмите для выбора"}
            </div>
            <div className="dropzone-sub">
              Форматы: .xlsx (многолистовые журналы), .csv, .pdf · Справочник сырья проекта: {ingredients.length} поз.
            </div>
          </div>

          {activeEtlJob !== null && (
            <div
              className="job-card"
              style={{ marginTop: 14, backgroundColor: "#ffffff" }}
            >
              <div className="job-card-head">
                <span className="mono" style={{ fontWeight: 600 }}>
                  Активный ETL-импорт ({activeEtlJob.job_type})
                </span>
                <div className="chip-group">
                  <span className="chip chip-mono">{activeEtlJob.queue_name}</span>
                  <JobStatusBadge status={activeEtlJob.status} />
                </div>
              </div>
              <div className="progress-track">
                <div
                  className="progress-fill"
                  style={{
                    width: `${Math.min(100, Math.max(0, activeEtlJob.progress_pct))}%`,
                  }}
                />
              </div>
              {activeEtlJob.error_message && (
                <div className="alert alert-err" style={{ marginTop: 6 }}>
                  {activeEtlJob.error_message}
                </div>
              )}
            </div>
          )}

          {preview !== null && (
            <div style={{ marginTop: 18 }}>
              <div className="split-row" style={{ marginBottom: 12 }}>
                <div className="chip-group">
                  <span className="chip chip-accent chip-mono">
                    {preview.file_format.toUpperCase()}
                  </span>
                  <strong>{preview.filename}</strong>
                  <span className="chip chip-mono">
                    Колонок: {preview.columns.length}
                  </span>
                  <span className="chip chip-mono">
                    Предпросмотр: {preview.preview_rows.length} строк
                  </span>
                  {refreshingPreview && (
                    <span className="chip chip-warn">Обновление колонок...</span>
                  )}
                </div>

                <button
                  type="button"
                  className="btn btn-sm"
                  onClick={() => {
                    previewReqSeqRef.current += 1;
                    setRefreshingPreview(false);
                    setPreview(null);
                  }}
                >
                  Сбросить предпросмотр
                </button>
              </div>

              <div className="form-grid" style={{ marginBottom: 14 }}>
                {preview.sheets.length > 0 && (
                  <div className="field">
                    <label htmlFor="etl-sheet" className="field-label">
                      Лист Excel
                    </label>
                    <select
                      id="etl-sheet"
                      className="select select-sm"
                      value={selectedSheet}
                      disabled={committing}
                      onChange={(e) => {
                        const nextSheet = e.target.value;
                        setSelectedSheet(nextSheet);
                        void refreshUploadPreview(preview.upload_id, nextSheet, null);
                      }}
                    >
                      {preview.sheets.map((sheet) => (
                        <option key={sheet} value={sheet}>
                          {sheet}
                        </option>
                      ))}
                    </select>
                  </div>
                )}

                <div className="field">
                  <label htmlFor="etl-header-row" className="field-label">
                    Строка заголовков (0-index)
                  </label>
                  <input
                    id="etl-header-row"
                    type="number"
                    min={0}
                    className="input input-sm input-num"
                    value={headerRowIndex}
                    disabled={committing}
                    onChange={(e) => {
                      const nextRow = Math.max(0, Number.parseInt(e.target.value, 10) || 0);
                      setHeaderRowIndex(nextRow);
                      void refreshUploadPreview(
                        preview.upload_id,
                        selectedSheet.length > 0 ? selectedSheet : null,
                        nextRow,
                      );
                    }}
                  />
                </div>

                <div className="field">
                  <label htmlFor="etl-epsilon" className="field-label">
                    Допуск баланса масс ε (±%)
                  </label>
                  <input
                    id="etl-epsilon"
                    type="number"
                    step="0.05"
                    min="0.01"
                    max="5"
                    className="input input-sm input-num"
                    value={epsilonOverride}
                    onChange={(e) => setEpsilonOverride(e.target.value)}
                  />
                </div>

                <div className="field">
                  <label htmlFor="etl-gt-mult" className="field-label">
                    Множитель для «&gt;предела»
                  </label>
                  <input
                    id="etl-gt-mult"
                    type="number"
                    step="0.05"
                    min="1.0"
                    className="input input-sm input-num"
                    value={gtMultiplier}
                    onChange={(e) => setGtMultiplier(e.target.value)}
                  />
                </div>
              </div>

              {preview.detected_targets.length > 0 && (
                <div className="alert" style={{ marginBottom: 14 }}>
                  <div>
                    <label className="checkbox-row">
                      <input
                        type="checkbox"
                        checked={importDetectedTargets}
                        onChange={(e) => setImportDetectedTargets(e.target.checked)}
                      />
                      <span>
                        Импортировать обнаруженные допуски ГОСТ/ТУ ({preview.detected_targets.length}):
                      </span>
                    </label>
                    <div className="chip-group" style={{ marginTop: 6 }}>
                      {preview.detected_targets.map((t) => (
                        <span key={t.property_name} className="chip chip-mono">
                          {t.property_name}
                          {t.min_limit !== null ? ` ≥ ${t.min_limit}` : ""}
                          {t.max_limit !== null ? ` ≤ ${t.max_limit}` : ""}
                          {t.unit ? ` ${t.unit}` : ""}
                        </span>
                      ))}
                    </div>
                  </div>
                </div>
              )}

              <div
                style={{
                  border: "1px solid var(--border-default)",
                  borderRadius: "var(--radius-sm)",
                  overflow: "hidden",
                  marginBottom: 14,
                }}
              >
                <div className="table-wrap">
                  <table className="data-table">
                    <thead>
                      <tr>
                        <th>Колонка файла</th>
                        <th>Примеры значений</th>
                        <th>Роль в ETL</th>
                        <th>Каноническое сырьё</th>
                        <th>Матчинг синонима</th>
                        <th>Ед. изм.</th>
                      </tr>
                    </thead>
                    <tbody>
                      {mapping.map((col) => (
                        <tr key={col.column_name}>
                          <td style={{ fontWeight: 600 }}>{col.column_name}</td>
                          <td
                            className="mono"
                            style={{
                              fontSize: 11.5,
                              color: "var(--ink-muted)",
                              maxWidth: 210,
                              overflow: "hidden",
                              textOverflow: "ellipsis",
                              whiteSpace: "nowrap",
                            }}
                            title={getSampleValues(preview.preview_rows, col.column_name)}
                          >
                            {getSampleValues(preview.preview_rows, col.column_name)}
                          </td>
                          <td>
                            <select
                              className="select select-sm"
                              aria-label={`Роль для колонки ${col.column_name}`}
                              value={col.role}
                              onChange={(e) =>
                                handleRoleChange(
                                  col.column_name,
                                  e.target.value as ColumnRole,
                                )
                              }
                            >
                              {COLUMN_ROLE_OPTIONS.map((opt) => (
                                <option key={opt.value} value={opt.value}>
                                  {opt.label}
                                </option>
                              ))}
                            </select>
                          </td>
                          <td>
                            {col.role === "ingredient" ? (
                              <select
                                className="select select-sm"
                                aria-label={`Каноническое сырьё для ${col.column_name}`}
                                value={col.canonical_ingredient_id ?? ""}
                                onChange={(e) =>
                                  handleCanonicalIngredientChange(
                                    col.column_name,
                                    e.target.value,
                                  )
                                }
                              >
                                <option value="">— Создать / автоопределение —</option>
                                {ingredients.map((ing) => (
                                  <option key={ing.id} value={ing.id}>
                                    {ing.canonical_code} · {ing.canonical_name}
                                  </option>
                                ))}
                              </select>
                            ) : (
                              <span style={{ color: "var(--ink-muted)", fontSize: 12 }}>
                                —
                              </span>
                            )}
                          </td>
                          <td>
                            {col.role === "ingredient" ? (
                              <MatchMethodBadge
                                method={col.match_method}
                                confidence={col.confidence}
                              />
                            ) : (
                              <span style={{ color: "var(--ink-muted)", fontSize: 12 }}>
                                —
                              </span>
                            )}
                          </td>
                          <td style={{ width: 110 }}>
                            {col.role === "process_param" ||
                            col.role === "target_property" ? (
                              <input
                                type="text"
                                className="input input-sm"
                                placeholder="ед."
                                value={col.unit ?? ""}
                                onChange={(e) =>
                                  handleUnitChange(col.column_name, e.target.value)
                                }
                              />
                            ) : (
                              <span style={{ color: "var(--ink-muted)", fontSize: 12 }}>
                                —
                              </span>
                            )}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>

              {preview.preview_rows.length > 0 && (
                <details style={{ marginBottom: 14 }}>
                  <summary
                    style={{
                      cursor: "pointer",
                      fontSize: 13,
                      fontWeight: 500,
                      color: "var(--ink-secondary)",
                      marginBottom: 8,
                    }}
                  >
                    Предпросмотр исходных строк таблицы ({Math.min(5, preview.preview_rows.length)} из{" "}
                    {preview.preview_rows.length})
                  </summary>
                  <div
                    className="table-wrap"
                    style={{
                      border: "1px solid var(--border-default)",
                      borderRadius: "var(--radius-sm)",
                    }}
                  >
                    <table className="data-table">
                      <thead>
                        <tr>
                          {preview.columns.map((c) => (
                            <th key={c}>{c}</th>
                          ))}
                        </tr>
                      </thead>
                      <tbody>
                        {preview.preview_rows.slice(0, 5).map((row, idx) => (
                          <tr key={idx}>
                            {preview.columns.map((c) => (
                              <td key={c} className="mono" style={{ fontSize: 12 }}>
                                {row[c] === null || row[c] === undefined
                                  ? "—"
                                  : String(row[c])}
                              </td>
                            ))}
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </details>
              )}

              <div className="split-row">
                <span style={{ fontSize: 12.5, color: "var(--ink-muted)" }}>
                  Строки вне баланса масс не отбрасываются молча — они помечаются флагом для проверки технологом.
                </span>
                <button
                  type="button"
                  className="btn btn-primary"
                  disabled={committing || refreshingPreview}
                  aria-busy={committing || refreshingPreview}
                  onClick={() => void handleCommitUpload()}
                >
                  {refreshingPreview
                    ? "Обновление предпросмотра..."
                    : committing
                      ? "Отправка в cpu_etl..."
                      : "Подтвердить маппинг и запустить ETL"}
                </button>
              </div>
            </div>
          )}
        </div>
      </section>

      {/* Batches Diagnostics Table */}
      <section className="panel">
        <div className="panel-header">
          <div>
            <h2 className="panel-title">Журнал замесов и ETL-диагностика</h2>
            <p className="panel-subtitle">
              Проверка баланса масс (Σ = 100%), детектор выбросов, цензурированные замеры и управление обучающей выборкой
            </p>
          </div>
          <div className="inline-actions">
            <button
              type="button"
              className={`btn btn-sm ${batchFilter === "all" ? "btn-primary" : ""}`}
              onClick={() => setBatchFilter("all")}
            >
              Все ({batches.length})
            </button>
            <button
              type="button"
              className={`btn btn-sm ${batchFilter === "mass_error" ? "btn-primary" : ""}`}
              onClick={() => setBatchFilter("mass_error")}
            >
              Баланс ({batches.filter((b) => b.mass_balance_error).length})
            </button>
            <button
              type="button"
              className={`btn btn-sm ${batchFilter === "outliers" ? "btn-primary" : ""}`}
              onClick={() => setBatchFilter("outliers")}
            >
              Выбросы ({batches.filter((b) => b.outlier_suspect).length})
            </button>
            <button
              type="button"
              className={`btn btn-sm ${batchFilter === "failed_spec" ? "btn-primary" : ""}`}
              onClick={() => setBatchFilter("failed_spec")}
            >
              Брак ГОСТ/ТУ ({batches.filter((b) => b.passed_spec === false).length})
            </button>
            <button
              type="button"
              className={`btn btn-sm ${batchFilter === "excluded" ? "btn-primary" : ""}`}
              onClick={() => setBatchFilter("excluded")}
            >
              Исключённые ({batches.filter((b) => b.excluded_from_training).length})
            </button>
          </div>
        </div>

        <div className="table-wrap">
          {loadingData ? (
            <div className="empty-state">Загрузка исторических замесов...</div>
          ) : filteredBatches.length === 0 ? (
            <div className="empty-state">
              {batches.length === 0
                ? "Замесов пока нет. Загрузите файл Excel/CSV/PDF выше."
                : "Нет замесов, соответствующих выбранному фильтру."}
            </div>
          ) : (
            <table className="data-table">
              <thead>
                <tr>
                  <th>Замес / дата</th>
                  <th>Баланс масс</th>
                  <th>ГОСТ / ТУ</th>
                  <th className="num">Себестоимость, ₽/т</th>
                  <th>Диагностика ETL</th>
                  <th>Обучение модели</th>
                  <th>Разбор</th>
                </tr>
              </thead>
              <tbody>
                {filteredBatches.map((batch) => {
                  const isBusy = updatingBatchIds[batch.id] === true;
                  const isExpanded = expandedBatchIds[batch.id] === true;
                  const censoredProps = batch.properties.filter(
                    (p) => p.censored_flag !== null,
                  );
                  const missingPropsCount =
                    batch.properties.filter((p) => p.is_missing).length +
                    batch.process_params.filter((p) => p.is_missing).length;
                  const outOfBoundsCount = batch.ingredients.filter(
                    (i) => i.out_of_bounds_flag,
                  ).length;

                  const rowClass = batch.excluded_from_training
                    ? "row-muted"
                    : batch.mass_balance_error
                      ? "row-error"
                      : batch.outlier_suspect
                        ? "row-warning"
                        : "";

                  return (
                    <BatchRowGroup
                      key={batch.id}
                      batch={batch}
                      rowClass={rowClass}
                      isBusy={isBusy}
                      isExpanded={isExpanded}
                      censoredCount={censoredProps.length}
                      missingPropsCount={missingPropsCount}
                      outOfBoundsCount={outOfBoundsCount}
                      onNormalize={() => void handleNormalizeBatch(batch)}
                      onToggleExclude={() => void handleToggleExclude(batch)}
                      onToggleExpand={() => toggleExpandBatch(batch.id)}
                    />
                  );
                })}
              </tbody>
            </table>
          )}
        </div>
      </section>

      {/* Synonym Audit & Missing Values Drawer */}
      {auditDrawerOpen && (
        <div
          className="drawer-backdrop"
          role="dialog"
          aria-modal="true"
          aria-label="Аудит синонимов и пропусков"
          onClick={() => setAuditDrawerOpen(false)}
        >
          <div className="drawer-panel" onClick={(e) => e.stopPropagation()}>
            <div className="drawer-header">
              <div>
                <h2 className="panel-title">Аудит синонимов и пропусков</h2>
                <p className="panel-subtitle">
                  Прослеживаемость сырых названий сырья и доли пропусков по колонкам
                </p>
              </div>
              <button
                type="button"
                className="btn btn-sm"
                onClick={() => setAuditDrawerOpen(false)}
              >
                Закрыть
              </button>
            </div>

            <div className="drawer-body">
              <div>
                <h3 className="panel-title" style={{ marginBottom: 8 }}>
                  Лог нормализации синонимов ({etlSummary?.synonym_audit.length ?? 0})
                </h3>
                {!etlSummary || etlSummary.synonym_audit.length === 0 ? (
                  <div className="empty-state" style={{ padding: "14px 10px" }}>
                    Записей аудита синонимов пока нет.
                  </div>
                ) : (
                  <div
                    className="table-wrap"
                    style={{
                      border: "1px solid var(--border-default)",
                      borderRadius: "var(--radius-sm)",
                    }}
                  >
                    <table className="data-table">
                      <thead>
                        <tr>
                          <th>Сырое имя</th>
                          <th>Канон</th>
                          <th>Метод</th>
                        </tr>
                      </thead>
                      <tbody>
                        {etlSummary.synonym_audit.map((entry) => (
                          <tr key={entry.id}>
                            <td className="mono" style={{ fontSize: 12 }}>
                              {entry.raw_name}
                            </td>
                            <td>
                              <div className="mono" style={{ fontSize: 12, fontWeight: 600 }}>
                                {entry.canonical_code}
                              </div>
                              <div style={{ fontSize: 11.5, color: "var(--ink-muted)" }}>
                                {entry.canonical_name}
                              </div>
                            </td>
                            <td>
                              <MatchMethodBadge
                                method={entry.match_method}
                                confidence={entry.confidence}
                              />
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
              </div>

              <div>
                <h3 className="panel-title" style={{ marginBottom: 8 }}>
                  Доля пропусков по колонкам ({missingColumnsEntries.length})
                </h3>
                {missingColumnsEntries.length === 0 ? (
                  <div className="empty-state" style={{ padding: "14px 10px" }}>
                    Пропусков не зафиксировано.
                  </div>
                ) : (
                  <div
                    className="table-wrap"
                    style={{
                      border: "1px solid var(--border-default)",
                      borderRadius: "var(--radius-sm)",
                    }}
                  >
                    <table className="data-table">
                      <thead>
                        <tr>
                          <th>Колонка / свойство</th>
                          <th className="num">Доля пропусков</th>
                        </tr>
                      </thead>
                      <tbody>
                        {missingColumnsEntries.map(([col, ratio]) => (
                          <tr key={col}>
                            <td>{col}</td>
                            <td className="num mono">
                              <span
                                className={`chip chip-mono ${
                                  ratio >= 0.3
                                    ? "chip-err"
                                    : ratio > 0
                                      ? "chip-warn"
                                      : "chip-pass"
                                }`}
                              >
                                {(ratio * 100).toFixed(1)}%
                              </span>
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
              </div>
            </div>
          </div>
        </div>
      )}
    </>
  );
}

interface BatchRowGroupProps {
  batch: BatchOut;
  rowClass: string;
  isBusy: boolean;
  isExpanded: boolean;
  censoredCount: number;
  missingPropsCount: number;
  outOfBoundsCount: number;
  onNormalize: () => void;
  onToggleExclude: () => void;
  onToggleExpand: () => void;
}

function BatchRowGroup({
  batch,
  rowClass,
  isBusy,
  isExpanded,
  censoredCount,
  missingPropsCount,
  outOfBoundsCount,
  onNormalize,
  onToggleExclude,
  onToggleExpand,
}: BatchRowGroupProps) {
  return (
    <>
      <tr className={rowClass}>
        <td>
          <div className="mono" style={{ fontWeight: 600 }}>
            {batch.batch_code}
          </div>
          <div className="mono" style={{ fontSize: 11.5, color: "var(--ink-muted)" }}>
            {batch.experiment_date ?? "без даты"}
          </div>
        </td>
        <td>
          <div className="inline-actions">
            <MassBalanceBadge
              sumPct={batch.mass_sum_pct}
              hasError={batch.mass_balance_error}
              normalized={batch.mass_normalized}
            />
            {batch.mass_balance_error && (
              <button
                type="button"
                className="btn btn-sm btn-primary"
                disabled={isBusy}
                onClick={onNormalize}
              >
                Нормализовать до 100%
              </button>
            )}
          </div>
        </td>
        <td>
          <SpecStatusBadge passedSpec={batch.passed_spec} />
        </td>
        <td className="num mono">
          {batch.cost_per_ton_rub !== null
            ? `${formatNumber(batch.cost_per_ton_rub, 0)} ₽`
            : "—"}
        </td>
        <td>
          <div className="chip-group">
            {batch.outlier_suspect && (
              <OutlierBadge count={Math.max(1, batch.outlier_details.length)} />
            )}
            {censoredCount > 0 && (
              <span className="chip chip-warn chip-mono">
                Ценз.: {censoredCount}
              </span>
            )}
            {missingPropsCount > 0 && (
              <span className="chip chip-mono">Пропуски: {missingPropsCount}</span>
            )}
            {outOfBoundsCount > 0 && (
              <span className="chip chip-err chip-mono">
                Вне min/max: {outOfBoundsCount}
              </span>
            )}
            {!batch.outlier_suspect &&
              censoredCount === 0 &&
              missingPropsCount === 0 &&
              outOfBoundsCount === 0 && (
                <span className="chip chip-pass">Чисто</span>
              )}
          </div>
        </td>
        <td>
          <label className="checkbox-row">
            <input
              type="checkbox"
              checked={batch.excluded_from_training}
              disabled={isBusy}
              onChange={onToggleExclude}
            />
            <span style={{ fontSize: 12.5 }}>Исключить из обучения</span>
          </label>
        </td>
        <td>
          <button
            type="button"
            className="btn btn-sm"
            aria-expanded={isExpanded}
            onClick={onToggleExpand}
          >
            {isExpanded ? "Скрыть" : "Состав и замеры"}
          </button>
        </td>
      </tr>

      {isExpanded && (
        <tr>
          <td colSpan={7} style={{ padding: 0 }}>
            <div className="details-grid">
              <div>
                <div style={{ fontWeight: 600, fontSize: 12.5, marginBottom: 6 }}>
                  Компоненты рецептуры ({batch.ingredients.length})
                </div>
                {batch.ingredients.length === 0 ? (
                  <div style={{ fontSize: 12, color: "var(--ink-muted)" }}>Нет данных</div>
                ) : (
                  <table className="data-table" style={{ background: "#ffffff" }}>
                    <thead>
                      <tr>
                        <th>Код / сырьё</th>
                        <th className="num">Исх. %</th>
                        <th className="num">Эфф. %</th>
                      </tr>
                    </thead>
                    <tbody>
                      {batch.ingredients.map((ing) => (
                        <tr key={ing.ingredient_id}>
                          <td>
                            <span className="mono" style={{ fontWeight: 600 }}>
                              {ing.canonical_code}
                            </span>{" "}
                            <span style={{ fontSize: 12, color: "var(--ink-muted)" }}>
                              {ing.canonical_name}
                            </span>
                            {ing.out_of_bounds_flag && (
                              <span
                                className="chip chip-err"
                                style={{ marginLeft: 6 }}
                              >
                                Вне границ
                              </span>
                            )}
                          </td>
                          <td className="num mono">{formatNumber(ing.raw_share_pct, 2)}</td>
                          <td className="num mono">
                            {formatNumber(ing.effective_share_pct, 2)}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                )}
              </div>

              <div>
                <div style={{ fontWeight: 600, fontSize: 12.5, marginBottom: 6 }}>
                  Целевые свойства ({batch.properties.length})
                </div>
                {batch.properties.length === 0 ? (
                  <div style={{ fontSize: 12, color: "var(--ink-muted)" }}>Нет данных</div>
                ) : (
                  <table className="data-table" style={{ background: "#ffffff" }}>
                    <thead>
                      <tr>
                        <th>Свойство</th>
                        <th className="num">Значение</th>
                        <th>Флаги</th>
                      </tr>
                    </thead>
                    <tbody>
                      {batch.properties.map((prop) => (
                        <tr key={prop.property_name}>
                          <td>{prop.property_name}</td>
                          <td className="num mono">
                            {prop.is_missing
                              ? "н/д"
                              : `${formatNumber(prop.value, 3)}${
                                  prop.raw_value && prop.censored_flag
                                    ? ` (${prop.raw_value})`
                                    : ""
                                }`}
                          </td>
                          <td>
                            <div className="chip-group">
                              {prop.is_missing && <span className="chip">NULL</span>}
                              {prop.censored_flag !== null && (
                                <CensoredBadge
                                  flag={prop.censored_flag}
                                  limit={prop.censored_limit}
                                />
                              )}
                              {prop.outlier_suspect && (
                                <span className="chip chip-err chip-mono">
                                  Z={formatNumber(prop.modified_z_score, 2)}
                                </span>
                              )}
                            </div>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                )}
              </div>

              <div>
                <div style={{ fontWeight: 600, fontSize: 12.5, marginBottom: 6 }}>
                  Параметры процесса и примечания
                </div>
                {batch.process_params.length > 0 && (
                  <div className="chip-group" style={{ marginBottom: 8 }}>
                    {batch.process_params.map((p) => (
                      <span key={p.name} className="chip chip-mono">
                        {p.name}: {p.is_missing ? "н/д" : p.value ?? p.raw_value ?? "—"}
                        {p.unit ? ` ${p.unit}` : ""}
                      </span>
                    ))}
                  </div>
                )}

                {batch.outlier_details.length > 0 && (
                  <div className="alert alert-warn" style={{ marginBottom: 8, fontSize: 12 }}>
                    <div>
                      <strong>Детали выбросов:</strong>
                      {batch.outlier_details.map((od, i) => (
                        <div key={`${od.property_name}-${i}`} className="mono">
                          {od.property_name} = {od.value} (Z={od.modified_z_score.toFixed(2)}):{" "}
                          {od.reason}
                        </div>
                      ))}
                    </div>
                  </div>
                )}

                {batch.technologist_note && (
                  <div style={{ fontSize: 12.5, color: "var(--ink-secondary)" }}>
                    <strong>Заметка технолога:</strong> {batch.technologist_note}
                  </div>
                )}
              </div>
            </div>
          </td>
        </tr>
      )}
    </>
  );
}
