import { useCallback, useDeferredValue, useEffect, useMemo, useState } from "react";
import { ApiError, apiClient } from "../api/client";
import type {
  BatchOut,
  ProjectOut,
} from "../api/types";
import { DoeGeneratorModal } from "../components/DoeGeneratorModal";
import { EtlImportDrawer } from "../components/EtlImportDrawer";
import {
  useArrowListNavigation,
  useBodyScrollLock,
  useEscapeKey,
} from "../components/useEscapeKey";
import { useProjectCache } from "../state/projectCache";

interface BatchLogPageProps {
  project: ProjectOut;
  onJobsUpdated: () => Promise<void>;
}

type BatchFilter = "all" | "balance_err" | "outliers" | "excluded";

function formatNumber(value: number | null, digits = 2): string {
  if (value === null || !Number.isFinite(value)) {
    return "—";
  }
  return value.toLocaleString("ru-RU", {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  });
}

function formatDate(iso: string | null): string {
  if (!iso) {
    return "—";
  }
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) {
    return iso;
  }
  return d.toLocaleDateString("ru-RU", {
    day: "2-digit",
    month: "2-digit",
    year: "2-digit",
  });
}

export function BatchLogPage({ project, onJobsUpdated }: BatchLogPageProps) {
  const cache = useProjectCache();
  const entry = cache.getEntry(project.id);
  const batches = entry.batches ?? [];
  const summary = entry.etlSummary;
  const ingredients = entry.ingredients ?? [];
  const isInitialCached = cache.hasScopes(project.id, ["batches"]);

  const [loading, setLoading] = useState<boolean>(!isInitialCached);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);

  const [filter, setFilter] = useState<BatchFilter>("all");
  const [searchQuery, setSearchQuery] = useState<string>("");
  const deferredSearchQuery = useDeferredValue(searchQuery);
  const [importOpen, setImportOpen] = useState<boolean>(false);
  const [doeOpen, setDoeOpen] = useState<boolean>(false);
  const [selectedBatchId, setSelectedBatchId] = useState<string | null>(null);
  const [busyBatchId, setBusyBatchId] = useState<string | null>(null);

  const loadData = useCallback(
    async (force = false): Promise<void> => {
      if (force || !cache.hasScopes(project.id, ["batches"])) {
        setLoading(true);
      }
      setErrorMessage(null);
      try {
        await cache.ensureScopes(project.id, ["batches", "materials"], force);
      } catch (err: unknown) {
        setErrorMessage(
          err instanceof ApiError
            ? err.detail
            : "Не удалось загрузить журнал замесов.",
        );
      } finally {
        setLoading(false);
      }
    },
    [cache, project.id],
  );

  const handleImported = useCallback(async (): Promise<void> => {
    cache.invalidateScopes(project.id, ["retrotest", "optimization"]);
    await loadData(true);
  }, [cache, project.id, loadData]);

  useEffect(() => {
    setSelectedBatchId(null);
    setDoeOpen(false);
    setFilter("all");
    void loadData(false);
  }, [loadData]);

  const propertyColumns = useMemo(() => {
    const names = new Set<string>();
    for (const batch of batches) {
      for (const prop of batch.properties) {
        names.add(prop.property_name);
      }
    }
    return Array.from(names).slice(0, 4);
  }, [batches]);

  const filteredBatches = useMemo(() => {
    const q = deferredSearchQuery.trim().toLowerCase();
    return batches.filter((b) => {
      if (filter === "balance_err" && !b.mass_balance_error) {
        return false;
      }
      if (filter === "outliers" && !b.outlier_suspect) {
        return false;
      }
      if (filter === "excluded" && !b.excluded_from_training) {
        return false;
      }
      if (q.length > 0 && !b.batch_code.toLowerCase().includes(q)) {
        return false;
      }
      return true;
    });
  }, [batches, filter, deferredSearchQuery]);

  const selectedBatch = useMemo(
    () => batches.find((b) => b.id === selectedBatchId) ?? null,
    [batches, selectedBatchId],
  );

  const closeBatchDrawer = useCallback((): void => {
    setSelectedBatchId(null);
  }, []);

  useEscapeKey(selectedBatch !== null && !importOpen && !doeOpen, closeBatchDrawer);
  useBodyScrollLock(selectedBatch !== null);

  const getBatchKey = useCallback((item: BatchOut): string => item.id, []);
  const handleArrowSelect = useCallback((item: BatchOut): void => {
    setSelectedBatchId(item.id);
  }, []);

  useArrowListNavigation(
    filteredBatches,
    selectedBatchId,
    getBatchKey,
    handleArrowSelect,
    selectedBatch !== null && !importOpen && !doeOpen,
  );

  async function handleToggleExclude(batch: BatchOut): Promise<void> {
    setBusyBatchId(batch.id);
    setErrorMessage(null);
    try {
      const updated = await apiClient.updateBatch(project.id, batch.id, {
        excluded_from_training: !batch.excluded_from_training,
      });
      const nextSum = await apiClient.getEtlSummary(project.id);
      cache.updateEntry(project.id, (prev) => ({
        ...prev,
        batches: (prev.batches ?? []).map((b) => (b.id === updated.id ? updated : b)),
        etlSummary: nextSum,
      }));
      cache.invalidateScopes(project.id, ["retrotest", "optimization"]);
    } catch (err: unknown) {
      setErrorMessage(
        err instanceof ApiError
          ? err.detail
          : "Не удалось изменить статус замеса.",
      );
    } finally {
      setBusyBatchId(null);
    }
  }

  async function handleNormalizeMass(batch: BatchOut): Promise<void> {
    setBusyBatchId(batch.id);
    setErrorMessage(null);
    try {
      const updated = await apiClient.updateBatch(project.id, batch.id, {
        normalize_mass_balance: true,
      });
      const nextSum = await apiClient.getEtlSummary(project.id);
      cache.updateEntry(project.id, (prev) => ({
        ...prev,
        batches: (prev.batches ?? []).map((b) => (b.id === updated.id ? updated : b)),
        etlSummary: nextSum,
      }));
      cache.invalidateScopes(project.id, ["retrotest", "optimization"]);
    } catch (err: unknown) {
      setErrorMessage(
        err instanceof ApiError
          ? err.detail
          : "Не удалось нормализовать доли к 100%.",
      );
    } finally {
      setBusyBatchId(null);
    }
  }

  const totalCount = batches.length;
  const activeCount = batches.filter((b) => !b.excluded_from_training).length;
  const balanceErrCount = summary?.mass_balance_error_count ?? 0;
  const outlierCount = summary?.outlier_suspect_count ?? 0;
  const excludedCount = summary?.excluded_from_training_count ?? 0;

  const missingEntries = useMemo(() => {
    if (!summary) {
      return [];
    }
    return Object.entries(summary.missing_ratio_by_column).filter(
      ([, ratio]) => ratio > 0,
    );
  }, [summary]);

  return (
    <div className="stack">
      <div className="page-bar">
        <div className="page-bar-title">
          <h1>Журнал замесов</h1>
          <span className="count-muted">
            {totalCount > 0 ? `в обучении ${activeCount} из ${totalCount}` : "0"}
          </span>
        </div>

        <div className="inline-row">
          <button
            type="button"
            className="btn-secondary btn-sm"
            onClick={() => setDoeOpen(true)}
          >
            План эксперимента (DoE)
          </button>
          <button
            type="button"
            className="btn-primary btn-sm"
            onClick={() => setImportOpen(true)}
          >
            Импорт Excel/CSV
          </button>
        </div>
      </div>

      {errorMessage !== null && (
        <div className="banner banner-err" role="alert">
          <span>{errorMessage}</span>
        </div>
      )}

      {totalCount > 0 && (
        <div className="toolbar">
          <div className="segmented" role="tablist" aria-label="Фильтр замесов">
            <button
              type="button"
              className={`segmented-btn ${filter === "all" ? "is-active" : ""}`}
              onClick={() => setFilter("all")}
            >
              Все ({totalCount})
            </button>
            <button
              type="button"
              className={`segmented-btn ${filter === "balance_err" ? "is-active" : ""}`}
              onClick={() => setFilter("balance_err")}
            >
              Ошибки баланса ({balanceErrCount})
            </button>
            <button
              type="button"
              className={`segmented-btn ${filter === "outliers" ? "is-active" : ""}`}
              onClick={() => setFilter("outliers")}
            >
              Выбросы ({outlierCount})
            </button>
            <button
              type="button"
              className={`segmented-btn ${filter === "excluded" ? "is-active" : ""}`}
              onClick={() => setFilter("excluded")}
            >
              Исключённые ({excludedCount})
            </button>
          </div>

          <input
            type="search"
            className="input input-sm"
            style={{ width: 200 }}
            placeholder="Код замеса…"
            aria-label="Поиск по коду замеса"
            value={searchQuery}
            onChange={(e) => setSearchQuery(e.target.value)}
          />
        </div>
      )}

      <section className="surface" aria-label="Таблица замесов">
        {loading ? (
          <div className="empty-block">
            <p>Загрузка журнала…</p>
          </div>
        ) : totalCount === 0 ? (
          <div className="empty-block">
            <p>
              В проекте пока нет замесов. Загрузите лабораторный журнал Excel или CSV,
              либо сформируйте стартовый план эксперимента (DoE) для первых варок.
            </p>
            <div className="inline-row">
              <button
                type="button"
                className="btn-primary btn-sm"
                onClick={() => setImportOpen(true)}
              >
                Импорт Excel/CSV
              </button>
              <button
                type="button"
                className="btn-secondary btn-sm"
                onClick={() => setDoeOpen(true)}
              >
                План эксперимента (DoE)
              </button>
            </div>
          </div>
        ) : filteredBatches.length === 0 ? (
          <div className="empty-block">
            <p>По выбранному фильтру замесы не найдены.</p>
          </div>
        ) : (
          <div className="table-scroll">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Замес</th>
                  <th>Дата</th>
                  <th className="num">Сумма, %</th>
                  <th className="num">Себест., ₽/т</th>
                  {propertyColumns.map((prop) => (
                    <th key={prop} className="num">
                      {prop}
                    </th>
                  ))}
                  <th>Диагностика</th>
                  <th className="num">Действия</th>
                </tr>
              </thead>
              <tbody>
                {filteredBatches.map((batch) => {
                  const isBusy = busyBatchId === batch.id;
                  const isSelected = batch.id === selectedBatchId;
                  return (
                    <tr
                      key={batch.id}
                      className={`is-clickable ${isSelected ? "is-selected" : ""} ${
                        batch.excluded_from_training ? "is-muted" : ""
                      }`}
                      onClick={() => setSelectedBatchId(batch.id)}
                    >
                      <td className="mono cell-primary nowrap">{batch.batch_code}</td>
                      <td className="muted mono">{formatDate(batch.experiment_date)}</td>
                      <td
                        className={`num mono ${
                          batch.mass_balance_error ? "delta-neg" : ""
                        }`}
                      >
                        {formatNumber(batch.mass_sum_pct, 2)}
                      </td>
                      <td className="num mono">
                        {batch.cost_per_ton_rub !== null
                          ? Math.round(batch.cost_per_ton_rub).toLocaleString("ru-RU")
                          : "—"}
                      </td>
                      {propertyColumns.map((col) => {
                        const prop = batch.properties.find(
                          (p) => p.property_name === col,
                        );
                        if (!prop || prop.is_missing) {
                          return (
                            <td key={col} className="num muted">
                              —
                            </td>
                          );
                        }
                        const prefix =
                          prop.censored_flag === "lt"
                            ? "<"
                            : prop.censored_flag === "gt"
                              ? ">"
                              : "";
                        return (
                          <td
                            key={col}
                            className={`num mono ${
                              prop.outlier_suspect ? "delta-neg" : ""
                            }`}
                          >
                            {prefix}
                            {formatNumber(
                              prop.censored_limit ?? prop.value,
                              2,
                            )}
                          </td>
                        );
                      })}
                      <td>
                        <div className="inline-row" style={{ gap: 6 }}>
                          {batch.mass_balance_error && (
                            <span className="inline-badge is-err">Баланс ≠ 100%</span>
                          )}
                          {batch.outlier_suspect && (
                            <span className="inline-badge is-warn">Выброс</span>
                          )}
                          {batch.mass_normalized && (
                            <span className="inline-badge">Норм.</span>
                          )}
                          {batch.excluded_from_training ? (
                            <span className="status-tag is-neutral">Исключён</span>
                          ) : !batch.mass_balance_error && !batch.outlier_suspect ? (
                            <span className="status-tag is-ok">
                              <span className="status-dot" aria-hidden="true" />
                              В обучении
                            </span>
                          ) : null}
                        </div>
                      </td>
                      <td className="num" onClick={(e) => e.stopPropagation()}>
                        <div className="row-actions">
                          {batch.mass_balance_error && (
                            <button
                              type="button"
                              className="btn-secondary btn-xs"
                              disabled={isBusy}
                              onClick={() => void handleNormalizeMass(batch)}
                            >
                              Норм. 100%
                            </button>
                          )}
                          <button
                            type="button"
                            className="btn-ghost btn-xs"
                            disabled={isBusy}
                            onClick={() => void handleToggleExclude(batch)}
                          >
                            {batch.excluded_from_training ? "Вернуть" : "Исключить"}
                          </button>
                        </div>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </section>

      {summary !== null &&
        (summary.synonym_audit.length > 0 || missingEntries.length > 0) && (
          <details className="surface">
            <summary className="disclosure-summary">
              <span>
                Аудит загрузки: синонимов {summary.synonym_audit.length}, колонок с пропусками{" "}
                {missingEntries.length}
              </span>
              <span className="muted">Развернуть</span>
            </summary>
            <div className="surface-body stack">
              {summary.synonym_audit.length > 0 && (
                <div className="table-scroll">
                  <table className="data-table">
                    <thead>
                      <tr>
                        <th>Название в файле</th>
                        <th>Каноническое сырьё</th>
                        <th>Метод</th>
                        <th className="num">Уверенность</th>
                      </tr>
                    </thead>
                    <tbody>
                      {summary.synonym_audit.map((item) => (
                        <tr key={item.id}>
                          <td>{item.raw_name}</td>
                          <td className="mono">
                            {item.canonical_code} · {item.canonical_name}
                          </td>
                          <td className="secondary">{item.match_method}</td>
                          <td className="num mono">
                            {(item.confidence * 100).toFixed(0)}%
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}

              {missingEntries.length > 0 && (
                <div className="inline-row" style={{ gap: 8 }}>
                  {missingEntries.map(([col, ratio]) => (
                    <span key={col} className="inline-badge">
                      {col}: {(ratio * 100).toFixed(0)}% пропусков
                    </span>
                  ))}
                </div>
              )}
            </div>
          </details>
        )}

      {/* Slide-over: Карточка замеса */}
      {selectedBatch !== null && (
        <div
          className="overlay-backdrop"
          role="presentation"
          onClick={closeBatchDrawer}
        >
          <aside
            className="slide-over"
            role="dialog"
            aria-modal="true"
            aria-label={`Замес ${selectedBatch.batch_code}`}
            onClick={(e) => e.stopPropagation()}
          >
            <div className="slide-over-header">
              <div>
                <h2 className="mono">{selectedBatch.batch_code}</h2>
                <div className="cell-sub">
                  Дата: {formatDate(selectedBatch.experiment_date)} · Сумма:{" "}
                  {formatNumber(selectedBatch.mass_sum_pct, 2)}%
                </div>
              </div>
              <button
                type="button"
                className="icon-close-btn"
                aria-label="Закрыть карточку замеса"
                onClick={closeBatchDrawer}
              >
                ×
              </button>
            </div>

            <div className="slide-over-body">
              {selectedBatch.outlier_details.length > 0 && (
                <div className="banner banner-warn">
                  <span>
                    Выброс:{" "}
                    {selectedBatch.outlier_details
                      .map(
                        (d) =>
                          `${d.property_name} = ${formatNumber(d.value, 2)} (Z = ${d.modified_z_score.toFixed(1)})`,
                      )
                      .join("; ")}
                  </span>
                </div>
              )}

              <div className="inspector-section">
                <div className="inspector-section-title">
                  <span>Рецептурный состав</span>
                  {selectedBatch.cost_per_ton_rub !== null && (
                    <span className="mono secondary">
                      {Math.round(selectedBatch.cost_per_ton_rub).toLocaleString("ru-RU")} ₽/т
                    </span>
                  )}
                </div>
                <div className="surface">
                  <table className="data-table">
                    <thead>
                      <tr>
                        <th>Компонент</th>
                        <th className="num">Исходно, %</th>
                        <th className="num">В расчёте, %</th>
                      </tr>
                    </thead>
                    <tbody>
                      {selectedBatch.ingredients.map((ing) => (
                        <tr key={ing.ingredient_id}>
                          <td>
                            <div className="cell-primary">{ing.canonical_name}</div>
                            <div className="cell-sub mono">{ing.canonical_code}</div>
                          </td>
                          <td className="num mono">
                            {formatNumber(ing.raw_share_pct, 2)}
                          </td>
                          <td className="num mono">
                            {formatNumber(ing.effective_share_pct, 2)}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>

              {selectedBatch.process_params.length > 0 && (
                <div className="inspector-section">
                  <div className="inspector-section-title">Технологические режимы</div>
                  <div className="surface">
                    <table className="data-table">
                      <tbody>
                        {selectedBatch.process_params.map((p) => (
                          <tr key={p.name}>
                            <td>
                              {p.name}
                              {p.unit ? `, ${p.unit}` : ""}
                            </td>
                            <td className="num mono">
                              {p.is_missing ? "—" : formatNumber(p.value, 2)}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}

              <div className="inspector-section">
                <div className="inspector-section-title">Испытания</div>
                <div className="surface">
                  <table className="data-table">
                    <tbody>
                      {selectedBatch.properties.map((p) => (
                        <tr key={p.property_name}>
                          <td>{p.property_name}</td>
                          <td
                            className={`num mono ${
                              p.outlier_suspect ? "delta-neg" : ""
                            }`}
                          >
                            {p.is_missing
                              ? "—"
                              : `${p.censored_flag === "lt" ? "<" : p.censored_flag === "gt" ? ">" : ""}${formatNumber(p.censored_limit ?? p.value, 3)}`}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>

              {selectedBatch.technologist_note && (
                <div className="inspector-section">
                  <div className="inspector-section-title">Примечание</div>
                  <p className="secondary">{selectedBatch.technologist_note}</p>
                </div>
              )}
            </div>

            <div className="slide-over-footer">
              {selectedBatch.mass_balance_error && (
                <button
                  type="button"
                  className="btn-secondary btn-sm"
                  disabled={busyBatchId === selectedBatch.id}
                  onClick={() => void handleNormalizeMass(selectedBatch)}
                >
                  Нормализовать к 100%
                </button>
              )}
              <button
                type="button"
                className="btn-primary btn-sm"
                disabled={busyBatchId === selectedBatch.id}
                onClick={() => void handleToggleExclude(selectedBatch)}
              >
                {selectedBatch.excluded_from_training
                  ? "Вернуть в обучение"
                  : "Исключить из обучения"}
              </button>
            </div>
          </aside>
        </div>
      )}

      <EtlImportDrawer
        open={importOpen}
        project={project}
        ingredients={ingredients}
        existingTargets={entry.targets ?? []}
        onClose={() => setImportOpen(false)}
        onImported={handleImported}
        onJobsUpdated={onJobsUpdated}
      />

      <DoeGeneratorModal
        open={doeOpen}
        project={project}
        ingredients={ingredients}
        onClose={() => setDoeOpen(false)}
      />
    </div>
  );
}
