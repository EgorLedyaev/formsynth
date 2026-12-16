import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { ApiError, apiClient } from "../api/client";
import type {
  ColumnMappingItem,
  ColumnRole,
  IngredientOut,
  ProjectOut,
  TargetSpecOut,
  UploadPreviewOut,
} from "../api/types";
import { useBodyScrollLock, useEscapeKey } from "./useEscapeKey";

interface EtlImportDrawerProps {
  open: boolean;
  project: ProjectOut;
  ingredients: IngredientOut[];
  existingTargets?: TargetSpecOut[];
  onClose: () => void;
  onImported: () => Promise<void>;
  onJobsUpdated: () => Promise<void>;
}

const ROLE_OPTIONS: readonly { value: ColumnRole; label: string }[] = [
  { value: "batch_code", label: "Код замеса" },
  { value: "experiment_date", label: "Дата опыта" },
  { value: "ingredient", label: "Компонент рецептуры" },
  { value: "process_param", label: "Техпараметр" },
  { value: "target_property", label: "Целевое свойство" },
  { value: "note", label: "Примечание" },
  { value: "ignore", label: "Пропустить" },
];

function slugifyCode(raw: string): string {
  const cleaned = raw
    .trim()
    .toUpperCase()
    .replace(/[^A-ZА-ЯЁ0-9]+/gi, "_")
    .replace(/^_+|_+$/g, "");
  return cleaned.length > 0 ? cleaned.slice(0, 32) : "ING_AUTO";
}

function waitMs(ms: number): Promise<void> {
  return new Promise((resolve) => {
    window.setTimeout(resolve, ms);
  });
}

function isNumericLikeCell(raw: string | number | null | undefined): boolean {
  if (raw === null || raw === undefined) {
    return false;
  }
  if (typeof raw === "number") {
    return Number.isFinite(raw);
  }
  const trimmed = raw
    .trim()
    .replace(/^[<>]=?\s*/, "")
    .replace(/\s+/g, "")
    .replace(",", ".")
    .replace(/%$/, "");
  if (trimmed.length === 0) {
    return false;
  }
  const num = Number(trimmed);
  return Number.isFinite(num);
}

function isMostlyTextColumn(
  colName: string,
  previewRows: readonly Record<string, string | number | null>[],
): boolean {
  let nonEmpty = 0;
  let numeric = 0;
  for (const row of previewRows) {
    const val = row[colName];
    if (val === null || val === undefined) {
      continue;
    }
    if (typeof val === "string" && val.trim().length === 0) {
      continue;
    }
    nonEmpty += 1;
    if (isNumericLikeCell(val)) {
      numeric += 1;
    }
  }
  if (nonEmpty === 0) {
    return true;
  }
  return numeric / nonEmpty < 0.3;
}

export function EtlImportDrawer({
  open,
  project,
  ingredients,
  existingTargets = [],
  onClose,
  onImported,
  onJobsUpdated,
}: EtlImportDrawerProps) {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [preview, setPreview] = useState<UploadPreviewOut | null>(null);
  const [selectedSheet, setSelectedSheet] = useState<string>("");
  const [headerRowIndex, setHeaderRowIndex] = useState<number>(0);
  const [mapping, setMapping] = useState<ColumnMappingItem[]>([]);
  const [importDetectedTargets, setImportDetectedTargets] = useState<boolean>(true);
  const [autoCreateMissingEntities, setAutoCreateMissingEntities] = useState<boolean>(true);
  const [autoNormalizeSharesTo100, setAutoNormalizeSharesTo100] = useState<boolean>(
    ingredients.length === 0,
  );
  const [uploading, setUploading] = useState<boolean>(false);
  const [refreshingPreview, setRefreshingPreview] = useState<boolean>(false);
  const [committing, setCommitting] = useState<boolean>(false);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [statusNote, setStatusNote] = useState<string | null>(null);

  const safeClose = useCallback((): void => {
    if (!uploading && !committing) {
      onClose();
    }
  }, [uploading, committing, onClose]);

  useEscapeKey(open, safeClose);
  useBodyScrollLock(open);

  useEffect(() => {
    if (!open) {
      setErrorMessage(null);
      setStatusNote(null);
    } else {
      setAutoCreateMissingEntities(true);
      setAutoNormalizeSharesTo100(ingredients.length === 0);
    }
  }, [open, ingredients.length]);

  const autoCreatePreview = useMemo(() => {
    const existingTargetNorms = new Set<string>(
      existingTargets.map((t) => t.property_name.trim().toLowerCase()),
    );
    if (preview && importDetectedTargets) {
      for (const dt of preview.detected_targets) {
        existingTargetNorms.add(dt.property_name.trim().toLowerCase());
      }
    }
    const existingIngNorms = new Set<string>();
    for (const ing of ingredients) {
      existingIngNorms.add(ing.canonical_code.trim().toLowerCase());
      existingIngNorms.add(ing.canonical_name.trim().toLowerCase());
      for (const syn of ing.synonyms) {
        existingIngNorms.add(syn.trim().toLowerCase());
      }
    }

    let newIngredients = 0;
    let newTargets = 0;
    for (const item of mapping) {
      const colLower = item.column_name.trim().toLowerCase();
      if (
        item.role === "ingredient" &&
        !item.canonical_ingredient_id &&
        !existingIngNorms.has(colLower)
      ) {
        newIngredients += 1;
      } else if (
        item.role === "target_property" &&
        !existingTargetNorms.has(colLower)
      ) {
        newTargets += 1;
      }
    }
    return { newIngredients, newTargets };
  }, [mapping, ingredients, existingTargets, preview, importDetectedTargets]);

  if (!open) {
    return null;
  }

  function applyPreview(data: UploadPreviewOut): void {
    setPreview(data);
    setSelectedSheet(data.selected_sheet ?? data.sheets[0] ?? "");
    setHeaderRowIndex(data.detected_header_row);
    setMapping(data.suggested_mapping);
    setImportDetectedTargets(data.detected_targets.length > 0);
  }

  function handleSkipTextAndUnrecognized(): void {
    if (!preview) {
      return;
    }
    setMapping((prev) =>
      prev.map((item) => {
        if (
          item.role === "batch_code" ||
          item.role === "experiment_date" ||
          item.role === "note" ||
          item.role === "ignore"
        ) {
          return item;
        }
        const isText = isMostlyTextColumn(item.column_name, preview.preview_rows);
        const isUnlinkedUnknown =
          item.role === "ingredient" &&
          !item.canonical_ingredient_id &&
          item.match_method === null &&
          isText;
        if (isText || isUnlinkedUnknown) {
          return {
            ...item,
            role: "ignore",
            canonical_ingredient_id: null,
            canonical_code: null,
            match_method: "manual",
          };
        }
        return item;
      }),
    );
  }

  async function handleFileSelected(file: File | null): Promise<void> {
    if (!file) {
      return;
    }
    setErrorMessage(null);
    setStatusNote(null);
    setUploading(true);
    try {
      const data = await apiClient.uploadFilePreview(project.id, file);
      applyPreview(data);
    } catch (err: unknown) {
      setErrorMessage(
        err instanceof ApiError
          ? err.detail
          : "Не удалось разобрать загруженный файл.",
      );
    } finally {
      setUploading(false);
    }
  }

  async function handleRefreshPreview(
    nextSheet: string,
    nextHeaderRow: number,
  ): Promise<void> {
    if (!preview) {
      return;
    }
    setErrorMessage(null);
    setRefreshingPreview(true);
    try {
      const data = await apiClient.previewUpload(
        project.id,
        preview.upload_id,
        nextSheet || null,
        nextHeaderRow,
      );
      applyPreview(data);
    } catch (err: unknown) {
      setErrorMessage(
        err instanceof ApiError
          ? err.detail
          : "Не удалось обновить предпросмотр листа.",
      );
    } finally {
      setRefreshingPreview(false);
    }
  }

  function handleRoleChange(colName: string, nextRole: ColumnRole): void {
    setMapping((prev) =>
      prev.map((item) => {
        if (item.column_name !== colName) {
          return item;
        }
        return {
          ...item,
          role: nextRole,
          canonical_ingredient_id:
            nextRole === "ingredient" ? item.canonical_ingredient_id : null,
          canonical_code: nextRole === "ingredient" ? item.canonical_code : null,
          match_method: "manual",
        };
      }),
    );
  }

  function handleIngredientLink(colName: string, ingredientId: string): void {
    const matched = ingredients.find((ing) => ing.id === ingredientId) ?? null;
    setMapping((prev) =>
      prev.map((item) => {
        if (item.column_name !== colName) {
          return item;
        }
        return {
          ...item,
          canonical_ingredient_id: matched ? matched.id : null,
          canonical_code: matched ? matched.canonical_code : null,
          match_method: "manual",
          confidence: matched ? 1.0 : null,
        };
      }),
    );
  }

  async function handleCommit(): Promise<void> {
    if (!preview) {
      return;
    }
    setErrorMessage(null);
    setStatusNote("Подготовка справочника и запуск импорта…");
    setCommitting(true);

    try {
      const accepted = await apiClient.commitUpload(project.id, preview.upload_id, {
        sheet_name: selectedSheet || null,
        header_row_index: headerRowIndex,
        column_mapping: mapping,
        import_detected_targets: importDetectedTargets,
        mass_balance_epsilon: project.mass_balance_epsilon,
        auto_create_missing_entities: autoCreateMissingEntities,
        auto_normalize_shares_to_100: autoNormalizeSharesTo100,
      });

      await onJobsUpdated();
      setStatusNote("Обработка замесов и проверка баланса масс…");

      for (let attempt = 0; attempt < 40; attempt += 1) {
        const job = await apiClient.getJob(accepted.job_id);
        if (job.status === "SUCCEEDED") {
          await onJobsUpdated();
          await onImported();
          setPreview(null);
          setStatusNote(null);
          onClose();
          return;
        }
        if (job.status === "FAILED") {
          throw new Error(job.error_message ?? "Импорт завершился с ошибкой.");
        }
        await waitMs(400);
      }

      await onImported();
      onClose();
    } catch (err: unknown) {
      setStatusNote(null);
      setErrorMessage(
        err instanceof ApiError
          ? err.detail
          : err instanceof Error
            ? err.message
            : "Не удалось загрузить журнал в проект.",
      );
    } finally {
      setCommitting(false);
    }
  }

  return (
    <div
      className="overlay-backdrop"
      role="presentation"
      onClick={safeClose}
    >
      <aside
        className="slide-over slide-over-lg"
        role="dialog"
        aria-modal="true"
        aria-label="Импорт журнала замесов"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="slide-over-header">
          <h2>Импорт журнала замесов</h2>
          <button
            type="button"
            className="icon-close-btn"
            aria-label="Закрыть панель импорта"
            onClick={safeClose}
          >
            ×
          </button>
        </div>

        <div className="slide-over-body">
          {errorMessage !== null && (
            <div className="banner banner-err" role="alert">
              <span>{errorMessage}</span>
            </div>
          )}

          {statusNote !== null && (
            <div className="banner" role="status">
              <span>{statusNote}</span>
            </div>
          )}

          <div className="file-drop">
            <div>
              <div className="cell-primary">
                {preview ? preview.filename : "Выберите файл журнала (.xlsx, .xls, .csv, .pdf)"}
              </div>
              <div className="cell-sub">
                {preview
                  ? `Формат: ${preview.file_format.toUpperCase()} · Колонок: ${preview.columns.length}`
                  : "Сырьё, техпараметры и результаты испытаний будут сопоставлены автоматически."}
              </div>
            </div>
            <div>
              <input
                ref={fileInputRef}
                type="file"
                accept=".xlsx,.xls,.csv,.pdf"
                className="file-input-hidden"
                onChange={(e) => {
                  const f = e.target.files?.[0] ?? null;
                  void handleFileSelected(f);
                  e.target.value = "";
                }}
              />
              <button
                type="button"
                className="btn-secondary btn-sm"
                disabled={uploading || committing}
                onClick={() => fileInputRef.current?.click()}
              >
                {uploading ? "Чтение файла…" : preview ? "Другой файл" : "Выбрать файл"}
              </button>
            </div>
          </div>

          {preview !== null && (
            <>
              <div className="form-grid-2">
                {preview.sheets.length > 0 && (
                  <div className="field">
                    <label htmlFor="etl-sheet" className="field-label">
                      Лист книги
                    </label>
                    <select
                      id="etl-sheet"
                      className="select select-sm"
                      value={selectedSheet}
                      disabled={refreshingPreview || committing}
                      onChange={(e) => {
                        const next = e.target.value;
                        setSelectedSheet(next);
                        void handleRefreshPreview(next, headerRowIndex);
                      }}
                    >
                      {preview.sheets.map((s) => (
                        <option key={s} value={s}>
                          {s}
                        </option>
                      ))}
                    </select>
                  </div>
                )}

                <div className="field">
                  <label htmlFor="etl-header-row" className="field-label">
                    Строка заголовков (с 0)
                  </label>
                  <div className="inline-row">
                    <input
                      id="etl-header-row"
                      type="number"
                      min={0}
                      max={50}
                      className="input input-sm mono"
                      style={{ width: 90 }}
                      value={headerRowIndex}
                      disabled={refreshingPreview || committing}
                      onChange={(e) => setHeaderRowIndex(Number(e.target.value) || 0)}
                    />
                    <button
                      type="button"
                      className="btn-secondary btn-sm"
                      disabled={refreshingPreview || committing}
                      onClick={() =>
                        void handleRefreshPreview(selectedSheet, headerRowIndex)
                      }
                    >
                      {refreshingPreview ? "Обновление…" : "Применить"}
                    </button>
                  </div>
                </div>
              </div>

              <div className="inspector-section">
                <div className="inspector-section-title">
                  <span>Сопоставление колонок ({mapping.length})</span>
                  <button
                    type="button"
                    className="btn-ghost btn-xs"
                    disabled={committing}
                    onClick={handleSkipTextAndUnrecognized}
                  >
                    Пропустить все текстовые/неопознанные
                  </button>
                </div>
                <div className="surface">
                  <div className="table-scroll">
                    <table className="data-table">
                      <thead>
                        <tr>
                          <th>Колонка в файле</th>
                          <th>Назначение</th>
                          <th>Связь со справочником сырья</th>
                        </tr>
                      </thead>
                      <tbody>
                        {mapping.map((item) => (
                          <tr key={item.column_name}>
                            <td className="cell-primary">{item.column_name}</td>
                            <td>
                              <select
                                aria-label={`Роль колонки ${item.column_name}`}
                                className="select select-sm"
                                value={item.role}
                                disabled={committing}
                                onChange={(e) =>
                                  handleRoleChange(
                                    item.column_name,
                                    e.target.value as ColumnRole,
                                  )
                                }
                              >
                                {ROLE_OPTIONS.map((opt) => (
                                  <option key={opt.value} value={opt.value}>
                                    {opt.label}
                                  </option>
                                ))}
                              </select>
                            </td>
                            <td>
                              {item.role === "ingredient" ? (
                                <select
                                  aria-label={`Сырьё для ${item.column_name}`}
                                  className="select select-sm"
                                  value={item.canonical_ingredient_id ?? ""}
                                  disabled={committing}
                                  onChange={(e) =>
                                    handleIngredientLink(
                                      item.column_name,
                                      e.target.value,
                                    )
                                  }
                                >
                                  <option value="">
                                    Создать автоматически ({slugifyCode(item.column_name)})
                                  </option>
                                  {ingredients.map((ing) => (
                                    <option key={ing.id} value={ing.id}>
                                      {ing.canonical_code} — {ing.canonical_name}
                                    </option>
                                  ))}
                                </select>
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

              <div className="stack-sm">
                <label className="checkbox-row">
                  <input
                    type="checkbox"
                    checked={autoCreateMissingEntities}
                    disabled={committing}
                    onChange={(e) => setAutoCreateMissingEntities(e.target.checked)}
                  />
                  Автоматически создать недостающее сырьё (100 ₽/кг) и целевые показатели
                </label>

                <label className="checkbox-row">
                  <input
                    type="checkbox"
                    checked={autoNormalizeSharesTo100}
                    disabled={committing}
                    onChange={(e) => setAutoNormalizeSharesTo100(e.target.checked)}
                  />
                  Нормализовать положительные доли компонентов к 100% (для г, кг/т, ppb)
                </label>

                {autoCreateMissingEntities &&
                  (autoCreatePreview.newIngredients > 0 ||
                    autoCreatePreview.newTargets > 0) && (
                    <div className="banner" role="status">
                      <span>
                        Будет создано автоматически: сырья —{" "}
                        <strong>{autoCreatePreview.newIngredients}</strong>, целевых
                        показателей — <strong>{autoCreatePreview.newTargets}</strong>.
                      </span>
                    </div>
                  )}

                {preview.detected_targets.length > 0 && (
                  <label className="checkbox-row">
                    <input
                      type="checkbox"
                      checked={importDetectedTargets}
                      disabled={committing}
                      onChange={(e) => setImportDetectedTargets(e.target.checked)}
                    />
                    Импортировать найденные допуски ГОСТ/ТУ ({preview.detected_targets.length} шт.)
                  </label>
                )}
              </div>

              {preview.preview_rows.length > 0 && (
                <details className="surface">
                  <summary className="disclosure-summary">
                    <span>Предпросмотр первых строк ({preview.preview_rows.length})</span>
                    <span className="muted">Показать</span>
                  </summary>
                  <div className="table-scroll">
                    <table className="data-table">
                      <thead>
                        <tr>
                          {preview.columns.slice(0, 8).map((col) => (
                            <th key={col}>{col}</th>
                          ))}
                        </tr>
                      </thead>
                      <tbody>
                        {preview.preview_rows.slice(0, 5).map((row, idx) => (
                          <tr key={`prev-${idx}`}>
                            {preview.columns.slice(0, 8).map((col) => (
                              <td key={col} className="mono">
                                {row[col] !== null && row[col] !== undefined
                                  ? String(row[col])
                                  : "—"}
                              </td>
                            ))}
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </details>
              )}
            </>
          )}
        </div>

        <div className="slide-over-footer">
          <button
            type="button"
            className="btn-secondary btn-sm"
            disabled={committing}
            onClick={safeClose}
          >
            Отмена
          </button>
          <button
            type="button"
            className="btn-primary btn-sm"
            disabled={preview === null || committing}
            onClick={() => void handleCommit()}
          >
            {committing ? "Загрузка…" : "Загрузить в журнал"}
          </button>
        </div>
      </aside>
    </div>
  );
}
