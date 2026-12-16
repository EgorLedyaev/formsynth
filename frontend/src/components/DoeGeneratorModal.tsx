import { useEffect, useMemo, useState } from "react";
import { ApiError, apiClient } from "../api/client";
import type {
  DoeGenerateResponse,
  IngredientOut,
  ProjectOut,
} from "../api/types";
import { useBodyScrollLock, useEscapeKey } from "./useEscapeKey";

interface DoeGeneratorModalProps {
  open: boolean;
  project: ProjectOut;
  ingredients: IngredientOut[];
  onClose: () => void;
}

const DOE_PRESETS: readonly number[] = [8, 12, 16, 24];
const DEFAULT_SEED = 42;
const MAX_DISPLAY_INGREDIENTS = 6;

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

export function DoeGeneratorModal({
  open,
  project,
  ingredients,
  onClose,
}: DoeGeneratorModalProps) {
  const [nExperimentsRaw, setNExperimentsRaw] = useState<string>("12");
  const [generating, setGenerating] = useState<boolean>(false);
  const [downloading, setDownloading] = useState<boolean>(false);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [result, setResult] = useState<DoeGenerateResponse | null>(null);
  const [lastRequestedN, setLastRequestedN] = useState<number>(12);

  useEscapeKey(open, onClose);
  useBodyScrollLock(open);

  useEffect(() => {
    setResult(null);
    setErrorMessage(null);
  }, [project.id]);

  const parsedN = useMemo(() => {
    const n = Number(nExperimentsRaw.trim());
    if (!Number.isInteger(n)) {
      return null;
    }
    return n;
  }, [nExperimentsRaw]);

  const isValidN = parsedN !== null && parsedN >= 8 && parsedN <= 30;

  const ingredientNameMap = useMemo(() => {
    const map = new Map<string, string>();
    for (const ing of ingredients) {
      map.set(ing.canonical_code, ing.canonical_name);
    }
    return map;
  }, [ingredients]);

  const { displayedIngredientCodes, hiddenIngredientCodes, processParamKeys } =
    useMemo(() => {
      if (!result || result.experiments.length === 0) {
        return {
          displayedIngredientCodes: [] as string[],
          hiddenIngredientCodes: [] as string[],
          processParamKeys: [] as string[],
        };
      }
      const maxShareByCode = new Map<string, number>();
      const procKeys = new Set<string>();
      for (const exp of result.experiments) {
        for (const [code, share] of Object.entries(exp.ingredient_shares)) {
          const prev = maxShareByCode.get(code) ?? 0;
          if (share > prev) {
            maxShareByCode.set(code, share);
          }
        }
        for (const pKey of Object.keys(exp.process_params)) {
          procKeys.add(pKey);
        }
      }
      const sortedCodes = Array.from(maxShareByCode.entries())
        .filter(([, maxShare]) => maxShare > 0.001)
        .sort((a, b) => b[1] - a[1])
        .map(([code]) => code);

      return {
        displayedIngredientCodes: sortedCodes.slice(0, MAX_DISPLAY_INGREDIENTS),
        hiddenIngredientCodes: sortedCodes.slice(MAX_DISPLAY_INGREDIENTS),
        processParamKeys: Array.from(procKeys),
      };
    }, [result]);

  if (!open) {
    return null;
  }

  async function handleGenerate(): Promise<void> {
    if (!isValidN || parsedN === null) {
      setErrorMessage("Укажите количество варок от 8 до 30.");
      return;
    }
    setGenerating(true);
    setErrorMessage(null);
    try {
      const response = await apiClient.generateDoe(project.id, {
        n_experiments: parsedN,
        random_seed: DEFAULT_SEED,
      });
      setResult(response);
      setLastRequestedN(parsedN);
    } catch (err: unknown) {
      setErrorMessage(
        err instanceof ApiError
          ? err.detail
          : "Не удалось сгенерировать стартовый план эксперимента.",
      );
    } finally {
      setGenerating(false);
    }
  }

  async function handleDownloadXlsx(): Promise<void> {
    const countToExport = result !== null ? lastRequestedN : parsedN ?? 12;
    if (countToExport < 8 || countToExport > 30) {
      setErrorMessage("Укажите количество варок от 8 до 30.");
      return;
    }
    setDownloading(true);
    setErrorMessage(null);
    try {
      const blob = await apiClient.downloadDoeXlsx(project.id, {
        n_experiments: countToExport,
        random_seed: DEFAULT_SEED,
      });
      triggerBlobDownload(
        blob,
        `formsynth_doe_${countToExport}_runs.xlsx`,
      );
    } catch (err: unknown) {
      setErrorMessage(
        err instanceof ApiError
          ? err.detail
          : "Не удалось выгрузить бланк варок XLSX.",
      );
    } finally {
      setDownloading(false);
    }
  }

  return (
    <div
      className="overlay-backdrop is-center"
      role="presentation"
      onClick={onClose}
    >
      <div
        className="modal-dialog modal-xl"
        role="dialog"
        aria-modal="true"
        aria-label="Стартовый план эксперимента (DoE)"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="modal-header">
          <div>
            <h2>Стартовый план эксперимента (DoE)</h2>
            <div className="cell-sub">
              Равномерное заполнение допустимой области рецептур (Maximin Space-Filling)
            </div>
          </div>
          <button
            type="button"
            className="icon-close-btn"
            aria-label="Закрыть окно плана эксперимента"
            onClick={onClose}
          >
            ×
          </button>
        </div>

        <div className="modal-body">
          {ingredients.length === 0 ? (
            <div className="banner banner-warn">
              <span>
                В справочнике проекта нет компонентов. Добавьте сырьё и границы долей в
                разделе «Сырьё и допуски», чтобы сгенерировать стартовый план варок.
              </span>
            </div>
          ) : (
            <div className="doe-controls-bar">
              <div className="inline-row">
                <label htmlFor="doe-n-experiments" className="field-label nowrap">
                  Число варок (8–30)
                </label>
                <input
                  id="doe-n-experiments"
                  type="number"
                  min={8}
                  max={30}
                  step={1}
                  className="input input-sm mono"
                  style={{ width: 76 }}
                  value={nExperimentsRaw}
                  onChange={(e) => setNExperimentsRaw(e.target.value)}
                />
                <div className="segmented" role="group" aria-label="Быстрый выбор числа варок">
                  {DOE_PRESETS.map((preset) => (
                    <button
                      key={preset}
                      type="button"
                      className={`segmented-btn mono ${
                        parsedN === preset ? "is-active" : ""
                      }`}
                      onClick={() => setNExperimentsRaw(String(preset))}
                    >
                      {preset}
                    </button>
                  ))}
                </div>
              </div>

              <button
                type="button"
                className="btn-primary btn-sm"
                disabled={generating || !isValidN}
                onClick={() => void handleGenerate()}
              >
                {generating ? "Расчёт плана…" : "Сгенерировать план"}
              </button>
            </div>
          )}

          {errorMessage !== null && (
            <div className="banner banner-err" role="alert">
              <span>{errorMessage}</span>
            </div>
          )}

          {result !== null && (
            <div className="stack">
              {result.warnings.length > 0 && (
                <div className="banner banner-warn">
                  <span>{result.warnings.join(" · ")}</span>
                </div>
              )}

              <div className="kv-grid">
                <div className="kv-item">
                  <div className="kv-label">Варок</div>
                  <div className="kv-val mono">{result.n_experiments}</div>
                </div>
                <div className="kv-item">
                  <div className="kv-label">Покрытие пространства</div>
                  <div className="kv-val mono">
                    {(result.space_filling_score * 100).toFixed(1)}%
                  </div>
                </div>
                <div className="kv-item">
                  <div className="kv-label">Мин. дистанция</div>
                  <div className="kv-val mono">
                    {formatNum(result.min_pairwise_distance, 3)}
                  </div>
                </div>
              </div>

              <div className="surface">
                <div className="table-scroll">
                  <table className="data-table">
                    <thead>
                      <tr>
                        <th className="num">№</th>
                        <th>Код</th>
                        {displayedIngredientCodes.map((code) => (
                          <th
                            key={code}
                            className="num mono"
                            title={ingredientNameMap.get(code) ?? code}
                          >
                            {code}, %
                          </th>
                        ))}
                        {hiddenIngredientCodes.length > 0 && (
                          <th className="num" title={hiddenIngredientCodes.join(", ")}>
                            Прочие, %
                          </th>
                        )}
                        {processParamKeys.map((pKey) => (
                          <th key={pKey} className="num">
                            {pKey}
                          </th>
                        ))}
                        <th className="num">Себест., ₽/т</th>
                      </tr>
                    </thead>
                    <tbody>
                      {result.experiments.map((exp) => {
                        const otherSum = hiddenIngredientCodes.reduce(
                          (acc, code) => acc + (exp.ingredient_shares[code] ?? 0),
                          0,
                        );
                        return (
                          <tr key={exp.experiment_code}>
                            <td className="num mono muted">{exp.run_order}</td>
                            <td className="mono cell-primary nowrap">
                              {exp.experiment_code}
                            </td>
                            {displayedIngredientCodes.map((code) => (
                              <td key={code} className="num mono">
                                {formatNum(exp.ingredient_shares[code] ?? 0, 2)}
                              </td>
                            ))}
                            {hiddenIngredientCodes.length > 0 && (
                              <td className="num mono muted">
                                {formatNum(otherSum, 2)}
                              </td>
                            )}
                            {processParamKeys.map((pKey) => (
                              <td key={pKey} className="num mono">
                                {formatNum(exp.process_params[pKey], 2)}
                              </td>
                            ))}
                            <td className="num mono nowrap">
                              {Math.round(exp.cost_per_ton_rub).toLocaleString("ru-RU")}
                            </td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              </div>
            </div>
          )}

          {result === null && ingredients.length > 0 && !generating && (
            <div className="surface">
              <div className="empty-block">
                <p>
                  Выберите число стартовых варок и нажмите «Сгенерировать план». Система
                  учтёт границы долей, запретные пары, групповые ограничения и соотношения
                  из справочника, а затем сформирует бланк XLSX для лаборатории, готовый к
                  обратному импорту в журнал замесов.
                </p>
              </div>
            </div>
          )}
        </div>

        <div className="modal-footer">
          <button
            type="button"
            className="btn-secondary btn-sm"
            onClick={onClose}
          >
            Закрыть
          </button>
          <button
            type="button"
            className="btn-primary btn-sm"
            disabled={downloading || generating || ingredients.length === 0 || !isValidN}
            onClick={() => void handleDownloadXlsx()}
          >
            {downloading ? "Формирование XLSX…" : "Скачать бланк варок (XLSX)"}
          </button>
        </div>
      </div>
    </div>
  );
}
