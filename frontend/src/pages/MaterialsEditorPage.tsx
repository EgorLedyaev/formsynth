import {
  Fragment,
  useCallback,
  useDeferredValue,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import type { FormEvent } from "react";
import { ApiError, apiClient } from "../api/client";
import type {
  IngredientOut,
  ProjectOut,
  TargetDirection,
  TargetSpecOut,
} from "../api/types";
import { formatTargetDirection } from "../components/StatusBadges";
import { useProjectCache } from "../state/projectCache";

interface MaterialsEditorPageProps {
  project: ProjectOut;
}

interface PropertyPairDraft {
  key: string;
  value: string;
}

interface IngredientDraft {
  canonical_code: string;
  canonical_name: string;
  price_rub_per_kg: string;
  min_pct: string;
  max_pct: string;
  synonyms: string;
  properties: PropertyPairDraft[];
}

interface TargetDraft {
  property_name: string;
  unit: string;
  direction: TargetDirection;
  min_limit: string;
  max_limit: string;
}

function parseOptionalNumber(raw: string): number | null {
  const trimmed = raw.trim().replace(",", ".");
  if (trimmed.length === 0) {
    return null;
  }
  const n = Number(trimmed);
  return Number.isFinite(n) ? n : null;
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

function formatNum(value: number | null, digits = 2): string {
  if (value === null || !Number.isFinite(value)) {
    return "—";
  }
  return value.toLocaleString("ru-RU", {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  });
}

function formatPropValue(value: number): string {
  if (!Number.isFinite(value)) {
    return "—";
  }
  return value.toLocaleString("ru-RU", {
    minimumFractionDigits: 0,
    maximumFractionDigits: 4,
  });
}

function propertiesToDraft(
  properties: Record<string, number> | undefined,
): PropertyPairDraft[] {
  if (!properties) {
    return [];
  }
  return Object.entries(properties).map(([key, val]) => ({
    key,
    value: String(val),
  }));
}

function parsePropertiesDraft(
  pairs: readonly PropertyPairDraft[],
): { ok: true; properties: Record<string, number> } | { ok: false; error: string } {
  const properties: Record<string, number> = {};
  for (const pair of pairs) {
    const cleanKey = pair.key.trim();
    const rawVal = pair.value.trim();
    if (cleanKey.length === 0 && rawVal.length === 0) {
      continue;
    }
    if (cleanKey.length === 0) {
      return { ok: false, error: "Укажите название паспортного свойства сырья." };
    }
    if (rawVal.length === 0) {
      return {
        ok: false,
        error: `Укажите числовое значение для свойства «${cleanKey}».`,
      };
    }
    const parsed = Number(rawVal.replace(",", "."));
    if (!Number.isFinite(parsed)) {
      return {
        ok: false,
        error: `Некорректное число для свойства «${cleanKey}»: «${rawVal}».`,
      };
    }
    properties[cleanKey] = parsed;
  }
  return { ok: true, properties };
}

interface PassportPropertiesEditorProps {
  pairs: readonly PropertyPairDraft[];
  onChange: (next: PropertyPairDraft[]) => void;
}

function PassportPropertiesEditor({
  pairs,
  onChange,
}: PassportPropertiesEditorProps) {
  function handleAddRow(): void {
    onChange([...pairs, { key: "", value: "" }]);
  }

  function handleUpdateRow(
    index: number,
    field: "key" | "value",
    nextValue: string,
  ): void {
    onChange(
      pairs.map((row, idx) =>
        idx === index ? { ...row, [field]: nextValue } : row,
      ),
    );
  }

  function handleRemoveRow(index: number): void {
    onChange(pairs.filter((_, idx) => idx !== index));
  }

  return (
    <div className="props-editor">
      <div className="props-editor-head">
        <span className="field-label">Паспортные свойства сырья</span>
        <button
          type="button"
          className="btn-ghost btn-xs"
          onClick={handleAddRow}
        >
          + Свойство
        </button>
      </div>
      {pairs.length === 0 ? (
        <div className="cell-sub">
          Например: Плотность = 1.08, Вязкость = 450, Молекулярная масса = 2400
        </div>
      ) : (
        <div className="props-editor-list">
          {pairs.map((pair, idx) => (
            <div key={idx} className="props-editor-row">
              <input
                type="text"
                className="input input-sm"
                placeholder="Свойство (напр. Плотность)"
                aria-label="Название паспортного свойства"
                value={pair.key}
                onChange={(e) => handleUpdateRow(idx, "key", e.target.value)}
              />
              <input
                type="text"
                className="input input-sm mono"
                placeholder="1.08"
                aria-label="Числовое значение свойства"
                value={pair.value}
                onChange={(e) => handleUpdateRow(idx, "value", e.target.value)}
              />
              <button
                type="button"
                className="btn-ghost btn-xs"
                aria-label="Удалить свойство"
                onClick={() => handleRemoveRow(idx)}
              >
                ×
              </button>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

export function MaterialsEditorPage({ project }: MaterialsEditorPageProps) {
  const csvInputRef = useRef<HTMLInputElement | null>(null);
  const cache = useProjectCache();
  const entry = cache.getEntry(project.id);
  const ingredients = entry.ingredients ?? [];
  const forbiddenPairs = entry.forbiddenPairs ?? [];
  const groupConstraints = entry.groupConstraints ?? [];
  const ratioConstraints = entry.ratioConstraints ?? [];
  const targets = entry.targets ?? [];
  const isInitialCached = cache.hasScopes(project.id, ["materials"]);

  const [loading, setLoading] = useState<boolean>(!isInitialCached);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);

  const [ingSearch, setIngSearch] = useState<string>("");
  const deferredIngSearch = useDeferredValue(ingSearch);
  const [showAddIngredient, setShowAddIngredient] = useState<boolean>(false);
  const [newIng, setNewIng] = useState<IngredientDraft>({
    canonical_code: "",
    canonical_name: "",
    price_rub_per_kg: "150",
    min_pct: "0",
    max_pct: "100",
    synonyms: "",
    properties: [],
  });
  const [editingIngId, setEditingIngId] = useState<string | null>(null);
  const [editIngDraft, setEditIngDraft] = useState<IngredientDraft | null>(null);
  const [savingIng, setSavingIng] = useState<boolean>(false);
  const [importingCsv, setImportingCsv] = useState<boolean>(false);

  // Forbidden pair form
  const [pairA, setPairA] = useState<string>("");
  const [pairB, setPairB] = useState<string>("");
  const [pairReason, setPairReason] = useState<string>("");
  const [savingPair, setSavingPair] = useState<boolean>(false);

  // Group constraint form
  const [groupName, setGroupName] = useState<string>("");
  const [groupMin, setGroupMin] = useState<string>("0");
  const [groupMax, setGroupMax] = useState<string>("100");
  const [groupSelectedIds, setGroupSelectedIds] = useState<string[]>([]);
  const [savingGroup, setSavingGroup] = useState<boolean>(false);

  // Ratio constraint form (A / B in [min_ratio, max_ratio])
  const [ratioName, setRatioName] = useState<string>("");
  const [ratioNumId, setRatioNumId] = useState<string>("");
  const [ratioDenId, setRatioDenId] = useState<string>("");
  const [ratioMin, setRatioMin] = useState<string>("");
  const [ratioMax, setRatioMax] = useState<string>("");
  const [savingRatio, setSavingRatio] = useState<boolean>(false);

  // Targets form
  const [showAddTarget, setShowAddTarget] = useState<boolean>(false);
  const [newTarget, setNewTarget] = useState<TargetDraft>({
    property_name: "",
    unit: "",
    direction: "maximize",
    min_limit: "",
    max_limit: "",
  });
  const [editingTargetId, setEditingTargetId] = useState<string | null>(null);
  const [editTargetDraft, setEditTargetDraft] = useState<TargetDraft | null>(null);
  const [savingTarget, setSavingTarget] = useState<boolean>(false);

  const loadAll = useCallback(
    async (force = false): Promise<void> => {
      if (force || !cache.hasScopes(project.id, ["materials"])) {
        setLoading(true);
      }
      setErrorMessage(null);
      try {
        await cache.ensureScopes(project.id, ["materials"], force);
      } catch (err: unknown) {
        setErrorMessage(
          err instanceof ApiError
            ? err.detail
            : "Не удалось загрузить справочник сырья и допусков.",
        );
      } finally {
        setLoading(false);
      }
    },
    [cache, project.id],
  );

  useEffect(() => {
    setEditingIngId(null);
    setEditingTargetId(null);
    setNotice(null);
    void loadAll(false);
  }, [loadAll]);

  const filteredIngredients = useMemo(() => {
    const q = deferredIngSearch.trim().toLowerCase();
    if (!q) {
      return ingredients;
    }
    return ingredients.filter(
      (i) =>
        i.canonical_code.toLowerCase().includes(q) ||
        i.canonical_name.toLowerCase().includes(q) ||
        i.synonyms.some((s) => s.toLowerCase().includes(q)),
    );
  }, [ingredients, deferredIngSearch]);

  const ingredientCodeMap = useMemo(() => {
    const map = new Map<string, string>();
    for (const i of ingredients) {
      map.set(i.id, i.canonical_code);
    }
    return map;
  }, [ingredients]);

  async function handleImportCsv(file: File | null): Promise<void> {
    if (!file) {
      return;
    }
    setImportingCsv(true);
    setErrorMessage(null);
    setNotice(null);
    try {
      const res = await apiClient.importIngredientsCsv(project.id, file);
      setNotice(
        `Загружено сырья: ${res.imported_ingredients}, синонимов: ${res.imported_synonyms}, запретных пар: ${res.imported_forbidden_pairs}.`,
      );
      cache.invalidateScopes(project.id, ["batches", "optimization"]);
      await loadAll(true);
    } catch (err: unknown) {
      setErrorMessage(
        err instanceof ApiError ? err.detail : "Ошибка импорта прайса CSV.",
      );
    } finally {
      setImportingCsv(false);
    }
  }

  async function handleCreateIngredient(e: FormEvent<HTMLFormElement>): Promise<void> {
    e.preventDefault();
    setErrorMessage(null);
    const price = parseOptionalNumber(newIng.price_rub_per_kg);
    const minP = parseOptionalNumber(newIng.min_pct);
    const maxP = parseOptionalNumber(newIng.max_pct);
    if (!newIng.canonical_code.trim() || !newIng.canonical_name.trim()) {
      setErrorMessage("Укажите код и название компонента.");
      return;
    }
    if (price === null || minP === null || maxP === null || minP > maxP) {
      setErrorMessage("Проверьте цену и границы долей (мин ≤ макс).");
      return;
    }
    const parsedProps = parsePropertiesDraft(newIng.properties);
    if (!parsedProps.ok) {
      setErrorMessage(parsedProps.error);
      return;
    }

    setSavingIng(true);
    try {
      const created = await apiClient.createIngredient(project.id, {
        canonical_code: newIng.canonical_code.trim(),
        canonical_name: newIng.canonical_name.trim(),
        price_rub_per_kg: price,
        min_pct: minP,
        max_pct: maxP,
        synonyms: newIng.synonyms
          .split(",")
          .map((s) => s.trim())
          .filter((s) => s.length > 0),
        properties: parsedProps.properties,
      });
      cache.updateEntry(project.id, (prev) => ({
        ...prev,
        ingredients: [...(prev.ingredients ?? []), created],
      }));
      cache.invalidateScopes(project.id, ["retrotest", "optimization"]);
      setNewIng({
        canonical_code: "",
        canonical_name: "",
        price_rub_per_kg: "150",
        min_pct: "0",
        max_pct: "100",
        synonyms: "",
        properties: [],
      });
      setShowAddIngredient(false);
    } catch (err: unknown) {
      setErrorMessage(
        err instanceof ApiError ? err.detail : "Не удалось добавить компонент.",
      );
    } finally {
      setSavingIng(false);
    }
  }

  function startEditIngredient(ing: IngredientOut): void {
    setEditingIngId(ing.id);
    setEditIngDraft({
      canonical_code: ing.canonical_code,
      canonical_name: ing.canonical_name,
      price_rub_per_kg: String(ing.price_rub_per_kg),
      min_pct: String(ing.min_pct),
      max_pct: String(ing.max_pct),
      synonyms: ing.synonyms.join(", "),
      properties: propertiesToDraft(ing.properties),
    });
  }

  async function handleSaveIngredient(id: string): Promise<void> {
    if (!editIngDraft) {
      return;
    }
    const price = parseOptionalNumber(editIngDraft.price_rub_per_kg);
    const minP = parseOptionalNumber(editIngDraft.min_pct);
    const maxP = parseOptionalNumber(editIngDraft.max_pct);
    if (price === null || minP === null || maxP === null || minP > maxP) {
      setErrorMessage("Проверьте цену и границы долей.");
      return;
    }
    const parsedProps = parsePropertiesDraft(editIngDraft.properties);
    if (!parsedProps.ok) {
      setErrorMessage(parsedProps.error);
      return;
    }

    setSavingIng(true);
    setErrorMessage(null);
    try {
      const updated = await apiClient.updateIngredient(project.id, id, {
        canonical_name: editIngDraft.canonical_name.trim(),
        price_rub_per_kg: price,
        min_pct: minP,
        max_pct: maxP,
        synonyms: editIngDraft.synonyms
          .split(",")
          .map((s) => s.trim())
          .filter((s) => s.length > 0),
        properties: parsedProps.properties,
      });
      cache.updateEntry(project.id, (prev) => ({
        ...prev,
        ingredients: (prev.ingredients ?? []).map((i) =>
          i.id === updated.id ? updated : i,
        ),
      }));
      cache.invalidateScopes(project.id, ["batches", "retrotest", "optimization"]);
      setEditingIngId(null);
      setEditIngDraft(null);
    } catch (err: unknown) {
      setErrorMessage(
        err instanceof ApiError ? err.detail : "Не удалось сохранить компонент.",
      );
    } finally {
      setSavingIng(false);
    }
  }

  async function handleDeleteIngredient(id: string): Promise<void> {
    setErrorMessage(null);
    try {
      await apiClient.deleteIngredient(project.id, id);
      cache.updateEntry(project.id, (prev) => ({
        ...prev,
        ingredients: (prev.ingredients ?? []).filter((i) => i.id !== id),
      }));
      cache.invalidateScopes(project.id, ["optimization"]);
    } catch (err: unknown) {
      setErrorMessage(
        err instanceof ApiError ? err.detail : "Не удалось удалить компонент.",
      );
    }
  }

  async function handleAddPair(e: FormEvent<HTMLFormElement>): Promise<void> {
    e.preventDefault();
    if (!pairA || !pairB || pairA === pairB) {
      setErrorMessage("Выберите два разных компонента для запретной пары.");
      return;
    }
    setSavingPair(true);
    setErrorMessage(null);
    try {
      const created = await apiClient.createForbiddenPair(project.id, {
        ingredient_a_id: pairA,
        ingredient_b_id: pairB,
        reason: pairReason.trim() || null,
      });
      cache.updateEntry(project.id, (prev) => ({
        ...prev,
        forbiddenPairs: [...(prev.forbiddenPairs ?? []), created],
      }));
      cache.invalidateScopes(project.id, ["optimization"]);
      setPairA("");
      setPairB("");
      setPairReason("");
    } catch (err: unknown) {
      setErrorMessage(
        err instanceof ApiError ? err.detail : "Не удалось добавить пару.",
      );
    } finally {
      setSavingPair(false);
    }
  }

  async function handleDeletePair(pairId: string): Promise<void> {
    try {
      await apiClient.deleteForbiddenPair(project.id, pairId);
      cache.updateEntry(project.id, (prev) => ({
        ...prev,
        forbiddenPairs: (prev.forbiddenPairs ?? []).filter((p) => p.id !== pairId),
      }));
      cache.invalidateScopes(project.id, ["optimization"]);
    } catch (err: unknown) {
      setErrorMessage(
        err instanceof ApiError ? err.detail : "Не удалось удалить ограничение.",
      );
    }
  }

  async function handleAddGroup(e: FormEvent<HTMLFormElement>): Promise<void> {
    e.preventDefault();
    const minSum = parseOptionalNumber(groupMin);
    const maxSum = parseOptionalNumber(groupMax);
    if (!groupName.trim() || groupSelectedIds.length === 0) {
      setErrorMessage("Укажите название группы и выберите хотя бы один компонент.");
      return;
    }
    if (minSum === null || maxSum === null || minSum > maxSum) {
      setErrorMessage("Проверьте границы суммы группы.");
      return;
    }
    setSavingGroup(true);
    setErrorMessage(null);
    try {
      const created = await apiClient.createGroupConstraint(project.id, {
        name: groupName.trim(),
        ingredient_ids: groupSelectedIds,
        min_sum_pct: minSum,
        max_sum_pct: maxSum,
      });
      cache.updateEntry(project.id, (prev) => ({
        ...prev,
        groupConstraints: [...(prev.groupConstraints ?? []), created],
      }));
      cache.invalidateScopes(project.id, ["optimization"]);
      setGroupName("");
      setGroupMin("0");
      setGroupMax("100");
      setGroupSelectedIds([]);
    } catch (err: unknown) {
      setErrorMessage(
        err instanceof ApiError ? err.detail : "Не удалось сохранить группу.",
      );
    } finally {
      setSavingGroup(false);
    }
  }

  async function handleDeleteGroup(groupId: string): Promise<void> {
    try {
      await apiClient.deleteGroupConstraint(project.id, groupId);
      cache.updateEntry(project.id, (prev) => ({
        ...prev,
        groupConstraints: (prev.groupConstraints ?? []).filter(
          (g) => g.id !== groupId,
        ),
      }));
      cache.invalidateScopes(project.id, ["optimization"]);
    } catch (err: unknown) {
      setErrorMessage(
        err instanceof ApiError ? err.detail : "Не удалось удалить группу.",
      );
    }
  }

  async function handleAddRatio(e: FormEvent<HTMLFormElement>): Promise<void> {
    e.preventDefault();
    if (!ratioNumId || !ratioDenId || ratioNumId === ratioDenId) {
      setErrorMessage("Выберите два разных компонента (числитель A и знаменатель B).");
      return;
    }
    const minVal = parseOptionalNumber(ratioMin);
    const maxVal = parseOptionalNumber(ratioMax);
    if (minVal === null && maxVal === null) {
      setErrorMessage("Укажите минимальное и/или максимальное отношение A / B.");
      return;
    }
    if (
      (minVal !== null && minVal < 0) ||
      (maxVal !== null && maxVal < 0) ||
      (minVal !== null && maxVal !== null && minVal > maxVal)
    ) {
      setErrorMessage("Проверьте границы соотношения (0 ≤ мин ≤ макс).");
      return;
    }
    const numCode = ingredientCodeMap.get(ratioNumId) ?? "A";
    const denCode = ingredientCodeMap.get(ratioDenId) ?? "B";
    const resolvedName = ratioName.trim() || `${numCode} / ${denCode}`;

    setSavingRatio(true);
    setErrorMessage(null);
    try {
      const created = await apiClient.createRatioConstraint(project.id, {
        name: resolvedName,
        numerator_ingredient_id: ratioNumId,
        denominator_ingredient_id: ratioDenId,
        min_ratio: minVal,
        max_ratio: maxVal,
      });
      cache.updateEntry(project.id, (prev) => ({
        ...prev,
        ratioConstraints: [...(prev.ratioConstraints ?? []), created],
      }));
      cache.invalidateScopes(project.id, ["optimization"]);
      setRatioName("");
      setRatioNumId("");
      setRatioDenId("");
      setRatioMin("");
      setRatioMax("");
    } catch (err: unknown) {
      setErrorMessage(
        err instanceof ApiError
          ? err.detail
          : "Не удалось сохранить ограничение соотношения.",
      );
    } finally {
      setSavingRatio(false);
    }
  }

  async function handleDeleteRatio(constraintId: string): Promise<void> {
    try {
      await apiClient.deleteRatioConstraint(project.id, constraintId);
      cache.updateEntry(project.id, (prev) => ({
        ...prev,
        ratioConstraints: (prev.ratioConstraints ?? []).filter(
          (r) => r.id !== constraintId,
        ),
      }));
      cache.invalidateScopes(project.id, ["optimization"]);
    } catch (err: unknown) {
      setErrorMessage(
        err instanceof ApiError
          ? err.detail
          : "Не удалось удалить ограничение соотношения.",
      );
    }
  }

  async function handleCreateTarget(e: FormEvent<HTMLFormElement>): Promise<void> {
    e.preventDefault();
    if (!newTarget.property_name.trim()) {
      setErrorMessage("Укажите название показателя.");
      return;
    }
    setSavingTarget(true);
    setErrorMessage(null);
    try {
      const created = await apiClient.createTarget(project.id, {
        property_name: newTarget.property_name.trim(),
        unit: newTarget.unit.trim() || null,
        direction: newTarget.direction,
        min_limit: parseOptionalNumber(newTarget.min_limit),
        max_limit: parseOptionalNumber(newTarget.max_limit),
      });
      cache.updateEntry(project.id, (prev) => ({
        ...prev,
        targets: [...(prev.targets ?? []), created],
      }));
      cache.invalidateScopes(project.id, ["optimization"]);
      setNewTarget({
        property_name: "",
        unit: "",
        direction: "maximize",
        min_limit: "",
        max_limit: "",
      });
      setShowAddTarget(false);
    } catch (err: unknown) {
      setErrorMessage(
        err instanceof ApiError ? err.detail : "Не удалось добавить показатель.",
      );
    } finally {
      setSavingTarget(false);
    }
  }

  function startEditTarget(spec: TargetSpecOut): void {
    setEditingTargetId(spec.id);
    setEditTargetDraft({
      property_name: spec.property_name,
      unit: spec.unit ?? "",
      direction: spec.direction,
      min_limit: spec.min_limit !== null ? String(spec.min_limit) : "",
      max_limit: spec.max_limit !== null ? String(spec.max_limit) : "",
    });
  }

  async function handleSaveTarget(id: string): Promise<void> {
    if (!editTargetDraft) {
      return;
    }
    setSavingTarget(true);
    setErrorMessage(null);
    try {
      const updated = await apiClient.updateTarget(project.id, id, {
        unit: editTargetDraft.unit.trim() || null,
        direction: editTargetDraft.direction,
        min_limit: parseOptionalNumber(editTargetDraft.min_limit),
        max_limit: parseOptionalNumber(editTargetDraft.max_limit),
      });
      cache.updateEntry(project.id, (prev) => ({
        ...prev,
        targets: (prev.targets ?? []).map((t) => (t.id === updated.id ? updated : t)),
      }));
      cache.invalidateScopes(project.id, ["optimization"]);
      setEditingTargetId(null);
      setEditTargetDraft(null);
    } catch (err: unknown) {
      setErrorMessage(
        err instanceof ApiError ? err.detail : "Не удалось обновить допуск.",
      );
    } finally {
      setSavingTarget(false);
    }
  }

  async function handleDeleteTarget(id: string): Promise<void> {
    try {
      await apiClient.deleteTarget(project.id, id);
      cache.updateEntry(project.id, (prev) => ({
        ...prev,
        targets: (prev.targets ?? []).filter((t) => t.id !== id),
      }));
      cache.invalidateScopes(project.id, ["optimization"]);
    } catch (err: unknown) {
      setErrorMessage(
        err instanceof ApiError ? err.detail : "Не удалось удалить показатель.",
      );
    }
  }

  return (
    <div className="stack">
      <div className="page-bar">
        <div className="page-bar-title">
          <h1>Сырьё и допуски</h1>
          <span className="count-muted">
            компонентов {ingredients.length} · допусков {targets.length}
          </span>
        </div>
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

      <div className="split-60-40">
        {/* LEFT PANE (60%): Ingredients + Constraints */}
        <div className="stack">
          <section className="surface" aria-label="Справочник сырья">
            <div className="surface-header">
              <h2>Сырьё и цены ({ingredients.length})</h2>
              <div className="inline-row">
                <input
                  type="search"
                  className="input input-sm"
                  style={{ width: 150 }}
                  placeholder="Поиск сырья…"
                  value={ingSearch}
                  onChange={(e) => setIngSearch(e.target.value)}
                />
                <input
                  ref={csvInputRef}
                  type="file"
                  accept=".csv"
                  className="file-input-hidden"
                  onChange={(e) => {
                    const f = e.target.files?.[0] ?? null;
                    void handleImportCsv(f);
                    e.target.value = "";
                  }}
                />
                <button
                  type="button"
                  className="btn-secondary btn-sm"
                  disabled={importingCsv}
                  onClick={() => csvInputRef.current?.click()}
                >
                  {importingCsv ? "Импорт…" : "Импорт CSV"}
                </button>
                <button
                  type="button"
                  className="btn-primary btn-sm"
                  onClick={() => setShowAddIngredient((prev) => !prev)}
                >
                  + Компонент
                </button>
              </div>
            </div>

            {showAddIngredient && (
              <form
                className="surface-body"
                style={{ borderBottom: "1px solid var(--border-hairline)" }}
                onSubmit={(e) => void handleCreateIngredient(e)}
              >
                <div className="form-grid-3">
                  <div className="field">
                    <label className="field-label">Код</label>
                    <input
                      type="text"
                      className="input input-sm mono"
                      placeholder="PP_H030"
                      value={newIng.canonical_code}
                      onChange={(e) =>
                        setNewIng({ ...newIng, canonical_code: e.target.value })
                      }
                      required
                    />
                  </div>
                  <div className="field">
                    <label className="field-label">Название</label>
                    <input
                      type="text"
                      className="input input-sm"
                      placeholder="Полипропилен H030 GP"
                      value={newIng.canonical_name}
                      onChange={(e) =>
                        setNewIng({ ...newIng, canonical_name: e.target.value })
                      }
                      required
                    />
                  </div>
                  <div className="field">
                    <label className="field-label">Цена, ₽/кг</label>
                    <input
                      type="text"
                      className="input input-sm mono"
                      value={newIng.price_rub_per_kg}
                      onChange={(e) =>
                        setNewIng({ ...newIng, price_rub_per_kg: e.target.value })
                      }
                    />
                  </div>
                  <div className="field">
                    <label className="field-label">Мин, %</label>
                    <input
                      type="text"
                      className="input input-sm mono"
                      value={newIng.min_pct}
                      onChange={(e) =>
                        setNewIng({ ...newIng, min_pct: e.target.value })
                      }
                    />
                  </div>
                  <div className="field">
                    <label className="field-label">Макс, %</label>
                    <input
                      type="text"
                      className="input input-sm mono"
                      value={newIng.max_pct}
                      onChange={(e) =>
                        setNewIng({ ...newIng, max_pct: e.target.value })
                      }
                    />
                  </div>
                  <div className="field">
                    <label className="field-label">Синонимы (через запятую)</label>
                    <input
                      type="text"
                      className="input input-sm"
                      placeholder="ПП Н030, PP-030"
                      value={newIng.synonyms}
                      onChange={(e) =>
                        setNewIng({ ...newIng, synonyms: e.target.value })
                      }
                    />
                  </div>
                </div>
                <div style={{ marginTop: 10 }}>
                  <PassportPropertiesEditor
                    pairs={newIng.properties}
                    onChange={(nextProps) =>
                      setNewIng({ ...newIng, properties: nextProps })
                    }
                  />
                </div>
                <div className="inline-row" style={{ marginTop: 10, justifyContent: "flex-end" }}>
                  <button
                    type="button"
                    className="btn-ghost btn-sm"
                    onClick={() => setShowAddIngredient(false)}
                  >
                    Отмена
                  </button>
                  <button
                    type="submit"
                    className="btn-primary btn-sm"
                    disabled={savingIng}
                  >
                    Добавить
                  </button>
                </div>
              </form>
            )}

            {loading ? (
              <div className="empty-block">
                <p>Загрузка справочника…</p>
              </div>
            ) : ingredients.length === 0 ? (
              <div className="empty-block">
                <p>
                  Сырьё не задано. Загрузите прайс-лист CSV или добавьте компоненты вручную.
                </p>
                <div className="inline-row">
                  <button
                    type="button"
                    className="btn-primary btn-sm"
                    onClick={() => csvInputRef.current?.click()}
                  >
                    Импорт CSV
                  </button>
                  <button
                    type="button"
                    className="btn-secondary btn-sm"
                    onClick={() => setShowAddIngredient(true)}
                  >
                    + Компонент
                  </button>
                </div>
              </div>
            ) : (
              <div className="table-scroll">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Компонент</th>
                      <th className="num">₽/кг</th>
                      <th className="num">Доля, %</th>
                      <th>Синонимы</th>
                      <th className="num">Действия</th>
                    </tr>
                  </thead>
                  <tbody>
                    {filteredIngredients.map((ing) => {
                      const isEditing = editingIngId === ing.id && editIngDraft !== null;
                      if (isEditing && editIngDraft !== null) {
                        return (
                          <Fragment key={ing.id}>
                            <tr>
                              <td>
                                <div className="cell-sub mono">{ing.canonical_code}</div>
                                <input
                                  type="text"
                                  className="input input-sm"
                                  value={editIngDraft.canonical_name}
                                  onChange={(e) =>
                                    setEditIngDraft({
                                      ...editIngDraft,
                                      canonical_name: e.target.value,
                                    })
                                  }
                                />
                              </td>
                              <td className="num">
                                <input
                                  type="text"
                                  className="input input-sm mono"
                                  style={{ width: 78 }}
                                  value={editIngDraft.price_rub_per_kg}
                                  onChange={(e) =>
                                    setEditIngDraft({
                                      ...editIngDraft,
                                      price_rub_per_kg: e.target.value,
                                    })
                                  }
                                />
                              </td>
                              <td className="num">
                                <div className="inline-row" style={{ flexWrap: "nowrap", justifyContent: "flex-end", gap: 4 }}>
                                  <input
                                    type="text"
                                    className="input input-sm mono"
                                    style={{ width: 54 }}
                                    value={editIngDraft.min_pct}
                                    onChange={(e) =>
                                      setEditIngDraft({
                                        ...editIngDraft,
                                        min_pct: e.target.value,
                                      })
                                    }
                                  />
                                  <span>–</span>
                                  <input
                                    type="text"
                                    className="input input-sm mono"
                                    style={{ width: 54 }}
                                    value={editIngDraft.max_pct}
                                    onChange={(e) =>
                                      setEditIngDraft({
                                        ...editIngDraft,
                                        max_pct: e.target.value,
                                      })
                                    }
                                  />
                                </div>
                              </td>
                              <td>
                                <input
                                  type="text"
                                  className="input input-sm"
                                  value={editIngDraft.synonyms}
                                  onChange={(e) =>
                                    setEditIngDraft({
                                      ...editIngDraft,
                                      synonyms: e.target.value,
                                    })
                                  }
                                />
                              </td>
                              <td className="num">
                                <div className="row-actions">
                                  <button
                                    type="button"
                                    className="btn-primary btn-xs"
                                    disabled={savingIng}
                                    onClick={() => void handleSaveIngredient(ing.id)}
                                  >
                                    Сохранить
                                  </button>
                                  <button
                                    type="button"
                                    className="btn-ghost btn-xs"
                                    onClick={() => {
                                      setEditingIngId(null);
                                      setEditIngDraft(null);
                                    }}
                                  >
                                    Отмена
                                  </button>
                                </div>
                              </td>
                            </tr>
                            <tr className="props-edit-subrow">
                              <td colSpan={5}>
                                <PassportPropertiesEditor
                                  pairs={editIngDraft.properties}
                                  onChange={(nextProps) =>
                                    setEditIngDraft({
                                      ...editIngDraft,
                                      properties: nextProps,
                                    })
                                  }
                                />
                              </td>
                            </tr>
                          </Fragment>
                        );
                      }

                      const passportEntries = Object.entries(ing.properties ?? {});

                      return (
                        <tr key={ing.id}>
                          <td>
                            <div className="cell-primary">{ing.canonical_name}</div>
                            <div className="cell-sub mono">{ing.canonical_code}</div>
                            {passportEntries.length > 0 && (
                              <div className="ing-props-tags mono">
                                {passportEntries
                                  .map(([k, v]) => `${k}: ${formatPropValue(v)}`)
                                  .join(" · ")}
                              </div>
                            )}
                          </td>
                          <td className="num mono">{formatNum(ing.price_rub_per_kg, 1)}</td>
                          <td className="num mono">
                            {formatNum(ing.min_pct, 1)}–{formatNum(ing.max_pct, 1)}
                          </td>
                          <td className="secondary">
                            {ing.synonyms.length > 0 ? ing.synonyms.join(", ") : "—"}
                          </td>
                          <td className="num">
                            <div className="row-actions">
                              <button
                                type="button"
                                className="btn-ghost btn-xs"
                                onClick={() => startEditIngredient(ing)}
                              >
                                Изм.
                              </button>
                              <button
                                type="button"
                                className="btn-ghost btn-xs"
                                onClick={() => void handleDeleteIngredient(ing.id)}
                              >
                                Удал.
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

          {/* Forbidden pairs & group constraints compact below */}
          <section className="surface" aria-label="Запретные пары сырья">
            <div className="surface-header">
              <h3>Запретные пары ({forbiddenPairs.length})</h3>
            </div>
            <div className="surface-body stack-sm">
              {ingredients.length >= 2 && (
                <form className="inline-row" onSubmit={(e) => void handleAddPair(e)}>
                  <select
                    aria-label="Компонент A"
                    className="select select-sm"
                    style={{ width: 150 }}
                    value={pairA}
                    onChange={(e) => setPairA(e.target.value)}
                  >
                    <option value="">Компонент A…</option>
                    {ingredients.map((i) => (
                      <option key={i.id} value={i.id}>
                        {i.canonical_code}
                      </option>
                    ))}
                  </select>
                  <span className="muted">×</span>
                  <select
                    aria-label="Компонент B"
                    className="select select-sm"
                    style={{ width: 150 }}
                    value={pairB}
                    onChange={(e) => setPairB(e.target.value)}
                  >
                    <option value="">Компонент B…</option>
                    {ingredients.map((i) => (
                      <option key={i.id} value={i.id}>
                        {i.canonical_code}
                      </option>
                    ))}
                  </select>
                  <input
                    type="text"
                    className="input input-sm"
                    style={{ flex: 1, minWidth: 140 }}
                    placeholder="Причина несовместимости"
                    value={pairReason}
                    onChange={(e) => setPairReason(e.target.value)}
                  />
                  <button
                    type="submit"
                    className="btn-secondary btn-sm"
                    disabled={savingPair}
                  >
                    Добавить
                  </button>
                </form>
              )}

              {forbiddenPairs.length === 0 ? (
                <div className="muted">Запретных сочетаний не задано.</div>
              ) : (
                <table className="data-table">
                  <tbody>
                    {forbiddenPairs.map((pair) => (
                      <tr key={pair.id}>
                        <td className="mono cell-primary">
                          {pair.ingredient_a_code} × {pair.ingredient_b_code}
                        </td>
                        <td className="secondary">{pair.reason ?? "—"}</td>
                        <td className="num">
                          <button
                            type="button"
                            className="btn-ghost btn-xs"
                            onClick={() => void handleDeletePair(pair.id)}
                          >
                            Удал.
                          </button>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              )}
            </div>
          </section>

          <details className="surface">
            <summary className="disclosure-summary">
              <span>Групповые ограничения суммы ({groupConstraints.length})</span>
              <span className="muted">Настроить</span>
            </summary>
            <div className="surface-body stack-sm">
              {ingredients.length > 0 && (
                <form className="stack-sm" onSubmit={(e) => void handleAddGroup(e)}>
                  <div className="form-grid-3">
                    <input
                      type="text"
                      className="input input-sm"
                      placeholder="Название группы (например, Эластомеры)"
                      value={groupName}
                      onChange={(e) => setGroupName(e.target.value)}
                    />
                    <input
                      type="text"
                      className="input input-sm mono"
                      placeholder="Мин сумма, %"
                      value={groupMin}
                      onChange={(e) => setGroupMin(e.target.value)}
                    />
                    <input
                      type="text"
                      className="input input-sm mono"
                      placeholder="Макс сумма, %"
                      value={groupMax}
                      onChange={(e) => setGroupMax(e.target.value)}
                    />
                  </div>
                  <div className="inline-row">
                    {ingredients.map((ing) => {
                      const checked = groupSelectedIds.includes(ing.id);
                      return (
                        <label key={ing.id} className="checkbox-row">
                          <input
                            type="checkbox"
                            checked={checked}
                            onChange={(e) => {
                              if (e.target.checked) {
                                setGroupSelectedIds((prev) => [...prev, ing.id]);
                              } else {
                                setGroupSelectedIds((prev) =>
                                  prev.filter((id) => id !== ing.id),
                                );
                              }
                            }}
                          />
                          <span className="mono">{ing.canonical_code}</span>
                        </label>
                      );
                    })}
                  </div>
                  <div>
                    <button
                      type="submit"
                      className="btn-secondary btn-sm"
                      disabled={savingGroup}
                    >
                      Добавить группу
                    </button>
                  </div>
                </form>
              )}

              {groupConstraints.length > 0 && (
                <table className="data-table">
                  <tbody>
                    {groupConstraints.map((g) => (
                      <tr key={g.id}>
                        <td className="cell-primary">{g.name}</td>
                        <td className="mono secondary">
                          {g.ingredient_ids
                            .map((id) => ingredientCodeMap.get(id) ?? id.slice(0, 6))
                            .join(", ")}
                        </td>
                        <td className="num mono">
                          {formatNum(g.min_sum_pct, 1)}–{formatNum(g.max_sum_pct, 1)}%
                        </td>
                        <td className="num">
                          <button
                            type="button"
                            className="btn-ghost btn-xs"
                            onClick={() => void handleDeleteGroup(g.id)}
                          >
                            Удал.
                          </button>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              )}
            </div>
          </details>

          <section className="surface" aria-label="Соотношения компонентов">
            <div className="surface-header">
              <h3>Соотношения компонентов (A / B) ({ratioConstraints.length})</h3>
            </div>
            <div className="surface-body stack-sm">
              {ingredients.length >= 2 && (
                <form className="stack-sm" onSubmit={(e) => void handleAddRatio(e)}>
                  <div className="inline-row">
                    <select
                      aria-label="Числитель A"
                      className="select select-sm"
                      style={{ width: 150 }}
                      value={ratioNumId}
                      onChange={(e) => setRatioNumId(e.target.value)}
                    >
                      <option value="">Числитель A…</option>
                      {ingredients.map((i) => (
                        <option key={i.id} value={i.id}>
                          {i.canonical_code}
                        </option>
                      ))}
                    </select>
                    <span className="muted">/</span>
                    <select
                      aria-label="Знаменатель B"
                      className="select select-sm"
                      style={{ width: 150 }}
                      value={ratioDenId}
                      onChange={(e) => setRatioDenId(e.target.value)}
                    >
                      <option value="">Знаменатель B…</option>
                      {ingredients.map((i) => (
                        <option key={i.id} value={i.id}>
                          {i.canonical_code}
                        </option>
                      ))}
                    </select>
                    <input
                      type="text"
                      className="input input-sm mono"
                      style={{ width: 82 }}
                      placeholder="Мин (0.4)"
                      aria-label="Минимальное отношение A к B"
                      value={ratioMin}
                      onChange={(e) => setRatioMin(e.target.value)}
                    />
                    <span className="muted">–</span>
                    <input
                      type="text"
                      className="input input-sm mono"
                      style={{ width: 82 }}
                      placeholder="Макс (1.2)"
                      aria-label="Максимальное отношение A к B"
                      value={ratioMax}
                      onChange={(e) => setRatioMax(e.target.value)}
                    />
                    <input
                      type="text"
                      className="input input-sm"
                      style={{ flex: 1, minWidth: 120 }}
                      placeholder="Название (необяз.)"
                      value={ratioName}
                      onChange={(e) => setRatioName(e.target.value)}
                    />
                    <button
                      type="submit"
                      className="btn-secondary btn-sm"
                      disabled={savingRatio}
                    >
                      Добавить
                    </button>
                  </div>
                </form>
              )}

              {ratioConstraints.length === 0 ? (
                <div className="muted">
                  Ограничений на соотношения (например, В/Ц или отвердитель/смола) не задано.
                </div>
              ) : (
                <table className="data-table">
                  <tbody>
                    {ratioConstraints.map((rc) => {
                      const rangeStr =
                        rc.min_ratio !== null && rc.max_ratio !== null
                          ? `${formatNum(rc.min_ratio, 2)}–${formatNum(rc.max_ratio, 2)}`
                          : rc.min_ratio !== null
                            ? `≥ ${formatNum(rc.min_ratio, 2)}`
                            : rc.max_ratio !== null
                              ? `≤ ${formatNum(rc.max_ratio, 2)}`
                              : "—";
                      return (
                        <tr key={rc.id}>
                          <td className="cell-primary">{rc.name}</td>
                          <td className="mono secondary nowrap">
                            {rc.numerator_code} / {rc.denominator_code}
                          </td>
                          <td className="num mono nowrap">{rangeStr}</td>
                          <td className="num">
                            <button
                              type="button"
                              className="btn-ghost btn-xs"
                              onClick={() => void handleDeleteRatio(rc.id)}
                            >
                              Удал.
                            </button>
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              )}
            </div>
          </section>
        </div>

        {/* RIGHT PANE (40%): GOST / TU Target Specs */}
        <section className="surface" aria-label="Целевые показатели ГОСТ и ТУ">
          <div className="surface-header">
            <h2>Допуски ГОСТ/ТУ ({targets.length})</h2>
            <button
              type="button"
              className="btn-primary btn-sm"
              onClick={() => setShowAddTarget((prev) => !prev)}
            >
              + Показатель
            </button>
          </div>

          {showAddTarget && (
            <form
              className="surface-body"
              style={{ borderBottom: "1px solid var(--border-hairline)" }}
              onSubmit={(e) => void handleCreateTarget(e)}
            >
              <div className="stack-sm">
                <div className="form-grid-2">
                  <div className="field">
                    <label className="field-label">Показатель</label>
                    <input
                      type="text"
                      className="input input-sm"
                      placeholder="Прочность при изгибе"
                      value={newTarget.property_name}
                      onChange={(e) =>
                        setNewTarget({ ...newTarget, property_name: e.target.value })
                      }
                      required
                    />
                  </div>
                  <div className="field">
                    <label className="field-label">Ед. изм.</label>
                    <input
                      type="text"
                      className="input input-sm"
                      placeholder="МПа"
                      value={newTarget.unit}
                      onChange={(e) =>
                        setNewTarget({ ...newTarget, unit: e.target.value })
                      }
                    />
                  </div>
                </div>
                <div className="form-grid-3">
                  <div className="field">
                    <label className="field-label">Направление</label>
                    <select
                      className="select select-sm"
                      value={newTarget.direction}
                      onChange={(e) =>
                        setNewTarget({
                          ...newTarget,
                          direction: e.target.value as TargetDirection,
                        })
                      }
                    >
                      <option value="maximize">Максимум</option>
                      <option value="minimize">Минимум</option>
                      <option value="target_range">Диапазон</option>
                    </select>
                  </div>
                  <div className="field">
                    <label className="field-label">Мин</label>
                    <input
                      type="text"
                      className="input input-sm mono"
                      value={newTarget.min_limit}
                      onChange={(e) =>
                        setNewTarget({ ...newTarget, min_limit: e.target.value })
                      }
                    />
                  </div>
                  <div className="field">
                    <label className="field-label">Макс</label>
                    <input
                      type="text"
                      className="input input-sm mono"
                      value={newTarget.max_limit}
                      onChange={(e) =>
                        setNewTarget({ ...newTarget, max_limit: e.target.value })
                      }
                    />
                  </div>
                </div>
                <div className="inline-row" style={{ justifyContent: "flex-end" }}>
                  <button
                    type="button"
                    className="btn-ghost btn-sm"
                    onClick={() => setShowAddTarget(false)}
                  >
                    Отмена
                  </button>
                  <button
                    type="submit"
                    className="btn-primary btn-sm"
                    disabled={savingTarget}
                  >
                    Добавить
                  </button>
                </div>
              </div>
            </form>
          )}

          {loading ? (
            <div className="empty-block">
              <p>Загрузка допусков…</p>
            </div>
          ) : targets.length === 0 ? (
            <div className="empty-block">
              <p>
                Целевые требования ГОСТ/ТУ не заданы. Добавьте показатели, по которым
                будет оцениваться качество рецептур.
              </p>
              <button
                type="button"
                className="btn-primary btn-sm"
                onClick={() => setShowAddTarget(true)}
              >
                + Показатель
              </button>
            </div>
          ) : (
            <div className="table-scroll">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Показатель</th>
                    <th>Режим</th>
                    <th className="num">Допуск</th>
                    <th className="num">Действия</th>
                  </tr>
                </thead>
                <tbody>
                  {targets.map((spec) => {
                    const isEditing =
                      editingTargetId === spec.id && editTargetDraft !== null;
                    if (isEditing && editTargetDraft !== null) {
                      return (
                        <tr key={spec.id}>
                          <td>
                            <div className="cell-primary">{spec.property_name}</div>
                            <input
                              type="text"
                              className="input input-sm"
                              style={{ marginTop: 4 }}
                              placeholder="Ед. изм."
                              value={editTargetDraft.unit}
                              onChange={(e) =>
                                setEditTargetDraft({
                                  ...editTargetDraft,
                                  unit: e.target.value,
                                })
                              }
                            />
                          </td>
                          <td>
                            <select
                              className="select select-sm"
                              value={editTargetDraft.direction}
                              onChange={(e) =>
                                setEditTargetDraft({
                                  ...editTargetDraft,
                                  direction: e.target.value as TargetDirection,
                                })
                              }
                            >
                              <option value="maximize">Максимум</option>
                              <option value="minimize">Минимум</option>
                              <option value="target_range">Диапазон</option>
                            </select>
                          </td>
                          <td className="num">
                            <div className="inline-row" style={{ flexWrap: "nowrap", justifyContent: "flex-end", gap: 4 }}>
                              <input
                                type="text"
                                className="input input-sm mono"
                                style={{ width: 58 }}
                                placeholder="мин"
                                value={editTargetDraft.min_limit}
                                onChange={(e) =>
                                  setEditTargetDraft({
                                    ...editTargetDraft,
                                    min_limit: e.target.value,
                                  })
                                }
                              />
                              <span>–</span>
                              <input
                                type="text"
                                className="input input-sm mono"
                                style={{ width: 58 }}
                                placeholder="макс"
                                value={editTargetDraft.max_limit}
                                onChange={(e) =>
                                  setEditTargetDraft({
                                    ...editTargetDraft,
                                    max_limit: e.target.value,
                                  })
                                }
                              />
                            </div>
                          </td>
                          <td className="num">
                            <div className="row-actions">
                              <button
                                type="button"
                                className="btn-primary btn-xs"
                                disabled={savingTarget}
                                onClick={() => void handleSaveTarget(spec.id)}
                              >
                                ОK
                              </button>
                              <button
                                type="button"
                                className="btn-ghost btn-xs"
                                onClick={() => {
                                  setEditingTargetId(null);
                                  setEditTargetDraft(null);
                                }}
                              >
                                ×
                              </button>
                            </div>
                          </td>
                        </tr>
                      );
                    }

                    const limitStr =
                      spec.min_limit !== null && spec.max_limit !== null
                        ? `${formatNum(spec.min_limit, 2)}–${formatNum(spec.max_limit, 2)}`
                        : spec.min_limit !== null
                          ? `≥ ${formatNum(spec.min_limit, 2)}`
                          : spec.max_limit !== null
                            ? `≤ ${formatNum(spec.max_limit, 2)}`
                            : "—";

                    return (
                      <tr key={spec.id}>
                        <td>
                          <div className="cell-primary">{spec.property_name}</div>
                          {spec.unit && !propertyContainsUnit(spec.property_name, spec.unit) && (
                            <div className="cell-sub">{spec.unit}</div>
                          )}
                        </td>
                        <td className="secondary">
                          {formatTargetDirection(spec.direction)}
                        </td>
                        <td className="num mono">{limitStr}</td>
                        <td className="num">
                          <div className="row-actions">
                            <button
                              type="button"
                              className="btn-ghost btn-xs"
                              onClick={() => startEditTarget(spec)}
                            >
                              Изм.
                            </button>
                            <button
                              type="button"
                              className="btn-ghost btn-xs"
                              onClick={() => void handleDeleteTarget(spec.id)}
                            >
                              Удал.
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
      </div>
    </div>
  );
}
