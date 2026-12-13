import { useCallback, useEffect, useRef, useState } from "react";
import type { ChangeEvent, FormEvent } from "react";
import { ApiError, apiClient } from "../api/client";
import type {
  ForbiddenPairOut,
  GroupConstraintOut,
  IngredientOut,
  ProjectOut,
  TargetDirection,
  TargetSpecOut,
} from "../api/types";

interface MaterialsEditorPageProps {
  project: ProjectOut;
}

type MaterialsTab = "ingredients" | "forbidden" | "groups" | "targets";

interface IngredientDraft {
  canonical_code: string;
  canonical_name: string;
  category: string;
  price_rub_per_kg: string;
  min_pct: string;
  max_pct: string;
  is_import_replaced: boolean;
  synonyms_text: string;
  dirty: boolean;
}

interface TargetDraft {
  property_name: string;
  unit: string;
  min_limit: string;
  max_limit: string;
  direction: TargetDirection;
  is_cost_target: boolean;
  dirty: boolean;
}

const DIRECTION_OPTIONS: readonly { value: TargetDirection; label: string }[] = [
  { value: "maximize", label: "Максимизировать (↑)" },
  { value: "minimize", label: "Минимизировать (↓)" },
  { value: "target_range", label: "Удержать в допуске [min; max]" },
];

function parseSynonyms(text: string): string[] {
  return text
    .split(/[;,]/)
    .map((s) => s.trim())
    .filter((s) => s.length > 0);
}

function parseRequiredFloat(text: string): number | null {
  const trimmed = text.trim();
  if (!trimmed) {
    return null;
  }
  const value = Number(trimmed.replace(/\s+/g, "").replace(",", "."));
  return Number.isNaN(value) || !Number.isFinite(value) ? null : value;
}

function parseOptionalFloat(text: string): { value: number | null; valid: boolean } {
  const trimmed = text.trim();
  if (!trimmed) {
    return { value: null, valid: true };
  }
  const value = Number(trimmed.replace(/\s+/g, "").replace(",", "."));
  if (Number.isNaN(value) || !Number.isFinite(value)) {
    return { value: null, valid: false };
  }
  return { value, valid: true };
}

function toIngredientDraft(ing: IngredientOut): IngredientDraft {
  return {
    canonical_code: ing.canonical_code,
    canonical_name: ing.canonical_name,
    category: ing.category ?? "",
    price_rub_per_kg: String(ing.price_rub_per_kg),
    min_pct: String(ing.min_pct),
    max_pct: String(ing.max_pct),
    is_import_replaced: ing.is_import_replaced,
    synonyms_text: ing.synonyms.join("; "),
    dirty: false,
  };
}

function toTargetDraft(target: TargetSpecOut): TargetDraft {
  return {
    property_name: target.property_name,
    unit: target.unit ?? "",
    min_limit: target.min_limit !== null ? String(target.min_limit) : "",
    max_limit: target.max_limit !== null ? String(target.max_limit) : "",
    direction: target.direction,
    is_cost_target: target.is_cost_target,
    dirty: false,
  };
}

export function MaterialsEditorPage({ project }: MaterialsEditorPageProps) {
  const csvInputRef = useRef<HTMLInputElement | null>(null);

  const [activeTab, setActiveTab] = useState<MaterialsTab>("ingredients");
  const [loading, setLoading] = useState<boolean>(true);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [infoMessage, setInfoMessage] = useState<string | null>(null);

  const [ingredients, setIngredients] = useState<IngredientOut[]>([]);
  const [ingredientDrafts, setIngredientDrafts] = useState<Record<string, IngredientDraft>>({});
  const [savingIngIds, setSavingIngIds] = useState<Record<string, boolean>>({});
  const [importingCsv, setImportingCsv] = useState<boolean>(false);

  const [forbiddenPairs, setForbiddenPairs] = useState<ForbiddenPairOut[]>([]);
  const [groupConstraints, setGroupConstraints] = useState<GroupConstraintOut[]>([]);

  const [targets, setTargets] = useState<TargetSpecOut[]>([]);
  const [targetDrafts, setTargetDrafts] = useState<Record<string, TargetDraft>>({});
  const [savingTargetIds, setSavingTargetIds] = useState<Record<string, boolean>>({});

  // New ingredient form state
  const [newCode, setNewCode] = useState<string>("");
  const [newName, setNewName] = useState<string>("");
  const [newCategory, setNewCategory] = useState<string>("");
  const [newPrice, setNewPrice] = useState<string>("0");
  const [newMinPct, setNewMinPct] = useState<string>("0");
  const [newMaxPct, setNewMaxPct] = useState<string>("100");
  const [newImportReplaced, setNewImportReplaced] = useState<boolean>(false);
  const [newSynonyms, setNewSynonyms] = useState<string>("");
  const [addingIngredient, setAddingIngredient] = useState<boolean>(false);

  // New forbidden pair state
  const [pairAId, setPairAId] = useState<string>("");
  const [pairBId, setPairBId] = useState<string>("");
  const [pairReason, setPairReason] = useState<string>("");
  const [addingPair, setAddingPair] = useState<boolean>(false);

  // New group constraint state
  const [groupName, setGroupName] = useState<string>("");
  const [groupCategory, setGroupCategory] = useState<string>("");
  const [groupSelectedIds, setGroupSelectedIds] = useState<string[]>([]);
  const [groupMinSum, setGroupMinSum] = useState<string>("0");
  const [groupMaxSum, setGroupMaxSum] = useState<string>("100");
  const [addingGroup, setAddingGroup] = useState<boolean>(false);

  // New target spec state
  const [newTargetProp, setNewTargetProp] = useState<string>("");
  const [newTargetUnit, setNewTargetUnit] = useState<string>("");
  const [newTargetMin, setNewTargetMin] = useState<string>("");
  const [newTargetMax, setNewTargetMax] = useState<string>("");
  const [newTargetDir, setNewTargetDir] = useState<TargetDirection>("maximize");
  const [newTargetCost, setNewTargetCost] = useState<boolean>(false);
  const [addingTarget, setAddingTarget] = useState<boolean>(false);

  const syncIngredientState = useCallback((list: IngredientOut[]): void => {
    setIngredients(list);
    const drafts: Record<string, IngredientDraft> = {};
    for (const item of list) {
      drafts[item.id] = toIngredientDraft(item);
    }
    setIngredientDrafts(drafts);
  }, []);

  const syncTargetState = useCallback((list: TargetSpecOut[]): void => {
    setTargets(list);
    const drafts: Record<string, TargetDraft> = {};
    for (const item of list) {
      drafts[item.id] = toTargetDraft(item);
    }
    setTargetDrafts(drafts);
  }, []);

  const loadAll = useCallback(async (): Promise<void> => {
    setLoading(true);
    try {
      const [ingList, pairsList, groupsList, targetsList] = await Promise.all([
        apiClient.listIngredients(project.id),
        apiClient.listForbiddenPairs(project.id),
        apiClient.listGroupConstraints(project.id),
        apiClient.listTargets(project.id),
      ]);
      syncIngredientState(ingList);
      setForbiddenPairs(pairsList);
      setGroupConstraints(groupsList);
      syncTargetState(targetsList);
    } catch (err: unknown) {
      if (err instanceof ApiError) {
        setErrorMessage(err.detail);
      } else {
        setErrorMessage("Не удалось загрузить справочник сырья и ограничений.");
      }
    } finally {
      setLoading(false);
    }
  }, [project.id, syncIngredientState, syncTargetState]);

  useEffect(() => {
    setErrorMessage(null);
    setInfoMessage(null);
    void loadAll();
  }, [project.id, loadAll]);

  async function handleCsvImport(event: ChangeEvent<HTMLInputElement>): Promise<void> {
    const file = event.target.files?.[0];
    event.target.value = "";
    if (!file) {
      return;
    }

    setErrorMessage(null);
    setInfoMessage(null);
    setImportingCsv(true);
    try {
      const res = await apiClient.importIngredientsCsv(project.id, file);
      syncIngredientState(res.ingredients);
      const pairs = await apiClient.listForbiddenPairs(project.id);
      setForbiddenPairs(pairs);
      setInfoMessage(
        `Импорт CSV завершён: сырья — ${res.imported_ingredients}, синонимов — ${res.imported_synonyms}, запрещённых пар — ${res.imported_forbidden_pairs}.`,
      );
    } catch (err: unknown) {
      if (err instanceof ApiError) {
        setErrorMessage(err.detail);
      } else {
        setErrorMessage("Ошибка при импорте прайс-листа CSV.");
      }
    } finally {
      setImportingCsv(false);
    }
  }

  function updateIngredientDraftField<K extends keyof IngredientDraft>(
    ingredientId: string,
    field: K,
    value: IngredientDraft[K],
  ): void {
    setIngredientDrafts((prev) => {
      const current = prev[ingredientId];
      if (!current) {
        return prev;
      }
      return {
        ...prev,
        [ingredientId]: {
          ...current,
          [field]: value,
          dirty: true,
        },
      };
    });
  }

  async function handleSaveIngredient(ingredientId: string): Promise<void> {
    const draft = ingredientDrafts[ingredientId];
    if (!draft) {
      return;
    }

    const price = parseRequiredFloat(draft.price_rub_per_kg);
    const minPct = parseRequiredFloat(draft.min_pct);
    const maxPct = parseRequiredFloat(draft.max_pct);
    if (price === null || price < 0) {
      setErrorMessage("Цена сырья должна быть неотрицательным числом.");
      return;
    }
    if (
      minPct === null ||
      maxPct === null ||
      minPct < 0 ||
      maxPct > 100 ||
      minPct > maxPct
    ) {
      setErrorMessage("Должно выполняться 0 ≤ min% ≤ max% ≤ 100.");
      return;
    }

    setErrorMessage(null);
    setSavingIngIds((prev) => ({ ...prev, [ingredientId]: true }));
    try {
      const updated = await apiClient.updateIngredient(project.id, ingredientId, {
        canonical_code: draft.canonical_code.trim(),
        canonical_name: draft.canonical_name.trim(),
        category: draft.category.trim().length > 0 ? draft.category.trim() : null,
        price_rub_per_kg: price,
        min_pct: minPct,
        max_pct: maxPct,
        is_import_replaced: draft.is_import_replaced,
        synonyms: parseSynonyms(draft.synonyms_text),
      });
      setIngredients((prev) =>
        prev.map((item) => (item.id === updated.id ? updated : item)),
      );
      setIngredientDrafts((prev) => ({
        ...prev,
        [updated.id]: toIngredientDraft(updated),
      }));
      setInfoMessage(`Сырьё ${updated.canonical_code} сохранено.`);
    } catch (err: unknown) {
      if (err instanceof ApiError) {
        setErrorMessage(err.detail);
      } else {
        setErrorMessage("Ошибка сохранения параметров сырья.");
      }
    } finally {
      setSavingIngIds((prev) => ({ ...prev, [ingredientId]: false }));
    }
  }

  async function handleDeleteIngredient(ing: IngredientOut): Promise<void> {
    setErrorMessage(null);
    setSavingIngIds((prev) => ({ ...prev, [ing.id]: true }));
    try {
      await apiClient.deleteIngredient(project.id, ing.id);
      setIngredients((prev) => prev.filter((item) => item.id !== ing.id));
      setIngredientDrafts((prev) => {
        const next = { ...prev };
        delete next[ing.id];
        return next;
      });
      setInfoMessage(`Сырьё ${ing.canonical_code} удалено.`);
    } catch (err: unknown) {
      if (err instanceof ApiError) {
        setErrorMessage(err.detail);
      } else {
        setErrorMessage("Не удалось удалить позицию сырья.");
      }
    } finally {
      setSavingIngIds((prev) => ({ ...prev, [ing.id]: false }));
    }
  }

  async function handleAddIngredient(event: FormEvent<HTMLFormElement>): Promise<void> {
    event.preventDefault();
    setErrorMessage(null);
    setInfoMessage(null);

    if (!newCode.trim() || !newName.trim()) {
      setErrorMessage("Укажите канонический код и наименование сырья.");
      return;
    }

    const price = parseRequiredFloat(newPrice);
    const minPct = parseRequiredFloat(newMinPct);
    const maxPct = parseRequiredFloat(newMaxPct);
    if (price === null || price < 0) {
      setErrorMessage("Цена сырья должна быть неотрицательным числом.");
      return;
    }
    if (
      minPct === null ||
      maxPct === null ||
      minPct < 0 ||
      maxPct > 100 ||
      minPct > maxPct
    ) {
      setErrorMessage("Должно выполняться 0 ≤ min% ≤ max% ≤ 100.");
      return;
    }

    setAddingIngredient(true);
    try {
      const created = await apiClient.createIngredient(project.id, {
        canonical_code: newCode.trim(),
        canonical_name: newName.trim(),
        category: newCategory.trim().length > 0 ? newCategory.trim() : null,
        price_rub_per_kg: price,
        min_pct: minPct,
        max_pct: maxPct,
        is_import_replaced: newImportReplaced,
        synonyms: parseSynonyms(newSynonyms),
      });
      setIngredients((prev) => [...prev, created]);
      setIngredientDrafts((prev) => ({
        ...prev,
        [created.id]: toIngredientDraft(created),
      }));
      setNewCode("");
      setNewName("");
      setNewCategory("");
      setNewPrice("0");
      setNewMinPct("0");
      setNewMaxPct("100");
      setNewImportReplaced(false);
      setNewSynonyms("");
      setInfoMessage(`Добавлено сырьё ${created.canonical_code}.`);
    } catch (err: unknown) {
      if (err instanceof ApiError) {
        setErrorMessage(err.detail);
      } else {
        setErrorMessage("Не удалось добавить сырьё.");
      }
    } finally {
      setAddingIngredient(false);
    }
  }

  async function handleAddForbiddenPair(event: FormEvent<HTMLFormElement>): Promise<void> {
    event.preventDefault();
    setErrorMessage(null);
    setInfoMessage(null);

    if (!pairAId || !pairBId) {
      setErrorMessage("Выберите оба компонента запрещённой пары.");
      return;
    }
    if (pairAId === pairBId) {
      setErrorMessage("Компоненты пары должны быть разными.");
      return;
    }

    setAddingPair(true);
    try {
      const created = await apiClient.createForbiddenPair(project.id, {
        ingredient_a_id: pairAId,
        ingredient_b_id: pairBId,
        reason: pairReason.trim().length > 0 ? pairReason.trim() : null,
      });
      setForbiddenPairs((prev) => [...prev, created]);
      setPairAId("");
      setPairBId("");
      setPairReason("");
      setInfoMessage(
        `Добавлена запрещённая пара ${created.ingredient_a_code} × ${created.ingredient_b_code}.`,
      );
    } catch (err: unknown) {
      if (err instanceof ApiError) {
        setErrorMessage(err.detail);
      } else {
        setErrorMessage("Не удалось создать запрещённую пару.");
      }
    } finally {
      setAddingPair(false);
    }
  }

  async function handleDeleteForbiddenPair(pairId: string): Promise<void> {
    setErrorMessage(null);
    try {
      await apiClient.deleteForbiddenPair(project.id, pairId);
      setForbiddenPairs((prev) => prev.filter((p) => p.id !== pairId));
    } catch (err: unknown) {
      if (err instanceof ApiError) {
        setErrorMessage(err.detail);
      } else {
        setErrorMessage("Не удалось удалить запрещённую пару.");
      }
    }
  }

  function toggleGroupIngredient(ingredientId: string): void {
    setGroupSelectedIds((prev) =>
      prev.includes(ingredientId)
        ? prev.filter((id) => id !== ingredientId)
        : [...prev, ingredientId],
    );
  }

  async function handleAddGroupConstraint(event: FormEvent<HTMLFormElement>): Promise<void> {
    event.preventDefault();
    setErrorMessage(null);
    setInfoMessage(null);

    if (!groupName.trim()) {
      setErrorMessage("Укажите название группового ограничения.");
      return;
    }
    const trimmedCategory = groupCategory.trim();
    if (trimmedCategory.length === 0 && groupSelectedIds.length === 0) {
      setErrorMessage(
        "Укажите категорию сырья или выберите хотя бы один компонент группы.",
      );
      return;
    }
    const minSum = parseRequiredFloat(groupMinSum);
    const maxSum = parseRequiredFloat(groupMaxSum);
    if (
      minSum === null ||
      maxSum === null ||
      minSum < 0 ||
      maxSum > 100 ||
      minSum > maxSum
    ) {
      setErrorMessage("Должно выполняться 0 ≤ min сумма % ≤ max сумма % ≤ 100.");
      return;
    }

    setAddingGroup(true);
    try {
      const created = await apiClient.createGroupConstraint(project.id, {
        name: groupName.trim(),
        category: trimmedCategory.length > 0 ? trimmedCategory : null,
        ingredient_ids: groupSelectedIds,
        min_sum_pct: minSum,
        max_sum_pct: maxSum,
      });
      setGroupConstraints((prev) => [...prev, created]);
      setGroupName("");
      setGroupCategory("");
      setGroupSelectedIds([]);
      setGroupMinSum("0");
      setGroupMaxSum("100");
      setInfoMessage(`Добавлено групповое ограничение «${created.name}».`);
    } catch (err: unknown) {
      if (err instanceof ApiError) {
        setErrorMessage(err.detail);
      } else {
        setErrorMessage("Не удалось создать групповое ограничение.");
      }
    } finally {
      setAddingGroup(false);
    }
  }

  async function handleDeleteGroupConstraint(groupId: string): Promise<void> {
    setErrorMessage(null);
    try {
      await apiClient.deleteGroupConstraint(project.id, groupId);
      setGroupConstraints((prev) => prev.filter((g) => g.id !== groupId));
    } catch (err: unknown) {
      if (err instanceof ApiError) {
        setErrorMessage(err.detail);
      } else {
        setErrorMessage("Не удалось удалить групповое ограничение.");
      }
    }
  }

  function updateTargetDraftField<K extends keyof TargetDraft>(
    targetId: string,
    field: K,
    value: TargetDraft[K],
  ): void {
    setTargetDrafts((prev) => {
      const current = prev[targetId];
      if (!current) {
        return prev;
      }
      return {
        ...prev,
        [targetId]: {
          ...current,
          [field]: value,
          dirty: true,
        },
      };
    });
  }

  async function handleAddTarget(event: FormEvent<HTMLFormElement>): Promise<void> {
    event.preventDefault();
    setErrorMessage(null);
    setInfoMessage(null);

    if (!newTargetProp.trim()) {
      setErrorMessage("Укажите наименование целевого свойства ГОСТ/ТУ.");
      return;
    }

    const minParsed = parseOptionalFloat(newTargetMin);
    const maxParsed = parseOptionalFloat(newTargetMax);
    if (!minParsed.valid || !maxParsed.valid) {
      setErrorMessage("Границы допуска min/max должны быть корректными числами.");
      return;
    }
    if (
      minParsed.value !== null &&
      maxParsed.value !== null &&
      minParsed.value > maxParsed.value
    ) {
      setErrorMessage("Минимальный допуск не может превышать максимальный.");
      return;
    }

    setAddingTarget(true);
    try {
      const created = await apiClient.createTarget(project.id, {
        property_name: newTargetProp.trim(),
        unit: newTargetUnit.trim().length > 0 ? newTargetUnit.trim() : null,
        min_limit: minParsed.value,
        max_limit: maxParsed.value,
        direction: newTargetDir,
        is_cost_target: newTargetCost,
      });
      setTargets((prev) => [...prev, created]);
      setTargetDrafts((prev) => ({
        ...prev,
        [created.id]: toTargetDraft(created),
      }));
      setNewTargetProp("");
      setNewTargetUnit("");
      setNewTargetMin("");
      setNewTargetMax("");
      setNewTargetDir("maximize");
      setNewTargetCost(false);
      setInfoMessage(`Добавлен целевой допуск «${created.property_name}».`);
    } catch (err: unknown) {
      if (err instanceof ApiError) {
        setErrorMessage(err.detail);
      } else {
        setErrorMessage("Не удалось добавить целевой допуск.");
      }
    } finally {
      setAddingTarget(false);
    }
  }

  async function handleSaveTarget(targetId: string): Promise<void> {
    const draft = targetDrafts[targetId];
    if (!draft) {
      return;
    }

    if (!draft.property_name.trim()) {
      setErrorMessage("Укажите наименование целевого свойства ГОСТ/ТУ.");
      return;
    }

    const minParsed = parseOptionalFloat(draft.min_limit);
    const maxParsed = parseOptionalFloat(draft.max_limit);
    if (!minParsed.valid || !maxParsed.valid) {
      setErrorMessage("Границы допуска min/max должны быть корректными числами.");
      return;
    }
    if (
      minParsed.value !== null &&
      maxParsed.value !== null &&
      minParsed.value > maxParsed.value
    ) {
      setErrorMessage("Минимальный допуск не может превышать максимальный.");
      return;
    }

    setErrorMessage(null);
    setSavingTargetIds((prev) => ({ ...prev, [targetId]: true }));
    try {
      const updated = await apiClient.updateTarget(project.id, targetId, {
        property_name: draft.property_name.trim(),
        unit: draft.unit.trim().length > 0 ? draft.unit.trim() : null,
        min_limit: minParsed.value,
        max_limit: maxParsed.value,
        direction: draft.direction,
        is_cost_target: draft.is_cost_target,
      });
      setTargets((prev) => prev.map((t) => (t.id === updated.id ? updated : t)));
      setTargetDrafts((prev) => ({
        ...prev,
        [updated.id]: toTargetDraft(updated),
      }));
      setInfoMessage(`Допуск «${updated.property_name}» обновлён.`);
    } catch (err: unknown) {
      if (err instanceof ApiError) {
        setErrorMessage(err.detail);
      } else {
        setErrorMessage("Ошибка сохранения целевого допуска.");
      }
    } finally {
      setSavingTargetIds((prev) => ({ ...prev, [targetId]: false }));
    }
  }

  async function handleDeleteTarget(targetId: string): Promise<void> {
    setErrorMessage(null);
    try {
      await apiClient.deleteTarget(project.id, targetId);
      setTargets((prev) => prev.filter((t) => t.id !== targetId));
      setTargetDrafts((prev) => {
        const next = { ...prev };
        delete next[targetId];
        return next;
      });
    } catch (err: unknown) {
      if (err instanceof ApiError) {
        setErrorMessage(err.detail);
      } else {
        setErrorMessage("Не удалось удалить целевой допуск.");
      }
    }
  }

  function resolveIngredientCodes(ids: string[]): string {
    if (ids.length === 0) {
      return "—";
    }
    return ids
      .map((id) => ingredients.find((i) => i.id === id)?.canonical_code ?? id.slice(0, 6))
      .join(", ");
  }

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

      <div className="tabs-bar" role="tablist" aria-label="Разделы справочника">
        <button
          type="button"
          role="tab"
          aria-selected={activeTab === "ingredients"}
          className={`tab-btn ${activeTab === "ingredients" ? "is-active" : ""}`}
          onClick={() => setActiveTab("ingredients")}
        >
          Сырьё и прайс-лист ({ingredients.length})
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={activeTab === "forbidden"}
          className={`tab-btn ${activeTab === "forbidden" ? "is-active" : ""}`}
          onClick={() => setActiveTab("forbidden")}
        >
          Запрещённые пары ({forbiddenPairs.length})
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={activeTab === "groups"}
          className={`tab-btn ${activeTab === "groups" ? "is-active" : ""}`}
          onClick={() => setActiveTab("groups")}
        >
          Групповые ограничения ({groupConstraints.length})
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={activeTab === "targets"}
          className={`tab-btn ${activeTab === "targets" ? "is-active" : ""}`}
          onClick={() => setActiveTab("targets")}
        >
          Целевые допуски ГОСТ/ТУ ({targets.length})
        </button>
      </div>

      {loading ? (
        <div className="panel">
          <div className="empty-state">Загрузка справочников проекта...</div>
        </div>
      ) : activeTab === "ingredients" ? (
        <>
          <section className="panel">
            <div className="panel-header">
              <div>
                <h2 className="panel-title">Справочник сырья, цен и границ дозировок</h2>
                <p className="panel-subtitle">
                  Поддерживается пакетный импорт из CSV (например, raw_prices_limits.csv с синонимами и запрещёнными парами)
                </p>
              </div>
              <div className="inline-actions">
                <input
                  ref={csvInputRef}
                  type="file"
                  accept=".csv"
                  style={{ display: "none" }}
                  onChange={(e) => void handleCsvImport(e)}
                />
                <button
                  type="button"
                  className="btn btn-primary"
                  disabled={importingCsv}
                  aria-busy={importingCsv}
                  onClick={() => csvInputRef.current?.click()}
                >
                  {importingCsv ? "Импорт CSV..." : "Импортировать CSV прайс-лист"}
                </button>
              </div>
            </div>

            <div className="panel-body">
              <form onSubmit={(e) => void handleAddIngredient(e)} noValidate>
                <div className="form-grid">
                  <div className="field">
                    <label htmlFor="ing-code" className="field-label">
                      Канонический код
                    </label>
                    <input
                      id="ing-code"
                      type="text"
                      className="input input-sm mono"
                      placeholder="PP_01030"
                      value={newCode}
                      onChange={(e) => setNewCode(e.target.value)}
                    />
                  </div>
                  <div className="field">
                    <label htmlFor="ing-name" className="field-label">
                      Наименование
                    </label>
                    <input
                      id="ing-name"
                      type="text"
                      className="input input-sm"
                      placeholder="Полипропилен ПП 01030"
                      value={newName}
                      onChange={(e) => setNewName(e.target.value)}
                    />
                  </div>
                  <div className="field">
                    <label htmlFor="ing-cat" className="field-label">
                      Категория
                    </label>
                    <input
                      id="ing-cat"
                      type="text"
                      className="input input-sm"
                      placeholder="База / Наполнитель"
                      value={newCategory}
                      onChange={(e) => setNewCategory(e.target.value)}
                    />
                  </div>
                  <div className="field">
                    <label htmlFor="ing-price" className="field-label">
                      Цена, ₽/кг
                    </label>
                    <input
                      id="ing-price"
                      type="number"
                      step="0.1"
                      min="0"
                      className="input input-sm input-num"
                      value={newPrice}
                      onChange={(e) => setNewPrice(e.target.value)}
                    />
                  </div>
                  <div className="field">
                    <label htmlFor="ing-min" className="field-label">
                      Min %
                    </label>
                    <input
                      id="ing-min"
                      type="number"
                      step="0.1"
                      min="0"
                      max="100"
                      className="input input-sm input-num"
                      value={newMinPct}
                      onChange={(e) => setNewMinPct(e.target.value)}
                    />
                  </div>
                  <div className="field">
                    <label htmlFor="ing-max" className="field-label">
                      Max %
                    </label>
                    <input
                      id="ing-max"
                      type="number"
                      step="0.1"
                      min="0"
                      max="100"
                      className="input input-sm input-num"
                      value={newMaxPct}
                      onChange={(e) => setNewMaxPct(e.target.value)}
                    />
                  </div>
                  <div className="field">
                    <label htmlFor="ing-syn" className="field-label">
                      Синонимы (через ;)
                    </label>
                    <input
                      id="ing-syn"
                      type="text"
                      className="input input-sm"
                      placeholder="ПП 01030; PP-01030"
                      value={newSynonyms}
                      onChange={(e) => setNewSynonyms(e.target.value)}
                    />
                  </div>
                  <div className="field">
                    <label className="checkbox-row" style={{ marginBottom: 4 }}>
                      <input
                        type="checkbox"
                        checked={newImportReplaced}
                        onChange={(e) => setNewImportReplaced(e.target.checked)}
                      />
                      <span>Ушедший импорт</span>
                    </label>
                    <button
                      type="submit"
                      className="btn btn-sm btn-primary"
                      disabled={addingIngredient}
                    >
                      {addingIngredient ? "Добавление..." : "Добавить сырьё"}
                    </button>
                  </div>
                </div>
              </form>
            </div>

            <div className="table-wrap">
              {ingredients.length === 0 ? (
                <div className="empty-state">
                  Справочник сырья пуст. Импортируйте CSV прайс-лист или добавьте компонент вручную.
                </div>
              ) : (
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Код</th>
                      <th>Наименование</th>
                      <th>Категория</th>
                      <th className="num">Цена, ₽/кг</th>
                      <th className="num">Min %</th>
                      <th className="num">Max %</th>
                      <th>Импорт</th>
                      <th>Синонимы (через ;)</th>
                      <th>Действия</th>
                    </tr>
                  </thead>
                  <tbody>
                    {ingredients.map((ing) => {
                      const draft = ingredientDrafts[ing.id] ?? toIngredientDraft(ing);
                      const isSaving = savingIngIds[ing.id] === true;
                      return (
                        <tr
                          key={ing.id}
                          className={draft.is_import_replaced ? "row-warning" : ""}
                        >
                          <td style={{ minWidth: 115 }}>
                            <input
                              type="text"
                              className="input input-sm mono"
                              value={draft.canonical_code}
                              onChange={(e) =>
                                updateIngredientDraftField(
                                  ing.id,
                                  "canonical_code",
                                  e.target.value,
                                )
                              }
                            />
                          </td>
                          <td style={{ minWidth: 190 }}>
                            <input
                              type="text"
                              className="input input-sm"
                              value={draft.canonical_name}
                              onChange={(e) =>
                                updateIngredientDraftField(
                                  ing.id,
                                  "canonical_name",
                                  e.target.value,
                                )
                              }
                            />
                          </td>
                          <td style={{ minWidth: 130 }}>
                            <input
                              type="text"
                              className="input input-sm"
                              value={draft.category}
                              onChange={(e) =>
                                updateIngredientDraftField(
                                  ing.id,
                                  "category",
                                  e.target.value,
                                )
                              }
                            />
                          </td>
                          <td style={{ width: 100 }}>
                            <input
                              type="number"
                              step="0.1"
                              min="0"
                              className="input input-sm input-num"
                              value={draft.price_rub_per_kg}
                              onChange={(e) =>
                                updateIngredientDraftField(
                                  ing.id,
                                  "price_rub_per_kg",
                                  e.target.value,
                                )
                              }
                            />
                          </td>
                          <td style={{ width: 82 }}>
                            <input
                              type="number"
                              step="0.1"
                              min="0"
                              max="100"
                              className="input input-sm input-num"
                              value={draft.min_pct}
                              onChange={(e) =>
                                updateIngredientDraftField(ing.id, "min_pct", e.target.value)
                              }
                            />
                          </td>
                          <td style={{ width: 82 }}>
                            <input
                              type="number"
                              step="0.1"
                              min="0"
                              max="100"
                              className="input input-sm input-num"
                              value={draft.max_pct}
                              onChange={(e) =>
                                updateIngredientDraftField(ing.id, "max_pct", e.target.value)
                              }
                            />
                          </td>
                          <td>
                            <label className="checkbox-row">
                              <input
                                type="checkbox"
                                checked={draft.is_import_replaced}
                                onChange={(e) =>
                                  updateIngredientDraftField(
                                    ing.id,
                                    "is_import_replaced",
                                    e.target.checked,
                                  )
                                }
                              />
                              <span style={{ fontSize: 12 }}>
                                {draft.is_import_replaced ? "Замена" : "Доступно"}
                              </span>
                            </label>
                          </td>
                          <td style={{ minWidth: 210 }}>
                            <input
                              type="text"
                              className="input input-sm"
                              value={draft.synonyms_text}
                              onChange={(e) =>
                                updateIngredientDraftField(
                                  ing.id,
                                  "synonyms_text",
                                  e.target.value,
                                )
                              }
                            />
                          </td>
                          <td>
                            <div className="inline-actions">
                              <button
                                type="button"
                                className={`btn btn-sm ${draft.dirty ? "btn-primary" : ""}`}
                                disabled={isSaving || !draft.dirty}
                                onClick={() => void handleSaveIngredient(ing.id)}
                              >
                                Сохранить
                              </button>
                              <button
                                type="button"
                                className="btn btn-sm btn-danger"
                                disabled={isSaving}
                                onClick={() => void handleDeleteIngredient(ing)}
                              >
                                Удалить
                              </button>
                            </div>
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              )}
            </div>
          </section>
        </>
      ) : activeTab === "forbidden" ? (
        <section className="panel">
          <div className="panel-header">
            <div>
              <h2 className="panel-title">Запрещённые пары компонентов</h2>
              <p className="panel-subtitle">
                Жёсткие технологические ограничения: несовместимое сырьё или взаимоисключающие аналоги
              </p>
            </div>
          </div>

          <div className="panel-body">
            <form onSubmit={(e) => void handleAddForbiddenPair(e)} noValidate>
              <div className="form-grid">
                <div className="field">
                  <label htmlFor="pair-a" className="field-label">
                    Компонент A
                  </label>
                  <select
                    id="pair-a"
                    className="select select-sm"
                    value={pairAId}
                    onChange={(e) => setPairAId(e.target.value)}
                  >
                    <option value="">Выберите компонент...</option>
                    {ingredients.map((ing) => (
                      <option key={ing.id} value={ing.id}>
                        {ing.canonical_code} · {ing.canonical_name}
                      </option>
                    ))}
                  </select>
                </div>

                <div className="field">
                  <label htmlFor="pair-b" className="field-label">
                    Компонент B
                  </label>
                  <select
                    id="pair-b"
                    className="select select-sm"
                    value={pairBId}
                    onChange={(e) => setPairBId(e.target.value)}
                  >
                    <option value="">Выберите компонент...</option>
                    {ingredients.map((ing) => (
                      <option key={ing.id} value={ing.id}>
                        {ing.canonical_code} · {ing.canonical_name}
                      </option>
                    ))}
                  </select>
                </div>

                <div className="field">
                  <label htmlFor="pair-reason" className="field-label">
                    Причина / комментарий
                  </label>
                  <input
                    id="pair-reason"
                    type="text"
                    className="input input-sm"
                    placeholder="Взаимоисключающие марки эластомера"
                    value={pairReason}
                    onChange={(e) => setPairReason(e.target.value)}
                  />
                </div>

                <div className="field">
                  <button
                    type="submit"
                    className="btn btn-sm btn-primary"
                    disabled={addingPair || ingredients.length < 2}
                  >
                    {addingPair ? "Сохранение..." : "Добавить запрещённую пару"}
                  </button>
                </div>
              </div>
            </form>
          </div>

          <div className="table-wrap">
            {forbiddenPairs.length === 0 ? (
              <div className="empty-state">Запрещённых пар пока не задано.</div>
            ) : (
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Компонент A</th>
                    <th>Компонент B</th>
                    <th>Причина ограничения</th>
                    <th>Действие</th>
                  </tr>
                </thead>
                <tbody>
                  {forbiddenPairs.map((pair) => (
                    <tr key={pair.id}>
                      <td className="mono" style={{ fontWeight: 600 }}>
                        {pair.ingredient_a_code}
                      </td>
                      <td className="mono" style={{ fontWeight: 600 }}>
                        {pair.ingredient_b_code}
                      </td>
                      <td>{pair.reason ?? "—"}</td>
                      <td>
                        <button
                          type="button"
                          className="btn btn-sm btn-danger"
                          onClick={() => void handleDeleteForbiddenPair(pair.id)}
                        >
                          Удалить
                        </button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            )}
          </div>
        </section>
      ) : activeTab === "groups" ? (
        <section className="panel">
          <div className="panel-header">
            <div>
              <h2 className="panel-title">Групповые ограничения по сумме долей</h2>
              <p className="panel-subtitle">
                Например: суммарная доля модификаторов удара в диапазоне [5%; 20%]
              </p>
            </div>
          </div>

          <div className="panel-body">
            <form onSubmit={(e) => void handleAddGroupConstraint(e)} noValidate>
              <div className="form-grid" style={{ marginBottom: 12 }}>
                <div className="field">
                  <label htmlFor="grp-name" className="field-label">
                    Название ограничения
                  </label>
                  <input
                    id="grp-name"
                    type="text"
                    className="input input-sm"
                    placeholder="Сумма эластомеров POE"
                    value={groupName}
                    onChange={(e) => setGroupName(e.target.value)}
                  />
                </div>
                <div className="field">
                  <label htmlFor="grp-cat" className="field-label">
                    Категория (опционально)
                  </label>
                  <input
                    id="grp-cat"
                    type="text"
                    className="input input-sm"
                    placeholder="Модификатор_удара"
                    value={groupCategory}
                    onChange={(e) => setGroupCategory(e.target.value)}
                  />
                </div>
                <div className="field">
                  <label htmlFor="grp-min" className="field-label">
                    Min сумма %
                  </label>
                  <input
                    id="grp-min"
                    type="number"
                    step="0.1"
                    min="0"
                    max="100"
                    className="input input-sm input-num"
                    value={groupMinSum}
                    onChange={(e) => setGroupMinSum(e.target.value)}
                  />
                </div>
                <div className="field">
                  <label htmlFor="grp-max" className="field-label">
                    Max сумма %
                  </label>
                  <input
                    id="grp-max"
                    type="number"
                    step="0.1"
                    min="0"
                    max="100"
                    className="input input-sm input-num"
                    value={groupMaxSum}
                    onChange={(e) => setGroupMaxSum(e.target.value)}
                  />
                </div>
              </div>

              <div className="field" style={{ marginBottom: 12 }}>
                <span className="field-label">
                  Компоненты группы (выбрано: {groupSelectedIds.length})
                </span>
                {ingredients.length === 0 ? (
                  <span className="field-hint">
                    Сначала добавьте сырьё во вкладке «Сырьё и прайс-лист».
                  </span>
                ) : (
                  <div className="multi-select-grid">
                    {ingredients.map((ing) => (
                      <label key={ing.id} className="checkbox-row" style={{ fontSize: 12.5 }}>
                        <input
                          type="checkbox"
                          checked={groupSelectedIds.includes(ing.id)}
                          onChange={() => toggleGroupIngredient(ing.id)}
                        />
                        <span className="mono">{ing.canonical_code}</span>
                      </label>
                    ))}
                  </div>
                )}
              </div>

              <button
                type="submit"
                className="btn btn-sm btn-primary"
                disabled={addingGroup}
              >
                {addingGroup ? "Добавление..." : "Добавить групповое ограничение"}
              </button>
            </form>
          </div>

          <div className="table-wrap">
            {groupConstraints.length === 0 ? (
              <div className="empty-state">Групповых ограничений пока не задано.</div>
            ) : (
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Название</th>
                    <th>Категория</th>
                    <th>Компоненты</th>
                    <th className="num">Min сумма %</th>
                    <th className="num">Max сумма %</th>
                    <th>Действие</th>
                  </tr>
                </thead>
                <tbody>
                  {groupConstraints.map((grp) => (
                    <tr key={grp.id}>
                      <td style={{ fontWeight: 600 }}>{grp.name}</td>
                      <td>{grp.category ?? "—"}</td>
                      <td className="mono" style={{ fontSize: 12 }}>
                        {resolveIngredientCodes(grp.ingredient_ids)}
                      </td>
                      <td className="num mono">{grp.min_sum_pct.toFixed(2)}%</td>
                      <td className="num mono">{grp.max_sum_pct.toFixed(2)}%</td>
                      <td>
                        <button
                          type="button"
                          className="btn btn-sm btn-danger"
                          onClick={() => void handleDeleteGroupConstraint(grp.id)}
                        >
                          Удалить
                        </button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            )}
          </div>
        </section>
      ) : (
        <section className="panel">
          <div className="panel-header">
            <div>
              <h2 className="panel-title">Целевые допуски ГОСТ / ТУ</h2>
              <p className="panel-subtitle">
                Физико-химические свойства, границы допуска и направление оптимизации Парето-фронта
              </p>
            </div>
          </div>

          <div className="panel-body">
            <form onSubmit={(e) => void handleAddTarget(e)} noValidate>
              <div className="form-grid">
                <div className="field">
                  <label htmlFor="tgt-name" className="field-label">
                    Целевое свойство
                  </label>
                  <input
                    id="tgt-name"
                    type="text"
                    className="input input-sm"
                    placeholder="Ударная вязкость по Шарпи (-20°C)"
                    value={newTargetProp}
                    onChange={(e) => setNewTargetProp(e.target.value)}
                  />
                </div>
                <div className="field">
                  <label htmlFor="tgt-unit" className="field-label">
                    Ед. измерения
                  </label>
                  <input
                    id="tgt-unit"
                    type="text"
                    className="input input-sm"
                    placeholder="кДж/м²"
                    value={newTargetUnit}
                    onChange={(e) => setNewTargetUnit(e.target.value)}
                  />
                </div>
                <div className="field">
                  <label htmlFor="tgt-min" className="field-label">
                    Мин. допуск
                  </label>
                  <input
                    id="tgt-min"
                    type="number"
                    step="any"
                    className="input input-sm input-num"
                    placeholder="—"
                    value={newTargetMin}
                    onChange={(e) => setNewTargetMin(e.target.value)}
                  />
                </div>
                <div className="field">
                  <label htmlFor="tgt-max" className="field-label">
                    Макс. допуск
                  </label>
                  <input
                    id="tgt-max"
                    type="number"
                    step="any"
                    className="input input-sm input-num"
                    placeholder="—"
                    value={newTargetMax}
                    onChange={(e) => setNewTargetMax(e.target.value)}
                  />
                </div>
                <div className="field">
                  <label htmlFor="tgt-dir" className="field-label">
                    Направление оптимизации
                  </label>
                  <select
                    id="tgt-dir"
                    className="select select-sm"
                    value={newTargetDir}
                    onChange={(e) => setNewTargetDir(e.target.value as TargetDirection)}
                  >
                    {DIRECTION_OPTIONS.map((opt) => (
                      <option key={opt.value} value={opt.value}>
                        {opt.label}
                      </option>
                    ))}
                  </select>
                </div>
                <div className="field">
                  <label className="checkbox-row" style={{ marginBottom: 4 }}>
                    <input
                      type="checkbox"
                      checked={newTargetCost}
                      onChange={(e) => setNewTargetCost(e.target.checked)}
                    />
                    <span>Цель себестоимости</span>
                  </label>
                  <button
                    type="submit"
                    className="btn btn-sm btn-primary"
                    disabled={addingTarget}
                  >
                    {addingTarget ? "Добавление..." : "Добавить допуск"}
                  </button>
                </div>
              </div>
            </form>
          </div>

          <div className="table-wrap">
            {targets.length === 0 ? (
              <div className="empty-state">
                Целевых допусков ГОСТ/ТУ пока нет. Добавьте их вручную или импортируйте из шапки Excel.
              </div>
            ) : (
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Свойство</th>
                    <th>Ед. изм.</th>
                    <th className="num">Min</th>
                    <th className="num">Max</th>
                    <th>Направление</th>
                    <th>Цена</th>
                    <th>Действия</th>
                  </tr>
                </thead>
                <tbody>
                  {targets.map((target) => {
                    const draft = targetDrafts[target.id] ?? toTargetDraft(target);
                    const isSaving = savingTargetIds[target.id] === true;
                    return (
                      <tr key={target.id}>
                        <td style={{ minWidth: 200 }}>
                          <input
                            type="text"
                            className="input input-sm"
                            value={draft.property_name}
                            onChange={(e) =>
                              updateTargetDraftField(
                                target.id,
                                "property_name",
                                e.target.value,
                              )
                            }
                          />
                        </td>
                        <td style={{ width: 100 }}>
                          <input
                            type="text"
                            className="input input-sm"
                            value={draft.unit}
                            onChange={(e) =>
                              updateTargetDraftField(target.id, "unit", e.target.value)
                            }
                          />
                        </td>
                        <td style={{ width: 95 }}>
                          <input
                            type="number"
                            step="any"
                            className="input input-sm input-num"
                            value={draft.min_limit}
                            onChange={(e) =>
                              updateTargetDraftField(target.id, "min_limit", e.target.value)
                            }
                          />
                        </td>
                        <td style={{ width: 95 }}>
                          <input
                            type="number"
                            step="any"
                            className="input input-sm input-num"
                            value={draft.max_limit}
                            onChange={(e) =>
                              updateTargetDraftField(target.id, "max_limit", e.target.value)
                            }
                          />
                        </td>
                        <td style={{ minWidth: 190 }}>
                          <select
                            className="select select-sm"
                            value={draft.direction}
                            onChange={(e) =>
                              updateTargetDraftField(
                                target.id,
                                "direction",
                                e.target.value as TargetDirection,
                              )
                            }
                          >
                            {DIRECTION_OPTIONS.map((opt) => (
                              <option key={opt.value} value={opt.value}>
                                {opt.label}
                              </option>
                            ))}
                          </select>
                        </td>
                        <td>
                          <label className="checkbox-row">
                            <input
                              type="checkbox"
                              checked={draft.is_cost_target}
                              onChange={(e) =>
                                updateTargetDraftField(
                                  target.id,
                                  "is_cost_target",
                                  e.target.checked,
                                )
                              }
                            />
                            <span style={{ fontSize: 12 }}>₽/т</span>
                          </label>
                        </td>
                        <td>
                          <div className="inline-actions">
                            <button
                              type="button"
                              className={`btn btn-sm ${draft.dirty ? "btn-primary" : ""}`}
                              disabled={isSaving || !draft.dirty}
                              onClick={() => void handleSaveTarget(target.id)}
                            >
                              Сохранить
                            </button>
                            <button
                              type="button"
                              className="btn btn-sm btn-danger"
                              disabled={isSaving}
                              onClick={() => void handleDeleteTarget(target.id)}
                            >
                              Удалить
                            </button>
                          </div>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            )}
          </div>
        </section>
      )}
    </>
  );
}
