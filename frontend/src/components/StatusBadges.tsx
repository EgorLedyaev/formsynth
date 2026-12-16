import type {
  ComputeBackendMode,
  EsolOodStatus,
  GoalComplianceStatus,
  JobStatus,
  OodStatus,
  TargetDirection,
  WhatIfComplianceStatus,
} from "../api/types";

export function formatComputeBackend(
  backend: ComputeBackendMode | null | undefined,
): string {
  switch (backend) {
    case "local_cpu":
      return "Локальный CPU";
    case "colab_api":
      return "GPU Colab API";
    case "colab_remote":
      return "GPU Colab";
    case "gpu_worker":
      return "Выделенный GPU";
    default:
      return "Локальный CPU";
  }
}

export function formatActualEngine(
  actualEngine: string | null | undefined,
  fallbackBackend?: ComputeBackendMode | null,
): string {
  if (!actualEngine || actualEngine.trim().length === 0) {
    return formatComputeBackend(fallbackBackend);
  }
  const normalized = actualEngine.toLowerCase();
  if (normalized.includes("tabpfn")) {
    return "TabPFN v2 (GPU)";
  }
  if (normalized.includes("botorch") || normalized.includes("baybe")) {
    return "BoTorch / BayBE (GPU)";
  }
  if (normalized.includes("chemprop")) {
    return "Chemprop v2 (GPU)";
  }
  if (normalized.includes("reinvent")) {
    return "REINVENT 4 (GPU)";
  }
  if (normalized.includes("catboost") || normalized.includes("local_cpu")) {
    return "Ансамбль CPU (CatBoost + MAPIE)";
  }
  if (normalized.includes("rdkit") || normalized.includes("brics")) {
    return "RDKit + CatBoost (CPU)";
  }
  return actualEngine;
}

export function formatTargetDirection(direction: TargetDirection): string {
  switch (direction) {
    case "maximize":
      return "Максимум";
    case "minimize":
      return "Минимум";
    case "target_range":
      return "Диапазон";
  }
}

export function formatOodLabel(status: OodStatus): string {
  switch (status) {
    case "IN_DOMAIN":
      return "В области";
    case "BORDERLINE":
      return "На границе";
    case "OOD_HIGH_RISK":
      return "Вне области OOD";
  }
}

export function JobStatusBadge({ status }: { status: JobStatus }) {
  if (status === "SUCCEEDED") {
    return (
      <span className="status-tag is-ok">
        <span className="status-dot" aria-hidden="true" />
        Готово
      </span>
    );
  }
  if (status === "FAILED") {
    return (
      <span className="status-tag is-err">
        <span className="status-dot" aria-hidden="true" />
        Ошибка
      </span>
    );
  }
  if (status === "RUNNING") {
    return (
      <span className="status-tag is-accent">
        <span className="status-dot" aria-hidden="true" />
        Выполняется
      </span>
    );
  }
  return (
    <span className="status-tag is-neutral">
      <span className="status-dot" aria-hidden="true" />
      В очереди
    </span>
  );
}

export function OodStatusBadge({ status }: { status: OodStatus }) {
  if (status === "IN_DOMAIN") {
    return (
      <span className="status-tag is-ok">
        <span className="status-dot" aria-hidden="true" />
        В области
      </span>
    );
  }
  if (status === "BORDERLINE") {
    return (
      <span className="status-tag is-warn">
        <span className="status-dot" aria-hidden="true" />
        На границе
      </span>
    );
  }
  return (
    <span className="status-tag is-err">
      <span className="status-dot" aria-hidden="true" />
      Вне области OOD
    </span>
  );
}

export function GoalComplianceBadge({
  status,
  compact = false,
}: {
  status: GoalComplianceStatus;
  compact?: boolean;
}) {
  if (status === "PASS") {
    return (
      <span className="status-tag is-ok">
        <span className="status-dot" aria-hidden="true" />
        {compact ? "В допуске" : "В допуске"}
      </span>
    );
  }
  return (
    <span className="status-tag is-warn">
      <span className="status-dot" aria-hidden="true" />
      {compact ? "Риск" : "Риск отклонения"}
    </span>
  );
}

export function WhatIfComplianceBadge({
  status,
}: {
  status: WhatIfComplianceStatus;
}) {
  if (status === "PASS") {
    return (
      <span className="status-tag is-ok">
        <span className="status-dot" aria-hidden="true" />
        В допуске
      </span>
    );
  }
  if (status === "FAIL") {
    return (
      <span className="status-tag is-err">
        <span className="status-dot" aria-hidden="true" />
        Нарушение
      </span>
    );
  }
  return (
    <span className="status-tag is-warn">
      <span className="status-dot" aria-hidden="true" />
      Риск
    </span>
  );
}

export function EsolOodBadge({
  status,
  maxTanimoto,
  compact = false,
  domainLabel = "ESOL",
}: {
  status: EsolOodStatus | null | undefined;
  maxTanimoto?: number | null;
  compact?: boolean;
  domainLabel?: string;
}) {
  if (!status) {
    return <span className="muted">—</span>;
  }
  const simText =
    maxTanimoto !== null && maxTanimoto !== undefined && Number.isFinite(maxTanimoto)
      ? ` (${maxTanimoto.toFixed(2)})`
      : "";
  if (status === "IN_DOMAIN") {
    return (
      <span
        className="status-tag is-ok"
        title={`Сходство Tanimoto к обучающей выборке ${domainLabel}${simText}`}
      >
        <span className="status-dot" aria-hidden="true" />
        {compact ? "В домене" : `В домене ${domainLabel}`}
        {!compact && simText}
      </span>
    );
  }
  if (status === "BORDERLINE") {
    return (
      <span
        className="status-tag is-warn"
        title={`Пограничное сходство Tanimoto к выборке ${domainLabel}${simText}`}
      >
        <span className="status-dot" aria-hidden="true" />
        {compact ? "Граница" : `Граница ${domainLabel}`}
        {!compact && simText}
      </span>
    );
  }
  return (
    <span
      className="status-tag is-err"
      title={`Структура далеко от обучающей выборки ${domainLabel}${simText}: прогноз ориентировочный`}
    >
      <span className="status-dot" aria-hidden="true" />
      {compact ? `Вне ${domainLabel}` : `Вне домена ${domainLabel}`}
      {!compact && simText}
    </span>
  );
}
