import type {
  CensoredFlag,
  ComputeBackendMode,
  GoalComplianceStatus,
  JobStatus,
  MatchMethod,
  OodStatus,
} from "../api/types";

export function ComputeBackendBadge({ mode }: { mode: ComputeBackendMode | null }) {
  if (mode === null) {
    return <span className="chip chip-mono">Compute: н/д</span>;
  }
  const labels: Record<ComputeBackendMode, { text: string; tone: string }> = {
    local_cpu: { text: "local_cpu", tone: "chip-accent" },
    colab_remote: { text: "colab_remote (GPU)", tone: "chip-warn" },
    colab_api: { text: "colab_api (GPU)", tone: "chip-warn" },
    gpu_worker: { text: "gpu_worker (On-Prem)", tone: "chip-pass" },
  };
  const cfg = labels[mode] ?? { text: String(mode), tone: "" };
  return <span className={`chip chip-mono ${cfg.tone}`}>{cfg.text}</span>;
}

export function JobStatusBadge({ status }: { status: JobStatus }) {
  const map: Record<JobStatus, { label: string; cls: string }> = {
    PENDING: { label: "В очереди", cls: "" },
    RUNNING: { label: "Выполняется", cls: "chip-warn" },
    SUCCEEDED: { label: "Завершено", cls: "chip-pass" },
    FAILED: { label: "Ошибка", cls: "chip-err" },
  };
  const cfg = map[status];
  return <span className={`chip ${cfg.cls}`}>{cfg.label}</span>;
}

export function MassBalanceBadge({
  sumPct,
  hasError,
  normalized,
}: {
  sumPct: number | null;
  hasError: boolean;
  normalized: boolean;
}) {
  const formatted = sumPct !== null ? `${sumPct.toFixed(2)}%` : "н/д";
  if (hasError) {
    return (
      <span className="chip chip-mono chip-err" title="Сумма долей вне допуска баланса масс">
        Σ {formatted} · Баланс!
      </span>
    );
  }
  if (normalized) {
    return (
      <span className="chip chip-mono chip-accent" title="Нормализовано технологом до 100%">
        Σ {formatted} · Норм.
      </span>
    );
  }
  return <span className="chip chip-mono chip-pass">Σ {formatted}</span>;
}

export function SpecStatusBadge({ passedSpec }: { passedSpec: boolean | null }) {
  if (passedSpec === null) {
    return <span className="chip">Нет допусков</span>;
  }
  if (passedSpec) {
    return <span className="chip chip-pass">ГОСТ/ТУ: PASS</span>;
  }
  return (
    <span
      className="chip chip-warn"
      title="Брак сохраняется в выборке как критический негативный пример"
    >
      Брак (в обучении)
    </span>
  );
}

export function OutlierBadge({ count }: { count: number }) {
  return (
    <span className="chip chip-warn" title="Подозрение на опечатку или выброс (Modified Z-score)">
      Выброс ({count})
    </span>
  );
}

export function CensoredBadge({
  flag,
  limit,
}: {
  flag: CensoredFlag;
  limit: number | null;
}) {
  const symbol = flag === "lt" ? "<" : ">";
  const text = limit !== null ? `${symbol}${limit}` : symbol;
  return (
    <span className="chip chip-mono chip-warn" title="Цензурированное значение ниже/выше предела прибора">
      Ценз. {text}
    </span>
  );
}

export function MatchMethodBadge({
  method,
  confidence,
}: {
  method: MatchMethod | string | null;
  confidence: number | null;
}) {
  if (!method) {
    return <span className="chip">Не сопоставлено</span>;
  }
  const pct = confidence !== null ? ` ${Math.round(confidence * 100)}%` : "";
  if (method === "exact") {
    return <span className="chip chip-pass chip-mono">Точное{pct}</span>;
  }
  if (method === "normalized") {
    return <span className="chip chip-pass chip-mono">Синоним{pct}</span>;
  }
  if (method === "token_fuzzy") {
    return <span className="chip chip-warn chip-mono">Нечёткое{pct}</span>;
  }
  return <span className="chip chip-accent chip-mono">Вручную</span>;
}

export function OodStatusBadge({ status }: { status: OodStatus }) {
  if (status === "IN_DOMAIN") {
    return <span className="chip chip-mono chip-pass">IN_DOMAIN</span>;
  }
  if (status === "BORDERLINE") {
    return <span className="chip chip-mono chip-warn">BORDERLINE</span>;
  }
  return <span className="chip chip-mono chip-err">OOD_HIGH_RISK</span>;
}

export function GoalComplianceBadge({ status }: { status: GoalComplianceStatus }) {
  if (status === "PASS") {
    return <span className="chip chip-mono chip-pass">PASS</span>;
  }
  return <span className="chip chip-mono chip-warn">RISK</span>;
}
