import { useEffect, useState } from "react";
import type { ReactNode } from "react";
import type {
  BackgroundJobOut,
  HealthResponse,
  ProjectOut,
  UserOut,
} from "../api/types";
import { ComputeBackendBadge, JobStatusBadge } from "./StatusBadges";

export type AppRoute =
  | "projects"
  | "etl"
  | "materials"
  | "retrotest"
  | "optimization"
  | "molecules";

interface AppShellProps {
  user: UserOut;
  route: AppRoute;
  onNavigate: (route: AppRoute) => void;
  projects: ProjectOut[];
  activeProjectId: string | null;
  onSelectProject: (projectId: string) => void;
  health: HealthResponse | null;
  jobs: BackgroundJobOut[];
  onRefreshJobs: () => Promise<void>;
  onLogout: () => void;
  children: ReactNode;
}

const ROUTE_TITLES: Record<AppRoute, string> = {
  projects: "Проекты и вертикали",
  etl: "Загрузка журналов и ETL-диагностика",
  materials: "Справочник сырья, ограничения и допуски ГОСТ/ТУ",
  retrotest: "Слепой ретро-тест и валидация доверия",
  optimization: "Байесовская оптимизация и Паспорт кандидатов",
  molecules: "Молекулярный дизайн и ретросинтез (Ядро 2)",
};

const ROLE_LABELS: Record<UserOut["role"], string> = {
  admin: "Администратор",
  technologist: "Технолог",
  viewer: "Наблюдатель",
};

function formatDateTime(iso: string): string {
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) {
    return iso;
  }
  return date.toLocaleString("ru-RU", {
    day: "2-digit",
    month: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
  });
}

export function AppShell({
  user,
  route,
  onNavigate,
  projects,
  activeProjectId,
  onSelectProject,
  health,
  jobs,
  onRefreshJobs,
  onLogout,
  children,
}: AppShellProps) {
  const [jobsDrawerOpen, setJobsDrawerOpen] = useState<boolean>(false);
  const [refreshingJobs, setRefreshingJobs] = useState<boolean>(false);

  const activeProject = projects.find((p) => p.id === activeProjectId) ?? null;
  const activeJobsCount = jobs.filter(
    (j) => j.status === "PENDING" || j.status === "RUNNING",
  ).length;

  useEffect(() => {
    if (!jobsDrawerOpen && activeJobsCount === 0) {
      return;
    }
    const intervalMs = activeJobsCount > 0 ? 2500 : 8000;
    const timerId = window.setInterval(() => {
      void onRefreshJobs();
    }, intervalMs);
    return () => {
      window.clearInterval(timerId);
    };
  }, [jobsDrawerOpen, activeJobsCount, onRefreshJobs]);

  async function handleManualRefreshJobs(): Promise<void> {
    setRefreshingJobs(true);
    try {
      await onRefreshJobs();
    } finally {
      setRefreshingJobs(false);
    }
  }

  return (
    <div className="app-shell">
      <aside className="app-rail" aria-label="Навигация ФормСинтез">
        <div className="rail-brand">
          <span className="rail-brand-mark" aria-hidden="true">
            FS
          </span>
          <div>
            <div className="rail-brand-title">ФормСинтез</div>
            <div className="rail-brand-sub">FormSynth R&amp;D Core</div>
          </div>
        </div>

        <div className="rail-project-box">
          <label htmlFor="active-project-select" className="rail-label">
            Активный проект
          </label>
          <select
            id="active-project-select"
            className="rail-select"
            value={activeProjectId ?? ""}
            onChange={(e) => onSelectProject(e.target.value)}
            disabled={projects.length === 0}
          >
            {projects.length === 0 ? (
              <option value="">Нет проектов</option>
            ) : (
              projects.map((project) => (
                <option key={project.id} value={project.id}>
                  {project.name}
                </option>
              ))
            )}
          </select>
        </div>

        <nav className="rail-nav" aria-label="Разделы кабинета">
          <button
            type="button"
            className={`rail-nav-btn ${route === "projects" ? "is-active" : ""}`}
            onClick={() => onNavigate("projects")}
          >
            <span>Проекты</span>
            <span className="mono" style={{ fontSize: 11, opacity: 0.75 }}>
              {projects.length}
            </span>
          </button>

          <button
            type="button"
            className={`rail-nav-btn ${route === "etl" ? "is-active" : ""}`}
            onClick={() => onNavigate("etl")}
            disabled={activeProject === null}
          >
            <span>Загрузка и ETL</span>
          </button>

          <button
            type="button"
            className={`rail-nav-btn ${route === "materials" ? "is-active" : ""}`}
            onClick={() => onNavigate("materials")}
            disabled={activeProject === null}
          >
            <span>Сырьё и допуски</span>
          </button>

          <button
            type="button"
            className={`rail-nav-btn ${route === "retrotest" ? "is-active" : ""}`}
            onClick={() => onNavigate("retrotest")}
            disabled={activeProject === null}
          >
            <span>Слепой ретро-тест</span>
          </button>

          <button
            type="button"
            className={`rail-nav-btn ${route === "optimization" ? "is-active" : ""}`}
            onClick={() => onNavigate("optimization")}
            disabled={activeProject === null}
          >
            <span>Оптимизация и Паспорт</span>
          </button>

          <button
            type="button"
            className={`rail-nav-btn ${route === "molecules" ? "is-active" : ""}`}
            onClick={() => onNavigate("molecules")}
            disabled={activeProject === null}
          >
            <span>Молекулы (Ядро 2)</span>
          </button>
        </nav>

        <div className="rail-footer">
          <div className="rail-user-name">{user.full_name}</div>
          <div className="rail-user-meta">
            {ROLE_LABELS[user.role]} · {user.tenant_slug}
          </div>
          <button
            type="button"
            className="rail-logout-btn"
            onClick={onLogout}
          >
            Выйти из контура
          </button>
        </div>
      </aside>

      <div className="app-main-wrap">
        <header className="app-topbar">
          <div className="topbar-title-group">
            <h1 className="topbar-title">{ROUTE_TITLES[route]}</h1>
            {activeProject !== null && (
              <span className="topbar-context">
                Проект: {activeProject.name} (ε = ±{activeProject.mass_balance_epsilon}%)
              </span>
            )}
          </div>

          <div className="topbar-actions">
            {health !== null && (
              <span
                className={`chip chip-mono ${
                  health.status === "ok" ? "chip-pass" : "chip-err"
                }`}
                title={`БД: ${health.db}, Redis: ${health.redis}`}
              >
                API: {health.status}
              </span>
            )}
            <ComputeBackendBadge mode={health?.compute_backend ?? null} />
            <button
              type="button"
              className="btn btn-sm"
              onClick={() => {
                setJobsDrawerOpen(true);
                void onRefreshJobs();
              }}
            >
              <span>Фоновые задачи</span>
              {activeJobsCount > 0 ? (
                <span className="chip chip-warn chip-mono">{activeJobsCount}</span>
              ) : (
                <span className="chip chip-mono">{jobs.length}</span>
              )}
            </button>
          </div>
        </header>

        <main className="app-content">{children}</main>
      </div>

      {jobsDrawerOpen && (
        <div
          className="drawer-backdrop"
          role="dialog"
          aria-modal="true"
          aria-label="Трекер фоновых задач"
          onClick={() => setJobsDrawerOpen(false)}
        >
          <div
            className="drawer-panel"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="drawer-header">
              <div>
                <h2 className="panel-title">Трекер фоновых задач</h2>
                <p className="panel-subtitle">
                  Очереди Celery: cpu_etl и gpu_compute
                </p>
              </div>
              <div className="inline-actions">
                <button
                  type="button"
                  className="btn btn-sm"
                  onClick={() => void handleManualRefreshJobs()}
                  disabled={refreshingJobs}
                >
                  {refreshingJobs ? "Обновление..." : "Обновить"}
                </button>
                <button
                  type="button"
                  className="btn btn-sm"
                  onClick={() => setJobsDrawerOpen(false)}
                  aria-label="Закрыть панель задач"
                >
                  Закрыть
                </button>
              </div>
            </div>

            <div className="drawer-body">
              {jobs.length === 0 ? (
                <div className="empty-state">
                  Фоновых задач пока нет. После запуска ETL или обучения модели статус появится здесь.
                </div>
              ) : (
                jobs.map((job) => (
                  <div key={job.id} className="job-card">
                    <div className="job-card-head">
                      <span className="mono" style={{ fontWeight: 600, fontSize: 12.5 }}>
                        {job.job_type}
                      </span>
                      <div className="chip-group">
                        <span className="chip chip-mono">{job.queue_name}</span>
                        <JobStatusBadge status={job.status} />
                      </div>
                    </div>

                    <div className="progress-track" aria-label={`Прогресс ${job.progress_pct}%`}>
                      <div
                        className="progress-fill"
                        style={{
                          width: `${Math.min(100, Math.max(0, job.progress_pct))}%`,
                        }}
                      />
                    </div>

                    <div
                      className="split-row"
                      style={{ fontSize: 11.5, color: "var(--ink-muted)" }}
                    >
                      <span className="mono">ID: {job.id.slice(0, 8)}</span>
                      <span className="mono">
                        {job.progress_pct}% · {formatDateTime(job.updated_at)}
                      </span>
                    </div>

                    {job.error_message && (
                      <div
                        className="alert alert-err"
                        style={{ marginTop: 8, padding: "7px 10px", fontSize: 12 }}
                      >
                        {job.error_message}
                      </div>
                    )}

                    {job.result_json && Object.keys(job.result_json).length > 0 && (
                      <pre
                        className="mono"
                        style={{
                          margin: "8px 0 0",
                          padding: "7px 9px",
                          background: "#ffffff",
                          border: "1px solid var(--border-subtle)",
                          borderRadius: 4,
                          fontSize: 11,
                          overflowX: "auto",
                        }}
                      >
                        {JSON.stringify(job.result_json, null, 2)}
                      </pre>
                    )}
                  </div>
                ))
              )}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
