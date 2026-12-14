import { useCallback, useEffect, useMemo, useState } from "react";
import type { ReactNode } from "react";
import type {
  BackgroundJobOut,
  HealthResponse,
  ProjectOut,
  UserOut,
} from "../api/types";
import {
  formatComputeBackend,
  JobStatusBadge,
} from "./StatusBadges";
import { useBodyScrollLock, useEscapeKey } from "./useEscapeKey";

export type AppRoute =
  | "projects"
  | "batches"
  | "materials"
  | "model"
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

const ROLE_LABELS: Record<UserOut["role"], string> = {
  admin: "Администратор",
  technologist: "Технолог",
  viewer: "Наблюдатель",
};

const WORKSPACE_TABS: readonly {
  id: Exclude<AppRoute, "projects">;
  label: string;
}[] = [
  { id: "batches", label: "Журнал замесов" },
  { id: "materials", label: "Сырьё и допуски" },
  { id: "model", label: "Модель и подбор" },
  { id: "molecules", label: "Молекулы" },
];

const JOB_TYPE_LABELS: Record<string, string> = {
  etl_commit: "Импорт журнала",
  etl_import: "Импорт журнала",
  formulation_retrotest: "Ретро-тест модели",
  retrotest: "Ретро-тест модели",
  formulation_optimize: "Подбор рецептур",
  optimization: "Подбор рецептур",
  molecular_design: "Подбор молекул",
};

function formatJobType(jobType: string): string {
  const mapped = JOB_TYPE_LABELS[jobType];
  if (mapped) {
    return mapped;
  }
  return "Фоновый расчёт";
}

function formatShortTime(iso: string): string {
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) {
    return iso;
  }
  return date.toLocaleString("ru-RU", {
    day: "2-digit",
    month: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
  });
}

function TabIcon({ id }: { id: Exclude<AppRoute, "projects"> }) {
  switch (id) {
    case "batches":
      return (
        <svg width="15" height="15" viewBox="0 0 16 16" fill="none" aria-hidden="true">
          <rect x="2" y="2.5" width="12" height="11" rx="1.5" stroke="currentColor" strokeWidth="1.3" />
          <path d="M2 6H14M6 6V13.5" stroke="currentColor" strokeWidth="1.3" />
        </svg>
      );
    case "materials":
      return (
        <svg width="15" height="15" viewBox="0 0 16 16" fill="none" aria-hidden="true">
          <path d="M2.5 4.5H13.5M2.5 8H13.5M2.5 11.5H9.5" stroke="currentColor" strokeWidth="1.3" strokeLinecap="round" />
          <circle cx="11.8" cy="11.5" r="1.6" stroke="currentColor" strokeWidth="1.3" />
        </svg>
      );
    case "model":
      return (
        <svg width="15" height="15" viewBox="0 0 16 16" fill="none" aria-hidden="true">
          <path d="M2.5 13.5V2.5M2.5 13.5H13.5" stroke="currentColor" strokeWidth="1.3" strokeLinecap="round" />
          <path d="M4.5 10.5L7.5 6.8L10.3 8.2L13 4" stroke="currentColor" strokeWidth="1.35" strokeLinecap="round" strokeLinejoin="round" />
        </svg>
      );
    case "molecules":
      return (
        <svg width="15" height="15" viewBox="0 0 16 16" fill="none" aria-hidden="true">
          <polygon points="8,2.2 12.6,4.9 12.6,10.2 8,12.9 3.4,10.2 3.4,4.9" stroke="currentColor" strokeWidth="1.3" strokeLinejoin="round" />
          <circle cx="8" cy="7.5" r="1.8" stroke="currentColor" strokeWidth="1.2" />
        </svg>
      );
  }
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
  const [jobsOpen, setJobsOpen] = useState<boolean>(false);
  const [refreshingJobs, setRefreshingJobs] = useState<boolean>(false);

  const activeProject = projects.find((p) => p.id === activeProjectId) ?? null;
  const isWorkspaceRoute = route !== "projects";

  const activeJobsCount = jobs.filter(
    (j) => j.status === "PENDING" || j.status === "RUNNING",
  ).length;

  const closeJobs = useCallback((): void => {
    setJobsOpen(false);
  }, []);

  useEscapeKey(jobsOpen, closeJobs);
  useBodyScrollLock(jobsOpen);

  const projectNameById = useMemo(() => {
    const map = new Map<string, string>();
    for (const p of projects) {
      map.set(p.id, p.name);
    }
    return map;
  }, [projects]);

  useEffect(() => {
    if (!jobsOpen && activeJobsCount === 0) {
      return;
    }
    const intervalMs = activeJobsCount > 0 ? 2500 : 10000;
    const timerId = window.setInterval(() => {
      void onRefreshJobs();
    }, intervalMs);
    return () => {
      window.clearInterval(timerId);
    };
  }, [jobsOpen, activeJobsCount, onRefreshJobs]);

  async function handleRefreshJobs(): Promise<void> {
    setRefreshingJobs(true);
    try {
      await onRefreshJobs();
    } finally {
      setRefreshingJobs(false);
    }
  }

  return (
    <div className={`shell ${isWorkspaceRoute ? "has-sidebar" : "is-registry"}`}>
      {isWorkspaceRoute && (
        <aside className="sidebar" aria-label="Разделы проекта">
          <div className="sidebar-brand">
            <button
              type="button"
              className="brand-link"
              onClick={() => onNavigate("projects")}
              title="К списку проектов"
            >
              <span className="brand-mark" aria-hidden="true">
                ФС
              </span>
              <span className="brand-name">ФормСинтез</span>
            </button>
          </div>

          <div className="sidebar-project">
            <button
              type="button"
              className="back-projects-btn"
              onClick={() => onNavigate("projects")}
            >
              <svg width="13" height="13" viewBox="0 0 16 16" fill="none" aria-hidden="true">
                <path d="M10 3.5L5.5 8L10 12.5" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" />
              </svg>
              Все проекты
            </button>

            {projects.length > 0 && (
              <select
                aria-label="Активный проект"
                className="sidebar-project-select"
                value={activeProjectId ?? ""}
                onChange={(e) => {
                  if (e.target.value) {
                    onSelectProject(e.target.value);
                  }
                }}
              >
                {projects.map((p) => (
                  <option key={p.id} value={p.id}>
                    {p.name}
                  </option>
                ))}
              </select>
            )}
          </div>

          <nav className="sidebar-nav" aria-label="Рабочие вкладки проекта">
            {WORKSPACE_TABS.map((tab) => {
              const isActive = route === tab.id;
              return (
                <button
                  key={tab.id}
                  type="button"
                  className={`sidebar-nav-item ${isActive ? "is-active" : ""}`}
                  aria-current={isActive ? "page" : undefined}
                  onClick={() => onNavigate(tab.id)}
                >
                  <TabIcon id={tab.id} />
                  <span>{tab.label}</span>
                </button>
              );
            })}
          </nav>

          <div className="sidebar-footer">
            <div className="sidebar-meta-line">
              <span
                className={`status-dot-inline ${
                  health?.status === "ok" ? "is-ok" : "is-warn"
                }`}
                aria-hidden="true"
              />
              <span>{formatComputeBackend(health?.compute_backend)}</span>
            </div>
            <div className="sidebar-user">
              <div className="sidebar-user-info">
                <div className="sidebar-user-name">{user.full_name}</div>
                <div className="sidebar-user-role">{ROLE_LABELS[user.role]}</div>
              </div>
              <button
                type="button"
                className="btn-ghost btn-xs"
                onClick={onLogout}
              >
                Выйти
              </button>
            </div>
          </div>
        </aside>
      )}

      <div className="shell-main">
        <header className="topbar">
          <div className="topbar-left">
            {!isWorkspaceRoute ? (
              <div className="topbar-brand">
                <span className="brand-mark" aria-hidden="true">
                  ФС
                </span>
                <span className="brand-name">ФормСинтез</span>
              </div>
            ) : (
              <div className="topbar-breadcrumb">
                <button
                  type="button"
                  className="breadcrumb-link"
                  onClick={() => onNavigate("projects")}
                >
                  Проекты
                </button>
                <span className="breadcrumb-sep" aria-hidden="true">
                  /
                </span>
                <span className="breadcrumb-current">
                  {activeProject ? activeProject.name : "Проект не выбран"}
                </span>
              </div>
            )}
          </div>

          <div className="topbar-right">
            {!isWorkspaceRoute && (
              <span className="topbar-compute">
                <span
                  className={`status-dot-inline ${
                    health?.status === "ok" ? "is-ok" : "is-warn"
                  }`}
                  aria-hidden="true"
                />
                {formatComputeBackend(health?.compute_backend)}
              </span>
            )}

            <button
              type="button"
              className={`btn-secondary btn-sm jobs-trigger ${
                activeJobsCount > 0 ? "has-active" : ""
              }`}
              onClick={() => {
                setJobsOpen(true);
                void onRefreshJobs();
              }}
            >
              {activeJobsCount > 0 && (
                <span className="status-dot-inline is-accent" aria-hidden="true" />
              )}
              <span>
                Задачи{activeJobsCount > 0 ? ` (${activeJobsCount})` : ""}
              </span>
            </button>

            {!isWorkspaceRoute && (
              <div className="topbar-user">
                <span className="topbar-user-name">{user.full_name}</span>
                <button
                  type="button"
                  className="btn-ghost btn-sm"
                  onClick={onLogout}
                >
                  Выйти
                </button>
              </div>
            )}
          </div>
        </header>

        {isWorkspaceRoute && (
          <nav className="mobile-workspace-nav" aria-label="Разделы проекта">
            {WORKSPACE_TABS.map((tab) => {
              const isActive = route === tab.id;
              return (
                <button
                  key={tab.id}
                  type="button"
                  className={`mobile-nav-tab ${isActive ? "is-active" : ""}`}
                  aria-current={isActive ? "page" : undefined}
                  onClick={() => onNavigate(tab.id)}
                >
                  {tab.label}
                </button>
              );
            })}
          </nav>
        )}

        <main className="workspace-content">{children}</main>
      </div>

      {jobsOpen && (
        <div
          className="overlay-backdrop"
          role="presentation"
          onClick={closeJobs}
        >
          <aside
            className="slide-over slide-over-sm"
            role="dialog"
            aria-modal="true"
            aria-label="Фоновые расчёты"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="slide-over-header">
              <h2>Фоновые расчёты</h2>
              <div className="inline-row">
                <button
                  type="button"
                  className="btn-ghost btn-sm"
                  disabled={refreshingJobs}
                  onClick={() => void handleRefreshJobs()}
                >
                  {refreshingJobs ? "Обновление…" : "Обновить"}
                </button>
                <button
                  type="button"
                  className="icon-close-btn"
                  aria-label="Закрыть панель задач"
                  onClick={closeJobs}
                >
                  ×
                </button>
              </div>
            </div>

            <div className="slide-over-body">
              {jobs.length === 0 ? (
                <div className="empty-inline">
                  Запусков пока нет.
                </div>
              ) : (
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Операция</th>
                      <th>Статус</th>
                      <th className="num">Время</th>
                    </tr>
                  </thead>
                  <tbody>
                    {jobs.slice(0, 30).map((job) => {
                      const projectName =
                        job.project_id !== null
                          ? (projectNameById.get(job.project_id) ?? null)
                          : null;
                      return (
                        <tr key={job.id}>
                          <td>
                            <div className="cell-primary">
                              {formatJobType(job.job_type)}
                            </div>
                            {projectName !== null && (
                              <div className="cell-sub">{projectName}</div>
                            )}
                            {job.error_message && (
                              <div className="cell-err">{job.error_message}</div>
                            )}
                          </td>
                          <td>
                            <JobStatusBadge status={job.status} />
                          </td>
                          <td className="num muted">
                            {formatShortTime(job.created_at)}
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              )}
            </div>
          </aside>
        </div>
      )}
    </div>
  );
}
