import { useCallback, useEffect, useState } from "react";
import {
  apiClient,
  clearTokens,
  getStoredAccessToken,
  setUnauthorizedHandler,
} from "./api/client";
import type {
  BackgroundJobOut,
  HealthResponse,
  ProjectOut,
  UserOut,
} from "./api/types";
import { AppShell } from "./components/AppShell";
import type { AppRoute } from "./components/AppShell";
import { EtlMappingPage } from "./pages/EtlMappingPage";
import { LoginPage } from "./pages/LoginPage";
import { MaterialsEditorPage } from "./pages/MaterialsEditorPage";
import { MolecularDesignPage } from "./pages/MolecularDesignPage";
import { OptimizationPage } from "./pages/OptimizationPage";
import { ProjectsPage } from "./pages/ProjectsPage";
import { RetrotestPage } from "./pages/RetrotestPage";

const ACTIVE_PROJECT_STORAGE_KEY = "formsynth_active_project_id";

export function App() {
  const [initializing, setInitializing] = useState<boolean>(true);
  const [user, setUser] = useState<UserOut | null>(null);
  const [health, setHealth] = useState<HealthResponse | null>(null);

  const [route, setRoute] = useState<AppRoute>("projects");
  const [projects, setProjects] = useState<ProjectOut[]>([]);
  const [loadingProjects, setLoadingProjects] = useState<boolean>(false);
  const [activeProjectId, setActiveProjectId] = useState<string | null>(() =>
    window.localStorage.getItem(ACTIVE_PROJECT_STORAGE_KEY),
  );
  const [jobs, setJobs] = useState<BackgroundJobOut[]>([]);

  const handleLogout = useCallback((): void => {
    clearTokens();
    setUser(null);
    setProjects([]);
    setJobs([]);
    setRoute("projects");
  }, []);

  const refreshHealth = useCallback(async (): Promise<void> => {
    try {
      const h = await apiClient.getHealth();
      setHealth(h);
    } catch {
      setHealth(null);
    }
  }, []);

  const refreshJobs = useCallback(async (): Promise<void> => {
    try {
      const list = await apiClient.listJobs();
      setJobs(list);
    } catch {
      // Ignore transient errors
    }
  }, []);

  const loadProjects = useCallback(async (): Promise<void> => {
    setLoadingProjects(true);
    try {
      const list = await apiClient.listProjects();
      setProjects(list);
      setActiveProjectId((current) => {
        if (current && list.some((p) => p.id === current)) {
          return current;
        }
        const firstId = list[0]?.id ?? null;
        if (firstId) {
          window.localStorage.setItem(ACTIVE_PROJECT_STORAGE_KEY, firstId);
        } else {
          window.localStorage.removeItem(ACTIVE_PROJECT_STORAGE_KEY);
        }
        return firstId;
      });
    } finally {
      setLoadingProjects(false);
    }
  }, []);

  useEffect(() => {
    setUnauthorizedHandler(handleLogout);
    return () => {
      setUnauthorizedHandler(null);
    };
  }, [handleLogout]);

  useEffect(() => {
    void (async () => {
      await refreshHealth();
      const token = getStoredAccessToken();
      if (token) {
        try {
          const me = await apiClient.getMe();
          setUser(me);
        } catch {
          clearTokens();
          setUser(null);
        }
      }
      setInitializing(false);
    })();
  }, [refreshHealth]);

  useEffect(() => {
    if (user === null) {
      return;
    }
    void loadProjects();
    void refreshJobs();
  }, [user, loadProjects, refreshJobs]);

  function handleSelectProject(projectId: string): void {
    setActiveProjectId(projectId);
    window.localStorage.setItem(ACTIVE_PROJECT_STORAGE_KEY, projectId);
  }

  function handleProjectCreated(created: ProjectOut): void {
    setProjects((prev) => [created, ...prev]);
    handleSelectProject(created.id);
  }

  if (initializing) {
    return (
      <div className="login-page">
        <div className="panel" style={{ padding: "20px 28px" }}>
          <span className="mono">Инициализация ФормСинтез...</span>
        </div>
      </div>
    );
  }

  if (user === null) {
    return (
      <LoginPage
        health={health}
        onLoginSuccess={(loggedInUser) => {
          setUser(loggedInUser);
          void refreshHealth();
        }}
      />
    );
  }

  const activeProject = projects.find((p) => p.id === activeProjectId) ?? null;

  return (
    <AppShell
      user={user}
      route={route}
      onNavigate={setRoute}
      projects={projects}
      activeProjectId={activeProjectId}
      onSelectProject={handleSelectProject}
      health={health}
      jobs={jobs}
      onRefreshJobs={refreshJobs}
      onLogout={handleLogout}
    >
      {route === "projects" && (
        <ProjectsPage
          projects={projects}
          activeProjectId={activeProjectId}
          loading={loadingProjects}
          onSelectProject={handleSelectProject}
          onProjectCreated={handleProjectCreated}
          onJobsUpdated={refreshJobs}
          onNavigate={setRoute}
        />
      )}

      {route === "etl" &&
        (activeProject !== null ? (
          <EtlMappingPage project={activeProject} onJobsUpdated={refreshJobs} />
        ) : (
          <div className="panel">
            <div className="empty-state">
              Выберите или создайте проект в разделе «Проекты», чтобы загрузить журнал испытаний.
            </div>
          </div>
        ))}

      {route === "materials" &&
        (activeProject !== null ? (
          <MaterialsEditorPage project={activeProject} />
        ) : (
          <div className="panel">
            <div className="empty-state">
              Выберите или создайте проект в разделе «Проекты», чтобы настроить сырьё и допуски ГОСТ/ТУ.
            </div>
          </div>
        ))}

      {route === "retrotest" &&
        (activeProject !== null ? (
          <RetrotestPage project={activeProject} onJobsUpdated={refreshJobs} />
        ) : (
          <div className="panel">
            <div className="empty-state">
              Выберите или создайте проект в разделе «Проекты», чтобы запустить слепой ретро-тест и валидацию модели.
            </div>
          </div>
        ))}

      {route === "optimization" &&
        (activeProject !== null ? (
          <OptimizationPage project={activeProject} onJobsUpdated={refreshJobs} />
        ) : (
          <div className="panel">
            <div className="empty-state">
              Выберите или создайте проект в разделе «Проекты», чтобы запустить байесовскую оптимизацию и получить Паспорт кандидатов.
            </div>
          </div>
        ))}

      {route === "molecules" &&
        (activeProject !== null ? (
          <MolecularDesignPage project={activeProject} onJobsUpdated={refreshJobs} />
        ) : (
          <div className="panel">
            <div className="empty-state">
              Выберите или создайте проект в разделе «Проекты», чтобы запустить молекулярный дизайн и ретросинтез (Ядро 2).
            </div>
          </div>
        ))}
    </AppShell>
  );
}
