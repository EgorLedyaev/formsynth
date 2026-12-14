import { useCallback, useEffect, useState } from "react";
import {
  ApiError,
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
import { BatchLogPage } from "./pages/BatchLogPage";
import { LoginPage } from "./pages/LoginPage";
import { MaterialsEditorPage } from "./pages/MaterialsEditorPage";
import { ModelAndDesignPage } from "./pages/ModelAndDesignPage";
import { MolecularDesignPage } from "./pages/MolecularDesignPage";
import { ProjectsPage } from "./pages/ProjectsPage";
import { ProjectCacheProvider, useProjectCache } from "./state/projectCache";

const ACTIVE_PROJECT_STORAGE_KEY = "formsynth_active_project_id";

const WORKSPACE_ROUTE_SET = new Set<Exclude<AppRoute, "projects">>([
  "batches",
  "materials",
  "model",
  "molecules",
]);

interface ParsedHashLocation {
  route: AppRoute;
  projectId: string | null;
}

function parseHashLocation(hash: string): ParsedHashLocation {
  const cleaned = hash.replace(/^#\/?/, "").trim();
  if (!cleaned || cleaned === "projects") {
    return { route: "projects", projectId: null };
  }
  const parts = cleaned.split("/").filter((seg) => seg.length > 0);
  if (parts[0] === "projects" && parts.length >= 2) {
    const projectId = decodeURIComponent(parts[1]);
    const tabCandidate = (parts[2] ?? "batches") as Exclude<AppRoute, "projects">;
    const route: AppRoute = WORKSPACE_ROUTE_SET.has(tabCandidate)
      ? tabCandidate
      : "batches";
    return { route, projectId };
  }
  return { route: "projects", projectId: null };
}

function buildHashLocation(route: AppRoute, projectId: string | null): string {
  if (route === "projects" || !projectId) {
    return "#/projects";
  }
  return `#/projects/${encodeURIComponent(projectId)}/${route}`;
}

function AppContent() {
  const cache = useProjectCache();

  const [initializing, setInitializing] = useState<boolean>(true);
  const [user, setUser] = useState<UserOut | null>(null);
  const [health, setHealth] = useState<HealthResponse | null>(null);

  const [route, setRoute] = useState<AppRoute>(() => {
    return parseHashLocation(window.location.hash).route;
  });
  const [projects, setProjects] = useState<ProjectOut[]>([]);
  const [loadingProjects, setLoadingProjects] = useState<boolean>(false);
  const [projectsError, setProjectsError] = useState<string | null>(null);
  const [sessionWarning, setSessionWarning] = useState<string | null>(null);
  const [activeProjectId, setActiveProjectId] = useState<string | null>(() => {
    const fromHash = parseHashLocation(window.location.hash).projectId;
    return fromHash ?? window.localStorage.getItem(ACTIVE_PROJECT_STORAGE_KEY);
  });
  const [jobs, setJobs] = useState<BackgroundJobOut[]>([]);

  const syncHash = useCallback((nextRoute: AppRoute, projectId: string | null): void => {
    const targetHash = buildHashLocation(nextRoute, projectId);
    if (window.location.hash !== targetHash) {
      window.location.hash = targetHash;
    }
  }, []);

  const handleNavigate = useCallback(
    (nextRoute: AppRoute, explicitProjectId?: string): void => {
      const targetProjectId = explicitProjectId ?? activeProjectId;
      if (explicitProjectId !== undefined) {
        setActiveProjectId(explicitProjectId);
        window.localStorage.setItem(ACTIVE_PROJECT_STORAGE_KEY, explicitProjectId);
      }
      setRoute(nextRoute);
      syncHash(nextRoute, targetProjectId);
    },
    [activeProjectId, syncHash],
  );

  const handleSelectProject = useCallback(
    (projectId: string): void => {
      setActiveProjectId(projectId);
      window.localStorage.setItem(ACTIVE_PROJECT_STORAGE_KEY, projectId);
      if (route !== "projects") {
        syncHash(route, projectId);
      }
    },
    [route, syncHash],
  );

  // Synchronize browser Back/Forward and manually edited URL hashes
  useEffect(() => {
    function handleHashChange(): void {
      const parsed = parseHashLocation(window.location.hash);
      setRoute(parsed.route);
      if (parsed.projectId !== null) {
        setActiveProjectId(parsed.projectId);
        window.localStorage.setItem(ACTIVE_PROJECT_STORAGE_KEY, parsed.projectId);
      }
    }
    window.addEventListener("hashchange", handleHashChange);
    return () => {
      window.removeEventListener("hashchange", handleHashChange);
    };
  }, []);

  const handleLogout = useCallback((): void => {
    clearTokens();
    cache.clearAll();
    setUser(null);
    setProjects([]);
    setProjectsError(null);
    setSessionWarning(null);
    setJobs([]);
    setRoute("projects");
    syncHash("projects", null);
  }, [cache, syncHash]);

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
      // Ignore transient polling failures
    }
  }, []);

  const loadProjects = useCallback(async (): Promise<void> => {
    setLoadingProjects(true);
    setProjectsError(null);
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
    } catch (err: unknown) {
      if (err instanceof ApiError) {
        setProjectsError(err.detail);
      } else {
        setProjectsError("Не удалось загрузить список проектов.");
      }
    } finally {
      setLoadingProjects(false);
    }
  }, []);

  const restoreSession = useCallback(async (): Promise<void> => {
    await refreshHealth();
    const token = getStoredAccessToken();
    if (token) {
      try {
        const me = await apiClient.getMe();
        setUser(me);
        setSessionWarning(null);
      } catch (err: unknown) {
        if (err instanceof ApiError && err.status === 401) {
          clearTokens();
          setUser(null);
          setSessionWarning(null);
        } else {
          const detail =
            err instanceof ApiError ? err.detail : "нет ответа от сервера";
          setSessionWarning(`Не удалось проверить сессию (${detail}).`);
        }
      }
    }
    setInitializing(false);
  }, [refreshHealth]);

  useEffect(() => {
    setUnauthorizedHandler(handleLogout);
    return () => {
      setUnauthorizedHandler(null);
    };
  }, [handleLogout]);

  useEffect(() => {
    void restoreSession();
  }, [restoreSession]);

  useEffect(() => {
    if (user === null) {
      return;
    }
    if (!window.location.hash) {
      syncHash(route, activeProjectId);
    }
    void loadProjects();
    void refreshJobs();
  }, [user, loadProjects, refreshJobs]);

  function handleProjectCreated(created: ProjectOut): void {
    setProjects((prev) => [created, ...prev]);
    setActiveProjectId(created.id);
    window.localStorage.setItem(ACTIVE_PROJECT_STORAGE_KEY, created.id);
  }

  if (initializing) {
    return (
      <div className="login-viewport">
        <div className="muted">Загрузка…</div>
      </div>
    );
  }

  if (user === null) {
    return (
      <LoginPage
        health={health}
        sessionWarning={sessionWarning}
        onRetrySession={restoreSession}
        onLoginSuccess={(loggedInUser) => {
          setSessionWarning(null);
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
      onNavigate={handleNavigate}
      projects={projects}
      activeProjectId={activeProjectId}
      onSelectProject={handleSelectProject}
      health={health}
      jobs={jobs}
      onRefreshJobs={refreshJobs}
      onLogout={handleLogout}
    >
      {projectsError !== null && route !== "projects" && (
        <div className="banner banner-err" role="alert">
          <span>{projectsError}</span>
          <button
            type="button"
            className="btn-secondary btn-xs"
            onClick={() => void loadProjects()}
          >
            Повторить
          </button>
        </div>
      )}

      {route === "projects" && (
        <div className="workspace-view" key="view-projects">
          <ProjectsPage
            projects={projects}
            activeProjectId={activeProjectId}
            loading={loadingProjects}
            projectsError={projectsError}
            onRetryProjects={loadProjects}
            onSelectProject={handleSelectProject}
            onProjectCreated={handleProjectCreated}
            onJobsUpdated={refreshJobs}
            onNavigate={handleNavigate}
          />
        </div>
      )}

      {route === "batches" && (
        <div className="workspace-view" key={`view-batches-${activeProjectId ?? "none"}`}>
          {activeProject !== null ? (
            <BatchLogPage project={activeProject} onJobsUpdated={refreshJobs} />
          ) : (
            <div className="surface">
              <div className="empty-block">
                <p>Выберите проект, чтобы открыть журнал замесов.</p>
                <button
                  type="button"
                  className="btn-primary btn-sm"
                  onClick={() => handleNavigate("projects")}
                >
                  К списку проектов
                </button>
              </div>
            </div>
          )}
        </div>
      )}

      {route === "materials" && (
        <div className="workspace-view" key={`view-materials-${activeProjectId ?? "none"}`}>
          {activeProject !== null ? (
            <MaterialsEditorPage project={activeProject} />
          ) : (
            <div className="surface">
              <div className="empty-block">
                <p>Выберите проект, чтобы настроить сырьё и допуски ГОСТ/ТУ.</p>
                <button
                  type="button"
                  className="btn-primary btn-sm"
                  onClick={() => handleNavigate("projects")}
                >
                  К списку проектов
                </button>
              </div>
            </div>
          )}
        </div>
      )}

      {route === "model" && (
        <div className="workspace-view" key={`view-model-${activeProjectId ?? "none"}`}>
          {activeProject !== null ? (
            <ModelAndDesignPage
              project={activeProject}
              onJobsUpdated={refreshJobs}
              onNavigate={handleNavigate}
            />
          ) : (
            <div className="surface">
              <div className="empty-block">
                <p>Выберите проект, чтобы проверить модель и подобрать рецептуры.</p>
                <button
                  type="button"
                  className="btn-primary btn-sm"
                  onClick={() => handleNavigate("projects")}
                >
                  К списку проектов
                </button>
              </div>
            </div>
          )}
        </div>
      )}

      {route === "molecules" && (
        <div className="workspace-view" key={`view-molecules-${activeProjectId ?? "none"}`}>
          {activeProject !== null ? (
            <MolecularDesignPage project={activeProject} onJobsUpdated={refreshJobs} />
          ) : (
            <div className="surface">
              <div className="empty-block">
                <p>Выберите проект, чтобы перейти к подбору молекулярных аналогов.</p>
                <button
                  type="button"
                  className="btn-primary btn-sm"
                  onClick={() => handleNavigate("projects")}
                >
                  К списку проектов
                </button>
              </div>
            </div>
          )}
        </div>
      )}
    </AppShell>
  );
}

export function App() {
  return (
    <ProjectCacheProvider>
      <AppContent />
    </ProjectCacheProvider>
  );
}
