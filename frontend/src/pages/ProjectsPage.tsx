import { useCallback, useDeferredValue, useEffect, useMemo, useState } from "react";
import type { FormEvent } from "react";
import { ApiError, apiClient } from "../api/client";
import { INDUSTRIAL_VERTICALS } from "../api/types";
import type {
  DataProvenance,
  DemoTemplateOut,
  ProjectOut,
} from "../api/types";
import type { AppRoute } from "../components/AppShell";
import { useBodyScrollLock, useEscapeKey } from "../components/useEscapeKey";

interface ProjectsPageProps {
  projects: ProjectOut[];
  activeProjectId: string | null;
  loading: boolean;
  projectsError: string | null;
  onRetryProjects: () => Promise<void>;
  onSelectProject: (projectId: string) => void;
  onProjectCreated: (project: ProjectOut) => void;
  onJobsUpdated: () => Promise<void>;
  onNavigate: (route: AppRoute, projectId?: string) => void;
}

interface ProjectStats {
  totalBatches: number;
  latestR2: number | null;
  hasOptimization: boolean;
  bestSavingsRub: number | null;
  bestSavingsPct: number | null;
}

function getVerticalLabel(code: string): string {
  const found = INDUSTRIAL_VERTICALS.find((v) => v.value === code);
  return found ? found.label : code;
}

function formatDate(iso: string): string {
  const parsed = new Date(iso);
  if (Number.isNaN(parsed.getTime())) {
    return iso;
  }
  return parsed.toLocaleDateString("ru-RU", {
    day: "2-digit",
    month: "2-digit",
    year: "numeric",
  });
}

export function ProjectsPage({
  projects,
  activeProjectId,
  loading,
  projectsError,
  onRetryProjects,
  onSelectProject,
  onProjectCreated,
  onJobsUpdated,
  onNavigate,
}: ProjectsPageProps) {
  const [searchQuery, setSearchQuery] = useState<string>("");
  const [statsByProject, setStatsByProject] = useState<Record<string, ProjectStats>>({});

  // Create project modal
  const [createOpen, setCreateOpen] = useState<boolean>(false);
  const [name, setName] = useState<string>("");
  const [vertical, setVertical] = useState<string>(INDUSTRIAL_VERTICALS[0].value);
  const [epsilonStr, setEpsilonStr] = useState<string>("0.5");
  const [description, setDescription] = useState<string>("");
  const [creating, setCreating] = useState<boolean>(false);
  const [createError, setCreateError] = useState<string | null>(null);

  // Demo templates modal / slide-over
  const [demosOpen, setDemosOpen] = useState<boolean>(false);
  const [templates, setTemplates] = useState<DemoTemplateOut[]>([]);
  const [loadingTemplates, setLoadingTemplates] = useState<boolean>(false);
  const [templatesError, setTemplatesError] = useState<string | null>(null);
  const [demoVertical, setDemoVertical] = useState<string>("all");
  const [demoProvenance, setDemoProvenance] = useState<"all" | DataProvenance>("all");
  const [demoSearch, setDemoSearch] = useState<string>("");
  const [runAutoPipeline, setRunAutoPipeline] = useState<boolean>(true);
  const [deployingTemplateId, setDeployingTemplateId] = useState<string | null>(null);
  const [deployError, setDeployError] = useState<string | null>(null);

  const closeModals = useCallback((): void => {
    if (!creating && deployingTemplateId === null) {
      setCreateOpen(false);
      setDemosOpen(false);
    }
  }, [creating, deployingTemplateId]);

  useEscapeKey(createOpen || demosOpen, closeModals);
  useBodyScrollLock(createOpen || demosOpen);

  // Lightweight per-project summary hydration (batches + model status)
  useEffect(() => {
    let cancelled = false;
    const missing = projects.filter((p) => statsByProject[p.id] === undefined);
    if (missing.length === 0) {
      return;
    }

    async function hydrate(): Promise<void> {
      const slice = missing.slice(0, 20);
      const entries = await Promise.all(
        slice.map(async (project): Promise<[string, ProjectStats] | null> => {
          try {
            const [summary, retrotests, optimizations] = await Promise.all([
              apiClient.getEtlSummary(project.id),
              apiClient.listRetrotests(project.id),
              apiClient.listOptimizations(project.id),
            ]);
            const latestSuccess = retrotests.find((r) => r.status === "SUCCEEDED");
            let latestR2: number | null = null;
            if (latestSuccess && latestSuccess.metrics.length > 0) {
              const sumR2 = latestSuccess.metrics.reduce((acc, m) => acc + m.r2, 0);
              latestR2 = sumR2 / latestSuccess.metrics.length;
            }
            const latestOpt = optimizations.find((o) => o.status === "SUCCEEDED") ?? null;
            const hasOptimization = latestOpt !== null;
            return [
              project.id,
              {
                totalBatches: summary.total_batches,
                latestR2,
                hasOptimization,
                bestSavingsRub: latestOpt?.best_savings_rub_per_ton ?? null,
                bestSavingsPct: latestOpt?.best_savings_pct ?? null,
              },
            ];
          } catch {
            return null;
          }
        }),
      );
      if (cancelled) {
        return;
      }
      setStatsByProject((prev) => {
        const next = { ...prev };
        for (const entry of entries) {
          if (entry !== null) {
            next[entry[0]] = entry[1];
          }
        }
        return next;
      });
    }

    void hydrate();
    return () => {
      cancelled = true;
    };
  }, [projects, statsByProject]);

  // Load demo templates lazily when opening the drawer
  useEffect(() => {
    if (!demosOpen || templates.length > 0) {
      return;
    }
    let cancelled = false;
    setLoadingTemplates(true);
    setTemplatesError(null);
    void apiClient
      .listDemoTemplates()
      .then((list) => {
        if (!cancelled) {
          setTemplates(list);
        }
      })
      .catch((err: unknown) => {
        if (!cancelled) {
          setTemplatesError(
            err instanceof ApiError
              ? err.detail
              : "Не удалось загрузить список эталонных кейсов.",
          );
        }
      })
      .finally(() => {
        if (!cancelled) {
          setLoadingTemplates(false);
        }
      });
    return () => {
      cancelled = true;
    };
  }, [demosOpen, templates.length]);

  const deferredSearchQuery = useDeferredValue(searchQuery);
  const deferredDemoSearch = useDeferredValue(demoSearch);

  const filteredProjects = useMemo(() => {
    const q = deferredSearchQuery.trim().toLowerCase();
    if (!q) {
      return projects;
    }
    return projects.filter(
      (p) =>
        p.name.toLowerCase().includes(q) ||
        getVerticalLabel(p.vertical).toLowerCase().includes(q) ||
        (p.description ?? "").toLowerCase().includes(q),
    );
  }, [projects, deferredSearchQuery]);

  const filteredTemplates = useMemo(() => {
    const q = deferredDemoSearch.trim().toLowerCase();
    return templates.filter((t) => {
      if (demoVertical !== "all" && t.vertical !== demoVertical) {
        return false;
      }
      if (demoProvenance !== "all" && t.data_provenance !== demoProvenance) {
        return false;
      }
      if (q.length > 0) {
        const hay = `${t.title} ${t.vertical_label_ru} ${t.source_name} ${t.target_names.join(" ")}`.toLowerCase();
        if (!hay.includes(q)) {
          return false;
        }
      }
      return true;
    });
  }, [templates, demoVertical, demoProvenance, deferredDemoSearch]);

  async function handleCreateProject(event: FormEvent<HTMLFormElement>): Promise<void> {
    event.preventDefault();
    setCreateError(null);

    const trimmedName = name.trim();
    if (!trimmedName) {
      setCreateError("Укажите название проекта.");
      return;
    }

    const eps = Number(epsilonStr.replace(",", "."));
    if (!Number.isFinite(eps) || eps < 0 || eps > 10) {
      setCreateError("Допуск баланса масс должен быть от 0 до 10%.");
      return;
    }

    setCreating(true);
    try {
      const created = await apiClient.createProject({
        name: trimmedName,
        vertical,
        description: description.trim().length > 0 ? description.trim() : null,
        mass_balance_epsilon: eps,
      });
      onProjectCreated(created);
      setName("");
      setDescription("");
      setCreateOpen(false);
      onNavigate("batches", created.id);
    } catch (err: unknown) {
      setCreateError(
        err instanceof ApiError ? err.detail : "Не удалось создать проект.",
      );
    } finally {
      setCreating(false);
    }
  }

  async function handleDeployTemplate(template: DemoTemplateOut): Promise<void> {
    setDeployError(null);
    setDeployingTemplateId(template.template_id);
    try {
      const result = await apiClient.createProjectFromDemo(template.template_id, {
        run_retrotest: runAutoPipeline,
        run_optimization: runAutoPipeline,
        retrotest_mode: "kfold",
        n_candidates: 8,
      });
      onProjectCreated(result.project);
      await onJobsUpdated();
      setDemosOpen(false);
      onNavigate(runAutoPipeline ? "model" : "batches", result.project.id);
    } catch (err: unknown) {
      setDeployError(
        err instanceof ApiError
          ? err.detail
          : "Не удалось развернуть эталонный кейс.",
      );
    } finally {
      setDeployingTemplateId(null);
    }
  }

  function handleOpenProject(project: ProjectOut): void {
    onSelectProject(project.id);
    const stats = statsByProject[project.id];
    if (stats && (stats.hasOptimization || stats.latestR2 !== null)) {
      onNavigate("model", project.id);
    } else {
      onNavigate("batches", project.id);
    }
  }

  return (
    <div className="stack">
      <div className="page-bar">
        <div className="page-bar-title">
          <h1>Проекты</h1>
          <span className="count-muted">{projects.length}</span>
        </div>

        {projects.length > 0 && (
          <div className="inline-row">
            <input
              type="search"
              className="input input-sm"
              style={{ width: 260 }}
              placeholder="Поиск по названию или отрасли…"
              aria-label="Поиск проектов"
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
            />
            <button
              type="button"
              className="btn-secondary btn-sm"
              onClick={() => {
                setDeployError(null);
                setDemosOpen(true);
              }}
            >
              Эталонные кейсы
            </button>
            <button
              type="button"
              className="btn-primary btn-sm"
              onClick={() => {
                setCreateError(null);
                setCreateOpen(true);
              }}
            >
              + Новый проект
            </button>
          </div>
        )}
      </div>

      {projectsError !== null && (
        <div className="banner banner-err" role="alert">
          <span>{projectsError}</span>
          <button
            type="button"
            className="btn-secondary btn-xs"
            onClick={() => void onRetryProjects()}
          >
            Повторить
          </button>
        </div>
      )}

      <section className="surface" aria-label="Реестр проектов">
        {loading && projects.length === 0 ? (
          <div className="empty-block">
            <p>Загрузка проектов…</p>
          </div>
        ) : projects.length === 0 ? (
          <div className="empty-block">
            <p>
              Проектов пока нет. Создайте новый рецептурный проект или разверните
              один из готовых эталонных кейсов.
            </p>
            <div className="inline-row">
              <button
                type="button"
                className="btn-primary btn-sm"
                onClick={() => setCreateOpen(true)}
              >
                + Новый проект
              </button>
              <button
                type="button"
                className="btn-secondary btn-sm"
                onClick={() => setDemosOpen(true)}
              >
                Эталонные кейсы
              </button>
            </div>
          </div>
        ) : filteredProjects.length === 0 ? (
          <div className="empty-block">
            <p>По запросу «{searchQuery}» проекты не найдены.</p>
          </div>
        ) : (
          <div className="table-scroll">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Проект</th>
                  <th>Отрасль</th>
                  <th className="num">Замесов</th>
                  <th>Статус модели</th>
                  <th className="num">Обновлён</th>
                  <th className="num">Открыть</th>
                </tr>
              </thead>
              <tbody>
                {filteredProjects.map((project) => {
                  const stats = statsByProject[project.id];
                  const isActive = project.id === activeProjectId;
                  return (
                    <tr
                      key={project.id}
                      className={`is-clickable ${isActive ? "is-selected" : ""}`}
                      onClick={() => handleOpenProject(project)}
                    >
                      <td>
                        <div className="cell-primary">{project.name}</div>
                        {project.description && (
                          <div className="cell-sub">{project.description}</div>
                        )}
                      </td>
                      <td className="secondary">{getVerticalLabel(project.vertical)}</td>
                      <td className="num mono">
                        {stats ? stats.totalBatches : "—"}
                      </td>
                      <td>
                        {stats === undefined ? (
                          <span className="muted">—</span>
                        ) : stats.hasOptimization ? (
                          <div className="inline-row" style={{ gap: 6 }}>
                            <span className="status-tag is-ok">
                              <span className="status-dot" aria-hidden="true" />
                              Подбор готов
                              {stats.latestR2 !== null
                                ? ` · R² ${stats.latestR2.toFixed(2)}`
                                : ""}
                            </span>
                            {stats.bestSavingsRub !== null && (
                              <span
                                className={`project-savings-tag mono ${
                                  stats.bestSavingsRub > 0
                                    ? "delta-pos"
                                    : stats.bestSavingsRub < 0
                                      ? "delta-neg"
                                      : "muted"
                                }`}
                                title="Лучшая найденная экономия к базовой рецептуре"
                              >
                                {stats.bestSavingsRub > 0 ? "−" : "+"}
                                {Math.round(Math.abs(stats.bestSavingsRub)).toLocaleString(
                                  "ru-RU",
                                )}{" "}
                                ₽/т
                                {stats.bestSavingsPct !== null
                                  ? ` (${stats.bestSavingsPct > 0 ? "−" : "+"}${Math.abs(
                                      stats.bestSavingsPct,
                                    ).toFixed(1)}%)`
                                  : ""}
                              </span>
                            )}
                          </div>
                        ) : stats.latestR2 !== null ? (
                          <span className="status-tag is-accent">
                            <span className="status-dot" aria-hidden="true" />
                            Проверена · R² {stats.latestR2.toFixed(2)}
                          </span>
                        ) : stats.totalBatches > 0 ? (
                          <span className="status-tag is-neutral">
                            <span className="status-dot" aria-hidden="true" />
                            Данные загружены
                          </span>
                        ) : (
                          <span className="muted">Нет замесов</span>
                        )}
                      </td>
                      <td className="num muted">{formatDate(project.updated_at)}</td>
                      <td
                        className="num"
                        onClick={(e) => e.stopPropagation()}
                      >
                        <button
                          type="button"
                          className="btn-ghost btn-xs"
                          onClick={() => handleOpenProject(project)}
                        >
                          Открыть →
                        </button>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </section>

      {/* Modal: + Новый проект */}
      {createOpen && (
        <div
          className="overlay-backdrop is-center"
          role="presentation"
          onClick={closeModals}
        >
          <div
            className="modal-dialog"
            role="dialog"
            aria-modal="true"
            aria-label="Новый проект"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="modal-header">
              <h2>Новый проект</h2>
              <button
                type="button"
                className="icon-close-btn"
                aria-label="Закрыть окно"
                onClick={closeModals}
              >
                ×
              </button>
            </div>

            <form onSubmit={(e) => void handleCreateProject(e)}>
              <div className="modal-body">
                {createError !== null && (
                  <div className="banner banner-err" role="alert">
                    <span>{createError}</span>
                  </div>
                )}

                <div className="field">
                  <label htmlFor="new-project-name" className="field-label">
                    Название проекта
                  </label>
                  <input
                    id="new-project-name"
                    type="text"
                    className="input"
                    placeholder="Например: ПП-компаунд Т20 для бамперов"
                    value={name}
                    onChange={(e) => setName(e.target.value)}
                    disabled={creating}
                    autoFocus
                    required
                  />
                </div>

                <div className="form-grid-2">
                  <div className="field">
                    <label htmlFor="new-project-vertical" className="field-label">
                      Отрасль
                    </label>
                    <select
                      id="new-project-vertical"
                      className="select"
                      value={vertical}
                      onChange={(e) => setVertical(e.target.value)}
                      disabled={creating}
                    >
                      {INDUSTRIAL_VERTICALS.map((v) => (
                        <option key={v.value} value={v.value}>
                          {v.label}
                        </option>
                      ))}
                    </select>
                  </div>

                  <div className="field">
                    <label htmlFor="new-project-eps" className="field-label">
                      Допуск суммы рецептуры, ±%
                    </label>
                    <input
                      id="new-project-eps"
                      type="text"
                      className="input mono"
                      value={epsilonStr}
                      onChange={(e) => setEpsilonStr(e.target.value)}
                      disabled={creating}
                    />
                  </div>
                </div>

                <div className="field">
                  <label htmlFor="new-project-desc" className="field-label">
                    Примечание (необязательно)
                  </label>
                  <textarea
                    id="new-project-desc"
                    className="textarea"
                    placeholder="Марка продукта, целевые требования ГОСТ/ТУ"
                    value={description}
                    onChange={(e) => setDescription(e.target.value)}
                    disabled={creating}
                  />
                </div>
              </div>

              <div className="modal-footer">
                <button
                  type="button"
                  className="btn-secondary btn-sm"
                  disabled={creating}
                  onClick={closeModals}
                >
                  Отмена
                </button>
                <button
                  type="submit"
                  className="btn-primary btn-sm"
                  disabled={creating}
                >
                  {creating ? "Создание…" : "Создать проект"}
                </button>
              </div>
            </form>
          </div>
        </div>
      )}

      {/* Slide-over: Эталонные кейсы */}
      {demosOpen && (
        <div
          className="overlay-backdrop"
          role="presentation"
          onClick={closeModals}
        >
          <aside
            className="slide-over slide-over-lg"
            role="dialog"
            aria-modal="true"
            aria-label="Эталонные кейсы"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="slide-over-header">
              <h2>Эталонные кейсы ({templates.length})</h2>
              <button
                type="button"
                className="icon-close-btn"
                aria-label="Закрыть панель эталонных кейсов"
                onClick={closeModals}
              >
                ×
              </button>
            </div>

            <div className="slide-over-body">
              <div className="stack-sm">
                <div className="toolbar">
                  <div className="segmented" role="tablist" aria-label="Фильтр по отрасли">
                    <button
                      type="button"
                      className={`segmented-btn ${demoVertical === "all" ? "is-active" : ""}`}
                      onClick={() => setDemoVertical("all")}
                    >
                      Все отрасли
                    </button>
                    {INDUSTRIAL_VERTICALS.map((v) => (
                      <button
                        key={v.value}
                        type="button"
                        className={`segmented-btn ${demoVertical === v.value ? "is-active" : ""}`}
                        onClick={() => setDemoVertical(v.value)}
                      >
                        {v.label.split(",")[0]}
                      </button>
                    ))}
                  </div>
                </div>

                <div className="toolbar">
                  <div className="inline-row" style={{ flex: "1 1 auto" }}>
                    <input
                      type="search"
                      className="input input-sm"
                      style={{ flex: "1 1 260px", minWidth: 260, maxWidth: 340 }}
                      placeholder="Фильтр по названию или свойству…"
                      value={demoSearch}
                      onChange={(e) => setDemoSearch(e.target.value)}
                    />
                    <select
                      aria-label="Источник данных"
                      className="select select-sm select-auto"
                      style={{ minWidth: 175 }}
                      value={demoProvenance}
                      onChange={(e) =>
                        setDemoProvenance(e.target.value as "all" | DataProvenance)
                      }
                    >
                      <option value="all">Все источники</option>
                      <option value="open_real_lab">Открытые данные</option>
                      <option value="synthetic_demo">Учебный кейс</option>
                    </select>
                  </div>

                  <label className="checkbox-row">
                    <input
                      type="checkbox"
                      checked={runAutoPipeline}
                      onChange={(e) => setRunAutoPipeline(e.target.checked)}
                    />
                    Сразу проверить модель и подобрать рецептуры
                  </label>
                </div>
              </div>

              {templatesError !== null && (
                <div className="banner banner-err" role="alert">
                  <span>{templatesError}</span>
                </div>
              )}

              {deployError !== null && (
                <div className="banner banner-err" role="alert">
                  <span>{deployError}</span>
                </div>
              )}

              {loadingTemplates ? (
                <div className="empty-inline">Загрузка каталога кейсов…</div>
              ) : filteredTemplates.length === 0 ? (
                <div className="empty-inline">Кейсы по заданному фильтру не найдены.</div>
              ) : (
                <div className="surface">
                  <div className="table-scroll">
                    <table className="data-table">
                      <thead>
                        <tr>
                          <th>Кейс и свойства</th>
                          <th>Источник</th>
                          <th className="num">Замесов</th>
                          <th className="num">Сырья</th>
                          <th className="num">Действие</th>
                        </tr>
                      </thead>
                      <tbody>
                        {filteredTemplates.map((tpl) => {
                          const isBusy = deployingTemplateId === tpl.template_id;
                          return (
                            <tr key={tpl.template_id}>
                              <td>
                                <div className="cell-primary">{tpl.title}</div>
                                <div className="cell-sub">
                                  {tpl.vertical_label_ru} · {tpl.target_names.join(", ")}
                                </div>
                              </td>
                              <td>
                                <span
                                  className={`inline-badge ${
                                    tpl.data_provenance === "open_real_lab"
                                      ? "is-ok"
                                      : ""
                                  }`}
                                >
                                  {tpl.data_provenance === "open_real_lab"
                                    ? "Открытые данные"
                                    : "Учебный кейс"}
                                </span>
                                <div className="cell-sub">{tpl.license}</div>
                              </td>
                              <td className="num mono">{tpl.n_batches_demo}</td>
                              <td className="num mono">{tpl.ingredient_count}</td>
                              <td className="num">
                                <button
                                  type="button"
                                  className="btn-primary btn-xs"
                                  disabled={deployingTemplateId !== null}
                                  onClick={() => void handleDeployTemplate(tpl)}
                                >
                                  {isBusy ? "Развёртывание…" : "Развернуть"}
                                </button>
                              </td>
                            </tr>
                          );
                        })}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}
            </div>
          </aside>
        </div>
      )}
    </div>
  );
}
