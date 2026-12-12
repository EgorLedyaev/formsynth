import { useCallback, useEffect, useState } from "react";
import type { FormEvent } from "react";
import { ApiError, apiClient } from "../api/client";
import { INDUSTRIAL_VERTICALS } from "../api/types";
import type { DemoTemplateOut, ProjectOut, SplitMode } from "../api/types";
import type { AppRoute } from "../components/AppShell";

interface ProjectsPageProps {
  projects: ProjectOut[];
  activeProjectId: string | null;
  loading: boolean;
  onSelectProject: (projectId: string) => void;
  onProjectCreated: (project: ProjectOut) => void;
  onJobsUpdated: () => Promise<void>;
  onNavigate: (route: AppRoute) => void;
}

function getVerticalLabel(value: string): string {
  const match = INDUSTRIAL_VERTICALS.find((v) => v.value === value);
  return match ? match.label : value;
}

function formatDate(iso: string): string {
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) {
    return iso;
  }
  return date.toLocaleDateString("ru-RU", {
    day: "2-digit",
    month: "2-digit",
    year: "numeric",
  });
}

export function ProjectsPage({
  projects,
  activeProjectId,
  loading,
  onSelectProject,
  onProjectCreated,
  onJobsUpdated,
  onNavigate,
}: ProjectsPageProps) {
  const [demoTemplates, setDemoTemplates] = useState<DemoTemplateOut[]>([]);
  const [loadingDemos, setLoadingDemos] = useState<boolean>(true);
  const [demoLoadError, setDemoLoadError] = useState<string | null>(null);
  const [demoLaunchError, setDemoLaunchError] = useState<string | null>(null);
  const [autoRun, setAutoRun] = useState<boolean>(true);
  const [demoSplitMode, setDemoSplitMode] = useState<SplitMode>("kfold");
  const [launchingTemplateId, setLaunchingTemplateId] = useState<string | null>(null);

  const [name, setName] = useState<string>("");
  const [vertical, setVertical] = useState<string>(INDUSTRIAL_VERTICALS[0].value);
  const [description, setDescription] = useState<string>("");
  const [epsilon, setEpsilon] = useState<string>("0.5");
  const [creating, setCreating] = useState<boolean>(false);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [successMessage, setSuccessMessage] = useState<string | null>(null);

  const loadDemoTemplates = useCallback(async (): Promise<void> => {
    setLoadingDemos(true);
    setDemoLoadError(null);
    try {
      const list = await apiClient.listDemoTemplates();
      setDemoTemplates(list);
    } catch (err: unknown) {
      if (err instanceof ApiError) {
        setDemoLoadError(err.detail);
      } else {
        setDemoLoadError("Не удалось загрузить каталог демо-шаблонов.");
      }
    } finally {
      setLoadingDemos(false);
    }
  }, []);

  useEffect(() => {
    let active = true;
    void (async () => {
      setLoadingDemos(true);
      setDemoLoadError(null);
      try {
        const list = await apiClient.listDemoTemplates();
        if (active) {
          setDemoTemplates(list);
        }
      } catch (err: unknown) {
        if (active) {
          if (err instanceof ApiError) {
            setDemoLoadError(err.detail);
          } else {
            setDemoLoadError("Не удалось загрузить каталог демо-шаблонов.");
          }
        }
      } finally {
        if (active) {
          setLoadingDemos(false);
        }
      }
    })();

    return () => {
      active = false;
    };
  }, []);

  async function handleLaunchDemo(tpl: DemoTemplateOut): Promise<void> {
    setDemoLaunchError(null);
    setLaunchingTemplateId(tpl.template_id);
    try {
      const res = await apiClient.createProjectFromDemo(tpl.template_id, {
        run_retrotest: autoRun,
        run_optimization: autoRun,
        retrotest_mode: demoSplitMode,
        n_candidates: 8,
      });
      onProjectCreated(res.project);
      void onJobsUpdated();
      if (res.optimization_run !== null) {
        onNavigate("optimization");
      } else if (res.retrotest_run !== null) {
        onNavigate("retrotest");
      } else {
        onNavigate("etl");
      }
    } catch (err: unknown) {
      if (err instanceof ApiError) {
        setDemoLaunchError(err.detail);
      } else {
        setDemoLaunchError(`Не удалось развернуть демо-проект «${tpl.title}».`);
      }
    } finally {
      setLaunchingTemplateId(null);
    }
  }

  async function handleCreateProject(
    event: FormEvent<HTMLFormElement>,
  ): Promise<void> {
    event.preventDefault();
    setErrorMessage(null);
    setSuccessMessage(null);

    const trimmedName = name.trim();
    if (!trimmedName) {
      setErrorMessage("Введите название рецептурного проекта.");
      return;
    }

    const parsedEpsilon = Number.parseFloat(epsilon.replace(",", "."));
    if (Number.isNaN(parsedEpsilon) || parsedEpsilon <= 0 || parsedEpsilon > 10) {
      setErrorMessage("Допуск баланса масс ε должен быть в диапазоне (0; 10] %.");
      return;
    }

    setCreating(true);
    try {
      const created = await apiClient.createProject({
        name: trimmedName,
        vertical,
        description: description.trim().length > 0 ? description.trim() : null,
        mass_balance_epsilon: parsedEpsilon,
      });
      onProjectCreated(created);
      setName("");
      setDescription("");
      setEpsilon("0.5");
      setSuccessMessage(`Проект «${created.name}» создан и выбран активным.`);
    } catch (err: unknown) {
      if (err instanceof ApiError) {
        setErrorMessage(err.detail);
      } else {
        setErrorMessage("Ошибка при создании проекта.");
      }
    } finally {
      setCreating(false);
    }
  }

  return (
    <>
      <section className="panel" aria-label="Демо-проекты в 1 клик">
        <div className="panel-header">
          <div>
            <h2 className="panel-title">Демо-проекты в 1 клик</h2>
            <p className="panel-subtitle">
              Готовые рецептурные кейсы с предзагруженным справочником сырья, допусками и журналом лабораторных замесов
            </p>
          </div>
          <span className="chip chip-mono">Шаблонов: {demoTemplates.length}</span>
        </div>

        <div className="panel-body">
          <div className="demo-launch-bar">
            <label className="checkbox-row">
              <input
                type="checkbox"
                checked={autoRun}
                onChange={(e) => setAutoRun(e.target.checked)}
                disabled={launchingTemplateId !== null}
              />
              <span>Сразу запустить слепой ретро-тест и Парето-оптимизацию</span>
            </label>

            {autoRun && (
              <div className="demo-split-picker">
                <span className="field-label">Схема ретро-теста:</span>
                <div
                  className="segmented-control"
                  role="group"
                  aria-label="Схема разбиения для демо-проекта"
                >
                  <button
                    type="button"
                    className={`segmented-btn ${demoSplitMode === "kfold" ? "is-active" : ""}`}
                    aria-pressed={demoSplitMode === "kfold"}
                    disabled={launchingTemplateId !== null}
                    onClick={() => setDemoSplitMode("kfold")}
                  >
                    K-Fold
                  </button>
                  <button
                    type="button"
                    className={`segmented-btn ${demoSplitMode === "time_split" ? "is-active" : ""}`}
                    aria-pressed={demoSplitMode === "time_split"}
                    disabled={launchingTemplateId !== null}
                    onClick={() => setDemoSplitMode("time_split")}
                  >
                    Time-Split
                  </button>
                </div>
              </div>
            )}
          </div>

          {demoLaunchError !== null && (
            <div className="alert alert-err" role="alert" style={{ marginBottom: 12 }}>
              <span>{demoLaunchError}</span>
              <button
                type="button"
                className="btn btn-sm"
                onClick={() => setDemoLaunchError(null)}
              >
                Скрыть
              </button>
            </div>
          )}

          {loadingDemos ? (
            <div className="empty-state">Загрузка каталога демо-проектов...</div>
          ) : demoLoadError !== null ? (
            <div className="alert alert-err" role="alert">
              <span>{demoLoadError}</span>
              <button
                type="button"
                className="btn btn-sm"
                onClick={() => void loadDemoTemplates()}
              >
                Повторить
              </button>
            </div>
          ) : demoTemplates.length === 0 ? (
            <div className="empty-state">
              Демо-шаблоны не найдены. Создайте пустой проект ниже.
            </div>
          ) : (
            <div className="demo-grid">
              {demoTemplates.map((tpl) => {
                const isLaunching = launchingTemplateId === tpl.template_id;
                const isOpenDataset = tpl.data_provenance === "open_real_lab";
                return (
                  <article key={tpl.template_id} className="demo-card">
                    <div className="demo-card-meta">
                      {isOpenDataset ? (
                        <span className="chip chip-pass">
                          Открытый датасет · {tpl.license}
                        </span>
                      ) : (
                        <span className="chip chip-warn">
                          Учебный кейс (синтетика)
                        </span>
                      )}
                      <span className="demo-card-vertical">
                        {getVerticalLabel(tpl.vertical)}
                      </span>
                    </div>

                    <div className="demo-card-head">
                      <h3 className="demo-card-title">{tpl.title}</h3>
                      <p className="demo-card-desc">{tpl.description}</p>
                    </div>

                    <div className="demo-card-source">
                      <span className="demo-card-source-label">Источник:</span>{" "}
                      <span>{tpl.source_name}</span>
                    </div>

                    <div className="demo-card-specs">
                      <div className="demo-spec-item">
                        <span className="demo-spec-label">Замесов</span>
                        <span className="demo-spec-value mono">
                          {tpl.n_batches_demo}
                          {tpl.n_batches_full !== tpl.n_batches_demo && (
                            <span className="demo-spec-sub">
                              {" "}
                              / {tpl.n_batches_full}
                            </span>
                          )}
                        </span>
                      </div>
                      <div className="demo-spec-item">
                        <span className="demo-spec-label">Компонентов</span>
                        <span className="demo-spec-value mono">
                          {tpl.ingredient_count}
                        </span>
                      </div>
                      <div className="demo-spec-item">
                        <span className="demo-spec-label">Целей</span>
                        <span className="demo-spec-value mono">
                          {tpl.target_names.length}
                        </span>
                      </div>
                      {tpl.has_forbidden_pairs && (
                        <span className="chip chip-warn">Запрещённые пары</span>
                      )}
                    </div>

                    {tpl.target_names.length > 0 && (
                      <div className="chip-group" aria-label="Целевые показатели">
                        {tpl.target_names.map((targetName) => (
                          <span key={targetName} className="chip chip-mono">
                            {targetName}
                          </span>
                        ))}
                      </div>
                    )}

                    {tpl.highlights.length > 0 && (
                      <ul className="demo-card-highlights">
                        {tpl.highlights.map((item) => (
                          <li key={item}>{item}</li>
                        ))}
                      </ul>
                    )}

                    <div className="demo-card-footer">
                      <span className="mono demo-card-id">{tpl.template_id}</span>
                      <button
                        type="button"
                        className="btn btn-primary btn-sm"
                        disabled={launchingTemplateId !== null}
                        aria-busy={isLaunching}
                        onClick={() => void handleLaunchDemo(tpl)}
                      >
                        {isLaunching ? "Развертывание..." : "Развернуть проект"}
                      </button>
                    </div>
                  </article>
                );
              })}
            </div>
          )}
        </div>
      </section>

      <section className="panel">
        <div className="panel-header">
          <div>
            <h2 className="panel-title">Новый рецептурный проект</h2>
            <p className="panel-subtitle">
              Изолированное пространство для справочника сырья, журналов замесов и моделей оптимизации
            </p>
          </div>
        </div>

        <div className="panel-body">
          {errorMessage !== null && (
            <div className="alert alert-err" role="alert" style={{ marginBottom: 12 }}>
              <span>{errorMessage}</span>
            </div>
          )}
          {successMessage !== null && (
            <div className="alert alert-pass" role="status" style={{ marginBottom: 12 }}>
              <span>{successMessage}</span>
            </div>
          )}

          <form onSubmit={(e) => void handleCreateProject(e)} noValidate>
            <div className="form-grid">
              <div className="field">
                <label htmlFor="project-name" className="field-label">
                  Название проекта
                </label>
                <input
                  id="project-name"
                  type="text"
                  className="input"
                  placeholder="Например: Морозостойкий компаунд ПП-Т20"
                  value={name}
                  onChange={(e) => setName(e.target.value)}
                  required
                />
              </div>

              <div className="field">
                <label htmlFor="project-vertical" className="field-label">
                  Промышленная вертикаль
                </label>
                <select
                  id="project-vertical"
                  className="select"
                  value={vertical}
                  onChange={(e) => setVertical(e.target.value)}
                >
                  {INDUSTRIAL_VERTICALS.map((item) => (
                    <option key={item.value} value={item.value}>
                      {item.label}
                    </option>
                  ))}
                </select>
              </div>

              <div className="field" style={{ maxWidth: 210 }}>
                <label htmlFor="project-epsilon" className="field-label">
                  Допуск баланса масс ε (±%)
                </label>
                <input
                  id="project-epsilon"
                  type="number"
                  step="0.05"
                  min="0.01"
                  max="10"
                  className="input input-num"
                  value={epsilon}
                  onChange={(e) => setEpsilon(e.target.value)}
                />
              </div>

              <div className="field">
                <button
                  type="submit"
                  className="btn btn-primary"
                  disabled={creating}
                  aria-busy={creating}
                >
                  {creating ? "Создание..." : "Создать проект"}
                </button>
              </div>
            </div>

            <div className="field" style={{ marginTop: 12 }}>
              <label htmlFor="project-desc" className="field-label">
                Технологическая постановка (опционально)
              </label>
              <textarea
                id="project-desc"
                className="textarea"
                placeholder="Замена импортного эластомера POE-8150 на аналог с сохранением ударной вязкости по Шарпи и снижением себестоимости..."
                value={description}
                onChange={(e) => setDescription(e.target.value)}
              />
            </div>
          </form>
        </div>
      </section>

      <section className="panel">
        <div className="panel-header">
          <div>
            <h2 className="panel-title">Реестр проектов предприятия</h2>
            <p className="panel-subtitle">
              Выберите проект для загрузки исторических журналов, настройки сырья, ретро-теста или оптимизации
            </p>
          </div>
          <span className="chip chip-mono">Всего: {projects.length}</span>
        </div>

        <div className="table-wrap">
          {loading ? (
            <div className="empty-state">Загрузка списка проектов...</div>
          ) : projects.length === 0 ? (
            <div className="empty-state">
              Проектов пока нет. Разверните демо-проект или создайте новый проект выше.
            </div>
          ) : (
            <table className="data-table">
              <thead>
                <tr>
                  <th>Проект</th>
                  <th>Отраслевая вертикаль</th>
                  <th className="num">Допуск ε</th>
                  <th>Обновлён</th>
                  <th>Статус</th>
                  <th>Переход</th>
                </tr>
              </thead>
              <tbody>
                {projects.map((project) => {
                  const isActive = project.id === activeProjectId;
                  return (
                    <tr key={project.id}>
                      <td>
                        <div style={{ fontWeight: 600 }}>{project.name}</div>
                        {project.description && (
                          <div
                            style={{
                              fontSize: 12,
                              color: "var(--ink-muted)",
                              maxWidth: 420,
                            }}
                          >
                            {project.description}
                          </div>
                        )}
                      </td>
                      <td>{getVerticalLabel(project.vertical)}</td>
                      <td className="num mono">±{project.mass_balance_epsilon.toFixed(2)}%</td>
                      <td className="mono" style={{ fontSize: 12.5 }}>
                        {formatDate(project.updated_at)}
                      </td>
                      <td>
                        {isActive ? (
                          <span className="chip chip-accent">Активен</span>
                        ) : (
                          <button
                            type="button"
                            className="btn btn-sm"
                            onClick={() => onSelectProject(project.id)}
                          >
                            Выбрать
                          </button>
                        )}
                      </td>
                      <td>
                        <div className="inline-actions">
                          <button
                            type="button"
                            className="btn btn-sm"
                            onClick={() => {
                              onSelectProject(project.id);
                              onNavigate("materials");
                            }}
                          >
                            Сырьё и допуски
                          </button>
                          <button
                            type="button"
                            className="btn btn-sm"
                            onClick={() => {
                              onSelectProject(project.id);
                              onNavigate("etl");
                            }}
                          >
                            Загрузка и ETL
                          </button>
                          <button
                            type="button"
                            className="btn btn-sm"
                            onClick={() => {
                              onSelectProject(project.id);
                              onNavigate("retrotest");
                            }}
                          >
                            Ретро-тест
                          </button>
                          <button
                            type="button"
                            className="btn btn-sm btn-primary"
                            onClick={() => {
                              onSelectProject(project.id);
                              onNavigate("optimization");
                            }}
                          >
                            Оптимизация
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
  );
}
