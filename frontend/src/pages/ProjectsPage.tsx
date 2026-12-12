import { useState } from "react";
import type { FormEvent } from "react";
import { ApiError, apiClient } from "../api/client";
import { INDUSTRIAL_VERTICALS } from "../api/types";
import type { ProjectOut } from "../api/types";
import type { AppRoute } from "../components/AppShell";

interface ProjectsPageProps {
  projects: ProjectOut[];
  activeProjectId: string | null;
  loading: boolean;
  onSelectProject: (projectId: string) => void;
  onProjectCreated: (project: ProjectOut) => void;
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
  onNavigate,
}: ProjectsPageProps) {
  const [name, setName] = useState<string>("");
  const [vertical, setVertical] = useState<string>(INDUSTRIAL_VERTICALS[0].value);
  const [description, setDescription] = useState<string>("");
  const [epsilon, setEpsilon] = useState<string>("0.5");
  const [creating, setCreating] = useState<boolean>(false);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [successMessage, setSuccessMessage] = useState<string | null>(null);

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
              Выберите проект для загрузки исторических журналов или настройки прайс-листа сырья
            </p>
          </div>
          <span className="chip chip-mono">Всего: {projects.length}</span>
        </div>

        <div className="table-wrap">
          {loading ? (
            <div className="empty-state">Загрузка списка проектов...</div>
          ) : projects.length === 0 ? (
            <div className="empty-state">
              Проектов пока нет. Создайте первый проект выше, чтобы приступить к загрузке данных.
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
                            className="btn btn-sm btn-primary"
                            onClick={() => {
                              onSelectProject(project.id);
                              onNavigate("etl");
                            }}
                          >
                            Загрузка и ETL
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
