import { useCallback, useEffect, useMemo, useState } from "react";
import type { FormEvent } from "react";
import { ApiError, apiClient } from "../api/client";
import { INDUSTRIAL_VERTICALS } from "../api/types";
import type {
  DataProvenance,
  DemoTemplateOut,
  ProjectOut,
  SplitMode,
} from "../api/types";
import type { AppRoute } from "../components/AppShell";

interface ProjectsPageProps {
  projects: ProjectOut[];
  activeProjectId: string | null;
  loading: boolean;
  projectsError: string | null;
  onRetryProjects: () => Promise<void>;
  onSelectProject: (projectId: string) => void;
  onProjectCreated: (project: ProjectOut) => void;
  onJobsUpdated: () => Promise<void>;
  onNavigate: (route: AppRoute) => void;
}

type VerticalFilterValue =
  | "all"
  | "petrochem_specialties"
  | "coatings_construction"
  | "pharma_biotech"
  | "cosmetics_household"
  | "agrochem";

type ProvenanceFilterValue = "all" | DataProvenance;

interface VerticalTabOption {
  value: VerticalFilterValue;
  label: string;
}

interface ProvenancePillOption {
  value: ProvenanceFilterValue;
  label: string;
}

const DEMO_VERTICAL_TABS: readonly VerticalTabOption[] = [
  { value: "all", label: "Все вертикали" },
  { value: "petrochem_specialties", label: "Нефтегаз и полимеры" },
  { value: "coatings_construction", label: "ЛКМ и стройхимия" },
  { value: "pharma_biotech", label: "Фарма и биотех" },
  { value: "cosmetics_household", label: "Косметика и ПАВ" },
  { value: "agrochem", label: "Агрохимия" },
] as const;

const DEMO_PROVENANCE_PILLS: readonly ProvenancePillOption[] = [
  { value: "all", label: "Все источники" },
  { value: "open_real_lab", label: "Открытые лаб. базы" },
  { value: "synthetic_demo", label: "Учебный стенд" },
] as const;

function getVerticalLabel(value: string): string {
  const match = INDUSTRIAL_VERTICALS.find((v) => v.value === value);
  return match ? match.label : value;
}

function matchesDemoSearch(
  tpl: DemoTemplateOut,
  tokens: readonly string[],
): boolean {
  if (tokens.length === 0) {
    return true;
  }
  const haystack = [
    tpl.title,
    tpl.description,
    tpl.source_name,
    tpl.vertical_label_ru,
    ...tpl.tags,
    ...tpl.target_names,
  ]
    .join(" ")
    .toLowerCase();

  return tokens.every((token) => haystack.includes(token));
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
  projectsError,
  onRetryProjects,
  onSelectProject,
  onProjectCreated,
  onJobsUpdated,
  onNavigate,
}: ProjectsPageProps) {
  const [demoTemplates, setDemoTemplates] = useState<DemoTemplateOut[]>([]);
  const [loadingDemos, setLoadingDemos] = useState<boolean>(true);
  const [demoLoadError, setDemoLoadError] = useState<string | null>(null);
  const [demoLaunchError, setDemoLaunchError] = useState<string | null>(null);
  const [runRetrotest, setRunRetrotest] = useState<boolean>(true);
  const [runOptimization, setRunOptimization] = useState<boolean>(true);
  const [demoSplitMode, setDemoSplitMode] = useState<SplitMode>("kfold");
  const [launchingTemplateId, setLaunchingTemplateId] = useState<string | null>(null);

  const [selectedVertical, setSelectedVertical] =
    useState<VerticalFilterValue>("all");
  const [selectedProvenance, setSelectedProvenance] =
    useState<ProvenanceFilterValue>("all");
  const [searchQuery, setSearchQuery] = useState<string>("");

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

  const searchTokens = useMemo<readonly string[]>(() => {
    const trimmed = searchQuery.trim().toLowerCase();
    return trimmed.length > 0 ? trimmed.split(/\s+/) : [];
  }, [searchQuery]);

  const verticalCounts = useMemo<Record<VerticalFilterValue, number>>(() => {
    const counts: Record<VerticalFilterValue, number> = {
      all: 0,
      petrochem_specialties: 0,
      coatings_construction: 0,
      pharma_biotech: 0,
      cosmetics_household: 0,
      agrochem: 0,
    };

    for (const tpl of demoTemplates) {
      if (
        selectedProvenance !== "all" &&
        tpl.data_provenance !== selectedProvenance
      ) {
        continue;
      }
      if (!matchesDemoSearch(tpl, searchTokens)) {
        continue;
      }
      counts.all += 1;
      if (tpl.vertical in counts && tpl.vertical !== "all") {
        counts[tpl.vertical as Exclude<VerticalFilterValue, "all">] += 1;
      }
    }

    return counts;
  }, [demoTemplates, selectedProvenance, searchTokens]);

  const provenanceCounts = useMemo<Record<ProvenanceFilterValue, number>>(() => {
    const counts: Record<ProvenanceFilterValue, number> = {
      all: 0,
      open_real_lab: 0,
      synthetic_demo: 0,
    };

    for (const tpl of demoTemplates) {
      if (selectedVertical !== "all" && tpl.vertical !== selectedVertical) {
        continue;
      }
      if (!matchesDemoSearch(tpl, searchTokens)) {
        continue;
      }
      counts.all += 1;
      counts[tpl.data_provenance] += 1;
    }

    return counts;
  }, [demoTemplates, selectedVertical, searchTokens]);

  const filteredTemplates = useMemo<DemoTemplateOut[]>(() => {
    return demoTemplates.filter((tpl) => {
      if (selectedVertical !== "all" && tpl.vertical !== selectedVertical) {
        return false;
      }
      if (
        selectedProvenance !== "all" &&
        tpl.data_provenance !== selectedProvenance
      ) {
        return false;
      }
      return matchesDemoSearch(tpl, searchTokens);
    });
  }, [demoTemplates, selectedVertical, selectedProvenance, searchTokens]);

  const hasActiveFilters =
    selectedVertical !== "all" ||
    selectedProvenance !== "all" ||
    searchQuery.trim().length > 0;

  function handleResetFilters(): void {
    setSelectedVertical("all");
    setSelectedProvenance("all");
    setSearchQuery("");
  }

  async function handleLaunchDemo(tpl: DemoTemplateOut): Promise<void> {
    setDemoLaunchError(null);
    setLaunchingTemplateId(tpl.template_id);
    try {
      const res = await apiClient.createProjectFromDemo(tpl.template_id, {
        run_retrotest: runRetrotest,
        run_optimization: runOptimization,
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
    if (Number.isNaN(parsedEpsilon) || parsedEpsilon <= 0 || parsedEpsilon > 5) {
      setErrorMessage("Допуск баланса масс ε должен быть в диапазоне (0; 5] %.");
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
              Готовые рецептурные кейсы по 5 отраслевым вертикалям с предзагруженным сырьём, допусками и журналом лабораторных замесов
            </p>
          </div>
          <span className="chip chip-mono">
            {hasActiveFilters
              ? `Показано: ${filteredTemplates.length} из ${demoTemplates.length}`
              : `Шаблонов: ${demoTemplates.length}`}
          </span>
        </div>

        <div className="demo-vertical-tabs-wrap">
          <div
            className="tabs-bar demo-vertical-tabs"
            role="tablist"
            aria-label="Фильтр по отраслевой вертикали"
          >
            {DEMO_VERTICAL_TABS.map((tab) => {
              const isSelected = selectedVertical === tab.value;
              const count = verticalCounts[tab.value];
              return (
                <button
                  key={tab.value}
                  type="button"
                  role="tab"
                  aria-selected={isSelected}
                  className={`tab-btn demo-vertical-tab ${isSelected ? "is-active" : ""}`}
                  onClick={() => setSelectedVertical(tab.value)}
                >
                  <span>{tab.label}</span>
                  <span className="tab-metric-pill mono">{count}</span>
                </button>
              );
            })}
          </div>
        </div>

        <div className="panel-body">
          <div className="demo-filter-toolbar">
            <div
              className="demo-provenance-group"
              role="group"
              aria-label="Фильтр по источнику данных"
            >
              {DEMO_PROVENANCE_PILLS.map((pill) => {
                const isActive = selectedProvenance === pill.value;
                return (
                  <button
                    key={pill.value}
                    type="button"
                    className={`demo-filter-pill ${isActive ? "is-active" : ""}`}
                    aria-pressed={isActive}
                    onClick={() => setSelectedProvenance(pill.value)}
                  >
                    <span>{pill.label}</span>
                    <span className="demo-filter-pill-count mono">
                      {provenanceCounts[pill.value]}
                    </span>
                  </button>
                );
              })}
            </div>

            <div className="demo-search-wrap">
              <label htmlFor="demo-template-search" className="sr-only">
                Поиск по демо-шаблонам
              </label>
              <input
                id="demo-template-search"
                type="search"
                className="input input-sm demo-search-input"
                placeholder="Поиск по названию, источнику, тегам, показателям..."
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
              />
              {searchQuery.length > 0 && (
                <button
                  type="button"
                  className="demo-search-clear"
                  aria-label="Очистить поиск"
                  onClick={() => setSearchQuery("")}
                >
                  ×
                </button>
              )}
            </div>
          </div>

          <div className="demo-launch-bar">
            <div className="demo-launch-checks">
              <label className="checkbox-row">
                <input
                  type="checkbox"
                  checked={runRetrotest}
                  onChange={(e) => setRunRetrotest(e.target.checked)}
                  disabled={launchingTemplateId !== null}
                />
                <span>Запустить ретро-тест</span>
              </label>

              <label className="checkbox-row">
                <input
                  type="checkbox"
                  checked={runOptimization}
                  onChange={(e) => setRunOptimization(e.target.checked)}
                  disabled={launchingTemplateId !== null}
                />
                <span>Запустить Парето-оптимизацию</span>
              </label>
            </div>

            {runRetrotest && (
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
          ) : filteredTemplates.length === 0 ? (
            <div className="demo-empty-filter" role="status">
              <div className="demo-empty-filter-title">
                По текущим фильтрам шаблоны не найдены
              </div>
              <div className="demo-empty-filter-sub">
                Измените поисковый запрос, источник данных или выберите другую вертикаль.
              </div>
              <button
                type="button"
                className="btn btn-sm"
                onClick={handleResetFilters}
              >
                Сбросить фильтры
              </button>
            </div>
          ) : (
            <div className="demo-grid">
              {filteredTemplates.map((tpl) => {
                const isLaunching = launchingTemplateId === tpl.template_id;
                const isOpenDataset = tpl.data_provenance === "open_real_lab";
                const verticalBadgeLabel =
                  tpl.vertical_label_ru.trim().length > 0
                    ? tpl.vertical_label_ru
                    : getVerticalLabel(tpl.vertical);
                const hasNormNote = tpl.normalization_note.trim().length > 0;

                return (
                  <article
                    key={tpl.template_id}
                    className={`demo-card ${isLaunching ? "is-launching" : ""}`}
                  >
                    <div className="demo-card-badges">
                      {isOpenDataset ? (
                        <span className="chip chip-pass">Открытый датасет</span>
                      ) : (
                        <span className="chip chip-warn">Учебный кейс</span>
                      )}
                      <span className="chip chip-accent">{verticalBadgeLabel}</span>
                      <span className="chip chip-mono">{tpl.license}</span>
                      {tpl.has_forbidden_pairs && (
                        <span className="chip chip-err">Запретная пара</span>
                      )}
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
                        <span className="demo-spec-label">Замесы</span>
                        <span className="demo-spec-value mono">
                          {tpl.n_batches_demo}
                          {tpl.n_batches_full !== tpl.n_batches_demo && (
                            <span className="demo-spec-sub">
                              /{tpl.n_batches_full}
                            </span>
                          )}
                        </span>
                      </div>
                      <div className="demo-spec-item">
                        <span className="demo-spec-label">Сырьё</span>
                        <span className="demo-spec-value mono">
                          {tpl.ingredient_count} комп.
                        </span>
                      </div>
                      <div className="demo-spec-item">
                        <span className="demo-spec-label">Цели</span>
                        <span className="demo-spec-value mono">
                          {tpl.target_names.length}
                        </span>
                      </div>
                    </div>

                    {tpl.target_names.length > 0 && (
                      <div className="demo-targets-row" aria-label="Целевые показатели">
                        {tpl.target_names.map((targetName) => (
                          <span
                            key={targetName}
                            className="chip chip-mono demo-target-chip"
                          >
                            {targetName}
                          </span>
                        ))}
                      </div>
                    )}

                    {hasNormNote && (
                      <details className="demo-norm-details">
                        <summary
                          className="demo-norm-summary"
                          title={tpl.normalization_note}
                        >
                          <span className="demo-norm-label">Нормализация:</span>{" "}
                          <span className="demo-norm-preview">
                            {tpl.normalization_note}
                          </span>
                        </summary>
                        <div className="demo-norm-body">
                          <p className="demo-norm-text">{tpl.normalization_note}</p>
                          {tpl.highlights.length > 0 && (
                            <ul className="demo-card-highlights">
                              {tpl.highlights.map((item) => (
                                <li key={item}>{item}</li>
                              ))}
                            </ul>
                          )}
                        </div>
                      </details>
                    )}

                    {tpl.tags.length > 0 && (
                      <div className="demo-tags-row" aria-label="Теги кейса">
                        {tpl.tags.map((tag) => (
                          <span key={tag} className="demo-tag-chip">
                            {tag}
                          </span>
                        ))}
                      </div>
                    )}

                    <div className="demo-card-footer">
                      <button
                        type="button"
                        className="btn btn-primary btn-sm demo-launch-btn"
                        disabled={launchingTemplateId !== null}
                        aria-busy={isLaunching}
                        onClick={() => void handleLaunchDemo(tpl)}
                      >
                        {isLaunching && (
                          <span className="btn-spinner" aria-hidden="true" />
                        )}
                        <span>
                          {isLaunching
                            ? "Развертывание..."
                            : "Развернуть демо в 1 клик"}
                        </span>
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
                  max="5"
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
          ) : projectsError !== null ? (
            <div className="panel-body">
              <div className="alert alert-err" role="alert">
                <span>Не удалось загрузить проекты: {projectsError}</span>
                <button
                  type="button"
                  className="btn btn-sm"
                  onClick={() => void onRetryProjects()}
                >
                  Повторить
                </button>
              </div>
            </div>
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
                          <button
                            type="button"
                            className="btn btn-sm"
                            onClick={() => {
                              onSelectProject(project.id);
                              onNavigate("molecules");
                            }}
                          >
                            Молекулы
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
