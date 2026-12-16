import {
  createContext,
  useCallback,
  useContext,
  useMemo,
  useRef,
  useState,
} from "react";
import type { ReactNode } from "react";
import { apiClient } from "../api/client";
import type {
  BatchOut,
  CustomQsarModelOut,
  EtlSummaryOut,
  ForbiddenPairOut,
  GroupConstraintOut,
  IngredientOut,
  MolecularDesignRunDetailOut,
  MolecularDesignRunSummaryOut,
  OptimizationRunDetailOut,
  OptimizationRunSummaryOut,
  RatioConstraintOut,
  RetrotestRunDetailOut,
  RetrotestRunSummaryOut,
  TargetSpecOut,
} from "../api/types";

export type CacheScope =
  | "batches"
  | "materials"
  | "retrotest"
  | "optimization"
  | "molecules";

export interface ProjectCacheEntry {
  batches: BatchOut[] | null;
  etlSummary: EtlSummaryOut | null;
  ingredients: IngredientOut[] | null;
  forbiddenPairs: ForbiddenPairOut[] | null;
  groupConstraints: GroupConstraintOut[] | null;
  ratioConstraints: RatioConstraintOut[] | null;
  targets: TargetSpecOut[] | null;
  retroRuns: RetrotestRunSummaryOut[] | null;
  retroDetails: Record<string, RetrotestRunDetailOut>;
  optRuns: OptimizationRunSummaryOut[] | null;
  optDetails: Record<string, OptimizationRunDetailOut>;
  molRuns: MolecularDesignRunSummaryOut[] | null;
  molDetails: Record<string, MolecularDesignRunDetailOut>;
  customQsarModels: CustomQsarModelOut[] | null;
}

const EMPTY_ENTRY: ProjectCacheEntry = {
  batches: null,
  etlSummary: null,
  ingredients: null,
  forbiddenPairs: null,
  groupConstraints: null,
  ratioConstraints: null,
  targets: null,
  retroRuns: null,
  retroDetails: {},
  optRuns: null,
  optDetails: {},
  molRuns: null,
  molDetails: {},
  customQsarModels: null,
};

function makeEmptyEntry(): ProjectCacheEntry {
  return {
    batches: null,
    etlSummary: null,
    ingredients: null,
    forbiddenPairs: null,
    groupConstraints: null,
    ratioConstraints: null,
    targets: null,
    retroRuns: null,
    retroDetails: {},
    optRuns: null,
    optDetails: {},
    molRuns: null,
    molDetails: {},
    customQsarModels: null,
  };
}

function isScopeLoaded(entry: ProjectCacheEntry, scope: CacheScope): boolean {
  switch (scope) {
    case "batches":
      return entry.batches !== null && entry.etlSummary !== null;
    case "materials":
      return (
        entry.ingredients !== null &&
        entry.forbiddenPairs !== null &&
        entry.groupConstraints !== null &&
        entry.ratioConstraints !== null &&
        entry.targets !== null
      );
    case "retrotest":
      return entry.retroRuns !== null;
    case "optimization":
      return entry.optRuns !== null;
    case "molecules":
      return entry.molRuns !== null && entry.customQsarModels !== null;
  }
}

interface ProjectCacheContextValue {
  getEntry: (projectId: string) => ProjectCacheEntry;
  hasScopes: (projectId: string, scopes: readonly CacheScope[]) => boolean;
  ensureScopes: (
    projectId: string,
    scopes: readonly CacheScope[],
    force?: boolean,
  ) => Promise<ProjectCacheEntry>;
  loadRetroDetail: (
    projectId: string,
    runId: string,
    force?: boolean,
  ) => Promise<RetrotestRunDetailOut>;
  loadOptDetail: (
    projectId: string,
    runId: string,
    force?: boolean,
  ) => Promise<OptimizationRunDetailOut>;
  loadMolDetail: (
    projectId: string,
    runId: string,
    force?: boolean,
  ) => Promise<MolecularDesignRunDetailOut>;
  updateEntry: (
    projectId: string,
    updater: (prev: ProjectCacheEntry) => ProjectCacheEntry,
  ) => void;
  invalidateScopes: (
    projectId: string,
    scopes?: readonly CacheScope[],
  ) => void;
  clearAll: () => void;
}

const ProjectCacheContext = createContext<ProjectCacheContextValue | null>(null);

export function ProjectCacheProvider({ children }: { children: ReactNode }) {
  const entriesRef = useRef<Map<string, ProjectCacheEntry>>(new Map());
  const inFlightRef = useRef<Map<string, Promise<void>>>(new Map());
  const [, setVersion] = useState<number>(0);

  const bumpVersion = useCallback((): void => {
    setVersion((v) => v + 1);
  }, []);

  const getEntry = useCallback((projectId: string): ProjectCacheEntry => {
    return entriesRef.current.get(projectId) ?? EMPTY_ENTRY;
  }, []);

  const hasScopes = useCallback(
    (projectId: string, scopes: readonly CacheScope[]): boolean => {
      const entry = entriesRef.current.get(projectId);
      if (!entry) {
        return false;
      }
      return scopes.every((scope) => isScopeLoaded(entry, scope));
    },
    [],
  );

  const updateEntry = useCallback(
    (
      projectId: string,
      updater: (prev: ProjectCacheEntry) => ProjectCacheEntry,
    ): void => {
      const current = entriesRef.current.get(projectId) ?? makeEmptyEntry();
      entriesRef.current.set(projectId, updater(current));
      bumpVersion();
    },
    [bumpVersion],
  );

  const invalidateScopes = useCallback(
    (projectId: string, scopes?: readonly CacheScope[]): void => {
      if (!scopes || scopes.length === 0) {
        entriesRef.current.delete(projectId);
        bumpVersion();
        return;
      }
      const current = entriesRef.current.get(projectId);
      if (!current) {
        return;
      }
      const next: ProjectCacheEntry = { ...current };
      for (const scope of scopes) {
        if (scope === "batches") {
          next.batches = null;
          next.etlSummary = null;
        } else if (scope === "materials") {
          next.ingredients = null;
          next.forbiddenPairs = null;
          next.groupConstraints = null;
          next.ratioConstraints = null;
          next.targets = null;
        } else if (scope === "retrotest") {
          next.retroRuns = null;
          next.retroDetails = {};
        } else if (scope === "optimization") {
          next.optRuns = null;
          next.optDetails = {};
        } else if (scope === "molecules") {
          next.molRuns = null;
          next.molDetails = {};
          next.customQsarModels = null;
        }
      }
      entriesRef.current.set(projectId, next);
      bumpVersion();
    },
    [bumpVersion],
  );

  const clearAll = useCallback((): void => {
    entriesRef.current.clear();
    inFlightRef.current.clear();
    bumpVersion();
  }, [bumpVersion]);

  const fetchSingleScope = useCallback(
    async (projectId: string, scope: CacheScope): Promise<void> => {
      if (scope === "batches") {
        const [batchList, etlSummary] = await Promise.all([
          apiClient.listBatches(projectId),
          apiClient.getEtlSummary(projectId),
        ]);
        updateEntry(projectId, (prev) => ({
          ...prev,
          batches: batchList.items,
          etlSummary,
        }));
        return;
      }

      if (scope === "materials") {
        const [
          ingredients,
          forbiddenPairs,
          groupConstraints,
          ratioConstraints,
          targets,
        ] = await Promise.all([
          apiClient.listIngredients(projectId),
          apiClient.listForbiddenPairs(projectId),
          apiClient.listGroupConstraints(projectId),
          apiClient.listRatioConstraints(projectId),
          apiClient.listTargets(projectId),
        ]);
        updateEntry(projectId, (prev) => ({
          ...prev,
          ingredients,
          forbiddenPairs,
          groupConstraints,
          ratioConstraints,
          targets,
        }));
        return;
      }

      if (scope === "retrotest") {
        const runs = await apiClient.listRetrotests(projectId);
        const latest =
          runs.find((r) => r.status === "SUCCEEDED") ?? runs[0] ?? null;
        let detail: RetrotestRunDetailOut | null = null;
        if (latest !== null) {
          detail = await apiClient.getRetrotest(projectId, latest.id);
        }
        updateEntry(projectId, (prev) => ({
          ...prev,
          retroRuns: runs,
          retroDetails:
            detail !== null
              ? { ...prev.retroDetails, [detail.id]: detail }
              : prev.retroDetails,
        }));
        return;
      }

      if (scope === "optimization") {
        const runs = await apiClient.listOptimizations(projectId);
        const latest =
          runs.find((r) => r.status === "SUCCEEDED") ?? runs[0] ?? null;
        let detail: OptimizationRunDetailOut | null = null;
        if (latest !== null) {
          detail = await apiClient.getOptimization(projectId, latest.id);
        }
        updateEntry(projectId, (prev) => ({
          ...prev,
          optRuns: runs,
          optDetails:
            detail !== null
              ? { ...prev.optDetails, [detail.id]: detail }
              : prev.optDetails,
        }));
        return;
      }

      const [runs, customQsarModels] = await Promise.all([
        apiClient.listMolecularDesignRuns(projectId),
        apiClient.listCustomQsarModels(projectId),
      ]);
      const latest =
        runs.find((r) => r.status === "SUCCEEDED") ?? runs[0] ?? null;
      let detail: MolecularDesignRunDetailOut | null = null;
      if (latest !== null) {
        detail = await apiClient.getMolecularDesignRun(projectId, latest.id);
      }
      updateEntry(projectId, (prev) => ({
        ...prev,
        molRuns: runs,
        molDetails:
          detail !== null
            ? { ...prev.molDetails, [detail.id]: detail }
            : prev.molDetails,
        customQsarModels,
      }));
    },
    [updateEntry],
  );

  const ensureScopes = useCallback(
    async (
      projectId: string,
      scopes: readonly CacheScope[],
      force = false,
    ): Promise<ProjectCacheEntry> => {
      const current = entriesRef.current.get(projectId) ?? EMPTY_ENTRY;
      const tasks: Promise<void>[] = [];

      for (const scope of scopes) {
        if (!force && isScopeLoaded(current, scope)) {
          continue;
        }
        const key = `${projectId}:${scope}`;
        const existing = inFlightRef.current.get(key);
        if (existing) {
          tasks.push(existing);
          continue;
        }
        const promise = fetchSingleScope(projectId, scope).finally(() => {
          inFlightRef.current.delete(key);
        });
        inFlightRef.current.set(key, promise);
        tasks.push(promise);
      }

      if (tasks.length > 0) {
        await Promise.all(tasks);
      }
      return entriesRef.current.get(projectId) ?? EMPTY_ENTRY;
    },
    [fetchSingleScope],
  );

  const loadRetroDetail = useCallback(
    async (
      projectId: string,
      runId: string,
      force = false,
    ): Promise<RetrotestRunDetailOut> => {
      const cached = entriesRef.current.get(projectId)?.retroDetails[runId];
      if (!force && cached) {
        return cached;
      }
      const detail = await apiClient.getRetrotest(projectId, runId);
      updateEntry(projectId, (prev) => ({
        ...prev,
        retroDetails: { ...prev.retroDetails, [detail.id]: detail },
      }));
      return detail;
    },
    [updateEntry],
  );

  const loadOptDetail = useCallback(
    async (
      projectId: string,
      runId: string,
      force = false,
    ): Promise<OptimizationRunDetailOut> => {
      const cached = entriesRef.current.get(projectId)?.optDetails[runId];
      if (!force && cached) {
        return cached;
      }
      const detail = await apiClient.getOptimization(projectId, runId);
      updateEntry(projectId, (prev) => ({
        ...prev,
        optDetails: { ...prev.optDetails, [detail.id]: detail },
      }));
      return detail;
    },
    [updateEntry],
  );

  const loadMolDetail = useCallback(
    async (
      projectId: string,
      runId: string,
      force = false,
    ): Promise<MolecularDesignRunDetailOut> => {
      const cached = entriesRef.current.get(projectId)?.molDetails[runId];
      if (!force && cached) {
        return cached;
      }
      const detail = await apiClient.getMolecularDesignRun(projectId, runId);
      updateEntry(projectId, (prev) => ({
        ...prev,
        molDetails: { ...prev.molDetails, [detail.id]: detail },
      }));
      return detail;
    },
    [updateEntry],
  );

  const value = useMemo<ProjectCacheContextValue>(
    () => ({
      getEntry,
      hasScopes,
      ensureScopes,
      loadRetroDetail,
      loadOptDetail,
      loadMolDetail,
      updateEntry,
      invalidateScopes,
      clearAll,
    }),
    [
      getEntry,
      hasScopes,
      ensureScopes,
      loadRetroDetail,
      loadOptDetail,
      loadMolDetail,
      updateEntry,
      invalidateScopes,
      clearAll,
    ],
  );

  return (
    <ProjectCacheContext.Provider value={value}>
      {children}
    </ProjectCacheContext.Provider>
  );
}

export function useProjectCache(): ProjectCacheContextValue {
  const ctx = useContext(ProjectCacheContext);
  if (ctx === null) {
    throw new Error("useProjectCache must be used inside ProjectCacheProvider");
  }
  return ctx;
}
