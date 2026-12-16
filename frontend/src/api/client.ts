import type {
  ActiveLearningFeedbackOut,
  ActiveLearningFeedbackRequest,
  BackgroundJobOut,
  BatchListOut,
  BatchOut,
  BatchUpdateRequest,
  CreateDemoProjectRequest,
  CreateDemoProjectResponse,
  CustomQsarModelOut,
  DemoTemplateFilters,
  DemoTemplateOut,
  DoeGenerateRequest,
  DoeGenerateResponse,
  EtlSummaryOut,
  ForbiddenPairCreate,
  ForbiddenPairOut,
  GroupConstraintCreate,
  GroupConstraintOut,
  HealthResponse,
  IngredientCreate,
  IngredientCsvImportOut,
  IngredientOut,
  IngredientUpdate,
  LoginRequest,
  LoginResponse,
  MolecularDesignRunCreateRequest,
  MolecularDesignRunDetailOut,
  MolecularDesignRunSummaryOut,
  MolecularDesignStartResponse,
  MoleculeValidateRequest,
  MoleculeValidateResponse,
  OptimizationRunAcceptedOut,
  OptimizationRunCreate,
  OptimizationRunDetailOut,
  OptimizationRunSummaryOut,
  ProjectCreate,
  ProjectOut,
  RatioConstraintCreate,
  RatioConstraintOut,
  RefreshResponse,
  RetrotestRunAcceptedOut,
  RetrotestRunCreate,
  RetrotestRunDetailOut,
  RetrotestRunSummaryOut,
  TargetSpecCreate,
  TargetSpecOut,
  TargetSpecUpdate,
  UploadCommitRequest,
  UploadCommitResponse,
  UploadPreviewOut,
  UserOut,
  WhatIfPredictRequest,
  WhatIfPredictResponse,
} from "./types";

const ACCESS_TOKEN_KEY = "formsynth_access_token";
const REFRESH_TOKEN_KEY = "formsynth_refresh_token";

export const API_BASE_URL: string = (
  import.meta.env.VITE_API_BASE_URL ?? ""
).replace(/\/+$/, "");

export class ApiError extends Error {
  public readonly status: number;
  public readonly detail: string;
  public readonly body: unknown;

  constructor(status: number, detail: string, body: unknown = null) {
    super(detail);
    this.name = "ApiError";
    this.status = status;
    this.detail = detail;
    this.body = body;
  }
}

export function getStoredAccessToken(): string | null {
  return window.localStorage.getItem(ACCESS_TOKEN_KEY);
}

export function getStoredRefreshToken(): string | null {
  return window.localStorage.getItem(REFRESH_TOKEN_KEY);
}

export function storeTokens(accessToken: string, refreshToken: string): void {
  window.localStorage.setItem(ACCESS_TOKEN_KEY, accessToken);
  window.localStorage.setItem(REFRESH_TOKEN_KEY, refreshToken);
}

export function clearTokens(): void {
  window.localStorage.removeItem(ACCESS_TOKEN_KEY);
  window.localStorage.removeItem(REFRESH_TOKEN_KEY);
}

type UnauthorizedHandler = () => void;
let onUnauthorizedCallback: UnauthorizedHandler | null = null;

export function setUnauthorizedHandler(handler: UnauthorizedHandler | null): void {
  onUnauthorizedCallback = handler;
}

function extractErrorDetail(body: unknown, fallbackStatus: number): string {
  if (typeof body === "object" && body !== null) {
    const record = body as Record<string, unknown>;
    if (typeof record.detail === "string" && record.detail.trim().length > 0) {
      return record.detail;
    }
    if (Array.isArray(record.detail)) {
      const messages = record.detail
        .map((entry: unknown) => {
          if (typeof entry === "object" && entry !== null) {
            const item = entry as Record<string, unknown>;
            if (typeof item.msg === "string") {
              const loc = Array.isArray(item.loc) ? item.loc.join(".") : "";
              return loc ? `${loc}: ${item.msg}` : item.msg;
            }
          }
          return null;
        })
        .filter((msg): msg is string => msg !== null);
      if (messages.length > 0) {
        return messages.join("; ");
      }
    }
    if (typeof record.message === "string" && record.message.trim().length > 0) {
      return record.message;
    }
  }
  return `Ошибка запроса к серверу (HTTP ${fallbackStatus})`;
}

async function parseResponseBody(response: Response): Promise<unknown> {
  if (response.status === 204) {
    return null;
  }
  const contentType = response.headers.get("content-type") ?? "";
  if (contentType.includes("application/json")) {
    try {
      return (await response.json()) as unknown;
    } catch {
      return null;
    }
  }
  const text = await response.text();
  return text.length > 0 ? { detail: text } : null;
}

let refreshPromise: Promise<boolean> | null = null;

async function attemptTokenRefresh(): Promise<boolean> {
  if (refreshPromise !== null) {
    return refreshPromise;
  }

  const refreshToken = getStoredRefreshToken();
  if (!refreshToken) {
    return false;
  }

  refreshPromise = (async () => {
    try {
      const response = await fetch(`${API_BASE_URL}/api/v1/auth/refresh`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ refresh_token: refreshToken }),
      });

      if (!response.ok) {
        if (response.status === 401 || response.status === 403) {
          clearTokens();
        }
        return false;
      }

      const data = (await response.json()) as RefreshResponse;
      storeTokens(data.access_token, data.refresh_token);
      return true;
    } catch {
      return false;
    } finally {
      refreshPromise = null;
    }
  })();

  return refreshPromise;
}

interface RequestOptions {
  method?: "GET" | "POST" | "PATCH" | "PUT" | "DELETE";
  body?: unknown;
  formData?: FormData;
  auth?: boolean;
  retryOn401?: boolean;
}

async function request<T>(path: string, options: RequestOptions = {}): Promise<T> {
  const {
    method = "GET",
    body,
    formData,
    auth = true,
    retryOn401 = true,
  } = options;

  const headers: Record<string, string> = {};
  if (auth) {
    const token = getStoredAccessToken();
    if (token) {
      headers.Authorization = `Bearer ${token}`;
    }
  }

  let fetchBody: BodyInit | undefined;
  if (formData !== undefined) {
    fetchBody = formData;
  } else if (body !== undefined) {
    headers["Content-Type"] = "application/json";
    fetchBody = JSON.stringify(body);
  }

  let response: Response;
  try {
    response = await fetch(`${API_BASE_URL}${path}`, {
      method,
      headers,
      body: fetchBody,
    });
  } catch (err: unknown) {
    const targetLabel = API_BASE_URL || window.location.origin;
    const message =
      err instanceof Error
        ? `Нет соединения с API (${targetLabel}): ${err.message}`
        : `Нет соединения с API (${targetLabel})`;
    throw new ApiError(0, message, null);
  }

  if (response.status === 401 && auth && retryOn401) {
    const refreshed = await attemptTokenRefresh();
    if (refreshed) {
      return request<T>(path, { ...options, retryOn401: false });
    }
    clearTokens();
    if (onUnauthorizedCallback) {
      onUnauthorizedCallback();
    }
  }

  const parsed = await parseResponseBody(response);

  if (!response.ok) {
    throw new ApiError(
      response.status,
      extractErrorDetail(parsed, response.status),
      parsed,
    );
  }

  return parsed as T;
}

interface BlobRequestOptions {
  method?: "GET" | "POST";
  body?: unknown;
  retryOn401?: boolean;
}

async function requestBlob(
  path: string,
  options: BlobRequestOptions = {},
): Promise<Blob> {
  const { method = "GET", body, retryOn401 = true } = options;
  const headers: Record<string, string> = {};
  const token = getStoredAccessToken();
  if (token) {
    headers.Authorization = `Bearer ${token}`;
  }

  let fetchBody: BodyInit | undefined;
  if (body !== undefined) {
    headers["Content-Type"] = "application/json";
    fetchBody = JSON.stringify(body);
  }

  let response: Response;
  try {
    response = await fetch(`${API_BASE_URL}${path}`, {
      method,
      headers,
      body: fetchBody,
    });
  } catch (err: unknown) {
    const targetLabel = API_BASE_URL || window.location.origin;
    const message =
      err instanceof Error
        ? `Нет соединения с API (${targetLabel}): ${err.message}`
        : `Нет соединения с API (${targetLabel})`;
    throw new ApiError(0, message, null);
  }

  if (response.status === 401 && retryOn401) {
    const refreshed = await attemptTokenRefresh();
    if (refreshed) {
      return requestBlob(path, { ...options, retryOn401: false });
    }
    clearTokens();
    if (onUnauthorizedCallback) {
      onUnauthorizedCallback();
    }
  }

  if (!response.ok) {
    const parsed = await parseResponseBody(response);
    throw new ApiError(
      response.status,
      extractErrorDetail(parsed, response.status),
      parsed,
    );
  }

  return response.blob();
}

export const apiClient = {
  getHealth(): Promise<HealthResponse> {
    return request<HealthResponse>("/health", { auth: false, retryOn401: false });
  },

  async login(payload: LoginRequest): Promise<LoginResponse> {
    const data = await request<LoginResponse>("/api/v1/auth/login", {
      method: "POST",
      body: payload,
      auth: false,
      retryOn401: false,
    });
    storeTokens(data.access_token, data.refresh_token);
    return data;
  },

  getMe(): Promise<UserOut> {
    return request<UserOut>("/api/v1/auth/me");
  },

  listProjects(): Promise<ProjectOut[]> {
    return request<ProjectOut[]>("/api/v1/projects");
  },

  createProject(payload: ProjectCreate): Promise<ProjectOut> {
    return request<ProjectOut>("/api/v1/projects", {
      method: "POST",
      body: payload,
    });
  },

  listDemoTemplates(filters?: DemoTemplateFilters): Promise<DemoTemplateOut[]> {
    const params = new URLSearchParams();
    if (filters?.vertical) {
      params.set("vertical", filters.vertical);
    }
    if (filters?.provenance) {
      params.set("provenance", filters.provenance);
    }
    const query = params.toString();
    const path =
      query.length > 0 ? `/api/v1/demo-templates?${query}` : "/api/v1/demo-templates";
    return request<DemoTemplateOut[]>(path);
  },

  createProjectFromDemo(
    templateId: string,
    payload?: CreateDemoProjectRequest,
  ): Promise<CreateDemoProjectResponse> {
    return request<CreateDemoProjectResponse>(
      `/api/v1/projects/from-demo/${encodeURIComponent(templateId)}`,
      {
        method: "POST",
        body: payload ?? {},
      },
    );
  },

  listIngredients(projectId: string): Promise<IngredientOut[]> {
    return request<IngredientOut[]>(`/api/v1/projects/${projectId}/ingredients`);
  },

  createIngredient(projectId: string, payload: IngredientCreate): Promise<IngredientOut> {
    return request<IngredientOut>(`/api/v1/projects/${projectId}/ingredients`, {
      method: "POST",
      body: payload,
    });
  },

  updateIngredient(
    projectId: string,
    ingredientId: string,
    payload: IngredientUpdate,
  ): Promise<IngredientOut> {
    return request<IngredientOut>(
      `/api/v1/projects/${projectId}/ingredients/${ingredientId}`,
      {
        method: "PATCH",
        body: payload,
      },
    );
  },

  deleteIngredient(projectId: string, ingredientId: string): Promise<void> {
    return request<void>(`/api/v1/projects/${projectId}/ingredients/${ingredientId}`, {
      method: "DELETE",
    });
  },

  importIngredientsCsv(projectId: string, file: File): Promise<IngredientCsvImportOut> {
    const formData = new FormData();
    formData.append("file", file);
    return request<IngredientCsvImportOut>(
      `/api/v1/projects/${projectId}/ingredients/import-csv`,
      {
        method: "POST",
        formData,
      },
    );
  },

  listForbiddenPairs(projectId: string): Promise<ForbiddenPairOut[]> {
    return request<ForbiddenPairOut[]>(
      `/api/v1/projects/${projectId}/constraints/forbidden-pairs`,
    );
  },

  createForbiddenPair(
    projectId: string,
    payload: ForbiddenPairCreate,
  ): Promise<ForbiddenPairOut> {
    return request<ForbiddenPairOut>(
      `/api/v1/projects/${projectId}/constraints/forbidden-pairs`,
      {
        method: "POST",
        body: payload,
      },
    );
  },

  deleteForbiddenPair(projectId: string, pairId: string): Promise<void> {
    return request<void>(
      `/api/v1/projects/${projectId}/constraints/forbidden-pairs/${pairId}`,
      {
        method: "DELETE",
      },
    );
  },

  listGroupConstraints(projectId: string): Promise<GroupConstraintOut[]> {
    return request<GroupConstraintOut[]>(
      `/api/v1/projects/${projectId}/constraints/groups`,
    );
  },

  createGroupConstraint(
    projectId: string,
    payload: GroupConstraintCreate,
  ): Promise<GroupConstraintOut> {
    return request<GroupConstraintOut>(
      `/api/v1/projects/${projectId}/constraints/groups`,
      {
        method: "POST",
        body: payload,
      },
    );
  },

  deleteGroupConstraint(projectId: string, groupId: string): Promise<void> {
    return request<void>(
      `/api/v1/projects/${projectId}/constraints/groups/${groupId}`,
      {
        method: "DELETE",
      },
    );
  },

  listRatioConstraints(projectId: string): Promise<RatioConstraintOut[]> {
    return request<RatioConstraintOut[]>(
      `/api/v1/projects/${projectId}/ratio-constraints`,
    );
  },

  createRatioConstraint(
    projectId: string,
    payload: RatioConstraintCreate,
  ): Promise<RatioConstraintOut> {
    return request<RatioConstraintOut>(
      `/api/v1/projects/${projectId}/ratio-constraints`,
      {
        method: "POST",
        body: payload,
      },
    );
  },

  deleteRatioConstraint(projectId: string, constraintId: string): Promise<void> {
    return request<void>(
      `/api/v1/projects/${projectId}/ratio-constraints/${constraintId}`,
      {
        method: "DELETE",
      },
    );
  },

  listTargets(projectId: string): Promise<TargetSpecOut[]> {
    return request<TargetSpecOut[]>(`/api/v1/projects/${projectId}/targets`);
  },

  createTarget(projectId: string, payload: TargetSpecCreate): Promise<TargetSpecOut> {
    return request<TargetSpecOut>(`/api/v1/projects/${projectId}/targets`, {
      method: "POST",
      body: payload,
    });
  },

  updateTarget(
    projectId: string,
    targetId: string,
    payload: TargetSpecUpdate,
  ): Promise<TargetSpecOut> {
    return request<TargetSpecOut>(
      `/api/v1/projects/${projectId}/targets/${targetId}`,
      {
        method: "PATCH",
        body: payload,
      },
    );
  },

  deleteTarget(projectId: string, targetId: string): Promise<void> {
    return request<void>(`/api/v1/projects/${projectId}/targets/${targetId}`, {
      method: "DELETE",
    });
  },

  uploadFilePreview(projectId: string, file: File): Promise<UploadPreviewOut> {
    const formData = new FormData();
    formData.append("file", file);
    return request<UploadPreviewOut>(`/api/v1/projects/${projectId}/uploads`, {
      method: "POST",
      formData,
    });
  },

  previewUpload(
    projectId: string,
    uploadId: string,
    sheetName?: string | null,
    headerRowIndex?: number | null,
  ): Promise<UploadPreviewOut> {
    const params = new URLSearchParams();
    if (sheetName !== undefined && sheetName !== null && sheetName.length > 0) {
      params.set("sheet_name", sheetName);
    }
    if (headerRowIndex !== undefined && headerRowIndex !== null) {
      params.set("header_row_index", String(headerRowIndex));
    }
    const query = params.toString();
    const path =
      query.length > 0
        ? `/api/v1/projects/${projectId}/uploads/${uploadId}/preview?${query}`
        : `/api/v1/projects/${projectId}/uploads/${uploadId}/preview`;
    return request<UploadPreviewOut>(path);
  },

  commitUpload(
    projectId: string,
    uploadId: string,
    payload: UploadCommitRequest,
  ): Promise<UploadCommitResponse> {
    return request<UploadCommitResponse>(
      `/api/v1/projects/${projectId}/uploads/${uploadId}/commit`,
      {
        method: "POST",
        body: payload,
      },
    );
  },

  listBatches(projectId: string): Promise<BatchListOut> {
    return request<BatchListOut>(`/api/v1/projects/${projectId}/batches`);
  },

  updateBatch(
    projectId: string,
    batchId: string,
    payload: BatchUpdateRequest,
  ): Promise<BatchOut> {
    return request<BatchOut>(`/api/v1/projects/${projectId}/batches/${batchId}`, {
      method: "PATCH",
      body: payload,
    });
  },

  getEtlSummary(projectId: string): Promise<EtlSummaryOut> {
    return request<EtlSummaryOut>(`/api/v1/projects/${projectId}/etl-summary`);
  },

  listJobs(): Promise<BackgroundJobOut[]> {
    return request<BackgroundJobOut[]>("/api/v1/jobs");
  },

  getJob(jobId: string): Promise<BackgroundJobOut> {
    return request<BackgroundJobOut>(`/api/v1/jobs/${jobId}`);
  },

  startRetrotest(
    projectId: string,
    payload: RetrotestRunCreate,
  ): Promise<RetrotestRunAcceptedOut> {
    return request<RetrotestRunAcceptedOut>(
      `/api/v1/projects/${projectId}/retrotest`,
      {
        method: "POST",
        body: payload,
      },
    );
  },

  listRetrotests(projectId: string): Promise<RetrotestRunSummaryOut[]> {
    return request<RetrotestRunSummaryOut[]>(
      `/api/v1/projects/${projectId}/retrotest`,
    );
  },

  getRetrotest(
    projectId: string,
    runId: string,
  ): Promise<RetrotestRunDetailOut> {
    return request<RetrotestRunDetailOut>(
      `/api/v1/projects/${projectId}/retrotest/${runId}`,
    );
  },

  downloadRetrotestReport(
    projectId: string,
    runId: string,
    format: "xlsx" | "pdf",
  ): Promise<Blob> {
    return requestBlob(
      `/api/v1/projects/${projectId}/retrotest/${runId}/export?format=${format}`,
    );
  },

  startOptimization(
    projectId: string,
    payload: OptimizationRunCreate,
  ): Promise<OptimizationRunAcceptedOut> {
    return request<OptimizationRunAcceptedOut>(
      `/api/v1/projects/${projectId}/optimizations`,
      {
        method: "POST",
        body: payload,
      },
    );
  },

  listOptimizations(projectId: string): Promise<OptimizationRunSummaryOut[]> {
    return request<OptimizationRunSummaryOut[]>(
      `/api/v1/projects/${projectId}/optimizations`,
    );
  },

  getOptimization(
    projectId: string,
    runId: string,
  ): Promise<OptimizationRunDetailOut> {
    return request<OptimizationRunDetailOut>(
      `/api/v1/projects/${projectId}/optimizations/${runId}`,
    );
  },

  downloadOptimizationPassport(
    projectId: string,
    runId: string,
    format: "pdf" | "xlsx",
  ): Promise<Blob> {
    return requestBlob(
      `/api/v1/projects/${projectId}/optimizations/${runId}/passport?format=${format}`,
    );
  },

  predictSingleFormulation(
    projectId: string,
    payload: WhatIfPredictRequest,
  ): Promise<WhatIfPredictResponse> {
    return request<WhatIfPredictResponse>(
      `/api/v1/projects/${projectId}/optimizations/predict-single`,
      {
        method: "POST",
        body: payload,
      },
    );
  },

  downloadCandidateBatchSheet(
    projectId: string,
    runId: string,
    candidateId: string,
    batchMassG: number,
  ): Promise<Blob> {
    const mass = Number.isFinite(batchMassG) && batchMassG > 0 ? batchMassG : 1000;
    return requestBlob(
      `/api/v1/projects/${projectId}/optimizations/${runId}/candidates/${candidateId}/batch-sheet?batch_mass_g=${encodeURIComponent(String(mass))}`,
    );
  },

  submitOptimizationFeedback(
    projectId: string,
    runId: string,
    payload: ActiveLearningFeedbackRequest,
  ): Promise<ActiveLearningFeedbackOut> {
    return request<ActiveLearningFeedbackOut>(
      `/api/v1/projects/${projectId}/optimizations/${runId}/feedback`,
      {
        method: "POST",
        body: payload,
      },
    );
  },

  uploadOptimizationFeedbackXlsx(
    projectId: string,
    runId: string,
    file: File,
    triggerNextIteration: boolean,
  ): Promise<ActiveLearningFeedbackOut> {
    const formData = new FormData();
    formData.append("file", file);
    return request<ActiveLearningFeedbackOut>(
      `/api/v1/projects/${projectId}/optimizations/${runId}/feedback/upload-xlsx?trigger_next_iteration=${String(triggerNextIteration)}`,
      {
        method: "POST",
        formData,
      },
    );
  },

  validateMolecule(payload: MoleculeValidateRequest): Promise<MoleculeValidateResponse> {
    return request<MoleculeValidateResponse>("/api/v1/molecules/validate", {
      method: "POST",
      body: payload,
    });
  },

  startMolecularDesign(
    projectId: string,
    payload: MolecularDesignRunCreateRequest,
  ): Promise<MolecularDesignStartResponse> {
    return request<MolecularDesignStartResponse>(
      `/api/v1/projects/${projectId}/molecules/design`,
      {
        method: "POST",
        body: payload,
      },
    );
  },

  listMolecularDesignRuns(projectId: string): Promise<MolecularDesignRunSummaryOut[]> {
    return request<MolecularDesignRunSummaryOut[]>(
      `/api/v1/projects/${projectId}/molecules/design`,
    );
  },

  getMolecularDesignRun(
    projectId: string,
    runId: string,
  ): Promise<MolecularDesignRunDetailOut> {
    return request<MolecularDesignRunDetailOut>(
      `/api/v1/projects/${projectId}/molecules/design/${runId}`,
    );
  },

  downloadMolecularExport(
    projectId: string,
    runId: string,
    format: "pdf" | "xlsx",
  ): Promise<Blob> {
    return requestBlob(
      `/api/v1/projects/${projectId}/molecules/design/${runId}/export?format=${format}`,
    );
  },

  generateDoe(
    projectId: string,
    payload: DoeGenerateRequest,
  ): Promise<DoeGenerateResponse> {
    return request<DoeGenerateResponse>(
      `/api/v1/projects/${projectId}/doe/generate?format=json`,
      {
        method: "POST",
        body: payload,
      },
    );
  },

  downloadDoeXlsx(
    projectId: string,
    payload: DoeGenerateRequest,
  ): Promise<Blob> {
    return requestBlob(
      `/api/v1/projects/${projectId}/doe/generate?format=xlsx`,
      {
        method: "POST",
        body: payload,
      },
    );
  },

  listCustomQsarModels(projectId: string): Promise<CustomQsarModelOut[]> {
    return request<CustomQsarModelOut[]>(
      `/api/v1/projects/${projectId}/molecules/qsar`,
    );
  },

  trainCustomQsar(
    projectId: string,
    formData: FormData,
  ): Promise<CustomQsarModelOut> {
    return request<CustomQsarModelOut>(
      `/api/v1/projects/${projectId}/molecules/qsar/train`,
      {
        method: "POST",
        formData,
      },
    );
  },
};
