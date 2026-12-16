export type ComputeBackendMode =
  | "local_cpu"
  | "colab_remote"
  | "colab_api"
  | "gpu_worker";

export type ComputeBackendType = ComputeBackendMode;

export type UserRole = "admin" | "technologist" | "viewer";

export type TargetDirection = "maximize" | "minimize" | "target_range";

export type ColumnRole =
  | "batch_code"
  | "experiment_date"
  | "ingredient"
  | "process_param"
  | "target_property"
  | "note"
  | "ignore";

export type MatchMethod = "exact" | "normalized" | "token_fuzzy" | "manual";

export type CensoredFlag = "lt" | "gt";

export type JobQueueName = "cpu_etl" | "gpu_compute";

export type JobStatus = "PENDING" | "RUNNING" | "SUCCEEDED" | "FAILED";

export type OodStatus = "IN_DOMAIN" | "BORDERLINE" | "OOD_HIGH_RISK";

export type EsolOodStatus = "IN_DOMAIN" | "BORDERLINE" | "OUT_OF_DOMAIN";

export type SplitMode = "kfold" | "time_split";

export interface HealthResponse {
  status: "ok" | "degraded";
  db: string;
  redis: string;
  compute_backend: ComputeBackendMode;
}

export interface UserOut {
  id: string;
  tenant_id: string;
  tenant_slug: string;
  email: string;
  full_name: string;
  role: UserRole;
  is_active: boolean;
}

export interface LoginRequest {
  email: string;
  password: string;
  tenant_slug?: string | null;
}

export interface LoginResponse {
  access_token: string;
  refresh_token: string;
  token_type: "bearer";
  user: UserOut;
}

export interface RefreshRequest {
  refresh_token: string;
}

export interface RefreshResponse {
  access_token: string;
  refresh_token: string;
  token_type: "bearer";
}

export interface ProjectOut {
  id: string;
  tenant_id: string;
  name: string;
  vertical: string;
  description: string | null;
  mass_balance_epsilon: number;
  created_at: string;
  updated_at: string;
}

export interface ProjectCreate {
  name: string;
  vertical: string;
  description?: string | null;
  mass_balance_epsilon?: number;
}

export interface IngredientOut {
  id: string;
  project_id: string;
  canonical_code: string;
  canonical_name: string;
  category: string | null;
  price_rub_per_kg: number;
  min_pct: number;
  max_pct: number;
  is_import_replaced: boolean;
  synonyms: string[];
  properties: Record<string, number>;
}

export interface IngredientCreate {
  canonical_code: string;
  canonical_name: string;
  category?: string | null;
  price_rub_per_kg: number;
  min_pct: number;
  max_pct: number;
  is_import_replaced?: boolean;
  synonyms?: string[];
  properties?: Record<string, number>;
}

export type IngredientUpdate = Partial<IngredientCreate>;

export interface DoeGenerateRequest {
  n_experiments: number;
  random_seed?: number;
}

export interface DoeExperimentPointOut {
  run_order: number;
  experiment_code: string;
  ingredient_shares: Record<string, number>;
  mass_sum_pct: number;
  process_params: Record<string, number>;
  cost_per_ton_rub: number;
  min_dist_to_others: number;
}

export interface DoeGenerateResponse {
  n_experiments: number;
  experiments: DoeExperimentPointOut[];
  min_pairwise_distance: number;
  mean_nearest_neighbor_distance: number;
  space_filling_score: number;
  warnings: string[];
}

export interface IngredientCsvImportOut {
  imported_ingredients: number;
  imported_synonyms: number;
  imported_forbidden_pairs: number;
  ingredients: IngredientOut[];
}

export interface ForbiddenPairOut {
  id: string;
  project_id: string;
  ingredient_a_id: string;
  ingredient_b_id: string;
  ingredient_a_code: string;
  ingredient_b_code: string;
  reason: string | null;
}

export interface ForbiddenPairCreate {
  ingredient_a_id: string;
  ingredient_b_id: string;
  reason?: string | null;
}

export interface GroupConstraintOut {
  id: string;
  project_id: string;
  name: string;
  category: string | null;
  ingredient_ids: string[];
  min_sum_pct: number;
  max_sum_pct: number;
}

export interface GroupConstraintCreate {
  name: string;
  category?: string | null;
  ingredient_ids?: string[];
  min_sum_pct: number;
  max_sum_pct: number;
}

export interface RatioConstraintOut {
  id: string;
  project_id: string;
  name: string;
  numerator_ingredient_id: string;
  denominator_ingredient_id: string;
  numerator_code: string;
  denominator_code: string;
  min_ratio: number | null;
  max_ratio: number | null;
}

export interface RatioConstraintCreate {
  name: string;
  numerator_ingredient_id: string;
  denominator_ingredient_id: string;
  min_ratio?: number | null;
  max_ratio?: number | null;
}

export interface TargetSpecOut {
  id: string;
  project_id: string;
  property_name: string;
  unit: string | null;
  min_limit: number | null;
  max_limit: number | null;
  direction: TargetDirection;
  is_cost_target: boolean;
}

export interface TargetSpecCreate {
  property_name: string;
  unit?: string | null;
  min_limit?: number | null;
  max_limit?: number | null;
  direction: TargetDirection;
  is_cost_target?: boolean;
}

export type TargetSpecUpdate = Partial<TargetSpecCreate>;

export interface ColumnMappingItem {
  column_name: string;
  role: ColumnRole;
  canonical_ingredient_id: string | null;
  canonical_code: string | null;
  match_method: MatchMethod | null;
  confidence: number | null;
  unit: string | null;
}

export interface DetectedTargetOut {
  property_name: string;
  min_limit: number | null;
  max_limit: number | null;
  direction: TargetDirection;
  unit: string | null;
  is_cost_target: boolean;
}

export interface UploadPreviewOut {
  upload_id: string;
  filename: string;
  file_format: "xlsx" | "csv" | "pdf";
  sheets: string[];
  selected_sheet: string | null;
  detected_header_row: number;
  columns: string[];
  preview_rows: Record<string, string | number | null>[];
  suggested_mapping: ColumnMappingItem[];
  detected_targets: DetectedTargetOut[];
}

export type EtlUploadResponse = UploadPreviewOut;

export interface UploadCommitRequest {
  sheet_name?: string | null;
  header_row_index: number;
  column_mapping: ColumnMappingItem[];
  import_detected_targets: boolean;
  mass_balance_epsilon?: number;
  gt_multiplier?: number;
  auto_create_missing_entities?: boolean;
  auto_normalize_shares_to_100?: boolean;
}

export interface UploadCommitResponse {
  job_id: string;
  celery_task_id: string | null;
  queue: "cpu_etl";
  status: string;
}

export interface OutlierDetail {
  property_name: string;
  value: number;
  modified_z_score: number;
  reason: string;
}

export interface BatchIngredientOut {
  ingredient_id: string;
  canonical_code: string;
  canonical_name: string;
  raw_column_name: string | null;
  raw_share_pct: number;
  effective_share_pct: number;
  out_of_bounds_flag: boolean;
}

export interface BatchProcessParamOut {
  name: string;
  unit: string | null;
  value: number | null;
  raw_value: string | null;
  is_missing: boolean;
}

export interface BatchPropertyOut {
  property_name: string;
  value: number | null;
  raw_value: string | null;
  is_missing: boolean;
  censored_flag: CensoredFlag | null;
  censored_limit: number | null;
  outlier_suspect: boolean;
  modified_z_score: number | null;
}

export interface BatchOut {
  id: string;
  project_id: string;
  upload_id: string | null;
  batch_code: string;
  experiment_date: string | null;
  mass_sum_pct: number | null;
  mass_balance_error: boolean;
  mass_normalized: boolean;
  outlier_suspect: boolean;
  outlier_details: OutlierDetail[];
  passed_spec: boolean | null;
  excluded_from_training: boolean;
  cost_per_ton_rub: number | null;
  technologist_note: string | null;
  ingredients: BatchIngredientOut[];
  process_params: BatchProcessParamOut[];
  properties: BatchPropertyOut[];
}

export interface BatchListOut {
  total: number;
  items: BatchOut[];
}

export interface BatchUpdateRequest {
  excluded_from_training?: boolean;
  normalize_mass_balance?: boolean;
  updated_shares?: Record<string, number>;
}

export interface SynonymAuditItem {
  id: string;
  raw_name: string;
  canonical_ingredient_id: string;
  canonical_code: string;
  canonical_name: string;
  match_method: string;
  confidence: number;
  created_at: string;
}

export interface EtlSummaryOut {
  total_batches: number;
  failed_spec_batches: number;
  mass_balance_error_count: number;
  outlier_suspect_count: number;
  censored_value_count: number;
  excluded_from_training_count: number;
  missing_ratio_by_column: Record<string, number>;
  synonym_audit: SynonymAuditItem[];
}

export interface BackgroundJobOut {
  id: string;
  project_id: string | null;
  celery_task_id: string | null;
  queue_name: JobQueueName;
  job_type: string;
  status: JobStatus;
  progress_pct: number;
  result_json: Record<string, unknown> | null;
  error_message: string | null;
  created_at: string;
  updated_at: string;
}

export interface RetrotestRunCreate {
  mode: SplitMode;
  alpha?: number;
  n_splits?: number;
  target_names?: string[] | null;
  exclude_mass_balance_errors?: boolean;
}

export interface RetrotestRunAcceptedOut {
  run_id: string;
  job_id: string;
  celery_task_id: string | null;
  queue: "gpu_compute";
  status: JobStatus;
}

export interface RetrotestMetricOut {
  property_name: string;
  r2: number;
  mae: number;
  rmse: number;
  picp: number;
  baseline_r2: number;
  baseline_mae: number;
  n_evaluated: number;
}

export interface OodSummaryOut {
  p90_threshold: number;
  p97_threshold: number;
  in_domain_count: number;
  borderline_count: number;
  ood_high_risk_count: number;
}

export interface RetrotestPointOut {
  row_index: number;
  batch_id: string | null;
  batch_code: string;
  experiment_date: string | null;
  y_true: number;
  y_hat: number;
  y_low: number;
  y_high: number;
  alpha: number;
  abs_error: number;
  rel_error_pct: number | null;
  inside_interval: boolean;
  ood_status: OodStatus | null;
  ood_distance: number | null;
  is_censored: boolean;
}

export interface RetrotestRunSummaryOut {
  id: string;
  project_id: string;
  job_id: string | null;
  mode: SplitMode;
  alpha: number;
  n_splits: number;
  compute_backend: ComputeBackendMode;
  actual_engine: string | null;
  model_version: string | null;
  status: JobStatus;
  n_batches_used: number;
  n_excluded_batches: number;
  target_names: string[];
  metrics: RetrotestMetricOut[];
  error_message: string | null;
  split_strategy_applied?: string | null;
  n_unique_formulations?: number | null;
  duplicate_formulation_rows?: number | null;
  overlap_formulations_pct?: number | null;
  created_at: string;
  updated_at: string;
}

export interface RetrotestRunDetailOut extends RetrotestRunSummaryOut {
  feature_names: string[];
  ood_summary: OodSummaryOut | null;
  predictions: Record<string, RetrotestPointOut[]>;
  top_errors: Record<string, RetrotestPointOut[]>;
}

export type GoalComplianceStatus = "PASS" | "RISK";

export type WhatIfComplianceStatus = "PASS" | "RISK" | "FAIL";

export interface PredictionIntervalOut {
  y_hat: number;
  y_low: number;
  y_high: number;
  alpha: number;
}

export interface OptimizationRunCreate {
  baseline_batch_id?: string | null;
  baseline_cost_per_ton_rub?: number | null;
  n_candidates?: number;
  alpha?: number;
  retrotest_run_id?: string | null;
  parent_run_id?: string | null;
  primary_property_name?: string | null;
  exclude_mass_balance_errors?: boolean;
}

export interface OptimizationRunAcceptedOut {
  run_id: string;
  job_id: string;
  celery_task_id: string | null;
  queue: "gpu_compute";
  status: JobStatus;
  iteration_number: number;
}

export interface OptimizationCandidateOut {
  id: string;
  rank: number;
  candidate_code: string;
  ingredient_shares: Record<string, number>;
  mass_sum_pct: number;
  process_params: Record<string, number>;
  predictions: Record<string, PredictionIntervalOut>;
  compliance: Record<string, GoalComplianceStatus>;
  cost_per_ton_rub: number;
  savings_rub_per_ton: number | null;
  savings_pct: number | null;
  ood_status: OodStatus;
  ood_distance: number;
  feedback_batch_id: string | null;
  feature_contributions?: Record<string, Record<string, number>>;
}

export interface ParetoPointOut {
  candidate_id: string;
  is_baseline: boolean;
  cost_per_ton_rub: number;
  primary_property_name: string;
  primary_property_value: number;
  ood_status: OodStatus;
}

export interface OptimizationRunSummaryOut {
  id: string;
  project_id: string;
  job_id: string | null;
  retrotest_run_id: string | null;
  parent_run_id: string | null;
  iteration_number: number;
  baseline_batch_id: string | null;
  baseline_cost_per_ton_rub: number | null;
  n_candidates: number;
  alpha: number;
  compute_backend: ComputeBackendMode;
  actual_engine: string | null;
  model_version: string | null;
  status: JobStatus;
  n_training_samples: number;
  candidate_count: number;
  feedback_count: number;
  best_savings_rub_per_ton?: number | null;
  best_savings_pct?: number | null;
  error_message: string | null;
  created_at: string;
  updated_at: string;
}

export interface WhatIfPredictRequest {
  ingredient_shares: Record<string, number>;
  process_params?: Record<string, number>;
  baseline_batch_id?: string | null;
  alpha?: number;
}

export interface WhatIfPropertyPredictionOut {
  y_hat: number;
  y_low: number;
  y_high: number;
  alpha: number;
  status: WhatIfComplianceStatus;
}

export interface WhatIfPredictResponse {
  predictions: Record<string, WhatIfPropertyPredictionOut>;
  cost_per_ton_rub: number;
  savings_vs_baseline_rub: number | null;
  savings_pct?: number | null;
  ood_status: OodStatus;
  ood_distance: number;
  constraint_violations: string[];
  feature_contributions: Record<string, Record<string, number>>;
  actual_engine: string;
  cache_hit: boolean;
}

export interface OptimizationRunDetailOut extends OptimizationRunSummaryOut {
  warnings: string[];
  pareto_points: ParetoPointOut[];
  candidates: OptimizationCandidateOut[];
  retrotest_metrics: RetrotestMetricOut[];
  primary_property_name: string | null;
}

export interface ActiveLearningFeedbackItemCreate {
  candidate_code: string;
  experiment_date?: string | null;
  measured_properties: Record<string, number | string | null>;
  actual_process_params?: Record<string, number | null>;
  technologist_note?: string | null;
}

export interface ActiveLearningFeedbackRequest {
  items: ActiveLearningFeedbackItemCreate[];
  trigger_next_iteration?: boolean;
}

export interface ActiveLearningFeedbackOut {
  recorded_batches: number;
  batch_ids: string[];
  linked_candidate_codes: string[];
  next_run: OptimizationRunAcceptedOut | null;
}

export type DataProvenance = "open_real_lab" | "synthetic_demo";

export interface DemoTemplateFilters {
  vertical?: string;
  provenance?: DataProvenance;
}

export interface DemoTemplateOut {
  template_id: string;
  title: string;
  vertical: string;
  vertical_label_ru: string;
  description: string;
  data_provenance: DataProvenance;
  source_name: string;
  source_url: string | null;
  license: string;
  n_batches_demo: number;
  n_batches_full: number;
  ingredient_count: number;
  target_names: string[];
  has_forbidden_pairs: boolean;
  highlights: string[];
  normalization_note: string;
  tags: string[];
}

export interface CreateDemoProjectRequest {
  project_name?: string | null;
  run_retrotest?: boolean;
  run_optimization?: boolean;
  retrotest_mode?: SplitMode;
  n_candidates?: number;
}

export interface CreateDemoProjectResponse {
  project: ProjectOut;
  template_id: string;
  data_provenance: DataProvenance;
  imported_ingredients: number;
  imported_batches: number;
  imported_targets: number;
  retrotest_run: RetrotestRunAcceptedOut | null;
  optimization_run: OptimizationRunAcceptedOut | null;
}

export interface VerticalOption {
  value: string;
  label: string;
  subtitle: string;
}

export const INDUSTRIAL_VERTICALS: readonly VerticalOption[] = [
  {
    value: "petrochem_specialties",
    label: "Нефтегаз, нефтехимия и спецхимия",
    subtitle: "Полимерные компаунды, присадки, ПАВ, нефтепромысловые реагенты",
  },
  {
    value: "agrochem",
    label: "Агрохимия",
    subtitle: "Препаративные формы СЗР, адъюванты, микроудобрения",
  },
  {
    value: "cosmetics_household",
    label: "Косметика и бытовая химия",
    subtitle: "Эмульсии, моющие средства, СТМ-составы",
  },
  {
    value: "coatings_construction",
    label: "ЛКМ, клеи и строительная химия",
    subtitle: "Краски, смолы, сухие смеси, добавки в бетон",
  },
  {
    value: "pharma_biotech",
    label: "Фармацевтика и биотех",
    subtitle: "Эксципиенты, буферные системы, готовые лекарственные формы",
  },
] as const;

// --- Stage 4: Molecular Design Engine (Core 2) ---

export interface ConformalInterval {
  y_hat: number;
  y_low: number;
  y_high: number;
  alpha: number;
}

export interface MoleculeDescriptors {
  mw: number;
  logp: number;
  tpsa: number;
  hbd: number;
  hba: number;
  rotatable_bonds: number;
  qed: number;
  sa_score: number;
}

export interface RetrosynthesisNode {
  smiles: string;
  inchikey: string;
  in_stock: boolean;
  building_block_name: string | null;
  reaction_name: string | null;
  depth: number;
  children: RetrosynthesisNode[];
}

export interface CustomQsarModelOut {
  model_id: string;
  property_name: string;
  target_column: string;
  smiles_column: string;
  unit: string | null;
  alpha: number;
  n_samples: number;
  n_unique_inchikeys: number;
  cv_r2: number;
  cv_mae: number;
  cv_rmse: number;
  cv_picp: number;
  created_at: string;
}

export interface CustomQsarPredictionOut {
  property_name: string;
  unit: string | null;
  interval: ConformalInterval;
  max_tanimoto: number;
  ood_status: EsolOodStatus;
}

export interface MoleculeValidateRequest {
  smiles: string;
  project_id?: string | null;
  reference_smiles?: string | null;
  excluded_smiles?: string[];
  predict_properties?: boolean;
  alpha?: number;
}

export interface MoleculeValidateResponse {
  valid: boolean;
  error_message: string | null;
  raw_smiles: string;
  canonical_smiles: string | null;
  inchikey: string | null;
  svg_markup: string | null;
  descriptors: MoleculeDescriptors | null;
  pains_alerts: string[];
  brenk_alerts: string[];
  tanimoto_to_reference: number | null;
  max_tanimoto_excluded: number | null;
  max_tanimoto_esol?: number | null;
  esol_ood_status?: EsolOodStatus | null;
  predicted_properties: Record<string, ConformalInterval>;
  custom_qsar_predictions?: Record<string, CustomQsarPredictionOut>;
}

export interface MolecularDesignRunCreateRequest {
  seed_smiles: string[];
  n_candidates: number;
  target_constraints: Record<string, [number | null, number | null]>;
  excluded_smiles: string[];
  apply_pains_filter: boolean;
  apply_brenk_filter: boolean;
  min_tanimoto: number;
  max_tanimoto: number;
  novelty_tanimoto_threshold: number;
  max_sa_score: number;
  alpha: number;
}

export interface MolecularDesignRunSummaryOut {
  id: string;
  project_id: string;
  job_id: string | null;
  status: JobStatus;
  compute_backend: ComputeBackendType;
  actual_engine: string | null;
  model_version: string | null;
  seed_smiles: string[];
  n_candidates: number;
  candidate_count: number;
  solved_count: number;
  apply_pains_filter: boolean;
  apply_brenk_filter: boolean;
  min_tanimoto: number;
  max_tanimoto: number;
  novelty_tanimoto_threshold: number;
  max_sa_score: number;
  esol_cv_r2: number | null;
  error_message: string | null;
  created_at: string;
  updated_at: string;
}

export interface MolecularCandidateOut {
  id: string;
  run_id: string;
  rank: number;
  candidate_code: string;
  canonical_smiles: string;
  inchikey: string;
  svg_markup: string;
  descriptors: MoleculeDescriptors | null;
  predicted_properties: Record<string, ConformalInterval>;
  custom_qsar_predictions?: Record<string, CustomQsarPredictionOut>;
  pains_alerts: string[];
  brenk_alerts: string[];
  tanimoto_to_seed: number | null;
  max_tanimoto_excluded: number | null;
  max_tanimoto_esol?: number | null;
  esol_ood_status?: EsolOodStatus | null;
  novelty_passed: boolean;
  is_solved: boolean;
  synthesis_steps: number | null;
  precursors: string[];
  precursor_cost_rub_per_kg?: number | null;
  route_tree: RetrosynthesisNode | null;
  composite_score: number;
  created_at: string;
}

export interface MolecularDesignRunDetailOut extends MolecularDesignRunSummaryOut {
  excluded_smiles: string[];
  target_constraints: Record<string, [number | null, number | null]>;
  warnings: string[];
  candidates: MolecularCandidateOut[];
}

export interface MolecularDesignStartResponse {
  run: MolecularDesignRunSummaryOut;
  job_id: string;
  status: JobStatus;
}
