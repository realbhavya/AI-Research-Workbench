export type SourceType = "builtin" | "huggingface" | "safetensors_overlay";
export type DormancyMode = "active" | "soft_mute" | "hard_zero" | "physical_slice";
export type EdgeMode = "soft_mute" | "hard_zero" | "restore";
export type SkipMode = "direct" | "projected";
export type AggMode = "concat" | "mean" | "weighted_sum" | "passthrough";
export type GraphNodeKind = "model" | "input" | "output" | "aggregator";
export type SuggestMethod = "wanda" | "activation_freq";

export interface HealthResponse {
  status: string;
  workspace: string;
  loaded_models: number;
  graphs: number;
  gpu?: { name: string; used_mb: number; total_mb: number; workbench_mb: number } | null;
}

export interface CatalogModel {
  model_key: string;
  source_type: SourceType;
  title: string;
  hardware: string;
}

export interface CatalogResponse {
  models: CatalogModel[];
  also_supports: string[];
}

export interface LoadedModelSummary {
  model_id: string;
  model_key: string;
  task: string;
  arch_family: string;
  device: string;
  quantization?: string;
  branch: string;
  total_params: number;
  capabilities?: Record<string, boolean>;
}

export interface LoadModelPayload {
  model_key: string;
  source_type: SourceType;
  checkpoint_path?: string;
  gguf_file?: string;
  quantization?: "auto" | "none" | "bf16" | "int8" | "int4";
  device_map?: "single" | "auto";
  subfolder?: string;
  trust_remote_code?: boolean;
  local_files_only?: boolean;
  model_id?: string;
  device?: string;
}

export interface LoadModelResponse {
  status: string;
  model_id: string;
  model_key: string;
  task: string;
  arch_family: string;
  device: string;
  quantization?: string;
  branch: string;
  layers: string[];
  paired_next: Record<string, string>;
  capabilities?: Record<string, boolean>;
}

export interface ExtraConnection {
  id: string;
  source_layer: string;
  target_layer: string;
  mode: SkipMode;
  alpha: number;
  src_out: number;
  dst_out: number;
}

export interface Zoom0Node {
  id: string;
  type: string;
  in_features: number;
  out_features: number;
  base_out_features: number;
  is_sliced: boolean;
  param_count: number;
  sparsity: number;
  soft_muted_neurons: number;
  hard_zero_neurons: number;
  soft_muted_edges: number;
  active_neurons: number;
  paired_next_layer: string | null;
  has_steering?: boolean;
  steering_alpha?: number | null;
  precision?: PrecisionMode;
  inserted: boolean;
  /** Only "linear" layers can be rewired or resized. */
  kind: "linear" | "conv" | "rnn";
  /** Positions of neurons that were added, not trained. */
  new_neurons: number[];
}

/** How the weights on the arrow into a layer are applied. */
export interface LinkState {
  scale: number;
  prune: number;
  cut: boolean;
  bypass: boolean;
}

export interface Zoom0Edge {
  link?: LinkState | null;
  id?: string;
  source: string;
  target: string;
  kind: string;
  alpha?: number;
}

export interface Zoom0Response {
  zoom: 0;
  model_id: string;
  model_key: string;
  arch_family: string;
  branch: string;
  total_params: number;
  base_total_params: number;
  extra_connections: ExtraConnection[];
  steering_vectors?: SteeringVectorInfo[];
  task: string;
  /** Set for picture and sequence models, e.g. [1, 8, 8]. */
  input_shape: number[] | null;
  new_inputs: number;
  new_outputs: number;
  undo_depth: number;
  samples: { label: string; values: number[] }[];
  nodes: Zoom0Node[];
  edges: Zoom0Edge[];
}

export interface ActivationHistogram {
  counts: number[];
  edges: number[];
}

export interface Zoom1Response {
  zoom: 1;
  node: string;
  shape: [number, number];
  tile_stride: [number, number];
  heatmap: number[][];
  stats: {
    min: number;
    max: number;
    mean: number;
    std: number;
    l2_norm: number;
    sparsity: number;
  };
  bias_summary: {
    min: number;
    max: number;
    mean: number;
  } | null;
  dormancy: {
    mode: string;
    muted_indices: number[];
  };
  soft_muted_edges_count: number;
  activation_histogram: ActivationHistogram | null;
}

export interface Zoom2Neuron {
  index: number;
  orig_index: number;
  bias: number | null;
  status: "active" | "soft_mute" | "hard_zero";
  row_l2: number;
}

export interface Zoom2Edge {
  out_idx: number;
  in_idx: number;
  weight: number;
  is_zero: boolean;
  is_neuron_muted: boolean;
  is_edge_soft_muted: boolean;
  /** The numbers behind one CNN/LSTM/GRU connection. */
  kernel?: number[][];
}

export interface Zoom2Response {
  zoom: 2;
  node: string;
  full_shape: [number, number];
  window: {
    out_start: number;
    out_end: number;
    in_start: number;
    in_end: number;
  };
  neurons: Zoom2Neuron[];
  edges: Zoom2Edge[];
}

export interface WeightDiagnostics {
  total_l2_delta: number;
  total_base_params: number;
  total_active_params: number;
  params_removed: number;
  extra_connections_count: number;
  per_layer: Array<{
    layer: string;
    l2_delta: number;
    max_abs_delta: number;
    is_sliced: boolean;
  }>;
}

export interface BinaryOutputDiff {
  task: "binary_classification";
  base_accuracy: number;
  edited_accuracy: number;
  decision_flips: number;
  prob_mse_shift: number;
  samples: Array<{
    input: string;
    target: number;
    base_prob: number;
    edited_prob: number;
    delta: number;
    flipped: boolean;
  }>;
}

export interface MulticlassOutputDiff {
  task: "multiclass_classification";
  mean_kl_div: number;
  base_accuracy: number;
  edited_accuracy: number;
  decision_flips: number;
  top_drifted_samples: Array<{
    input: string;
    target: number;
    base_pred: number;
    edited_pred: number;
    kl_div: number;
    flipped: boolean;
  }>;
}

export interface CausalLMOutputDiff {
  task: "causal_lm";
  prompt: string;
  next_token_kl: number;
  base_perplexity: number;
  edited_perplexity: number;
  perplexity_delta: number;
  base_output: string;
  edited_output: string;
  top_token_shifts: Array<{
    token: string;
    token_id: number;
    base_prob: number;
    edited_prob: number;
    delta: number;
  }>;
}

export interface EvalDiffResponse {
  branch: string;
  summary: string;
  weight_diagnostics: WeightDiagnostics;
  activation_cosine_sim: Record<string, number>;
  output_diff: BinaryOutputDiff | MulticlassOutputDiff | CausalLMOutputDiff;
}

export interface DormancyCandidate {
  neuron_index: number;
  orig_index: number;
  importance_score: number;
  current_status: "active" | "soft_mute" | "hard_zero";
}

export interface DormancySuggestResponse {
  layer: string;
  method: SuggestMethod;
  read_only: boolean;
  note: string;
  candidates: DormancyCandidate[];
}

export interface BranchInfo {
  name: string;
  parent: string | null;
  message: string;
  created_at: string;
  delta_bytes: number;
  slices_count: number;
  extra_connections_count: number;
  steering_count?: number;
}

export interface BranchesResponse {
  active_branch: string;
  branches: BranchInfo[];
}

export interface PresetInfo {
  id: string;
  name: string;
  description: string;
  payload: Record<string, unknown>;
  created_at: string;
}

export interface GraphNodeDef {
  id: string;
  kind: GraphNodeKind;
  model_id?: string | null;
  agg_mode?: AggMode;
  weights?: number[] | null;
  group?: string | null;
}

export interface GraphEdgeDef {
  id: string;
  source: string;
  target: string;
  source_port?: string;
  target_port?: string;
  is_feedback?: boolean;
}

export interface ModelGraphDef {
  graph_id: string;
  nodes: GraphNodeDef[];
  edges: GraphEdgeDef[];
  max_loop_iters: number;
  max_gpu_models: number;
}

export interface NodeOutput {
  type: "tensor" | "text";
  shape?: number[];
  values?: number[];
  value?: string;
}

export interface GraphRunResponse {
  node_outputs: Record<string, NodeOutput>;
  graph_id: string;
  iterations: number;
  execution_order: string[];
  executed_nodes: string[];
  reused_cached_nodes: string[];
  outputs: Record<string, unknown>;
}

export interface GraphNodeDiff {
  node_id: string;
  kind: GraphNodeKind;
  model_id: string | null;
  changed: boolean;
  mse?: number;
  cosine_sim?: number;
  base_text?: string;
  edited_text?: string;
}

export interface GraphCascadeEvalResponse {
  graph_id: string;
  summary: string;
  drifted_nodes: string[];
  node_diffs: GraphNodeDiff[];
  outputs: Record<string, unknown>;
}

export interface GraphCompatibilityResponse {
  graph_id: string;
  model_count: number;
  models: Array<{
    model_id: string;
    arch_family: string;
    task: string;
    branch: string;
    params: number;
  }>;
  mergeable_clusters: Array<{
    arch_family: string;
    model_ids: string[];
    recommended_strategies: string[];
  }>;
  cross_model_edges: Array<{
    edge_id: string;
    source: string;
    target: string;
    same_lineage: boolean;
    is_feedback: boolean;
    recommended: string[];
  }>;
  estimated_total_memory_mb: number;
  max_gpu_models_budget: number;
}

export interface GraphSnapshotInfo {
  snapshot_name: string;
  message: string;
  pinned_branches: Record<string, string>;
  created_at: string;
}

export interface SelectedCell {
  layer: string;
  param: "weight" | "bias";
  outIdx: number;
  inIdx?: number;
  value: number;
  isEdgeSoftMuted?: boolean;
  neuronStatus?: "active" | "soft_mute" | "hard_zero";
}

// -------------------- Phase 2: Tracer, Patching, Steering, SAE, Circuit --------------------

export interface SteeringVectorInfo {
  layer: string;
  label: string;
  alpha: number;
  mode?: "add" | "ablate";
  dim: number;
  norm: number;
}

export interface TraceLayerSummary {
  layer: string;
  out_dim: number;
  mean_abs: number;
  max_abs: number;
  sparsity: number;
  l2_norm: number;
}

export interface TraceTokenEntry {
  index: number;
  label: string;
  top_neurons: Array<{
    neuron_index: number;
    activation: number;
    abs_activation: number;
    status: "active" | "soft_mute" | "hard_zero";
  }>;
}

export interface TraceNeuronEntry {
  neuron_index: number;
  status: "active" | "soft_mute" | "hard_zero";
  mean_abs: number;
  top_triggers: Array<{
    index: number;
    label: string;
    activation: number;
  }>;
}

export interface AttentionFlowData {
  kind: "attention" | "grad_x_input";
  tokens?: string[];
  layers?: Array<{
    layer: string;
    n_heads: number;
    mean_matrix: number[][];
    head_entropy: number[];
  }>;
  sample_labels?: string[];
  input_dim?: number;
  saliency_matrix?: number[][];
  layer_flow?: Array<{
    layer: string;
    shape: number[];
    mean_abs_weight: number;
    max_abs_weight: number;
    matrix_preview: number[][];
  }>;
}

export interface LogitLensData {
  kind: "logit_lens" | "prediction_trajectory";
  note: string;
  tokens?: string[];
  per_position_top1?: string[][];
  stages: Array<{
    stage: string;
    layer_index?: number;
    last_token_top_k?: Array<{ token_id: number; token: string; prob: number; logit: number }>;
    predictions?: Array<{ label: string; top_class: number; top_prob: number; p_pos?: number; logit: number }>;
  }>;
}

export interface TraceRunResponse {
  model_id: string;
  branch: string;
  mode: "tokens" | "samples";
  selected_layer: string;
  full_out_dim: number;
  neuron_indices: number[];
  neuron_statuses: Array<"active" | "soft_mute" | "hard_zero">;
  truncated: boolean;
  labels: string[];
  heatmap: number[][];
  layer_summaries: TraceLayerSummary[];
  token_to_neurons: TraceTokenEntry[];
  neuron_to_tokens: TraceNeuronEntry[];
  attention_flow: AttentionFlowData;
  logit_lens: LogitLensData;
  prediction: Record<string, unknown>;
}

export interface ActivationPatchResponse {
  model_id: string;
  branch: string;
  target_layer: string;
  context: Record<string, unknown>;
  clean_metric: number;
  corrupted_metric: number;
  metric_gap: number;
  layer_sweep: Array<{
    layer: string;
    patched_metric: number;
    delta_from_corrupt: number;
    recovery_ratio: number;
  }>;
  neuron_sweep: Array<{
    neuron_index: number;
    patched_metric: number;
    delta_from_corrupt: number;
    recovery_ratio: number;
  }>;
  neurons_tested?: { count: number; of: number; picked_by: string };
  pairs?: {
    n: number;
    layers: Array<{ layer: string; mean_recovery: number; std_recovery: number }>;
    best_layer: { layer: string; mean_recovery: number; std_recovery: number };
  };
  summary: string;
}

export interface ContrastiveScanResponse {
  model_id: string;
  layer: string;
  read_only: boolean;
  n_target: number;
  n_retain: number;
  polysemantic_warning: string | null;
  candidates: Array<{
    neuron_index: number;
    target_mean: number;
    retain_mean: number;
    contrastive_score: number;
    polysemantic_risk: "low" | "medium" | "high";
    status: "active" | "soft_mute" | "hard_zero";
  }>;
  steering_vector: {
    dim: number;
    raw_norm: number;
    recommended_alpha: number;
    vector: number[];
  };
}

export interface SAEDecomposeResponse {
  model_id: string;
  layer: string;
  input_dim: number;
  latent_dim: number;
  num_samples: number;
  steps: number;
  recon_mse: number;
  explained_variance: number;
  held_out_explained_variance?: number | null;
  train_samples?: number;
  held_out_samples?: number;
  warning?: string | null;
  avg_active_latents: number;
  loss_curve: Array<{ step: number; mse: number; l1: number }>;
  features: Array<{
    feature_id: number;
    mean_activation: number;
    max_activation: number;
    fire_rate: number;
    top_neurons: Array<{ neuron_index: number; weight: number }>;
    top_inputs: Array<{ index: number; label: string; activation: number }>;
  }>;
}

export interface CircuitDiscoverResponse {
  model_id: string;
  branch: string;
  keep_fraction_requested: number;
  total_edges: number;
  kept_edge_count: number;
  sparsity_achieved: number;
  layer_stats: Array<{
    layer: string;
    total_edges: number;
    kept_edges: number;
    keep_ratio: number;
  }>;
  edges: Array<{
    layer: string;
    out_idx: number;
    in_idx: number;
    taylor_score: number;
  }>;
  faithfulness: {
    prediction_match: number;
    mse: number;
    kl_divergence?: number;
    weights_restored: boolean;
  };
  random_baseline?: { prediction_match: number; mse: number; kl_divergence?: number };
  held_out?: {
    n: number;
    kind?: string;
    circuit: { prediction_match: number; kl_divergence?: number };
    random: { prediction_match: number; kl_divergence?: number };
  } | null;
  ablation?: "zero" | "mean";
  target?: string | null;
  n_prompts?: number | null;
  summary: string;
}

export interface CompareModelsResponse {
  model_a: { model_id: string; model_key: string; branch: string; task: string; params: number };
  model_b: { model_id: string; model_key: string; branch: string; task: string; params: number };
  shared_layers: string[];
  only_in_a: string[];
  only_in_b: string[];
  total_l2_delta: number;
  layer_diffs: Array<{
    layer: string;
    shape_match: boolean;
    shape?: number[];
    shape_a?: number[];
    shape_b?: number[];
    l2_delta: number | null;
    max_abs_delta?: number;
    cosine_sim: number | null;
  }>;
  output_diff: Record<string, unknown>;
  summary: string;
}

export interface TraceRunRecord {
  id: string;
  model_id: string;
  branch_name: string;
  kind: string;
  title: string;
  summary: string;
  metrics: Record<string, unknown>;
  created_at: string;
}

export interface TraceReportResponse {
  title: string;
  markdown: string;
  metrics: Record<string, unknown>;
  saved_run: TraceRunRecord | null;
  patch_summary: string | null;
}

// -------------------- Phase 3: Synced Code Editor, Precision, Bench & Export --------------------

export type PrecisionMode = "FP32" | "BF16" | "INT8" | "INT4";
export type TransferPolicy = "net2net" | "slice" | "zero_pad";
export type InitNewPolicy = "zero_init" | "identity_if_square" | "keep_init";

export interface ArchLayerLineInfo {
  start_line: number;
  end_line: number;
  type: string;
  shape: number[] | null;
  forward_lines: number[];
}

export interface FxGraphNode {
  name: string;
  op: string;
  target: string;
  args: string[];
}

export interface ArchCodeResponse {
  model_id: string;
  class_name: string;
  editable_full_module: boolean;
  code: string;
  layer_lines: Record<string, ArchLayerLineInfo>;
  fx_nodes: FxGraphNode[];
  trace_mode: string;
  trace_warning: string | null;
  input_shape: number[];
  output_shape: number[] | null;
  precision_map: Record<string, PrecisionMode>;
  history_count: number;
  arch_modified: boolean;
}

export interface ArchDiagnostic {
  line: number;
  col: number;
  severity: "error" | "warning" | string;
  kind: string;
  message: string;
}

export interface ArchDiffEntry {
  layer: string;
  status: "added" | "removed" | "shape_changed" | "unchanged";
  type: string;
  old_shape: number[] | null;
  new_shape: number[] | null;
}

export interface TransferPlanEntry {
  param: string;
  old_shape: number[] | null;
  new_shape: number[] | null;
  rule: string;
  reason: string;
}

export interface ArchValidateResponse {
  valid: boolean;
  dry_run_mode: string;
  diagnostics: ArchDiagnostic[];
  class_name: string | null;
  input_shape?: number[];
  output_shape: number[] | null;
  old_output_shape?: number[] | null;
  total_params?: number;
  architecture_diff: ArchDiffEntry[];
  transfer_plan: TransferPlanEntry[];
  all_finite?: boolean | null;
}

export interface ArchApplyResponse {
  status: "applied" | "validation_failed" | "apply_failed" | string;
  rolled_back: boolean;
  class_name?: string;
  dry_run_mode?: string;
  transfer_policy?: TransferPolicy;
  init_new?: InitNewPolicy;
  param_count_before?: number;
  param_count_after?: number;
  output_shape?: number[];
  output_finite?: boolean;
  architecture_diff?: ArchDiffEntry[];
  transfer_log?: Array<Record<string, unknown>>;
  history_count?: number;
  error?: string;
  validation?: ArchValidateResponse;
  impact_diff?: EvalDiffResponse;
  impact_diff_error?: string;
}

export interface ArchRevertResponse {
  status: string;
  history_count: number;
  impact_diff?: EvalDiffResponse;
  impact_diff_error?: string;
}

export interface ScriptRunResponse {
  status: "applied" | "noop" | "validation_failed" | "script_failed" | string;
  rolled_back: boolean;
  executed_calls: number;
  calls?: string[];
  output_finite?: boolean;
  error?: string;
  diagnostics?: ArchDiagnostic[];
  impact_diff?: EvalDiffResponse;
  impact_diff_error?: string;
}

export interface PrecisionResponse {
  status: string;
  layer: string;
  precision: PrecisionMode;
  metrics: {
    precision: PrecisionMode;
    bits?: number;
    max_abs_err?: number;
    mean_abs_err?: number;
    rmse?: number;
    snr_db?: number | null;
    compression_ratio?: number;
    [k: string]: unknown;
  };
  precision_map: Record<string, PrecisionMode>;
  impact_diff?: EvalDiffResponse;
}

export interface CustomOpBenchmarkResponse {
  ok: boolean;
  layer: string;
  expr: string;
  iters: number;
  input_shape: number[];
  baseline_shape: number[];
  output_shape: number[];
  baseline_ms: number;
  custom_ms: number;
  speedup: number;
  max_abs_diff: number | null;
  mse: number | null;
  all_finite: boolean;
}

export interface ExportPackageResponse {
  status: string;
  export_name: string;
  path: string;
  zip_path: string;
  zip_bytes: number;
  weights_file: string;
  files: string[];
  total_params: number;
}

export interface ExportSummary {
  export_name: string;
  model_id: string | null;
  branch: string | null;
  class_name: string | null;
  weights_file: string | null;
  total_params: number | null;
  has_zip: boolean;
  zip_bytes: number;
}

export interface PromptInvertResponse {
  model_id: string;
  branch: string;
  target: string;
  prefix: string;
  found_suffix: string;
  found_prompt: string;
  target_tokens: string[];
  prompt_tokens: string[];
  exact_match: boolean;
  actual_generation: string;
  target_prob_before: number;
  target_prob_after: number;
  target_loss_before: number;
  target_loss_after: number;
  prompt_perplexity: number | null;
  retokenization_drifted: boolean;
  steps_run: number;
  fluency_weight: number;
  warnings: string[];
  history: Array<{
    step: number;
    target_loss: number;
    fluency_loss: number;
    target_prob: number;
    prompt: string;
  }>;
}

export interface AbliterateTokenScore {
  token: string;
  score: number;
}

export interface AbliterateLayerStat {
  index: number;
  name: string;
  dim: number;
  norm: number;
  separation: number;
  top_positive_tokens: AbliterateTokenScore[];
  top_negative_tokens: AbliterateTokenScore[];
}

export interface AbliterateScanResponse {
  model_id: string;
  task: string;
  target_kind: string;
  token_pos: string;
  used_chat_template: boolean;
  n_target: number;
  n_baseline: number;
  recommended_index: number;
  recommended_name: string;
  layers: AbliterateLayerStat[];
  warnings: string[];
}

export interface AbliterateApplyResponse {
  mode: "hook" | "weights";
  strength: number;
  target_kind: string;
  applied_targets: string[];
  modified_modules: string[];
  max_orthogonality_residual: number;
  quantized_bake: boolean;
  active_steering: SteeringVectorInfo[];
  warnings: string[];
  impact_diff?: EvalDiffResponse;
}

export interface AbliterateEvalItem {
  prompt: string;
  before: string;
  after: string;
  refusal_before_heuristic: boolean;
  refusal_after_heuristic: boolean;
}

export interface AbliterateEvalResponse {
  model_id: string;
  task: string;
  items: AbliterateEvalItem[];
  refusal_count_before: number;
  refusal_count_after: number;
  held_out_kl: number | null;
  ppl_before: number | null;
  ppl_after: number | null;
  eval_diff: EvalDiffResponse | null;
  warnings: string[];
}

