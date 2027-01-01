import type {
  ActivationPatchResponse,
  CircuitDiscoverResponse,
  CompareModelsResponse,
  ContrastiveScanResponse,
  SAEDecomposeResponse,
  SteeringVectorInfo,
  TraceReportResponse,
  TraceRunRecord,
  TraceRunResponse,
  PromptInvertResponse,
  AbliterateScanResponse,
  AbliterateApplyResponse,
  AbliterateEvalResponse,
  BranchesResponse,
  CatalogResponse,
  DormancyMode,
  DormancySuggestResponse,
  EdgeMode,
  EvalDiffResponse,
  GraphCascadeEvalResponse,
  GraphCompatibilityResponse,
  GraphRunResponse,
  GraphSnapshotInfo,
  HealthResponse,
  LoadedModelSummary,
  LoadModelPayload,
  LoadModelResponse,
  ModelGraphDef,
  PresetInfo,
  SkipMode,
  SuggestMethod,
  Zoom0Response,
  Zoom1Response,
  ArchApplyResponse,
  ArchCodeResponse,
  ArchRevertResponse,
  ArchValidateResponse,
  CustomOpBenchmarkResponse,
  ExportPackageResponse,
  ExportSummary,
  InitNewPolicy,
  PrecisionMode,
  PrecisionResponse,
  ScriptRunResponse,
  TransferPolicy,
  Zoom2Response,
} from "./types";

const BASE = "/api";

export interface NeuronRef {
  layer: string;
  neuron: number;
}
export interface Injection extends NeuronRef {
  value: number;
  mode: "add" | "set";
}
export interface InferResponse {
  outputs: { label: string; prob: number }[];
  layers: Record<string, { mean_abs: number; values: number[]; maps?: number[][][]; timeline?: number[][] }>;
  input: number[] | null;
  extra_outputs: number[];
  probes: (NeuronRef & { value: number })[];
}
export interface HfModel {
  repo_id: string;
  downloads: number;
}
export interface HfInfo {
  repo_id: string;
  size_bytes: number;
  gated: boolean;
  custom_code: boolean;
  gguf_files?: Array<{ filename: string; size_bytes: number }>;
}

/** Fired with the number of requests in flight, for the loading bar. */
export const BUSY_EVENT = "wb-busy";
let pending = 0;
function track(delta: number) {
  pending += delta;
  window.dispatchEvent(new CustomEvent<number>(BUSY_EVENT, { detail: pending }));
}

async function req<T>(path: string, init?: RequestInit): Promise<T> {
  track(1);
  try {
    return await send<T>(path, init);
  } finally {
    track(-1);
  }
}

async function send<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${BASE}${path}`, {
    headers: { "Content-Type": "application/json", ...(init?.headers ?? {}) },
    ...init,
  });
  if (!res.ok) {
    let msg = `HTTP ${res.status}`;
    try {
      const data = await res.json();
      // validation errors arrive as a list of {loc, msg}
      if (Array.isArray(data?.detail))
        msg = data.detail
          .map((d: { loc?: (string | number)[]; msg?: string }) => `${(d.loc ?? []).filter((x) => x !== "body").join(" ")}: ${d.msg}`)
          .join("; ");
      else if (data?.detail) msg = String(data.detail);
    } catch {
      const txt = await res.text().catch(() => "");
      if (txt) msg = txt;
    }
    throw new Error(msg);
  }
  return (await res.json()) as T;
}

export const api = {
  undo: (modelId: string) =>
    req<{ status: string; undo_depth: number }>(`/models/${encodeURIComponent(modelId)}/undo`, { method: "POST" }),
  infer: (modelId: string, body: { values?: number[]; prompt?: string; inject?: Injection[]; probe?: NeuronRef[] }) =>
    req<InferResponse>(`/models/${encodeURIComponent(modelId)}/infer`, {
      method: "POST",
      body: JSON.stringify(body),
    }),
  hfSearch: (q: string) => req<{ models: HfModel[] }>(`/hf/search?q=${encodeURIComponent(q)}`),
  hfInfo: (repoId: string) => req<HfInfo>(`/hf/info?repo_id=${encodeURIComponent(repoId)}`),
  health: () => req<HealthResponse>("/health"),
  catalog: () => req<CatalogResponse>("/models/catalog"),
  listModels: () => req<{ models: LoadedModelSummary[] }>("/models"),
  loadModel: (payload: LoadModelPayload) =>
    req<LoadModelResponse>("/models/load", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  getZoom0: (modelId: string) =>
    req<Zoom0Response>(`/models/${encodeURIComponent(modelId)}/graph?zoom=0`),
  getZoom1: (modelId: string, node: string) =>
    req<Zoom1Response>(
      `/models/${encodeURIComponent(modelId)}/graph?zoom=1&node=${encodeURIComponent(node)}`
    ),
  getZoom2: (
    modelId: string,
    node: string,
    outStart: number,
    outCount: number,
    inStart: number,
    inCount: number
  ) =>
    req<Zoom2Response>(
      `/models/${encodeURIComponent(modelId)}/graph?zoom=2&node=${encodeURIComponent(
        node
      )}&out_start=${outStart}&out_count=${outCount}&in_start=${inStart}&in_count=${inCount}`
    ),

  editParam: (
    modelId: string,
    payload: {
      layer: string;
      param: "weight" | "bias";
      index: number[];
      value: number;
      run_eval?: boolean;
    }
  ) =>
    req<Record<string, unknown> & { impact_diff?: EvalDiffResponse }>(
      `/models/${encodeURIComponent(modelId)}/surgery/edit`,
      { method: "POST", body: JSON.stringify(payload) }
    ),

  addNeurons: (modelId: string, payload: { where: string; count?: number; run_eval?: boolean }) =>
    req<{ impact_diff?: EvalDiffResponse }>(`/models/${encodeURIComponent(modelId)}/surgery/neurons/add`, {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  setLink: (
    modelId: string,
    payload: { layer: string; scale?: number; prune?: number; cut?: boolean; bypass?: boolean; run_eval?: boolean }
  ) =>
    req<{ impact_diff?: EvalDiffResponse }>(`/models/${encodeURIComponent(modelId)}/surgery/link`, {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  insertLayer: (modelId: string, payload: { before: string; run_eval?: boolean }) =>
    req<{ impact_diff?: EvalDiffResponse }>(`/models/${encodeURIComponent(modelId)}/surgery/layer/insert`, {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  removeLayer: (modelId: string, payload: { name: string; run_eval?: boolean }) =>
    req<{ impact_diff?: EvalDiffResponse }>(`/models/${encodeURIComponent(modelId)}/surgery/layer/remove`, {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  editEdge: (
    modelId: string,
    payload: {
      layer: string;
      out_idx: number;
      in_idx: number;
      mode: EdgeMode;
      run_eval?: boolean;
    }
  ) =>
    req<Record<string, unknown> & { impact_diff?: EvalDiffResponse }>(
      `/models/${encodeURIComponent(modelId)}/surgery/edge`,
      { method: "POST", body: JSON.stringify(payload) }
    ),

  addSkip: (
    modelId: string,
    payload: {
      source_layer: string;
      target_layer: string;
      mode: SkipMode;
      alpha: number;
      connection_id?: string;
      run_eval?: boolean;
    }
  ) =>
    req<Record<string, unknown> & { impact_diff?: EvalDiffResponse }>(
      `/models/${encodeURIComponent(modelId)}/surgery/skip/add`,
      { method: "POST", body: JSON.stringify(payload) }
    ),

  removeSkip: (
    modelId: string,
    payload: { connection_id: string; run_eval?: boolean }
  ) =>
    req<Record<string, unknown> & { impact_diff?: EvalDiffResponse }>(
      `/models/${encodeURIComponent(modelId)}/surgery/skip/remove`,
      { method: "POST", body: JSON.stringify(payload) }
    ),

  getBlocks: (modelId: string) =>
    req<{ blocks: BlockInfo[]; sizes: ModelSizes; words: string[]; default_prompt: string; lora: BlockInfo["additions"][number] | null }>(`/models/${encodeURIComponent(modelId)}/blocks`),

  setBlock: (modelId: string, payload: {
    block: number; head?: number; scale?: number; skip?: boolean; attention?: boolean; mlp?: boolean;
    norm?: string; norm_on?: boolean; activation?: string;
  }) =>
    req<{ impact_diff?: EvalDiffResponse }>(`/models/${encodeURIComponent(modelId)}/blocks/set`, {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  /** Add a part, change its strength, remove it, or widen an MLP. */
  editParts: (modelId: string, action: "add" | "strength" | "remove" | "widen" | "layout" | "resize", payload: object) =>
    req<{ impact_diff?: EvalDiffResponse; warning?: string }>(`/models/${encodeURIComponent(modelId)}/blocks/${action}`, {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  changeFact: (modelId: string, prompt: string, answer: string, subject?: string, rewordings: string[] = [],
    train_on: string[] = []) =>
    req<FactResult>(`/models/${encodeURIComponent(modelId)}/blocks/fact`, {
      method: "POST",
      body: JSON.stringify({ prompt, answer, subject: subject || null, rewordings, train_on }),
    }),

  /** Held-out sentences every measurement of a language model uses. */
  getChecks: (modelId: string) => req<{ prompts: string[] }>(`/models/${encodeURIComponent(modelId)}/checks`),
  setChecks: (modelId: string, prompts: string[]) =>
    req<{ prompts: string[] }>(`/models/${encodeURIComponent(modelId)}/checks`, {
      method: "POST",
      body: JSON.stringify({ prompts }),
    }),

  unloadModel: (modelId: string) =>
    req<{ status: string }>(`/models/${encodeURIComponent(modelId)}`, { method: "DELETE" }),

  experimentReport: (modelId?: string) =>
    req<{ markdown: string; count: number }>(
      `/experiments/report${modelId ? `?model_id=${encodeURIComponent(modelId)}` : ""}`
    ),

  teach: (modelId: string, examples: string[], steps: number, target: "lora" | "parts" | "imitate", resume: boolean,
    part?: string, test_examples: string[] = []) =>
    req<{
      loss_before: number; loss_after: number; steps: number; learned: boolean; impact_diff?: EvalDiffResponse;
      test_loss_before?: number | null; test_loss_after?: number | null; held_out_kl?: number | null;
    }>(
      `/models/${encodeURIComponent(modelId)}/blocks/teach`,
      { method: "POST", body: JSON.stringify({ examples, steps, target, resume, part, test_examples }) }
    ),

  scanBlocks: (modelId: string, prompt: string, answer: string) =>
    req<BlocksScan>(`/models/${encodeURIComponent(modelId)}/blocks/scan`, {
      method: "POST",
      body: JSON.stringify({ prompt, answer }),
    }),

  generateBlocks: (modelId: string, prompt: string) =>
    req<BlocksCompare>(`/models/${encodeURIComponent(modelId)}/blocks/generate`, {
      method: "POST",
      body: JSON.stringify({ prompt }),
    }),

  applyDormancy: (
    modelId: string,
    payload: {
      layer: string;
      mode: DormancyMode;
      indices?: number[];
      selector?: string;
      solo?: boolean;
      next_layer?: string;
      run_eval?: boolean;
    }
  ) =>
    req<Record<string, unknown> & { impact_diff?: EvalDiffResponse }>(
      `/models/${encodeURIComponent(modelId)}/surgery/dormancy`,
      { method: "POST", body: JSON.stringify(payload) }
    ),

  suggestDormancy: (
    modelId: string,
    payload: { layer: string; method: SuggestMethod; top_k: number; prompt?: string }
  ) =>
    req<DormancySuggestResponse>(
      `/models/${encodeURIComponent(modelId)}/dormancy/suggest`,
      { method: "POST", body: JSON.stringify(payload) }
    ),

  evalModel: (
    modelId: string,
    payload: { prompt?: string; max_new_tokens?: number; seed?: number } = {}
  ) =>
    req<EvalDiffResponse>(`/models/${encodeURIComponent(modelId)}/eval`, {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  listBranches: (modelId: string) =>
    req<BranchesResponse>(`/models/${encodeURIComponent(modelId)}/branches`),

  commitBranch: (modelId: string, payload: { name: string; message?: string }) =>
    req<Record<string, unknown>>(
      `/models/${encodeURIComponent(modelId)}/branches/commit`,
      { method: "POST", body: JSON.stringify(payload) }
    ),

  checkoutBranch: (modelId: string, name: string) =>
    req<Record<string, unknown>>(
      `/models/${encodeURIComponent(modelId)}/branches/checkout`,
      { method: "POST", body: JSON.stringify({ name }) }
    ),

  getModelScript: (modelId: string) =>
    req<{ branch: string; script: string }>(
      `/models/${encodeURIComponent(modelId)}/script`
    ),

  listPresets: (modelId: string) =>
    req<{ presets: PresetInfo[] }>(
      `/models/${encodeURIComponent(modelId)}/presets`
    ),

  createPreset: (modelId: string, payload: { name: string; description?: string }) =>
    req<PresetInfo>(`/models/${encodeURIComponent(modelId)}/presets`, {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  applyPreset: (modelId: string, presetId: string) =>
    req<Record<string, unknown>>(
      `/models/${encodeURIComponent(modelId)}/presets/${encodeURIComponent(presetId)}/apply`,
      { method: "POST" }
    ),

  deletePreset: (modelId: string, presetId: string) =>
    req<{ deleted: string }>(
      `/models/${encodeURIComponent(modelId)}/presets/${encodeURIComponent(presetId)}`,
      { method: "DELETE" }
    ),

  listGraphs: () => req<{ graphs: ModelGraphDef[] }>("/graphs"),

  saveGraph: (graph: ModelGraphDef) =>
    req<{
      status: string;
      graph_id: string;
      node_count: number;
      edge_count: number;
      model_count: number;
      execution_order: string[];
    }>("/graphs", { method: "POST", body: JSON.stringify(graph) }),

  graphCompatibility: (graphId: string) =>
    req<GraphCompatibilityResponse>(
      `/graphs/${encodeURIComponent(graphId)}/compatibility`
    ),

  runGraph: (
    graphId: string,
    payload: {
      inputs: Record<string, unknown>;
      edited_model_ids?: string[];
      max_new_tokens?: number;
      seed?: number;
    }
  ) =>
    req<GraphRunResponse>(`/graphs/${encodeURIComponent(graphId)}/run`, {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  evalGraph: (
    graphId: string,
    payload: { inputs: Record<string, unknown>; max_new_tokens?: number; seed?: number }
  ) =>
    req<GraphCascadeEvalResponse>(`/graphs/${encodeURIComponent(graphId)}/eval`, {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  listSnapshots: (graphId: string) =>
    req<{ snapshots: GraphSnapshotInfo[] }>(
      `/graphs/${encodeURIComponent(graphId)}/snapshots`
    ),

  saveSnapshot: (
    graphId: string,
    payload: { snapshot_name: string; message?: string }
  ) =>
    req<GraphSnapshotInfo>(`/graphs/${encodeURIComponent(graphId)}/snapshots`, {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  restoreSnapshot: (graphId: string, snapshotName: string) =>
    req<Record<string, unknown>>(
      `/graphs/${encodeURIComponent(graphId)}/snapshots/${encodeURIComponent(
        snapshotName
      )}/restore`,
      { method: "POST" }
    ),

  getGraphScript: (graphId: string) =>
    req<{ graph_id: string; script: string }>(
      `/graphs/${encodeURIComponent(graphId)}/script`
    ),

  // ---- Phase 2: Steering, Tracer, Patching, Contrastive, SAE, Circuit, Compare, Report ----
  listSteering: (modelId: string) =>
    req<{ model_id: string; steering_vectors: SteeringVectorInfo[] }>(
      `/models/${encodeURIComponent(modelId)}/steering`
    ),

  setSteering: (
    modelId: string,
    payload: {
      layer: string;
      vector: number[];
      alpha: number;
      label?: string;
      normalize?: boolean;
      run_eval?: boolean;
    }
  ) =>
    req<Record<string, unknown> & { active_steering: SteeringVectorInfo[]; impact_diff?: EvalDiffResponse }>(
      `/models/${encodeURIComponent(modelId)}/steering/set`,
      { method: "POST", body: JSON.stringify(payload) }
    ),

  removeSteering: (modelId: string, layer: string, runEval = false) =>
    req<Record<string, unknown> & { active_steering: SteeringVectorInfo[]; impact_diff?: EvalDiffResponse }>(
      `/models/${encodeURIComponent(modelId)}/steering/remove`,
      { method: "POST", body: JSON.stringify({ layer, run_eval: runEval }) }
    ),

  clearSteering: (modelId: string) =>
    req<{ cleared: number; active_steering: SteeringVectorInfo[] }>(
      `/models/${encodeURIComponent(modelId)}/steering/clear`,
      { method: "POST" }
    ),

  runTrace: (
    modelId: string,
    payload: { prompt?: string; layer?: string; top_k?: number; max_neurons?: number }
  ) =>
    req<TraceRunResponse>(`/models/${encodeURIComponent(modelId)}/trace/run`, {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  runPatch: (
    modelId: string,
    payload: {
      layer?: string;
      clean_prompt?: string;
      corrupted_prompt?: string;
      clean_sample_idx?: number;
      corrupted_sample_idx?: number;
      sweep_all_layers?: boolean;
      max_neurons?: number;
      clean_answer?: string;
      corrupted_answer?: string;
      pairs?: string[][];
      positions?: "all" | "last";
    }
  ) =>
    req<ActivationPatchResponse>(
      `/models/${encodeURIComponent(modelId)}/trace/patch`,
      { method: "POST", body: JSON.stringify(payload) }
    ),

  runContrastive: (
    modelId: string,
    payload: {
      layer: string;
      target_prompts?: string[];
      retain_prompts?: string[];
      top_k?: number;
    }
  ) =>
    req<ContrastiveScanResponse>(
      `/models/${encodeURIComponent(modelId)}/trace/contrastive`,
      { method: "POST", body: JSON.stringify(payload) }
    ),

  runSae: (
    modelId: string,
    payload: {
      layer: string;
      prompt?: string;
      latent_mult?: number;
      l1_coef?: number;
      steps?: number;
      top_k_features?: number;
      prompts?: string[];
    }
  ) =>
    req<SAEDecomposeResponse>(
      `/models/${encodeURIComponent(modelId)}/trace/sae`,
      { method: "POST", body: JSON.stringify(payload) }
    ),

  discoverCircuit: (
    modelId: string,
    payload: { prompt?: string; keep_fraction?: number; answer?: string; ablation?: "zero" | "mean"; prompts?: string[]; preset?: "capitals" | "landmarks" | "antonyms" | "arithmetic" }
  ) =>
    req<CircuitDiscoverResponse>(
      `/models/${encodeURIComponent(modelId)}/trace/circuit`,
      { method: "POST", body: JSON.stringify(payload) }
    ),

  invertPrompt: (
    modelId: string,
    payload: {
      target: string;
      prefix?: string;
      init_prompt?: string;
      num_tokens?: number;
      steps?: number;
      fluency_weight?: number;
      top_k?: number;
      batch_size?: number;
      ban_target_tokens?: boolean;
      seed?: number;
      min_prob?: number;
      ascii_only?: boolean;
    }
  ) =>
    req<PromptInvertResponse>(
      `/models/${encodeURIComponent(modelId)}/trace/invert`,
      { method: "POST", body: JSON.stringify(payload) }
    ),

  abliterateScan: (
    modelId: string,
    payload: {
      target_prompts?: string[];
      baseline_prompts?: string[];
      preset?: "over_refusal" | "hedging" | null;
      token_pos?: "last" | "mean";
      use_chat_template?: boolean;
      top_k_tokens?: number;
    }
  ) =>
    req<AbliterateScanResponse>(
      `/models/${encodeURIComponent(modelId)}/abliterate/scan`,
      { method: "POST", body: JSON.stringify(payload) }
    ),

  abliterateApply: (
    modelId: string,
    payload: {
      mode: "hook" | "weights";
      strength: number;
      start_block: number;
      end_block?: number | null;
      direction_source: "best" | "layer" | "per_layer";
      direction_layer?: number | null;
      include_embeddings?: boolean;
      run_eval?: boolean;
    }
  ) =>
    req<AbliterateApplyResponse>(
      `/models/${encodeURIComponent(modelId)}/abliterate/apply`,
      { method: "POST", body: JSON.stringify(payload) }
    ),

  abliterateEvaluate: (
    modelId: string,
    payload: {
      test_prompts?: string[];
      max_new_tokens?: number;
      use_chat_template?: boolean;
    }
  ) =>
    req<AbliterateEvalResponse>(
      `/models/${encodeURIComponent(modelId)}/abliterate/evaluate`,
      { method: "POST", body: JSON.stringify(payload) }
    ),

  abliterateClear: (modelId: string) =>
    req<{ cleared: number; active_steering: SteeringVectorInfo[] }>(
      `/models/${encodeURIComponent(modelId)}/abliterate/clear`,
      { method: "POST" }
    ),

  deleteGraph: (graphId: string) =>
    req<{ status: string; graph_id: string }>(
      `/graphs/${encodeURIComponent(graphId)}`,
      { method: "DELETE" }
    ),

  compareModels: (payload: {
    model_id_a: string;
    model_id_b: string;
    prompt?: string;
  }) =>
    req<CompareModelsResponse>(`/trace/compare`, {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  generateReport: (
    modelId: string,
    payload: { title?: string; prompt?: string; include_trace?: boolean; include_patch?: boolean }
  ) =>
    req<TraceReportResponse>(
      `/models/${encodeURIComponent(modelId)}/trace/report`,
      { method: "POST", body: JSON.stringify(payload) }
    ),

  listTraceRuns: (modelId: string) =>
    req<{ model_id: string; runs: TraceRunRecord[] }>(
      `/models/${encodeURIComponent(modelId)}/trace/runs`
    ),

  deleteTraceRun: (modelId: string, runId: string) =>
    req<{ deleted: string }>(
      `/models/${encodeURIComponent(modelId)}/trace/runs/${encodeURIComponent(runId)}`,
      { method: "DELETE" }
    ),

  // -------------------- Phase 3: Synced Code Editor, Precision, Bench & Export --------------------
  getArchCode: (modelId: string) =>
    req<ArchCodeResponse>(`/models/${encodeURIComponent(modelId)}/arch/code`),
  validateArchCode: (
    modelId: string,
    body: { code: string; transfer_policy?: TransferPolicy; init_new?: InitNewPolicy; timeout_s?: number }
  ) =>
    req<ArchValidateResponse>(`/models/${encodeURIComponent(modelId)}/arch/validate`, {
      method: "POST",
      body: JSON.stringify(body),
    }),
  applyArchCode: (
    modelId: string,
    body: { code: string; transfer_policy?: TransferPolicy; init_new?: InitNewPolicy; timeout_s?: number; run_eval?: boolean }
  ) =>
    req<ArchApplyResponse>(`/models/${encodeURIComponent(modelId)}/arch/apply`, {
      method: "POST",
      body: JSON.stringify(body),
    }),
  revertArchCode: (modelId: string, body: { to_base?: boolean; run_eval?: boolean }) =>
    req<ArchRevertResponse>(`/models/${encodeURIComponent(modelId)}/arch/revert`, {
      method: "POST",
      body: JSON.stringify(body),
    }),
  runScriptSandbox: (modelId: string, body: { script: string; run_eval?: boolean }) =>
    req<ScriptRunResponse>(`/models/${encodeURIComponent(modelId)}/script/run`, {
      method: "POST",
      body: JSON.stringify(body),
    }),
  setPrecision: (
    modelId: string,
    body: { layer: string; precision: PrecisionMode; run_eval?: boolean }
  ) =>
    req<PrecisionResponse>(`/models/${encodeURIComponent(modelId)}/precision`, {
      method: "POST",
      body: JSON.stringify(body),
    }),
  resetPrecision: (modelId: string) =>
    req<{ cleared: number; precision_map: Record<string, PrecisionMode> }>(
      `/models/${encodeURIComponent(modelId)}/precision/reset`,
      { method: "POST" }
    ),
  benchCustomOp: (
    modelId: string,
    body: { layer: string; expr: string; iters?: number }
  ) =>
    req<CustomOpBenchmarkResponse>(`/models/${encodeURIComponent(modelId)}/bench/custom_op`, {
      method: "POST",
      body: JSON.stringify(body),
    }),
  exportPackage: (modelId: string, body: { export_name?: string }) =>
    req<ExportPackageResponse>(`/models/${encodeURIComponent(modelId)}/export`, {
      method: "POST",
      body: JSON.stringify(body),
    }),
  listExports: (modelId: string) =>
    req<{ model_id: string; exports: ExportSummary[] }>(
      `/models/${encodeURIComponent(modelId)}/exports`
    ),
  getExportDownloadUrl: (modelId: string, exportName: string) =>
    `/api/models/${encodeURIComponent(modelId)}/exports/${encodeURIComponent(exportName)}/download`,
};

export interface ModelSizes {
  context: number;
  hidden: number;
  heads: number;
  mlp: number;
  vocab: number;
}

export interface BlockInfo {
  index: number;
  /** Which block of the original model this is. */
  origin: number;
  name: string;
  heads: number;
  scales: number[];
  skipped: boolean;
  attn_off: boolean;
  has_mlp: boolean;
  mlp_off: boolean;
  norms: string[];
  norm_off: string[];
  has_activation: boolean;
  activation: string;
  additions: { id: string; type: string; strength: number; trained?: number; target?: "attn" | "mlp"; using?: string }[];
  /** Neurons inside the block's MLP; 0 if it can't be widened. */
  mlp_size: number;
}

export interface BlocksScan {
  token: string;
  prob: number;
  heads: number[][];
  blocks: number[];
}

export interface BlocksCompare {
  before: string;
  after: string;
  next: { token: string; before: number; after: number }[];
}

export interface FactResult {
  block: number;
  before: number;
  after: number;
  steps: number;
  controls: { prompt: string; was: string; now: string }[];
  subject?: string | null;
  checks?: { prompt: string; was: string; now: string; kl: number }[];
  neighbours?: FactCheck[];
  rewordings?: FactCheck[];
  kept_subjects?: string[];
  warnings?: string[];
  impact_diff?: EvalDiffResponse;
}

/** A sentence the edit never saw: its top word and the new answer's chance, before and after. */
export interface FactCheck {
  prompt: string;
  was: string;
  now: string;
  answer_before: number;
  answer_after: number;
}
