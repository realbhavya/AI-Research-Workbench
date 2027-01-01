from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field


# -------------------- Models --------------------

class LoadModelRequest(BaseModel):
    model_key: str = "xor_mlp"  # "xor_mlp", "mod_add_mlp", "gpt2", or local/HF repo ID
    source_type: Literal["builtin", "huggingface", "safetensors_overlay"] = "builtin"
    checkpoint_path: Optional[str] = None   # Required for source_type="safetensors_overlay"
    gguf_file: Optional[str] = None         # Optional .gguf filename inside HF repo or local folder
    quantization: Literal["auto", "none", "bf16", "int8", "int4"] = "auto"
    device_map: Literal["single", "auto"] = "single"
    subfolder: Optional[str] = None
    trust_remote_code: bool = False
    local_files_only: bool = False
    model_id: Optional[str] = None
    device: Optional[str] = None            # "cpu", "cuda", "mps", or None (auto)


# -------------------- Surgery --------------------

class WeightEditRequest(BaseModel):
    layer: str
    param: Literal["weight", "bias"]
    index: List[int]                        # Canonical: [out_idx, in_idx] or [out_idx]
    value: float
    run_eval: bool = False                  # True = return immediate diff impact report


class EdgeSurgeryRequest(BaseModel):
    layer: str
    out_idx: int
    in_idx: int
    mode: Literal["soft_mute", "hard_zero", "restore"]
    run_eval: bool = False


class AddSkipConnectionRequest(BaseModel):
    connection_id: Optional[str] = None
    source_layer: str
    target_layer: str
    mode: Literal["direct", "projected"] = "direct"
    # Function-preserving defaults: alpha=0.0 for "direct", zero-init matrix for "projected"
    alpha: float = 0.0
    run_eval: bool = False


class RemoveSkipConnectionRequest(BaseModel):
    connection_id: str
    run_eval: bool = False


class DormancyRequest(BaseModel):
    layer: str
    mode: Literal["active", "soft_mute", "hard_zero", "physical_slice"]
    indices: List[int] = Field(default_factory=list)
    selector: Optional[str] = None          # Optional range syntax, e.g. "0, 2, 4-6"
    solo: bool = False                      # True = keep ONLY selected indices
    next_layer: Optional[str] = None        # Optional downstream pair for physical_slice
    run_eval: bool = False


class DormancySuggestRequest(BaseModel):
    layer: str
    method: Literal["activation_freq", "wanda"] = "wanda"
    top_k: int = Field(5, ge=1, le=256)
    prompt: Optional[str] = None            # Used for causal LM calibration


# -------------------- Branches, Presets, Eval --------------------

class PresetCreateRequest(BaseModel):
    name: str
    description: str = ""


class CommitBranchRequest(BaseModel):
    name: str
    message: str = ""


class CheckoutBranchRequest(BaseModel):
    name: str


class EvalRequest(BaseModel):
    prompt: Optional[str] = None
    max_new_tokens: int = 12
    seed: int = 42


# -------------------- Arbitrary N-Model Graph --------------------

class GraphNodeSchema(BaseModel):
    id: str
    kind: Literal["model", "input", "output", "aggregator"]
    model_id: Optional[str] = None
    agg_mode: Literal["concat", "mean", "weighted_sum", "passthrough"] = "passthrough"
    weights: Optional[List[float]] = None
    group: Optional[str] = None             # Macro-Group label for UI collapsing


class GraphEdgeSchema(BaseModel):
    id: str
    source: str
    target: str
    source_port: str = "out"
    target_port: str = "in"
    is_feedback: bool = False               # Intentional bounded loop edge


class CreateGraphRequest(BaseModel):
    graph_id: str
    nodes: List[GraphNodeSchema]
    edges: List[GraphEdgeSchema]
    max_loop_iters: int = Field(1, ge=1, le=32)
    max_gpu_models: int = Field(1, ge=1, le=32)


class GraphRunRequest(BaseModel):
    # Map input_node_id -> string, nested float list (tensor), or dict {"tensor": [...]}
    inputs: Dict[str, Any]
    edited_model_ids: Optional[List[str]] = None
    max_new_tokens: int = 12
    seed: int = 42


class GraphEvalRequest(BaseModel):
    inputs: Dict[str, Any]
    max_new_tokens: int = 12
    seed: int = 42


class GraphSnapshotRequest(BaseModel):
    snapshot_name: str
    message: str = ""


# -------------------- Phase 2: Tracer, Patching, Steering, SAE, Circuit --------------------

class TraceRequest(BaseModel):
    prompt: Optional[str] = None
    layer: Optional[str] = None
    top_k: int = Field(8, ge=1, le=32)
    max_neurons: int = Field(64, ge=4, le=128)


class ActivationPatchRequest(BaseModel):
    layer: Optional[str] = None
    clean_prompt: Optional[str] = None
    corrupted_prompt: Optional[str] = None
    clean_sample_idx: Optional[int] = None
    corrupted_sample_idx: Optional[int] = None
    target_idx: Optional[int] = None
    neuron_indices: Optional[List[int]] = None
    sweep_all_layers: bool = True
    max_neurons: int = Field(32, ge=1, le=64)
    clean_answer: Optional[str] = Field(None, max_length=100)      # e.g. "Paris": compare these two words,
    corrupted_answer: Optional[str] = Field(None, max_length=100)  # e.g. "Warsaw", not the model's top guesses
    # More [clean, corrupted] or [clean, corrupted, clean_answer, corrupted_answer] pairs: mean ± spread per layer
    pairs: List[List[Optional[str]]] = Field(default_factory=list, max_length=20)
    positions: Literal["all", "last"] = "all"  # "last": patch only the last word, where the answer is read off


class ContrastiveScanRequest(BaseModel):
    layer: str
    target_prompts: Optional[List[str]] = None
    retain_prompts: Optional[List[str]] = None
    target_sample_indices: Optional[List[int]] = None
    retain_sample_indices: Optional[List[int]] = None
    top_k: int = Field(10, ge=1, le=64)


class SteeringVectorRequest(BaseModel):
    layer: str
    vector: List[float]
    alpha: float = 1.0
    label: str = "concept"
    normalize: bool = True
    mode: Literal["add", "ablate"] = "add"
    run_eval: bool = False


class RemoveSteeringRequest(BaseModel):
    layer: str
    run_eval: bool = False


class SAEDecomposeRequest(BaseModel):
    layer: str
    prompt: Optional[str] = None
    latent_mult: int = Field(2, ge=1, le=8)
    l1_coef: float = Field(0.01, ge=0.0, le=1.0)
    steps: int = Field(300, ge=20, le=1000)
    top_k_features: int = Field(12, ge=1, le=32)
    prompts: List[str] = Field(default_factory=list, max_length=50)  # sentences to fit on; default: check sentences


class CircuitDiscoverRequest(BaseModel):
    prompt: Optional[str] = None
    target_idx: Optional[int] = None
    keep_fraction: float = Field(0.35, ge=0.05, le=1.0)
    min_edges_per_layer: int = Field(2, ge=1, le=16)
    max_display_edges: int = Field(180, ge=10, le=500)
    answer: Optional[str] = Field(None, max_length=100)  # the answer word to explain, instead of target_idx
    ablation: Literal["zero", "mean"] = "zero"           # what removed edges become
    prompts: List[str] = Field(default_factory=list, max_length=50)  # more prompts of the same task
    preset: Optional[Literal["capitals", "landmarks", "antonyms", "arithmetic"]] = None


class CompareModelsRequest(BaseModel):
    model_id_a: str
    model_id_b: str
    prompt: Optional[str] = None


class TraceReportRequest(BaseModel):
    title: Optional[str] = None
    prompt: Optional[str] = None
    include_trace: bool = True
    include_patch: bool = False
    save_to_store: bool = True


# -------------------- Phase 3: Synced Code Editor, Precision, Bench & Export --------------------

class ArchValidateRequest(BaseModel):
    code: str
    transfer_policy: Literal["net2net", "slice", "zero_pad"] = "net2net"
    init_new: Literal["zero_init", "identity_if_square", "keep_init"] = "zero_init"
    timeout_s: float = Field(20.0, ge=1.0, le=60.0)


class ArchApplyRequest(BaseModel):
    code: str
    transfer_policy: Literal["net2net", "slice", "zero_pad"] = "net2net"
    init_new: Literal["zero_init", "identity_if_square", "keep_init"] = "zero_init"
    timeout_s: float = Field(20.0, ge=1.0, le=60.0)
    run_eval: bool = False


class ArchRevertRequest(BaseModel):
    to_base: bool = False
    run_eval: bool = False


class ScriptRunRequest(BaseModel):
    script: str
    run_eval: bool = False


class PrecisionRequest(BaseModel):
    layer: str
    precision: Literal["FP32", "BF16", "INT8", "INT4"]
    run_eval: bool = False


class CustomOpBenchmarkRequest(BaseModel):
    layer: str
    expr: str = "F.linear(x, w, b)"
    iters: int = Field(80, ge=5, le=500)


class ExportPackageRequest(BaseModel):
    export_name: Optional[str] = None


class NeuronRef(BaseModel):
    layer: str
    neuron: int


class Injection(NeuronRef):
    value: float
    mode: Literal["add", "set"] = "add"


class AddNeuronsRequest(BaseModel):
    where: str
    count: int = 1
    run_eval: bool = False


class InferRequest(BaseModel):
    inject: List[Injection] = Field(default_factory=list, max_length=32)
    probe: List[NeuronRef] = Field(default_factory=list, max_length=32)
    values: Optional[List[float]] = Field(None, max_length=4096)
    prompt: Optional[str] = Field(None, max_length=4000)


class LinkRequest(BaseModel):
    layer: str
    scale: Optional[float] = None
    prune: Optional[float] = None
    cut: Optional[bool] = None
    bypass: Optional[bool] = None
    run_eval: bool = False


class InsertLayerRequest(BaseModel):
    before: str
    run_eval: bool = False


class RemoveLayerRequest(BaseModel):
    name: str
    run_eval: bool = False


class BlockRequest(BaseModel):
    block: int
    head: Optional[int] = None
    scale: Optional[float] = None
    skip: Optional[bool] = None
    attention: Optional[bool] = None
    mlp: Optional[bool] = None
    norm: Optional[str] = None
    norm_on: Optional[bool] = None
    activation: Optional[str] = None
    run_eval: bool = False


class LayoutRequest(BaseModel):
    order: List[int] = Field(..., min_length=1, max_length=512)
    run_eval: bool = False


class ResizeRequest(BaseModel):
    context: Optional[int] = None
    hidden: Optional[int] = None
    heads: Optional[int] = None
    mlp: Optional[int] = None
    words: Optional[List[str]] = Field(None, max_length=20)
    run_eval: bool = False


class PromptRequest(BaseModel):
    prompt: str = Field(..., max_length=4000)
    answer: str = Field("", max_length=200)
    max_new_tokens: int = Field(20, ge=1, le=200)


class AddPartRequest(BaseModel):
    block: int
    type: str
    target: Optional[str] = None
    using: Optional[str] = None
    code: Optional[str] = Field(None, max_length=20000)
    run_eval: bool = False


class PartRequest(BaseModel):
    id: str
    strength: float = 1.0
    run_eval: bool = False


class WidenRequest(BaseModel):
    block: int
    count: int = 16
    run_eval: bool = False


class ChecksRequest(BaseModel):
    """Held-out sentences that every measurement of a language model uses."""
    prompts: List[str] = Field(..., min_length=1, max_length=50)


class FactRequest(BaseModel):
    prompt: str = Field(..., max_length=1000)
    answer: str = Field(..., max_length=200)
    block: Optional[int] = None
    subject: Optional[str] = Field(None, max_length=200)   # the edit keys on it; without one, on the last word
    rewordings: List[str] = Field(default_factory=list, max_length=10)  # other phrasings that should change too
    train_on: List[str] = Field(default_factory=list, max_length=10)    # more phrasings to train on (not measured)
    spread_layers: int = Field(1, ge=1, le=5)                           # >1 spreads edit MEMIT-style across MLP blocks
    run_eval: bool = False


class TeachRequest(BaseModel):
    examples: List[str] = Field(..., min_length=1, max_length=50)
    steps: int = Field(10, ge=1, le=200)
    target: Literal["lora", "parts", "imitate"] = "lora"
    resume: bool = False
    part: Optional[str] = None
    test_examples: List[str] = Field(default_factory=list, max_length=50)  # held out: never trained on


class PromptInvertRequest(BaseModel):
    target: str = Field(..., min_length=1, max_length=500)
    prefix: str = Field("", max_length=2000)
    init_prompt: str = Field("", max_length=1000)
    num_tokens: int = Field(6, ge=1, le=32)
    steps: int = Field(25, ge=1, le=200)
    fluency_weight: float = Field(0.0, ge=0.0, le=5.0)
    top_k: int = Field(64, ge=4, le=256)
    batch_size: int = Field(32, ge=4, le=128)
    ban_target_tokens: bool = False
    seed: int = 0
    min_prob: float = Field(0.5, ge=0.0, le=1.0)
    ascii_only: bool = True


class AbliterateScanRequest(BaseModel):
    target_prompts: List[str] = Field(default_factory=list, max_length=64)
    baseline_prompts: List[str] = Field(default_factory=list, max_length=64)
    preset: Optional[Literal["over_refusal", "hedging"]] = None
    token_pos: Literal["last", "mean"] = "last"
    use_chat_template: bool = True
    top_k_tokens: int = Field(5, ge=0, le=16)
    target_sample_indices: Optional[List[int]] = None
    baseline_sample_indices: Optional[List[int]] = None


class AbliterateApplyRequest(BaseModel):
    mode: Literal["hook", "weights"] = "hook"
    strength: float = Field(1.0, ge=-2.0, le=3.0)
    start_block: int = Field(0, ge=0)
    end_block: Optional[int] = Field(None, ge=0)
    direction_source: Literal["best", "layer", "per_layer"] = "best"
    direction_layer: Optional[int] = Field(None, ge=0)
    include_embeddings: bool = False
    run_eval: bool = False


class AbliterateEvalRequest(BaseModel):
    test_prompts: List[str] = Field(default_factory=list, max_length=32)
    max_new_tokens: int = Field(48, ge=4, le=200)
    use_chat_template: bool = True
