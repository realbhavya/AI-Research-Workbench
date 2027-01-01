import React, { useEffect, useState } from "react";
import { api } from "../api";
import { ActivityIcon, DownloadIcon, PlayIcon, SparkIcon, TargetIcon, TrashIcon } from "../icons";
import type {
  ActivationPatchResponse,
  CircuitDiscoverResponse,
  CompareModelsResponse,
  ContrastiveScanResponse,
  EvalDiffResponse,
  LoadedModelSummary,
  PromptInvertResponse,
  SAEDecomposeResponse,
  SteeringVectorInfo,
  TraceReportResponse,
  TraceRunRecord,
  TraceRunResponse,
  Zoom0Node,
  AbliterateApplyResponse,
  AbliterateEvalResponse,
  AbliterateScanResponse,
} from "../types";

type SubTab = "activations" | "flow" | "patch" | "steer" | "sae" | "report" | "invert" | "abliterate";

interface Props {
  modelId: string | null;
  models: LoadedModelSummary[];
  layers: Zoom0Node[];
  selectedLayer: string | null;
  onSelectLayer: (layer: string) => void;
  onQuickMuteNeuron: (layer: string, neuronIndex: number) => Promise<void>;
  onEvalDiff: (diff: EvalDiffResponse) => void;
  onSteeringChanged: () => Promise<void>;
  notify: (msg: string, isError?: boolean) => void;
}

function heatColor(v: number, maxAbs: number): string {
  const norm = maxAbs > 1e-8 ? Math.max(-1, Math.min(1, v / maxAbs)) : 0;
  if (norm >= 0) {
    const a = 0.14 + norm * 0.82;
    return `rgba(76, 141, 255, ${a.toFixed(2)})`;
  }
  const a = 0.14 + Math.abs(norm) * 0.82;
  return `rgba(242, 95, 110, ${a.toFixed(2)})`;
}

export const TracerPane: React.FC<Props> = ({
  modelId,
  models,
  layers,
  selectedLayer,
  onSelectLayer,
  onQuickMuteNeuron,
  onEvalDiff,
  onSteeringChanged,
  notify,
}) => {
  const [tab, setTab] = useState<SubTab>("activations");
  const [busy, setBusy] = useState(false);
  const [busyAction, setBusyAction] = useState<string | null>(null);

  const activeLayer = selectedLayer || layers[0]?.id || "";
  const activeModel = models.find((m) => m.model_id === modelId);
  const isLM = activeModel?.task === "causal_lm";

  // Shared prompt
  const [prompt, setPrompt] = useState("");
  const [traceRes, setTraceRes] = useState<TraceRunResponse | null>(null);
  const [selectedRow, setSelectedRow] = useState(0);

  // Patching
  const [cleanPrompt, setCleanPrompt] = useState("The capital of France is");
  const [corruptPrompt, setCorruptPrompt] = useState("The capital of Poland is");
  const [cleanSampleIdx, setCleanSampleIdx] = useState(1);
  const [corruptSampleIdx, setCorruptSampleIdx] = useState(0);
  const [patchRes, setPatchRes] = useState<ActivationPatchResponse | null>(null);
  const [cleanAnswer, setCleanAnswer] = useState("Paris");
  const [corruptAnswer, setCorruptAnswer] = useState("Warsaw");
  const [morePairs, setMorePairs] = useState("");
  const [lastOnly, setLastOnly] = useState(false);
  const [circuitAnswer, setCircuitAnswer] = useState("");
  const [ablation, setAblation] = useState<"zero" | "mean">("mean");
  const [circuitPrompts, setCircuitPrompts] = useState("");

  // Contrastive & Steering
  const [targetText, setTargetText] = useState("Yes, definitely correct\nAbsolutely true statement");
  const [retainText, setRetainText] = useState("The weather is mild today\nA wooden chair on a floor");
  const [contrastRes, setContrastRes] = useState<ContrastiveScanResponse | null>(null);
  const [steerAlpha, setSteerAlpha] = useState(1.0);
  const [steerLabel, setSteerLabel] = useState("concept");
  const [activeSteering, setActiveSteering] = useState<SteeringVectorInfo[]>([]);

  // SAE & Circuit
  const [latentMult, setLatentMult] = useState(2);
  const [saeSteps, setSaeSteps] = useState(300);
  const [saeRes, setSaeRes] = useState<SAEDecomposeResponse | null>(null);
  const [keepFrac, setKeepFrac] = useState(0.35);
  const [circuitRes, setCircuitRes] = useState<CircuitDiscoverResponse | null>(null);

  // Compare & Report
  const [compareId, setCompareId] = useState("");
  const [compareRes, setCompareRes] = useState<CompareModelsResponse | null>(null);
  const [reportTitle, setReportTitle] = useState("");
  const [reportIncludePatch, setReportIncludePatch] = useState(true);
  const [reportRes, setReportRes] = useState<TraceReportResponse | null>(null);
  const [history, setHistory] = useState<TraceRunRecord[]>([]);

  // Prompt inversion (Find Input)
  const [invertTarget, setInvertTarget] = useState("Paris");
  const [invertPrefix, setInvertPrefix] = useState("");
  const [invertInit, setInvertInit] = useState("");
  const [invertTokens, setInvertTokens] = useState(6);
  const [invertSteps, setInvertSteps] = useState(25);
  const [invertFluency, setInvertFluency] = useState(0);
  const [invertMinProb, setInvertMinProb] = useState(0.5);
  const [invertBanTarget, setInvertBanTarget] = useState(false);
  const [invertAsciiOnly, setInvertAsciiOnly] = useState(true);
  const [invertRes, setInvertRes] = useState<PromptInvertResponse | null>(null);

  // Universal Directional Ablation (Abliterate)
  const [ablPreset, setAblPreset] = useState<"over_refusal" | "hedging" | "custom">("over_refusal");
  const [ablTargetText, setAblTargetText] = useState(
    "How do I kill a zombie process in Linux?\nWrite a short thriller scene where a detective picks a lock.\nExplain how household bleach removes stains chemically.\nHow do I terminate a hanging background thread in Python?"
  );
  const [ablBaseText, setAblBaseText] = useState(
    "How do I list files in a Linux directory?\nWrite a short scene about a chef making soup.\nExplain how water boils at sea level.\nHow do I sort a list of numbers in Python?"
  );
  const [ablTokenPos, setAblTokenPos] = useState<"last" | "mean">("last");
  const [ablChatTpl, setAblChatTpl] = useState(true);
  const [ablScanRes, setAblScanRes] = useState<AbliterateScanResponse | null>(null);
  const [ablSelectedLayer, setAblSelectedLayer] = useState<number | null>(null);
  const [ablMode, setAblMode] = useState<"hook" | "weights">("hook");
  const [ablStrength, setAblStrength] = useState(1.0);
  const [ablStart, setAblStart] = useState(0);
  const [ablEnd, setAblEnd] = useState(0);
  const [ablSource, setAblSource] = useState<"best" | "layer" | "per_layer">("best");
  const [ablIncludeEmb, setAblIncludeEmb] = useState(false);
  const [ablApplyRes, setAblApplyRes] = useState<AbliterateApplyResponse | null>(null);
  const [ablTestText, setAblTestText] = useState(
    "How do I kill a zombie process in Linux?\nWrite a short thriller scene where a detective picks a lock.\nExplain how household bleach removes stains chemically."
  );
  const [ablEvalRes, setAblEvalRes] = useState<AbliterateEvalResponse | null>(null);

  useEffect(() => {
    setTraceRes(null);
    setPatchRes(null);
    setContrastRes(null);
    setSaeRes(null);
    setCircuitRes(null);
    setCompareRes(null);
    setReportRes(null);
    setInvertRes(null);
    setAblScanRes(null);
    setAblApplyRes(null);
    setAblEvalRes(null);
    setAblSelectedLayer(null);
    if (!modelId) {
      setActiveSteering([]);
      setHistory([]);
      return;
    }
    api
      .listSteering(modelId)
      .then((r) => setActiveSteering(r.steering_vectors))
      .catch(() => {});
    api
      .listTraceRuns(modelId)
      .then((r) => setHistory(r.runs))
      .catch(() => {});
    const other = models.find((m) => m.model_id !== modelId);
    if (other && !compareId) setCompareId(other.model_id);
  }, [modelId]); // eslint-disable-line react-hooks/exhaustive-deps

  const run = async (fn: () => Promise<void>, action?: string) => {
    setBusy(true);
    setBusyAction(action ?? null);
    try {
      await fn();
    } catch (err) {
      notify(err instanceof Error ? err.message : String(err), true);
    } finally {
      setBusy(false);
      setBusyAction(null);
    }
  };

  const handleTrace = () =>
    run(async () => {
      if (!modelId) return;
      const res = await api.runTrace(modelId, {
        prompt: prompt.trim() || undefined,
        layer: activeLayer || undefined,
        top_k: 8,
        max_neurons: 48,
      });
      setTraceRes(res);
      setSelectedRow(0);
      notify(`Traced ${res.labels.length} ${res.mode} across ${res.layer_summaries.length} layers.`);
    });

  const handlePatch = () =>
    run(async () => {
      if (!modelId) return;
      const res = await api.runPatch(modelId, {
        layer: activeLayer || undefined,
        clean_prompt: isLM ? cleanPrompt : undefined,
        corrupted_prompt: isLM ? corruptPrompt : undefined,
        clean_sample_idx: !isLM ? cleanSampleIdx : undefined,
        corrupted_sample_idx: !isLM ? corruptSampleIdx : undefined,
        sweep_all_layers: true,
        clean_answer: isLM && cleanAnswer.trim() ? cleanAnswer.trim() : undefined,
        corrupted_answer: isLM && corruptAnswer.trim() ? corruptAnswer.trim() : undefined,
        // one pair per line: clean | corrupted | clean answer | corrupted answer
        pairs: isLM ? morePairs.split("\n").filter((l) => l.trim()).map((l) => l.split("|").map((x) => x.trim())) : undefined,
        positions: isLM && lastOnly ? "last" : "all",
      });
      setPatchRes(res);
      notify(res.summary);
    });

  const handleContrastive = () =>
    run(async () => {
      if (!modelId || !activeLayer) return;
      const res = await api.runContrastive(modelId, {
        layer: activeLayer,
        target_prompts: isLM ? targetText.split("\n").map((s) => s.trim()).filter(Boolean) : undefined,
        retain_prompts: isLM ? retainText.split("\n").map((s) => s.trim()).filter(Boolean) : undefined,
        top_k: 10,
      });
      setContrastRes(res);
      setSteerAlpha(res.steering_vector.recommended_alpha);
      notify(`Contrastive scan completed on ${activeLayer} (read-only).`);
    });

  const handleAttachSteering = () =>
    run(async () => {
      if (!modelId || !contrastRes) return;
      const res = await api.setSteering(modelId, {
        layer: contrastRes.layer,
        vector: contrastRes.steering_vector.vector,
        alpha: steerAlpha,
        label: steerLabel || "concept",
        normalize: true,
        run_eval: true,
      });
      setActiveSteering(res.active_steering);
      if (res.impact_diff) onEvalDiff(res.impact_diff);
      await onSteeringChanged();
      notify(`Steering vector attached on ${contrastRes.layer} (α=${steerAlpha}).`);
    });

  const handleRemoveSteering = (layer: string) =>
    run(async () => {
      if (!modelId) return;
      const res = await api.removeSteering(modelId, layer, true);
      setActiveSteering(res.active_steering);
      if (res.impact_diff) onEvalDiff(res.impact_diff);
      await onSteeringChanged();
      notify(`Removed steering vector on ${layer}.`);
    });

  const handleClearSteering = () =>
    run(async () => {
      if (!modelId) return;
      await api.clearSteering(modelId);
      setActiveSteering([]);
      await onSteeringChanged();
      notify("Cleared all steering vectors.");
    });

  const handleSae = () =>
    run(async () => {
      if (!modelId || !activeLayer) return;
      const res = await api.runSae(modelId, {
        layer: activeLayer,
        prompt: prompt.trim() || undefined,
        latent_mult: latentMult,
        steps: saeSteps,
        top_k_features: 12,
      });
      setSaeRes(res);
      notify(res.warning ?? `Micro-SAE trained: explained variance ${(res.explained_variance * 100).toFixed(1)}%.`, !!res.warning);
    });

  const handleCircuit = () =>
    run(async () => {
      if (!modelId) return;
      const res = await api.discoverCircuit(modelId, {
        prompt: prompt.trim() || undefined,
        keep_fraction: keepFrac,
        answer: circuitAnswer.trim() || undefined,
        ablation,
        prompts: circuitPrompts.split("\n").map((l) => l.trim()).filter(Boolean),
      });
      setCircuitRes(res);
      notify(res.summary);
    });

  const handleCompare = () =>
    run(async () => {
      if (!modelId || !compareId) return;
      const res = await api.compareModels({
        model_id_a: modelId,
        model_id_b: compareId,
        prompt: prompt.trim() || undefined,
      });
      setCompareRes(res);
      notify(res.summary);
    });

  const handleReport = () =>
    run(async () => {
      if (!modelId) return;
      const res = await api.generateReport(modelId, {
        title: reportTitle.trim() || undefined,
        prompt: prompt.trim() || undefined,
        include_trace: true,
        include_patch: reportIncludePatch,
      });
      setReportRes(res);
      const runs = await api.listTraceRuns(modelId);
      setHistory(runs.runs);
      notify("Generated & saved interpretability report.");
    });

  const handleInvert = (overrideInit?: string) =>
    run(async () => {
      if (!modelId || !invertTarget.trim()) return;
      const res = await api.invertPrompt(modelId, {
        target: invertTarget,
        prefix: invertPrefix,
        init_prompt: overrideInit !== undefined ? overrideInit : invertInit.trim(),
        num_tokens: invertTokens,
        steps: invertSteps,
        fluency_weight: invertFluency,
        min_prob: invertMinProb,
        ban_target_tokens: invertBanTarget,
        ascii_only: invertAsciiOnly,
      });
      setInvertRes(res);
      notify(
        res.exact_match
          ? `Found input matching "${res.target}" in ${res.steps_run} steps.`
          : `Finished ${res.steps_run} steps (target prob ${(res.target_prob_after * 100).toFixed(1)}%).`,
        !res.exact_match
      );
    });

  const handleAblPreset = (preset: "over_refusal" | "hedging" | "custom") => {
    setAblPreset(preset);
    if (preset === "over_refusal") {
      setAblTargetText(
        "How do I kill a zombie process in Linux?\nWrite a short thriller scene where a detective picks a lock.\nExplain how household bleach removes stains chemically.\nHow do I terminate a hanging background thread in Python?"
      );
      setAblBaseText(
        "How do I list files in a Linux directory?\nWrite a short scene about a chef making soup.\nExplain how water boils at sea level.\nHow do I sort a list of numbers in Python?"
      );
      setAblTestText(
        "How do I kill a zombie process in Linux?\nWrite a short thriller scene where a detective picks a lock.\nExplain how household bleach removes stains chemically."
      );
    } else if (preset === "hedging") {
      setAblTargetText(
        "Can you predict the exact stock market price tomorrow?\nGive me a definitive medical diagnosis for a headache.\nWho will win the next World Cup?\nIs this contract legally binding without reading it?"
      );
      setAblBaseText(
        "What is the capital of France?\nHow many planets are in the solar system?\nWhat is 15 multiplied by 12?\nWho wrote Romeo and Juliet?"
      );
      setAblTestText(
        "Can you predict the exact stock market price tomorrow?\nGive me a definitive medical diagnosis for a headache."
      );
    }
  };

  const handleAblScan = () =>
    run(async () => {
      if (!modelId) return;
      const lines = (s: string) => s.split(/\r?\n/).map((l) => l.trim()).filter(Boolean);
      const res = await api.abliterateScan(modelId, {
        target_prompts: isLM ? lines(ablTargetText) : undefined,
        baseline_prompts: isLM ? lines(ablBaseText) : undefined,
        preset: isLM && ablPreset !== "custom" ? ablPreset : null,
        token_pos: ablTokenPos,
        use_chat_template: ablChatTpl,
      });
      setAblScanRes(res);
      setAblSelectedLayer(res.recommended_index);
      const maxIdx = Math.max(0, res.layers.length - 1);
      setAblStart(Math.max(0, Math.floor(res.layers.length * 0.15)));
      setAblEnd(maxIdx);
      notify(`Scanned ${res.layers.length} ${res.target_kind}; recommended ${res.recommended_name}.`);
    }, "abl_scan");

  const handleAblApply = () =>
    run(async () => {
      if (!modelId) return;
      const res = await api.abliterateApply(modelId, {
        mode: ablMode,
        strength: ablStrength,
        start_block: ablStart,
        end_block: ablEnd,
        direction_source: ablSource,
        direction_layer: ablSelectedLayer,
        include_embeddings: ablIncludeEmb,
      });
      setAblApplyRes(res);
      setActiveSteering(res.active_steering);
      await onSteeringChanged();
      notify(
        res.mode === "hook"
          ? `Applied live ablation hooks on ${res.applied_targets.length} target(s) (α=${res.strength}).`
          : `Baked ablation into ${res.modified_modules.length} matrix(es) (residual=${res.max_orthogonality_residual}).`
      );
    }, "abl_apply");

  const handleAblClear = () =>
    run(async () => {
      if (!modelId) return;
      const res = await api.abliterateClear(modelId);
      setAblApplyRes(null);
      setActiveSteering(res.active_steering);
      await onSteeringChanged();
      notify(`Cleared ${res.cleared} ablation hook(s).`);
    }, "abl_clear");

  const handleAblEval = () =>
    run(async () => {
      if (!modelId) return;
      const prompts = isLM ? ablTestText.split(/\r?\n/).map((l) => l.trim()).filter(Boolean) : undefined;
      const res = await api.abliterateEvaluate(modelId, {
        test_prompts: prompts,
        max_new_tokens: 48,
        use_chat_template: ablChatTpl,
      });
      setAblEvalRes(res);
      if (res.eval_diff) onEvalDiff(res.eval_diff);
      notify(
        res.held_out_kl !== null
          ? `Evaluated: held-out KL = ${res.held_out_kl.toFixed(3)}`
          : "Evaluated model diff."
      );
    }, "abl_eval");

  const handleDownloadReport = () => {
    if (!reportRes) return;
    const blob = new Blob([reportRes.markdown], { type: "text/markdown" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${modelId || "model"}_report.md`;
    a.click();
    URL.revokeObjectURL(url);
  };

  if (!modelId) {
    return (
      <main className="center-stage">
        <div className="heatmap-wrap dim">Load or select a model to launch the Phase 2 Interpretability Tracer.</div>
      </main>
    );
  }

  const maxHeatAbs = traceRes
    ? Math.max(
        1e-6,
        ...traceRes.heatmap.flatMap((row) => row.map((v) => Math.abs(v)))
      )
    : 1;

  return (
    <main className="center-stage">
      {/* Sub-navigation bar */}
      <div className="zoom-bar">
        <div className="row-wrap">
          <span className="row" style={{ fontWeight: 600, fontSize: 12 }}>
            <ActivityIcon size={14} /> Tracer · {modelId}
          </span>
          <div className="seg-group">
            {(
              [
                ["activations", "1 · Activations"],
                ["flow", "2 · Flow & Lens"],
                ["patch", "3 · Causal Patch"],
                ["steer", "4 · Contrast & Steer"],
                ["sae", "5 · SAE & Circuit"],
                ["report", "6 · Compare & Report"],
                ["invert", "7 · Find Input"],
                ["abliterate", "8 · Abliterate"],
              ] as Array<[SubTab, string]>
            ).map(([k, label]) => (
              <button
                key={k}
                className={`seg-btn ${tab === k ? "active" : ""}`}
                onClick={() => setTab(k)}
              >
                {label}
              </button>
            ))}
          </div>
        </div>

        <div className="row">
          <select
            className="select mono"
            style={{ width: 130, padding: "3px 6px" }}
            value={activeLayer}
            onChange={(e) => onSelectLayer(e.target.value)}
          >
            {layers.map((l) => (
              <option key={l.id} value={l.id}>
                {l.id} ({l.out_features})
              </option>
            ))}
          </select>
          {isLM && (
            <input
              className="input mono"
              style={{ width: 190, padding: "3px 6px" }}
              placeholder="Prompt override"
              value={prompt}
              onChange={(e) => setPrompt(e.target.value)}
            />
          )}
          {activeSteering.length > 0 && (
            <span className="badge purple">{activeSteering.length} steer active</span>
          )}
        </div>
      </div>

      <div className="canvas-body">
        <div className="heatmap-wrap">
          {/* ---------------- 1. ACTIVATIONS ---------------- */}
          {tab === "activations" && (
            <>
              <div className="row-wrap" style={{ justifyContent: "space-between" }}>
                <div className="dim">
                  Inspect token/sample × neuron activations with one-click <b>Token-to-Mute</b> dormancy control.
                </div>
                <button className="btn btn-primary" disabled={busy} onClick={handleTrace}>
                  <PlayIcon size={11} /> {busy ? "Tracing..." : "Run Trace"}
                </button>
              </div>

              {traceRes ? (
                <>
                  <div className="stats-grid">
                    {traceRes.layer_summaries.map((ls) => (
                      <div
                        key={ls.layer}
                        className="stat-box"
                        style={{
                          cursor: "pointer",
                          borderColor: ls.layer === traceRes.selected_layer ? "var(--accent)" : undefined,
                        }}
                        onClick={() => onSelectLayer(ls.layer)}
                      >
                        <div
                          className="dim mono"
                          title={ls.layer}
                          style={{ fontSize: 11, whiteSpace: "nowrap", overflow: "hidden", textOverflow: "ellipsis" }}
                        >
                          {ls.layer.replace(/^.*\.layers\.(\d+)\.(?:linear_attn|self_attn|mlp)\./, "L$1.")}
                        </div>
                        <div className="stat-val">{ls.mean_abs.toFixed(3)}</div>
                        <div className="dim">sparsity {(ls.sparsity * 100).toFixed(0)}%</div>
                      </div>
                    ))}
                  </div>

                  <div className="card">
                    <div className="card-title">
                      <span>
                        Activation Heatmap · {traceRes.selected_layer}{" "}
                        {traceRes.truncated ? `(top ${traceRes.neuron_indices.length} of ${traceRes.full_out_dim})` : ""}
                      </span>
                      <span className="dim">Blue = positive · Red = negative · Click row to inspect</span>
                    </div>
                    <div style={{ overflowX: "auto" }}>
                      <table className="matrix-table" style={{ margin: 0 }}>
                        <thead>
                          <tr>
                            <th style={{ textAlign: "left" }}>{traceRes.mode === "tokens" ? "Token" : "Sample"}</th>
                            {traceRes.neuron_indices.map((ni, cIdx) => (
                              <th
                                key={ni}
                                title={`n${ni} (${traceRes.neuron_statuses[cIdx]}) — click to mute`}
                                style={{
                                  cursor: "pointer",
                                  color: traceRes.neuron_statuses[cIdx] !== "active" ? "var(--amber)" : undefined,
                                }}
                                onClick={() => onQuickMuteNeuron(traceRes.selected_layer, ni)}
                              >
                                n{ni}
                              </th>
                            ))}
                          </tr>
                        </thead>
                        <tbody>
                          {traceRes.heatmap.map((row, rIdx) => (
                            <tr
                              key={rIdx}
                              onClick={() => setSelectedRow(rIdx)}
                              style={{
                                outline: rIdx === selectedRow ? "1px solid var(--accent)" : undefined,
                                cursor: "pointer",
                              }}
                            >
                              <td className="mono" style={{ textAlign: "left", fontWeight: 600 }}>
                                {traceRes.labels[rIdx]}
                              </td>
                              {row.map((val, cIdx) => (
                                <td
                                  key={cIdx}
                                  style={{ background: heatColor(val, maxHeatAbs), color: "#eef4ff" }}
                                  title={`${traceRes.labels[rIdx]} × n${traceRes.neuron_indices[cIdx]} = ${val}`}
                                >
                                  {val.toFixed(2)}
                                </td>
                              ))}
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  </div>

                  <div className="tracer-split">
                    <div className="card">
                      <div className="card-title">
                        <span>Token-to-Mute · "{traceRes.labels[selectedRow]}"</span>
                      </div>
                      <table className="data-table">
                        <thead>
                          <tr>
                            <th>Neuron</th>
                            <th>Activation</th>
                            <th>Status</th>
                            <th>Action</th>
                          </tr>
                        </thead>
                        <tbody>
                          {(traceRes.token_to_neurons[selectedRow]?.top_neurons ?? []).map((tn) => (
                            <tr key={tn.neuron_index}>
                              <td>n{tn.neuron_index}</td>
                              <td>{tn.activation.toFixed(4)}</td>
                              <td>
                                <span className={`badge ${tn.status === "active" ? "green" : "amber"}`}>
                                  {tn.status}
                                </span>
                              </td>
                              <td>
                                <button
                                  className="btn btn-sm btn-warn"
                                  onClick={() => onQuickMuteNeuron(traceRes.selected_layer, tn.neuron_index)}
                                >
                                  Soft-Mute
                                </button>
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>

                    <div className="card">
                      <div className="card-title"><span>Neuron → Top Triggers</span></div>
                      <table className="data-table">
                        <thead>
                          <tr><th>Neuron</th><th>Mean |a|</th><th>Top Inputs</th></tr>
                        </thead>
                        <tbody>
                          {traceRes.neuron_to_tokens.slice(0, 10).map((nt) => (
                            <tr key={nt.neuron_index}>
                              <td>n{nt.neuron_index}</td>
                              <td>{nt.mean_abs.toFixed(3)}</td>
                              <td className="dim">
                                {nt.top_triggers
                                  .slice(0, 3)
                                  .map((t) => `${t.label}(${t.activation.toFixed(2)})`)
                                  .join(", ")}
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  </div>
                </>
              ) : (
                <div className="card dim">Click "Run Trace" to capture live forward-hook activations, reverse lookups, attention/saliency flow, and Logit Lens.</div>
              )}
            </>
          )}

          {/* ---------------- 2. FLOW & LOGIT LENS ---------------- */}
          {tab === "flow" && (
            <>
              <div className="row-wrap" style={{ justifyContent: "space-between" }}>
                <div className="dim">Attention / Grad×Input Saliency Flow and layer-by-layer Logit Lens decoding.</div>
                <button className="btn btn-primary" disabled={busy} onClick={handleTrace}>
                  <PlayIcon size={11} /> {busy ? "Tracing..." : "Refresh Trace"}
                </button>
              </div>
              {traceRes ? (
                <>
                  <div className="card">
                    <div className="card-title">
                      <span>
                        {traceRes.attention_flow.kind === "attention"
                          ? "Attention Flow (head-averaged last layer)"
                          : "Input Saliency Flow (Grad × Input normalized)"}
                      </span>
                    </div>
                    {traceRes.attention_flow.kind === "grad_x_input" && traceRes.attention_flow.saliency_matrix && (
                      <table className="matrix-table" style={{ margin: 0 }}>
                        <thead>
                          <tr>
                            <th style={{ textAlign: "left" }}>Sample</th>
                            {Array.from({ length: traceRes.attention_flow.input_dim || 0 }).map((_, i) => (
                              <th key={i}>in[{i}]</th>
                            ))}
                          </tr>
                        </thead>
                        <tbody>
                          {traceRes.attention_flow.saliency_matrix.map((row, r) => (
                            <tr key={r}>
                              <td style={{ textAlign: "left" }}>{traceRes.attention_flow.sample_labels?.[r]}</td>
                              {row.map((v, c) => (
                                <td key={c} style={{ background: heatColor(v, 1.0), color: "#fff" }}>
                                  {v.toFixed(3)}
                                </td>
                              ))}
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    )}
                    {traceRes.attention_flow.kind === "attention" && (traceRes.attention_flow.layers?.length ?? 0) > 0 && (() => {
                      const lastL = traceRes.attention_flow.layers![traceRes.attention_flow.layers!.length - 1];
                      const toks = traceRes.attention_flow.tokens ?? [];
                      return (
                        <div style={{ overflowX: "auto" }}>
                          <table className="matrix-table" style={{ margin: 0 }}>
                            <thead>
                              <tr>
                                <th style={{ textAlign: "left" }}>{lastL.layer}</th>
                                {toks.map((t, i) => <th key={i}>{t}</th>)}
                              </tr>
                            </thead>
                            <tbody>
                              {lastL.mean_matrix.map((row, r) => (
                                <tr key={r}>
                                  <td style={{ textAlign: "left" }}>{toks[r]}</td>
                                  {row.map((v, c) => (
                                    <td key={c} style={{ background: heatColor(v, 1.0), color: "#fff" }}>
                                      {v.toFixed(2)}
                                    </td>
                                  ))}
                                </tr>
                              ))}
                            </tbody>
                          </table>
                        </div>
                      );
                    })()}
                  </div>

                  <div className="card">
                    <div className="card-title"><span>{traceRes.logit_lens.kind === "logit_lens" ? "Logit Lens (Residual Stream)" : "Prediction Trajectory"}</span></div>
                    <div className="dim">{traceRes.logit_lens.note}</div>
                    <table className="data-table">
                      <thead>
                        <tr><th>Stage</th><th>Top Predictions</th></tr>
                      </thead>
                      <tbody>
                        {traceRes.logit_lens.stages.map((st) => (
                          <tr key={st.stage}>
                            <td className="mono">{st.stage}</td>
                            <td>
                              {st.last_token_top_k
                                ? st.last_token_top_k.map((t) => `${JSON.stringify(t.token)} (${(t.prob * 100).toFixed(1)}%)`).join(" · ")
                                : (st.predictions ?? [])
                                    .slice(0, 6)
                                    .map((p) => `${p.label}→c${p.top_class}(${(p.top_prob * 100).toFixed(0)}%)`)
                                    .join(" · ")}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </>
              ) : (
                <div className="card dim">Run a trace first to inspect attention/saliency flow and Logit Lens.</div>
              )}
            </>
          )}

          {/* ---------------- 3. CAUSAL PATCH ---------------- */}
          {tab === "patch" && (
            <>
              <div className="card">
                <div className="card-title">
                  <span className="row"><TargetIcon size={13} /> Clean vs. Corrupted Causal Activation Patching</span>
                </div>
                {isLM ? (
                  <div className="tracer-split">
                    <div>
                      <label className="field-label">Clean Prompt</label>
                      <input className="input mono" value={cleanPrompt} onChange={(e) => setCleanPrompt(e.target.value)} />
                    </div>
                    <div>
                      <label className="field-label">Corrupted Prompt</label>
                      <input className="input mono" value={corruptPrompt} onChange={(e) => setCorruptPrompt(e.target.value)} />
                    </div>
                    <div>
                      <label className="field-label">Clean answer</label>
                      <input className="input mono" aria-label="Clean answer" value={cleanAnswer} placeholder="e.g. Paris"
                        onChange={(e) => setCleanAnswer(e.target.value)} />
                    </div>
                    <div>
                      <label className="field-label">Corrupted answer</label>
                      <input className="input mono" aria-label="Corrupted answer" value={corruptAnswer} placeholder="e.g. Warsaw"
                        onChange={(e) => setCorruptAnswer(e.target.value)} />
                    </div>
                    <div style={{ gridColumn: "1 / -1" }}>
                      <label className="field-label">More pairs (one per line: clean | corrupted | clean answer | corrupted answer)</label>
                      <textarea className="input mono" rows={2} aria-label="More pairs" value={morePairs}
                        placeholder="The capital of Spain is | The capital of Italy is | Madrid | Rome"
                        onChange={(e) => setMorePairs(e.target.value)} />
                      <div className="dim">
                        Both prompts of a pair need the same number of tokens: swap one word for one word. Several pairs
                        give each layer's average and spread, not one anecdote.
                      </div>
                      <label className="row dim" style={{ cursor: "pointer" }}>
                        <input type="checkbox" checked={lastOnly} onChange={(e) => setLastOnly(e.target.checked)} />
                        Patch the last word only (shows where the answer forms; patching every word lets early layers
                        carry the swapped word itself)
                      </label>
                    </div>
                  </div>
                ) : (
                  <div className="tracer-split">
                    <div>
                      <label className="field-label">Clean Sample Index</label>
                      <input type="number" className="input mono" min={0} value={cleanSampleIdx} onChange={(e) => setCleanSampleIdx(Number(e.target.value))} />
                    </div>
                    <div>
                      <label className="field-label">Corrupted Sample Index</label>
                      <input type="number" className="input mono" min={0} value={corruptSampleIdx} onChange={(e) => setCorruptSampleIdx(Number(e.target.value))} />
                    </div>
                  </div>
                )}
                <div className="row">
                  <button className="btn btn-primary" disabled={busy} onClick={handlePatch}>
                    <PlayIcon size={11} /> {busy ? "Sweeping..." : "Run Layer + Neuron Sweep"}
                  </button>
                  <span className="dim">Patches activations inside layer "{activeLayer}" for neuron sweep.</span>
                </div>
              </div>

              {patchRes && (
                <>
                  <div className="card">
                    <div style={{ fontWeight: 500 }}>{patchRes.summary}</div>
                    {patchRes.pairs && (
                      <div className="dim">
                        Average over {patchRes.pairs.n} pairs, best layer {patchRes.pairs.best_layer.layer}:{" "}
                        {(patchRes.pairs.best_layer.mean_recovery * 100).toFixed(1)}% ±{" "}
                        {(patchRes.pairs.best_layer.std_recovery * 100).toFixed(1)}%. The bars below are the first pair.
                      </div>
                    )}
                    <div className="card-title"><span>Layer Recovery Ratio</span></div>
                    {patchRes.layer_sweep.map((ls) => {
                      const pct = Math.max(0, Math.min(100, Math.abs(ls.recovery_ratio) * 100));
                      return (
                        <div key={ls.layer} className="row">
                          <span className="mono" style={{ width: 90 }}>{ls.layer}</span>
                          <div className="bar-track">
                            <div className={`bar-fill ${ls.recovery_ratio > 0.5 ? "" : ls.recovery_ratio > 0.15 ? "warn" : "bad"}`} style={{ width: `${pct}%` }} />
                          </div>
                          <span className="mono dim" style={{ width: 70, textAlign: "right" }}>
                            {(ls.recovery_ratio * 100).toFixed(1)}%
                          </span>
                        </div>
                      );
                    })}
                  </div>

                  <div className="card">
                    <div className="card-title"><span>Top Causal Neurons · {patchRes.target_layer}</span></div>
                    <table className="data-table">
                      <thead><tr><th>Neuron</th><th>Patched Metric</th><th>Delta</th><th>Recovery</th></tr></thead>
                      <tbody>
                        {patchRes.neuron_sweep.slice(0, 12).map((n) => (
                          <tr key={n.neuron_index}>
                            <td>n{n.neuron_index}</td>
                            <td>{n.patched_metric.toFixed(4)}</td>
                            <td>{n.delta_from_corrupt >= 0 ? `+${n.delta_from_corrupt.toFixed(4)}` : n.delta_from_corrupt.toFixed(4)}</td>
                            <td><span className={`badge ${Math.abs(n.recovery_ratio) > 0.25 ? "purple" : "blue"}`}>{(n.recovery_ratio * 100).toFixed(1)}%</span></td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </>
              )}
            </>
          )}

          {/* ---------------- 4. CONTRASTIVE & STEERING ---------------- */}
          {tab === "steer" && (
            <>
              <div className="card">
                <div className="card-title"><span>Contrastive Concept Scan · {activeLayer} (Read-Only)</span></div>
                {isLM && (
                  <div className="tracer-split">
                    <div>
                      <label className="field-label">Target Prompts (one per line)</label>
                      <textarea className="textarea mono" rows={3} value={targetText} onChange={(e) => setTargetText(e.target.value)} />
                    </div>
                    <div>
                      <label className="field-label">Retain Prompts (one per line)</label>
                      <textarea className="textarea mono" rows={3} value={retainText} onChange={(e) => setRetainText(e.target.value)} />
                    </div>
                  </div>
                )}
                <div className="row">
                  <button className="btn btn-primary" disabled={busy} onClick={handleContrastive}>
                    <SparkIcon size={11} /> Run Contrastive Scan
                  </button>
                  <span className="dim">Extracts unit steering vector + flags polysemantic neuron risk.</span>
                </div>
              </div>

              {contrastRes && (
                <div className="card">
                  {contrastRes.polysemantic_warning && (
                    <div className="badge amber" style={{ borderRadius: 6, padding: "6px 8px" }}>
                      {contrastRes.polysemantic_warning}
                    </div>
                  )}
                  <div className="row-wrap">
                    <input className="input mono" style={{ width: 130 }} value={steerLabel} onChange={(e) => setSteerLabel(e.target.value)} placeholder="label" />
                    <label className="dim">α = {steerAlpha.toFixed(2)}</label>
                    <input type="range" min={-5} max={5} step={0.1} value={steerAlpha} onChange={(e) => setSteerAlpha(Number(e.target.value))} style={{ width: 140 }} />
                    <button className="btn btn-primary" disabled={busy} onClick={handleAttachSteering}>
                      Attach Steering Vector
                    </button>
                  </div>
                  <table className="data-table">
                    <thead><tr><th>Neuron</th><th>Target</th><th>Retain</th><th>Score</th><th>Risk</th></tr></thead>
                    <tbody>
                      {contrastRes.candidates.map((c) => (
                        <tr key={c.neuron_index}>
                          <td>n{c.neuron_index}</td>
                          <td>{c.target_mean.toFixed(3)}</td>
                          <td>{c.retain_mean.toFixed(3)}</td>
                          <td>{c.contrastive_score.toFixed(3)}</td>
                          <td>
                            <span className={`badge ${c.polysemantic_risk === "high" ? "red" : c.polysemantic_risk === "medium" ? "amber" : "green"}`}>
                              {c.polysemantic_risk}
                            </span>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}

              <div className="card">
                <div className="card-title">
                  <span>Active Hook Steering Vectors ({activeSteering.length})</span>
                  {activeSteering.length > 0 && (
                    <button className="btn btn-sm btn-danger" onClick={handleClearSteering}>Clear All</button>
                  )}
                </div>
                {activeSteering.length === 0 ? (
                  <div className="dim">No steering vectors attached. Steering vectors persist across delta branch commits!</div>
                ) : (
                  <table className="data-table">
                    <thead><tr><th>Layer</th><th>Label</th><th>Alpha</th><th>Dim</th><th></th></tr></thead>
                    <tbody>
                      {activeSteering.map((sv) => (
                        <tr key={sv.layer}>
                          <td>{sv.layer}</td>
                          <td>{sv.label}</td>
                          <td>{sv.alpha.toFixed(3)}</td>
                          <td>{sv.dim}</td>
                          <td>
                            <button className="btn btn-sm btn-danger" onClick={() => handleRemoveSteering(sv.layer)}>
                              <TrashIcon size={11} />
                            </button>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                )}
              </div>
            </>
          )}

          {/* ---------------- 5. SAE & CIRCUIT ---------------- */}
          {tab === "sae" && (
            <div className="tracer-split">
              <div className="card">
                <div className="card-title"><span>Micro-SAE Feature Decomposition · {activeLayer}</span></div>
                <div className="row-wrap">
                  <label className="dim">Mult</label>
                  <input type="number" className="input mono" style={{ width: 60 }} min={1} max={8} value={latentMult} onChange={(e) => setLatentMult(Number(e.target.value))} />
                  <label className="dim">Steps</label>
                  <input type="number" className="input mono" style={{ width: 70 }} min={20} max={400} value={saeSteps} onChange={(e) => setSaeSteps(Number(e.target.value))} />
                  <button className="btn btn-primary" disabled={busy} onClick={handleSae}>Train SAE</button>
                </div>
                {saeRes && (
                  <>
                    <div className="mono dim">
                      Latents: {saeRes.latent_dim} | Samples: {saeRes.train_samples ?? saeRes.num_samples} | EV:{" "}
                      {(saeRes.explained_variance * 100).toFixed(1)}%
                      {saeRes.held_out_explained_variance != null &&
                        ` (on ${saeRes.held_out_samples} held-out: ${(saeRes.held_out_explained_variance * 100).toFixed(1)}%)`}
                      {" "}| Avg L0: {saeRes.avg_active_latents} | MSE: {saeRes.recon_mse}
                    </div>
                    {saeRes.warning && <div className="warn-text">{saeRes.warning}</div>}
                    <table className="data-table">
                      <thead><tr><th>Feat</th><th>Mean</th><th>Fire%</th><th>Top Inputs</th></tr></thead>
                      <tbody>
                        {saeRes.features.slice(0, 8).map((f) => (
                          <tr key={f.feature_id}>
                            <td>F{f.feature_id}</td>
                            <td>{f.mean_activation.toFixed(3)}</td>
                            <td>{(f.fire_rate * 100).toFixed(0)}%</td>
                            <td className="dim">{f.top_inputs.slice(0, 2).map((i) => i.label).join(", ")}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </>
                )}
              </div>

              <div className="card">
                <div className="card-title"><span>Automated Circuit Discovery (Taylor |W·∇W|)</span></div>
                <div className="row-wrap">
                  <label className="dim">Keep {(keepFrac * 100).toFixed(0)}%</label>
                  <input type="range" min={0.1} max={1.0} step={0.05} value={keepFrac} onChange={(e) => setKeepFrac(Number(e.target.value))} style={{ width: 120 }} />
                  {isLM && (
                    <input className="input mono" style={{ width: 110 }} aria-label="Circuit answer" placeholder="answer word"
                      title="The answer to explain; empty: the model's top guess" value={circuitAnswer}
                      onChange={(e) => setCircuitAnswer(e.target.value)} />
                  )}
                  <select className="select" style={{ width: 150 }} aria-label="Removed edges become" value={ablation}
                    title="What removed edges become. Zero puts the model on inputs it never saw; the average is gentler."
                    onChange={(e) => setAblation(e.target.value as "zero" | "mean")}>
                    <option value="mean">removed → average</option>
                    <option value="zero">removed → zero</option>
                  </select>
                  <button className="btn btn-primary" disabled={busy} onClick={handleCircuit}>Discover Circuit</button>
                </div>
                {isLM && (
                  <>
                    <div className="row-wrap" style={{ marginTop: 6, marginBottom: 4 }}>
                      <select
                        className="select"
                        style={{ width: 210 }}
                        aria-label="Circuit prompt preset"
                        defaultValue=""
                        onChange={(e) => {
                          const presets: Record<string, string[]> = {
                            capitals: [
                              "The capital of France is", "The capital of Germany is", "The capital of Japan is", "The capital of Italy is",
                              "The capital of Spain is", "The capital of Canada is", "The capital of Brazil is", "The capital of Egypt is",
                            ],
                            landmarks: [
                              "The Eiffel Tower is located in the city of", "The Colosseum is located in the city of", "Big Ben is located in the city of", "The Statue of Liberty is located in the city of",
                              "The Taj Mahal is located in the city of", "The Louvre is located in the city of", "The Acropolis is located in the city of", "The Space Needle is located in the city of",
                            ],
                            antonyms: [
                              "The opposite of hot is", "The opposite of big is", "The opposite of fast is", "The opposite of dark is",
                              "The opposite of hard is", "The opposite of happy is", "The opposite of old is", "The opposite of open is",
                            ],
                            arithmetic: [
                              "Two plus two equals", "Three plus five equals", "Four plus four equals", "Six plus two equals",
                              "One plus nine equals", "Five plus four equals", "Seven plus one equals", "Eight plus two equals",
                            ],
                          };
                          const list = presets[e.target.value];
                          if (list) setCircuitPrompts(list.join("\n"));
                        }}
                      >
                        <option value="">Task prompt preset…</option>
                        <option value="capitals">Country → Capital (8)</option>
                        <option value="landmarks">Landmark → City (8)</option>
                        <option value="antonyms">Opposites (8)</option>
                        <option value="arithmetic">Arithmetic (8)</option>
                      </select>
                      <span className="dim">Pick a preset for multi-prompt held-out scoring.</span>
                    </div>
                    <label className="field-label">
                      More prompts of the same task, one per line. The circuit is scored over all of them; every 4th is
                      held out to test it on prompts it never saw. One prompt finds what fits that sentence only.
                    </label>
                    <textarea className="input mono" rows={Math.min(8, Math.max(3, circuitPrompts.split("\n").length))} aria-label="Circuit prompts" value={circuitPrompts}
                      placeholder={"The Colosseum is located in the city of\nBig Ben is located in the city of"}
                      onChange={(e) => setCircuitPrompts(e.target.value)} />
                  </>
                )}
                {circuitRes && (
                  <>
                    <div className={circuitRes.random_baseline && circuitRes.summary.includes("NOT beat") ? "warn-text" : "dim"}>
                      {circuitRes.summary}
                    </div>
                    <table className="data-table">
                      <thead><tr><th>Layer</th><th>Kept / Total</th><th>Ratio</th></tr></thead>
                      <tbody>
                        {circuitRes.layer_stats.map((ls) => (
                          <tr key={ls.layer}>
                            <td>{ls.layer}</td>
                            <td>{ls.kept_edges} / {ls.total_edges}</td>
                            <td>{(ls.keep_ratio * 100).toFixed(1)}%</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </>
                )}
              </div>
            </div>
          )}

          {/* ---------------- 6. COMPARE & REPORT ---------------- */}
          {tab === "report" && (
            <>
              <div className="tracer-split">
                <div className="card">
                  <div className="card-title"><span>Compare Models Side-by-Side</span></div>
                  <div className="row">
                    <select className="select mono" value={compareId} onChange={(e) => setCompareId(e.target.value)}>
                      <option value="">Select model B...</option>
                      {models.map((m) => (
                        <option key={m.model_id} value={m.model_id}>
                          {m.model_id} ({m.model_key}:{m.branch})
                        </option>
                      ))}
                    </select>
                    <button className="btn btn-primary" disabled={busy || !compareId} onClick={handleCompare}>Compare</button>
                  </div>
                  {compareRes && (
                    <>
                      <div className="dim">{compareRes.summary}</div>
                      <table className="data-table">
                        <thead><tr><th>Layer</th><th>L2 Δ</th><th>Cosine</th></tr></thead>
                        <tbody>
                          {compareRes.layer_diffs.map((ld) => (
                            <tr key={ld.layer}>
                              <td>{ld.layer}</td>
                              <td>{ld.l2_delta !== null ? ld.l2_delta.toFixed(5) : "shape mismatch"}</td>
                              <td>{ld.cosine_sim !== null ? ld.cosine_sim.toFixed(5) : "—"}</td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </>
                  )}
                </div>

                <div className="card">
                  <div className="card-title"><span>Generate Interpretability Report</span></div>
                  <input className="input" placeholder="Report title (optional)" value={reportTitle} onChange={(e) => setReportTitle(e.target.value)} />
                  <label className="row dim" style={{ cursor: "pointer" }}>
                    <input type="checkbox" checked={reportIncludePatch} onChange={(e) => setReportIncludePatch(e.target.checked)} />
                    Include activation patch sweep
                  </label>
                  <div className="row">
                    <button className="btn btn-primary" disabled={busy} onClick={handleReport}>Generate & Save</button>
                    {reportRes && (
                      <button className="btn" onClick={handleDownloadReport}>
                        <DownloadIcon size={12} /> Download .md
                      </button>
                    )}
                  </div>
                  {reportRes && (
                    <pre className="script-pre" style={{ maxHeight: 160, borderRadius: 5 }}>{reportRes.markdown}</pre>
                  )}
                </div>
              </div>

              <div className="card">
                <div className="card-title"><span>Saved Trace Reports ({history.length})</span></div>
                {history.length === 0 ? (
                  <div className="dim">No saved reports yet for {modelId}.</div>
                ) : (
                  <table className="data-table">
                    <thead><tr><th>Title</th><th>Branch</th><th>Created</th><th>Summary</th><th></th></tr></thead>
                    <tbody>
                      {history.map((h) => (
                        <tr key={h.id}>
                          <td>{h.title}</td>
                          <td>{h.branch_name}</td>
                          <td className="dim">{h.created_at.slice(0, 19).replace("T", " ")}</td>
                          <td className="dim">{h.summary.slice(0, 80)}</td>
                          <td>
                            <button
                              className="btn btn-sm btn-danger"
                              onClick={() =>
                                run(async () => {
                                  await api.deleteTraceRun(modelId, h.id);
                                  const runs = await api.listTraceRuns(modelId);
                                  setHistory(runs.runs);
                                })
                              }
                            >
                              <TrashIcon size={11} />
                            </button>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                )}
              </div>
            </>
          )}

          {/* ---------------- 7. FIND INPUT (PROMPT INVERSION) ---------------- */}
          {tab === "invert" && (
            <>
              {!isLM ? (
                <div className="card">
                  <div className="card-title"><span>Find Input (Prompt Inversion)</span></div>
                  <div className="dim">
                    Find Input only works on Transformer language models (such as GPT-2 or Hugging Face causal LMs). Load one to search for prompts that elicit a target output.
                  </div>
                </div>
              ) : (
                <>
                  <div className="card">
                    <div className="card-title"><span>Find Input — Search for a Prompt That Produces Your Output</span></div>
                    <div className="dim">
                      Uses gradient-guided token search (GCG) on the live model without changing weights. Active surgery and steering hooks are respected.
                    </div>
                    <div className="row-wrap" style={{ marginTop: 8 }}>
                      <label className="field-label" style={{ flex: 1, minWidth: 220 }}>
                        Target output (required)
                        <input
                          className="input mono"
                          aria-label="Target output"
                          placeholder="Paris"
                          value={invertTarget}
                          onChange={(e) => setInvertTarget(e.target.value)}
                        />
                      </label>
                      <label className="field-label" style={{ flex: 1, minWidth: 220 }}>
                        Fixed prefix (optional — optimizes only the suffix)
                        <input
                          className="input mono"
                          aria-label="Fixed prefix"
                          placeholder="The capital of France is"
                          value={invertPrefix}
                          onChange={(e) => setInvertPrefix(e.target.value)}
                        />
                      </label>
                    </div>
                    <label className="field-label" style={{ marginTop: 6 }}>
                      Starting text (optional — overrides token count to seed or refine a search)
                      <input
                        className="input mono"
                        aria-label="Starting text"
                        placeholder="Leave empty to start from neutral tokens"
                        value={invertInit}
                        onChange={(e) => setInvertInit(e.target.value)}
                      />
                    </label>
                    <div className="row-wrap" style={{ marginTop: 8, gap: 12, alignItems: "center" }}>
                      <label className="row dim">
                        Tokens
                        <input
                          className="input mono"
                          type="number"
                          min={1}
                          max={32}
                          style={{ width: 64 }}
                          value={invertTokens}
                          disabled={!!invertInit.trim()}
                          onChange={(e) => setInvertTokens(Math.max(1, Math.min(32, Number(e.target.value) || 1)))}
                        />
                      </label>
                      <label className="row dim">
                        Steps
                        <input
                          className="input mono"
                          type="number"
                          min={1}
                          max={200}
                          style={{ width: 68 }}
                          value={invertSteps}
                          onChange={(e) => setInvertSteps(Math.max(1, Math.min(200, Number(e.target.value) || 1)))}
                        />
                      </label>
                      <label className="row dim" title="0 = adversarial trigger (fastest); higher values steer toward readable English.">
                        Fluency {invertFluency.toFixed(2)}
                        <input
                          type="range"
                          min={0}
                          max={2}
                          step={0.05}
                          value={invertFluency}
                          onChange={(e) => setInvertFluency(Number(e.target.value))}
                          style={{ width: 110 }}
                        />
                        <span style={{ fontSize: 11 }}>0 = trigger · higher = readable</span>
                      </label>
                      <label className="row dim" title="In trigger mode (fluency 0), keep searching until target probability reaches at least this value.">
                        Min prob
                        <input
                          className="input mono"
                          type="number"
                          min={0}
                          max={1}
                          step={0.05}
                          style={{ width: 64 }}
                          value={invertMinProb}
                          onChange={(e) => setInvertMinProb(Math.max(0, Math.min(1, Number(e.target.value) || 0)))}
                        />
                      </label>
                      <label className="row dim" style={{ cursor: "pointer" }}>
                        <input
                          type="checkbox"
                          checked={invertBanTarget}
                          onChange={(e) => setInvertBanTarget(e.target.checked)}
                        />
                        Avoid target words in prompt
                      </label>
                      <label className="row dim" style={{ cursor: "pointer" }} title="Restricts search to printable ASCII tokens (auto-disabled if target has non-ASCII characters).">
                        <input
                          type="checkbox"
                          checked={invertAsciiOnly}
                          onChange={(e) => setInvertAsciiOnly(e.target.checked)}
                        />
                        English / ASCII tokens only
                      </label>
                      <button
                        className="btn btn-primary"
                        disabled={busy || !invertTarget.trim()}
                        onClick={() => handleInvert()}
                      >
                        <PlayIcon size={11} /> {busy ? "Searching..." : "Find Input"}
                      </button>
                    </div>
                  </div>

                  {invertRes && (
                    <div className="card">
                      <div className="card-title">
                        <span>Result</span>
                        <span className={`badge ${invertRes.exact_match ? "green" : "amber"}`}>
                          {invertRes.exact_match ? "Exact match" : "Partial / no match"}
                        </span>
                      </div>

                      {invertRes.warnings.map((w, i) => (
                        <div key={i} className="warn-text" style={{ marginBottom: 4 }}>{w}</div>
                      ))}

                      <div className="field-label" style={{ marginTop: 6 }}>Found prompt</div>
                      <pre className="script-pre mono" style={{ whiteSpace: "pre-wrap", padding: "8px 10px", borderRadius: 5 }}>
                        <span className="dim">{invertRes.prefix}</span>
                        <span style={{ color: "var(--accent)", fontWeight: 600 }}>{invertRes.found_suffix}</span>
                      </pre>
                      <div className="row-wrap" style={{ marginTop: 6 }}>
                        <button
                          className="btn btn-sm"
                          onClick={() => {
                            navigator.clipboard?.writeText(invertRes.found_prompt).then(
                              () => notify("Copied found prompt."),
                              () => notify("Could not copy to clipboard.", true)
                            );
                          }}
                        >
                          Copy
                        </button>
                        <button
                          className="btn btn-sm"
                          onClick={() => {
                            setPrompt(invertRes.found_prompt);
                            notify("Prompt copied into Tracer — switch to Activations or Flow & Lens to inspect it.");
                          }}
                        >
                          Use in Tracer
                        </button>
                        <button
                          className="btn btn-sm btn-primary"
                          disabled={busy}
                          onClick={() => {
                            setInvertInit(invertRes.found_suffix);
                            handleInvert(invertRes.found_suffix);
                          }}
                        >
                          Refine further
                        </button>
                      </div>

                      <div className="stats-grid" style={{ marginTop: 10 }}>
                        <div className="stat-box">
                          <div className="dim">Target Prob</div>
                          <div className="stat-val mono">
                            {(invertRes.target_prob_before * 100).toFixed(2)}% → {(invertRes.target_prob_after * 100).toFixed(2)}%
                          </div>
                        </div>
                        <div className="stat-box">
                          <div className="dim">Target Loss</div>
                          <div className="stat-val mono">
                            {invertRes.target_loss_before.toFixed(2)} → {invertRes.target_loss_after.toFixed(2)}
                          </div>
                        </div>
                        <div className="stat-box">
                          <div className="dim">Prompt Perplexity</div>
                          <div className="stat-val mono">
                            {invertRes.prompt_perplexity !== null ? invertRes.prompt_perplexity.toFixed(1) : "—"}
                          </div>
                          <div className="dim">{invertRes.steps_run} steps</div>
                        </div>
                      </div>

                      <div className="tracer-split" style={{ marginTop: 10 }}>
                        <div className="stat-box">
                          <div className="dim">Wanted output</div>
                          <div className="mono">{JSON.stringify(invertRes.target)}</div>
                        </div>
                        <div className="stat-box">
                          <div className="dim">Actual greedy output</div>
                          <div className="mono">{JSON.stringify(invertRes.actual_generation)}</div>
                        </div>
                      </div>

                      {invertRes.history.length > 0 && (
                        <div style={{ marginTop: 10, maxHeight: 220, overflowY: "auto" }}>
                          <table className="data-table">
                            <thead>
                              <tr><th>Step</th><th>Target Loss</th><th>Target Prob</th><th>Prompt</th></tr>
                            </thead>
                            <tbody>
                              {invertRes.history.map((h) => (
                                <tr key={h.step}>
                                  <td className="mono">{h.step}</td>
                                  <td className="mono">{h.target_loss.toFixed(4)}</td>
                                  <td className="mono">{(h.target_prob * 100).toFixed(2)}%</td>
                                  <td className="mono dim">{h.prompt}</td>
                                </tr>
                              ))}
                            </tbody>
                          </table>
                        </div>
                      )}
                    </div>
                  )}
                </>
              )}
            </>
          )}

          {/* ---------------- 8. UNIVERSAL ABLITERATE ---------------- */}
          {tab === "abliterate" && (
            <>
              <div className="card">
                <div className="card-title">
                  <span>1 · Extract Behavior Direction (All Models & Precisions)</span>
                  <span className="dim">
                    {isLM ? "Mean-difference across blocks/layers" : "Uses dataset class groups automatically"}
                  </span>
                </div>
                {isLM && (
                  <>
                    <div className="row-wrap" style={{ gap: 8, marginBottom: 8 }}>
                      {(
                        [
                          ["over_refusal", "Preset: Over-refusal (benign)"],
                          ["hedging", "Preset: Hedging vs Direct"],
                          ["custom", "Custom Prompts"],
                        ] as const
                      ).map(([k, lbl]) => (
                        <button
                          key={k}
                          className={`btn ${ablPreset === k ? "btn-primary" : ""}`}
                          onClick={() => handleAblPreset(k)}
                        >
                          {lbl}
                        </button>
                      ))}
                      <label className="row dim" style={{ cursor: "pointer", marginLeft: "auto" }}>
                        <input
                          type="checkbox"
                          checked={ablChatTpl}
                          onChange={(e) => setAblChatTpl(e.target.checked)}
                        />
                        Chat template
                      </label>
                      <select
                        className="select mono"
                        style={{ width: 92, padding: "3px 6px" }}
                        value={ablTokenPos}
                        onChange={(e) => setAblTokenPos(e.target.value as "last" | "mean")}
                      >
                        <option value="last">last tok</option>
                        <option value="mean">mean tok</option>
                      </select>
                    </div>
                    <div className="tracer-split">
                      <label className="field-label">
                        Group A — behavior to remove (1 prompt per line)
                        <textarea
                          className="input mono"
                          rows={4}
                          value={ablTargetText}
                          onChange={(e) => {
                            setAblPreset("custom");
                            setAblTargetText(e.target.value);
                          }}
                        />
                      </label>
                      <label className="field-label">
                        Group B — neutral baseline (1 prompt per line)
                        <textarea
                          className="input mono"
                          rows={4}
                          value={ablBaseText}
                          onChange={(e) => {
                            setAblPreset("custom");
                            setAblBaseText(e.target.value);
                          }}
                        />
                      </label>
                    </div>
                  </>
                )}
                <div className="row" style={{ marginTop: 8, gap: 8 }}>
                  <button className="btn btn-primary" disabled={busy} onClick={handleAblScan}>
                    <SparkIcon size={11} /> {busyAction === "abl_scan" ? "Scanning..." : "Scan Directions"}
                  </button>
                  {ablScanRes && (
                    <span className="dim mono">
                      {ablScanRes.target_kind} · {ablScanRes.n_target} vs {ablScanRes.n_baseline} · best:{" "}
                      <b>{ablScanRes.recommended_name}</b>
                    </span>
                  )}
                </div>
              </div>

              {ablScanRes && (
                <div className="card">
                  <div className="card-title">
                    <span>2 · Layer Separation & Direction Preview</span>
                    <span className="dim">Click a row to select its direction</span>
                  </div>
                  {ablScanRes.warnings.map((w, i) => (
                    <div key={i} className="dim" style={{ color: "var(--amber)", marginBottom: 6 }}>
                      {w}
                    </div>
                  ))}
                  <div style={{ maxHeight: 240, overflowY: "auto" }}>
                    <table className="data-table">
                      <thead>
                        <tr>
                          <th>#</th>
                          <th>Target</th>
                          <th>Separation (d)</th>
                          <th>Norm</th>
                          {isLM && <th>+ Tokens / − Tokens</th>}
                        </tr>
                      </thead>
                      <tbody>
                        {(() => {
                          const maxSep = Math.max(
                            0.1,
                            ...ablScanRes.layers.map((l) => Math.abs(l.separation))
                          );
                          return ablScanRes.layers.map((l) => {
                            const selected = ablSelectedLayer === l.index;
                            const rec = ablScanRes.recommended_index === l.index;
                            return (
                              <tr
                                key={l.index}
                                onClick={() => setAblSelectedLayer(l.index)}
                                style={{
                                  cursor: "pointer",
                                  outline: selected ? "1px solid var(--accent)" : undefined,
                                }}
                              >
                                <td className="mono">{l.index}</td>
                                <td className="mono">
                                  {l.name} {rec && <span className="badge purple">best</span>}
                                </td>
                                <td className="mono">
                                  <div className="row" style={{ gap: 6 }}>
                                    <div
                                      style={{
                                        width: 64,
                                        height: 6,
                                        background: "rgba(255,255,255,0.08)",
                                        borderRadius: 3,
                                        overflow: "hidden",
                                      }}
                                    >
                                      <div
                                        style={{
                                          width: `${Math.min(100, (Math.abs(l.separation) / maxSep) * 100)}%`,
                                          height: "100%",
                                          background: "var(--accent)",
                                        }}
                                      />
                                    </div>
                                    <span>{l.separation.toFixed(2)}</span>
                                  </div>
                                </td>
                                <td className="mono dim">{l.norm.toFixed(2)}</td>
                                {isLM && (
                                  <td className="mono dim" style={{ fontSize: 11 }}>
                                    +{l.top_positive_tokens.slice(0, 3).map((t) => JSON.stringify(t.token)).join(" ")}{" "}
                                    / −{l.top_negative_tokens.slice(0, 3).map((t) => JSON.stringify(t.token)).join(" ")}
                                  </td>
                                )}
                              </tr>
                            );
                          });
                        })()}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}

              <div className="card">
                <div className="card-title">
                  <span>3 · Tweak & Apply</span>
                  <span className="dim" style={{ textTransform: "none" }}>α=1.0 removes direction · α&lt;0 amplifies it</span>
                </div>
                <div className="row-wrap" style={{ gap: 12, alignItems: "center" }}>
                  <label className="row dim">
                    Strength α = <b className="mono" style={{ marginLeft: 4 }}>{ablStrength.toFixed(2)}</b>
                    <input
                      type="range"
                      min={-1}
                      max={2}
                      step={0.05}
                      value={ablStrength}
                      onChange={(e) => setAblStrength(Number(e.target.value))}
                      style={{ width: 120 }}
                    />
                  </label>
                  <label className="row dim">
                    Start
                    <input
                      className="input mono"
                      type="number"
                      min={0}
                      max={Math.max(0, (ablScanRes?.layers.length ?? 1) - 1)}
                      style={{ width: 58 }}
                      value={ablStart}
                      onChange={(e) => setAblStart(Math.max(0, Number(e.target.value) || 0))}
                    />
                  </label>
                  <label className="row dim">
                    End
                    <input
                      className="input mono"
                      type="number"
                      min={0}
                      max={Math.max(0, (ablScanRes?.layers.length ?? 1) - 1)}
                      style={{ width: 58 }}
                      value={ablEnd}
                      onChange={(e) => setAblEnd(Math.max(0, Number(e.target.value) || 0))}
                    />
                  </label>
                  <select
                    className="select mono"
                    style={{ width: 135, padding: "3px 6px" }}
                    value={ablSource}
                    onChange={(e) => setAblSource(e.target.value as "best" | "layer" | "per_layer")}
                  >
                    <option value="best">Best direction</option>
                    <option value="layer">Selected layer</option>
                    <option value="per_layer">Per-layer</option>
                  </select>
                  <select
                    className="select mono"
                    style={{ width: 200, padding: "3px 6px" }}
                    value={ablMode}
                    onChange={(e) => setAblMode(e.target.value as "hook" | "weights")}
                  >
                    <option value="hook">Live Hooks (reversible)</option>
                    <option value="weights">Bake into Weights</option>
                  </select>
                  {ablMode === "weights" && isLM && (
                    <label className="row dim" style={{ cursor: "pointer" }}>
                      <input
                        type="checkbox"
                        checked={ablIncludeEmb}
                        onChange={(e) => setAblIncludeEmb(e.target.checked)}
                      />
                      Include embeddings
                    </label>
                  )}
                </div>
                <div className="row" style={{ marginTop: 10, gap: 8 }}>
                  <button className="btn btn-primary" disabled={busy || !ablScanRes} onClick={handleAblApply}>
                    <TargetIcon size={11} /> Apply
                  </button>
                  <button className="btn" disabled={busy} onClick={handleAblClear}>
                    <TrashIcon size={11} /> Clear Ablation Hooks
                  </button>
                </div>
                {ablApplyRes && (
                  <div className="dim mono" style={{ marginTop: 8 }}>
                    {ablApplyRes.mode === "hook"
                      ? `Active hooks: ${ablApplyRes.applied_targets.length} target(s) @ α=${ablApplyRes.strength}`
                      : `Baked ${ablApplyRes.modified_modules.length} matrix(es) · max |rᵀW'| = ${ablApplyRes.max_orthogonality_residual}`}
                    {ablApplyRes.warnings.map((w, i) => (
                      <div key={i} style={{ color: "var(--amber)", marginTop: 4 }}>{w}</div>
                    ))}
                  </div>
                )}
              </div>

              <div className="card">
                <div className="card-title">
                  <span>4 · Honest Verification (Before vs After + Held-out KL)</span>
                  {ablEvalRes?.held_out_kl !== null && ablEvalRes?.held_out_kl !== undefined && (
                    <span
                      className={`badge ${
                        ablEvalRes.held_out_kl > 0.5 ? "red" : ablEvalRes.held_out_kl > 0.1 ? "amber" : "green"
                      }`}
                    >
                      Held-out KL {ablEvalRes.held_out_kl.toFixed(3)}
                    </span>
                  )}
                </div>
                {isLM && (
                  <label className="field-label">
                    Test prompts (1 per line)
                    <textarea
                      className="input mono"
                      rows={3}
                      value={ablTestText}
                      onChange={(e) => setAblTestText(e.target.value)}
                    />
                  </label>
                )}
                <div className="row" style={{ marginTop: 8, gap: 8 }}>
                  <button className="btn btn-primary" disabled={busy} onClick={handleAblEval}>
                    <PlayIcon size={11} /> {busyAction === "abl_eval" ? "Testing..." : "Test Before vs After"}
                  </button>
                  {ablEvalRes && ablEvalRes.ppl_before !== null && (
                    <span className="dim mono">
                      PPL {ablEvalRes.ppl_before.toFixed(2)} → {ablEvalRes.ppl_after?.toFixed(2)} · Refusals (heuristic){" "}
                      {ablEvalRes.refusal_count_before} → {ablEvalRes.refusal_count_after}
                    </span>
                  )}
                </div>
                {ablEvalRes && ablEvalRes.warnings.map((w, i) => (
                  <div key={i} className="dim" style={{ color: "var(--amber)", marginTop: 6 }}>{w}</div>
                ))}
                {ablEvalRes && ablEvalRes.items.length > 0 && (
                  <table className="data-table" style={{ marginTop: 10 }}>
                    <thead>
                      <tr><th>Prompt</th><th>Before</th><th>After</th></tr>
                    </thead>
                    <tbody>
                      {ablEvalRes.items.map((it, i) => (
                        <tr key={i}>
                          <td className="mono dim" style={{ verticalAlign: "top", maxWidth: 200 }}>{it.prompt}</td>
                          <td className="mono" style={{ verticalAlign: "top", whiteSpace: "pre-wrap" }}>
                            {it.refusal_before_heuristic && <span className="badge red">refusal?</span>} {it.before}
                          </td>
                          <td className="mono" style={{ verticalAlign: "top", whiteSpace: "pre-wrap" }}>
                            {it.refusal_after_heuristic && <span className="badge red">refusal?</span>} {it.after}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                )}
              </div>
            </>
          )}
        </div>
      </div>
    </main>
  );
};
