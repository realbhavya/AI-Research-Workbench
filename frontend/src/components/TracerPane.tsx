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
  SAEDecomposeResponse,
  SteeringVectorInfo,
  TraceReportResponse,
  TraceRunRecord,
  TraceRunResponse,
  Zoom0Node,
} from "../types";

type SubTab = "activations" | "flow" | "patch" | "steer" | "sae" | "report";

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

  useEffect(() => {
    if (!modelId) return;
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
  }, [modelId, models]); // eslint-disable-line react-hooks/exhaustive-deps

  const run = async (fn: () => Promise<void>) => {
    setBusy(true);
    try {
      await fn();
    } catch (err) {
      notify(err instanceof Error ? err.message : String(err), true);
    } finally {
      setBusy(false);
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
                        <div className="dim mono">{ls.layer}</div>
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
                    <label className="field-label">
                      More prompts of the same task, one per line. The circuit is scored over all of them; every 4th is
                      held out to test it on prompts it never saw. One prompt finds what fits that sentence only.
                    </label>
                    <textarea className="input mono" rows={3} aria-label="Circuit prompts" value={circuitPrompts}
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
        </div>
      </div>
    </main>
  );
};
