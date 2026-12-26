import React, { useEffect, useState } from "react";
import { ActivityIcon, GitMergeIcon, PlayIcon, SparkIcon } from "../icons";

interface StrategyCard {
  id: string;
  title: string;
  rank: number;
  kind: string;
  feasible: boolean;
  estimated_vram_mb: number;
  rationale: string;
  recommended_params: Record<string, unknown>;
}

interface IoShapeInfo {
  in_dim: number | null;
  out_dim: number | null;
  vram_mb: number;
}

interface RecommendResponse {
  pair: string[];
  merge_compatible: boolean;
  io_shapes: Record<string, IoShapeInfo>;
  peak_vram_mb_parallel: number;
  peak_vram_mb_offloaded: number;
  strategies: StrategyCard[];
}

interface MergeResponse {
  graph_id: string;
  output_model_id: string;
  param_count: number;
  report: {
    method: string;
    num_models: number;
    weights: number[];
    param_count: number;
    total_l2_delta_from_ref: number;
    config: Record<string, number>;
  };
}

interface BenchmarkResponse {
  in_dim: number;
  out_dim: number;
  hidden_dim: number | null;
  param_count: number;
  steps: number;
  initial_loss: number;
  final_loss: number;
  loss_curve: number[];
  train_ms: number;
  infer_ms: number;
}

interface BridgePaneProps {
  loadedModels: string[];
  graphIds?: string[];
  apiBase?: string;
  onMerged?: () => void;
}

const LossSparkline: React.FC<{ values: number[] }> = ({ values }) => {
  if (!values || values.length === 0) return null;
  const w = 260;
  const h = 58;
  const pad = 5;
  const min = Math.min(...values);
  const max = Math.max(...values);
  const span = max - min || 1;
  const points = values
    .map((v, idx) => {
      const x = pad + (values.length === 1 ? (w - pad * 2) / 2 : (idx / (values.length - 1)) * (w - pad * 2));
      const y = h - pad - ((v - min) / span) * (h - pad * 2);
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(" ");

  return (
    <div className="sparkline-box">
      <svg width="100%" height={h} viewBox={`0 0 ${w} ${h}`} preserveAspectRatio="none">
        <polyline
          fill="none"
          stroke="var(--accent)"
          strokeWidth="2"
          strokeLinecap="round"
          strokeLinejoin="round"
          points={points}
        />
      </svg>
      <div className="row" style={{ justifyContent: "space-between", fontSize: 10 }}>
        <span className="dim mono">step 1: {values[0].toFixed(4)}</span>
        <span className="dim mono">step {values.length}: {values[values.length - 1].toFixed(4)}</span>
      </div>
    </div>
  );
};

export const BridgePane: React.FC<BridgePaneProps> = ({
  loadedModels,
  graphIds = [],
  apiBase = "/api",
  onMerged,
}) => {
  const [modelA, setModelA] = useState(loadedModels[0] ?? "");
  const [modelB, setModelB] = useState(loadedModels[1] ?? loadedModels[0] ?? "");
  const [extraModels, setExtraModels] = useState("");
  const [graphId, setGraphId] = useState(graphIds[0] ?? "default");
  const [outputModelId, setOutputModelId] = useState("");
  const [mergeMethod, setMergeMethod] = useState("ties");

  // Full MergeModelsRequest hyperparameters
  const [showMergeParams, setShowMergeParams] = useState(true);
  const [weightsCsv, setWeightsCsv] = useState("");
  const [baseModelId, setBaseModelId] = useState("");
  const [slerpT, setSlerpT] = useState(0.5);
  const [scaling, setScaling] = useState(1.0);
  const [density, setDensity] = useState(0.2);
  const [dropRate, setDropRate] = useState(0.5);
  const [mergeSeed, setMergeSeed] = useState(42);

  // Results
  const [recData, setRecData] = useState<RecommendResponse | null>(null);
  const [mergeResult, setMergeResult] = useState<MergeResponse | null>(null);
  const [benchResult, setBenchResult] = useState<BenchmarkResponse | null>(null);

  // BridgeBenchmarkRequest params
  const [benchInDim, setBenchInDim] = useState(8);
  const [benchOutDim, setBenchOutDim] = useState(8);
  const [benchHiddenDim, setBenchHiddenDim] = useState("");
  const [benchSteps, setBenchSteps] = useState(20);
  const [benchBatchSize, setBenchBatchSize] = useState(8);
  const [benchLr, setBenchLr] = useState(0.01);
  const [benchSeed, setBenchSeed] = useState(42);

  const [status, setStatus] = useState("");
  const [isErr, setIsErr] = useState(false);
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    if (!modelA && loadedModels[0]) setModelA(loadedModels[0]);
    if (!modelB && (loadedModels[1] || loadedModels[0])) {
      setModelB(loadedModels[1] ?? loadedModels[0]);
    }
  }, [loadedModels, modelA, modelB]);

  useEffect(() => {
    if (graphId === "default" && graphIds.length > 0 && graphIds[0]) {
      setGraphId(graphIds[0]);
    }
  }, [graphIds, graphId]);

  const runRecommend = async () => {
    if (!modelA || !modelB) return;
    setBusy(true);
    setIsErr(false);
    setStatus("Scanning compatibility...");
    try {
      const res = await fetch(`${apiBase}/bridge/recommend`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ model_a_id: modelA, model_b_id: modelB }),
      });
      const data = await res.json();
      if (!res.ok) {
        setIsErr(true);
        setStatus(data.detail ?? "Compatibility scan failed.");
        return;
      }
      setRecData(data);
      setStatus(
        data.merge_compatible
          ? "Models are merge-compatible. Select a Strategy Card or run an N-way merge."
          : "Cross-shape pair detected: use the Latent Projection Adapter benchmark below."
      );
    } catch (err) {
      setIsErr(true);
      setStatus(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  };

  const applyStrategy = (s: StrategyCard) => {
    const p = s.recommended_params || {};
    if (s.kind === "merge") {
      if (typeof p.method === "string") setMergeMethod(p.method);
      if (typeof p.density === "number") setDensity(p.density);
      if (typeof p.scaling === "number") setScaling(p.scaling);
      if (typeof p.t === "number") setSlerpT(p.t);
      if (typeof p.drop_rate === "number") setDropRate(p.drop_rate);
      setShowMergeParams(true);
      setIsErr(false);
      setStatus(`Applied '${s.title}' merge parameters.`);
    } else if (s.kind === "adapter") {
      if (typeof p.in_dim === "number") setBenchInDim(p.in_dim);
      if (typeof p.out_dim === "number") setBenchOutDim(p.out_dim);
      if (typeof p.hidden_dim === "number") setBenchHiddenDim(String(p.hidden_dim));
      setIsErr(false);
      setStatus(`Loaded adapter dimensions (${String(p.in_dim ?? "?")} → ${String(p.out_dim ?? "?")}) into Micro-Benchmark.`);
    } else {
      setIsErr(false);
      setStatus(`Strategy '${s.title}' recommends sequential LRU offloading (max_gpu_models=1).`);
    }
  };

  const runMerge = async () => {
    if (!modelA || !modelB) return;
    const extras = extraModels
      .split(",")
      .map((s) => s.trim())
      .filter(Boolean);
    const modelIds = [modelA, modelB, ...extras];
    const parsedWeights = weightsCsv.trim()
      ? weightsCsv
          .split(",")
          .map((s) => Number(s.trim()))
          .filter((n) => Number.isFinite(n))
      : undefined;

    if (weightsCsv.trim() && (!parsedWeights || parsedWeights.length !== modelIds.length)) {
      setIsErr(true);
      setStatus(`Weights count must match model count (${modelIds.length}).`);
      return;
    }

    const outId = outputModelId.trim() || `${modelA}_${modelB}_${mergeMethod}`;
    const targetGraph = graphId.trim() || "default";

    setBusy(true);
    setIsErr(false);
    setStatus(`Merging ${modelIds.length} model(s) via ${mergeMethod} on graph '${targetGraph}'...`);
    try {
      const payload: Record<string, unknown> = {
        model_ids: modelIds,
        output_model_id: outId,
        method: mergeMethod,
        t: Number(slerpT),
        scaling: Number(scaling),
        density: Number(density),
        drop_rate: Number(dropRate),
        seed: Number(mergeSeed),
      };
      if (parsedWeights && parsedWeights.length === modelIds.length) {
        payload.weights = parsedWeights;
      }
      if (baseModelId.trim()) {
        payload.base_model_id = baseModelId.trim();
      }

      const res = await fetch(`${apiBase}/graphs/${encodeURIComponent(targetGraph)}/merge`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await res.json();
      if (!res.ok) {
        setIsErr(true);
        setStatus(data.detail ?? "Merge failed.");
        return;
      }
      setMergeResult(data);
      onMerged?.();
      setStatus(
        `Merged '${data.output_model_id ?? outId}' (${data.param_count?.toLocaleString?.() ?? data.param_count} params · L2 delta ${data.report?.total_l2_delta_from_ref ?? "—"}).` +
          (data.report?.warning ? ` Warning: ${data.report.warning}` : "")
      );
      if (data.report?.warning) setIsErr(true);
    } catch (err) {
      setIsErr(true);
      setStatus(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  };

  const runBenchmark = async () => {
    setBusy(true);
    setIsErr(false);
    setStatus(`Benchmarking LatentProjectionAdapter (${benchInDim} → ${benchOutDim}, ${benchSteps} steps)...`);
    try {
      const payload: Record<string, unknown> = {
        in_dim: Math.max(1, Number(benchInDim)),
        out_dim: Math.max(1, Number(benchOutDim)),
        steps: Math.max(1, Math.min(500, Number(benchSteps))),
        batch_size: Math.max(1, Math.min(256, Number(benchBatchSize))),
        lr: Number(benchLr),
        seed: Number(benchSeed),
      };
      if (benchHiddenDim.trim()) {
        const hd = Number(benchHiddenDim.trim());
        if (Number.isFinite(hd) && hd >= 1) payload.hidden_dim = Math.floor(hd);
      }

      const res = await fetch(`${apiBase}/bridge/benchmark`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await res.json();
      if (!res.ok) {
        setIsErr(true);
        setStatus(data.detail ?? "Adapter benchmark failed.");
        return;
      }
      setBenchResult(data);
      setStatus(
        `Adapter benchmark OK: loss ${data.initial_loss.toFixed(4)} → ${data.final_loss.toFixed(4)} (${data.train_ms} ms train, ${data.infer_ms} ms infer).`
      );
    } catch (err) {
      setIsErr(true);
      setStatus(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  };

  const strategies = recData?.strategies ?? [];
  const maxVram = Math.max(1, ...strategies.map((s) => Number(s.estimated_vram_mb) || 0));

  return (
    <div className="center-stage canvas-transparent">
      <div className="zoom-bar">
        <div className="row">
          <GitMergeIcon size={14} />
          <strong>Bridge, Merge &amp; Adapter Studio</strong>
          <span className="badge purple">Phase 4</span>
          {recData && (
            <span className={`badge ${recData.merge_compatible ? "green" : "amber"}`}>
              {recData.merge_compatible ? "Merge Compatible" : "Adapter Bridge"}
            </span>
          )}
        </div>
        <span className="dim mono">
          {loadedModels.length} model(s) · {graphIds.length} graph(s)
        </span>
      </div>

      <div className="code-studio">
        {/* Pair & Merge Node Card */}
        <div className="card">
          <div className="card-title">
            <span>Pair Selection &amp; N-Way Weight Merge</span>
            <div className="row" style={{ textTransform: "none", fontWeight: 400 }}>
              <button
                className="btn btn-sm"
                onClick={() => setShowMergeParams((v) => !v)}
              >
                {showMergeParams ? "Hide Hyperparameters" : "Show Hyperparameters"}
              </button>
            </div>
          </div>

          <div className="row-wrap">
            <div style={{ flex: "1 1 135px", minWidth: 120 }}>
              <label className="field-label">Model A</label>
              <input
                list="wb-bridge-models"
                className="input mono"
                value={modelA}
                onChange={(e) => setModelA(e.target.value)}
                placeholder="Model A ID"
              />
            </div>

            <div style={{ flex: "1 1 135px", minWidth: 120 }}>
              <label className="field-label">Model B</label>
              <input
                list="wb-bridge-models"
                className="input mono"
                value={modelB}
                onChange={(e) => setModelB(e.target.value)}
                placeholder="Model B ID"
              />
            </div>

            <div style={{ flex: "0 1 165px", minWidth: 135 }}>
              <label className="field-label">Merge Method</label>
              <select
                className="select"
                value={mergeMethod}
                onChange={(e) => setMergeMethod(e.target.value)}
              >
                <option value="linear">Linear Average</option>
                <option value="soup">Model Soup</option>
                <option value="slerp">SLERP (2 models)</option>
                <option value="task_arithmetic">Task Arithmetic</option>
                <option value="ties">TIES-Merging</option>
                <option value="dare">DARE</option>
              </select>
            </div>

            <div className="row" style={{ alignSelf: "flex-end", gap: 6 }}>
              <button
                className="btn"
                disabled={busy || !modelA || !modelB}
                onClick={runRecommend}
              >
                <SparkIcon size={13} />
                Scan Strategies
              </button>
              <button
                className="btn btn-primary"
                disabled={busy || !modelA || !modelB}
                onClick={runMerge}
              >
                <GitMergeIcon size={13} />
                Merge Models
              </button>
            </div>
          </div>

          {showMergeParams && (
            <div className="param-grid" style={{ paddingTop: 4, borderTop: "1px solid var(--border-subtle)" }}>
              <div>
                <label className="field-label">Graph ID</label>
                <input
                  list="wb-bridge-graphs"
                  className="input mono"
                  value={graphId}
                  onChange={(e) => setGraphId(e.target.value)}
                  placeholder="default"
                />
              </div>
              <div>
                <label className="field-label">Output Model ID</label>
                <input
                  className="input mono"
                  value={outputModelId}
                  onChange={(e) => setOutputModelId(e.target.value)}
                  placeholder={`${modelA || "a"}_${modelB || "b"}_${mergeMethod}`}
                />
              </div>
              <div>
                <label className="field-label">Extra Models (csv)</label>
                <input
                  className="input mono"
                  value={extraModels}
                  onChange={(e) => setExtraModels(e.target.value)}
                  placeholder="xor_c, ..."
                />
              </div>
              <div>
                <label className="field-label">Base Model (opt)</label>
                <input
                  list="wb-bridge-models"
                  className="input mono"
                  value={baseModelId}
                  onChange={(e) => setBaseModelId(e.target.value)}
                  placeholder="defaults to A"
                />
              </div>
              <div>
                <label className="field-label">Weights (csv)</label>
                <input
                  className="input mono"
                  value={weightsCsv}
                  onChange={(e) => setWeightsCsv(e.target.value)}
                  placeholder="0.5, 0.5"
                />
              </div>
              <div>
                <label className="field-label">t (SLERP 0–1)</label>
                <input
                  className="input mono"
                  type="number"
                  min={0}
                  max={1}
                  step={0.05}
                  value={slerpT}
                  onChange={(e) => setSlerpT(Number(e.target.value))}
                />
              </div>
              <div>
                <label className="field-label">scaling</label>
                <input
                  className="input mono"
                  type="number"
                  step={0.1}
                  value={scaling}
                  onChange={(e) => setScaling(Number(e.target.value))}
                />
              </div>
              <div>
                <label className="field-label">density (TIES)</label>
                <input
                  className="input mono"
                  type="number"
                  min={0.01}
                  max={1}
                  step={0.05}
                  value={density}
                  onChange={(e) => setDensity(Number(e.target.value))}
                />
              </div>
              <div>
                <label className="field-label">drop_rate (DARE)</label>
                <input
                  className="input mono"
                  type="number"
                  min={0}
                  max={0.94}
                  step={0.05}
                  value={dropRate}
                  onChange={(e) => setDropRate(Number(e.target.value))}
                />
              </div>
              <div>
                <label className="field-label">seed</label>
                <input
                  className="input mono"
                  type="number"
                  value={mergeSeed}
                  onChange={(e) => setMergeSeed(Number(e.target.value))}
                />
              </div>
            </div>
          )}

          <datalist id="wb-bridge-models">
            {loadedModels.map((id) => (
              <option key={id} value={id} />
            ))}
          </datalist>
          <datalist id="wb-bridge-graphs">
            <option value="default" />
            {graphIds.map((id) => (
              <option key={id} value={id} />
            ))}
          </datalist>

          {status && (
            <div className={`diag-item ${isErr ? "err" : "ok"}`}>{status}</div>
          )}
        </div>

        {/* Strategy Cards */}
        <div className="card">
          <div className="card-title">
            <span>Recommended Strategy Cards</span>
            <div className="row" style={{ gap: 6 }}>
              {recData && (
                <span className="dim mono" style={{ textTransform: "none", fontWeight: 400 }}>
                  parallel {recData.peak_vram_mb_parallel} MB · offloaded {recData.peak_vram_mb_offloaded} MB
                </span>
              )}
              <span className="badge blue">{strategies.length} ranked</span>
            </div>
          </div>

          {recData && (
            <div className="row-wrap">
              {Object.entries(recData.io_shapes).map(([name, info]) => (
                <span key={name} className="badge mono">
                  {name}: in={info.in_dim ?? "?"} out={info.out_dim ?? "?"} · {info.vram_mb} MB
                </span>
              ))}
            </div>
          )}

          {strategies.length === 0 ? (
            <div
              className="dim"
              style={{
                padding: "26px 14px",
                textAlign: "center",
                border: "1px dashed var(--border-strong)",
                borderRadius: "var(--radius-card)",
              }}
            >
              Select two loaded models and click <strong>Scan Strategies</strong> to evaluate merge compatibility, adapter bridges, and peak VRAM footprint.
            </div>
          ) : (
            <div className="bridge-grid">
              {strategies.map((s) => {
                const vramPct = Math.min(
                  100,
                  Math.max(6, Math.round(((s.estimated_vram_mb || 0) / maxVram) * 100))
                );
                const barFillClass = vramPct > 85 ? "bar-fill warn" : "bar-fill ok";
                return (
                  <div
                    key={s.id}
                    className={`strategy-card kind-${s.kind} ${s.feasible ? "" : "incompatible"}`}
                  >
                    <div className="row" style={{ justifyContent: "space-between" }}>
                      <div className="row" style={{ gap: 6 }}>
                        <span className="badge blue">#{s.rank}</span>
                        <strong style={{ fontSize: 12 }}>{s.title}</strong>
                      </div>
                      <span className={`badge ${s.feasible ? "green" : "red"}`}>
                        {s.feasible ? "Feasible" : "Blocked"}
                      </span>
                    </div>

                    <div className="row" style={{ gap: 6 }}>
                      <span className="badge purple">{s.kind}</span>
                      <span className="dim mono">{s.estimated_vram_mb} MB est. VRAM</span>
                    </div>

                    <div className="bar-track" title="Relative VRAM estimate">
                      <div
                        className={barFillClass}
                        style={{ width: `${vramPct}%` }}
                      />
                    </div>

                    <p className="dim" style={{ margin: 0, lineHeight: 1.45 }}>
                      {s.rationale}
                    </p>

                    <div className="row" style={{ justifyContent: "space-between", marginTop: "auto" }}>
                      <span className="dim mono" style={{ fontSize: 10 }}>
                        {Object.entries(s.recommended_params || {})
                          .map(([k, v]) => `${k}=${String(v)}`)
                          .join(" · ")}
                      </span>
                      <button className="btn btn-sm" onClick={() => applyStrategy(s)}>
                        Apply
                      </button>
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </div>

        {/* Lower split: Latent Adapter Micro-Benchmark + Merge Report */}
        <div className="bridge-split">
          <div className="card">
            <div className="card-title">
              <span className="row"><ActivityIcon size={12} /> Latent Projection Adapter Benchmark</span>
              <span className="badge purple">/bridge/benchmark</span>
            </div>

            <div className="param-grid">
              <div>
                <label className="field-label">in_dim</label>
                <input
                  className="input mono"
                  type="number"
                  min={1}
                  value={benchInDim}
                  onChange={(e) => setBenchInDim(Number(e.target.value))}
                />
              </div>
              <div>
                <label className="field-label">out_dim</label>
                <input
                  className="input mono"
                  type="number"
                  min={1}
                  value={benchOutDim}
                  onChange={(e) => setBenchOutDim(Number(e.target.value))}
                />
              </div>
              <div>
                <label className="field-label">hidden_dim (opt)</label>
                <input
                  className="input mono"
                  placeholder="linear if blank"
                  value={benchHiddenDim}
                  onChange={(e) => setBenchHiddenDim(e.target.value)}
                />
              </div>
              <div>
                <label className="field-label">steps</label>
                <input
                  className="input mono"
                  type="number"
                  min={1}
                  max={500}
                  value={benchSteps}
                  onChange={(e) => setBenchSteps(Number(e.target.value))}
                />
              </div>
              <div>
                <label className="field-label">batch_size</label>
                <input
                  className="input mono"
                  type="number"
                  min={1}
                  max={256}
                  value={benchBatchSize}
                  onChange={(e) => setBenchBatchSize(Number(e.target.value))}
                />
              </div>
              <div>
                <label className="field-label">lr</label>
                <input
                  className="input mono"
                  type="number"
                  step={0.001}
                  value={benchLr}
                  onChange={(e) => setBenchLr(Number(e.target.value))}
                />
              </div>
              <div>
                <label className="field-label">seed</label>
                <input
                  className="input mono"
                  type="number"
                  value={benchSeed}
                  onChange={(e) => setBenchSeed(Number(e.target.value))}
                />
              </div>
              <div style={{ display: "flex", alignItems: "flex-end" }}>
                <button
                  className="btn btn-primary"
                  style={{ width: "100%" }}
                  disabled={busy}
                  onClick={runBenchmark}
                >
                  <PlayIcon size={11} />
                  Run Benchmark
                </button>
              </div>
            </div>

            {benchResult && (
              <>
                <div className="stats-grid">
                  <div className="stat-box">
                    <div className="dim">Initial Loss</div>
                    <div className="stat-val">{benchResult.initial_loss.toFixed(4)}</div>
                  </div>
                  <div className="stat-box">
                    <div className="dim">Final Loss</div>
                    <div className="stat-val" style={{ color: "var(--ok-text)" }}>
                      {benchResult.final_loss.toFixed(4)}
                    </div>
                  </div>
                  <div className="stat-box">
                    <div className="dim">Train / Infer</div>
                    <div className="stat-val">
                      {benchResult.train_ms} / {benchResult.infer_ms} ms
                    </div>
                  </div>
                  <div className="stat-box">
                    <div className="dim">Adapter Params</div>
                    <div className="stat-val">{benchResult.param_count.toLocaleString()}</div>
                  </div>
                </div>
                <LossSparkline values={benchResult.loss_curve} />
              </>
            )}
          </div>

          <div className="card">
            <div className="card-title">
              <span className="row"><GitMergeIcon size={12} /> Last Merge Report</span>
              <span className="badge blue">/graphs/&#123;id&#125;/merge</span>
            </div>

            {mergeResult ? (
              <>
                <div className="stats-grid">
                  <div className="stat-box">
                    <div className="dim">Output ID</div>
                    <div className="stat-val" style={{ fontSize: 11.5 }}>{mergeResult.output_model_id}</div>
                  </div>
                  <div className="stat-box">
                    <div className="dim">Method</div>
                    <div className="stat-val">{mergeResult.report.method}</div>
                  </div>
                  <div className="stat-box">
                    <div className="dim">Params</div>
                    <div className="stat-val">{mergeResult.param_count.toLocaleString()}</div>
                  </div>
                  <div className="stat-box">
                    <div className="dim">L2 Delta vs Ref</div>
                    <div className="stat-val">{mergeResult.report.total_l2_delta_from_ref}</div>
                  </div>
                </div>
                <pre className="json-out">{JSON.stringify(mergeResult, null, 2)}</pre>
              </>
            ) : (
              <div
                className="dim"
                style={{
                  padding: "26px 14px",
                  textAlign: "center",
                  border: "1px dashed var(--border-strong)",
                  borderRadius: "var(--radius-card)",
                }}
              >
                Run <strong>Merge Models</strong> above to inspect the weight-merge report, normalized weights, L2 delta, and hyperparameter snapshot.
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
};
