import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { api } from "../api";
import { CodeIcon, DownloadIcon, PackageIcon, PlayIcon } from "../icons";
import type {
  ArchApplyResponse,
  ArchCodeResponse,
  ArchValidateResponse,
  CustomOpBenchmarkResponse,
  EvalDiffResponse,
  ExportPackageResponse,
  ExportSummary,
  InitNewPolicy,
  PrecisionMode,
  ScriptRunResponse,
  TransferPolicy,
  Zoom0Node,
} from "../types";

type SubTab = "editor" | "script" | "bench" | "export";

interface Props {
  modelId: string | null;
  layers: Zoom0Node[];
  selectedLayer: string | null;
  onSelectLayer: (layer: string) => void;
  sessionScript: string;
  jumpTarget: { layer: string; ts: number } | null;
  pendingSubTab: { tab: SubTab; ts: number } | null;
  onArchChanged: () => Promise<void>;
  onEvalDiff: (diff: EvalDiffResponse) => void;
  notify: (msg: string, isError?: boolean) => void;
}

const DEFAULT_SCRIPT_HINT = `# Sandbox allows ONLY safe session.* surgery calls (auto-rollback on error/NaN):
# session.edit_parameter("fc1", "bias", [0], 0.1)
# session.apply_dormancy("fc1", "soft_mute", [1])
# session.add_skip_connection("fc1", "fc2", mode="projected", alpha=0.0)
`;

const OP_PRESETS = [
  { label: "Baseline F.linear", expr: "F.linear(x, w, b)" },
  { label: "x @ w.T + b", expr: "x @ w.T + (b if b is not None else 0)" },
  { label: "Scaled GELU fused", expr: "F.gelu(F.linear(x, w, b))" },
  { label: "SiLU fused", expr: "F.silu(F.linear(x, w, b))" },
];

const PRECISION_OPTS: PrecisionMode[] = ["FP32", "BF16", "INT8", "INT4"];

export const CodeEditorPane: React.FC<Props> = ({
  modelId,
  layers,
  selectedLayer,
  onSelectLayer,
  sessionScript,
  jumpTarget,
  pendingSubTab,
  onArchChanged,
  onEvalDiff,
  notify,
}) => {
  const [subTab, setSubTab] = useState<SubTab>("editor");
  const [busy, setBusy] = useState(false);

  // Editor state
  const [archInfo, setArchInfo] = useState<ArchCodeResponse | null>(null);
  const [code, setCode] = useState("");
  const [dirty, setDirty] = useState(false);
  const [highlightRange, setHighlightRange] = useState<[number, number] | null>(null);
  const [transferPolicy, setTransferPolicy] = useState<TransferPolicy>("net2net");
  const [initNew, setInitNew] = useState<InitNewPolicy>("zero_init");
  const [autoEval, setAutoEval] = useState(true);
  const [validation, setValidation] = useState<ArchValidateResponse | null>(null);
  const [applyRes, setApplyRes] = useState<ArchApplyResponse | null>(null);
  const [rightInspector, setRightInspector] = useState<"diff" | "fx">("diff");

  const editorRef = useRef<HTMLTextAreaElement | null>(null);
  const gutterRef = useRef<HTMLDivElement | null>(null);

  // Script runner state
  const [scriptText, setScriptText] = useState(DEFAULT_SCRIPT_HINT);
  const [scriptRes, setScriptRes] = useState<ScriptRunResponse | null>(null);

  // Benchmark state
  const [benchLayer, setBenchLayer] = useState("");
  const [benchExpr, setBenchExpr] = useState("F.linear(x, w, b)");
  const [benchIters, setBenchIters] = useState(80);
  const [benchRes, setBenchRes] = useState<CustomOpBenchmarkResponse | null>(null);

  // Export state
  const [exportName, setExportName] = useState("");
  const [exportsList, setExportsList] = useState<ExportSummary[]>([]);
  const [lastExport, setLastExport] = useState<ExportPackageResponse | null>(null);

  const loadArch = useCallback(
    async (mid: string, keepDirty = false) => {
      try {
        const res = await api.getArchCode(mid);
        setArchInfo(res);
        if (!keepDirty) {
          setCode(res.code);
          setDirty(false);
        }
      } catch (err) {
        notify(err instanceof Error ? err.message : String(err), true);
      }
    },
    [notify]
  );

  const loadExports = useCallback(async (mid: string) => {
    try {
      const res = await api.listExports(mid);
      setExportsList(res.exports);
    } catch {
      setExportsList([]);
    }
  }, []);

  useEffect(() => {
    if (!modelId) {
      setArchInfo(null);
      setCode("");
      setValidation(null);
      setApplyRes(null);
      setExportsList([]);
      return;
    }
    loadArch(modelId, false);
    loadExports(modelId);
  }, [modelId, loadArch, loadExports]);

  useEffect(() => {
    if (selectedLayer) setBenchLayer(selectedLayer);
    else if (layers.length > 0 && !benchLayer) setBenchLayer(layers[0].id);
  }, [selectedLayer, layers, benchLayer]);

  useEffect(() => {
    if (pendingSubTab) {
      setSubTab(pendingSubTab.tab);
      if (pendingSubTab.tab === "script" && sessionScript) {
        setScriptText(sessionScript);
      }
    }
  }, [pendingSubTab, sessionScript]);

  const jumpToLayerLine = useCallback(
    (layerName: string) => {
      const info = archInfo?.layer_lines?.[layerName];
      if (!info) return;
      setSubTab("editor");
      setHighlightRange([info.start_line, info.end_line]);
      const lines = code.split("\n");
      let startChar = 0;
      for (let i = 0; i < Math.min(info.start_line - 1, lines.length); i++) {
        startChar += lines[i].length + 1;
      }
      const lineLen = lines[info.start_line - 1]?.length ?? 0;
      const ta = editorRef.current;
      if (ta) {
        ta.focus();
        ta.setSelectionRange(startChar, startChar + lineLen);
        const targetScroll = Math.max(0, (info.start_line - 4) * 18.5);
        ta.scrollTop = targetScroll;
        if (gutterRef.current) gutterRef.current.scrollTop = targetScroll;
      }
    },
    [archInfo, code]
  );

  useEffect(() => {
    if (jumpTarget && archInfo) {
      jumpToLayerLine(jumpTarget.layer);
    }
  }, [jumpTarget, archInfo, jumpToLayerLine]);

  const lineCount = useMemo(() => Math.max(1, code.split("\n").length), [code]);
  const errorLines = useMemo(() => {
    const map = new Map<number, string>();
    for (const d of validation?.diagnostics ?? []) {
      if (d.severity === "error") map.set(d.line, d.message);
    }
    return map;
  }, [validation]);

  const handleValidate = async () => {
    if (!modelId) return;
    setBusy(true);
    try {
      const res = await api.validateArchCode(modelId, {
        code,
        transfer_policy: transferPolicy,
        init_new: initNew,
      });
      setValidation(res);
      setRightInspector("diff");
      notify(
        res.valid
          ? `Dry-run passed (${res.dry_run_mode}, out=${JSON.stringify(res.output_shape)}).`
          : `Validation found ${res.diagnostics.length} diagnostic(s).`,
        !res.valid
      );
    } catch (err) {
      notify(err instanceof Error ? err.message : String(err), true);
    } finally {
      setBusy(false);
    }
  };

  const handleApply = async () => {
    if (!modelId) return;
    setBusy(true);
    try {
      const res = await api.applyArchCode(modelId, {
        code,
        transfer_policy: transferPolicy,
        init_new: initNew,
        run_eval: autoEval,
      });
      setApplyRes(res);
      if (res.validation) setValidation(res.validation);
      if (res.impact_diff) onEvalDiff(res.impact_diff);
      if (!res.rolled_back) {
        setDirty(false);
        await Promise.all([onArchChanged(), loadArch(modelId, false)]);
        notify(
          `Applied ${res.class_name}: ${res.param_count_before} → ${res.param_count_after} params.`
        );
      } else {
        notify(res.error || "Architecture change failed and was rolled back.", true);
      }
    } catch (err) {
      notify(err instanceof Error ? err.message : String(err), true);
    } finally {
      setBusy(false);
    }
  };

  const handleRevert = async (toBase: boolean) => {
    if (!modelId) return;
    setBusy(true);
    try {
      const res = await api.revertArchCode(modelId, { to_base: toBase, run_eval: autoEval });
      if (res.impact_diff) onEvalDiff(res.impact_diff);
      setValidation(null);
      setApplyRes(null);
      setDirty(false);
      await Promise.all([onArchChanged(), loadArch(modelId, false)]);
      notify(toBase ? "Reverted model to base checkpoint." : "Reverted last architecture edit.");
    } catch (err) {
      notify(err instanceof Error ? err.message : String(err), true);
    } finally {
      setBusy(false);
    }
  };

  const handleRunScript = async () => {
    if (!modelId) return;
    setBusy(true);
    try {
      const res = await api.runScriptSandbox(modelId, { script: scriptText, run_eval: autoEval });
      setScriptRes(res);
      if (res.impact_diff) onEvalDiff(res.impact_diff);
      if (!res.rolled_back) {
        await Promise.all([onArchChanged(), loadArch(modelId, false)]);
        notify(`Sandbox executed ${res.executed_calls} call(s).`);
      } else {
        notify(res.error || "Script rejected/rolled back.", true);
      }
    } catch (err) {
      notify(err instanceof Error ? err.message : String(err), true);
    } finally {
      setBusy(false);
    }
  };

  const handleBench = async () => {
    if (!modelId || !benchLayer) return;
    setBusy(true);
    try {
      const res = await api.benchCustomOp(modelId, {
        layer: benchLayer,
        expr: benchExpr,
        iters: benchIters,
      });
      setBenchRes(res);
      notify(`Benchmarked ${benchLayer}: ${res.custom_ms.toFixed(4)} ms (${res.speedup}× vs baseline).`);
    } catch (err) {
      notify(err instanceof Error ? err.message : String(err), true);
    } finally {
      setBusy(false);
    }
  };

  const handleSetPrecision = async (layer: string, prec: PrecisionMode) => {
    if (!modelId) return;
    try {
      const res = await api.setPrecision(modelId, { layer, precision: prec, run_eval: autoEval });
      if (res.impact_diff) onEvalDiff(res.impact_diff);
      await Promise.all([onArchChanged(), loadArch(modelId, true)]);
      notify(`Precision ${layer} → ${prec}`);
    } catch (err) {
      notify(err instanceof Error ? err.message : String(err), true);
    }
  };

  const handleExport = async () => {
    if (!modelId) return;
    setBusy(true);
    try {
      const res = await api.exportPackage(modelId, {
        export_name: exportName.trim() || undefined,
      });
      setLastExport(res);
      await loadExports(modelId);
      notify(`Exported ${res.export_name}.zip (${res.zip_bytes.toLocaleString()} bytes).`);
    } catch (err) {
      notify(err instanceof Error ? err.message : String(err), true);
    } finally {
      setBusy(false);
    }
  };

  if (!modelId) {
    return (
      <div className="center-stage" style={{ alignItems: "center", justifyContent: "center" }}>
        <div className="dim">Load or select a model to open the synced nn.Module Code Editor.</div>
      </div>
    );
  }

  return (
    <div className="center-stage">
      {/* Top Subtab Bar */}
      <div className="zoom-bar">
        <div className="row">
          <div className="seg-group">
            <button className={`seg-btn ${subTab === "editor" ? "active" : ""}`} onClick={() => setSubTab("editor")}>
              <CodeIcon size={11} /> nn.Module Editor
            </button>
            <button className={`seg-btn ${subTab === "script" ? "active" : ""}`} onClick={() => setSubTab("script")}>
              Script Sandbox
            </button>
            <button className={`seg-btn ${subTab === "bench" ? "active" : ""}`} onClick={() => setSubTab("bench")}>
              Custom Op Bench
            </button>
            <button className={`seg-btn ${subTab === "export" ? "active" : ""}`} onClick={() => setSubTab("export")}>
              <PackageIcon size={11} /> Export &amp; Precision
            </button>
          </div>
          {archInfo && (
            <span className={`badge ${archInfo.editable_full_module ? "green" : "amber"}`}>
              {archInfo.class_name} · {archInfo.trace_mode}
            </span>
          )}
          {dirty && <span className="badge amber">unsaved edits</span>}
          {archInfo?.arch_modified && <span className="badge purple">arch modified</span>}
        </div>
        <div className="row">
          <label className="row dim" style={{ fontSize: 11 }}>
            <input type="checkbox" checked={autoEval} onChange={(e) => setAutoEval(e.target.checked)} />
            auto-eval
          </label>
          <button className="btn btn-sm" onClick={() => loadArch(modelId, false)} disabled={busy}>
            Sync Source
          </button>
        </div>
      </div>

      {/* ---------------- SUBTAB 1: nn.Module Editor ---------------- */}
      {subTab === "editor" && (
        <div className="code-studio">
          <div className="code-toolbar">
            <div className="row-wrap">
              <span className="dim">Transfer:</span>
              <select
                className="select"
                style={{ width: 130 }}
                value={transferPolicy}
                onChange={(e) => setTransferPolicy(e.target.value as TransferPolicy)}
              >
                <option value="net2net">net2net (preserve)</option>
                <option value="slice">slice (truncate)</option>
                <option value="zero_pad">zero_pad</option>
              </select>
              <span className="dim">New layers:</span>
              <select
                className="select"
                style={{ width: 145 }}
                value={initNew}
                onChange={(e) => setInitNew(e.target.value as InitNewPolicy)}
              >
                <option value="zero_init">zero_init</option>
                <option value="identity_if_square">identity_if_square</option>
                <option value="keep_init">keep_init</option>
              </select>
            </div>
            <div className="row-wrap">
              <button className="btn btn-sm" disabled={busy || !code.trim()} onClick={handleValidate}>
                Dry-Run Validate
              </button>
              <button className="btn btn-sm btn-primary" disabled={busy || !code.trim()} onClick={handleApply}>
                <PlayIcon size={11} /> Apply Edit
              </button>
              <button
                className="btn btn-sm btn-warn"
                disabled={busy || !archInfo || archInfo.history_count === 0}
                onClick={() => handleRevert(false)}
              >
                Undo ({archInfo?.history_count ?? 0})
              </button>
              <button
                className="btn btn-sm btn-danger"
                disabled={busy || !archInfo?.arch_modified}
                onClick={() => handleRevert(true)}
              >
                Reset Base
              </button>
            </div>
          </div>

          {archInfo && !archInfo.editable_full_module && (
            <div className="diag-strip warn">
              Generated proxy source shown for this checkpoint family; full live nn.Module replacement is optimized for toy/sequential architectures.
            </div>
          )}

          {/* Layer Jump Chips */}
          {archInfo && Object.keys(archInfo.layer_lines).length > 0 && (
            <div className="code-chips">
              <span className="dim" style={{ fontSize: 11 }}>Jump to layer:</span>
              {Object.entries(archInfo.layer_lines).map(([lname, info]) => (
                <button
                  key={lname}
                  className={`btn btn-sm mono ${selectedLayer === lname ? "btn-primary" : ""}`}
                  style={{ padding: "2px 6px", fontSize: 11 }}
                  onClick={() => {
                    onSelectLayer(lname);
                    jumpToLayerLine(lname);
                  }}
                >
                  {lname} :{info.start_line}
                </button>
              ))}
            </div>
          )}

          <div className="code-split">
            {/* Left: Gutter + Textarea Editor */}
            <div className="code-editor-wrap">
              <div className="code-gutter" ref={gutterRef}>
                {Array.from({ length: lineCount }, (_, idx) => {
                  const ln = idx + 1;
                  const errMsg = errorLines.get(ln);
                  const inHl =
                    highlightRange !== null && ln >= highlightRange[0] && ln <= highlightRange[1];
                  return (
                    <div
                      key={ln}
                      className={`code-gutter-ln ${errMsg ? "err" : inHl ? "hl" : ""}`}
                      title={errMsg || undefined}
                    >
                      {ln}
                    </div>
                  );
                })}
              </div>
              <textarea
                ref={editorRef}
                className="code-textarea mono"
                spellCheck={false}
                value={code}
                onChange={(e) => {
                  setCode(e.target.value);
                  setDirty(true);
                }}
                onScroll={(e) => {
                  if (gutterRef.current) gutterRef.current.scrollTop = e.currentTarget.scrollTop;
                }}
                onKeyDown={(e) => {
                  if (e.key === "Tab") {
                    e.preventDefault();
                    const el = e.currentTarget;
                    const s = el.selectionStart;
                    const en = el.selectionEnd;
                    const next = code.slice(0, s) + "    " + code.slice(en);
                    setCode(next);
                    setDirty(true);
                    requestAnimationFrame(() => {
                      el.selectionStart = el.selectionEnd = s + 4;
                    });
                  }
                }}
              />
            </div>

            {/* Right: Diagnostics / Diff / torch.fx */}
            <div className="code-side">
              <div className="seg-group" style={{ alignSelf: "flex-start" }}>
                <button
                  className={`seg-btn ${rightInspector === "diff" ? "active" : ""}`}
                  onClick={() => setRightInspector("diff")}
                >
                  Diff &amp; Plan
                </button>
                <button
                  className={`seg-btn ${rightInspector === "fx" ? "active" : ""}`}
                  onClick={() => setRightInspector("fx")}
                >
                  torch.fx DAG ({archInfo?.fx_nodes.length ?? 0})
                </button>
              </div>

              {rightInspector === "diff" ? (
                <div className="code-side-scroll">
                  {validation && (
                    <div className="card">
                      <div className="card-title">
                        <span>Validation Status</span>
                        <span className={`badge ${validation.valid ? "green" : "red"}`}>
                          {validation.valid ? "PASS" : "FAIL"}
                        </span>
                      </div>
                      <div className="dim mono">
                        mode={validation.dry_run_mode} · out={JSON.stringify(validation.output_shape)}
                        {validation.total_params !== undefined ? ` · ${validation.total_params} params` : ""}
                      </div>
                      {validation.diagnostics.map((d, i) => (
                        <div key={i} className={`diag-item ${d.severity === "error" ? "err" : "warn"}`}>
                          <span className="mono">L{d.line} [{d.kind}]</span> {d.message}
                        </div>
                      ))}
                    </div>
                  )}

                  {validation && validation.architecture_diff.length > 0 && (
                    <div className="card">
                      <div className="card-title">
                        <span>Architecture Diff</span>
                      </div>
                      <table className="data-table">
                        <thead>
                          <tr>
                            <th>Layer</th>
                            <th>Status</th>
                            <th>Shape</th>
                          </tr>
                        </thead>
                        <tbody>
                          {validation.architecture_diff.map((d) => (
                            <tr key={d.layer}>
                              <td className="mono">{d.layer}</td>
                              <td>
                                <span
                                  className={`badge ${
                                    d.status === "added"
                                      ? "green"
                                      : d.status === "removed"
                                      ? "red"
                                      : d.status === "shape_changed"
                                      ? "amber"
                                      : "blue"
                                  }`}
                                >
                                  {d.status}
                                </span>
                              </td>
                              <td className="mono dim">
                                {JSON.stringify(d.old_shape)} → {JSON.stringify(d.new_shape)}
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  )}

                  {validation && validation.transfer_plan.length > 0 && (
                    <div className="card">
                      <div className="card-title">
                        <span>Weight Transfer Plan</span>
                      </div>
                      <table className="data-table">
                        <thead>
                          <tr>
                            <th>Param</th>
                            <th>Rule</th>
                          </tr>
                        </thead>
                        <tbody>
                          {validation.transfer_plan.map((t) => (
                            <tr key={t.param} title={t.reason}>
                              <td className="mono">{t.param}</td>
                              <td>
                                <span
                                  className={`badge ${
                                    t.rule === "preserve"
                                      ? "green"
                                      : t.rule === "net2net"
                                      ? "purple"
                                      : "amber"
                                  }`}
                                >
                                  {t.rule}
                                </span>
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  )}

                  {applyRes && (
                    <div className="card">
                      <div className="card-title">
                        <span>Last Apply</span>
                        <span className={`badge ${applyRes.rolled_back ? "red" : "green"}`}>
                          {applyRes.status}
                        </span>
                      </div>
                      {applyRes.error ? (
                        <div className="diag-item err">{applyRes.error}</div>
                      ) : (
                        <div className="dim mono">
                          {applyRes.param_count_before} → {applyRes.param_count_after} params ·{" "}
                          out={JSON.stringify(applyRes.output_shape)} · finite={String(applyRes.output_finite)}
                        </div>
                      )}
                    </div>
                  )}

                  {!validation && !applyRes && (
                    <div className="dim">
                      Edit the Python <span className="mono">nn.Module</span> on the left, then click{" "}
                      <strong>Dry-Run Validate</strong> (isolated meta/CPU subprocess) or{" "}
                      <strong>Apply Edit</strong> (smart weight transfer + auto-rollback on error/NaN).
                    </div>
                  )}
                </div>
              ) : (
                <div className="code-side-scroll">
                  {archInfo?.trace_warning && (
                    <div className="diag-item warn">{archInfo.trace_warning}</div>
                  )}
                  <table className="data-table">
                    <thead>
                      <tr>
                        <th>Node</th>
                        <th>Op</th>
                        <th>Target</th>
                        <th>Args</th>
                      </tr>
                    </thead>
                    <tbody>
                      {(archInfo?.fx_nodes ?? []).map((n, i) => (
                        <tr key={`${n.name}_${i}`}>
                          <td className="mono">{n.name}</td>
                          <td><span className="badge blue">{n.op}</span></td>
                          <td className="mono dim">{n.target}</td>
                          <td className="mono dim">{n.args.join(", ")}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </div>
          </div>
        </div>
      )}

      {/* ---------------- SUBTAB 2: Sandboxed Surgery Script Runner ---------------- */}
      {subTab === "script" && (
        <div className="code-studio">
          <div className="code-toolbar">
            <span className="dim">
              Sandboxed replay runner — AST-whitelisted <span className="mono">session.*</span> calls with automatic snapshot rollback on error or NaN.
            </span>
            <div className="row">
              <button
                className="btn btn-sm"
                onClick={() => setScriptText(sessionScript || DEFAULT_SCRIPT_HINT)}
                disabled={busy}
              >
                Load Current Session Script
              </button>
              <button
                className="btn btn-sm btn-primary"
                onClick={handleRunScript}
                disabled={busy || !scriptText.trim()}
              >
                <PlayIcon size={11} /> Run Sandboxed
              </button>
            </div>
          </div>
          <textarea
            className="code-textarea mono"
            style={{ flex: 1, minHeight: 200, border: "1px solid var(--border)", borderRadius: 6 }}
            spellCheck={false}
            value={scriptText}
            onChange={(e) => setScriptText(e.target.value)}
          />
          {scriptRes && (
            <div className="card">
              <div className="card-title">
                <span>Execution Result</span>
                <span className={`badge ${scriptRes.rolled_back ? "red" : "green"}`}>
                  {scriptRes.status}
                </span>
              </div>
              <div className="dim mono">
                executed_calls={scriptRes.executed_calls} · rolled_back={String(scriptRes.rolled_back)}
                {scriptRes.output_finite !== undefined ? ` · finite=${String(scriptRes.output_finite)}` : ""}
              </div>
              {scriptRes.error && <div className="diag-item err">{scriptRes.error}</div>}
              {(scriptRes.diagnostics ?? []).map((d, i) => (
                <div key={i} className="diag-item err">
                  L{d.line} [{d.kind}] {d.message}
                </div>
              ))}
              {scriptRes.calls && scriptRes.calls.length > 0 && (
                <pre className="script-pre" style={{ maxHeight: 110 }}>
                  {scriptRes.calls.join("\n")}
                </pre>
              )}
            </div>
          )}
        </div>
      )}

      {/* ---------------- SUBTAB 3: Custom Op Kernel Benchmark ---------------- */}
      {subTab === "bench" && (
        <div className="code-studio">
          <div className="card">
            <div className="card-title">
              <span>Isolated PyTorch Op / Kernel Latency Benchmark</span>
              <span className="badge blue">Subprocess CPU</span>
            </div>
            <div className="row-wrap">
              <select
                className="select mono"
                style={{ width: 150 }}
                value={benchLayer}
                onChange={(e) => setBenchLayer(e.target.value)}
              >
                {layers.map((l) => (
                  <option key={l.id} value={l.id}>{l.id}</option>
                ))}
              </select>
              <input
                className="input mono"
                style={{ width: 85 }}
                type="number"
                min={5}
                max={500}
                value={benchIters}
                onChange={(e) => setBenchIters(Number(e.target.value) || 80)}
                title="Iterations"
              />
              <button className="btn btn-sm btn-primary" disabled={busy || !benchLayer} onClick={handleBench}>
                <PlayIcon size={11} /> Benchmark vs F.linear
              </button>
            </div>
            <div className="row-wrap">
              {OP_PRESETS.map((p) => (
                <button
                  key={p.label}
                  className="btn btn-sm"
                  onClick={() => setBenchExpr(p.expr)}
                >
                  {p.label}
                </button>
              ))}
            </div>
            <div>
              <label className="field-label">
                Expression (available: <span className="mono">x, w, b, torch, F, math</span>)
              </label>
              <input
                className="input mono"
                value={benchExpr}
                onChange={(e) => setBenchExpr(e.target.value)}
              />
            </div>
          </div>

          {benchRes && (
            <div className="stats-grid">
              <div className="stat-box">
                <div className="dim">Baseline</div>
                <div className="stat-val">{benchRes.baseline_ms.toFixed(4)} ms</div>
              </div>
              <div className="stat-box">
                <div className="dim">Custom Op</div>
                <div className="stat-val">{benchRes.custom_ms.toFixed(4)} ms</div>
              </div>
              <div className="stat-box">
                <div className="dim">Speedup</div>
                <div className="stat-val" style={{ color: benchRes.speedup >= 1 ? "var(--green)" : "var(--amber)" }}>
                  {benchRes.speedup}×
                </div>
              </div>
              <div className="stat-box">
                <div className="dim">Max |Δ|</div>
                <div className="stat-val">{benchRes.max_abs_diff ?? "shape≠"}</div>
              </div>
              <div className="stat-box">
                <div className="dim">MSE</div>
                <div className="stat-val">{benchRes.mse ?? "shape≠"}</div>
              </div>
              <div className="stat-box">
                <div className="dim">Shape</div>
                <div className="stat-val">{JSON.stringify(benchRes.output_shape)}</div>
              </div>
            </div>
          )}
        </div>
      )}

      {/* ---------------- SUBTAB 4: Mixed Precision & Standalone Export ---------------- */}
      {subTab === "export" && (
        <div className="code-studio">
          <div className="tracer-split">
            {/* Mixed Precision Matrix */}
            <div className="card">
              <div className="card-title">
                <span>Per-Layer Mixed Precision (Reversible)</span>
                <button
                  className="btn btn-sm"
                  onClick={async () => {
                    if (!modelId) return;
                    try {
                      await api.resetPrecision(modelId);
                      await Promise.all([onArchChanged(), loadArch(modelId, true)]);
                      notify("Reset all layers to FP32.");
                    } catch (err) {
                      notify(err instanceof Error ? err.message : String(err), true);
                    }
                  }}
                >
                  Reset All FP32
                </button>
              </div>
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Layer</th>
                    <th>Shape</th>
                    <th>Precision</th>
                  </tr>
                </thead>
                <tbody>
                  {layers.map((l) => {
                    const cur = (archInfo?.precision_map?.[l.id] || l.precision || "FP32") as PrecisionMode;
                    return (
                      <tr key={l.id}>
                        <td className="mono">{l.id}</td>
                        <td className="mono dim">{l.out_features}×{l.in_features}</td>
                        <td>
                          <div className="row" style={{ gap: 3 }}>
                            {PRECISION_OPTS.map((p) => (
                              <button
                                key={p}
                                className={`btn btn-sm ${cur === p ? "btn-primary" : ""}`}
                                style={{ padding: "1px 5px", fontSize: 10 }}
                                onClick={() => handleSetPrecision(l.id, p)}
                              >
                                {p}
                              </button>
                            ))}
                          </div>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>

            {/* Standalone Export Packager */}
            <div className="card">
              <div className="card-title">
                <span>Standalone Zero-Dependency Export</span>
                <span className="badge purple">ZIP</span>
              </div>
              <div className="dim">
                Bundles <span className="mono">model_def.py</span>, weights (<span className="mono">.safetensors/.pt</span>),{" "}
                <span className="mono">config.json</span>, <span className="mono">infer.py</span>, and <span className="mono">README.md</span>.
              </div>
              <div className="row">
                <input
                  className="input mono"
                  placeholder="export name (optional)"
                  value={exportName}
                  onChange={(e) => setExportName(e.target.value)}
                />
                <button className="btn btn-sm btn-primary" disabled={busy} onClick={handleExport}>
                  <PackageIcon size={11} /> Export .zip
                </button>
              </div>
              {lastExport && (
                <div className="diag-item ok">
                  <div className="row" style={{ justifyContent: "space-between" }}>
                    <span className="mono">
                      {lastExport.export_name}.zip ({lastExport.zip_bytes.toLocaleString()} B, {lastExport.weights_file})
                    </span>
                    <a
                      className="btn btn-sm btn-primary"
                      href={api.getExportDownloadUrl(modelId, lastExport.export_name)}
                      download={`${lastExport.export_name}.zip`}
                    >
                      <DownloadIcon size={11} /> Download
                    </a>
                  </div>
                </div>
              )}

              <div className="field-label" style={{ marginTop: 4 }}>Saved Exports</div>
              {exportsList.length === 0 ? (
                <div className="dim">No standalone exports saved yet.</div>
              ) : (
                exportsList.map((ex) => (
                  <div key={ex.export_name} className="item-row" style={{ cursor: "default" }}>
                    <div className="mono" style={{ flex: 1 }}>
                      {ex.export_name}
                      <div className="dim" style={{ fontSize: 10 }}>
                        {ex.class_name} · {ex.total_params?.toLocaleString() ?? "?"} params · {ex.zip_bytes.toLocaleString()} B
                      </div>
                    </div>
                    {ex.has_zip && (
                      <a
                        className="btn btn-sm"
                        href={api.getExportDownloadUrl(modelId, ex.export_name)}
                        download={`${ex.export_name}.zip`}
                      >
                        <DownloadIcon size={11} />
                      </a>
                    )}
                  </div>
                ))
              )}
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
