import React, { useEffect, useState } from "react";
import type {
  DormancyMode,
  DormancySuggestResponse,
  EdgeMode,
  PrecisionMode,
  ExtraConnection,
  SelectedCell,
  SkipMode,
  SuggestMethod,
  Zoom0Node,
} from "../types";

interface Props {
  modelId: string | null;
  layers: Zoom0Node[];
  selectedLayer: string | null;
  extraConnections: ExtraConnection[];
  selectedCell: SelectedCell | null;
  onEditParam: (layer: string, param: "weight" | "bias", index: number[], value: number, runEval: boolean) => Promise<void>;
  onEditEdge: (layer: string, outIdx: number, inIdx: number, mode: EdgeMode, runEval: boolean) => Promise<void>;
  onApplyDormancy: (
    layer: string,
    mode: DormancyMode,
    selector: string,
    solo: boolean,
    nextLayer: string | undefined,
    runEval: boolean
  ) => Promise<void>;
  onSuggestDormancy: (layer: string, method: SuggestMethod, topK: number) => Promise<DormancySuggestResponse>;
  onAddSkip: (src: string, dst: string, mode: SkipMode, alpha: number, runEval: boolean) => Promise<void>;
  onRemoveSkip: (cid: string, runEval: boolean) => Promise<void>;
  onSetPrecision: (layer: string, precision: PrecisionMode, runEval: boolean) => Promise<void>;
  onJumpToCode: (layer: string) => void;
}

export const InspectorPane: React.FC<Props> = ({
  modelId,
  layers,
  selectedLayer,
  extraConnections,
  selectedCell,
  onEditParam,
  onEditEdge,
  onApplyDormancy,
  onSuggestDormancy,
  onAddSkip,
  onRemoveSkip,
  onSetPrecision,
  onJumpToCode,
}) => {
  const [editVal, setEditVal] = useState("0");
  const [autoEval, setAutoEval] = useState(true);
  const [dormMode, setDormMode] = useState<DormancyMode>("soft_mute");
  const [selector, setSelector] = useState("0, 2");
  const [solo, setSolo] = useState(false);
  const [nextLayer, setNextLayer] = useState("");
  const [suggestMethod, setSuggestMethod] = useState<SuggestMethod>("wanda");
  const [topK, setTopK] = useState(3);
  const [suggestions, setSuggestions] = useState<DormancySuggestResponse | null>(null);
  const [skipSrc, setSkipSrc] = useState("");
  const [skipDst, setSkipDst] = useState("");
  const [skipMode, setSkipMode] = useState<SkipMode>("direct");
  const [skipAlpha, setSkipAlpha] = useState("0.0");

  useEffect(() => {
    if (selectedCell) setEditVal(String(selectedCell.value));
  }, [selectedCell]);

  useEffect(() => {
    if (layers.length >= 2) {
      // another model has other layer names
      const plain = layers.filter((l) => l.kind === "linear");
      if (!plain.some((l) => l.id === skipSrc)) setSkipSrc(plain[0]?.id ?? "");
      if (!plain.some((l) => l.id === skipDst)) setSkipDst(plain[1]?.id ?? "");
    }
  }, [layers, skipSrc, skipDst]);

  const activeLayerObj = layers.find((l) => l.id === selectedLayer) ?? null;

  return (
    <aside className="pane pane-right" data-tour="right-inspector">
      <div className="pane-header">
        <span>Inspector &amp; Surgery</span>
        <label className="row dim" style={{ textTransform: "none", fontWeight: 400 }}>
          <input type="checkbox" checked={autoEval} onChange={(e) => setAutoEval(e.target.checked)} />
          auto-eval
        </label>
      </div>

      <div className="pane-scroll">
        {!modelId ? (
          <div className="dim">Load a model to enable white-box surgery.</div>
        ) : (
          <>
            {/* Per-Layer Mixed Precision & Code Sync */}
            {activeLayerObj && activeLayerObj.kind === "linear" && (
              <div className="card">
                <div className="card-title">
                  <span>Layer Precision &amp; Code</span>
                  <span className="badge blue mono">{activeLayerObj.precision || "FP32"}</span>
                </div>
                <div className="row" style={{ justifyContent: "space-between", gap: 6, minWidth: 0 }}>
                  <span
                    className="mono dim"
                    title={activeLayerObj.id}
                    style={{ minWidth: 0, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}
                  >
                    {activeLayerObj.id}
                  </span>
                  <button
                    className="btn btn-sm"
                    style={{ flexShrink: 0, whiteSpace: "nowrap" }}
                    onClick={() => onJumpToCode(activeLayerObj.id)}
                  >
                    Jump to Code
                  </button>
                </div>
                <div className="row-wrap">
                  {(["FP32", "BF16", "INT8", "INT4"] as PrecisionMode[]).map((p) => (
                    <button
                      key={p}
                      className={`btn btn-sm ${(activeLayerObj.precision || "FP32") === p ? "btn-primary" : ""}`}
                      onClick={() => onSetPrecision(activeLayerObj.id, p, autoEval)}
                    >
                      {p}
                    </button>
                  ))}
                </div>
              </div>
            )}

            {/* Selected Parameter / Edge Editor */}
            <div className="card">
              <div className="card-title">
                <span>Direct Parameter &amp; Edge</span>
                {selectedCell && <span className="badge blue">{selectedCell.param}</span>}
              </div>
              {selectedCell && layers.find((l) => l.id === selectedCell.layer)?.kind !== "linear" ? (
                <div className="dim">CNN and LSTM/GRU weights are read-only. Mute the whole neuron below instead.</div>
              ) : !selectedCell ? (
                <div className="dim">Switch to Zoom 2 and click any weight or bias cell.</div>
              ) : (
                <>
                  <div className="mono dim">
                    {selectedCell.layer}.{selectedCell.param}[
                    {selectedCell.param === "weight"
                      ? `${selectedCell.outIdx}, ${selectedCell.inIdx}`
                      : `${selectedCell.outIdx}`}
                    ]
                  </div>
                  <div className="row">
                    <input
                      className="input mono"
                      type="number"
                      step="any"
                      value={editVal}
                      onChange={(e) => setEditVal(e.target.value)}
                    />
                    <button
                      className="btn btn-sm btn-primary"
                      onClick={() =>
                        onEditParam(
                          selectedCell.layer,
                          selectedCell.param,
                          selectedCell.param === "weight"
                            ? [selectedCell.outIdx, selectedCell.inIdx!]
                            : [selectedCell.outIdx],
                          Number(editVal),
                          autoEval
                        )
                      }
                    >
                      Set
                    </button>
                  </div>
                  {selectedCell.param === "weight" && selectedCell.inIdx !== undefined && (
                    <div className="row-wrap">
                      <button
                        className="btn btn-sm btn-warn"
                        onClick={() =>
                          onEditEdge(selectedCell.layer, selectedCell.outIdx, selectedCell.inIdx!, "soft_mute", autoEval)
                        }
                      >
                        Soft Mute
                      </button>
                      <button
                        className="btn btn-sm btn-danger"
                        onClick={() =>
                          onEditEdge(selectedCell.layer, selectedCell.outIdx, selectedCell.inIdx!, "hard_zero", autoEval)
                        }
                      >
                        Hard Zero
                      </button>
                      <button
                        className="btn btn-sm"
                        onClick={() =>
                          onEditEdge(selectedCell.layer, selectedCell.outIdx, selectedCell.inIdx!, "restore", autoEval)
                        }
                      >
                        Restore
                      </button>
                    </div>
                  )}
                </>
              )}
            </div>

            {/* Manual Dormancy */}
            <div className="card">
              <div className="card-title" style={{ gap: 6, minWidth: 0 }}>
                <span style={{ flexShrink: 0 }}>Manual Dormancy</span>
                <span
                  className="badge"
                  title={selectedLayer || undefined}
                  style={{ display: "inline-block", minWidth: 0, maxWidth: "55%", overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}
                >
                  {selectedLayer || "—"}
                </span>
              </div>
              <select
                className="select"
                value={dormMode}
                onChange={(e) => setDormMode(e.target.value as DormancyMode)}
              >
                <option value="soft_mute">soft_mute (reversible mask)</option>
                <option value="hard_zero">hard_zero (zero weights+bias)</option>
                <option value="active">active (restore from base)</option>
                {activeLayerObj?.kind === "linear" && <option value="physical_slice">physical_slice (shrink tensor)</option>}
              </select>
              <div>
                <label className="field-label">Neuron selector (e.g. 0, 2, 4-5)</label>
                <input
                  className="input mono"
                  value={selector}
                  onChange={(e) => setSelector(e.target.value)}
                />
              </div>
              <label className="row dim" style={{ cursor: "pointer" }}>
                <input type="checkbox" checked={solo} onChange={(e) => setSolo(e.target.checked)} />
                Solo Mode (keep ONLY selected indices)
              </label>
              {dormMode === "physical_slice" && (
                <input
                  className="input mono"
                  placeholder={`next_layer (${activeLayerObj?.paired_next_layer || "auto"})`}
                  value={nextLayer}
                  onChange={(e) => setNextLayer(e.target.value)}
                />
              )}
              <button
                className={`btn btn-sm ${dormMode === "physical_slice" ? "btn-danger" : "btn-primary"}`}
                disabled={!selectedLayer || !selector.trim()}
                title={selector.trim() ? undefined : "Type which neurons first, e.g. 0, 2"}
                onClick={() =>
                  selectedLayer &&
                  onApplyDormancy(
                    selectedLayer,
                    dormMode,
                    selector,
                    solo,
                    nextLayer.trim() || undefined,
                    autoEval
                  )
                }
              >
                Apply {dormMode}
              </button>
            </div>

            {/* Read-Only Opt-In Suggestions */}
            <div className="card">
              <div className="card-title">
                <span>Suggest Candidates</span>
                <span className="badge green">read-only</span>
              </div>
              <div className="row">
                <select
                  className="select"
                  value={suggestMethod}
                  onChange={(e) => setSuggestMethod(e.target.value as SuggestMethod)}
                >
                  <option value="wanda">wanda</option>
                  <option value="activation_freq">activation_freq</option>
                </select>
                <input
                  className="input mono"
                  type="number"
                  min={1}
                  max={64}
                  style={{ width: 62 }}
                  value={topK}
                  onChange={(e) => setTopK(Number(e.target.value))}
                />
              </div>
              <button
                className="btn btn-sm"
                disabled={!selectedLayer}
                onClick={async () => {
                  if (!selectedLayer) return;
                  const res = await onSuggestDormancy(selectedLayer, suggestMethod, topK);
                  setSuggestions(res);
                }}
              >
                Scan Layer (No Mutation)
              </button>
              {suggestions && (
                <div style={{ display: "flex", flexDirection: "column", gap: 4 }}>
                  <div className="dim">
                    {suggestions.layer} · {suggestions.method}
                  </div>
                  {suggestions.candidates.map((c) => (
                    <div key={c.neuron_index} className="item-row" style={{ cursor: "default", padding: "3px 6px" }}>
                      <span className="mono">n#{c.neuron_index} (orig {c.orig_index})</span>
                      <span className="dim mono">{c.importance_score.toFixed(4)}</span>
                      <span className={`badge ${c.current_status === "active" ? "green" : "amber"}`}>
                        {c.current_status}
                      </span>
                    </div>
                  ))}
                  <button
                    className="btn btn-sm"
                    onClick={() => setSelector(suggestions.candidates.map((c) => c.neuron_index).join(", "))}
                  >
                    Copy IDs to Selector
                  </button>
                </div>
              )}
            </div>

            {/* Skip Connections */}
            {layers.filter((l) => l.kind === "linear").length >= 2 && (
            <div className="card">
              <div className="card-title">
                <span>Skip Connections</span>
                <span className="badge purple">{extraConnections.length}</span>
              </div>
              <div className="row">
                <select className="select mono" value={skipSrc} onChange={(e) => setSkipSrc(e.target.value)}>
                  {layers.filter((l) => l.kind === "linear").map((l) => <option key={l.id} value={l.id}>{l.id}</option>)}
                </select>
                <span className="dim">→</span>
                <select className="select mono" value={skipDst} onChange={(e) => setSkipDst(e.target.value)}>
                  {layers.filter((l) => l.kind === "linear").map((l) => <option key={l.id} value={l.id}>{l.id}</option>)}
                </select>
              </div>
              <div className="row">
                <select className="select" value={skipMode} onChange={(e) => setSkipMode(e.target.value as SkipMode)}>
                  <option value="direct">direct (α-scaled)</option>
                  <option value="projected">projected (0-init W)</option>
                </select>
                {skipMode === "direct" && (
                  <input
                    className="input mono"
                    style={{ width: 70 }}
                    value={skipAlpha}
                    onChange={(e) => setSkipAlpha(e.target.value)}
                    title="alpha=0.0 is function-preserving"
                  />
                )}
              </div>
              <button
                className="btn btn-sm btn-primary"
                disabled={!skipSrc || !skipDst}
                onClick={() => onAddSkip(skipSrc, skipDst, skipMode, Number(skipAlpha) || 0, autoEval)}
              >
                Add Skip Wire
              </button>

              {extraConnections.map((c) => (
                <div key={c.id} className="item-row" style={{ cursor: "default" }}>
                  <div className="mono dim" style={{ flex: 1 }}>
                    {c.id}: {c.source_layer} → {c.target_layer} ({c.mode}{c.mode === "direct" ? ` α=${c.alpha}` : ""})
                  </div>
                  <button className="btn btn-sm btn-danger" onClick={() => onRemoveSkip(c.id, autoEval)}>
                    ×
                  </button>
                </div>
              ))}
            </div>
            )}
          </>
        )}
      </div>
    </aside>
  );
};
