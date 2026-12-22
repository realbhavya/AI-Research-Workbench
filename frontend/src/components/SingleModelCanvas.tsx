import React, { useEffect, useMemo, useRef } from "react";
import ReactFlow, {
  Background,
  Controls,
  MarkerType,
  type Edge,
  type Node,
} from "reactflow";
import type {
  SelectedCell,
  Zoom0Response,
  Zoom1Response,
  Zoom2Response,
} from "../types";

interface Props {
  modelId: string | null;
  zoom: 0 | 1 | 2;
  onZoomChange: (z: 0 | 1 | 2) => void;
  zoom0: Zoom0Response | null;
  zoom1: Zoom1Response | null;
  zoom2: Zoom2Response | null;
  selectedLayer: string | null;
  onSelectLayer: (layer: string) => void;
  outStart: number;
  inStart: number;
  outCount: number;
  inCount: number;
  onWindowChange: (os: number, oc: number, is: number, ic: number) => void;
  selectedCell: SelectedCell | null;
  onSelectCell: (cell: SelectedCell) => void;
  onRefresh: () => void;
  onJumpToCode?: (layer: string) => void;
}

function heatColor(val: number, maxAbs: number): string {
  const norm = maxAbs > 1e-8 ? Math.max(-1, Math.min(1, val / maxAbs)) : 0;
  if (norm >= 0) {
    const r = Math.round(20 + 225 * norm);
    const g = Math.round(28 + 110 * norm);
    const b = Math.round(45 + 30 * (1 - norm));
    return `rgb(${r},${g},${b})`;
  }
  const a = -norm;
  const r = Math.round(20 + 20 * (1 - a));
  const g = Math.round(28 + 125 * a);
  const b = Math.round(45 + 200 * a);
  return `rgb(${r},${g},${b})`;
}

const HeatmapCanvas: React.FC<{ data: Zoom1Response }> = ({ data }) => {
  const ref = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = ref.current;
    if (!canvas) return;
    const rows = data.heatmap.length;
    const cols = rows > 0 ? data.heatmap[0].length : 0;
    if (rows === 0 || cols === 0) return;
    const cell = Math.max(8, Math.min(40, Math.floor(520 / Math.max(rows, cols))));
    canvas.width = cols * cell;
    canvas.height = rows * cell;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    let maxAbs = 0;
    for (const row of data.heatmap) {
      for (const v of row) maxAbs = Math.max(maxAbs, Math.abs(v));
    }
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        ctx.fillStyle = heatColor(data.heatmap[r][c], maxAbs);
        ctx.fillRect(c * cell, r * cell, cell, cell);
      }
    }
  }, [data]);

  return <canvas ref={ref} className="heatmap-canvas" />;
};

export const SingleModelCanvas: React.FC<Props> = ({
  modelId,
  zoom,
  onZoomChange,
  zoom0,
  zoom1,
  zoom2,
  selectedLayer,
  onSelectLayer,
  outStart,
  inStart,
  outCount,
  inCount,
  onWindowChange,
  selectedCell,
  onSelectCell,
  onRefresh,
  onJumpToCode,
}) => {
  const rfData = useMemo<{ nodes: Node[]; edges: Edge[] }>(() => {
    if (!zoom0) return { nodes: [], edges: [] };
    const nodes: Node[] = zoom0.nodes.map((n, idx) => {
      const isSel = selectedLayer === n.id;
      return {
        id: n.id,
        position: { x: 80 + idx * 240, y: 120 },
        data: {
          label: (
            <div className={`wf-node ${n.is_sliced ? "kind-sliced" : "kind-model"}`}>
              <div className="wf-node-header">
                <strong className="mono">{n.id}</strong>
                <span className={`badge ${n.is_sliced ? "purple" : "blue"}`}>{n.type}</span>
              </div>
              <div className="wf-node-body">
                <div className="dim mono">
                  {n.in_features} → {n.out_features}
                  {n.is_sliced ? ` (base ${n.base_out_features})` : ""}
                </div>
                <div className="dim">
                  {n.param_count.toLocaleString()} params · {(n.sparsity * 100).toFixed(1)}% zero
                </div>
                <div className="row-wrap" style={{ marginTop: 2 }}>
                  <span className="badge green">{n.active_neurons} act</span>
                  {n.soft_muted_neurons > 0 && (
                    <span className="badge amber">{n.soft_muted_neurons} soft</span>
                  )}
                  {n.hard_zero_neurons > 0 && (
                    <span className="badge red">{n.hard_zero_neurons} zero</span>
                  )}
                  {n.soft_muted_edges > 0 && (
                    <span className="badge purple">{n.soft_muted_edges}e mute</span>
                  )}
                  {n.precision && n.precision !== "FP32" && (
                    <span className="badge amber">{n.precision}</span>
                  )}
                </div>
              </div>
            </div>
          ),
        },
        style: {
          borderColor: isSel ? "var(--accent)" : n.is_sliced ? "var(--purple)" : "var(--border-strong)",
          borderWidth: isSel ? 1.5 : 1,
          background: isSel ? "var(--node-selected-bg)" : "var(--bg-node)",
          boxShadow: isSel ? "var(--node-selected-shadow)" : "var(--shadow-node)",
        },
      };
    });

    const edges: Edge[] = zoom0.edges.map((e, i) => {
      const isExtra = e.kind.startsWith("extra_");
      const isActiveEdge = selectedLayer === e.source || selectedLayer === e.target;
      const strokeColor = isExtra
        ? "var(--purple)"
        : isActiveEdge
        ? "var(--edge-active)"
        : "var(--edge-stroke)";
      return {
        id: e.id || `e_${i}_${e.source}_${e.target}`,
        type: "default",
        source: e.source,
        target: e.target,
        label: isExtra ? `${e.id} (${e.kind.replace("extra_", "")} α=${e.alpha ?? 0})` : undefined,
        animated: isExtra || isActiveEdge,
        markerEnd: { type: MarkerType.ArrowClosed, color: strokeColor },
        style: {
          stroke: strokeColor,
          strokeWidth: isExtra ? 2.2 : isActiveEdge ? 2.2 : 1.6,
          strokeDasharray: isExtra ? "5 4" : undefined,
        },
      };
    });
    return { nodes, edges };
  }, [zoom0, selectedLayer]);

  const edgeMap = useMemo(() => {
    const m = new Map<string, Zoom2Response["edges"][number]>();
    if (zoom2) {
      for (const e of zoom2.edges) m.set(`${e.out_idx}:${e.in_idx}`, e);
    }
    return m;
  }, [zoom2]);

  if (!modelId) {
    return (
      <div className="center-stage canvas-transparent" data-tour="canvas" style={{ alignItems: "center", justifyContent: "center" }}>
        <div className="dim">Load or select a model on the left to inspect its white-box graph.</div>
      </div>
    );
  }

  return (
    <div className="center-stage canvas-transparent" data-tour="canvas">
      <div className="zoom-bar">
        <div className="row">
          <div className="seg-group">
            <button className={`seg-btn ${zoom === 0 ? "active" : ""}`} onClick={() => onZoomChange(0)}>
              0 · Macro
            </button>
            <button
              className={`seg-btn ${zoom === 1 ? "active" : ""}`}
              disabled={!selectedLayer}
              onClick={() => onZoomChange(1)}
            >
              1 · Heatmap
            </button>
            <button
              className={`seg-btn ${zoom === 2 ? "active" : ""}`}
              disabled={!selectedLayer}
              onClick={() => onZoomChange(2)}
            >
              2 · Neuron / Edge
            </button>
          </div>
          {zoom0 && (
            <select
              className="select mono"
              style={{ width: 170 }}
              value={selectedLayer || ""}
              onChange={(e) => onSelectLayer(e.target.value)}
            >
              {zoom0.nodes.map((n) => (
                <option key={n.id} value={n.id}>
                  {n.id} ({n.out_features}×{n.in_features})
                </option>
              ))}
            </select>
          )}
        </div>

        <div className="row">
          {zoom0 && (
            <span className="dim mono">
              {zoom0.total_params.toLocaleString()} / {zoom0.base_total_params.toLocaleString()} params
            </span>
          )}
          {selectedLayer && onJumpToCode && (
            <button className="btn btn-sm" onClick={() => onJumpToCode(selectedLayer)}>
              Jump to Code
            </button>
          )}
          <button className="btn btn-sm" onClick={onRefresh}>Refresh</button>
        </div>
      </div>

      <div className="canvas-body">
        {zoom === 0 && (
          <ReactFlow
            nodes={rfData.nodes}
            edges={rfData.edges}
            fitView
            onNodeClick={(_, node) => onSelectLayer(node.id)}
            onNodeDoubleClick={(_, node) => {
              onSelectLayer(node.id);
              onZoomChange(1);
            }}
          >
            <Background color="var(--canvas-dot)" gap={22} size={1.25} />
            <Controls />
            <div className="floating-canvas-toolbar" data-tour="canvas-toolbar">
              <button className="seg-btn active" onClick={() => onZoomChange(0)}>
                0 · Graph
              </button>
              <button
                className="seg-btn"
                disabled={!selectedLayer}
                onClick={() => onZoomChange(1)}
              >
                1 · Heatmap
              </button>
              <button
                className="seg-btn"
                disabled={!selectedLayer}
                onClick={() => onZoomChange(2)}
              >
                2 · Matrix
              </button>
              {selectedLayer && onJumpToCode && (
                <>
                  <span className="toolbar-sep" />
                  <button className="btn btn-sm" onClick={() => onJumpToCode(selectedLayer)}>
                    Code
                  </button>
                </>
              )}
              <span className="toolbar-sep" />
              <button className="btn btn-sm" onClick={onRefresh}>
                Refresh
              </button>
            </div>
          </ReactFlow>
        )}

        {zoom === 1 && zoom1 && (
          <div className="heatmap-wrap">
            <div className="row" style={{ justifyContent: "space-between", flexWrap: "wrap" }}>
              <div>
                <strong className="mono">{zoom1.node}</strong>{" "}
                <span className="dim mono">
                  canonical ({zoom1.shape[0]} out × {zoom1.shape[1]} in) · tile stride [{zoom1.tile_stride[0]}, {zoom1.tile_stride[1]}]
                </span>
              </div>
              <button className="btn btn-sm btn-primary" onClick={() => onZoomChange(2)}>
                Drill into Exact Weights →
              </button>
            </div>

            <div className="row" style={{ alignItems: "flex-start", gap: 16, flexWrap: "wrap" }}>
              <HeatmapCanvas data={zoom1} />
              <div style={{ flex: 1, minWidth: 220, display: "flex", flexDirection: "column", gap: 10 }}>
                <div className="stats-grid">
                  {Object.entries(zoom1.stats).map(([k, v]) => (
                    <div key={k} className="stat-box">
                      <div className="dim">{k}</div>
                      <div className="stat-val">{v}</div>
                    </div>
                  ))}
                </div>
                {zoom1.bias_summary && (
                  <div className="card">
                    <div className="card-title">Bias Summary</div>
                    <div className="mono dim">
                      min={zoom1.bias_summary.min} · mean={zoom1.bias_summary.mean} · max={zoom1.bias_summary.max}
                    </div>
                  </div>
                )}
                <div className="card">
                  <div className="card-title">Dormancy State</div>
                  <div className="dim">
                    mode: <span className="mono">{zoom1.dormancy.mode}</span> · muted edges:{" "}
                    <span className="mono">{zoom1.soft_muted_edges_count}</span>
                  </div>
                  {zoom1.dormancy.muted_indices.length > 0 && (
                    <div className="mono dim">
                      muted indices: [{zoom1.dormancy.muted_indices.join(", ")}]
                    </div>
                  )}
                </div>
              </div>
            </div>

            <div className="card">
              <div className="card-title">Activation Histogram (populated after Eval)</div>
              {zoom1.activation_histogram ? (
                <div style={{ display: "flex", alignItems: "flex-end", gap: 3, height: 74, paddingTop: 6 }}>
                  {(() => {
                    const maxC = Math.max(1, ...zoom1.activation_histogram.counts);
                    return zoom1.activation_histogram.counts.map((c, idx) => (
                      <div
                        key={idx}
                        title={`bin ${idx}: ${c} (${zoom1.activation_histogram!.edges[idx]}..${zoom1.activation_histogram!.edges[idx + 1]})`}
                        style={{
                          flex: 1,
                          height: `${Math.max(3, (c / maxC) * 100)}%`,
                          background: "var(--accent)",
                          borderRadius: "2px 2px 0 0",
                          opacity: 0.85,
                        }}
                      />
                    ));
                  })()}
                </div>
              ) : (
                <div className="dim">Click "Run Eval" in the Diff Lab below to record activation histograms.</div>
              )}
            </div>
          </div>
        )}

        {zoom === 2 && zoom2 && (
          <div style={{ display: "flex", flexDirection: "column", height: "100%" }}>
            <div className="row" style={{ padding: "7px 12px", borderBottom: "1px solid var(--border)", flexWrap: "wrap" }}>
              <span className="dim mono">
                {zoom2.node} [{zoom2.full_shape[0]}×{zoom2.full_shape[1]}]
              </span>
              <span className="dim">out_start</span>
              <input
                className="input mono"
                style={{ width: 60 }}
                type="number"
                min={0}
                value={outStart}
                onChange={(e) => onWindowChange(Math.max(0, Number(e.target.value)), outCount, inStart, inCount)}
              />
              <span className="dim">in_start</span>
              <input
                className="input mono"
                style={{ width: 60 }}
                type="number"
                min={0}
                value={inStart}
                onChange={(e) => onWindowChange(outStart, outCount, Math.max(0, Number(e.target.value)), inCount)}
              />
              <span className="dim">window</span>
              <select
                className="select mono"
                style={{ width: 78 }}
                value={outCount}
                onChange={(e) => {
                  const v = Number(e.target.value);
                  onWindowChange(outStart, v, inStart, v);
                }}
              >
                <option value={8}>8×8</option>
                <option value={16}>16×16</option>
                <option value={32}>32×32</option>
              </select>
              <span className="dim">Click any weight or bias cell to edit in Inspector →</span>
            </div>

            <div style={{ overflow: "auto", flex: 1 }}>
              <table className="matrix-table">
                <thead>
                  <tr>
                    <th>out \ in</th>
                    <th>bias</th>
                    {Array.from(
                      { length: zoom2.window.in_end - zoom2.window.in_start },
                      (_, k) => zoom2.window.in_start + k
                    ).map((inIdx) => (
                      <th key={inIdx}>in:{inIdx}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {zoom2.neurons.map((n) => {
                    const isBiasSel =
                      selectedCell?.layer === zoom2.node &&
                      selectedCell.param === "bias" &&
                      selectedCell.outIdx === n.index;
                    return (
                      <tr key={n.index}>
                        <th>
                          #{n.index}{" "}
                          <span
                            className={`badge ${
                              n.status === "active"
                                ? "green"
                                : n.status === "soft_mute"
                                ? "amber"
                                : "red"
                            }`}
                          >
                            {n.status === "active" ? "A" : n.status === "soft_mute" ? "S" : "0"}
                          </span>
                        </th>
                        <td
                          className={`matrix-cell ${isBiasSel ? "selected" : ""}`}
                          style={{ color: "var(--accent-text)" }}
                          onClick={() => {
                            if (n.bias !== null) {
                              onSelectCell({
                                layer: zoom2.node,
                                param: "bias",
                                outIdx: n.index,
                                value: n.bias,
                                neuronStatus: n.status,
                              });
                            }
                          }}
                        >
                          {n.bias !== null ? n.bias.toFixed(4) : "—"}
                        </td>
                        {Array.from(
                          { length: zoom2.window.in_end - zoom2.window.in_start },
                          (_, k) => zoom2.window.in_start + k
                        ).map((inIdx) => {
                          const edge = edgeMap.get(`${n.index}:${inIdx}`);
                          const w = edge?.weight ?? 0;
                          const isSel =
                            selectedCell?.layer === zoom2.node &&
                            selectedCell.param === "weight" &&
                            selectedCell.outIdx === n.index &&
                            selectedCell.inIdx === inIdx;
                          return (
                            <td
                              key={inIdx}
                              className={`matrix-cell ${isSel ? "selected" : ""} ${
                                edge?.is_edge_soft_muted ? "muted" : ""
                              }`}
                              style={{
                                background:
                                  edge?.is_zero
                                    ? "var(--matrix-zero-bg)"
                                    : w > 0
                                    ? `rgba(240,120,75,${Math.min(0.45, Math.abs(w) * 0.25)})`
                                    : `rgba(13,153,255,${Math.min(0.45, Math.abs(w) * 0.25)})`,
                              }}
                              onClick={() =>
                                onSelectCell({
                                  layer: zoom2.node,
                                  param: "weight",
                                  outIdx: n.index,
                                  inIdx,
                                  value: w,
                                  isEdgeSoftMuted: edge?.is_edge_soft_muted,
                                  neuronStatus: n.status,
                                })
                              }
                            >
                              {w.toFixed(4)}
                            </td>
                          );
                        })}
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>
        )}
      </div>
    </div>
  );
};
