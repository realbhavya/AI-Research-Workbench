import React, { useEffect, useMemo, useRef, useState } from "react";
import { blockOf, describeLayer } from "../layerNames";
import ReactFlow, {
  Background,
  Controls,
  Handle,
  MarkerType,
  MiniMap,
  Position,
  type Edge,
  type Node,
  type NodeProps,
  type OnConnectStartParams,
} from "reactflow";
import { api, type InferResponse, type Injection, type NeuronRef } from "../api";
import { BlocksView } from "./BlocksView";
import { NeuronView } from "./NeuronView";
import { LayerPictures, PixelGrid } from "./Pictures";
import { useInteractiveGraph } from "./flowHooks";
import { ArrowPanel, type ModelChange } from "./ArrowPanel";
import { edgeTypes } from "./MultiModelCanvas";
import type {
  EvalDiffResponse,
  LinkState,
  SelectedCell,
  SkipMode,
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
  onLoadDemo: () => void;
  onSetSkip: (src: string, dst: string, mode: SkipMode, alpha: number, cid?: string) => void;
  onRemoveSkip: (cid: string) => void;
  onModelChanged: (diff?: EvalDiffResponse) => void;
  notify: (msg: string, isError?: boolean) => void;
}

// Left/right handles carry the normal flow; the top pair lets skip wires arc over the layers.
const LayerNode: React.FC<NodeProps<{ label: React.ReactNode }>> = ({ data }) => (
  <>
    <Handle type="target" position={Position.Left} id="in" />
    <Handle type="target" position={Position.Top} id="skip-in" style={{ left: "30%" }} />
    {data.label}
    <Handle type="source" position={Position.Top} id="skip-out" style={{ left: "70%" }} />
    <Handle type="source" position={Position.Right} id="out" />
  </>
);
const nodeTypes = { wf: LayerNode };

/** One row per transformer block; small models stay on a single row. */
function layoutLayers(ids: string[]): { x: number; y: number }[] {
  const block = (id: string) => /\.(?:h|layers)\.(\d+)\./.exec(id)?.[1];
  let row = -1;
  let col = 0;
  let current: string | undefined | null = null;
  return ids.map((id) => {
    const b = block(id);
    if (b !== current) {
      current = b;
      row += 1;
      col = 0;
    }
    return { x: 80 + col++ * 290, y: 90 + row * 210 };
  });
}

interface SkipInfo {
  id: string;
  mode: SkipMode;
  alpha: number;
}

/** Strength slider and delete button for one skip wire. Applies when you let go. */
const SkipEditor: React.FC<{
  skip: SkipInfo;
  style: React.CSSProperties;
  onSet: (alpha: number) => void;
  onDelete: () => void;
  onClose: () => void;
}> = ({ skip, style, onSet, onDelete, onClose }) => {
  const [value, setValue] = useState(String(skip.alpha));
  const apply = () => {
    const alpha = Number(value);
    if (value.trim() !== "" && Number.isFinite(alpha) && alpha !== skip.alpha) onSet(alpha);
  };
  return (
    <div className="wire-pop" style={style}>
      <div className="row" style={{ justifyContent: "space-between" }}>
        <strong>Skip wire ({skip.mode})</strong>
        <button className="btn btn-sm" onClick={onClose} aria-label="Close">×</button>
      </div>
      <label className="dim" title="0 changes nothing; 1 adds the earlier layer's output at full strength">
        Strength
      </label>
      <div className="row">
        <input type="range" min={-2} max={2} step={0.05} value={Number(value) || 0} aria-label="Strength slider"
          onChange={(e) => setValue(e.target.value)} onPointerUp={apply} onKeyUp={apply} />
        <input className="input mono" style={{ width: 62 }} value={value} aria-label="Strength"
          onChange={(e) => setValue(e.target.value)} onBlur={apply}
          onKeyDown={(e) => e.key === "Enter" && apply()} />
      </div>
      <button className="btn btn-sm btn-warn" onClick={onDelete}>Delete wire</button>
    </div>
  );
};

/** Short note on an arrow that has been changed. */
function linkBadge(link?: LinkState | null): string | undefined {
  if (!link) return undefined;
  if (link.bypass) return "bypass";
  if (link.cut) return "cut";
  return [link.scale !== 1 && `×${link.scale}`, link.prune > 0 && `−${Math.round(link.prune * 100)}%`]
    .filter(Boolean)
    .join(" ");
}

const Graph: React.FC<{
  nodes: Node[];
  edges: Edge[];
  outSizes: Record<string, number>;
  onSelect: (id: string) => void;
  onOpen: (id: string) => void;
  onSetSkip: Props["onSetSkip"];
  onRemoveSkip: Props["onRemoveSkip"];
  renderPanel: (source: string, target: string, close: () => void) => React.ReactNode;
}> = ({ nodes, edges, outSizes, onSelect, onOpen, onSetSkip, onRemoveSkip, renderPanel }) => {
  const flow = useInteractiveGraph(nodes, edges);
  const wrap = useRef<HTMLDivElement>(null);
  const [dragFrom, setDragFrom] = useState<OnConnectStartParams | null>(null);
  const [editing, setEditing] = useState<{ id?: string; source: string; target: string } | null>(null);
  const [popAt, setPopAt] = useState({ x: 0, y: 0 });
  const [tip, setTip] = useState<{ text: string; x: number; y: number } | null>(null);
  const [arrow, setArrow] = useState<{ source: string; target: string } | null>(null);

  const order = (id: string | null) => nodes.findIndex((n) => n.id === id);
  // A skip wire only runs forwards, from an earlier layer to a later one.
  const canDrop = (id: string) =>
    dragFrom?.handleType === "target" ? order(id) < order(dragFrom.nodeId) : order(id) > order(dragFrom?.nodeId ?? null);

  const at = (e: { clientX: number; clientY: number }, width: number) => {
    const box = wrap.current!.getBoundingClientRect();
    return {
      x: Math.max(4, Math.min(e.clientX - box.left, box.width - width)),
      y: Math.max(4, Math.min(e.clientY - box.top, box.height - 130)),
    };
  };

  const edited =
    editing &&
    edges.find((e) =>
      e.data?.skip && (editing.id ? e.id === editing.id : e.source === editing.source && e.target === editing.target)
    );

  return (
    <div ref={wrap} className="wire-wrap">
      <ReactFlow
        {...flow}
        nodes={
          dragFrom
            ? flow.nodes.map((n) =>
                n.id === dragFrom.nodeId ? n : { ...n, className: canDrop(n.id) ? "can-drop" : "faded" }
              )
            : flow.nodes
        }
        nodeTypes={nodeTypes}
        edgeTypes={edgeTypes}
        deleteKeyCode={["Delete", "Backspace"]}
        fitView
        fitViewOptions={{ maxZoom: 1.2 }}
        minZoom={0.1}
        isValidConnection={(c) => order(c.target) > order(c.source)}
        onConnectStart={(_, params) => {
          setEditing(null);
          setDragFrom(params);
        }}
        onConnect={({ source, target }) => {
          if (!source || !target) return;
          setEditing({ source, target });
          if (!edges.some((e) => e.data?.skip && e.source === source && e.target === target)) {
            onSetSkip(source, target, outSizes[source] === outSizes[target] ? "direct" : "projected", 0);
          }
        }}
        onConnectEnd={(e) => {
          setDragFrom(null);
          if ("clientX" in e) setPopAt(at(e, 240));
        }}
        onEdgeClick={(e, edge) => {
          setTip(null);
          setPopAt(at(e, 240));
          setEditing(edge.data?.skip ? { id: edge.id, source: edge.source, target: edge.target } : null);
          setArrow(edge.data?.skip ? null : { source: edge.source, target: edge.target });
        }}
        onEdgeMouseEnter={(e, edge) => setTip({ text: edge.data?.tip ?? "", ...at(e, 260) })}
        onEdgeMouseLeave={() => setTip(null)}
        onEdgesDelete={(gone) => gone.forEach((e) => e.data?.skip && onRemoveSkip(e.id))}
        onPaneClick={() => {
          setEditing(null);
          setArrow(null);
        }}
        onNodeClick={(_, node) => onSelect(node.id)}
        onNodeDoubleClick={(_, node) => onOpen(node.id)}
      >
        <Background color="var(--canvas-dot)" gap={22} size={1.25} />
        <Controls />
        {nodes.length > 8 && (
          <MiniMap
            pannable
            zoomable
            style={{ background: "#0f1420", border: "1px solid var(--border)" }}
            maskColor="rgba(10, 14, 24, 0.72)"
            nodeColor="#4c8dff"
          />
        )}
      </ReactFlow>
      <div className="canvas-hint dim">
        Click an arrow for its wiring · + adds a layer · drag from a top dot for a skip wire
      </div>
      {arrow && renderPanel(arrow.source, arrow.target, () => setArrow(null))}
      {tip && !editing && (
        <div className="wire-tip" style={{ left: tip.x + 12, top: tip.y + 12 }}>{tip.text}</div>
      )}
      {edited && (
        <SkipEditor
          key={`${edited.id}:${edited.data.skip.alpha}`}
          skip={edited.data.skip}
          style={{ left: popAt.x, top: popAt.y }}
          onSet={(alpha) => onSetSkip(edited.source, edited.target, edited.data.skip.mode, alpha, edited.id)}
          onDelete={() => {
            onRemoveSkip(edited.id);
            setEditing(null);
          }}
          onClose={() => setEditing(null)}
        />
      )}
    </div>
  );
};

const numbers = (text: string) => text.split(/[\s,]+/).filter(Boolean).map(Number);

/** Type an input, see the output, and see which layers fired. */
const Playground: React.FC<{
  modelId: string;
  zoom0: Zoom0Response;
  result: InferResponse | null;
  onResult: (r: InferResponse | null) => void;
  inject: Injection[];
  probe: NeuronRef[];
  notify: Props["notify"];
}> = ({ modelId, zoom0, result, onResult, inject, probe, notify }) => {
  const isText = zoom0.task === "causal_lm";
  const [text, setText] = useState(() =>
    isText ? "The capital of France is" : (zoom0.samples[1] ?? zoom0.samples[0])?.values.join(", ") ?? ""
  );
  const ran = useRef(result !== null);

  const run = async (input: string) => {
    try {
      const body = isText ? { prompt: input } : { values: numbers(input) };
      if (body.values && !body.values.every(Number.isFinite)) throw new Error("Use numbers only, for example 0, 1.");
      onResult(await api.infer(modelId, { ...body, inject, probe }));
      ran.current = true;
    } catch (err) {
      onResult(null);
      notify(err instanceof Error ? err.message : String(err), true);
    }
  };

  // After an edit to the model, show the new result for the same input.
  // When inputs were added or removed, the box grows or shrinks with them.
  const width = zoom0.nodes[0]?.in_features ?? 0;
  const lastWidth = useRef(width);
  useEffect(() => {
    let input = text;
    if (!isText && width !== lastWidth.current) {
      const v = numbers(text);
      input = Array.from({ length: width }, (_, k) => v[k] ?? 0).join(", ");
      setText(input);
    }
    lastWidth.current = width;
    if (ran.current) run(input);
  }, [zoom0]); // eslint-disable-line react-hooks/exhaustive-deps

  // Injecting or reading a neuron runs the current input straight away.
  useEffect(() => {
    if (ran.current || inject.length || probe.length) run(text);
  }, [inject, probe]); // eslint-disable-line react-hooks/exhaustive-deps

  const shape = zoom0.input_shape;
  const isPicture = shape?.length === 3 && shape[0] === 1;

  return (
    <form
      className="playground"
      onSubmit={(e) => {
        e.preventDefault();
        run(text);
      }}
    >
      <strong>Try an input</strong>
      {zoom0.samples.length > 0 && (
        <select
          className="select mono"
          style={{ width: 120 }}
          value=""
          aria-label="Pick a sample input"
          onChange={(e) => {
            const v = zoom0.samples[Number(e.target.value)].values.join(", ");
            setText(v);
            run(v);
          }}
        >
          <option value="">samples…</option>
          {zoom0.samples.map((s, i) => (
            <option key={i} value={i}>
              {s.label}
            </option>
          ))}
        </select>
      )}
      {isPicture && (
        <PixelGrid width={shape![2]} height={shape![1]} values={numbers(text)}
          onChange={(v) => {
            setText(v.join(", "));
            run(v.join(", "));
          }} />
      )}
      <input
        className="input mono playground-input"
        value={text}
        onChange={(e) => setText(e.target.value)}
        aria-label={isText ? "Prompt" : "Input numbers"}
        placeholder={isText ? "Type a prompt" : "Numbers separated by commas"}
      />
      <button className="btn btn-sm btn-primary" type="submit">
        Run
      </button>
      {result?.outputs.map((o, i) => (
        <span key={i} className={`badge ${i === 0 ? "green" : ""}`} title={isText ? "Next token and its probability" : "Predicted class and its probability"}>
          {JSON.stringify(o.label).slice(1, -1)} · {(o.prob * 100).toFixed(1)}%
        </span>
      ))}
      {result?.extra_outputs.map((v, i) => (
        <span key={`x${i}`} className="badge amber" title="Raw value of an output you added. Not part of the prediction.">
          new output {i + 1}: {v}
        </span>
      ))}
      {result?.probes.map((p) => (
        <span key={`${p.layer}:${p.neuron}`} className="badge purple" title="A neuron you are reading (value before the activation function)">
          {p.layer} #{p.neuron}: {p.value}
        </span>
      ))}
      {inject.length > 0 && <span className="badge red" title="Values you are injecting into this run">{inject.length} injected</span>}
    </form>
  );
};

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
  const [hover, setHover] = useState<string>("Hover a square to see its value.");

  const onMove = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const box = e.currentTarget.getBoundingClientRect();
    const r = Math.floor(((e.clientY - box.top) / box.height) * data.heatmap.length);
    const c = Math.floor(((e.clientX - box.left) / box.width) * (data.heatmap[0]?.length ?? 0));
    const v = data.heatmap[r]?.[c];
    if (v === undefined) return;
    const [rs, cs] = data.tile_stride;
    const avg = rs > 1 || cs > 1 ? " (average of this tile)" : "";
    setHover(`out ${r * rs} ← in ${c * cs}: ${v}${avg}`);
  };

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

  return (
    <div style={{ maxWidth: "100%" }}>
      <canvas ref={ref} className="heatmap-canvas" onMouseMove={onMove} />
      <div className="dim mono">{hover}</div>
    </div>
  );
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
  onLoadDemo,
  onSetSkip,
  onRemoveSkip,
  onModelChanged,
  notify,
}) => {
  const [infer, setInfer] = useState<InferResponse | null>(null);
  const [picked, setView] = useState<"blocks" | "layers" | "neurons" | null>(null);
  const isLM = zoom0?.task === "causal_lm";
  const view = picked === "blocks" && !isLM ? "layers" : picked ?? (isLM ? "blocks" : "layers");
  const [inject, setInject] = useState<Injection[]>([]);
  const [probe, setProbe] = useState<NeuronRef[]>([]);
  useEffect(() => {
    setInfer(null);
    setInject([]);
    setProbe([]);
  }, [modelId]);

  // Undo can remove a neuron that was being injected or read; forget it.
  useEffect(() => {
    if (!zoom0) return;
    const exists = (r: NeuronRef) => r.neuron < (zoom0.nodes.find((n) => n.id === r.layer)?.out_features ?? 0);
    setInject((all) => (all.every(exists) ? all : all.filter(exists)));
    setProbe((all) => (all.every(exists) ? all : all.filter(exists)));
  }, [zoom0]);

  const change: ModelChange = async (run, done) => {
    try {
      onModelChanged((await run()).impact_diff);
      notify(done);
    } catch (err) {
      notify(err instanceof Error ? err.message : String(err), true);
    }
  };

  const rfData = useMemo<{ nodes: Node[]; edges: Edge[] }>(() => {
    if (!zoom0) return { nodes: [], edges: [] };
    const positions = layoutLayers(zoom0.nodes.map((n) => n.id));
    const peak = Math.max(1e-8, ...Object.values(infer?.layers ?? {}).map((l) => l.mean_abs));
    const fired = (id: string) => (infer?.layers[id] ? infer.layers[id].mean_abs / peak : 0);

    const nodes: Node[] = zoom0.nodes.map((n, idx) => {
      const isSel = selectedLayer === n.id;
      const act = infer?.layers[n.id];
      const plain = describeLayer(n.id, idx, zoom0.nodes.length);
      const block = blockOf(n.id);
      return {
        id: n.id,
        type: "wf",
        deletable: false,
        position: positions[idx],
        data: {
          label: (
            <div className={`wf-node ${n.is_sliced ? "kind-sliced" : "kind-model"}`}>
              <div className="wf-node-header">
                <strong className="mono">{n.id.replace(/^.*\.(?=[^.]+\.[^.]+$)/, "")}</strong>
                <span className={`badge ${n.is_sliced ? "purple" : "blue"}`} title="Layer type">{n.type}</span>
                {n.inserted && <span className="badge green" title="Added on an arrow. Click a neighbouring arrow to remove it.">added</span>}
              </div>
              <div className="wf-node-body">
                <strong className="wf-node-plain" title={plain.about}>
                  {block === undefined ? "" : `Block ${block} · `}{plain.name}
                </strong>
                <div className="dim mono" title="Numbers coming in → neurons in this layer">
                  {n.in_features} in → {n.out_features} neurons
                  {n.is_sliced ? ` (base ${n.base_out_features})` : ""}
                </div>
                <div className="dim" title="Learned numbers in this layer, and the share that are exactly zero">
                  {n.param_count.toLocaleString()} learned numbers · {(n.sparsity * 100).toFixed(1)}% zero
                </div>
                <div className="row-wrap" style={{ marginTop: 2 }}>
                  <span className="badge green" title="Neurons currently switched on">{n.active_neurons} on</span>
                  {n.soft_muted_neurons > 0 && (
                    <span className="badge amber" title="Neurons muted by a reversible mask">{n.soft_muted_neurons} soft</span>
                  )}
                  {n.hard_zero_neurons > 0 && (
                    <span className="badge red" title="Neurons whose weights are set to zero">{n.hard_zero_neurons} zero</span>
                  )}
                  {n.soft_muted_edges > 0 && (
                    <span className="badge purple" title="Single connections muted">{n.soft_muted_edges}e mute</span>
                  )}
                  {n.precision && n.precision !== "FP32" && (
                    <span className="badge amber" title="Simulated lower number precision">{n.precision}</span>
                  )}
                </div>
                {act && (
                  <div title={`Average strength ${act.mean_abs} for your input. First neurons: ${act.values.slice(0, 16).join(", ")}`}>
                    <div className="dim">fired {act.mean_abs.toFixed(3)}</div>
                    <div className="bar-track" style={{ flex: "none" }}>
                      <div className="bar-fill ok" style={{ width: `${fired(n.id) * 100}%` }} />
                    </div>
                    <LayerPictures maps={act.maps} timeline={act.timeline} />
                  </div>
                )}
              </div>
            </div>
          ),
        },
        style: {
          borderColor: isSel ? "var(--accent)" : n.is_sliced ? "var(--purple)" : "var(--border-strong)",
          borderWidth: isSel ? 1.5 : 1,
          background: isSel ? "var(--node-selected-bg)" : "var(--bg-node)",
          boxShadow: act
            ? `0 0 ${6 + fired(n.id) * 22}px rgba(34, 197, 94, ${0.15 + fired(n.id) * 0.6})`
            : isSel
            ? "var(--node-selected-shadow)"
            : "var(--shadow-node)",
        },
      };
    });

    const edges: Edge[] = zoom0.edges.map((e, i) => {
      const isExtra = e.kind.startsWith("extra_");
      const isActiveEdge = selectedLayer === e.source || selectedLayer === e.target;
      const strokeColor = isExtra
        ? "var(--purple)"
        : infer
        ? "var(--green)"
        : isActiveEdge
        ? "var(--edge-active)"
        : "var(--edge-stroke)";
      const size = zoom0.nodes.find((n) => n.id === e.source)?.out_features ?? 0;
      const seen = infer?.layers[e.source];
      return {
        id: e.id || `e_${i}_${e.source}_${e.target}`,
        deletable: isExtra,
        data: {
          badge: isExtra ? undefined : linkBadge(e.link),
          onInsert:
            isExtra || !modelId || zoom0.nodes.find((n) => n.id === e.target)?.kind !== "linear"
              ? undefined
              : () => change(() => api.insertLayer(modelId, { before: e.target, run_eval: true }), `Added a layer before ${e.target}.`),
          skip: isExtra ? { id: e.id, mode: e.kind.replace("extra_", "") as SkipMode, alpha: e.alpha ?? 0 } : undefined,
          tip:
            `${size.toLocaleString()} numbers from ${e.source} → ${e.target}` +
            (seen
              ? ` · average strength ${seen.mean_abs.toFixed(4)} · first: ${seen.values.slice(0, 4).join(", ")}`
              : " · run an input to see values") +
            (isExtra ? " · click to edit" : ""),
        },
        type: isExtra ? "smoothstep" : "plus",
        source: e.source,
        target: e.target,
        sourceHandle: isExtra ? "skip-out" : "out",
        targetHandle: isExtra ? "skip-in" : "in",
        label: isExtra ? `${e.id} (${e.kind.replace("extra_", "")} α=${e.alpha ?? 0})` : undefined,
        animated: isExtra || isActiveEdge || !!infer,
        markerEnd: { type: MarkerType.ArrowClosed, color: strokeColor, markerUnits: "userSpaceOnUse", width: 18, height: 18 },
        style: {
          stroke: strokeColor,
          strokeWidth: infer && !isExtra ? 1.2 + fired(e.source) * 3.5 : isExtra || isActiveEdge ? 2.2 : 1.6,
          strokeDasharray: isExtra ? "5 4" : e.link?.cut ? "2 6" : undefined,
        },
      };
    });
    return { nodes, edges };
  }, [zoom0, selectedLayer, infer]);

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
        <div className="dim">Load or select a model to see inside it.</div>
        <button className="btn btn-primary" onClick={onLoadDemo} style={{ marginTop: 10 }}>
          Load XOR demo
        </button>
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
          {zoom === 0 && (
            <div className="seg-group">
              {isLM && (
                <button className={`seg-btn ${view === "blocks" ? "active" : ""}`} onClick={() => setView("blocks")}>Blocks</button>
              )}
              <button className={`seg-btn ${view === "layers" ? "active" : ""}`} onClick={() => setView("layers")}>Layers</button>
              <button className={`seg-btn ${view === "neurons" ? "active" : ""}`} onClick={() => setView("neurons")}>Neurons</button>
            </div>
          )}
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
        {zoom === 0 && zoom0 && zoom0.model_id === modelId && (
          <div className="graph-pane">
            {view !== "blocks" && <Playground key={modelId} modelId={modelId} zoom0={zoom0} result={infer} onResult={setInfer} inject={inject} probe={probe} notify={notify} />}
            <div className="graph-area">
              {view === "blocks" ? (
              <BlocksView key={modelId} modelId={modelId} version={zoom0} change={change} notify={notify} />
              ) : view === "neurons" ? (
              <NeuronView
                key={modelId}
                modelId={modelId}
                zoom0={zoom0}
                infer={infer}
                inject={inject}
                probe={probe}
                onInject={setInject}
                onProbe={setProbe}
                change={change}
              />
              ) : (
              <Graph
                key={`${modelId}:${zoom0.nodes.map((n) => n.id).join()}`} // a new layout when layers are added or removed
                nodes={rfData.nodes}
                edges={rfData.edges}
                onSelect={onSelectLayer}
                outSizes={Object.fromEntries(zoom0.nodes.map((n) => [n.id, n.out_features]))}
                onSetSkip={onSetSkip}
                onRemoveSkip={onRemoveSkip}
                renderPanel={(source, target, close) => (
                  <ArrowPanel
                    key={`${source}>${target}`}
                    modelId={modelId}
                    source={source}
                    target={target}
                    zoom0={zoom0}
                    output={infer?.outputs[0] ? `${JSON.stringify(infer.outputs[0].label).slice(1, -1)} · ${(infer.outputs[0].prob * 100).toFixed(1)}%` : null}
                    change={change}
                    onClose={close}
                  />
                )}
                onOpen={(id) => {
                  onSelectLayer(id);
                  onZoomChange(1);
                }}
              />
              )}
            </div>
          </div>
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
                          title="Bias: added to this neuron before activation. Click to edit."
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
                              title={`Weight from input ${inIdx} to neuron ${n.index}. Click to edit.`}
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
