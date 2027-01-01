import React, { useEffect, useMemo, useRef, useState } from "react";
import ReactFlow, {
  Background,
  BaseEdge,
  Controls,
  EdgeLabelRenderer,
  getBezierPath,
  MarkerType,
  Position,
  type Connection,
  type Edge,
  type EdgeProps,
  type Node,
  type OnConnectStartParams,
  type ReactFlowInstance,
} from "reactflow";
import { useInteractiveGraph } from "./flowHooks";
import { api } from "../api";
import type {
  AggMode,
  GraphCascadeEvalResponse,
  GraphCompatibilityResponse,
  GraphNodeDef,
  GraphNodeKind,
  GraphRunResponse,
  LoadedModelSummary,
  ModelGraphDef,
  NodeOutput,
} from "../types";

interface Props {
  models: LoadedModelSummary[];
  graphs: ModelGraphDef[];
  activeGraphId: string;
  onActiveGraphChange: (id: string) => void;
  onGraphsUpdated: () => Promise<void>;
  onModelsUpdated: () => Promise<void>;
  onCascadeResult: (res: GraphCascadeEvalResponse) => void;
  onOpenModel: (modelId: string) => void;
  notify: (msg: string, isError?: boolean) => void;
}

type XY = { x: number; y: number };

function describeOutput(o: NodeOutput, count: number): string {
  if (o.type === "text") return o.value ?? "";
  const size = o.shape?.reduce((a, b) => a * b, 1) ?? 0;
  const values = (o.values ?? []).slice(0, count).map((v) => v.toFixed(3)).join(", ");
  return `[${o.shape?.join("×")}] ${values}${size > count ? ", …" : ""}`;
}

/** Where the add-node menu is, and what the new node should be wired to. */
interface Menu {
  screen: XY;
  flow: XY;
  from?: { id: string; backwards: boolean };
  edgeId?: string;
}

interface NewNode {
  kind: GraphNodeKind;
  model_id?: string;
}

// ponytail: positions live in this browser only; put them in the graph definition if layouts need to travel
const posKey = (graphId: string) => `wb_graph_pos_${graphId}`;
function loadPositions(graphId: string): Record<string, XY> {
  try {
    return JSON.parse(localStorage.getItem(posKey(graphId)) ?? "{}");
  } catch {
    return {};
  }
}
function savePositions(graphId: string, positions: Record<string, XY>) {
  localStorage.setItem(posKey(graphId), JSON.stringify(positions));
}

/** Columns by distance from the inputs, following forward arrows. */
function tidyLayout(g: ModelGraphDef): Record<string, XY> {
  const depth: Record<string, number> = Object.fromEntries(g.nodes.map((n) => [n.id, 0]));
  // one pass per node is enough for any acyclic path, and still ends if there is a loop
  for (let i = 0; i < g.nodes.length; i++) {
    for (const e of g.edges) {
      if (!e.is_feedback) depth[e.target] = Math.max(depth[e.target], Math.min(depth[e.source] + 1, g.nodes.length));
    }
  }
  const rows: Record<number, number> = {};
  return Object.fromEntries(
    g.nodes.map((n) => {
      const row = (rows[depth[n.id]] = (rows[depth[n.id]] ?? -1) + 1);
      return [n.id, { x: 60 + depth[n.id] * 260, y: 60 + row * 130 }];
    })
  );
}

/** An arrow with a "+" in the middle that inserts a node. */
const PlusEdge: React.FC<EdgeProps> = (p) => {
  const [path, x, y] = getBezierPath(p);
  return (
    <>
      <BaseEdge path={path} markerEnd={p.markerEnd} style={p.style} />
      <EdgeLabelRenderer>
        <div className="edge-plus nodrag nopan" style={{ transform: `translate(-50%, -50%) translate(${x}px, ${y}px)` }}>
          {p.data?.feedback && <span className="badge amber">feedback</span>}
          {p.data?.badge && <span className="badge amber">{p.data.badge}</span>}
          {p.data?.onInsert && (
            <button title="Insert a node here" aria-label="Insert a node on this arrow"
              onClick={(e) => p.data.onInsert(p.id, { x, y }, e)}>
              +
            </button>
          )}
        </div>
      </EdgeLabelRenderer>
    </>
  );
};
export const edgeTypes = { plus: PlusEdge };

const DagGraph: React.FC<{
  nodes: Node[];
  edges: Edge[];
  editable: boolean;
  models: LoadedModelSummary[];
  onConnect: (c: Connection) => void;
  onReconnect: (edgeId: string, c: Connection) => void;
  onRemove: (nodeIds: string[], edgeIds: string[]) => void;
  onAdd: (node: NewNode, menu: Menu) => void;
  onMoved: (positions: Record<string, XY>) => void;
  onOpen: (id: string) => void;
}> = ({ nodes, edges, editable, models, onConnect, onReconnect, onRemove, onAdd, onMoved, onOpen }) => {
  const [menu, setMenu] = useState<Menu | null>(null);
  const wrap = useRef<HTMLDivElement>(null);
  const flowRef = useRef<ReactFlowInstance | null>(null);
  const drag = useRef<OnConnectStartParams | null>(null);
  const connected = useRef(false);
  const updating = useRef(false);
  const [tip, setTip] = useState<{ text: string; x: number; y: number } | null>(null);
  const justOpened = useRef(false);

  const spot = (e: { clientX: number; clientY: number }) => {
    const box = wrap.current!.getBoundingClientRect();
    return {
      x: Math.max(4, Math.min(e.clientX - box.left, box.width - 200)),
      y: Math.max(4, Math.min(e.clientY - box.top, box.height - 230)),
    };
  };

  const withPlus = useMemo(
    () =>
      edges.map((e) => ({
        ...e,
        type: "plus",
        data: {
          ...e.data,
          onInsert: editable
            ? (edgeId: string, at: XY, ev: React.MouseEvent) => setMenu({ edgeId, flow: at, screen: spot(ev) })
            : undefined,
        },
      })),
    [edges, editable]
  );
  const flow = useInteractiveGraph(nodes, withPlus);

  useEffect(() => {
    const close = (e: KeyboardEvent) => e.key === "Escape" && setMenu(null);
    window.addEventListener("keydown", close);
    return () => window.removeEventListener("keydown", close);
  }, []);

  const choices: Array<NewNode & { label: string }> = [
    ...models.map((m) => ({ kind: "model" as const, model_id: m.model_id, label: `Model: ${m.model_id}` })),
    { kind: "aggregator", label: "Aggregator" },
    ...(menu?.edgeId ? [] : menu?.from?.backwards
      ? [{ kind: "input" as const, label: "Input" }]
      : [{ kind: "output" as const, label: "Output" }]),
  ];

  return (
    <div ref={wrap} className="wire-wrap">
      <ReactFlow
        {...flow}
        edgeTypes={edgeTypes}
        fitView
        fitViewOptions={{ maxZoom: 1.2 }}
        minZoom={0.1}
        nodesConnectable={editable}
        edgesUpdatable={editable}
        deleteKeyCode={editable ? ["Delete", "Backspace"] : null}
        onInit={(instance) => (flowRef.current = instance)}
        onConnectStart={(_, params) => {
          setMenu(null);
          drag.current = params;
          connected.current = false;
        }}
        onConnect={(c) => {
          connected.current = true;
          onConnect(c);
        }}
        onConnectEnd={(e) => {
          // released on empty canvas: offer to create the node there
          const from = drag.current;
          if (connected.current || updating.current || !editable || !from?.nodeId) return;
          if (!("clientX" in e) || !(e.target as Element).classList.contains("react-flow__pane")) return;
          // the browser follows this release with a click on the canvas; don't let it close the menu
          justOpened.current = true;
          setTimeout(() => (justOpened.current = false));
          setMenu({
            screen: spot(e),
            flow: flowRef.current!.screenToFlowPosition({ x: e.clientX, y: e.clientY }),
            from: { id: from.nodeId, backwards: from.handleType === "target" },
          });
        }}
        onEdgeUpdateStart={() => (updating.current = true)}
        onEdgeUpdate={(edge, c) => onReconnect(edge.id, c)}
        onEdgeUpdateEnd={() => (updating.current = false)}
        onNodeDragStop={() =>
          onMoved(Object.fromEntries(flowRef.current!.getNodes().map((n) => [n.id, n.position])))
        }
        onPaneClick={() => !justOpened.current && setMenu(null)}
        onEdgeMouseEnter={(e, edge) => edge.data?.tip && setTip({ text: edge.data.tip, ...spot(e) })}
        onEdgeMouseLeave={() => setTip(null)}
        onNodesDelete={(ns) => onRemove(ns.map((n) => n.id), [])}
        onEdgesDelete={(es) => onRemove([], es.map((e) => e.id))}
        onNodeDoubleClick={(_, node) => onOpen(node.id)}
      >
        <Background color="var(--canvas-dot)" gap={22} size={1.25} />
        <Controls />
      </ReactFlow>
      {tip && !menu && (
        <div className="wire-tip" style={{ left: tip.x + 12, top: tip.y + 12 }}>{tip.text}</div>
      )}
      {menu && (
        <div className="wire-pop add-menu" style={{ left: menu.screen.x, top: menu.screen.y }} role="menu">
          <strong>{menu.edgeId ? "Insert here" : "Add a node"}</strong>
          {choices.map((c) => (
            <button key={c.label} role="menuitem" className="btn btn-sm"
              onClick={() => {
                onAdd({ kind: c.kind, model_id: c.model_id }, menu);
                setMenu(null);
              }}>
              {c.label}
            </button>
          ))}
        </div>
      )}
    </div>
  );
};

export const MultiModelCanvas: React.FC<Props> = ({
  models,
  graphs,
  activeGraphId,
  onActiveGraphChange,
  onGraphsUpdated,
  onModelsUpdated,
  onCascadeResult,
  onOpenModel,
  notify,
}) => {
  const [collapseGroups, setCollapseGroups] = useState(false);
  const [inputsJson, setInputsJson] = useState('{"in1": [1.0, 0.0]}');
  const [dirtyIds, setDirtyIds] = useState("");
  const [newGraphId, setNewGraphId] = useState(activeGraphId || "");
  useEffect(() => {
    setNewGraphId(activeGraphId || "");
  }, [activeGraphId]);
  const [nodeId, setNodeId] = useState("");
  const [nodeKind, setNodeKind] = useState<GraphNodeKind>("model");
  const [nodeModelId, setNodeModelId] = useState("");
  const [nodeAgg, setNodeAgg] = useState<AggMode>("mean");
  const [nodeGroup, setNodeGroup] = useState("");
  const [edgeFeedback, setEdgeFeedback] = useState(false);
  const [compat, setCompat] = useState<GraphCompatibilityResponse | null>(null);
  const [lastRun, setLastRun] = useState<GraphRunResponse | null>(null);
  const [draft, setDraft] = useState<ModelGraphDef | null>(null);
  const [layoutVersion, setLayoutVersion] = useState(0);
  const history = useRef<ModelGraphDef[]>([]);
  const sameTick = useRef(false);
  const latest = useRef<ModelGraphDef | null>(null);

  const currentGraph: ModelGraphDef | null = useMemo(() => {
    if (draft && draft.graph_id === activeGraphId) return draft;
    return graphs.find((g) => g.graph_id === activeGraphId) ?? null;
  }, [draft, graphs, activeGraphId]);

  const parseInputsSafe = (): Record<string, unknown> | null => {
    try {
      const parsed = JSON.parse(inputsJson);
      if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
        notify("Graph inputs JSON must be an object mapping input_node_id -> value.", true);
        return null;
      }
      return parsed as Record<string, unknown>;
    } catch (err) {
      notify(
        `Invalid Graph Inputs JSON: ${err instanceof Error ? err.message : String(err)}`,
        true
      );
      return null;
    }
  };

  const loadDemo3Model = async () => {
    try {
      const existingIds = new Set(models.map((m) => m.model_id));
      for (const mid of ["xor_a", "xor_b", "xor_c"]) {
        if (!existingIds.has(mid)) {
          await api.loadModel({ model_key: "xor_mlp", source_type: "builtin", model_id: mid, device: "cpu" });
        }
      }
      await onModelsUpdated();

      const demo: ModelGraphDef = {
        graph_id: "ens3",
        max_loop_iters: 1,
        max_gpu_models: 1,
        nodes: [
          { id: "in1", kind: "input" },
          { id: "m_a", kind: "model", model_id: "xor_a", group: "ensemble" },
          { id: "m_b", kind: "model", model_id: "xor_b", group: "ensemble" },
          { id: "m_c", kind: "model", model_id: "xor_c", group: "ensemble" },
          { id: "agg", kind: "aggregator", agg_mode: "mean" },
          { id: "out1", kind: "output" },
        ],
        edges: [
          { id: "e1", source: "in1", target: "m_a" },
          { id: "e2", source: "in1", target: "m_b" },
          { id: "e3", source: "in1", target: "m_c" },
          { id: "e4", source: "m_a", target: "agg" },
          { id: "e5", source: "m_b", target: "agg" },
          { id: "e6", source: "m_c", target: "agg" },
          { id: "e7", source: "agg", target: "out1" },
        ],
      };
      await api.saveGraph(demo);
      history.current = [];
      setDraft(null);
      onActiveGraphChange("ens3");
      await onGraphsUpdated();
      notify("Loaded 3-model ensemble demo (ens3: xor_a, xor_b, xor_c -> mean -> out1).");
    } catch (err) {
      notify(err instanceof Error ? err.message : String(err), true);
    }
  };

  latest.current = currentGraph;

  /** Every edit goes through here so it can be undone. */
  const mutate = (change: (g: ModelGraphDef) => void) => {
    const base = latest.current ?? {
      graph_id: newGraphId.trim() || "custom_graph",
      max_loop_iters: 1,
      max_gpu_models: 1,
      nodes: [],
      edges: [],
    };
    const g = structuredClone(base);
    change(g);
    // deleting a node fires two callbacks in the same tick: that is one undo step
    if (!sameTick.current) {
      history.current.push(base);
      sameTick.current = true;
      queueMicrotask(() => (sameTick.current = false));
    }
    latest.current = g;
    setDraft(g);
    if (g.graph_id !== activeGraphId) onActiveGraphChange(g.graph_id);
  };

  const undoEdit = () => {
    const prev = history.current.pop();
    if (!prev || prev.graph_id !== activeGraphId) return;
    const saved = graphs.find((x) => x.graph_id === prev.graph_id);
    setDraft(JSON.stringify(saved) === JSON.stringify(prev) ? null : prev);
  };

  const undoRef = useRef(undoEdit);
  undoRef.current = undoEdit;
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const typing = (e.target as HTMLElement).closest?.("input, textarea, select");
      if ((e.ctrlKey || e.metaKey) && !e.shiftKey && e.key.toLowerCase() === "z" && !typing) {
        e.preventDefault();
        undoRef.current();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  const addNode = () => {
    const id = nodeId.trim();
    if (!id) return;
    const n: GraphNodeDef = {
      id,
      kind: nodeKind,
      model_id: nodeKind === "model" ? nodeModelId || models[0]?.model_id || null : null,
      agg_mode: nodeKind === "aggregator" ? nodeAgg : "passthrough",
      group: nodeGroup.trim() || null,
    };
    mutate((g) => {
      g.nodes = [...g.nodes.filter((x) => x.id !== n.id), n];
    });
    setNodeId("");
  };

  const newEdge = (source: string, target: string, is_feedback: boolean) => ({
    id: `e_${Math.random().toString(36).slice(2, 9)}`,
    source,
    target,
    is_feedback,
  });

  const addEdge = ({ source, target }: Connection) => {
    if (!source || !target) return;
    mutate((g) => {
      g.edges = [...g.edges, newEdge(source, target, edgeFeedback)];
    });
  };

  const reconnect = (edgeId: string, { source, target }: Connection) => {
    if (!source || !target) return;
    mutate((g) => {
      g.edges = g.edges.map((e) => (e.id === edgeId ? { ...e, source, target } : e));
    });
  };

  const addFromMenu = (node: NewNode, menu: Menu) => {
    const taken = new Set(currentGraph?.nodes.map((n) => n.id));
    const stem =
      node.kind === "model" ? `m_${node.model_id}` : { aggregator: "agg", input: "in", output: "out" }[node.kind];
    let id = stem;
    for (let i = 2; taken.has(id); i++) id = `${stem}${i}`;
    if (currentGraph) {
      savePositions(currentGraph.graph_id, {
        ...loadPositions(currentGraph.graph_id),
        [id]: { x: menu.flow.x - (menu.from?.backwards ? 190 : menu.edgeId ? 96 : 0), y: menu.flow.y - 30 },
      });
    }
    mutate((g) => {
      g.nodes.push({ id, kind: node.kind, model_id: node.model_id ?? null, agg_mode: node.kind === "aggregator" ? "mean" : "passthrough", group: null });
      const old = g.edges.find((e) => e.id === menu.edgeId);
      if (old) {
        g.edges = g.edges.filter((e) => e !== old);
        g.edges.push(newEdge(old.source, id, false), newEdge(id, old.target, Boolean(old.is_feedback)));
      } else if (menu.from) {
        const [source, target] = menu.from.backwards ? [id, menu.from.id] : [menu.from.id, id];
        g.edges.push(newEdge(source, target, edgeFeedback));
      }
    });
  };

  const tidy = () => {
    if (!currentGraph) return;
    savePositions(currentGraph.graph_id, tidyLayout(currentGraph));
    setLayoutVersion((v) => v + 1);
  };

  const remove = (nodeIds: string[], edgeIds: string[]) =>
    mutate((g) => {
      g.nodes = g.nodes.filter((n) => !nodeIds.includes(n.id));
      g.edges = g.edges.filter(
        (e) => !edgeIds.includes(e.id) && !nodeIds.includes(e.source) && !nodeIds.includes(e.target)
      );
    });

  const saveDraft = async () => {
    if (!currentGraph) return;
    try {
      const res = await api.saveGraph(currentGraph);
      history.current = [];
      setDraft(null);
      await onGraphsUpdated();
      notify(`Saved graph '${res.graph_id}' (${res.model_count} model(s), ${res.edge_count} edge(s)).`);
    } catch (err) {
      notify(err instanceof Error ? err.message : String(err), true);
    }
  };

  // Old results would be misleading once the graph is different.
  const shape = JSON.stringify(currentGraph);
  useEffect(() => setLastRun(null), [shape]);

  /** The server runs the saved graph, so unsaved edits would be silently left out. */
  const unsaved = () => {
    if (draft?.graph_id !== activeGraphId) return false;
    notify("Save the draft first: runs use the saved graph.", true);
    return true;
  };

  const runCompat = async () => {
    if (!activeGraphId) return;
    try {
      const r = await api.graphCompatibility(activeGraphId);
      setCompat(r);
      notify(`Compatibility scan complete: ${r.mergeable_clusters.length} mergeable cluster(s).`);
    } catch (err) {
      notify(err instanceof Error ? err.message : String(err), true);
    }
  };

  const runGraphNow = async () => {
    if (!activeGraphId || unsaved()) return;
    const parsed = parseInputsSafe();
    if (!parsed) return;
    const dirtyList = dirtyIds
      .split(",")
      .map((s) => s.trim())
      .filter(Boolean);
    try {
      const r = await api.runGraph(activeGraphId, {
        inputs: parsed,
        edited_model_ids: dirtyList.length > 0 ? dirtyList : undefined,
      });
      setLastRun(r);
      notify(
        `Ran ${r.executed_nodes.length} node(s), reused ${r.reused_cached_nodes.length} cached.`
      );
    } catch (err) {
      notify(err instanceof Error ? err.message : String(err), true);
    }
  };

  const runCascadeEval = async () => {
    if (!activeGraphId || unsaved()) return;
    const parsed = parseInputsSafe();
    if (!parsed) return;
    try {
      const r = await api.evalGraph(activeGraphId, { inputs: parsed });
      onCascadeResult(r);
      notify(r.summary);
    } catch (err) {
      notify(err instanceof Error ? err.message : String(err), true);
    }
  };

  const rfData = useMemo<{ nodes: Node[]; edges: Edge[] }>(() => {
    if (!currentGraph) return { nodes: [], edges: [] };

    if (collapseGroups) {
      const mapId = (nid: string) => {
        const n = currentGraph.nodes.find((x) => x.id === nid);
        return n?.group ? `group:${n.group}` : nid;
      };
      const seen = new Map<string, Node>();
      let col = 0;
      for (const n of currentGraph.nodes) {
        const key = mapId(n.id);
        if (seen.has(key)) continue;
        const isGroup = key.startsWith("group:");
        const members = isGroup
          ? currentGraph.nodes.filter((x) => x.group === n.group).map((x) => x.id)
          : [];
        seen.set(key, {
          id: key,
          sourcePosition: Position.Right,
          targetPosition: Position.Left,
          position: { x: 80 + col * 240, y: 120 },
          data: {
            label: isGroup ? (
              <div className="wf-node kind-aggregator">
                <div className="wf-node-header">
                  <strong className="mono">{n.group}</strong>
                  <span className="badge purple">MACRO ({members.length})</span>
                </div>
                <div className="wf-node-body">
                  <div className="dim mono">{members.join(", ")}</div>
                </div>
              </div>
            ) : (
              <div className={`wf-node kind-${n.kind}`}>
                <div className="wf-node-header">
                  <strong className="mono">{n.id}</strong>
                  <span className={`badge ${n.kind === "input" ? "green" : n.kind === "output" ? "amber" : "blue"}`}>
                    {n.kind}
                  </span>
                </div>
              </div>
            ),
          },
          style: { borderColor: isGroup ? "var(--purple)" : "var(--border-strong)" },
        });
        col++;
      }
      const edges: Edge[] = [];
      const edgeKeys = new Set<string>();
      for (const e of currentGraph.edges) {
        const s = mapId(e.source);
        const t = mapId(e.target);
        if (s === t) continue;
        const ek = `${s}->${t}:${e.is_feedback ? "fb" : "fwd"}`;
        if (edgeKeys.has(ek)) continue;
        edgeKeys.add(ek);
        edges.push({
          id: ek,
          source: s,
          target: t,
          animated: Boolean(e.is_feedback),
          markerEnd: { type: MarkerType.ArrowClosed, color: e.is_feedback ? "var(--amber)" : "var(--edge-stroke)" },
          style: { stroke: e.is_feedback ? "var(--amber)" : "var(--edge-stroke)", strokeWidth: 1.8 },
        });
      }
      return { nodes: Array.from(seen.values()), edges };
    }

    const kindCol: Record<GraphNodeKind, number> = {
      input: 0,
      model: 1,
      aggregator: 2,
      output: 3,
    };
    const colRows: Record<number, number> = {};
    const placed = loadPositions(currentGraph.graph_id);
    const nodes: Node[] = currentGraph.nodes.map((n) => {
      const c = kindCol[n.kind];
      const r = colRows[c] ?? 0;
      colRows[c] = r + 1;
      const badgeClass =
        n.kind === "model"
          ? "blue"
          : n.kind === "aggregator"
          ? "purple"
          : n.kind === "input"
          ? "green"
          : "amber";
      return {
        id: n.id,
        type: n.kind === "input" || n.kind === "output" ? n.kind : "default",
        sourcePosition: Position.Right,
        targetPosition: Position.Left,
        position: placed[n.id] ?? { x: 60 + c * 255, y: 60 + r * 124 },
        data: {
          label: (
            <div className={`wf-node kind-${n.kind}`}>
              <div className="wf-node-header">
                <strong className="mono">{n.id}</strong>
                <span className={`badge ${badgeClass}`}>{n.kind}</span>
              </div>
              <div className="wf-node-body">
                {n.model_id && <div className="mono dim">model: {n.model_id}</div>}
                {n.kind === "aggregator" && <div className="mono dim">mode: {n.agg_mode}</div>}
                {n.kind === "input" && <div className="dim">entry tensor</div>}
                {n.kind === "output" && <div className="dim">graph output</div>}
                {lastRun?.node_outputs[n.id] && (
                  <div className="node-value mono" title={describeOutput(lastRun.node_outputs[n.id], 8)}>
                    {describeOutput(lastRun.node_outputs[n.id], 2)}
                  </div>
                )}
                {n.group && (
                  <div className="row-wrap">
                    <span className="badge purple">group: {n.group}</span>
                  </div>
                )}
              </div>
            </div>
          ),
        },
        style: { borderColor: "var(--border-strong)" },
      };
    });
    const edges: Edge[] = currentGraph.edges.map((e) => ({
      id: e.id,
      source: e.source,
      target: e.target,
      animated: Boolean(e.is_feedback),
      data: {
        feedback: Boolean(e.is_feedback),
        tip: lastRun?.node_outputs[e.source]
          ? `${e.source} → ${e.target}: ${describeOutput(lastRun.node_outputs[e.source], 8)}`
          : `${e.source} → ${e.target} · run the graph to see values`,
      },
      markerEnd: { type: MarkerType.ArrowClosed, color: e.is_feedback ? "var(--amber)" : "var(--edge-stroke)" },
      style: {
        stroke: e.is_feedback ? "var(--amber)" : "var(--edge-stroke)",
        strokeWidth: 1.6,
        strokeDasharray: e.is_feedback ? "5 3" : undefined,
      },
    }));
    return { nodes, edges };
  }, [currentGraph, collapseGroups, layoutVersion, lastRun]); // layoutVersion: Tidy up rewrote the saved positions

  return (
    <div className="center-stage canvas-transparent">
      <div className="zoom-bar">
        <div className="row-wrap">
          <select
            className="select mono"
            style={{ minWidth: 165, width: "auto" }}
            value={activeGraphId}
            onChange={(e) => {
              history.current = [];
              setDraft(null);
              setNewGraphId(e.target.value);
              onActiveGraphChange(e.target.value);
            }}
          >
            {graphs.length === 0 && <option value="">(no graphs)</option>}
            {graphs.map((g) => (
              <option key={g.graph_id} value={g.graph_id}>
                {g.graph_id} ({g.nodes.filter((n) => n.kind === "model").length}m)
              </option>
            ))}
          </select>
          {activeGraphId && (
            <button
              className="btn btn-sm btn-danger"
              title={`Delete graph '${activeGraphId}'`}
              onClick={async () => {
                try {
                  await api.deleteGraph(activeGraphId);
                  setLastRun(null);
                  setCompat(null);
                  await onGraphsUpdated();
                  notify(`Deleted graph '${activeGraphId}'.`);
                } catch (err) {
                  notify(err instanceof Error ? err.message : String(err), true);
                }
              }}
            >
              Delete
            </button>
          )}
          <button className="btn btn-sm btn-primary" onClick={loadDemo3Model}>
            Load 3-Model Demo
          </button>
          <button
            className={`btn btn-sm ${collapseGroups ? "btn-warn" : ""}`}
            onClick={() => setCollapseGroups((v) => !v)}
          >
            {collapseGroups ? "Expand Macro-Groups" : "Collapse Macro-Groups"}
          </button>
          <button className="btn btn-sm" onClick={tidy} disabled={collapseGroups} title="Arrange nodes left to right">
            Tidy up
          </button>
          <button className="btn btn-sm" onClick={undoEdit} title="Undo the last graph edit (Ctrl+Z)">
            Undo edit
          </button>
          <button className="btn btn-sm" onClick={runCompat}>Scan Compatibility</button>
          <button className="btn btn-sm btn-primary" onClick={runGraphNow}>Run Graph</button>
          <button className="btn btn-sm btn-warn" onClick={runCascadeEval}>Cascade Diff</button>
        </div>
        {draft && (
          <button className="btn btn-sm btn-primary" onClick={saveDraft}>
            Save Draft ({draft.graph_id})
          </button>
        )}
      </div>

      {/* Interactive DAG Editor Controls */}
      <div className="graph-subbar">
        <input className="input mono" style={{ width: 85 }} placeholder="graph_id" value={newGraphId} onChange={(e) => setNewGraphId(e.target.value)} />
        <input className="input mono" style={{ width: 85 }} placeholder="node_id" value={nodeId} onChange={(e) => setNodeId(e.target.value)} />
        <select className="select" style={{ width: 100 }} value={nodeKind} onChange={(e) => setNodeKind(e.target.value as GraphNodeKind)}>
          <option value="model">model</option>
          <option value="input">input</option>
          <option value="aggregator">aggregator</option>
          <option value="output">output</option>
        </select>
        {nodeKind === "model" && (
          <select className="select mono" style={{ width: 95 }} value={nodeModelId} onChange={(e) => setNodeModelId(e.target.value)}>
            <option value="">model...</option>
            {models.map((m) => (
              <option key={m.model_id} value={m.model_id}>{m.model_id}</option>
            ))}
          </select>
        )}
        {nodeKind === "aggregator" && (
          <select className="select" style={{ width: 105 }} value={nodeAgg} onChange={(e) => setNodeAgg(e.target.value as AggMode)}>
            <option value="mean">mean</option>
            <option value="concat">concat</option>
            <option value="weighted_sum">weighted_sum</option>
            <option value="passthrough">passthrough</option>
          </select>
        )}
        <input className="input mono" style={{ width: 85 }} placeholder="group?" value={nodeGroup} onChange={(e) => setNodeGroup(e.target.value)} />
        <button className="btn btn-sm" onClick={addNode}>+ Node</button>

        <span className="dim">|</span>
        <span className="dim">Drag between nodes to connect, or onto empty space to add one. + inserts, Delete removes.</span>
        <label className="row dim" title="New arrows loop back and run as a bounded feedback loop">
          <input type="checkbox" checked={edgeFeedback} onChange={(e) => setEdgeFeedback(e.target.checked)} />
          feedback arrows
        </label>
      </div>

      <div className="graph-subbar">
        <span className="dim">Inputs JSON:</span>
        <input
          className="input mono"
          style={{ flex: 1 }}
          value={inputsJson}
          onChange={(e) => setInputsJson(e.target.value)}
        />
        <span className="dim">dirty model IDs:</span>
        <input
          className="input mono"
          style={{ width: 140 }}
          placeholder="e.g. xor_a"
          value={dirtyIds}
          onChange={(e) => setDirtyIds(e.target.value)}
        />
      </div>

      <div className="canvas-body" style={{ display: "grid", gridTemplateColumns: compat || lastRun ? "minmax(0, 1fr) 290px" : "1fr" }}>
        <div style={{ position: "relative", minHeight: 0, minWidth: 0, height: "100%", overflow: "hidden" }}>
          {currentGraph ? (
            <DagGraph
              key={`${currentGraph.graph_id}-${collapseGroups}-${layoutVersion}-${Boolean(compat || lastRun)}`}
              nodes={rfData.nodes}
              edges={rfData.edges}
              editable={!collapseGroups}
              models={models}
              onConnect={addEdge}
              onReconnect={reconnect}
              onAdd={addFromMenu}
              onMoved={(positions) => {
                if (!collapseGroups) savePositions(currentGraph.graph_id, positions);
              }}
              onRemove={remove}
              onOpen={(id) => {
                const found = currentGraph.nodes.find((x) => x.id === id);
                if (found?.model_id) onOpenModel(found.model_id);
              }}
            />
          ) : (
            <div style={{ display: "flex", height: "100%", alignItems: "center", justifyContent: "center" }} className="dim">
              Click "Load 3-Model Demo" or add nodes above to build an N-model DAG.
            </div>
          )}
        </div>

        {(compat || lastRun) && (
          <div style={{ borderLeft: "1px solid var(--border)", padding: 10, overflowY: "auto", display: "flex", flexDirection: "column", gap: 10, background: "var(--bg-panel)" }}>
            {lastRun && (
              <div className="card">
                <div className="card-title">Last Graph Run</div>
                <div className="dim mono">executed: [{lastRun.executed_nodes.join(", ")}]</div>
                <div className="dim mono">reused cache: [{lastRun.reused_cached_nodes.join(", ")}]</div>
                <pre className="mono" style={{ margin: 0, fontSize: 10, color: "var(--accent-text)", overflow: "auto" }}>
                  {JSON.stringify(lastRun.outputs, null, 2)}
                </pre>
              </div>
            )}
            {compat && (
              <div className="card">
                <div className="card-title">Compatibility Scan</div>
                <div className="dim">
                  {compat.model_count} models · ~{compat.estimated_total_memory_mb} MB est. · GPU budget {compat.max_gpu_models_budget}
                </div>
                {compat.mergeable_clusters.map((c) => (
                  <div key={c.arch_family} className="dim mono">
                    Cluster {c.arch_family}: [{c.model_ids.join(", ")}]
                    <div className="row-wrap" style={{ marginTop: 3 }}>
                      {c.recommended_strategies.map((s) => (
                        <span key={s} className="badge green">{s}</span>
                      ))}
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
};
