import React, { useMemo, useState } from "react";
import ReactFlow, {
  Background,
  Controls,
  MarkerType,
  Position,
  type Connection,
  type Edge,
  type Node,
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

const DagGraph: React.FC<{
  nodes: Node[];
  edges: Edge[];
  editable: boolean;
  onConnect: (c: Connection) => void;
  onRemove: (nodeIds: string[], edgeIds: string[]) => void;
  onOpen: (id: string) => void;
}> = ({ nodes, edges, editable, onConnect, onRemove, onOpen }) => {
  const flow = useInteractiveGraph(nodes, edges);
  return (
    <ReactFlow
      {...flow}
      fitView
      fitViewOptions={{ maxZoom: 1.2 }}
      minZoom={0.1}
      nodesConnectable={editable}
      deleteKeyCode={editable ? ["Delete", "Backspace"] : null}
      onConnect={onConnect}
      onNodesDelete={(ns) => onRemove(ns.map((n) => n.id), [])}
      onEdgesDelete={(es) => onRemove([], es.map((e) => e.id))}
      onNodeDoubleClick={(_, node) => onOpen(node.id)}
    >
      <Background color="var(--canvas-dot)" gap={22} size={1.25} />
      <Controls />
    </ReactFlow>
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
  const [newGraphId, setNewGraphId] = useState("ens3");
  const [nodeId, setNodeId] = useState("");
  const [nodeKind, setNodeKind] = useState<GraphNodeKind>("model");
  const [nodeModelId, setNodeModelId] = useState("");
  const [nodeAgg, setNodeAgg] = useState<AggMode>("mean");
  const [nodeGroup, setNodeGroup] = useState("");
  const [edgeFeedback, setEdgeFeedback] = useState(false);
  const [compat, setCompat] = useState<GraphCompatibilityResponse | null>(null);
  const [lastRun, setLastRun] = useState<GraphRunResponse | null>(null);
  const [draft, setDraft] = useState<ModelGraphDef | null>(null);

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
      setDraft(null);
      onActiveGraphChange("ens3");
      await onGraphsUpdated();
      notify("Loaded 3-model ensemble demo (ens3: xor_a, xor_b, xor_c -> mean -> out1).");
    } catch (err) {
      notify(err instanceof Error ? err.message : String(err), true);
    }
  };

  const ensureDraft = (): ModelGraphDef => {
    if (currentGraph) return structuredClone(currentGraph);
    return {
      graph_id: (newGraphId.trim() || "custom_graph"),
      max_loop_iters: 1,
      max_gpu_models: 1,
      nodes: [],
      edges: [],
    };
  };

  const addNode = () => {
    if (!nodeId.trim()) return;
    const g = ensureDraft();
    const n: GraphNodeDef = {
      id: nodeId.trim(),
      kind: nodeKind,
      model_id: nodeKind === "model" ? nodeModelId || models[0]?.model_id || null : null,
      agg_mode: nodeKind === "aggregator" ? nodeAgg : "passthrough",
      group: nodeGroup.trim() || null,
    };
    g.nodes = [...g.nodes.filter((x) => x.id !== n.id), n];
    onActiveGraphChange(g.graph_id);
    setDraft(g);
    setNodeId("");
  };

  // Functional update: deleting a node fires two callbacks in the same tick.
  const mutate = (change: (g: ModelGraphDef) => void) =>
    setDraft((prev) => {
      const g = prev && prev.graph_id === activeGraphId ? structuredClone(prev) : ensureDraft();
      change(g);
      return g;
    });

  const addEdge = ({ source, target }: Connection) => {
    if (!source || !target) return;
    mutate((g) => {
      g.edges = [...g.edges, { id: `e_${Date.now().toString(36)}`, source, target, is_feedback: edgeFeedback }];
    });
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
      setDraft(null);
      await onGraphsUpdated();
      notify(`Saved graph '${res.graph_id}' (${res.model_count} model(s), ${res.edge_count} edge(s)).`);
    } catch (err) {
      notify(err instanceof Error ? err.message : String(err), true);
    }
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
    if (!activeGraphId) return;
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
    if (!activeGraphId) return;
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
        position: { x: 60 + c * 255, y: 60 + r * 124 },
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
      label: e.is_feedback ? "feedback" : undefined,
      markerEnd: { type: MarkerType.ArrowClosed, color: e.is_feedback ? "var(--amber)" : "var(--edge-stroke)" },
      style: {
        stroke: e.is_feedback ? "var(--amber)" : "var(--edge-stroke)",
        strokeWidth: 1.6,
        strokeDasharray: e.is_feedback ? "5 3" : undefined,
      },
    }));
    return { nodes, edges };
  }, [currentGraph, collapseGroups]);

  return (
    <div className="center-stage canvas-transparent">
      <div className="zoom-bar">
        <div className="row-wrap">
          <select
            className="select mono"
            style={{ width: 135 }}
            value={activeGraphId}
            onChange={(e) => {
              setDraft(null);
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
          <button className="btn btn-sm btn-primary" onClick={loadDemo3Model}>
            Load 3-Model Demo
          </button>
          <button
            className={`btn btn-sm ${collapseGroups ? "btn-warn" : ""}`}
            onClick={() => setCollapseGroups((v) => !v)}
          >
            {collapseGroups ? "Expand Macro-Groups" : "Collapse Macro-Groups"}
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
        <span className="dim">Drag from one node to another to connect. Select and press Delete to remove.</span>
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

      <div className="canvas-body" style={{ display: "grid", gridTemplateColumns: compat || lastRun ? "1fr 270px" : "1fr" }}>
        <div style={{ position: "relative", minHeight: 0, height: "100%" }}>
          {currentGraph ? (
            <DagGraph
              key={`${currentGraph.graph_id}-${collapseGroups}`}
              nodes={rfData.nodes}
              edges={rfData.edges}
              editable={!collapseGroups}
              onConnect={addEdge}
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
