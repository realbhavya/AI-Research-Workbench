import hashlib
import json
from collections import OrderedDict, deque
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Literal, Optional, Set

import torch
import torch.nn.functional as F

from app.engine.runtime import SessionRegistry, get_model_device
from app.engine.store import WorkspaceStore

NodeKind = Literal["model", "input", "output", "aggregator"]
AggMode = Literal["concat", "mean", "weighted_sum", "passthrough"]


@dataclass
class GraphNode:
    id: str
    kind: NodeKind
    model_id: Optional[str] = None
    agg_mode: AggMode = "passthrough"
    weights: Optional[List[float]] = None
    group: Optional[str] = None


@dataclass
class GraphEdge:
    id: str
    source: str
    target: str
    source_port: str = "out"
    target_port: str = "in"
    is_feedback: bool = False


@dataclass
class ModelGraph:
    graph_id: str
    nodes: Dict[str, GraphNode] = field(default_factory=dict)
    edges: List[GraphEdge] = field(default_factory=list)
    max_loop_iters: int = 1
    max_gpu_models: int = 1

    def to_dict(self) -> Dict[str, Any]:
        return {
            "graph_id": self.graph_id,
            "nodes": [asdict(n) for n in self.nodes.values()],
            "edges": [asdict(e) for e in self.edges],
            "max_loop_iters": self.max_loop_iters,
            "max_gpu_models": self.max_gpu_models,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ModelGraph":
        g = cls(
            graph_id=data["graph_id"],
            max_loop_iters=int(data.get("max_loop_iters", 1)),
            max_gpu_models=int(data.get("max_gpu_models", 1)),
        )
        for n in data["nodes"]:
            g.nodes[n["id"]] = GraphNode(**n)
        for e in data["edges"]:
            g.edges.append(GraphEdge(**e))
        return g

    def forward_edges(self) -> List[GraphEdge]:
        return [e for e in self.edges if not e.is_feedback]

    def feedback_edges(self) -> List[GraphEdge]:
        return [e for e in self.edges if e.is_feedback]

    def validate(self) -> List[str]:
        for e in self.edges:
            if e.source not in self.nodes or e.target not in self.nodes:
                raise KeyError(
                    f"Edge '{e.id}' references missing node ({e.source} -> {e.target})."
                )
        for n in self.nodes.values():
            if n.kind == "model" and not n.model_id:
                raise ValueError(f"Model node '{n.id}' must specify model_id.")
        return self.topological_order()

    def topological_order(self) -> List[str]:
        in_deg: Dict[str, int] = {nid: 0 for nid in self.nodes}
        adj: Dict[str, List[str]] = {nid: [] for nid in self.nodes}
        for e in self.forward_edges():
            adj[e.source].append(e.target)
            in_deg[e.target] += 1

        q = deque(nid for nid, d in in_deg.items() if d == 0)
        order: List[str] = []
        while q:
            u = q.popleft()
            order.append(u)
            for v in adj[u]:
                in_deg[v] -= 1
                if in_deg[v] == 0:
                    q.append(v)

        if len(order) != len(self.nodes):
            raise ValueError(
                "Graph contains an unmarked cycle. Mark intentional return wires "
                "with is_feedback=True so they run as bounded loops."
            )
        return order

    def downstream_dirty_set(self, edited_model_ids: Set[str]) -> Set[str]:
        adj: Dict[str, List[str]] = {nid: [] for nid in self.nodes}
        for e in self.forward_edges():
            adj[e.source].append(e.target)

        seeds = [
            nid
            for nid, node in self.nodes.items()
            if node.kind == "model" and node.model_id in edited_model_ids
        ]
        dirty: Set[str] = set()
        q = deque(seeds)
        while q:
            u = q.popleft()
            if u in dirty:
                continue
            dirty.add(u)
            for v in adj[u]:
                if v not in dirty:
                    q.append(v)
        return dirty

    def model_ids(self) -> List[str]:
        return sorted({n.model_id for n in self.nodes.values() if n.kind == "model" and n.model_id})


def _deserialize_input(val: Any) -> Any:
    if isinstance(val, str):
        return val
    if isinstance(val, dict) and "tensor" in val:
        return torch.tensor(val["tensor"], dtype=torch.float32)
    if isinstance(val, list):
        return torch.tensor(val, dtype=torch.float32)
    return val


def _serialize_value(val: Any) -> Any:
    if isinstance(val, torch.Tensor):
        return {"type": "tensor", "shape": list(val.shape), "values": val.detach().cpu().tolist()}
    if isinstance(val, str):
        return {"type": "text", "value": val}
    if isinstance(val, list):
        return [_serialize_value(v) for v in val]
    return val


def _preview_value(val: Any) -> Dict[str, Any]:
    """Short form of a node's output, small enough to draw on the graph."""
    if isinstance(val, torch.Tensor):
        flat = val.detach().cpu().flatten()
        return {"type": "tensor", "shape": list(val.shape), "values": flat[:8].tolist()}
    return {"type": "text", "value": str(val)[:200]}


def _hash_inputs(inputs: Dict[str, Any]) -> str:
    raw = json.dumps(inputs, sort_keys=True, default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]


class MultiModelExecutor:
    """Executes arbitrary N-model graphs with LRU GPU offload, cache reuse, and cascade diffs."""

    def __init__(self, registry: SessionRegistry, store: WorkspaceStore) -> None:
        self.registry = registry
        self.store = store
        self.graphs: Dict[str, ModelGraph] = {}
        self._gpu_lru: OrderedDict[str, None] = OrderedDict()
        self._active_cache: Dict[str, Dict[str, Any]] = {}
        self._cache_input_hash: Dict[str, str] = {}

        for raw in store.load_all_graphs():
            g = ModelGraph.from_dict(raw)
            self.graphs[g.graph_id] = g

    def upsert_graph(self, graph: ModelGraph) -> Dict[str, Any]:
        order = graph.validate()
        self.graphs[graph.graph_id] = graph
        self.store.save_graph_definition(graph.graph_id, graph.to_dict())
        self._active_cache.pop(graph.graph_id, None)
        return {
            "status": "saved",
            "graph_id": graph.graph_id,
            "node_count": len(graph.nodes),
            "edge_count": len(graph.edges),
            "model_count": len(graph.model_ids()),
            "execution_order": order,
        }

    def delete_graph(self, graph_id: str) -> Dict[str, Any]:
        if graph_id not in self.graphs:
            raise KeyError(f"Graph '{graph_id}' not found.")
        self.graphs.pop(graph_id, None)
        self._active_cache.pop(graph_id, None)
        self._cache_input_hash.pop(graph_id, None)
        self.store.delete_graph(graph_id)
        return {"status": "deleted", "graph_id": graph_id}

    def get_graph(self, graph_id: str) -> ModelGraph:
        if graph_id not in self.graphs:
            raise KeyError(f"Graph '{graph_id}' not found.")
        return self.graphs[graph_id]

    def _ensure_device_budget(self, model_id: str, max_gpu_models: int) -> None:
        session = self.registry.get(model_id)
        if not str(session.device).startswith("cuda"):
            return
        if model_id in self._gpu_lru:
            self._gpu_lru.move_to_end(model_id)
        else:
            session.active_model.to(session.device)
            self._gpu_lru[model_id] = None
        while len(self._gpu_lru) > max(1, max_gpu_models):
            evict_id, _ = self._gpu_lru.popitem(last=False)
            if evict_id in self.registry.sessions:
                self.registry.sessions[evict_id].active_model.to("cpu")
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

    @staticmethod
    def _combine_inputs(node: GraphNode, values: List[Any]) -> Any:
        if not values:
            raise ValueError(f"Node '{node.id}' received no upstream inputs.")
        if len(values) == 1 and node.agg_mode == "passthrough":
            return values[0]
        if all(isinstance(v, str) for v in values):
            return "\n".join(values)
        if all(isinstance(v, torch.Tensor) for v in values):
            if node.agg_mode == "concat":
                return torch.cat(values, dim=-1)
            if node.agg_mode == "mean":
                return torch.stack(values, dim=0).mean(dim=0)
            if node.agg_mode == "weighted_sum":
                ws = node.weights or [1.0 / len(values)] * len(values)
                if len(ws) != len(values):
                    raise ValueError(
                        f"Aggregator '{node.id}' expected {len(values)} weights, got {len(ws)}."
                    )
                acc = torch.zeros_like(values[0])
                for w, v in zip(ws, values):
                    acc = acc + float(w) * v
                return acc
            return values[0]
        return values[0]

    def _run_model(
        self,
        model_id: str,
        inp: Any,
        max_gpu_models: int,
        use_base: bool,
        max_new_tokens: int,
        seed: int,
    ) -> Any:
        session = self.registry.get(model_id)
        if use_base:
            model = session.base_model
            dev = torch.device("cpu")
        else:
            self._ensure_device_budget(model_id, max_gpu_models)
            model = session.active_model
            dev = get_model_device(model)

        task = session.meta.get("task")
        torch.manual_seed(seed)
        with torch.no_grad():
            if task == "causal_lm":
                if isinstance(inp, str):
                    text = inp
                elif isinstance(inp, torch.Tensor):
                    text = ", ".join(f"{float(v):.4g}" for v in inp.detach().cpu().flatten()[:16])
                else:
                    text = str(inp)
                ids = session.tokenizer(text, return_tensors="pt")["input_ids"].to(dev)
                gen = model.generate(
                    ids,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=session.tokenizer.pad_token_id,
                )
                return session.tokenizer.decode(gen[0], skip_special_tokens=True)

            if isinstance(inp, torch.Tensor):
                x = inp.to(dev, dtype=torch.float32)
                if x.dim() == 1:
                    x = x.unsqueeze(0)
                shape = session.meta.get("input_shape")
                if shape and x.shape[1:] != torch.Size(shape):
                    x = x.reshape(-1, *shape)
                logits = model(x)
                if task == "binary_classification":
                    return torch.sigmoid(logits).cpu()
                return F.softmax(logits, dim=-1).cpu()

            raise TypeError(
                f"Model '{model_id}' ({task}) expected tensor input, got {type(inp).__name__}."
            )

    def _execute_internal(
        self,
        graph: ModelGraph,
        raw_inputs: Dict[str, Any],
        use_base: bool = False,
        edited_model_ids: Optional[Set[str]] = None,
        max_new_tokens: int = 12,
        seed: int = 42,
    ) -> Dict[str, Any]:
        order = graph.topological_order()
        parsed_inputs = {k: _deserialize_input(v) for k, v in raw_inputs.items()}
        in_hash = _hash_inputs(raw_inputs)

        use_cache = (
            (not use_base)
            and edited_model_ids is not None
            and self._cache_input_hash.get(graph.graph_id) == in_hash
            and graph.graph_id in self._active_cache
        )
        cache = self._active_cache.setdefault(graph.graph_id, {}) if not use_base else {}
        if use_cache:
            dirty = graph.downstream_dirty_set(edited_model_ids)  # type: ignore[arg-type]
            for nid in dirty:
                cache.pop(nid, None)
        else:
            dirty = set(order)
            if not use_base:
                cache.clear()

        incoming: Dict[str, List[GraphEdge]] = {nid: [] for nid in graph.nodes}
        fb_incoming: Dict[str, List[GraphEdge]] = {nid: [] for nid in graph.nodes}
        for e in graph.forward_edges():
            incoming[e.target].append(e)
        for e in graph.feedback_edges():
            fb_incoming[e.target].append(e)

        iters = max(1, graph.max_loop_iters if graph.feedback_edges() else 1)
        executed: List[str] = []
        reused: List[str] = []
        prev_outputs: Dict[str, Any] = {}
        step_outputs: Dict[str, Any] = {}

        for it in range(iters):
            step_outputs = {}
            for nid in order:
                node = graph.nodes[nid]
                if it == 0 and use_cache and nid not in dirty and nid in cache:
                    step_outputs[nid] = cache[nid]
                    reused.append(nid)
                    continue

                if node.kind == "input":
                    if nid not in parsed_inputs:
                        raise KeyError(f"Missing input for input node '{nid}'.")
                    val = parsed_inputs[nid]
                else:
                    gathered = [step_outputs[e.source] for e in incoming[nid]]
                    if it > 0:
                        gathered.extend(
                            prev_outputs[e.source]
                            for e in fb_incoming[nid]
                            if e.source in prev_outputs
                        )
                    combined = self._combine_inputs(node, gathered)
                    if node.kind == "model":
                        assert node.model_id is not None
                        val = self._run_model(
                            node.model_id,
                            combined,
                            graph.max_gpu_models,
                            use_base,
                            max_new_tokens,
                            seed,
                        )
                    else:
                        val = combined

                step_outputs[nid] = val
                if not use_base:
                    cache[nid] = val
                executed.append(nid)
            prev_outputs = step_outputs

        if not use_base:
            self._cache_input_hash[graph.graph_id] = in_hash

        return {
            "order": order,
            "iterations": iters,
            "executed": executed,
            "reused": reused,
            "all_outputs": step_outputs,
        }

    def run(
        self,
        graph_id: str,
        raw_inputs: Dict[str, Any],
        edited_model_ids: Optional[List[str]] = None,
        max_new_tokens: int = 12,
        seed: int = 42,
    ) -> Dict[str, Any]:
        g = self.get_graph(graph_id)
        res = self._execute_internal(
            g,
            raw_inputs,
            use_base=False,
            edited_model_ids=set(edited_model_ids) if edited_model_ids else None,
            max_new_tokens=max_new_tokens,
            seed=seed,
        )
        final = {
            nid: _serialize_value(res["all_outputs"][nid])
            for nid, node in g.nodes.items()
            if node.kind == "output"
        }
        return {
            "graph_id": graph_id,
            "iterations": res["iterations"],
            "execution_order": res["order"],
            "executed_nodes": res["executed"],
            "reused_cached_nodes": res["reused"],
            "node_outputs": {nid: _preview_value(v) for nid, v in res["all_outputs"].items()},
            "outputs": final,
        }

    def cascade_eval(
        self,
        graph_id: str,
        raw_inputs: Dict[str, Any],
        max_new_tokens: int = 12,
        seed: int = 42,
    ) -> Dict[str, Any]:
        g = self.get_graph(graph_id)
        base_res = self._execute_internal(
            g, raw_inputs, use_base=True, max_new_tokens=max_new_tokens, seed=seed
        )
        act_res = self._execute_internal(
            g, raw_inputs, use_base=False, max_new_tokens=max_new_tokens, seed=seed
        )

        node_diffs = []
        drifted_nodes = []
        for nid in base_res["order"]:
            node = g.nodes[nid]
            bv = base_res["all_outputs"][nid]
            av = act_res["all_outputs"][nid]
            entry: Dict[str, Any] = {
                "node_id": nid,
                "kind": node.kind,
                "model_id": node.model_id,
                "changed": False,
            }
            if isinstance(bv, torch.Tensor) and isinstance(av, torch.Tensor) and bv.shape == av.shape:
                mse = float(((av - bv) ** 2).mean().item())
                cos = float(
                    F.cosine_similarity(
                        bv.reshape(1, -1), av.reshape(1, -1), dim=-1, eps=1e-8
                    ).item()
                )
                changed = mse > 1e-10
                entry.update({"mse": round(mse, 6), "cosine_sim": round(cos, 6), "changed": changed})
            elif isinstance(bv, str) and isinstance(av, str):
                changed = bv != av
                entry.update({"base_text": bv, "edited_text": av, "changed": changed})
            else:
                changed = str(bv) != str(av)
                entry.update({"changed": changed})

            if entry["changed"]:
                drifted_nodes.append(nid)
            node_diffs.append(entry)

        summary = (
            f"Graph '{graph_id}' ({len(g.model_ids())} model(s)): "
            f"{len(drifted_nodes)} node(s) drifted"
            + (f" ({', '.join(drifted_nodes)})." if drifted_nodes else " (identical to baseline).")
        )
        return {
            "graph_id": graph_id,
            "summary": summary,
            "drifted_nodes": drifted_nodes,
            "node_diffs": node_diffs,
            "outputs": {
                nid: _serialize_value(act_res["all_outputs"][nid])
                for nid, node in g.nodes.items()
                if node.kind == "output"
            },
        }

    def scan_compatibility(self, graph_id: str) -> Dict[str, Any]:
        """Scans all N models in the graph for mergeable clusters & cross-edge advice."""
        g = self.get_graph(graph_id)
        clusters: Dict[str, List[str]] = {}
        models_info: List[Dict[str, Any]] = []
        total_params = 0

        for mid in g.model_ids():
            s = self.registry.get(mid)
            arch = str(s.meta.get("arch_family", "unknown"))
            n_params = sum(p.numel() for p in s.active_model.parameters())
            total_params += n_params
            clusters.setdefault(arch, []).append(mid)
            models_info.append(
                {
                    "model_id": mid,
                    "arch_family": arch,
                    "task": s.meta.get("task"),
                    "branch": s.current_branch,
                    "params": n_params,
                }
            )

        mergeable_clusters = [
            {
                "arch_family": arch,
                "model_ids": mids,
                "recommended_strategies": ["model_soup", "task_arithmetic", "ties", "dare"],
            }
            for arch, mids in clusters.items()
            if len(mids) >= 2
        ]

        edge_advice = []
        for e in g.edges:
            sn = g.nodes[e.source]
            tn = g.nodes[e.target]
            if sn.kind == "model" and tn.kind == "model" and sn.model_id and tn.model_id:
                sa = self.registry.get(sn.model_id).meta.get("arch_family")
                ta = self.registry.get(tn.model_id).meta.get("arch_family")
                same_lineage = sa == ta
                edge_advice.append(
                    {
                        "edge_id": e.id,
                        "source": sn.model_id,
                        "target": tn.model_id,
                        "same_lineage": same_lineage,
                        "is_feedback": e.is_feedback,
                        "recommended": (
                            ["weight_merge", "activation_bridge", "text_pipeline"]
                            if same_lineage
                            else ["text_pipeline", "linear_stitch_bridge", "distillation"]
                        ),
                    }
                )

        # Rough fp32 + overhead VRAM estimate in MB
        est_mb = round((total_params * 4.0) / (1024 * 1024) * 1.25, 2)
        return {
            "graph_id": graph_id,
            "model_count": len(models_info),
            "models": models_info,
            "mergeable_clusters": mergeable_clusters,
            "cross_model_edges": edge_advice,
            "estimated_total_memory_mb": est_mb,
            "max_gpu_models_budget": g.max_gpu_models,
        }

    def save_snapshot(self, graph_id: str, snapshot_name: str, message: str = "") -> Dict[str, Any]:
        g = self.get_graph(graph_id)
        pinned: Dict[str, str] = {}
        for mid in g.model_ids():
            s = self.registry.get(mid)
            pinned[mid] = s.current_branch
        return self.store.save_graph_snapshot(
            graph_id=graph_id,
            snapshot_name=snapshot_name,
            message=message,
            definition=g.to_dict(),
            pinned_branches=pinned,
        )

    def restore_snapshot(self, graph_id: str, snapshot_name: str) -> Dict[str, Any]:
        snap = self.store.load_graph_snapshot(graph_id, snapshot_name)
        g = ModelGraph.from_dict(snap["definition"])
        self.upsert_graph(g)
        restored_branches: Dict[str, str] = {}
        for mid, bname in snap["pinned_branches"].items():
            if mid in self.registry.sessions:
                self.registry.get(mid).checkout_branch(bname)
                restored_branches[mid] = bname
        self._active_cache.pop(graph_id, None)
        return {
            "status": "restored",
            "graph_id": graph_id,
            "snapshot_name": snapshot_name,
            "restored_branches": restored_branches,
        }

    def export_graph_script(self, graph_id: str) -> str:
        g = self.get_graph(graph_id)
        lines = [
            f"# Auto-generated N-model graph replay script for '{graph_id}'",
            "from app.engine.graph import GraphEdge, GraphNode, ModelGraph",
            "",
            f"graph = ModelGraph(",
            f"    graph_id={graph_id!r},",
            f"    max_loop_iters={g.max_loop_iters},",
            f"    max_gpu_models={g.max_gpu_models},",
            "    nodes={",
        ]
        for n in g.nodes.values():
            lines.append(
                f"        {n.id!r}: GraphNode(id={n.id!r}, kind={n.kind!r}, model_id={n.model_id!r}, "
                f"agg_mode={n.agg_mode!r}, weights={n.weights!r}, group={n.group!r}),"
            )
        lines.append("    },")
        lines.append("    edges=[")
        for e in g.edges:
            lines.append(
                f"        GraphEdge(id={e.id!r}, source={e.source!r}, target={e.target!r}, "
                f"source_port={e.source_port!r}, target_port={e.target_port!r}, is_feedback={e.is_feedback!r}),"
            )
        lines.append("    ],")
        lines.append(")")
        lines.append("executor.upsert_graph(graph)")
        return "\n".join(lines)
