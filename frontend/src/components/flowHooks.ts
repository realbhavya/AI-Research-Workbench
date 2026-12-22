import { useEffect, useMemo, useState } from "react";
import { useEdgesState, useNodesState, type Edge, type Node } from "reactflow";

/**
 * Draggable nodes that keep where you put them when the data refreshes,
 * plus highlighting of the hovered node's arrows and neighbours.
 */
export function useInteractiveGraph<T>(computedNodes: Node<T>[], computedEdges: Edge[]) {
  const [nodes, setNodes, onNodesChange] = useNodesState<T>(computedNodes);
  // React Flow reports selection as changes, so edges need state too or Delete never sees them.
  const [edges, setEdges, onEdgesChange] = useEdgesState(computedEdges);
  const [hovered, setHovered] = useState<string | null>(null);

  useEffect(() => {
    setNodes((prev) => {
      const byId = new Map(prev.map((n) => [n.id, n]));
      return computedNodes.map((n) => {
        const old = byId.get(n.id);
        return old ? { ...old, ...n, position: old.position } : n;
      });
    });
  }, [computedNodes, setNodes]);

  useEffect(() => {
    setEdges((prev) => {
      const selected = new Set(prev.filter((e) => e.selected).map((e) => e.id));
      return computedEdges.map((e) => ({ ...e, selected: selected.has(e.id) }));
    });
  }, [computedEdges, setEdges]);

  const near = useMemo(() => {
    if (!hovered) return null;
    const ids = new Set([hovered]);
    for (const e of computedEdges) {
      if (e.source === hovered) ids.add(e.target);
      if (e.target === hovered) ids.add(e.source);
    }
    return ids;
  }, [hovered, computedEdges]);

  const shownNodes = useMemo(
    () => (near ? nodes.map((n) => (near.has(n.id) ? n : { ...n, className: "faded" })) : nodes),
    [nodes, near]
  );

  const shownEdges = useMemo(
    () =>
      hovered
        ? edges.map((e) =>
            e.source === hovered || e.target === hovered
              ? { ...e, animated: true, className: "lit" }
              : { ...e, className: "faded" }
          )
        : edges,
    [edges, hovered]
  );

  return {
    nodes: shownNodes,
    edges: shownEdges,
    onNodesChange,
    onEdgesChange,
    onNodeMouseEnter: (_: unknown, n: Node) => setHovered(n.id),
    onNodeMouseLeave: () => setHovered(null),
  };
}
