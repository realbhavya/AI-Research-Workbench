import React, { useEffect, useState } from "react";
import { api } from "../api";
import { Grid } from "./Pictures";
import type { EvalDiffResponse, LinkState, Zoom0Response, Zoom2Response } from "../types";

export type ModelChange = (
  run: () => Promise<{ impact_diff?: EvalDiffResponse }>,
  done: string
) => Promise<void>;

const PLAIN: LinkState = { scale: 1, prune: 0, cut: false, bypass: false };
const SIDE = 8; // neurons shown per side

/** A slider that only sends its value when you let go. */
export const Release: React.FC<{
  label: string;
  value: number;
  min: number;
  max: number;
  step: number;
  show: (v: number) => string;
  onApply: (v: number) => void;
}> = ({ label, value, min, max, step, show, onApply }) => {
  const [v, setV] = useState(value);
  useEffect(() => setV(value), [value]);
  const apply = () => v !== value && onApply(v);
  return (
    <label className="arrow-slider">
      <span className="dim">{label}</span>
      <input type="range" min={min} max={max} step={step} value={v}
        onChange={(e) => setV(Number(e.target.value))} onPointerUp={apply} onKeyUp={apply} />
      <span className="mono">{show(v)}</span>
    </label>
  );
};

/** Set, mute or restore one connection. */
export const LineEditor: React.FC<{
  modelId: string;
  layer: string;
  edge: { out_idx: number; in_idx: number; weight: number; kernel?: number[][] };
  change: ModelChange;
}> = ({ modelId, layer, edge, change }) => {
  const [text, setText] = useState(() => String(Number(edge.weight.toFixed(5))));
  const { out_idx, in_idx } = edge;
  const mute = (mode: "soft_mute" | "restore") =>
    change(
      () => api.editEdge(modelId, { layer, out_idx, in_idx, mode, run_eval: true }),
      mode === "restore" ? "Connection restored." : "Connection muted."
    );
  const setWeight = () => {
    const value = Number(text);
    if (text.trim() === "" || !Number.isFinite(value)) return;
    change(
      () => api.editParam(modelId, { layer, param: "weight", index: [out_idx, in_idx], value, run_eval: true }),
      "Weight changed."
    );
  };
  if (edge.kernel)
    return (
      <div className="arrow-section">
        <strong className="mono">in {in_idx} → out {out_idx}</strong>
        <Grid rows={edge.kernel} cell={28} />
        <div className="mono dim">{edge.kernel.map((r) => r.map((v) => v.toFixed(2)).join("  ")).map((r, i) => <div key={i}>{r}</div>)}</div>
        <div className="dim">
          {edge.kernel.length > 1 ? "This filter's kernel." : "One weight for each gate."} Read-only: mute the whole
          neuron instead.
        </div>
      </div>
    );
  return (
    <div className="arrow-section">
      <strong className="mono">in {in_idx} → out {out_idx}</strong>
      <div className="row">
        <input className="input mono" style={{ width: 100 }} value={text} aria-label="Weight"
          onChange={(e) => setText(e.target.value)} onKeyDown={(e) => e.key === "Enter" && setWeight()} />
        <button className="btn btn-sm btn-primary" onClick={setWeight}>Set</button>
        <button className="btn btn-sm btn-warn" onClick={() => mute("soft_mute")}>Mute</button>
        <button className="btn btn-sm" onClick={() => mute("restore")}>Restore</button>
      </div>
    </div>
  );
};

/** Neuron-to-neuron lines for the weights an arrow stands for. */
const Wiring: React.FC<{
  modelId: string;
  layer: string;
  version: unknown;
  change: ModelChange;
}> = ({ modelId, layer, version, change }) => {
  const [start, setStart] = useState({ out: 0, in: 0 });
  const [data, setData] = useState<Zoom2Response | null>(null);
  const [picked, setPicked] = useState<{ o: number; i: number } | null>(null);
  const [hover, setHover] = useState<{ side: "in" | "out"; index: number } | null>(null);

  useEffect(() => {
    let live = true;
    api.getZoom2(modelId, layer, start.out, SIDE, start.in, SIDE).then(
      (d) => live && setData(d),
      () => live && setData(null)
    );
    return () => {
      live = false;
    };
  }, [modelId, layer, start, version]);

  if (!data || data.node !== layer) return <div className="dim">Loading connections…</div>;
  const [outTotal, inTotal] = data.full_shape;
  const { in_start, in_end, out_start, out_end } = data.window;
  const ins = Array.from({ length: in_end - in_start }, (_, k) => in_start + k);
  const outs = Array.from({ length: out_end - out_start }, (_, k) => out_start + k);
  const y = (k: number) => 14 + k * 24;
  const height = y(Math.max(ins.length, outs.length) - 1) + 14;
  const peak = Math.max(1e-8, ...data.edges.map((e) => Math.abs(e.weight)));
  const sel = picked && data.edges.find((e) => e.out_idx === picked.o && e.in_idx === picked.i);

  const pager = (side: "in" | "out", total: number) =>
    total > SIDE && (
      <span className="row">
        <button className="btn btn-sm" disabled={start[side] === 0} aria-label={`Previous ${side} neurons`}
          onClick={() => setStart((s) => ({ ...s, [side]: Math.max(0, s[side] - SIDE) }))}>↑</button>
        <span className="dim mono">{side} {start[side]}–{Math.min(total, start[side] + SIDE) - 1} of {total}</span>
        <button className="btn btn-sm" disabled={start[side] + SIDE >= total} aria-label={`Next ${side} neurons`}
          onClick={() => setStart((s) => ({ ...s, [side]: s[side] + SIDE }))}>↓</button>
      </span>
    );

  return (
    <>
      <div className="dim">Blue pushes down, orange pushes up, thicker is stronger. Hover a neuron to isolate it.</div>
      <svg className="wiring" viewBox={`0 0 300 ${height}`} width="100%">
        {data.edges.map((e) => {
          const x1 = 34, x2 = 266;
          const y1 = y(e.in_idx - in_start), y2 = y(e.out_idx - out_start);
          const chosen = picked?.o === e.out_idx && picked?.i === e.in_idx;
          const hidden = hover && (hover.side === "in" ? e.in_idx : e.out_idx) !== hover.index;
          return (
            <g key={`${e.out_idx}:${e.in_idx}`} className="wire" style={{ opacity: hidden ? 0.08 : 1 }}
              onClick={() => setPicked({ o: e.out_idx, i: e.in_idx })}>
              <line x1={x1} y1={y1} x2={x2} y2={y2} stroke="transparent" strokeWidth={7} />
              <line x1={x1} y1={y1} x2={x2} y2={y2}
                stroke={chosen ? "var(--green)" : e.is_zero ? "var(--border-strong)" : e.weight > 0 ? "#f59e0b" : "#3b82f6"}
                strokeWidth={chosen ? 4 : 0.5 + (Math.abs(e.weight) / peak) * 3}
                strokeDasharray={e.is_zero ? "3 3" : undefined} />
              <title>{`in ${e.in_idx} → out ${e.out_idx}: ${e.weight.toFixed(5)}`}</title>
            </g>
          );
        })}
        {(["in", "out"] as const).map((side) =>
          (side === "in" ? ins : outs).map((index, k) => (
            <g key={`${side}${index}`} onMouseEnter={() => setHover({ side, index })} onMouseLeave={() => setHover(null)}>
              <circle cx={side === "in" ? 34 : 266} cy={y(k)} r={8} fill="var(--bg-node)" stroke="var(--accent)" />
              <text x={side === "in" ? 4 : 280} y={y(k) + 3}>{index}</text>
            </g>
          ))
        )}
      </svg>
      <div className="row-wrap" style={{ justifyContent: "space-between" }}>
        {pager("in", inTotal)}
        {pager("out", outTotal)}
      </div>
      {sel ? (
        <LineEditor key={`${sel.out_idx}:${sel.in_idx}:${sel.weight}`} modelId={modelId} layer={layer}
          edge={sel} change={change} />
      ) : (
        <div className="dim">Click a line to change that one connection.</div>
      )}
    </>
  );
};

export const ArrowPanel: React.FC<{
  modelId: string;
  source: string;
  target: string;
  zoom0: Zoom0Response;
  output: string | null;
  change: ModelChange;
  onClose: () => void;
}> = ({ modelId, source, target, zoom0, output, change, onClose }) => {
  const link = zoom0.edges.find((e) => e.kind === "base" && e.target === target)?.link ?? PLAIN;
  const from = zoom0.nodes.find((n) => n.id === source);
  const to = zoom0.nodes.find((n) => n.id === target);
  if (!from || !to) return null;

  const set = (patch: Partial<LinkState>, done: string) =>
    change(() => api.setLink(modelId, { layer: target, ...patch, run_eval: true }), done);
  const insert = () =>
    change(() => api.insertLayer(modelId, { before: target, run_eval: true }), `Added a layer before ${target}.`)
      .then(onClose);
  const remove = (name: string) =>
    change(() => api.removeLayer(modelId, { name, run_eval: true }), `Removed layer ${name}.`).then(onClose);

  return (
    <div className="arrow-panel">
      <div className="row" style={{ justifyContent: "space-between" }}>
        <strong className="mono">{source} → {target}</strong>
        <button className="btn btn-sm" onClick={onClose} aria-label="Close">×</button>
      </div>
      <div className="dim">
        These are the input weights of {target} ({to.in_features} → {to.out_features}).
        {from.out_features !== to.in_features && ` Other steps sit between, since ${source} outputs ${from.out_features}.`}
      </div>

      {to.kind !== "linear" ? (
        <div className="arrow-section dim">
          {target} is a {to.type}. Arrow controls and added layers only work before Linear layers.
        </div>
      ) : (
      <>
      <div className="arrow-section">
        <Release label="Strength" value={link.scale} min={0} max={3} step={0.05} show={(v) => `×${v.toFixed(2)}`}
          onApply={(scale) => set({ scale }, `Strength set to ×${scale.toFixed(2)}.`)} />
        <Release label="Cut weakest" value={link.prune} min={0} max={1} step={0.05} show={(v) => `${Math.round(v * 100)}%`}
          onApply={(prune) => set({ prune }, `Ignoring the weakest ${Math.round(prune * 100)}%.`)} />
        <div className="row-wrap">
          <button className={`btn btn-sm ${link.cut ? "btn-primary" : "btn-warn"}`}
            title="Blocks everything travelling along this arrow"
            onClick={() => set({ cut: !link.cut }, link.cut ? "Connection restored." : "Connection cut.")}>
            {link.cut ? "Reconnect" : "Cut"}
          </button>
          <button className={`btn btn-sm ${link.bypass ? "btn-primary" : ""}`}
            title={`Skips the weights of ${target}; values pass straight through (its activation still runs)`}
            onClick={() => set({ bypass: !link.bypass }, link.bypass ? `${target} is back.` : `Bypassing ${target}.`)}>
            {link.bypass ? "Stop bypassing" : `Bypass ${target}`}
          </button>
          <button className="btn btn-sm" onClick={() => set(PLAIN, "Arrow reset.")}>Reset</button>
        </div>
        <div className="dim">
          {output ? <>Output for your input: <span className="mono">{output}</span></> : "Run an input above to watch the output change."}
        </div>
      </div>

      <div className="arrow-section">
        <div className="row-wrap">
          <button className="btn btn-sm" onClick={insert} title="Starts as a pass-through, so nothing changes until you edit it">
            + Insert a layer here
          </button>
          {[from, to].filter((n) => n.inserted).map((n) => (
            <button key={n.id} className="btn btn-sm btn-warn" onClick={() => remove(n.id)}>Remove {n.id}</button>
          ))}
        </div>
      </div>

      </>
      )}

      <Wiring key={target} modelId={modelId} layer={target} version={zoom0} change={change} />
    </div>
  );
};
