import React, { useEffect, useState } from "react";
import { api, type InferResponse, type Injection, type NeuronRef } from "../api";
import { LineEditor, type ModelChange } from "./ArrowPanel";
import type { Zoom0Response, Zoom2Response } from "../types";
import { blockOf, describeLayer } from "../layerNames";

const PER = 16; // neurons shown per column
const COLS = 5; // ponytail: large models are paged 5 columns at a time, not drawn all at once
const GAP = 180;
const ROW = 30;

interface Column {
  key: string;
  title: string;
  /** What these numbers are for, in plain words. */
  plain: string;
  about: string;
  kind: "input" | "hidden" | "output";
  size: number;
  /** Layer whose output neurons these are (none for a layer's incoming values). */
  layer?: string;
  /** Whether a "+" button can add a neuron here (Linear layers only). */
  grows?: boolean;
  /** Layer whose weights connect the previous column to this one. */
  weights?: string;
}

// "transformer.h.1.mlp.c_fc" -> "1.mlp.c_fc"
const short = (name: string) => name.replace(/^.*\.(?:h|layers)\.(\d+)\./, "$1.");

/** Inputs on the left, each layer's neurons, outputs on the right. */
function columnsOf(z: Zoom0Response): Column[] {
  const isText = z.task === "causal_lm";
  const cols: Column[] = [];
  const pictures = z.input_shape != null;
  z.nodes.forEach((n, i) => {
    const what = describeLayer(n.id, i, z.nodes.length);
    const block = blockOf(n.id);
    const about = `${block === undefined ? "" : `Block ${block}. `}${what.about}`;
    if (i === 0 || z.nodes[i - 1].out_features !== n.in_features) {
      cols.push({
        key: `in:${n.id}`,
        plain: i === 0 && !isText ? "What you give it" : `Into ${what.name}`,
        about: i === 0 && !isText ? "The numbers you type or draw in “Try an input”." : `Values arriving at this layer. ${about}`,
        title: i === 0 && !isText ? (pictures ? (n.kind === "conv" ? "Input channels" : "Inputs per step") : "Inputs") : `into ${short(n.id)}`,
        kind: i === 0 && !isText ? "input" : "hidden",
        size: n.in_features,
        grows: i === 0 && !isText && n.kind === "linear",
      });
    }
    const last = i === z.nodes.length - 1;
    cols.push({
      key: n.id,
      plain: last && !isText ? "The answer" : what.name,
      about,
      title: last ? `Outputs (${short(n.id)})` : short(n.id),
      kind: last ? "output" : "hidden",
      size: n.out_features,
      layer: n.id,
      grows: !isText && n.kind === "linear" && (last || z.nodes[i + 1].kind === "linear") && (last || z.nodes[i + 1].in_features === n.out_features),
      weights: n.id,
    });
  });
  return cols;
}

export const NeuronView: React.FC<{
  modelId: string;
  zoom0: Zoom0Response;
  infer: InferResponse | null;
  inject: Injection[];
  probe: NeuronRef[];
  onInject: (all: Injection[]) => void;
  onProbe: (all: NeuronRef[]) => void;
  change: ModelChange;
}> = ({ modelId, zoom0, infer, inject, probe, onInject, onProbe, change }) => {
  const isText = zoom0.task === "causal_lm";
  const all = columnsOf(zoom0);
  const [first, setFirst] = useState(0);
  const from = Math.min(first, Math.max(0, all.length - COLS));
  const cols = all.slice(from, from + COLS);
  const [pages, setPages] = useState<Record<string, number>>({});
  const start = (c: Column) => Math.max(0, Math.min(pages[c.key] ?? 0, (Math.ceil(c.size / PER) - 1) * PER));
  const count = (c: Column) => Math.min(PER, c.size - start(c));

  const [lines, setLines] = useState<(Zoom2Response | null)[]>([]);
  const windows = cols.map((c) => `${c.key}@${start(c)}`).join();
  useEffect(() => {
    let live = true;
    Promise.all(
      cols.map((c, i) =>
        i > 0 && c.weights
          ? api.getZoom2(modelId, c.weights, start(c), PER, start(cols[i - 1]), PER).catch(() => null)
          : Promise.resolve(null)
      )
    ).then((d) => live && setLines(d));
    return () => {
      live = false;
    };
  }, [modelId, zoom0, windows]); // eslint-disable-line react-hooks/exhaustive-deps

  const [hover, setHover] = useState<{ col: number; index: number } | null>(null);
  const [line, setLine] = useState<{ layer: string; out: number; in: number } | null>(null);
  const [neuron, setNeuron] = useState<NeuronRef | null>(null);
  const [value, setValue] = useState("1");
  const [mode, setMode] = useState<Injection["mode"]>("set");

  const x = (i: number) => 80 + i * GAP;
  const y = (k: number) => 54 + k * ROW;
  const height = y(Math.max(1, ...cols.map(count)) - 1) + 30;
  const width = x(cols.length - 1) + 110;

  const valueAt = (c: Column, index: number): number | undefined =>
    c.layer
      ? infer?.layers[c.layer]?.values[index]
      : c.kind === "input" && !zoom0.input_shape ? infer?.input?.[index] : undefined;
  const same = (a: NeuronRef, b: NeuronRef) => a.layer === b.layer && a.neuron === b.neuron;
  const isNew = (c: Column, index: number) =>
    c.layer
      ? zoom0.nodes.find((n) => n.id === c.layer)!.new_neurons.includes(index)
      : c.kind === "input" && index >= c.size - zoom0.new_inputs;

  const picked =
    line &&
    lines.find((d) => d?.node === line.layer)?.edges.find((e) => e.out_idx === line.out && e.in_idx === line.in);
  const injected = neuron && inject.find((r) => same(r, neuron));
  const probed = neuron && probe.some((r) => same(r, neuron));

  const add = (c: Column) => {
    const where = c.kind === "input" ? "input" : c.layer!;
    const what = c.kind === "input" ? "an input" : c.kind === "output" ? "an output" : `a neuron to ${c.layer}`;
    change(() => api.addNeurons(modelId, { where, run_eval: true }), `Added ${what}. It starts unconnected (all zeros).`);
  };
  const applyInject = () => {
    const v = Number(value);
    if (!neuron || value.trim() === "" || !Number.isFinite(v)) return;
    onInject([...inject.filter((r) => !same(r, neuron)), { ...neuron, value: v, mode }]);
  };

  return (
    <div className="wire-wrap neuron-view">
      <div className="row-wrap neuron-legend dim">
        <span><i className="key k-input" /> input</span>
        <span><i className="key k-hidden" /> neuron</span>
        <span><i className="key k-output" /> output</span>
        <span>Hover a neuron to isolate it · click it to inject or read · click a line to change it</span>
        <button className="btn btn-sm" onClick={() => window.dispatchEvent(new CustomEvent("wb-docs", { detail: "doc-reading" }))}>
          What do the headings mean?
        </button>
        {all.length > COLS && (
          <span className="row">
            <button className="btn btn-sm" disabled={from === 0} onClick={() => setFirst(Math.max(0, from - COLS + 1))}>← earlier</button>
            <button className="btn btn-sm" disabled={from + COLS >= all.length} onClick={() => setFirst(from + COLS - 1)}>later →</button>
          </span>
        )}
      </div>
      {/* room for the panel, so it never hides the outputs (where "Read this neuron" shows its value) */}
      <div className={`neuron-scroll ${neuron || picked ? "with-panel" : ""}`}>
        <div style={{ width, margin: "0 auto" }}>
          <svg className="wiring" width={width} height={height}>
            {cols.map((c, i) => {
              const data = lines[i];
              if (i === 0 || !c.weights || data?.node !== c.weights) return null;
              const inStart = start(cols[i - 1]);
              const outStart = start(c);
              const peak = Math.max(1e-8, ...data.edges.map((e) => Math.abs(e.weight)));
              return data.edges.map((e) => {
                const a = e.in_idx - inStart;
                const b = e.out_idx - outStart;
                if (a < 0 || a >= count(cols[i - 1]) || b < 0 || b >= count(c)) return null;
                const chosen = line?.layer === c.weights && line?.out === e.out_idx && line?.in === e.in_idx;
                const hidden =
                  hover &&
                  !(hover.col === i && hover.index === e.out_idx) &&
                  !(hover.col === i - 1 && hover.index === e.in_idx);
                return (
                  <g key={`${i}:${e.out_idx}:${e.in_idx}`} className="wire" style={{ opacity: hidden ? 0.05 : e.is_zero ? 0.35 : 0.85 }}
                    onClick={() => {
                      setNeuron(null);
                      setLine({ layer: c.weights!, out: e.out_idx, in: e.in_idx });
                    }}>
                    <line x1={x(i - 1)} y1={y(a)} x2={x(i)} y2={y(b)} stroke="transparent" strokeWidth={7} />
                    <line x1={x(i - 1)} y1={y(a)} x2={x(i)} y2={y(b)}
                      stroke={chosen ? "var(--green)" : e.is_zero ? "var(--border-strong)" : e.weight > 0 ? "#f59e0b" : "#3b82f6"}
                      strokeWidth={chosen ? 4 : 0.5 + (Math.abs(e.weight) / peak) * 2.5}
                      strokeDasharray={e.is_zero ? "3 3" : undefined} />
                    <title>{`${c.weights}: in ${e.in_idx} → out ${e.out_idx}, weight ${e.weight.toFixed(5)}`}</title>
                  </g>
                );
              });
            })}
            {cols.map((c, i) => (
              <g key={c.key}>
                <text className="col-title" x={x(i)} y={14} textAnchor="middle">{c.plain}<title>{c.about}</title></text>
                <text className="col-sub" x={x(i)} y={28} textAnchor="middle">{c.title} · {c.size}<title>{c.about}</title></text>
                {Array.from({ length: count(c) }, (_, k) => {
                  const index = start(c) + k;
                  const v = valueAt(c, index);
                  const ref = c.layer ? { layer: c.layer, neuron: index } : null;
                  const marks = [
                    "neuron",
                    c.kind,
                    isNew(c, index) && "added",
                    ref && inject.some((r) => same(r, ref)) && "injected",
                    ref && probe.some((r) => same(r, ref)) && "probed",
                    ref && neuron && same(ref, neuron) && "chosen",
                  ].filter(Boolean).join(" ");
                  return (
                    <g key={index} className={marks} data-neuron={`${c.key}:${index}`}
                      onMouseEnter={() => setHover({ col: i, index })} onMouseLeave={() => setHover(null)}
                      onClick={() => {
                        setLine(null);
                        setNeuron(ref);
                      }}>
                      <circle cx={x(i)} cy={y(k)} r={10} />
                      <text className="index" x={x(i)} y={y(k) + 3} textAnchor="middle">{index}</text>
                      {v !== undefined && <text className="value" x={x(i) + 14} y={y(k) + 3}>{v}</text>}
                      <title>{`${c.kind === "input" ? "Input" : c.kind === "output" ? "Output" : "Neuron"} ${index}${isNew(c, index) ? " (added)" : ""}${v !== undefined ? ` = ${v}${c.layer ? " before the activation function" : ""}` : ""}`}</title>
                    </g>
                  );
                })}
              </g>
            ))}
          </svg>
          <div className="neuron-foot" style={{ width }}>
            {cols.map((c, i) => (
              <div key={c.key} style={{ left: x(i) }}>
                {c.size > PER && (
                  <span className="row">
                    <button className="btn btn-sm" disabled={start(c) === 0} aria-label={`Previous neurons in ${c.title}`}
                      onClick={() => setPages({ ...pages, [c.key]: start(c) - PER })}>↑</button>
                    <span className="dim mono">{start(c)}–{start(c) + count(c) - 1}</span>
                    <button className="btn btn-sm" disabled={start(c) + PER >= c.size} aria-label={`Next neurons in ${c.title}`}
                      onClick={() => setPages({ ...pages, [c.key]: start(c) + PER })}>↓</button>
                  </span>
                )}
                {c.grows && (
                  <button className="btn btn-sm" onClick={() => add(c)}
                    title="Starts with zero weights, so current answers don't change">
                    + {c.kind === "input" ? "input" : c.kind === "output" ? "output" : "neuron"}
                  </button>
                )}
                {isText && c.kind === "output" &&
                  infer?.outputs.map((o, k) => (
                    <span key={k} className="badge">{JSON.stringify(o.label).slice(1, -1)} · {(o.prob * 100).toFixed(1)}%</span>
                  ))}
              </div>
            ))}
          </div>
        </div>
      </div>

      {(neuron || picked) && (
        <div className="arrow-panel neuron-panel">
          <div className="row" style={{ justifyContent: "space-between" }}>
            <strong className="mono">{neuron ? `${neuron.layer} #${neuron.neuron}` : line?.layer}</strong>
            <button className="btn btn-sm" aria-label="Close" onClick={() => { setNeuron(null); setLine(null); }}>×</button>
          </div>
          {neuron ? (
            <>
              <div className="arrow-section">
                <strong>Inject a value</strong>
                <div className="row">
                  <select className="select" value={mode} aria-label="Inject mode" onChange={(e) => setMode(e.target.value as Injection["mode"])}>
                    <option value="set">replace with</option>
                    <option value="add">add</option>
                  </select>
                  <input className="input mono" style={{ width: 80 }} value={value} aria-label="Value to inject"
                    onChange={(e) => setValue(e.target.value)} onKeyDown={(e) => e.key === "Enter" && applyInject()} />
                  <button className="btn btn-sm btn-primary" onClick={applyInject}>Inject</button>
                </div>
                {injected && (
                  <button className="btn btn-sm btn-warn" onClick={() => onInject(inject.filter((r) => !same(r, neuron)))}>
                    Stop injecting ({injected.mode === "set" ? "=" : "+"}{injected.value})
                  </button>
                )}
                <div className="dim">Only affects the "Try an input" run; the model is not changed. The value goes in before the activation function.</div>
              </div>
              <div className="arrow-section">
                <button className={`btn btn-sm ${probed ? "btn-primary" : ""}`}
                  onClick={() => onProbe(probed ? probe.filter((r) => !same(r, neuron)) : [...probe, neuron])}>
                  {probed ? "Stop reading" : "Read this neuron"}
                </button>
                <div className="dim">Shows its value next to the output.</div>
              </div>
            </>
          ) : (
            <LineEditor key={`${picked!.out_idx}:${picked!.in_idx}:${picked!.weight}`} modelId={modelId}
              layer={line!.layer} edge={picked!} change={change} />
          )}
        </div>
      )}
    </div>
  );
};
