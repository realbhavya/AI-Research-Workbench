import React, { useEffect, useRef, useState } from "react";
import { api, BlockInfo, BlocksCompare, BlocksScan, FactResult, ModelSizes } from "../api";
import { ModelChange, Release } from "./ArrowPanel";
import { ModelSize } from "./ModelSize";
import { PartCode } from "./PartCode";

const PARTS: Record<string, string> = {
  block: "copy of this block",
  head: "attention head",
  adapter: "adapter",
  lstm: "LSTM branch",
  gru: "GRU branch",
  code: "your own side branch",
  lora: "small add-on weights (LoRA)",
};
const USING: Record<string, string> = { lstm: "LSTM", gru: "GRU", code: "your code" };
const TARGET = { attn: "attention", mlp: "the MLP" };
const REPLACEMENTS = (["attn", "mlp"] as const).flatMap((t) => ["lstm", "gru"].map((u) => ({
  value: `replace:${t}:${u}`, label: `${USING[u]} instead of ${TARGET[t]}`,
})));

const partName = (a: BlockInfo["additions"][number]) =>
  a.type === "replace" ? `${USING[a.using!]} instead of ${TARGET[a.target!]}` : PARTS[a.type];

const percent = (p: number) => `${(p * 100).toFixed(p < 0.01 ? 2 : 1)}%`;

/** Heads and blocks of a Transformer: switch them off, see what matters, compare the text. */
export const BlocksView: React.FC<{
  modelId: string;
  /** Changes whenever the model does (undo, branch checkout), so the toggles are re-read. */
  version: unknown;
  change: ModelChange;
  notify: (message: string, isError?: boolean) => void;
}> = ({ modelId, version, change, notify }) => {
  const [blocks, setBlocks] = useState<BlockInfo[]>([]);
  const [prompt, setPrompt] = useState("");
  const [answer, setAnswer] = useState("");
  const [strength, setStrength] = useState(0);
  const [text, setText] = useState<BlocksCompare | null>(null);
  const [scan, setScan] = useState<BlocksScan | null>(null);
  const [busy, setBusy] = useState("");
  const [lora, setLora] = useState<BlockInfo["additions"][number] | null>(null);
  const [lessons, setLessons] = useState("");
  const [rounds, setRounds] = useState(60);
  const [target, setTarget] = useState<"lora" | "parts">("lora");
  const [progress, setProgress] = useState("");
  const stop = useRef(false);
  const [shape, setShape] = useState<{ sizes: ModelSizes; words: string[] } | null>(null);
  const [open, setOpen] = useState<number[]>([]);
  const [warning, setWarning] = useState("");
  const [copying, setCopying] = useState<Record<string, string>>({});
  // leaving the view or the model stops a training run after its current chunk
  useEffect(() => () => void (stop.current = true), []);
  const [fact, setFact] = useState<(FactResult & { prompt: string; answer: string }) | null>(null);

  useEffect(() => {
    api.getBlocks(modelId).then(
      (r) => {
        setBlocks(r.blocks);
        setLora(r.lora);
        setShape({ sizes: r.sizes, words: r.words });
        setPrompt((p) => p || r.default_prompt);
      },
      (err) => notify(err.message, true)
    );
    setText(null); // the model changed, so earlier results no longer describe it
    setScan(null);
  }, [modelId, version]);

  const ask = async (name: string, run: () => Promise<void>) => {
    setBusy(name);
    try {
      await run();
    } catch (err) {
      notify(err instanceof Error ? err.message : String(err), true);
    } finally {
      setBusy("");
    }
  };

  const teach = () =>
    ask("Training", async () => {
      const examples = lessons.split("\n").map((l) => l.trim()).filter(Boolean);
      stop.current = false;
      let done = 0;
      let start = 0;
      try {
        while (done < rounds && !stop.current) {
          const r = await api.teach(modelId, examples, Math.min(10, rounds - done), target, done > 0);
          if (!done) start = r.loss_before;
          done += r.steps;
          setProgress(`${done} of ${rounds} steps · loss ${start.toFixed(2)} → ${r.loss_after.toFixed(2)} (lower is better)` +
            (r.learned ? " · learned, so it stopped" : ""));
          if (r.learned) break;
        }
      } finally {
        // one refresh at the end, also after a failure part way through
        if (done) await change(async () => ({}), `Trained for ${done} steps. Undo reverts the whole run.`);
      }
    });

  /** `order[n]` is the block that ends up in position n: moving, copying and deleting. */
  const layout = (order: number[], message: string) =>
    change(() => api.editParts(modelId, "layout", { order }), message);
  const positions = blocks.map((b) => b.index);
  const swapped = (a: number, b: number) => positions.map((i) => (i === a ? b : i === b ? a : i));

  const addPart = (block: number, payload: { type: string; target?: string; using?: string; code?: string },
    message: string) =>
    change(async () => {
      const made = await api.editParts(modelId, "add", { block, ...payload });
      setWarning(made.warning ?? "");
      return made;
    }, message);

  /** Trains a replacement to give what the attention or MLP it stands in for gives. */
  const imitate = (id: string) =>
    ask("Training", async () => {
      const typed = lessons.split("\n").map((l) => l.trim()).filter(Boolean);
      const examples = typed.length ? typed : [prompt];
      stop.current = false;
      let done = 0;
      let start = 0;
      try {
        while (done < 2000 && !stop.current) {
          const r = await api.teach(modelId, examples, 100, "imitate", done > 0, id);
          if (!done) start = r.loss_before;
          done += r.steps;
          setCopying((c) => ({ ...c, [id]: `error ${percent(start)} → ${percent(r.loss_after)} after ${done} steps` }));
          if (r.learned) break;
        }
      } finally {
        await change(async () => ({}), "The replacement is now switched in. Compare text to see the difference.");
      }
    });

  const set = (b: BlockInfo, payload: object, message: string) =>
    change(() => api.setBlock(modelId, { block: b.index, ...payload }), `Block ${b.index}: ${message}.`);
  const changed = (b: BlockInfo) => b.attn_off || b.mlp_off || b.norm_off.length > 0 || !!b.activation;
  const onOff = (label: string, off: boolean, title: string, click: () => void) => (
    <button key={label} type="button" className={`btn btn-sm ${off ? "btn-warn" : ""}`} aria-pressed={off}
      title={title} onClick={click}>
      {label} {off ? "off" : "on"}
    </button>
  );

  const partRow = (a: BlockInfo["additions"][number]) => (
    <div key={a.id} className="block-part">
      <span className="badge green">{partName(a)}</span>
      {a.trained ? <span className="dim">trained {a.trained} steps</span> : null}
      <Release label="Strength" value={a.strength} min={a.type === "replace" ? 0 : -2} max={a.type === "replace" ? 1 : 2}
        step={0.1} show={(v) => v.toFixed(1)}
        onApply={(strength) => change(() => api.editParts(modelId, "strength", { id: a.id, strength }),
          `${partName(a)}: strength ${strength}.`)} />
      {a.type === "replace" && (
        <button type="button" className="btn btn-sm btn-primary" disabled={!!busy}
          title="Trains it to give the same output as the original, on your example sentences (or the prompt)"
          onClick={() => imitate(a.id)}>
          Learn to imitate
        </button>
      )}
      {a.type === "replace" && busy === "Training" && (
        <button type="button" className="btn btn-sm" onClick={() => (stop.current = true)}>Stop</button>
      )}
      {copying[a.id] && <span className="dim">{copying[a.id]}</span>}
      <button className="btn btn-sm" disabled={!!busy}
        onClick={() => change(() => api.editParts(modelId, "remove", { id: a.id }), `Removed: ${partName(a)}.`)}>
        Remove
      </button>
    </div>
  );

  const peak = scan ? Math.max(1e-9, ...scan.heads.flat().map(Math.abs), ...scan.blocks.map(Math.abs)) : 1;
  // orange: the answer needs it; blue: the answer is better without it
  const heat = (v: number | undefined) =>
    v === undefined ? undefined : `rgba(${v < 0 ? "59,130,246" : "245,158,11"},${(Math.abs(v) / peak).toFixed(3)})`;
  const effect = (v: number | undefined) =>
    v === undefined ? "" : ` Switching it off ${v >= 0 ? "lowers" : "raises"} the answer by ${percent(Math.abs(v))}.`;

  return (
    <div className="blocks-view">
      <form
        className="row-wrap"
        onSubmit={(e) => {
          e.preventDefault();
          ask("Generating", async () => setText(await api.generateBlocks(modelId, prompt)));
        }}
      >
        <input className="input mono blocks-prompt" aria-label="Prompt" value={prompt} onChange={(e) => setPrompt(e.target.value)} />
        <button className="btn btn-sm btn-primary" disabled={!!busy || !prompt.trim()}>Compare text</button>
        <input className="input mono" style={{ width: 130 }} aria-label="Answer" placeholder="answer"
          value={answer} onChange={(e) => setAnswer(e.target.value)} />
        <button type="button" className="btn btn-sm" disabled={!!busy || !prompt.trim()}
          title="Switches every head and block off one at a time to see which ones the answer depends on"
          onClick={() => ask("Scanning", async () => setScan(await api.scanBlocks(modelId, prompt, answer)))}>
          Importance scan
        </button>
        <button type="button" className="btn btn-sm btn-warn" disabled={!!busy || !prompt.trim() || !answer.trim()}
          title="Edits one layer so the model completes the prompt with your answer. Undo puts it back."
          onClick={() => ask("Editing", () => change(async () => {
            const result = await api.changeFact(modelId, prompt, answer);
            setFact({ ...result, prompt, answer });
            return result;
          }, "Fact changed. Undo puts it back."))}>
          Change fact
        </button>
        {busy && <span className="dim">{busy}…</span>}
      </form>

      {fact && (
        <div className="card blocks-text">
          <div>
            <span className="mono">{JSON.stringify(fact.prompt)}</span> → <span className="mono">{JSON.stringify(fact.answer)}</span>:
            chance {percent(fact.before)} → <b>{percent(fact.after)}</b> (block {fact.block}, {fact.steps} steps)
          </div>
          <div className="dim">
            {fact.controls.every((c) => c.was === c.now)
              ? `None of the ${fact.controls.length} unrelated test prompts changed.`
              : `Changed elsewhere: ${fact.controls.filter((c) => c.was !== c.now).map((c) => `"${c.prompt}"`).join(", ")}.`}
            {" "}Related facts can still change too (the Eiffel Tower's city may move the Louvre's). Try one with Compare text.
          </div>
        </div>
      )}

      {text && (
        <div className="card blocks-text">
          <div><span className="dim">Original: </span><span className="mono">{text.before}</span></div>
          <div><span className="dim">Edited: </span><span className="mono">{text.after}</span></div>
          <div className="row-wrap">
            {text.next.map((t, i) => (
              <span key={i} className="badge mono" title="Chance of being the next token: original → edited">
                {JSON.stringify(t.token)} {percent(t.before)} → {percent(t.after)}
              </span>
            ))}
          </div>
        </div>
      )}

      {scan && (
        <div className="dim">
          Scanned for <span className="mono">{JSON.stringify(scan.token)}</span> ({percent(scan.prob)}). Orange: the answer
          needs it. Blue: the answer is stronger without it.
        </div>
      )}

      <details className="card blocks-teach">
        <summary>Teach it with example sentences</summary>
        <textarea className="input mono" rows={3} aria-label="Example sentences" value={lessons}
          placeholder="One sentence per line, written the way the model should say it"
          onChange={(e) => setLessons(e.target.value)} />
        <div className="row-wrap">
          <select className="select" aria-label="What to train" value={target}
            onChange={(e) => setTarget(e.target.value as "lora" | "parts")}>
            <option value="lora">train small add-on weights (LoRA)</option>
            <option value="parts">train the parts added below</option>
          </select>
          <select className="select" aria-label="Training steps" style={{ width: 110 }} value={rounds}
            onChange={(e) => setRounds(Number(e.target.value))}>
            {[20, 60, 200].map((n) => <option key={n} value={n}>{n} steps</option>)}
          </select>
          <button type="button" className="btn btn-sm btn-primary" disabled={!!busy || !lessons.trim()} onClick={teach}>
            Train
          </button>
          {busy === "Training" && (
            <button type="button" className="btn btn-sm" onClick={() => (stop.current = true)}>Stop</button>
          )}
          <span className="dim">{progress}</span>
        </div>
        <div className="dim">The model's own weights are not changed. Without a GPU, only small models are practical.</div>
      </details>
      {lora && partRow(lora)}

      <PartCode blocks={positions} disabled={!!busy}
        onAdd={(block, where, code) => addPart(block,
          where === "beside" ? { type: "code", code } : { type: "replace", target: where, using: "code", code },
          `Your part was added to block ${block}. Turn its strength up to use it.`)} />
      {warning && <div className="card">Warning: {warning}</div>}
      {shape && (
        <ModelSize sizes={shape.sizes} words={shape.words} disabled={!!busy}
          onApply={(changes) => change(() => api.editParts(modelId, "resize", changes), "Model rebuilt. Undo brings the old one back.")} />
      )}

      <label className="row dim">
        Clicking a head sets it to
        <select className="select" style={{ width: 90 }} value={strength} onChange={(e) => setStrength(Number(e.target.value))}>
          <option value={0}>off</option>
          <option value={0.5}>half</option>
          <option value={2}>double</option>
        </select>
        (click again to restore)
      </label>

      <fieldset className="blocks-list" disabled={busy === "Training"}>
      {blocks.map((b) => (
        <React.Fragment key={b.index}>
        <div className={`block-row ${b.skipped ? "skipped" : ""}`}>
          <span className="mono block-name" title={b.name}>
            block {b.index}{b.origin !== b.index && <span className="dim"> ({b.origin})</span>}
          </span>
          <span className="block-move">
            <button type="button" className="icon-btn" aria-label={`Move block ${b.index} up`} title="Move up"
              disabled={b.index === 0}
              onClick={() => layout(swapped(b.index - 1, b.index), `Block ${b.index} moved up.`)}>↑</button>
            <button type="button" className="icon-btn" aria-label={`Move block ${b.index} down`} title="Move down"
              disabled={b.index === blocks.length - 1}
              onClick={() => layout(swapped(b.index, b.index + 1), `Block ${b.index} moved down.`)}>↓</button>
            <button type="button" className="icon-btn" aria-label={`Copy block ${b.index}`}
              title="Insert a copy of this block, with its weights, right after it"
              onClick={() => layout(positions.flatMap((i) => (i === b.index ? [i, i] : [i])), `Block ${b.index} copied.`)}>⧉</button>
            <button type="button" className="icon-btn" aria-label={`Delete block ${b.index}`}
              title="Delete this block and its weights. Undo brings it back." disabled={blocks.length === 1}
              onClick={() => layout(positions.filter((i) => i !== b.index), `Block ${b.index} deleted.`)}>✕</button>
          </span>
          <button className={`btn btn-sm ${b.skipped ? "btn-warn" : ""}`} aria-pressed={b.skipped}
            style={{ boxShadow: scan ? `inset 0 -4px 0 ${heat(scan.blocks[b.index])}` : undefined }}
            title={`Skip this whole block.${effect(scan?.blocks[b.index])}`}
            onClick={() => change(() => api.setBlock(modelId, { block: b.index, skip: !b.skipped }),
              `Block ${b.index} ${b.skipped ? "restored" : "skipped"}.`)}>
            {b.skipped ? "skipped" : "skip"}
          </button>
          <div className="row-wrap">
            {b.scales.map((s, h) => (
              <button key={h} className={`head ${s !== 1 ? "changed" : ""}`} aria-pressed={s !== 1}
                aria-label={`Block ${b.index} head ${h}`}
                style={{ background: heat(scan?.heads[b.index][h]) }}
                title={`Head ${h}, strength ${s}.${effect(scan?.heads[b.index][h])}`}
                onClick={() => {
                  const scale = s !== 1 ? 1 : strength;
                  change(() => api.setBlock(modelId, { block: b.index, head: h, scale }),
                    `Block ${b.index} head ${h}: strength ${scale}.`);
                }}>
                {s === 1 ? h : s === 0 ? "✕" : `×${s}`}
              </button>
            ))}
          </div>
          <select className="select block-add" value="" aria-label={`Add to block ${b.index}`}
            onChange={(e) => {
              const type = e.target.value;
              if (type === "widen")
                change(() => api.editParts(modelId, "widen", { block: b.index, count: 16 }),
                  `Block ${b.index}: MLP widened by 16 neurons.`);
              else if (type.startsWith("replace:")) {
                const [, target, using] = type.split(":");
                addPart(b.index, { type: "replace", target, using },
                  `Block ${b.index}: replacement added, switched out until you turn it up or train it.`);
              } else
                addPart(b.index, { type },
                  `Added ${PARTS[type]} to block ${b.index}. ${type === "lstm" || type === "gru"
                    ? "Its strength starts at 0." : "Answers are unchanged until it is trained."}`);
            }}>
            <option value="" disabled>+ add…</option>
            {Object.entries(PARTS).filter(([type]) => type !== "lora" && type !== "code")
              .map(([type, label]) => <option key={type} value={type}>{label}</option>)}
            {REPLACEMENTS.filter((r) => b.has_mlp || !r.value.includes(":mlp:"))
              .map((r) => <option key={r.value} value={r.value}>{r.label}</option>)}
            {b.mlp_size > 0 && <option value="widen">16 more MLP neurons (now {b.mlp_size})</option>}
          </select>
          <button type="button" className={`icon-btn ${open.includes(b.index) ? "active" : ""}`}
            aria-label={`Inside block ${b.index}`} aria-expanded={open.includes(b.index) || changed(b)}
            title="Switches inside this block"
            onClick={() => setOpen((o) => (o.includes(b.index) ? o.filter((i) => i !== b.index) : [...o, b.index]))}>
            ⚙
          </button>
        </div>
        {(open.includes(b.index) || changed(b)) && (
          <div className="block-part">
            {onOff("attention", b.attn_off, "What attention adds in this block", () =>
              set(b, { attention: b.attn_off }, `attention ${b.attn_off ? "on" : "off"}`))}
            {b.has_mlp && onOff("MLP", b.mlp_off, "What the MLP adds in this block", () =>
              set(b, { mlp: b.mlp_off }, `MLP ${b.mlp_off ? "on" : "off"}`))}
            {b.norms.map((n) => {
              const off = b.norm_off.includes(n);
              return onOff(n, off, "Normalisation layer; off passes its input straight through", () =>
                set(b, { norm: n, norm_on: off }, `${n} ${off ? "on" : "off"}`));
            })}
            {b.has_activation && (
              <label className="row dim">
                activation
                <select className="select" style={{ width: 100 }} aria-label={`Block ${b.index} activation`}
                  value={b.activation || "original"}
                  onChange={(e) => set(b, { activation: e.target.value }, `activation ${e.target.value}`)}>
                  {["original", "gelu", "relu", "silu", "tanh", "none"].map((a) => <option key={a}>{a}</option>)}
                </select>
              </label>
            )}
          </div>
        )}
        {b.additions.map(partRow)}
        </React.Fragment>
      ))}
      </fieldset>
    </div>
  );
};
