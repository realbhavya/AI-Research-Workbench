import React, { useEffect, useState } from "react";
import { api, BlockInfo, BlocksCompare, BlocksScan, FactResult } from "../api";
import { ModelChange, Release } from "./ArrowPanel";

const PARTS: Record<string, string> = {
  block: "copy of this block",
  head: "attention head",
  adapter: "adapter",
  lstm: "LSTM branch",
  gru: "GRU branch",
};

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
  const [fact, setFact] = useState<(FactResult & { prompt: string; answer: string }) | null>(null);

  useEffect(() => {
    api.getBlocks(modelId).then(
      (r) => {
        setBlocks(r.blocks);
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

      <label className="row dim">
        Clicking a head sets it to
        <select className="select" style={{ width: 90 }} value={strength} onChange={(e) => setStrength(Number(e.target.value))}>
          <option value={0}>off</option>
          <option value={0.5}>half</option>
          <option value={2}>double</option>
        </select>
        (click again to restore)
      </label>

      {blocks.map((b) => (
        <React.Fragment key={b.index}>
        <div className={`block-row ${b.skipped ? "skipped" : ""}`}>
          <span className="mono block-name" title={b.name}>block {b.index}</span>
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
              else
                change(() => api.editParts(modelId, "add", { block: b.index, type }),
                  `Added ${PARTS[type]} to block ${b.index}. ${type === "lstm" || type === "gru"
                    ? "Its strength starts at 0." : "Answers are unchanged until it is trained."}`);
            }}>
            <option value="" disabled>+ add…</option>
            {Object.entries(PARTS).map(([type, label]) => <option key={type} value={type}>{label}</option>)}
            {b.mlp_size > 0 && <option value="widen">16 more MLP neurons (now {b.mlp_size})</option>}
          </select>
        </div>
        {b.additions.map((a) => (
          <div key={a.id} className="block-part">
            <span className="badge green">{PARTS[a.type]}</span>
            <Release label="Strength" value={a.strength} min={-2} max={2} step={0.1} show={(v) => v.toFixed(1)}
              onApply={(strength) => change(() => api.editParts(modelId, "strength", { id: a.id, strength }),
                `${PARTS[a.type]}: strength ${strength}.`)} />
            <button className="btn btn-sm"
              onClick={() => change(() => api.editParts(modelId, "remove", { id: a.id }), `Removed the ${PARTS[a.type]}.`)}>
              Remove
            </button>
          </div>
        ))}
        </React.Fragment>
      ))}
    </div>
  );
};
