import React, { useState } from "react";
import { PlayIcon } from "../icons";
import type { EvalDiffResponse, GraphCascadeEvalResponse } from "../types";

interface Props {
  mode: "single" | "multi" | "tracer" | "code" | "bridge";
  modelId: string | null;
  evalDiff: EvalDiffResponse | null;
  cascadeDiff: GraphCascadeEvalResponse | null;
  onRunEval: (prompt?: string) => Promise<void>;
}

export const DiffLabPane: React.FC<Props> = ({
  mode,
  modelId,
  evalDiff,
  cascadeDiff,
  onRunEval,
}) => {
  const [prompt, setPrompt] = useState("");
  const [busy, setBusy] = useState(false);

  const run = async () => {
    setBusy(true);
    try {
      await onRunEval(prompt.trim() || undefined);
    } finally {
      setBusy(false);
    }
  };

  return (
    <section className="pane" style={{ borderRight: "none" }}>
      <div className="pane-header">
        <span>Diff Lab {mode === "multi" ? "· N-Model Cascade" : mode === "tracer" ? "· Tracer Sync" : mode === "code" ? "· Code Sync" : mode === "bridge" ? "· Bridge / Merge" : "· Single Model"}</span>
        {mode !== "multi" && (
          <div className="row" style={{ textTransform: "none", fontWeight: 400 }}>
            <input
              className="input mono"
              style={{ width: 170, padding: "2px 6px" }}
              placeholder="optional LM prompt"
              value={prompt}
              onChange={(e) => setPrompt(e.target.value)}
            />
            <button className="btn btn-sm btn-primary" disabled={!modelId || busy} onClick={run}>
              <PlayIcon size={10} /> {busy ? "Running..." : "Run Eval"}
            </button>
          </div>
        )}
      </div>

      <div className="pane-scroll" style={{ padding: "8px 12px" }}>
        {mode === "multi" ? (
          cascadeDiff ? (
            <>
              <div style={{ fontWeight: 500 }}>{cascadeDiff.summary}</div>
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Node</th>
                    <th>Kind</th>
                    <th>Model</th>
                    <th>Cosine</th>
                    <th>MSE</th>
                    <th>Status</th>
                  </tr>
                </thead>
                <tbody>
                  {cascadeDiff.node_diffs.map((d) => (
                    <tr key={d.node_id}>
                      <td>{d.node_id}</td>
                      <td>{d.kind}</td>
                      <td>{d.model_id || "—"}</td>
                      <td>{d.cosine_sim !== undefined ? d.cosine_sim.toFixed(5) : "—"}</td>
                      <td>{d.mse !== undefined ? d.mse.toFixed(6) : "—"}</td>
                      <td>
                        <span className={`badge ${d.changed ? "amber" : "green"}`}>
                          {d.changed ? "DRIFT" : "OK"}
                        </span>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </>
          ) : (
            <div className="dim">Run "Cascade Diff" on the N-Model Graph canvas to inspect node drift.</div>
          )
        ) : evalDiff ? (
          <>
            <div style={{ fontWeight: 500 }}>{evalDiff.summary}</div>

            {/* Activation Cosine Similarity Bars */}
            <div className="row-wrap" style={{ gap: 10 }}>
              {Object.entries(evalDiff.activation_cosine_sim).map(([layer, cos]) => {
                const pct = Math.max(0, Math.min(100, cos * 100));
                const cls = cos >= 0.99 ? "" : cos >= 0.9 ? "warn" : "bad";
                return (
                  <div key={layer} style={{ display: "flex", alignItems: "center", gap: 6, minWidth: 185, flex: 1 }}>
                    <span className="mono dim" style={{ width: 65 }}>{layer}</span>
                    <div className="bar-track">
                      <div className={`bar-fill ${cls}`} style={{ width: `${pct}%` }} />
                    </div>
                    <span className="mono dim" style={{ width: 46, textAlign: "right" }}>{cos.toFixed(3)}</span>
                  </div>
                );
              })}
            </div>

            {evalDiff.output_diff.task === "binary_classification" && (
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Input</th>
                    <th>Target</th>
                    <th>Base p</th>
                    <th>Edit p</th>
                    <th>Delta</th>
                    <th>Flip</th>
                  </tr>
                </thead>
                <tbody>
                  {evalDiff.output_diff.samples.map((s) => (
                    <tr key={s.input}>
                      <td>{s.input}</td>
                      <td>{s.target}</td>
                      <td>{s.base_prob.toFixed(4)}</td>
                      <td>{s.edited_prob.toFixed(4)}</td>
                      <td>{s.delta >= 0 ? `+${s.delta.toFixed(4)}` : s.delta.toFixed(4)}</td>
                      <td>{s.flipped ? <span className="badge red">FLIP</span> : <span className="badge green">OK</span>}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            )}

            {evalDiff.output_diff.task === "multiclass_classification" && (
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Sample</th>
                    <th>Target</th>
                    <th>Base</th>
                    <th>Edit</th>
                    <th>KL</th>
                    <th>Flip</th>
                  </tr>
                </thead>
                <tbody>
                  {evalDiff.output_diff.top_drifted_samples.map((s) => (
                    <tr key={s.input}>
                      <td>{s.input}</td>
                      <td>{s.target}</td>
                      <td>{s.base_pred}</td>
                      <td>{s.edited_pred}</td>
                      <td>{s.kl_div.toFixed(5)}</td>
                      <td>{s.flipped ? <span className="badge red">FLIP</span> : <span className="badge green">OK</span>}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            )}

            {evalDiff.output_diff.task === "causal_lm" && (
              <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
                <div className="mono dim">
                  PPL: {evalDiff.output_diff.base_perplexity} → {evalDiff.output_diff.edited_perplexity} | KL: {evalDiff.output_diff.next_token_kl}
                </div>
                <div className="dim">Base: <span className="mono">{evalDiff.output_diff.base_output}</span></div>
                <div className="dim">Edit: <span className="mono">{evalDiff.output_diff.edited_output}</span></div>
                <table className="data-table">
                  <thead>
                    <tr><th>Token</th><th>Base p</th><th>Edit p</th><th>Delta</th></tr>
                  </thead>
                  <tbody>
                    {evalDiff.output_diff.top_token_shifts.map((t) => (
                      <tr key={t.token_id}>
                        <td>{JSON.stringify(t.token)}</td>
                        <td>{t.base_prob.toFixed(4)}</td>
                        <td>{t.edited_prob.toFixed(4)}</td>
                        <td>{t.delta >= 0 ? `+${t.delta.toFixed(4)}` : t.delta.toFixed(4)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </>
        ) : (
          <div className="dim">Run an evaluation or perform a surgery edit with auto-eval enabled.</div>
        )}
      </div>
    </section>
  );
};
