import React, { useEffect, useState } from "react";
import { ModelSizes } from "../api";

const FIELDS: [keyof ModelSizes, string][] = [
  ["context", "context length (tokens)"],
  ["hidden", "width (hidden size)"],
  ["heads", "attention heads"],
  ["mlp", "MLP neurons"],
];

/** Rebuild the model with other sizes, or give it new words. */
export const ModelSize: React.FC<{
  sizes: ModelSizes;
  words: string[];
  disabled: boolean;
  onApply: (changes: Partial<ModelSizes> & { words?: string[] }) => void;
}> = ({ sizes, words, disabled, onApply }) => {
  const [values, setValues] = useState<Record<string, string>>({});
  const [added, setAdded] = useState("");
  // start again from the model's sizes whenever they change (apply, undo, checkout)
  useEffect(() => setValues({}), [sizes.context, sizes.hidden, sizes.heads, sizes.mlp]);
  const fresh = added.split(",").map((w) => w.trim()).filter(Boolean);
  const changes = Object.fromEntries(
    FIELDS.filter(([key]) => values[key] && Number(values[key]) !== sizes[key]).map(([key]) => [key, Number(values[key])])
  );
  return (
    <details className="card blocks-teach">
      <summary>Change the model's size</summary>
      <div className="row-wrap">
        {FIELDS.map(([key, label]) => (
          <label key={key} className="row dim">
            {label}
            <input className="input mono" type="number" style={{ width: 84 }} aria-label={label}
              value={values[key] ?? sizes[key]} onChange={(e) => setValues({ ...values, [key]: e.target.value })} />
          </label>
        ))}
      </div>
      <div className="row-wrap">
        <input className="input mono blocks-prompt" aria-label="New words" placeholder="new words, separated by commas"
          value={added} onChange={(e) => setAdded(e.target.value)} />
        <button type="button" className="btn btn-sm btn-warn"
          disabled={disabled || (!Object.keys(changes).length && !fresh.length)}
          onClick={() => {
            onApply(fresh.length ? { ...changes, words: fresh } : changes);
            setAdded("");
          }}>
          Rebuild
        </button>
      </div>
      <div className="dim">
        {sizes.vocab.toLocaleString()} word pieces{words.length ? `, including yours: ${words.join(", ")}` : ""}.
        Weights that still fit are kept. A new width or head count leaves the text nonsense until retrained, which is
        not practical on this machine. New positions and words are untrained. Do this before other edits; Undo
        brings the old model back.
      </div>
    </details>
  );
};
