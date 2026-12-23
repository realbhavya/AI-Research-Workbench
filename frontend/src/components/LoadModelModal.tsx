import React, { useEffect, useState } from "react";
import { api, type HfInfo, type HfModel } from "../api";
import type { CatalogModel, SourceType } from "../types";

interface Props {
  open: boolean;
  onClose: () => void;
  onLoaded: (modelId: string) => void;
  notify: (msg: string, isError?: boolean) => void;
}

export const LoadModelModal: React.FC<Props> = ({ open, onClose, onLoaded, notify }) => {
  const [catalog, setCatalog] = useState<CatalogModel[]>([]);
  const [sourceType, setSourceType] = useState<SourceType>("builtin");
  const [modelKey, setModelKey] = useState("xor_mlp");
  const [modelId, setModelId] = useState("");
  const [device, setDevice] = useState("cpu");
  const [checkpointPath, setCheckpointPath] = useState("");
  const [localOnly, setLocalOnly] = useState(false);
  const [loading, setLoading] = useState(false);

  const [query, setQuery] = useState("");
  const [results, setResults] = useState<HfModel[] | null>(null);
  const [info, setInfo] = useState<HfInfo | null>(null);
  const [searching, setSearching] = useState(false);

  const search = async () => {
    if (query.trim().length < 2) return;
    setSearching(true);
    try {
      setResults((await api.hfSearch(query.trim())).models);
    } catch (err) {
      notify(err instanceof Error ? err.message : String(err), true);
    } finally {
      setSearching(false);
    }
  };

  const pick = async (repoId: string) => {
    setModelKey(repoId);
    setInfo(null);
    try {
      setInfo(await api.hfInfo(repoId));
    } catch (err) {
      notify(err instanceof Error ? err.message : String(err), true);
    }
  };

  useEffect(() => {
    if (!open) return;
    api.catalog().then((r) => setCatalog(r.models)).catch(() => {});
  }, [open]);

  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [open, onClose]);

  if (!open) return null;

  const submit = async (e: React.FormEvent) => {
    e.preventDefault();
    setLoading(true);
    try {
      const res = await api.loadModel({
        model_key: modelKey.trim(),
        source_type: sourceType,
        model_id: modelId.trim() || undefined,
        device: device || undefined,
        checkpoint_path: sourceType === "safetensors_overlay" ? checkpointPath.trim() : undefined,
        local_files_only: localOnly,
      });
      notify(`Loaded '${res.model_id}' (${res.model_key}) on ${res.device}.`);
      onLoaded(res.model_id);
      onClose();
    } catch (err) {
      notify(err instanceof Error ? err.message : String(err), true);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <form className="modal-box" role="dialog" aria-modal="true" aria-label="Load a model"
        onClick={(e) => e.stopPropagation()} onSubmit={submit}>
        <div className="row" style={{ justifyContent: "space-between" }}>
          <strong>Load Local / Open-Weight Model</strong>
          <button type="button" className="btn btn-sm" onClick={onClose}>Close</button>
        </div>

        <div>
          <label className="field-label">Source Type</label>
          <select
            className="select"
            autoFocus
            value={sourceType}
            onChange={(e) => {
              const next = e.target.value as SourceType;
              setSourceType(next);
              if (next === "builtin") setModelKey("xor_mlp");
              setInfo(null);
            }}
          >
            <option value="builtin">Built-in (xor_mlp, mod_add_mlp, gpt2)</option>
            <option value="huggingface">Hugging Face repo / local folder</option>
            <option value="safetensors_overlay">Safetensors / .pt overlay</option>
          </select>
        </div>

        {sourceType === "builtin" ? (
          <div>
            <label className="field-label">Catalog Model</label>
            <select
              className="select"
              value={modelKey}
              onChange={(e) => setModelKey(e.target.value)}
            >
              {catalog.length > 0 ? (
                catalog.map((m) => (
                  <option key={m.model_key} value={m.model_key}>
                    {m.title} — {m.hardware}
                  </option>
                ))
              ) : (
                <>
                  <option value="xor_mlp">XOR Toy MLP (2 → 6 → 6 → 1)</option>
                  <option value="mod_add_mlp">Modular Addition MLP (10 → 16 → 16 → 5)</option>
                  <option value="gpt2">GPT-2 Small (~124M)</option>
                </>
              )}
            </select>
          </div>
        ) : (
          <div>
            <label className="field-label">Model Key / HF Repo / Local Path</label>
            <input
              className="input mono"
              value={modelKey}
              onChange={(e) => setModelKey(e.target.value)}
              placeholder="e.g. gpt2 or C:/models/my-lm"
              required
            />
          </div>
        )}

        {sourceType === "huggingface" && (
          <div>
            <label className="field-label">Search Hugging Face (your search text is sent to huggingface.co)</label>
            <div className="row">
              <input
                className="input"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter") {
                    e.preventDefault();
                    search();
                  }
                }}
                placeholder="e.g. tiny gpt2"
              />
              <button type="button" className="btn" onClick={search} disabled={searching}>
                {searching ? "Searching..." : "Search"}
              </button>
            </div>
            {results && (
              <div className="hf-results">
                {results.length === 0 && <div className="dim">No text-generation models found.</div>}
                {results.map((m) => (
                  <button
                    type="button"
                    key={m.repo_id}
                    className={`item-row ${modelKey === m.repo_id ? "selected" : ""}`}
                    onClick={() => pick(m.repo_id)}
                  >
                    <span className="mono">{m.repo_id}</span>
                    <span className="dim">{m.downloads.toLocaleString()} downloads</span>
                  </button>
                ))}
              </div>
            )}
            {info && info.repo_id === modelKey && (
              <div className="dim" style={{ marginTop: 6 }}>
                Download size: <strong>{info.size_bytes < 1e9 ? `${Math.ceil(info.size_bytes / 1e6)} MB` : `${(info.size_bytes / 1e9).toFixed(2)} GB`}</strong>. It needs more
                memory than that to run.
                {info.gated && " Gated model: accept its terms on huggingface.co, then run `hf auth login` in a terminal."}
                {info.custom_code && " It ships custom code, which this app will not run, so it may fail to load."}
              </div>
            )}
          </div>
        )}

        {sourceType === "safetensors_overlay" && (
          <div>
            <label className="field-label">Checkpoint Overlay Path (.safetensors / .pt)</label>
            <input
              className="input mono"
              value={checkpointPath}
              onChange={(e) => setCheckpointPath(e.target.value)}
              placeholder="e.g. ./deltas.safetensors"
              required
            />
          </div>
        )}

        <div className="row">
          <div style={{ flex: 1 }}>
            <label className="field-label">Custom Model ID (optional)</label>
            <input
              className="input mono"
              value={modelId}
              onChange={(e) => setModelId(e.target.value)}
              placeholder="e.g. xor_a"
            />
          </div>
          <div style={{ width: 130 }}>
            <label className="field-label">Device</label>
            <select className="select" value={device} onChange={(e) => setDevice(e.target.value)}>
              <option value="cpu">cpu</option>
              <option value="cuda">cuda</option>
              <option value="mps">mps</option>
              <option value="">auto</option>
            </select>
          </div>
        </div>

        <label className="row dim" style={{ cursor: "pointer" }}>
          <input
            type="checkbox"
            checked={localOnly}
            onChange={(e) => setLocalOnly(e.target.checked)}
          />
          local_files_only (strict offline mode)
        </label>

        <div className="row" style={{ justifyContent: "flex-end" }}>
          <button type="button" className="btn" onClick={onClose}>Cancel</button>
          <button type="submit" className="btn btn-primary" disabled={loading}>
            {loading ? "Loading..." : "Load Model"}
          </button>
        </div>
      </form>
    </div>
  );
};
