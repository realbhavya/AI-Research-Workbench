import React, { useEffect, useState } from "react";
import { api } from "../api";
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

  useEffect(() => {
    if (!open) return;
    api.catalog().then((r) => setCatalog(r.models)).catch(() => {});
  }, [open]);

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
      <form className="modal-box" onClick={(e) => e.stopPropagation()} onSubmit={submit}>
        <div className="row" style={{ justifyContent: "space-between" }}>
          <strong>Load Local / Open-Weight Model</strong>
          <button type="button" className="btn btn-sm" onClick={onClose}>Close</button>
        </div>

        <div>
          <label className="field-label">Source Type</label>
          <select
            className="select"
            value={sourceType}
            onChange={(e) => setSourceType(e.target.value as SourceType)}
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
