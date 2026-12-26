import React, { useState } from "react";
import { BranchIcon, CpuIcon, PlusIcon, TrashIcon } from "../icons";
import type {
  BranchInfo,
  GraphSnapshotInfo,
  LoadedModelSummary,
  PresetInfo,
} from "../types";

interface Props {
  models: LoadedModelSummary[];
  activeModelId: string | null;
  onSelectModel: (id: string) => void;
  onUnloadModel: (id: string) => void;
  onExportLog: () => void;
  onOpenLoadModal: () => void;
  activeBranch: string;
  branches: BranchInfo[];
  onCommitBranch: (name: string, message: string) => Promise<void>;
  onCheckoutBranch: (name: string) => Promise<void>;
  presets: PresetInfo[];
  onSavePreset: (name: string, desc: string) => Promise<void>;
  onApplyPreset: (id: string) => Promise<void>;
  onDeletePreset: (id: string) => Promise<void>;
  activeGraphId: string;
  snapshots: GraphSnapshotInfo[];
  onSaveSnapshot: (name: string, msg: string) => Promise<void>;
  onRestoreSnapshot: (name: string) => Promise<void>;
}

/** Lets a clickable row be reached with Tab and pressed with Enter or Space. */
const press = (go: () => void) => ({
  role: "button",
  tabIndex: 0,
  onClick: go,
  onKeyDown: (e: React.KeyboardEvent) => {
    if (e.target !== e.currentTarget || (e.key !== "Enter" && e.key !== " ")) return;
    e.preventDefault();
    go();
  },
});

export const SidebarPane: React.FC<Props> = ({
  models,
  activeModelId,
  onSelectModel,
  onUnloadModel,
  onExportLog,
  onOpenLoadModal,
  activeBranch,
  branches,
  onCommitBranch,
  onCheckoutBranch,
  presets,
  onSavePreset,
  onApplyPreset,
  onDeletePreset,
  activeGraphId,
  snapshots,
  onSaveSnapshot,
  onRestoreSnapshot,
}) => {
  const [branchName, setBranchName] = useState("");
  const [branchMsg, setBranchMsg] = useState("");
  const [presetName, setPresetName] = useState("");
  const [snapName, setSnapName] = useState("");

  return (
    <aside className="pane" data-tour="left-sidebar">
      <div className="pane-header">
        <span>Node Palette &amp; State</span>
        <button className="btn btn-sm btn-primary" onClick={onOpenLoadModal}>
          <PlusIcon size={12} /> Model
        </button>
      </div>

      <div className="pane-scroll">
        {/* Loaded Models */}
        <div className="card">
          <div className="card-title">
            <span className="row"><CpuIcon size={12} /> Loaded Models</span>
            <span className="badge">{models.length}</span>
          </div>
          {models.length === 0 ? (
            <div className="dim">No models loaded. Click + Model to start.</div>
          ) : (
            models.map((m) => (
              <div key={m.model_id} className={`item-row ${activeModelId === m.model_id ? "selected" : ""}`}>
                {/* two sibling buttons, not one inside another: screen readers cannot reach a nested one */}
                <button type="button" className="item-row-main" aria-pressed={activeModelId === m.model_id}
                  onClick={() => onSelectModel(m.model_id)}>
                  <div style={{ minWidth: 0 }}>
                    <div className="row" style={{ gap: 6 }}><span className="palette-accent-dot" /><span className="mono" style={{ fontWeight: 600 }}>{m.model_id}</span></div>
                    <div className="dim">{m.model_key} · {m.device} · {m.total_params.toLocaleString()}p</div>
                  </div>
                  <span className="badge blue">{m.branch}</span>
                </button>
                <button type="button" className="icon-btn" aria-label={`Unload ${m.model_id}`}
                  title="Unload: frees its GPU and CPU memory. Committed branches stay saved."
                  onClick={() => onUnloadModel(m.model_id)}>
                  ✕
                </button>
              </div>
            ))
          )}
          <button type="button" className="btn btn-sm" onClick={onExportLog}
            title="Every run and change so far, with its exact request and the software versions, as Markdown">
            Download experiment log
          </button>
        </div>

        {/* Delta Branches (Level 1) */}
        <div className="card">
          <div className="card-title">
            <span className="row"><BranchIcon size={12} /> Delta Branches</span>
            <span className="badge green">{activeBranch || "—"}</span>
          </div>
          {!activeModelId ? (
            <div className="dim">Select a model to manage branches.</div>
          ) : (
            <>
              <div style={{ display: "flex", flexDirection: "column", gap: 4 }}>
                {branches.map((b) => (
                  <div
                    key={b.name}
                    className={`item-row ${b.name === activeBranch ? "selected" : ""}`}
                    {...press(() => onCheckoutBranch(b.name))}
                    title={b.message || b.name}
                  >
                    <div style={{ minWidth: 0 }}>
                      <div className="row" style={{ gap: 6 }}><span className="palette-accent-dot green" /><span className="mono">{b.name}</span></div>
                      <div className="dim">
                        {b.delta_bytes}B · {b.slices_count}sl · {b.extra_connections_count}sk
                      </div>
                    </div>
                    {b.name === activeBranch && <span className="badge green">HEAD</span>}
                  </div>
                ))}
              </div>
              <input
                className="input mono"
                placeholder="new-branch-name"
                value={branchName}
                onChange={(e) => setBranchName(e.target.value)}
              />
              <div className="row">
                <input
                  className="input"
                  placeholder="commit message"
                  value={branchMsg}
                  onChange={(e) => setBranchMsg(e.target.value)}
                />
                <button
                  className="btn btn-sm btn-primary"
                  disabled={!branchName.trim()}
                  onClick={async () => {
                    await onCommitBranch(branchName.trim(), branchMsg.trim());
                    setBranchName("");
                    setBranchMsg("");
                  }}
                >
                  Commit
                </button>
              </div>
            </>
          )}
        </div>

        {/* Dormancy Presets */}
        <div className="card">
          <div className="card-title">
            <span>Dormancy Presets</span>
            <span className="badge">{presets.length}</span>
          </div>
          {!activeModelId ? (
            <div className="dim">Select a model for presets.</div>
          ) : (
            <>
              {presets.map((p) => (
                <div key={p.id} className="item-row" style={{ cursor: "default" }}>
                  <div style={{ minWidth: 0, flex: 1 }}>
                    <div className="mono">{p.name}</div>
                    {p.description && <div className="dim">{p.description}</div>}
                  </div>
                  <button className="btn btn-sm" onClick={() => onApplyPreset(p.id)}>
                    Apply
                  </button>
                  <button
                    className="btn btn-sm btn-danger"
                    onClick={() => onDeletePreset(p.id)}
                    title="Delete preset"
                  >
                    <TrashIcon size={11} />
                  </button>
                </div>
              ))}
              <div className="row">
                <input
                  className="input"
                  placeholder="preset name"
                  value={presetName}
                  onChange={(e) => setPresetName(e.target.value)}
                />
                <button
                  className="btn btn-sm"
                  disabled={!presetName.trim()}
                  onClick={async () => {
                    await onSavePreset(presetName.trim(), "Saved from active soft masks");
                    setPresetName("");
                  }}
                >
                  Save
                </button>
              </div>
            </>
          )}
        </div>

        {/* Graph Snapshots (Level 2) */}
        <div className="card">
          <div className="card-title">
            <span>Graph Snapshots</span>
            <span className="badge purple">{activeGraphId || "—"}</span>
          </div>
          {snapshots.map((s) => (
            <div key={s.snapshot_name} className="item-row" style={{ cursor: "default" }}>
              <div style={{ minWidth: 0, flex: 1 }}>
                <div className="row" style={{ gap: 6 }}><span className="palette-accent-dot purple" /><span className="mono">{s.snapshot_name}</span></div>
                <div className="dim">
                  {Object.entries(s.pinned_branches)
                    .map(([k, v]) => `${k}:${v}`)
                    .join(", ")}
                </div>
              </div>
              <button
                className="btn btn-sm"
                onClick={() => onRestoreSnapshot(s.snapshot_name)}
              >
                Restore
              </button>
            </div>
          ))}
          <div className="row">
            <input
              className="input mono"
              placeholder="snapshot_v1"
              value={snapName}
              onChange={(e) => setSnapName(e.target.value)}
            />
            <button
              className="btn btn-sm"
              disabled={!snapName.trim() || !activeGraphId}
              onClick={async () => {
                await onSaveSnapshot(snapName.trim(), "UI snapshot");
                setSnapName("");
              }}
            >
              Pin
            </button>
          </div>
        </div>
      </div>
    </aside>
  );
};
