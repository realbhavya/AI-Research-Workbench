import React from "react";
import { CopyIcon, DownloadIcon } from "../icons";

interface Props {
  title: string;
  script: string;
  filename: string;
  onCopy: () => void;
  onOpenInEditor?: () => void;
}

export const ScriptPane: React.FC<Props> = ({ title, script, filename, onCopy, onOpenInEditor }) => {
  const download = () => {
    const blob = new Blob([script], { type: "text/x-python;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <section className="pane" style={{ borderRight: "1px solid var(--border)" }}>
      <div className="pane-header">
        <span>{title}</span>
        <div className="row">
          {onOpenInEditor && (
            <button className="btn btn-sm" onClick={onOpenInEditor} disabled={!script}>
              Open in Editor
            </button>
          )}
          <button className="btn btn-sm" onClick={onCopy} disabled={!script}>
            <CopyIcon size={11} /> Copy
          </button>
          <button className="btn btn-sm" onClick={download} disabled={!script}>
            <DownloadIcon size={11} /> .py
          </button>
        </div>
      </div>
      <pre className="script-pre">{script || "# Load a model or graph to see the synced replay script."}</pre>
    </section>
  );
};
