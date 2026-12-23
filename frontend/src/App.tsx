import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  OnboardingTutorial,
  TUTORIAL_STORAGE_KEY,
  isTutorialAutoShownThisSession,
  isTutorialCompleted,
  markTutorialAutoShownThisSession,
  setTutorialCompleted,
  type TutorialStep,
} from "./components/OnboardingTutorial";
import { api, BUSY_EVENT } from "./api";
import { CodeEditorPane } from "./components/CodeEditorPane";
import { DiffLabPane } from "./components/DiffLabPane";
import { InspectorPane } from "./components/InspectorPane";
import { LoadModelModal } from "./components/LoadModelModal";
import { MultiModelCanvas } from "./components/MultiModelCanvas";
import { ScriptPane } from "./components/ScriptPane";
import { SidebarPane } from "./components/SidebarPane";
import { SingleModelCanvas } from "./components/SingleModelCanvas";
import { TracerPane } from "./components/TracerPane";
import { BridgePane } from "./components/BridgePane";
import {
  ActivityIcon,
  ChevronDownIcon,
  ChevronUpIcon,
  CodeIcon,
  CpuIcon,
  DiffIcon,
  GitMergeIcon,
  HelpCircleIcon,
  LayersIcon,
  MoonIcon,
  NetworkIcon,
  PanelLeftIcon,
  PanelRightIcon,
  PlusIcon,
  SunIcon,
  TerminalIcon,
} from "./icons";
import type {
  BranchInfo,
  DormancyMode,
  EdgeMode,
  EvalDiffResponse,
  GraphCascadeEvalResponse,
  GraphSnapshotInfo,
  LoadedModelSummary,
  ModelGraphDef,
  PrecisionMode,
  PresetInfo,
  SelectedCell,
  SkipMode,
  SuggestMethod,
  Zoom0Response,
  Zoom1Response,
  Zoom2Response,
} from "./types";

export default function App() {
  const [online, setOnline] = useState(false);
  const [mode, setMode] = useState<"single" | "tracer" | "code" | "multi" | "bridge">("single");
  const [wsLive, setWsLive] = useState(false);
  const [loadOpen, setLoadOpen] = useState(false);
  const [toast, setToast] = useState<{ msg: string; isError: boolean } | null>(null);
  const [theme, setTheme] = useState<"dark" | "light">(() => {
    try {
      return localStorage.getItem("wb_theme") === "light" ? "light" : "dark";
    } catch {
      return "dark";
    }
  });
  const [leftOpen, setLeftOpen] = useState(true);
  const [rightOpen, setRightOpen] = useState(true);
  const [dockOpen, setDockOpen] = useState(false);
  const [helpOpen, setHelpOpen] = useState(false);
  const helpMenuRef = useRef<HTMLDivElement | null>(null);
  const [tutorialOpen, setTutorialOpen] = useState(false);
  const [showTourOnNextLaunch, setShowTourOnNextLaunch] = useState<boolean>(
    () => !isTutorialCompleted()
  );
  const autoTourFiredRef = useRef(false);
  const prevLayoutRef = useRef<{
    leftOpen: boolean;
    rightOpen: boolean;
    dockOpen: boolean;
    mode: "single" | "tracer" | "code" | "multi" | "bridge";
  } | null>(null);

  // Sync completion preference across tabs
  useEffect(() => {
    const onStorage = (e: StorageEvent) => {
      if (e.key === TUTORIAL_STORAGE_KEY) {
        setShowTourOnNextLaunch(e.newValue !== "true");
      }
    };
    window.addEventListener("storage", onStorage);
    return () => window.removeEventListener("storage", onStorage);
  }, []);

  // Close Help/Settings popover on outside click or Escape
  useEffect(() => {
    if (!helpOpen) return;
    const onPointerDown = (e: MouseEvent) => {
      if (helpMenuRef.current && !helpMenuRef.current.contains(e.target as Node)) {
        setHelpOpen(false);
      }
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setHelpOpen(false);
    };
    window.addEventListener("mousedown", onPointerDown);
    window.addEventListener("keydown", onKey);
    return () => {
      window.removeEventListener("mousedown", onPointerDown);
      window.removeEventListener("keydown", onKey);
    };
  }, [helpOpen]);

  // Auto-open tutorial exactly once on first launch. Flip guards inside timeout so
  // React 18 StrictMode double-mounts, rotations, or resumes never trigger it twice.
  useEffect(() => {
    if (
      autoTourFiredRef.current ||
      loadOpen ||
      isTutorialAutoShownThisSession() ||
      isTutorialCompleted()
    ) {
      return;
    }
    const timer = window.setTimeout(() => {
      if (
        autoTourFiredRef.current ||
        isTutorialAutoShownThisSession() ||
        isTutorialCompleted()
      ) {
        return;
      }
      autoTourFiredRef.current = true;
      markTutorialAutoShownThisSession();
      prevLayoutRef.current = { leftOpen, rightOpen, dockOpen, mode };
      setTutorialOpen(true);
    }, 240);
    return () => window.clearTimeout(timer);
    // Intentionally evaluated only on initial mount / loadOpen transitions
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [loadOpen]);

  const handleReplayTutorial = useCallback(() => {
    setHelpOpen(false);
    prevLayoutRef.current = { leftOpen, rightOpen, dockOpen, mode };
    markTutorialAutoShownThisSession();
    setTutorialOpen(true);
  }, [leftOpen, rightOpen, dockOpen, mode]);

  const handleFinishTutorial = useCallback((dontShowAgain?: boolean) => {
    autoTourFiredRef.current = true;
    markTutorialAutoShownThisSession();
    if (typeof dontShowAgain === "boolean") {
      setShowTourOnNextLaunch(!dontShowAgain);
    }
    setTutorialOpen(false);
    if (prevLayoutRef.current) {
      setLeftOpen(prevLayoutRef.current.leftOpen);
      setRightOpen(prevLayoutRef.current.rightOpen);
      setDockOpen(prevLayoutRef.current.dockOpen);
      setMode(prevLayoutRef.current.mode);
      prevLayoutRef.current = null;
    }
  }, []);

  const handleToggleShowTourNextLaunch = useCallback((showNext: boolean) => {
    setTutorialCompleted(!showNext);
    setShowTourOnNextLaunch(showNext);
  }, []);

  const tutorialSteps = useMemo<TutorialStep[]>(
    () => [
      {
        id: "welcome",
        title: "Welcome to AI Workbench",
        badge: "Quick Tour",
        body: "Inspect neural weights, trace activations, edit PyTorch modules in sync, wire multi-model graphs, and run model merges—all locally.",
        placement: "center",
        offlineHint:
          "Backend API is currently offline. You can finish this tour now and connect your local server when ready.",
      },
      {
        id: "load",
        title: "Load a Model First",
        badge: "Primary Action",
        selector: '[data-tour="load-btn"]',
        placement: "bottom",
        allowTargetClick: true,
        body: "Click Load to spin up a built-in toy sandbox (XOR MLP, Modular Transformer, or Digit CNN) or import local .safetensors / .pt / Hugging Face weights.",
        emptyHint:
          "No model is loaded yet—starting with xor_mlp lets you test every pane in milliseconds.",
        offlineHint:
          "Start the FastAPI backend first so the model catalog can populate when you click Load.",
        actionLabel: "Open Load Model",
        onAction: () => {
          handleFinishTutorial();
          setLoadOpen(true);
        },
      },
      {
        id: "modes",
        title: "Workspace Mode Switcher",
        selector: '[data-tour="mode-switcher"]',
        placement: "bottom",
        body: "Switch between Model (semantic graph zoom), Tracer (activations & patching), Code (synced editor), Graph (multi-model canvas), and Bridge (merging & adapters).",
      },
      {
        id: "sidebar",
        title: "Palette, Branches & Presets",
        selector: '[data-tour="left-sidebar"]',
        placement: "right",
        body: "Manage loaded models, Git-style delta branches, saved dormancy presets, and graph snapshots from the left rail.",
      },
      {
        id: "canvas",
        title: "Interactive Graph & Semantic Zoom",
        selector: '[data-tour="canvas"]',
        placement: "center",
        body: "Zoom 0 shows the macro graph, Zoom 1 shows layer heatmaps, and Zoom 2 drills down into exact neuron/edge weights. Double-click any node to drill in.",
        emptyHint:
          "Empty canvas state: once you load a model, its layers appear here.",
      },
      {
        id: "inspector",
        title: "Inspector & Dormancy Surgery",
        selector: '[data-tour="right-inspector"]',
        placement: "left",
        body: "Mutate weights and biases, apply Soft-Mute / Hard-Zero / Physical Slice, add skip connections, toggle precision, or run opt-in Suggest Dormant Candidates.",
      },
      {
        id: "dock",
        title: "Script, Diff Lab & Help",
        selector: '[data-tour="bottom-dock"]',
        placement: "top",
        body: "Expand the bottom dock for the live Python surgery script, baseline-vs-edited Diff Lab, and Quick Eval. Open the ? Help menu anytime to replay this tour.",
      },
    ],
    [handleFinishTutorial]
  );

  const handlePrepareTutorialStep = useCallback((step: TutorialStep) => {
    if (step.id === "sidebar") setLeftOpen(true);
    if (step.id === "canvas") setMode("single");
    if (step.id === "inspector") setRightOpen(true);
    if (step.id === "dock") setDockOpen(true);
  }, []);

  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
    try {
      localStorage.setItem("wb_theme", theme);
    } catch {
      /* ignore storage errors */
    }
  }, [theme]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key === "\\") {
        e.preventDefault();
        setLeftOpen((prev) => {
          const next = !prev;
          setRightOpen(next);
          return next;
        });
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  const [models, setModels] = useState<LoadedModelSummary[]>([]);
  const [activeModelId, setActiveModelId] = useState<string | null>(null);
  const [zoom, setZoom] = useState<0 | 1 | 2>(0);
  const [zoom0, setZoom0] = useState<Zoom0Response | null>(null);
  const [zoom1, setZoom1] = useState<Zoom1Response | null>(null);
  const [zoom2, setZoom2] = useState<Zoom2Response | null>(null);
  const [selectedLayer, setSelectedLayer] = useState<string | null>(null);
  const [outStart, setOutStart] = useState(0);
  const [inStart, setInStart] = useState(0);
  const [outCount, setOutCount] = useState(16);
  const [inCount, setInCount] = useState(16);
  const [selectedCell, setSelectedCell] = useState<SelectedCell | null>(null);
  const [codeJumpTarget, setCodeJumpTarget] = useState<{ layer: string; ts: number } | null>(null);
  const [codePendingTab, setCodePendingTab] = useState<{ tab: "editor" | "script" | "bench" | "export"; ts: number } | null>(null);

  const [activeBranch, setActiveBranch] = useState("");
  const [branches, setBranches] = useState<BranchInfo[]>([]);
  const [presets, setPresets] = useState<PresetInfo[]>([]);
  const [modelScript, setModelScript] = useState("");
  const [evalDiff, setEvalDiff] = useState<EvalDiffResponse | null>(null);

  const [graphs, setGraphs] = useState<ModelGraphDef[]>([]);
  const [activeGraphId, setActiveGraphId] = useState("");
  const [snapshots, setSnapshots] = useState<GraphSnapshotInfo[]>([]);
  const [graphScript, setGraphScript] = useState("");
  const [cascadeDiff, setCascadeDiff] = useState<GraphCascadeEvalResponse | null>(null);

  // An eval result belongs to the model it ran on.
  useEffect(() => setEvalDiff(null), [activeModelId]);

  const notify = useCallback((msg: string, isError = false) => {
    setToast({ msg, isError });
    window.setTimeout(() => {
      setToast((prev) => (prev?.msg === msg ? null : prev));
    }, 4500);
  }, []);

  const [busy, setBusy] = useState(false);
  useEffect(() => {
    const onBusy = (e: Event) => setBusy((e as CustomEvent<number>).detail > 0);
    window.addEventListener(BUSY_EVENT, onBusy);
    return () => window.removeEventListener(BUSY_EVENT, onBusy);
  }, []);

  // Narrow windows: side panels start closed and open as drawers over the canvas.
  const [narrow, setNarrow] = useState(() => window.matchMedia("(max-width: 1100px)").matches);
  useEffect(() => {
    const query = window.matchMedia("(max-width: 1100px)");
    const apply = () => {
      setNarrow(query.matches);
      setLeftOpen(!query.matches);
      setRightOpen(!query.matches);
    };
    apply();
    query.addEventListener("change", apply);
    return () => query.removeEventListener("change", apply);
  }, []);

  const toggleLeft = () => {
    if (narrow && !leftOpen) setRightOpen(false);
    setLeftOpen(!leftOpen);
  };
  const toggleRight = () => {
    if (narrow && !rightOpen) setLeftOpen(false);
    setRightOpen(!rightOpen);
  };

  const refreshModels = useCallback(async () => {
    const res = await api.listModels();
    setModels(res.models);
    if (!activeModelId && res.models.length > 0) {
      setActiveModelId(res.models[0].model_id);
    }
  }, [activeModelId]);

  const refreshGraphs = useCallback(async () => {
    const res = await api.listGraphs();
    setGraphs(res.graphs);
    if (!activeGraphId && res.graphs.length > 0) {
      setActiveGraphId(res.graphs[0].graph_id);
    }
  }, [activeGraphId]);

  const refreshActiveModel = useCallback(
    async (mid: string | null, layerHint?: string | null) => {
      if (!mid) return;
      try {
        const [g0, br, pr, sc] = await Promise.all([
          api.getZoom0(mid),
          api.listBranches(mid),
          api.listPresets(mid),
          api.getModelScript(mid),
        ]);
        setZoom0(g0);
        setActiveBranch(br.active_branch);
        setBranches(br.branches);
        setPresets(pr.presets);
        setModelScript(sc.script);

        const targetLayer =
          layerHint && g0.nodes.some((n) => n.id === layerHint)
            ? layerHint
            : selectedLayer && g0.nodes.some((n) => n.id === selectedLayer)
            ? selectedLayer
            : g0.nodes[0]?.id ?? null;
        setSelectedLayer(targetLayer);

        if (targetLayer) {
          const [g1, g2] = await Promise.all([
            api.getZoom1(mid, targetLayer),
            api.getZoom2(mid, targetLayer, outStart, outCount, inStart, inCount),
          ]);
          setZoom1(g1);
          setZoom2(g2);
        }
      } catch (err) {
        notify(err instanceof Error ? err.message : String(err), true);
      }
    },
    [selectedLayer, outStart, outCount, inStart, inCount, notify]
  );

  useEffect(() => {
    const init = async () => {
      try {
        await api.health();
        setOnline(true);
        await Promise.all([refreshModels(), refreshGraphs()]);
      } catch {
        setOnline(false);
      }
    };
    init();
  }, [refreshModels, refreshGraphs]);


  useEffect(() => {
    let closed = false;
    let ws: WebSocket | null = null;
    try {
      const proto = window.location.protocol === "https:" ? "wss" : "ws";
      ws = new WebSocket(`${proto}://${window.location.host}/ws/live`);
      ws.onopen = () => {
        if (!closed) setWsLive(true);
      };
      ws.onclose = () => {
        if (!closed) setWsLive(false);
      };
      ws.onerror = () => {
        if (!closed) setWsLive(false);
      };
      ws.onmessage = (msg) => {
        const event = String(JSON.parse(msg.data).event);
        // These change the model; reads such as traces do not need a reload.
        if (/^(steering|arch|script|precision)_/.test(event)) live.current.refresh();
      };
    } catch {
      setWsLive(false);
    }
    return () => {
      closed = true;
      ws?.close();
    };
  }, []);

  useEffect(() => {
    if (activeModelId) refreshActiveModel(activeModelId);
  }, [activeModelId, outStart, outCount, inStart, inCount]); // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    if (!activeGraphId) {
      setSnapshots([]);
      setGraphScript("");
      return;
    }
    Promise.all([api.listSnapshots(activeGraphId), api.getGraphScript(activeGraphId)])
      .then(([sn, sc]) => {
        setSnapshots(sn.snapshots);
        setGraphScript(sc.script);
      })
      .catch(() => {});
  }, [activeGraphId, graphs]);

  const handleSelectLayer = async (layer: string) => {
    setSelectedLayer(layer);
    setOutStart(0);
    setInStart(0);
    setSelectedCell(null);
    if (activeModelId) {
      try {
        const [g1, g2] = await Promise.all([
          api.getZoom1(activeModelId, layer),
          api.getZoom2(activeModelId, layer, 0, outCount, 0, inCount),
        ]);
        setZoom1(g1);
        setZoom2(g2);
      } catch (err) {
        notify(err instanceof Error ? err.message : String(err), true);
      }
    }
  };

  const handleEditParam = async (
    layer: string,
    param: "weight" | "bias",
    index: number[],
    value: number,
    runEval: boolean
  ) => {
    if (!activeModelId) return;
    try {
      const res = await api.editParam(activeModelId, { layer, param, index, value, run_eval: runEval });
      if (res.impact_diff) setEvalDiff(res.impact_diff);
      await refreshActiveModel(activeModelId, layer);
      notify(`Updated ${layer}.${param}[${index.join(",")}] = ${value}`);
    } catch (err) {
      notify(err instanceof Error ? err.message : String(err), true);
    }
  };

  const handleEditEdge = async (
    layer: string,
    outIdx: number,
    inIdx: number,
    edgeMode: EdgeMode,
    runEval: boolean
  ) => {
    if (!activeModelId) return;
    try {
      const res = await api.editEdge(activeModelId, { layer, out_idx: outIdx, in_idx: inIdx, mode: edgeMode, run_eval: runEval });
      if (res.impact_diff) setEvalDiff(res.impact_diff);
      await refreshActiveModel(activeModelId, layer);
      notify(`Edge ${layer}[${outIdx},${inIdx}] → ${edgeMode}`);
    } catch (err) {
      notify(err instanceof Error ? err.message : String(err), true);
    }
  };

  const handleApplyDormancy = async (
    layer: string,
    dMode: DormancyMode,
    selector: string,
    solo: boolean,
    nextLayer: string | undefined,
    runEval: boolean
  ) => {
    if (!activeModelId) return;
    try {
      const res = await api.applyDormancy(activeModelId, {
        layer,
        mode: dMode,
        selector,
        solo,
        next_layer: nextLayer,
        run_eval: runEval,
      });
      if (res.impact_diff) setEvalDiff(res.impact_diff);
      await Promise.all([refreshModels(), refreshActiveModel(activeModelId, layer)]);
      notify(`Applied ${dMode} on ${layer}.`);
    } catch (err) {
      notify(err instanceof Error ? err.message : String(err), true);
    }
  };

  const handleSuggestDormancy = async (layer: string, method: SuggestMethod, topK: number) => {
    if (!activeModelId) throw new Error("No model selected.");
    const res = await api.suggestDormancy(activeModelId, { layer, method, top_k: topK });
    notify(`Scanned ${res.candidates.length} read-only candidate(s) via ${method}.`);
    return res;
  };

  const handleAddSkip = async (
    src: string,
    dst: string,
    sMode: SkipMode,
    alpha: number,
    runEval: boolean,
    cid?: string
  ) => {
    if (!activeModelId) return;
    try {
      const res = await api.addSkip(activeModelId, {
        source_layer: src,
        target_layer: dst,
        mode: sMode,
        alpha,
        connection_id: cid,
        run_eval: runEval,
      });
      if (res.impact_diff) setEvalDiff(res.impact_diff);
      await refreshActiveModel(activeModelId);
      notify(cid ? `Skip '${cid}' strength set to ${alpha}.` : `Added ${sMode} skip ${src} → ${dst}.`);
    } catch (err) {
      notify(err instanceof Error ? err.message : String(err), true);
    }
  };

  const handleRemoveSkip = async (cid: string, runEval: boolean) => {
    if (!activeModelId) return;
    try {
      const res = await api.removeSkip(activeModelId, { connection_id: cid, run_eval: runEval });
      if (res.impact_diff) setEvalDiff(res.impact_diff);
      await refreshActiveModel(activeModelId);
      notify(`Removed skip '${cid}'.`);
    } catch (err) {
      notify(err instanceof Error ? err.message : String(err), true);
    }
  };

  const handleSetPrecision = async (layer: string, precision: PrecisionMode, runEval: boolean) => {
    if (!activeModelId) return;
    try {
      const res = await api.setPrecision(activeModelId, { layer, precision, run_eval: runEval });
      if (res.impact_diff) setEvalDiff(res.impact_diff);
      await refreshActiveModel(activeModelId, layer);
      notify(`Set ${layer} precision → ${precision}`);
    } catch (err) {
      notify(err instanceof Error ? err.message : String(err), true);
    }
  };

  const handleJumpToCode = (layer: string) => {
    setSelectedLayer(layer);
    setMode("code");
    setCodePendingTab({ tab: "editor", ts: Date.now() });
    setCodeJumpTarget({ layer, ts: Date.now() });
  };

  const handleRunEval = async (prompt?: string) => {
    if (!activeModelId) return;
    try {
      const res = await api.evalModel(activeModelId, { prompt });
      setEvalDiff(res);
      await refreshActiveModel(activeModelId);
      notify(res.summary);
    } catch (err) {
      notify(err instanceof Error ? err.message : String(err), true);
    }
  };

  const handleUndo = async () => {
    // the Graph tab has its own undo; don't change a model the user can't see
    if (mode === "multi" || !activeModelId || !zoom0?.undo_depth) return;
    try {
      await api.undo(activeModelId);
      await Promise.all([refreshModels(), refreshActiveModel(activeModelId)]);
      notify("Undid the last change.");
    } catch (err) {
      notify(err instanceof Error ? err.message : String(err), true);
    }
  };

  const handleLoadDemo = async () => {
    try {
      await api.loadModel({ model_key: "xor_mlp", source_type: "builtin", device: "cpu" });
      await refreshModels();
      setActiveModelId("xor_mlp");
    } catch (err) {
      notify(err instanceof Error ? err.message : String(err), true);
    }
  };

  // Latest handlers for the long-lived keyboard and WebSocket listeners.
  const live = useRef({ undo: handleUndo, refresh: () => {} });
  live.current = {
    undo: handleUndo,
    refresh: () => {
      refreshModels().catch(() => {});
      refreshActiveModel(activeModelId);
    },
  };

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const el = e.target as HTMLElement;
      if (el.isContentEditable || /^(INPUT|TEXTAREA|SELECT)$/.test(el.tagName)) return;
      if (document.querySelector('[role="dialog"]')) return; // shortcuts don't act behind a dialog
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z" && !e.shiftKey) {
        e.preventDefault();
        live.current.undo();
      } else if (!e.ctrlKey && !e.metaKey && !e.altKey && /^[1-5]$/.test(e.key)) {
        setMode((["single", "tracer", "code", "multi", "bridge"] as const)[Number(e.key) - 1]);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  const activeScript = mode === "multi" ? graphScript : modelScript;
  const activeScriptTitle =
    mode === "multi"
      ? `Graph Script · ${activeGraphId || "—"}`
      : `Session Script · ${activeModelId || "—"} (${activeBranch || "—"})`;

  const wsGridClass = `workspace-grid${leftOpen ? "" : " no-left"}${rightOpen ? "" : " no-right"}`;

  return (
    <div className="app-shell">
      {busy && <div className="busy-bar" role="progressbar" aria-label="Working" />}
      <header className="topbar">
        {/* Left floating cluster: Brand + sidebar toggles */}
        <div className="topbar-cluster">
          <div className="brand">
            <span className="brand-mark">
              <LayersIcon size={13} />
            </span>
            <span className="lbl">AI Workbench</span>
          </div>
          <span className="workflow-crumb" title="Active target">
            {mode === "multi" ? (
              <>graph / <strong>{activeGraphId || "untitled"}</strong></>
            ) : mode === "bridge" ? (
              <>bridge / <strong>{models.length} loaded</strong></>
            ) : (
              <>
                <strong>{activeModelId || "no-model"}</strong>
                {activeBranch ? `:${activeBranch}` : ""}
              </>
            )}
          </span>
          <span className="topbar-divider" />
          <button
            className={`icon-btn ${leftOpen ? "active" : ""}`}
            onClick={toggleLeft}
            title="Toggle Node Palette (Ctrl+\\)"
          >
            <PanelLeftIcon size={14} />
          </button>
          <button
            className={`icon-btn ${rightOpen ? "active" : ""}`}
            onClick={toggleRight}
            title="Toggle Inspector (Ctrl+\\)"
          >
            <PanelRightIcon size={14} />
          </button>
        </div>

        {/* Center workflow mode switcher */}
        <div className="topbar-cluster center-pill" data-tour="mode-switcher">
          <div className="seg-group bare">
            <button
              className={`seg-btn ${mode === "single" ? "active" : ""}`}
              onClick={() => setMode("single")}
            >
              <CpuIcon size={13} />
              <span className="lbl" title="Press 1">Model</span>
            </button>
            <button
              className={`seg-btn ${mode === "tracer" ? "active" : ""}`}
              onClick={() => setMode("tracer")}
            >
              <ActivityIcon size={13} />
              <span className="lbl" title="Press 2">Tracer</span>
            </button>
            <button
              className={`seg-btn ${mode === "code" ? "active" : ""}`}
              onClick={() => setMode("code")}
            >
              <CodeIcon size={13} />
              <span className="lbl" title="Press 3">Code</span>
            </button>
            <button
              className={`seg-btn ${mode === "multi" ? "active" : ""}`}
              onClick={() => setMode("multi")}
            >
              <NetworkIcon size={13} />
              <span className="lbl" title="Press 4">Graph</span>
            </button>
            <button
              className={`seg-btn ${mode === "bridge" ? "active" : ""}`}
              onClick={() => setMode("bridge")}
              title="Multi-Model Bridge & Merging"
            >
              <GitMergeIcon size={13} />
              <span className="lbl" title="Press 5">Bridge</span>
            </button>
          </div>
        </div>

        {/* Right floating cluster: Live telemetry, Theme toggle & Load CTA */}
        <div className="topbar-cluster">
          <span className="status-pill" title="WebSocket telemetry">
            <span className={`status-dot ${wsLive ? "live" : ""}`} />
            {wsLive ? "WS Live" : "WS Idle"}
          </span>
          <span className="status-pill" title="Backend API status">
            <span className={`status-dot ${online ? "ok" : "err"}`} />
            {online ? "API" : "Offline"}
          </span>
          <span className="topbar-divider" />
          <button
            className="icon-btn"
            onClick={handleUndo}
            disabled={mode === "multi" || !zoom0?.undo_depth}
            title="Undo the last change (Ctrl+Z)"
            aria-label="Undo"
          >
            ↶
          </button>
          <button
            className="icon-btn"
            onClick={() => setTheme((t) => (t === "dark" ? "light" : "dark"))}
            title={`Switch to ${theme === "dark" ? "light" : "dark"} theme`}
          >
            {theme === "dark" ? <SunIcon size={14} /> : <MoonIcon size={14} />}
          </button>
          <div className="help-menu-wrap" ref={helpMenuRef}>
            <button
              className={`icon-btn ${helpOpen ? "active" : ""}`}
              data-tour="replay-tour-btn"
              onClick={() => setHelpOpen((v) => !v)}
              title="Help & Tutorial Settings"
              aria-label="Help and Tutorial Settings"
              aria-expanded={helpOpen}
            >
              <HelpCircleIcon size={14} />
            </button>
            {helpOpen && (
              <div className="help-popover" role="menu" aria-label="Help and Settings">
                <div className="help-popover-title">Help &amp; Walkthrough</div>
                <button
                  type="button"
                  className="btn btn-sm btn-primary"
                  role="menuitem"
                  onClick={handleReplayTutorial}
                >
                  Replay Tutorial
                </button>
                <label className="tour-persist-label" style={{ padding: "2px 2px 0" }}>
                  <input
                    type="checkbox"
                    checked={showTourOnNextLaunch}
                    onChange={(e) => handleToggleShowTourNextLaunch(e.target.checked)}
                  />
                  <span>Show tutorial on next launch</span>
                </label>
                <div className="help-popover-divider" />
                <div className="help-popover-title">Shortcuts</div>
                <div className="help-shortcuts">
                  <div className="help-shortcut-row">
                    <span>Toggle side panels</span>
                    <kbd className="help-kbd">Ctrl+\</kbd>
                  </div>
                  <div className="help-shortcut-row">
                    <span>Switch tab</span>
                    <kbd className="help-kbd">1 – 5</kbd>
                  </div>
                  <div className="help-shortcut-row">
                    <span>Undo</span>
                    <kbd className="help-kbd">Ctrl+Z</kbd>
                  </div>
                  <div className="help-shortcut-row">
                    <span>Tour Next / Back</span>
                    <kbd className="help-kbd">&larr; / &rarr;</kbd>
                  </div>
                  <div className="help-shortcut-row">
                    <span>Skip tour / close menu</span>
                    <kbd className="help-kbd">Esc</kbd>
                  </div>
                </div>
              </div>
            )}
          </div>
          <button
            className="btn btn-primary btn-sm"
            data-tour="load-btn"
            onClick={() => {
              if (tutorialOpen) handleFinishTutorial();
              setLoadOpen(true);
            }}
          >
            <PlusIcon size={12} />
            Load
          </button>
        </div>
      </header>

      <div className={wsGridClass}>
        {leftOpen && (
        <SidebarPane
          models={models}
          activeModelId={activeModelId}
          onSelectModel={(id) => {
            setActiveModelId(id);
            setMode("single");
            setZoom(0);
          }}
          onOpenLoadModal={() => setLoadOpen(true)}
          activeBranch={activeBranch}
          branches={branches}
          onCommitBranch={async (name, msg) => {
            if (!activeModelId) return;
            try {
              await api.commitBranch(activeModelId, { name, message: msg });
              await Promise.all([refreshModels(), refreshActiveModel(activeModelId)]);
              notify(`Committed branch '${name}'.`);
            } catch (err) {
              notify(err instanceof Error ? err.message : String(err), true);
            }
          }}
          onCheckoutBranch={async (name) => {
            if (!activeModelId) return;
            try {
              await api.checkoutBranch(activeModelId, name);
              await Promise.all([refreshModels(), refreshActiveModel(activeModelId)]);
              notify(`Checked out '${name}'.`);
            } catch (err) {
              notify(err instanceof Error ? err.message : String(err), true);
            }
          }}
          presets={presets}
          onSavePreset={async (name, desc) => {
            if (!activeModelId) return;
            try {
              await api.createPreset(activeModelId, { name, description: desc });
              await refreshActiveModel(activeModelId);
              notify(`Saved preset '${name}'.`);
            } catch (err) {
              notify(err instanceof Error ? err.message : String(err), true);
            }
          }}
          onApplyPreset={async (id) => {
            if (!activeModelId) return;
            try {
              await api.applyPreset(activeModelId, id);
              await refreshActiveModel(activeModelId);
              notify("Preset applied.");
            } catch (err) {
              notify(err instanceof Error ? err.message : String(err), true);
            }
          }}
          onDeletePreset={async (id) => {
            if (!activeModelId) return;
            try {
              await api.deletePreset(activeModelId, id);
              await refreshActiveModel(activeModelId);
              notify("Preset deleted.");
            } catch (err) {
              notify(err instanceof Error ? err.message : String(err), true);
            }
          }}
          activeGraphId={activeGraphId}
          snapshots={snapshots}
          onSaveSnapshot={async (name, msg) => {
            if (!activeGraphId) return;
            try {
              await api.saveSnapshot(activeGraphId, { snapshot_name: name, message: msg });
              const sn = await api.listSnapshots(activeGraphId);
              setSnapshots(sn.snapshots);
              notify(`Saved snapshot '${name}'.`);
            } catch (err) {
              notify(err instanceof Error ? err.message : String(err), true);
            }
          }}
          onRestoreSnapshot={async (name) => {
            if (!activeGraphId) return;
            try {
              await api.restoreSnapshot(activeGraphId, name);
              await Promise.all([refreshModels(), refreshGraphs()]);
              if (activeModelId) await refreshActiveModel(activeModelId);
              notify(`Restored snapshot '${name}'.`);
            } catch (err) {
              notify(err instanceof Error ? err.message : String(err), true);
            }
          }}
        />

        )}

        <div className="center-column">
        {mode === "single" ? (
          <SingleModelCanvas
            modelId={activeModelId}
            zoom={zoom}
            onZoomChange={setZoom}
            zoom0={zoom0}
            zoom1={zoom1}
            zoom2={zoom2}
            selectedLayer={selectedLayer}
            onSelectLayer={handleSelectLayer}
            outStart={outStart}
            inStart={inStart}
            outCount={outCount}
            inCount={inCount}
            onWindowChange={(os, oc, is, ic) => {
              setOutStart(os);
              setOutCount(oc);
              setInStart(is);
              setInCount(ic);
            }}
            selectedCell={selectedCell}
            onSelectCell={setSelectedCell}
            onRefresh={() => refreshActiveModel(activeModelId)}
            onJumpToCode={handleJumpToCode}
            onLoadDemo={handleLoadDemo}
            onSetSkip={(src, dst, sMode, alpha, cid) => handleAddSkip(src, dst, sMode, alpha, true, cid)}
            onRemoveSkip={(cid) => handleRemoveSkip(cid, true)}
            onModelChanged={(diff) => {
              if (diff) setEvalDiff(diff);
              refreshModels().catch(() => {});
              refreshActiveModel(activeModelId);
            }}
            notify={notify}
          />
        ) : mode === "tracer" ? (
          <TracerPane
            modelId={activeModelId}
            models={models}
            layers={zoom0?.nodes ?? []}
            selectedLayer={selectedLayer}
            onSelectLayer={handleSelectLayer}
            onQuickMuteNeuron={async (layer, idx) => {
              await handleApplyDormancy(layer, "soft_mute", String(idx), false, undefined, true);
            }}
            onEvalDiff={setEvalDiff}
            onSteeringChanged={() => refreshActiveModel(activeModelId)}
            notify={notify}
          />
        ) : mode === "bridge" ? (
          <BridgePane loadedModels={models.map((m) => m.model_id)} graphIds={graphs.map((g) => g.graph_id)} onMerged={refreshModels} />
        ) : mode === "code" ? (
          <CodeEditorPane
            modelId={activeModelId}
            layers={zoom0?.nodes ?? []}
            selectedLayer={selectedLayer}
            onSelectLayer={handleSelectLayer}
            sessionScript={modelScript}
            jumpTarget={codeJumpTarget}
            pendingSubTab={codePendingTab}
            onArchChanged={async () => {
              await refreshModels();
              await refreshActiveModel(activeModelId);
            }}
            onEvalDiff={setEvalDiff}
            notify={notify}
          />
        ) : (
          <MultiModelCanvas
            models={models}
            graphs={graphs}
            activeGraphId={activeGraphId}
            onActiveGraphChange={setActiveGraphId}
            onGraphsUpdated={refreshGraphs}
            onModelsUpdated={refreshModels}
            onCascadeResult={setCascadeDiff}
            onOpenModel={(mid) => {
              setActiveModelId(mid);
              setMode("single");
              setZoom(0);
            }}
            notify={notify}
          />
        )}

        <div className={`bottom-dock-wrap ${dockOpen ? "expanded" : "collapsed"}`} data-tour="bottom-dock">
          <div
            className="dock-bar"
            onClick={() => setDockOpen((v) => !v)}
            role="button"
            tabIndex={0}
            onKeyDown={(e) => {
              if (e.key === "Enter" || e.key === " ") setDockOpen((v) => !v);
            }}
          >
            <div className="row" style={{ gap: 12 }}>
              <span className="dock-bar-title">
                <TerminalIcon size={13} />
                Script
              </span>
              <span className="topbar-divider" style={{ height: 14 }} />
              <span className="dock-bar-title">
                <DiffIcon size={13} />
                Diff Lab
                {(evalDiff || cascadeDiff) && (
                  <span className="badge green">Updated</span>
                )}
              </span>
            </div>
            <div className="row" style={{ gap: 6 }}>
              {!dockOpen && (
                <button
                  className="btn btn-sm"
                  onClick={async (e) => {
                    e.stopPropagation();
                    setDockOpen(true);
                    await handleRunEval();
                  }}
                  disabled={!activeModelId && mode !== "multi"}
                >
                  Quick Eval
                </button>
              )}
              <span className="icon-btn" style={{ width: 22, height: 22 }}>
                {dockOpen ? <ChevronDownIcon size={13} /> : <ChevronUpIcon size={13} />}
              </span>
            </div>
          </div>
          {dockOpen && (
            <div className="bottom-dock">
        <ScriptPane
          title={activeScriptTitle}
          script={activeScript}
          filename={mode === "multi" ? `${activeGraphId || "graph"}.py` : `${activeModelId || "session"}_surgery.py`}
          onCopy={async () => {
            await navigator.clipboard.writeText(activeScript);
            notify("Script copied to clipboard.");
          }}
          onOpenInEditor={
            mode !== "multi" && activeModelId
              ? () => {
                  setMode("code");
                  setCodePendingTab({ tab: "script", ts: Date.now() });
                }
              : undefined
          }
        />
        <DiffLabPane
          mode={mode}
          modelId={activeModelId}
          evalDiff={evalDiff}
          cascadeDiff={cascadeDiff}
          onRunEval={handleRunEval}
        />
            </div>
          )}
        </div>
        </div>

        {rightOpen && (
        <InspectorPane
          modelId={activeModelId}
          layers={zoom0?.nodes ?? []}
          selectedLayer={selectedLayer}
          extraConnections={zoom0?.extra_connections ?? []}
          selectedCell={selectedCell}
          onEditParam={handleEditParam}
          onEditEdge={handleEditEdge}
          onApplyDormancy={handleApplyDormancy}
          onSuggestDormancy={handleSuggestDormancy}
          onAddSkip={handleAddSkip}
          onRemoveSkip={handleRemoveSkip}
          onSetPrecision={handleSetPrecision}
          onJumpToCode={handleJumpToCode}
        />
        )}
      </div>

      <LoadModelModal
        open={loadOpen}
        onClose={() => setLoadOpen(false)}
        onLoaded={async (mid) => {
          setOnline(true);
          await refreshModels();
          setActiveModelId(mid);
          setMode("single");
          setZoom(0);
        }}
        notify={notify}
      />

      {toast && (
        <div className={`toast ${toast.isError ? "error" : "ok"}`} role="status" title="Click to dismiss"
          onClick={() => setToast(null)}>
          {toast.msg}
        </div>
      )}

      <OnboardingTutorial
        open={tutorialOpen}
        steps={tutorialSteps}
        hasModel={models.length > 0}
        online={online}
        onPrepareStep={handlePrepareTutorialStep}
        onComplete={handleFinishTutorial}
      />
    </div>
  );
}
