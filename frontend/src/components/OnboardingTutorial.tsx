import React, { useEffect, useLayoutEffect, useRef, useState } from "react";
import { stepText, type Target, type Targets, type TutorialStep } from "../tutorial";

export const TUTORIAL_STORAGE_KEY = "wb_tutorial_completed_v1";
export const TUTORIAL_SESSION_KEY = "wb_tutorial_auto_shown_v1";
const PAGE_KEY = "wb_tutorial_page";

// storage can be unavailable (private browsing, quota); the tutorial works without it
const read = (store: () => Storage, key: string) => {
  try {
    return store().getItem(key);
  } catch {
    return null;
  }
};
const write = (store: () => Storage, key: string, value: string | null) => {
  try {
    value === null ? store().removeItem(key) : store().setItem(key, value);
  } catch {
    /* ignore */
  }
};
const local = () => window.localStorage;
const session = () => window.sessionStorage;

export const isTutorialCompleted = () => read(local, TUTORIAL_STORAGE_KEY) === "true";
export const setTutorialCompleted = (done: boolean) => write(local, TUTORIAL_STORAGE_KEY, done ? "true" : null);
export const isTutorialAutoShownThisSession = () => read(session, TUTORIAL_SESSION_KEY) === "true";
export const markTutorialAutoShownThisSession = () => write(session, TUTORIAL_SESSION_KEY, "true");
/** The next time the guide mounts it starts at page 1. */
export const forgetTutorialPage = () => write(local, PAGE_KEY, null);

const GAP = 14; // between the highlighted part and the card
const EDGE = 10; // from the window's edge

interface Box { top: number; left: number; width: number; height: number }

const WIDE = 360; // the card's usual width
const NARROW = 260; // the narrowest it gets to fit beside a big target
const TOP_BAR = 60; // targets starting above this are in the bar at the top
const TIGHT = 0.42; // share of the window's height it may take when it has to cover something

interface Spot { top: number; left: number; width: number; tight?: boolean }

/** Beside the target, on the side with the most room, so the card never sits on what it describes. */
function placeCard(t: Box | null, natural: number): Spot {
  const vw = window.innerWidth;
  const vh = window.innerHeight;
  let h = natural;
  const wide = Math.min(WIDE, vw - 2 * EDGE);
  const clamp = (v: number, size: number, max: number) => Math.max(EDGE, Math.min(v, max - size - EDGE));
  if (!t) return { top: clamp((vh - h) / 2, h, vh), left: (vw - wide) / 2, width: wide };
  const spare = { right: vw - (t.left + t.width) - GAP - EDGE, left: t.left - GAP - EDGE };
  // beside a target below the top bar, stay below it too: the bar's tabs and buttons are what steps use next
  const floor = t.top >= TOP_BAR && vh - h - EDGE >= TOP_BAR ? TOP_BAR : EDGE;
  const middleY = Math.max(floor, clamp(t.top + t.height / 2 - h / 2, h, vh));
  const middleX = clamp(t.left + t.width / 2 - wide / 2, wide, vw);
  const options: Spot[] = [];
  // beside it, narrowing the card if that is what it takes
  for (const side of ["right", "left"] as const) {
    const width = Math.min(wide, spare[side]);
    if (width >= NARROW) options.push({ top: middleY, left: side === "right" ? vw - EDGE - spare[side] : t.left - GAP - width, width });
  }
  const below = vh - (t.top + t.height) - GAP - EDGE >= h ? { top: t.top + t.height + GAP, left: middleX, width: wide } : null;
  // in the top bar, the neighbours are the next things described (the tabs), so go under it
  if (below && t.top < TOP_BAR) return below;
  if (below) options.push(below);
  if (t.top - GAP - EDGE >= h) options.push({ top: t.top - GAP - h, left: middleX, width: wide });
  if (options.length) return options.sort((a, b) => b.width - a.width)[0];
  // ponytail: no room anywhere (a huge target or a small window): a shorter, narrower card, in the corner that
  // covers it least; on a tie, a bottom corner, since the toolbars the steps use are along the top
  h = Math.min(h, vh * TIGHT);
  const slim = Math.min(wide, Math.max(NARROW, vw * 0.3));
  const corners = [vh - h - EDGE, EDGE].flatMap((top) => [vw - slim - EDGE, EDGE].map((left) => ({ top: Math.max(EDGE, top), left, width: slim, tight: true })));
  const covered = (c: Spot) =>
    Math.max(0, Math.min(c.left + c.width, t.left + t.width) - Math.max(c.left, t.left)) *
    Math.max(0, Math.min(c.top + h, t.top + t.height) - Math.max(c.top, t.top));
  return corners.sort((a, b) => covered(a) - covered(b))[0];
}

const shown = (el: Element) => {
  const r = el.getBoundingClientRect();
  // a straight arrow is 0 px tall, so one dimension is enough
  return r.width + r.height > 0 && getComputedStyle(el).visibility !== "hidden";
};

/** The element a target names, if it is on screen. */
function resolve(t: Target): Element | null {
  if (typeof t === "string") return [...document.querySelectorAll(t)].find(shown) ?? null;
  const root = t.within ? document.querySelector(t.within) : document.body;
  if (!root) return null;
  const prefix = t.text.endsWith("*");
  const want = (prefix ? t.text.slice(0, -1) : t.text).trim().toLowerCase();
  const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
  for (let n = walker.nextNode(); n; n = walker.nextNode()) {
    const text = (n.textContent ?? "").trim().replace(/\s+/g, " ").toLowerCase();
    if (prefix ? !text.startsWith(want) : text !== want) continue;
    const parent = n.parentElement;
    if (!parent || parent.closest(".tour-card")) continue;
    const el = t.up ? parent.closest(t.up) : parent.closest("button, summary, label, a, select") ?? parent;
    if (el && shown(el)) return el;
  }
  return null;
}

/** The first target on screen; an open dialog wins over anything behind it. */
function locate(targets: Targets | undefined): { el: Element | null; missing: boolean } {
  const list = targets === undefined ? [] : Array.isArray(targets) ? targets : [targets];
  const dialog = document.querySelector(".modal-box");
  for (const t of list) {
    const el = resolve(t);
    if (el) return { el: dialog && !dialog.contains(el) ? dialog : el, missing: false };
  }
  return { el: dialog, missing: list.length > 0 && !dialog };
}

/**
 * The walkthrough: dims the screen around the part being described and puts the steps beside it.
 * On pages whose steps name parts of the screen, Next moves the outline from step to step.
 * Nothing is blocked, so each step can be done while it is read. An open dialog (like "Load")
 * becomes the highlighted part, so the steps follow you into it.
 */
export const OnboardingTutorial: React.FC<{
  open: boolean;
  steps: TutorialStep[];
  online: boolean;
  onPrepareStep: (step: TutorialStep) => void;
  /** Called with the side panel the current step points into, or null. */
  onPanel: (panel: "left" | "right" | null) => void;
  onClose: () => void;
}> = ({ open, steps, online, onPrepareStep, onPanel, onClose }) => {
  const [index, setIndex] = useState(() => Math.max(0, steps.findIndex((s) => s.id === read(local, PAGE_KEY))));
  const [sub, setSub] = useState(0);
  const [small, setSmall] = useState(false);
  const [box, setBox] = useState<Box | null>(null);
  const [missing, setMissing] = useState(false);
  const [at, setAt] = useState<Spot | null>(null);
  // where the user dragged the card to, when it had to cover what it describes; reset on each step
  const [dragged, setDragged] = useState<{ top: number; left: number } | null>(null);
  useEffect(() => setDragged(null), [index, sub]);
  const startDrag = (e: React.PointerEvent) => {
    if (!at) return;
    e.preventDefault();  // no text selection while dragging
    const from = dragged ?? at;
    const dx = e.clientX - from.left, dy = e.clientY - from.top;
    const move = (m: PointerEvent) => setDragged({
      left: Math.max(0, Math.min(m.clientX - dx, window.innerWidth - at.width)),
      top: Math.max(0, Math.min(m.clientY - dy, window.innerHeight - 40)),
    });
    const up = () => { window.removeEventListener("pointermove", move); window.removeEventListener("pointerup", up); };
    window.addEventListener("pointermove", move);
    window.addEventListener("pointerup", up);
  };
  const card = useRef<HTMLElement>(null);
  const page = steps[index];
  // pages whose steps point at things are walked one step at a time
  const walks = (i: number) => steps[i].steps?.some((s) => typeof s !== "string") ?? false;
  const last = (i: number) => (walks(i) ? steps[i].steps!.length - 1 : 0);
  const current = walks(index) ? page.steps![sub] : undefined;
  const targets = current && typeof current !== "string" ? current.at : page.target;
  const panel = current && typeof current !== "string" ? current.panel ?? null : null;

  const goTo = (i: number, s = 0) => {
    setIndex(Math.max(0, Math.min(steps.length - 1, i)));
    setSub(s);
  };
  const next = () => (sub < last(index) ? setSub(sub + 1) : index === steps.length - 1 ? onClose() : goTo(index + 1));
  const back = () => (sub > 0 ? setSub(sub - 1) : index > 0 && goTo(index - 1, last(index - 1)));

  useEffect(() => {
    if (open) setSmall(false);
  }, [open]);

  useEffect(() => {
    if (!open) return;
    write(local, PAGE_KEY, page.id);
    onPrepareStep(page);
  }, [open, page, onPrepareStep]);

  useEffect(() => {
    if (open && walks(index)) onPanel(panel);
  }, [open, index, sub, panel, onPanel]); // eslint-disable-line react-hooks/exhaustive-deps

  // The part being described can appear, move or vanish as the user works, so look again regularly.
  // Whatever is outlined is scrolled into view once.
  useEffect(() => {
    if (!open || small) {
      setBox(null);
      return;
    }
    let scrolled: Element | null = null; // so a target that turns up late (a fallback first) is scrolled to as well
    const look = () => {
      const { el, missing: gone } = locate(targets);
      setMissing(gone);
      if (el && el !== scrolled) {
        scrolled = el;
        el.scrollIntoView({ block: "nearest", inline: "nearest" });
      }
      const r = el?.getBoundingClientRect();
      const found = r && r.width + r.height > 0
        ? { top: Math.max(4, r.top - 6), left: Math.max(4, r.left - 6),
            width: Math.min(window.innerWidth - 8, r.width + 12), height: Math.min(window.innerHeight - 8, r.height + 12) }
        : null;
      setBox((old) =>
        found && old && Object.keys(found).every((k) => Math.abs(found[k as keyof Box] - old[k as keyof Box]) < 1) ? old : found
      );
    };
    look();
    const timer = window.setInterval(look, 300);
    window.addEventListener("resize", look);
    return () => {
      window.clearInterval(timer);
      window.removeEventListener("resize", look);
    };
  }, [open, small, targets]);

  // placed after it is drawn, since its height depends on the page's text
  // (run again once the width is set, since a narrower card is taller)
  useLayoutEffect(() => {
    if (!card.current) return;
    // its full height whatever size it is drawn at now, so the choice does not flip back and forth
    const body = card.current.querySelector(".tour-body");
    const natural = card.current.offsetHeight - (body?.clientHeight ?? 0) + (body?.scrollHeight ?? 0);
    const spot = placeCard(box, Math.min(natural, window.innerHeight * 0.62, 560));
    setAt((old) => (old && old.top === spot.top && old.left === spot.left && old.width === spot.width && old.tight === spot.tight ? old : spot));
  }, [box, index, sub, small, open, missing, at?.width]);

  if (!open) return null;

  if (small) {
    return (
      <button type="button" className="btn btn-primary tour-pill" onClick={() => setSmall(false)}>
        Tutorial {index + 1}/{steps.length}
      </button>
    );
  }

  const chapters = [...new Set(steps.map((s) => s.chapter))];
  const finished = index === steps.length - 1 && sub === last(index);
  return (
    <>
      {box ? (
        <div className="tour-ring" aria-hidden="true" style={box} />
      ) : (
        <div className="tour-dim" aria-hidden="true" />
      )}
      <aside ref={card} className={`tour-card ${at?.tight ? "tight" : ""}`} aria-label="Tutorial"
        style={at ? { top: dragged?.top ?? at.top, left: dragged?.left ?? at.left, width: at.width,
          transition: dragged ? "none" : undefined } : { visibility: "hidden" }}>
        <div className="tour-head">
          {/* moves the card off what it covers; "–" (shrink) does the same from the keyboard */}
          <span className="tour-grip" aria-hidden="true" title="Drag to move the card" onPointerDown={startDrag}>⠿</span>
          <select className="select" aria-label="Tutorial page" value={index} onChange={(e) => goTo(Number(e.target.value))}>
            {chapters.map((c) => (
              <optgroup key={c} label={c}>
                {steps.map((s, i) => s.chapter === c && <option key={s.id} value={i}>{i + 1}. {s.title}</option>)}
              </optgroup>
            ))}
          </select>
          <button type="button" className="btn btn-sm" aria-label="Shrink tutorial" title="Shrink to a button, to see the whole screen" onClick={() => setSmall(true)}>–</button>
          <button type="button" className="btn btn-sm" aria-label="Close tutorial" title="Close" onClick={onClose}>×</button>
        </div>
        {/* keyed, so each page starts scrolled to the top */}
        <div className="tour-body" key={page.id}>
          <div className="tour-chapter">{page.chapter}</div>
          <h3>{page.title}</h3>
          {!online && <div className="tour-warn">The backend is offline, so nothing will load yet.</div>}
          {page.intro && <p>{page.intro}</p>}
          {page.steps && (
            <ol>
              {page.steps.map((s, i) => (
                <li key={i} className={walks(index) ? (i === sub ? "now" : "jump") : undefined}
                  onClick={walks(index) ? () => setSub(i) : undefined}
                  aria-current={walks(index) && i === sub ? "step" : undefined}>
                  {stepText(s)}
                </li>
              ))}
            </ol>
          )}
          {missing && (
            <div className="tour-warn">
              What this step is about is not on screen right now. It may appear after the step before{index > 3 ? ", or once the model this chapter uses is loaded and selected" : ""}; in a small window it may be hidden.
            </div>
          )}
          {page.expect && <p><strong>You should see: </strong>{page.expect}</p>}
          {page.notes && <ul className="tour-notes">{page.notes.map((s) => <li key={s}>{s}</li>)}</ul>}
        </div>
        <div className="tour-progress" aria-hidden="true">
          <div style={{ width: `${((index + 1) / steps.length) * 100}%` }} />
        </div>
        <div className="tour-foot">
          <button type="button" className="btn btn-sm" disabled={index === 0 && sub === 0} onClick={back}>Back</button>
          <span className="dim">
            Page {index + 1} / {steps.length}
            {walks(index) && ` · step ${sub + 1} of ${page.steps!.length}`}
          </span>
          <button type="button" className="btn btn-sm btn-primary" onClick={next}>{finished ? "Finish" : "Next"}</button>
        </div>
      </aside>
    </>
  );
};
