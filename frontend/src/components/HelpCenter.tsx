import React, { useEffect, useRef } from "react";
import { BASICS, HOW_IT_WORKS, READING, TRUST, type DocSection } from "../docs";
import { KNOWN } from "../layerNames";
import { stepText, TUTORIAL } from "../tutorial";

/** "choose" asks which kind of help; anything else is the documentation, scrolled to that section id. */
export type HelpView = null | "choose" | (string & {});

const NAMES: DocSection = {
  id: "doc-names",
  title: "Layer names",
  terms: KNOWN.map(([, name, technical, about]) => [`${name} (${technical})`, about]),
};

const CHAPTERS: { id: string; title: string; how?: string[]; sections: (DocSection | (typeof TUTORIAL)[number])[] }[] = [
  { id: "doc-basics", title: "The basics", sections: [...BASICS, TRUST] },
  { id: "doc-reading", title: "Reading the diagram", sections: [NAMES, ...READING] },
  ...[...new Set(TUTORIAL.map((s) => s.chapter))].map((chapter, i) => ({
    id: `doc-ch-${i}`,
    title: chapter,
    how: HOW_IT_WORKS[chapter],
    sections: TUTORIAL.filter((s) => s.chapter === chapter),
  })),
];

const anchor = (s: { id: string }) => (s.id.startsWith("doc-") ? s.id : `doc-${s.id}`);

// jump inside the dialog without changing the page address
const jump = (e: React.MouseEvent<HTMLAnchorElement>) => {
  e.preventDefault();
  document.getElementById(e.currentTarget.hash.slice(1))?.scrollIntoView({ block: "start" });
};

export const HelpCenter: React.FC<{
  view: HelpView;
  onView: (view: HelpView) => void;
  onWalkthrough: () => void;
}> = ({ view, onView, onWalkthrough }) => {
  const dialog = useRef<HTMLDialogElement>(null);
  const docs = view !== null && view !== "choose";

  // the native dialog keeps focus inside and closes on Escape
  useEffect(() => {
    if (view && !dialog.current?.open) dialog.current?.showModal();
    if (docs && view !== "docs") document.getElementById(view)?.scrollIntoView();
  }, [view, docs]);

  if (!view) return null;
  return (
    <dialog ref={dialog} role="dialog" className={`help-dialog ${docs ? "docs" : ""}`}
      aria-label={docs ? "Documentation" : "Tutorial and documentation"}
      onClose={() => onView(null)} onClick={(e) => e.target === e.currentTarget && onView(null)}>
      <div className="help-dialog-inner">
        <div className="help-dialog-head">
          <strong>{docs ? "Documentation" : "How would you like help?"}</strong>
          <span className="row">
            {docs && <button type="button" className="btn btn-sm" onClick={() => onView("choose")}>Back</button>}
            <button type="button" className="btn btn-sm" aria-label="Close help" onClick={() => onView(null)}>×</button>
          </span>
        </div>
        {!docs ? (
          <div className="help-choices">
            <button type="button" className="help-choice" onClick={onWalkthrough}>
              <strong>Run the walkthrough</strong>
              <span>From the first page, pointing at each part of the screen in turn. Do each step as you read it.</span>
            </button>
            <button type="button" className="help-choice" onClick={() => onView("docs")}>
              <strong>Open the documentation</strong>
              <span>How things work and how to do anything, by chapter, with a table of contents.</span>
            </button>
          </div>
        ) : (
          <div className="docs-layout">
            <nav className="docs-toc" aria-label="Contents">
              {CHAPTERS.map((c, i) => (
                <div key={c.id}>
                  <a className="docs-chapter" href={`#${c.id}`} onClick={jump}>{i + 1}. {c.title}</a>
                  {c.sections.map((s) => <a key={s.id} href={`#${anchor(s)}`} onClick={jump}>{s.title}</a>)}
                </div>
              ))}
            </nav>
            <article className="docs-body">
              {CHAPTERS.map((c, i) => (
                <section key={c.id} id={c.id}>
                  <h2>{i + 1}. {c.title}</h2>
                  {c.how?.map((p) => <p key={p}>{p}</p>)}
                  {c.sections.map((s) => (
                    <div key={s.id} id={anchor(s)}>
                      <h3>{s.title}</h3>
                      {"intro" in s && s.intro && <p>{s.intro}</p>}
                      {"text" in s && s.text?.map((p) => <p key={p}>{p}</p>)}
                      {"steps" in s && s.steps && <ol>{s.steps.map((x, i) => <li key={i}>{stepText(x)}</li>)}</ol>}
                      {"terms" in s && s.terms && (
                        <dl>{s.terms.map(([term, meaning]) => <React.Fragment key={term}><dt>{term}</dt><dd>{meaning}</dd></React.Fragment>)}</dl>
                      )}
                      {"expect" in s && s.expect && <p><strong>You should see: </strong>{s.expect}</p>}
                      {"notes" in s && s.notes && <ul className="tour-notes">{s.notes.map((x) => <li key={x}>{x}</li>)}</ul>}
                    </div>
                  ))}
                </section>
              ))}
            </article>
          </div>
        )}
      </div>
    </dialog>
  );
};
