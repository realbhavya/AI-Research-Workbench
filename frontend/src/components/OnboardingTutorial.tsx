import React, {
  useCallback,
  useEffect,
  useId,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
} from "react";

export const TUTORIAL_STORAGE_KEY = "wb_tutorial_completed_v1";
export const TUTORIAL_SESSION_KEY = "wb_tutorial_auto_shown_v1";

export type TourPlacement = "top" | "bottom" | "left" | "right" | "center";

export interface TutorialStep {
  id: string;
  title: string;
  body: string;
  selector?: string;
  placement?: TourPlacement;
  badge?: string;
  allowTargetClick?: boolean;
  emptyHint?: string;
  offlineHint?: string;
  actionLabel?: string;
  onAction?: () => void;
}

interface RectBox {
  top: number;
  left: number;
  width: number;
  height: number;
}

export interface OnboardingTutorialProps {
  open: boolean;
  steps: TutorialStep[];
  hasModel: boolean;
  online: boolean;
  onPrepareStep?: (step: TutorialStep, index: number) => void;
  onComplete: (dontShowAgain: boolean) => void;
}

export function isTutorialCompleted(): boolean {
  try {
    return window.localStorage.getItem(TUTORIAL_STORAGE_KEY) === "true";
  } catch {
    return false;
  }
}

export function setTutorialCompleted(completed: boolean): void {
  try {
    if (completed) {
      window.localStorage.setItem(TUTORIAL_STORAGE_KEY, "true");
    } else {
      window.localStorage.removeItem(TUTORIAL_STORAGE_KEY);
    }
  } catch {
    /* ignore storage errors (e.g., private browsing quota) */
  }
}

export function isTutorialAutoShownThisSession(): boolean {
  try {
    return window.sessionStorage.getItem(TUTORIAL_SESSION_KEY) === "true";
  } catch {
    return false;
  }
}

export function markTutorialAutoShownThisSession(): void {
  try {
    window.sessionStorage.setItem(TUTORIAL_SESSION_KEY, "true");
  } catch {
    /* ignore storage errors */
  }
}

const PAD = 8;
const VIEWPORT_MARGIN = 12;
const CARD_MAX_WIDTH = 360;
const SWIPE_THRESHOLD_PX = 48;

function readVisibleRect(selector?: string): RectBox | null {
  if (!selector || typeof document === "undefined") return null;
  const el = document.querySelector<HTMLElement>(selector);
  if (!el) return null;
  const r = el.getBoundingClientRect();
  if (r.width < 4 || r.height < 4) return null;
  const vw = window.visualViewport?.width ?? window.innerWidth;
  const vh = window.visualViewport?.height ?? window.innerHeight;
  const left = Math.max(2, r.left - PAD);
  const top = Math.max(2, r.top - PAD);
  const right = Math.min(vw - 2, r.right + PAD);
  const bottom = Math.min(vh - 2, r.bottom + PAD);
  if (right - left < 8 || bottom - top < 8) return null;
  return {
    top,
    left,
    width: right - left,
    height: bottom - top,
  };
}

function isInteractiveOrigin(target: EventTarget | null): boolean {
  if (!(target instanceof HTMLElement)) return false;
  return Boolean(
    target.closest("button, input, label, select, textarea, a, [role='checkbox'], [role='tab']")
  );
}

export const OnboardingTutorial: React.FC<OnboardingTutorialProps> = ({
  open,
  steps,
  hasModel,
  online,
  onPrepareStep,
  onComplete,
}) => {
  const rawId = useId();
  const maskId = `tour-mask-${rawId.replace(/[:]/g, "")}`;
  const [stepIndex, setStepIndex] = useState(0);
  const [dontShowAgain, setDontShowAgain] = useState(true);
  const [rect, setRect] = useState<RectBox | null>(null);
  const [viewport, setViewport] = useState(() => ({
    w: typeof window === "undefined" ? 1280 : window.innerWidth,
    h: typeof window === "undefined" ? 720 : window.innerHeight,
  }));

  const cardRef = useRef<HTMLDivElement | null>(null);
  const [cardSize, setCardSize] = useState({ w: 340, h: 240 });
  const swipeStartRef = useRef<{ x: number; y: number } | null>(null);
  const wasOpenRef = useRef(false);

  // Reset step state only on closed -> open transition (never on rotation/resize/resume)
  useEffect(() => {
    if (open && !wasOpenRef.current) {
      setStepIndex(0);
      setDontShowAgain(true);
      setRect(null);
    }
    wasOpenRef.current = open;
  }, [open]);

  const safeIndex = steps.length > 0 ? Math.min(stepIndex, steps.length - 1) : 0;
  const activeStep = steps[safeIndex];
  const isFirst = safeIndex === 0;
  const isLast = safeIndex >= steps.length - 1;
  const isSheetMode = viewport.w <= 640 || viewport.h <= 480;

  const measure = useCallback(() => {
    if (!open || !activeStep) return;
    const vw = window.visualViewport?.width ?? window.innerWidth;
    const vh = window.visualViewport?.height ?? window.innerHeight;
    setViewport({ w: Math.round(vw), h: Math.round(vh) });
    setRect(readVisibleRect(activeStep.selector));
    if (cardRef.current) {
      const cr = cardRef.current.getBoundingClientRect();
      if (cr.width > 0 && cr.height > 0) {
        setCardSize({ w: cr.width, h: cr.height });
      }
    }
  }, [open, activeStep]);

  // Prepare panels/mode for the active step, then re-measure after CSS transition settles
  useEffect(() => {
    if (!open || !activeStep) return;
    onPrepareStep?.(activeStep, safeIndex);
    const raf1 = window.requestAnimationFrame(() => {
      measure();
    });
    const settleTimer = window.setTimeout(() => {
      measure();
    }, 220);
    return () => {
      window.cancelAnimationFrame(raf1);
      window.clearTimeout(settleTimer);
    };
  }, [open, safeIndex, activeStep, onPrepareStep, measure]);

  // Keep spotlight aligned across resize, orientation change, scroll, and tab/app resume
  useEffect(() => {
    if (!open) return;

    const handleChange = () => {
      window.requestAnimationFrame(measure);
    };

    window.addEventListener("resize", handleChange);
    window.addEventListener("orientationchange", handleChange);
    window.addEventListener("scroll", handleChange, true);
    window.addEventListener("focus", handleChange);
    document.addEventListener("visibilitychange", handleChange);
    window.visualViewport?.addEventListener("resize", handleChange);
    window.visualViewport?.addEventListener("scroll", handleChange);

    let ro: ResizeObserver | null = null;
    if (activeStep?.selector && typeof ResizeObserver !== "undefined") {
      const target = document.querySelector<HTMLElement>(activeStep.selector);
      if (target) {
        ro = new ResizeObserver(handleChange);
        ro.observe(target);
      }
    }

    return () => {
      window.removeEventListener("resize", handleChange);
      window.removeEventListener("orientationchange", handleChange);
      window.removeEventListener("scroll", handleChange, true);
      window.removeEventListener("focus", handleChange);
      document.removeEventListener("visibilitychange", handleChange);
      window.visualViewport?.removeEventListener("resize", handleChange);
      window.visualViewport?.removeEventListener("scroll", handleChange);
      ro?.disconnect();
    };
  }, [open, activeStep, measure]);

  useLayoutEffect(() => {
    if (!open || !cardRef.current) return;
    const cr = cardRef.current.getBoundingClientRect();
    if (cr.width > 0 && cr.height > 0) {
      setCardSize((prev) =>
        Math.abs(prev.w - cr.width) > 2 || Math.abs(prev.h - cr.height) > 2
          ? { w: cr.width, h: cr.height }
          : prev
      );
    }
  }, [open, safeIndex, hasModel, online, rect, isSheetMode]);

  const handleClose = useCallback(() => {
    setTutorialCompleted(dontShowAgain);
    onComplete(dontShowAgain);
  }, [dontShowAgain, onComplete]);

  const handleNext = useCallback(() => {
    if (isLast) {
      handleClose();
    } else {
      setStepIndex((i) => Math.min(steps.length - 1, i + 1));
    }
  }, [isLast, handleClose, steps.length]);

  const handleBack = useCallback(() => {
    setStepIndex((i) => Math.max(0, i - 1));
  }, []);

  // Keyboard navigation
  useEffect(() => {
    if (!open) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.preventDefault();
        handleClose();
      } else if (e.key === "ArrowRight") {
        e.preventDefault();
        handleNext();
      } else if (e.key === "ArrowLeft") {
        e.preventDefault();
        handleBack();
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [open, handleClose, handleNext, handleBack]);

  // Pointer/touch/mouse horizontal swipe navigation
  const onPointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    if (isInteractiveOrigin(e.target)) {
      swipeStartRef.current = null;
      return;
    }
    swipeStartRef.current = { x: e.clientX, y: e.clientY };
  };

  const onPointerUp = (e: React.PointerEvent<HTMLDivElement>) => {
    const start = swipeStartRef.current;
    swipeStartRef.current = null;
    if (!start) return;
    const dx = e.clientX - start.x;
    const dy = e.clientY - start.y;
    if (Math.abs(dx) >= SWIPE_THRESHOLD_PX && Math.abs(dx) > Math.abs(dy) * 1.25) {
      if (dx < 0) {
        handleNext();
      } else if (!isFirst) {
        handleBack();
      }
    }
  };

  const onPointerCancel = () => {
    swipeStartRef.current = null;
  };

  const tooltipStyle = useMemo<React.CSSProperties>(() => {
    if (isSheetMode) {
      return {
        left: VIEWPORT_MARGIN,
        right: VIEWPORT_MARGIN,
        bottom: VIEWPORT_MARGIN,
        width: "auto",
      };
    }

    const maxW = Math.min(CARD_MAX_WIDTH, viewport.w - VIEWPORT_MARGIN * 2);
    const estW = Math.min(cardSize.w || maxW, maxW);
    const estH = Math.min(cardSize.h || 240, viewport.h - VIEWPORT_MARGIN * 2);
    const gap = 14;

    const centered: React.CSSProperties = {
      width: maxW,
      left: Math.max(VIEWPORT_MARGIN, (viewport.w - estW) / 2),
      top: Math.max(VIEWPORT_MARGIN, (viewport.h - estH) / 2),
    };

    const preferred = activeStep?.placement ?? "center";
    if (!rect || preferred === "center") {
      return centered;
    }

    let left = centered.left as number;
    let top = centered.top as number;

    const fitsBottom = rect.top + rect.height + gap + estH <= viewport.h - VIEWPORT_MARGIN;
    const fitsTop = rect.top - gap - estH >= VIEWPORT_MARGIN;
    const fitsRight = rect.left + rect.width + gap + estW <= viewport.w - VIEWPORT_MARGIN;
    const fitsLeft = rect.left - gap - estW >= VIEWPORT_MARGIN;

    const placeBottom = () => {
      left = rect.left + rect.width / 2 - estW / 2;
      top = rect.top + rect.height + gap;
    };
    const placeTop = () => {
      left = rect.left + rect.width / 2 - estW / 2;
      top = rect.top - gap - estH;
    };
    const placeRight = () => {
      left = rect.left + rect.width + gap;
      top = rect.top + rect.height / 2 - estH / 2;
    };
    const placeLeft = () => {
      left = rect.left - gap - estW;
      top = rect.top + rect.height / 2 - estH / 2;
    };

    if (preferred === "bottom" && fitsBottom) placeBottom();
    else if (preferred === "top" && fitsTop) placeTop();
    else if (preferred === "right" && fitsRight) placeRight();
    else if (preferred === "left" && fitsLeft) placeLeft();
    else if (fitsBottom) placeBottom();
    else if (fitsTop) placeTop();
    else if (fitsRight) placeRight();
    else if (fitsLeft) placeLeft();
    else return centered;

    left = Math.min(Math.max(VIEWPORT_MARGIN, left), viewport.w - estW - VIEWPORT_MARGIN);
    top = Math.min(Math.max(VIEWPORT_MARGIN, top), viewport.h - estH - VIEWPORT_MARGIN);

    return { width: maxW, left, top };
  }, [activeStep, rect, viewport, cardSize, isSheetMode]);

  if (!open || !activeStep) return null;

  const allowHoleClick = Boolean(activeStep.allowTargetClick && rect);

  return (
    <div
      className="tour-root"
      role="dialog"
      aria-modal="true"
      aria-label={`Workbench Tutorial Step ${safeIndex + 1} of ${steps.length}`}
    >
      {/* Visual SVG backdrop with smooth rounded spotlight cutout (never blocks pointer events) */}
      <svg
        className="tour-backdrop-svg"
        width={viewport.w}
        height={viewport.h}
        viewBox={`0 0 ${viewport.w} ${viewport.h}`}
        aria-hidden="true"
      >
        <defs>
          <mask id={maskId}>
            <rect x="0" y="0" width={viewport.w} height={viewport.h} fill="white" />
            {rect && (
              <rect
                x={rect.left}
                y={rect.top}
                width={rect.width}
                height={rect.height}
                rx="10"
                ry="10"
                fill="black"
              />
            )}
          </mask>
        </defs>
        <rect
          x="0"
          y="0"
          width={viewport.w}
          height={viewport.h}
          fill="var(--overlay-bg)"
          mask={`url(#${maskId})`}
        />
      </svg>

      {/* Transparent hit-test blockers: leave spotlight hole interactive when allowTargetClick is true */}
      {allowHoleClick && rect ? (
        <>
          <div
            className="tour-scrim-blocker"
            style={{ top: 0, left: 0, right: 0, height: Math.max(0, rect.top) }}
            aria-hidden="true"
          />
          <div
            className="tour-scrim-blocker"
            style={{ top: rect.top + rect.height, left: 0, right: 0, bottom: 0 }}
            aria-hidden="true"
          />
          <div
            className="tour-scrim-blocker"
            style={{
              top: rect.top,
              left: 0,
              width: Math.max(0, rect.left),
              height: rect.height,
            }}
            aria-hidden="true"
          />
          <div
            className="tour-scrim-blocker"
            style={{
              top: rect.top,
              left: rect.left + rect.width,
              right: 0,
              height: rect.height,
            }}
            aria-hidden="true"
          />
        </>
      ) : (
        <div className="tour-scrim-blocker" style={{ inset: 0 }} aria-hidden="true" />
      )}

      {/* Spotlight accent ring */}
      {rect && (
        <div
          className="tour-spotlight-ring"
          style={{
            top: rect.top,
            left: rect.left,
            width: rect.width,
            height: rect.height,
          }}
          aria-hidden="true"
        />
      )}

      {/* Swipeable tooltip card / mobile bottom sheet */}
      <div
        ref={cardRef}
        className={`tour-card${isSheetMode ? " sheet" : ""}`}
        style={tooltipStyle}
        onPointerDown={onPointerDown}
        onPointerUp={onPointerUp}
        onPointerCancel={onPointerCancel}
      >
        <div className="tour-card-head">
          <div className="tour-step-meta">
            <span className="badge purple">
              Step {safeIndex + 1} / {steps.length}
            </span>
            {activeStep.badge && <span className="badge blue">{activeStep.badge}</span>}
          </div>
          <button
            type="button"
            className="btn btn-sm tour-skip-btn"
            onClick={handleClose}
          >
            Skip
          </button>
        </div>

        <h3 className="tour-title">{activeStep.title}</h3>
        <p className="tour-body">{activeStep.body}</p>

        {!hasModel && activeStep.emptyHint && (
          <div className="tour-empty-hint">{activeStep.emptyHint}</div>
        )}

        {!online && activeStep.offlineHint && (
          <div className="tour-empty-hint warn">{activeStep.offlineHint}</div>
        )}

        {activeStep.selector && !rect && (
          <div className="tour-empty-hint">
            This panel is currently hidden or resizing—continuing in centered view.
          </div>
        )}

        {activeStep.actionLabel && activeStep.onAction && (
          <div className="tour-action-row">
            <button
              type="button"
              className="btn btn-sm btn-primary"
              onClick={() => {
                setTutorialCompleted(dontShowAgain);
                activeStep.onAction?.();
              }}
            >
              {activeStep.actionLabel}
            </button>
          </div>
        )}

        {/* Progress dots */}
        <div className="tour-dots" role="tablist" aria-label="Tutorial steps">
          {steps.map((s, idx) => (
            <button
              key={s.id}
              type="button"
              role="tab"
              aria-selected={idx === safeIndex}
              aria-label={`Go to step ${idx + 1}: ${s.title}`}
              className={`tour-dot ${idx === safeIndex ? "active" : idx < safeIndex ? "done" : ""}`}
              onClick={() => setStepIndex(idx)}
            />
          ))}
        </div>

        <div className="tour-footer">
          <label className="tour-persist-label">
            <input
              type="checkbox"
              checked={dontShowAgain}
              onChange={(e) => setDontShowAgain(e.target.checked)}
            />
            <span>Don&apos;t show again</span>
          </label>

          <div className="tour-nav">
            <button
              type="button"
              className="btn btn-sm"
              onClick={handleBack}
              disabled={isFirst}
            >
              Back
            </button>
            <button
              type="button"
              className="btn btn-sm btn-primary"
              onClick={handleNext}
            >
              {isLast ? "Done" : "Next"}
            </button>
          </div>
        </div>

        <div className="tour-swipe-hint">
          Swipe left/right or use &larr; / &rarr; arrow keys &middot; Esc to skip
        </div>
      </div>
    </div>
  );
};
