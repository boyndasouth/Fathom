// M13b: an explanation behind a small ⓘ button, for touch, mouse and keyboard (a hover-only `title` reaches
// only a mouse). Opens with tap, click, Enter or Space; closes with Esc, a press elsewhere, or when focus leaves.
// The text is placed on the page itself, so a scrolling table can't cut it off.
import { useCallback, useEffect, useId, useLayoutEffect, useRef, useState, type ReactNode } from "react";
import { createPortal } from "react-dom";

const GAP = 6;
const EDGE = 8;

export default function InfoTip({ label, children }: { /** What the button explains, for screen readers. */ label: string; children: ReactNode }) {
  // Where the open text lives (null: closed). In full screen it must sit inside the full-screen view.
  const [host, setHost] = useState<Element | null>(null);
  const open = host !== null;
  const id = useId();
  const btn = useRef<HTMLButtonElement>(null);
  const tip = useRef<HTMLDivElement>(null);
  const close = useCallback(() => setHost(null), []);

  // Under the button, or above it when there is no room; always inside the window.
  const place = useCallback(() => {
    const b = btn.current?.getBoundingClientRect();
    const t = tip.current;
    if (!b || !t) return;
    const w = t.offsetWidth;
    const h = t.offsetHeight;
    const width = document.documentElement.clientWidth;
    t.style.left = `${Math.max(EDGE, Math.min(width - w - EDGE, b.left + b.width / 2 - w / 2))}px`;
    t.style.top = `${b.bottom + GAP + h > window.innerHeight && b.top - GAP - h > 0 ? b.top - GAP - h : b.bottom + GAP}px`;
  }, []);

  useLayoutEffect(() => {
    if (open) place();
  }, [open, place, children]);

  useEffect(() => {
    if (!open) return;
    const onDown = (e: PointerEvent) => {
      const at = e.target as Node;
      if (!btn.current?.contains(at) && !tip.current?.contains(at)) close();
    };
    // Esc closes only this, not the full-screen view or the tour behind it.
    const onKey = (e: KeyboardEvent) => {
      if (e.key !== "Escape") return;
      e.stopPropagation();
      close();
    };
    document.addEventListener("pointerdown", onDown, true);
    document.addEventListener("keydown", onKey, true);
    window.addEventListener("scroll", place, true);
    window.addEventListener("resize", place);
    return () => {
      document.removeEventListener("pointerdown", onDown, true);
      document.removeEventListener("keydown", onKey, true);
      window.removeEventListener("scroll", place, true);
      window.removeEventListener("resize", place);
    };
  }, [open, close, place]);

  return (
    <>
      <button
        type="button"
        ref={btn}
        className="info-tip"
        aria-label={label}
        aria-expanded={open}
        aria-controls={open ? id : undefined}
        aria-describedby={open ? id : undefined}
        onClick={(e) => setHost(open ? null : (e.currentTarget.closest(".cloud-full") ?? document.body))}
        onBlur={close}
      >
        <span aria-hidden="true">ⓘ</span>
      </button>
      {host &&
        createPortal(
          // Keep focus on the button when the text itself is pressed.
          <div ref={tip} id={id} className="info-tip-text" role="note" onMouseDown={(e) => e.preventDefault()}>
            {children}
          </div>,
          host,
        )}
    </>
  );
}
