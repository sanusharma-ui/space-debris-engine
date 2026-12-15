import React, { useEffect, useImperativeHandle, useRef } from "react";
import { X } from "lucide-react";

/**
 * Native <dialog> swipe-snap Navigation Drawer following modern-web-guidance:
 * - Top-layer modal via showModal()
 * - Scroll-snap swipe dismissal + IntersectionObserver state tracking
 * - Scroll-driven backdrop animation with JS scroll fallback when unsupported
 * - Initial scroll fallback for browsers without scroll-initial-target
 */
export const MobileNavDrawer = React.forwardRef(function MobileNavDrawer(
  { id = "mobile-nav-drawer", onOpenChange, children, title = "SpaceDeb Lab" },
  ref,
) {
  const dialogRef = useRef(null);
  const scrollerRef = useRef(null);
  const sheetRef = useRef(null);

  const openDrawer = async () => {
    const dialog = dialogRef.current;
    const scroller = scrollerRef.current;
    if (!dialog || !scroller || dialog.open) return;

    dialog.showModal();

    if (!CSS.supports("scroll-initial-target", "nearest")) {
      scroller.scrollTo({ left: scroller.offsetWidth, behavior: "instant" });
      await new Promise((r) =>
        requestAnimationFrame(() => requestAnimationFrame(r)),
      );
    }

    scroller.scrollTo({ left: 0, behavior: "auto" });
  };

  const closeDrawer = () => {
    const dialog = dialogRef.current;
    const scroller = scrollerRef.current;
    if (!dialog || !scroller || !dialog.open) return;
    scroller.scrollTo({ left: scroller.offsetWidth, behavior: "auto" });
  };

  useImperativeHandle(ref, () => ({ open: openDrawer, close: closeDrawer }));

  useEffect(() => {
    const dialog = dialogRef.current;
    const scroller = scrollerRef.current;
    const sheet = sheetRef.current;
    if (!dialog || !scroller || !sheet) return;

    const visibleThreshold = 1 / Math.max(window.innerWidth, 320);

    const observer = new IntersectionObserver(
      (entries) => {
        const entry = entries.at(-1);
        if (!entry || !dialog.open) return;
        if (entry.intersectionRatio < visibleThreshold) {
          dialog.close();
          onOpenChange?.(false);
        } else if (entry.intersectionRatio === 1) {
          onOpenChange?.(true);
        }
      },
      { root: dialog, threshold: [visibleThreshold, 1] },
    );
    observer.observe(sheet);

    // Fallback backdrop fade when scroll-driven animations are unsupported
    const supportsTimeline = CSS.supports("animation-timeline: scroll()");
    const handleScroll = () => {
      const width = sheet.offsetWidth || 1;
      const ratio = Math.max(0, Math.min(1, 1 - scroller.scrollLeft / width));
      dialog.style.setProperty("--drawer-backdrop", String(ratio));
    };
    if (!supportsTimeline) {
      scroller.addEventListener("scroll", handleScroll, { passive: true });
    }

    const handleClick = (event) => {
      if (!sheet.contains(event.target)) {
        closeDrawer();
      }
    };

    const handleCancel = (event) => {
      if (event.cancelable) {
        event.preventDefault();
        closeDrawer();
      }
    };

    dialog.addEventListener("click", handleClick);
    dialog.addEventListener("cancel", handleCancel);

    return () => {
      observer.disconnect();
      if (!supportsTimeline) {
        scroller.removeEventListener("scroll", handleScroll);
      }
      dialog.removeEventListener("click", handleClick);
      dialog.removeEventListener("cancel", handleCancel);
    };
  }, [onOpenChange]);

  return (
    <dialog
      ref={dialogRef}
      id={id}
      className="sl-drawer"
      aria-label="Navigation drawer"
    >
      <div ref={scrollerRef} className="sl-drawer-scroller">
        <div ref={sheetRef} className="sl-drawer-sheet">
          <div className="flex items-center justify-between border-b border-white/8 px-4 py-3.5">
            <span className="text-sm font-semibold tracking-tight text-zinc-100">
              {title}
            </span>
            <button
              type="button"
              onClick={closeDrawer}
              autoFocus
              aria-label="Close navigation menu"
              className="inline-flex h-8 w-8 items-center justify-center rounded-md border border-white/10 bg-zinc-900 text-zinc-400 transition hover:bg-zinc-800 hover:text-zinc-100"
            >
              <X className="h-4 w-4" />
            </button>
          </div>
          <div className="flex-1 overflow-y-auto p-3">{children}</div>
        </div>
      </div>
    </dialog>
  );
});
