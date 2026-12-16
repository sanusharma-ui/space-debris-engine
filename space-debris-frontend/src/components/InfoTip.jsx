import React, { useId, useState } from "react";
import { HelpCircle } from "lucide-react";

/**
 * Whisper-quiet contextual plain-English helper tooltip.
 * Keeps the aerospace UI clean while letting any visitor understand
 * technical metrics on hover, focus, or tap.
 */
export function InfoTip({ title, text, align = "center" }) {
  const [open, setOpen] = useState(false);
  const tipId = useId();

  const alignClass =
    align === "left"
      ? "left-0"
      : align === "right"
        ? "right-0"
        : "left-1/2 -translate-x-1/2";

  return (
    <span
      className="relative inline-flex items-center align-middle"
      onMouseEnter={() => setOpen(true)}
      onMouseLeave={() => setOpen(false)}
    >
      <button
        type="button"
        aria-label={`Explain ${title || "metric"}`}
        aria-expanded={open}
        aria-describedby={open ? tipId : undefined}
        onClick={(e) => {
          e.stopPropagation();
          setOpen((v) => !v);
        }}
        onFocus={() => setOpen(true)}
        onBlur={() => setOpen(false)}
        className="inline-flex h-4 w-4 items-center justify-center rounded-full text-zinc-500 transition hover:text-zinc-200 focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-sky-400"
      >
        <HelpCircle className="h-3.5 w-3.5" />
      </button>

      {open && (
        <span
          id={tipId}
          role="tooltip"
          className={`pointer-events-none absolute bottom-full z-40 mb-2 w-60 rounded-lg border border-white/12 bg-[#141418] p-2.5 text-left text-[11px] leading-relaxed text-zinc-300 shadow-xl ${alignClass}`}
        >
          {title && <span className="block font-semibold text-zinc-100">{title}</span>}
          <span className="mt-0.5 block font-normal text-zinc-400">{text}</span>
        </span>
      )}
    </span>
  );
}
