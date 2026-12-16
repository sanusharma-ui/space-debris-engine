import React, { useEffect, useImperativeHandle, useRef, useState } from "react";
import { BookOpen, Compass, HelpCircle, Radar, Sparkles, Sun, X } from "lucide-react";

const TOUR_STEPS = [
  {
    icon: Radar,
    title: "Live Conjunction Scan",
    plain:
      "Click one button to pull fresh live satellite & space-junk data from CelesTrak and check if anything is passing close to ISS, Tiangong, or Hubble.",
    detail: "Uses vectorized SGP4 screening followed by high-precision RK45 physics confirmation.",
  },
  {
    icon: Compass,
    title: "Deep Space, Solar System & ISS",
    plain:
      "Explore a live Solar System map, see how far Voyager 1 & 2 are beyond our solar system, watch NASA's giant radio dishes talk to spacecraft right now, and check when ISS flies over your city.",
    detail: "Powered by JPL Keplerian ephemeris, NASA DSN live XML, and topocentric SGP4 pass prediction.",
  },
  {
    icon: Sun,
    title: "Space Weather & Live Events",
    plain:
      "Track solar storms from NOAA, upcoming SpaceX/ISRO/NASA launches, approaching asteroids, and NASA's Picture of the Day.",
    detail: "Live solar activity automatically scales atmospheric drag inside our orbital physics engine.",
  },
  {
    icon: Sparkles,
    title: "Analysis Workbench & Mission AI",
    plain:
      "Test 'what-if' thruster burns to dodge debris, run Monte Carlo probability simulations, or ask the AI assistant to explain any result in simple terms.",
    detail: "Every recommended dodge direction is verified by full RK45 propagation — never guessed.",
  },
];

const GLOSSARY = [
  {
    term: "TLE (Two-Line Element)",
    meaning: "A compact 2-line orbital recipe published daily by space tracking networks that tells us where any satellite or debris piece is right now.",
  },
  {
    term: "TCA (Time of Closest Approach)",
    meaning: "The exact moment when a satellite and a piece of space debris pass nearest to each other.",
  },
  {
    term: "Collision Probability (Pc)",
    meaning: "The estimated chance of an impact given orbit uncertainty. NASA typically considers moving ISS when Pc rises above 1 in 10,000 (1e-4).",
  },
  {
    term: "B-Plane Bullseye",
    meaning: "A flat 2D target snapshot taken at closest approach. The blue circle is the satellite; the amber rings show where the debris could pass; green shows where it moves after a dodge burn.",
  },
  {
    term: "RTN Burn (Prograde / Radial / Normal)",
    meaning: "The 3 directions a spacecraft can fire thrusters: Prograde (+T) speeds up along its path, Radial (+R) pushes away from Earth, and Normal (+N) tilts the orbit.",
  },
  {
    term: "Kp-Index & Atmospheric Drag",
    meaning: "A 0–9 solar storm scale. Strong geomagnetic storms (Kp ≥ 5) heat and puff up Earth's upper atmosphere, creating more air drag on low-orbit satellites.",
  },
  {
    term: "1 AU & Light-Time",
    meaning: "1 AU is the average distance from Earth to the Sun (~150 million km). Light-time is how long a radio message takes to travel at light speed.",
  },
];

/**
 * Clean native modal <dialog> Mission Guide so non-aerospace visitors can
 * understand the entire Space Lab in 30 seconds without cluttering the dashboard.
 */
export const MissionGuideDialog = React.forwardRef(function MissionGuideDialog(
  { plainMode, onTogglePlainMode },
  ref,
) {
  const dialogRef = useRef(null);
  const [tab, setTab] = useState("tour");

  const open = () => {
    const dlg = dialogRef.current;
    if (dlg && !dlg.open) dlg.showModal();
  };

  const close = () => {
    const dlg = dialogRef.current;
    if (dlg && dlg.open) dlg.close();
  };

  useImperativeHandle(ref, () => ({ open, close }));

  useEffect(() => {
    const dlg = dialogRef.current;
    if (!dlg || "closedBy" in HTMLDialogElement.prototype) return;

    const outside = (e) => {
      const r = dlg.getBoundingClientRect();
      return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
    };
    let pressedOutside = false;
    const onDown = (e) => {
      pressedOutside = outside(e);
    };
    const onUp = (e) => {
      if (pressedOutside && outside(e)) close();
    };
    dlg.addEventListener("pointerdown", onDown);
    dlg.addEventListener("pointerup", onUp);
    return () => {
      dlg.removeEventListener("pointerdown", onDown);
      dlg.removeEventListener("pointerup", onUp);
    };
  }, []);

  return (
    <dialog
      ref={dialogRef}
      closedby="any"
      aria-labelledby="mission-guide-title"
      className="m-auto w-[min(42rem,calc(100vw-2rem))] max-h-[85svh] overflow-hidden rounded-2xl border border-white/12 bg-[#111114] p-0 text-zinc-100 shadow-2xl backdrop:bg-black/70 backdrop:backdrop-blur-xs"
    >
      <div className="flex max-h-[85svh] flex-col">
        {/* Header */}
        <div className="flex items-center justify-between border-b border-white/8 px-5 py-4">
          <div className="flex items-center gap-2.5">
            <div className="flex h-8 w-8 items-center justify-center rounded-lg border border-white/10 bg-zinc-900 text-sky-400">
              <HelpCircle className="h-4 w-4" />
            </div>
            <div>
              <h1 id="mission-guide-title" className="text-sm font-semibold text-zinc-50">
                SpaceDeb Lab · Quick Guide
              </h1>
              <p className="text-xs text-zinc-400">
                Plain-English overview &amp; orbital terms explained simply
              </p>
            </div>
          </div>

          <button
            type="button"
            onClick={close}
            autoFocus
            aria-label="Close guide"
            className="inline-flex h-8 w-8 items-center justify-center rounded-md border border-white/10 bg-zinc-900 text-zinc-400 transition hover:bg-zinc-800 hover:text-zinc-100"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        {/* Plain-English Mode Banner */}
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-white/8 bg-zinc-950/70 px-5 py-3">
          <div className="min-w-0">
            <div className="text-xs font-medium text-zinc-100">
              Plain-English Summaries on Dashboard
            </div>
            <p className="text-[11px] text-zinc-400">
              Shows a gentle 1-sentence human explanation on key scan &amp; weather cards
            </p>
          </div>
          <button
            type="button"
            role="switch"
            aria-checked={plainMode}
            onClick={() => onTogglePlainMode?.(!plainMode)}
            className={`relative inline-flex h-6 w-11 shrink-0 items-center rounded-full border transition ${
              plainMode
                ? "border-sky-400/50 bg-sky-500/30"
                : "border-white/12 bg-zinc-900"
            }`}
          >
            <span
              className={`inline-block h-4 w-4 rounded-full bg-zinc-100 transition-transform ${
                plainMode ? "translate-x-5" : "translate-x-1"
              }`}
            />
          </button>
        </div>

        {/* Clean Tabs */}
        <div role="tablist" aria-label="Guide sections" className="sl-tablist px-5">
          <button
            type="button"
            role="tab"
            aria-selected={tab === "tour"}
            onClick={() => setTab("tour")}
            className="sl-tab inline-flex items-center gap-1.5"
          >
            <Sparkles className="h-3.5 w-3.5" />
            30-Second Tour
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={tab === "glossary"}
            onClick={() => setTab("glossary")}
            className="sl-tab inline-flex items-center gap-1.5"
          >
            <BookOpen className="h-3.5 w-3.5" />
            Terms Made Simple
          </button>
        </div>

        {/* Body */}
        <div className="sl-scroller flex-1 overflow-y-auto p-5">
          {tab === "tour" ? (
            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
              {TOUR_STEPS.map((step) => {
                const Icon = step.icon;
                return (
                  <div
                    key={step.title}
                    className="rounded-xl border border-white/8 bg-zinc-950/75 p-4"
                  >
                    <div className="flex items-center gap-2 text-xs font-semibold text-zinc-100">
                      <Icon className="h-4 w-4 text-sky-400" />
                      {step.title}
                    </div>
                    <p className="mt-2 text-xs leading-relaxed text-zinc-300">{step.plain}</p>
                    <p className="mt-2 border-t border-white/6 pt-2 text-[11px] text-zinc-500">
                      {step.detail}
                    </p>
                  </div>
                );
              })}
            </div>
          ) : (
            <div className="space-y-2.5">
              {GLOSSARY.map((item) => (
                <div
                  key={item.term}
                  className="rounded-lg border border-white/8 bg-zinc-950/75 p-3.5"
                >
                  <div className="font-mono text-xs font-semibold text-sky-300">{item.term}</div>
                  <p className="mt-1 text-xs leading-relaxed text-zinc-300">{item.meaning}</p>
                </div>
              ))}
            </div>
          )}
        </div>

        {/* Footer */}
        <div className="flex items-center justify-between border-t border-white/8 bg-zinc-950/60 px-5 py-3 text-[11px] text-zinc-500">
          <span>Tip: Hover or tap any small (?) icon next to a metric for an instant explanation.</span>
          <button
            type="button"
            onClick={close}
            className="rounded-md bg-zinc-100 px-3 py-1 text-xs font-medium text-zinc-950 transition hover:bg-white"
          >
            Got it
          </button>
        </div>
      </div>
    </dialog>
  );
});
