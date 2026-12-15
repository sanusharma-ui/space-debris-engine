import React from "react";
import { Radio, RefreshCw, Signal } from "lucide-react";

export function DsnLivePanel({ dsn, loading, onRefresh }) {
  const stations = dsn?.stations || [];
  const activeLinks = dsn?.active_links || [];

  return (
    <section className="rounded-xl border border-white/8 bg-[#111114] p-4 sm:p-5 space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-white/8 pb-3">
        <div>
          <div className="flex items-center gap-2">
            <Radio className="h-4 w-4 text-sky-400" />
            <h3 className="text-sm font-medium text-zinc-100">
              NASA Deep Space Network (DSN) · Live Antenna Feed
            </h3>
          </div>
          <p className="mt-0.5 text-xs text-zinc-400">
            Real-time communication links from Goldstone, Madrid, and Canberra 70m/34m radio dishes
          </p>
        </div>

        <div className="flex items-center gap-2">
          <span className="rounded-md border border-white/10 bg-zinc-900 px-2 py-1 font-mono text-[11px] text-zinc-300 tabular-nums">
            {dsn?.active_link_count ?? 0} active links
          </span>
          <button
            type="button"
            onClick={onRefresh}
            disabled={loading}
            className="inline-flex h-8 items-center gap-1.5 rounded-md border border-white/10 bg-zinc-900 px-2.5 text-xs font-medium text-zinc-200 transition hover:bg-zinc-800 disabled:opacity-50"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`} />
            Refresh
          </button>
        </div>
      </div>

      {/* 3 DSN Ground Complexes Summary */}
      {stations.length > 0 && (
        <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
          {stations.map((st) => (
            <div
              key={st.id || st.name}
              className="flex items-center justify-between rounded-lg border border-white/8 bg-zinc-950/75 px-3.5 py-2.5"
            >
              <div>
                <div className="text-xs font-semibold text-zinc-100">{st.name}</div>
                <div className="text-[11px] text-zinc-500">{st.region || st.code}</div>
              </div>
              <div className="text-right font-mono tabular-nums">
                <div className="text-sm font-semibold text-sky-300">
                  {st.active_dish_count ?? 0}
                </div>
                <div className="text-[10px] uppercase text-zinc-500">active</div>
              </div>
            </div>
          ))}
        </div>
      )}

      {/* Active Links Grid */}
      {activeLinks.length > 0 ? (
        <div className="grid grid-cols-1 gap-2.5 md:grid-cols-2 xl:grid-cols-3">
          {activeLinks.slice(0, 9).map((link, idx) => (
            <div
              key={`${link.dish}-${link.spacecraft_code}-${idx}`}
              className="rounded-lg border border-white/8 bg-zinc-950/75 p-3"
            >
              <div className="flex items-start justify-between gap-2">
                <div className="min-w-0">
                  <div className="truncate text-xs font-semibold text-zinc-100">
                    {link.spacecraft_name}
                  </div>
                  <div className="font-mono text-[11px] text-zinc-500">
                    {link.station} · {link.dish}
                  </div>
                </div>
                <span className="inline-flex shrink-0 items-center gap-1 rounded border border-emerald-500/25 bg-emerald-500/10 px-1.5 py-0.5 font-mono text-[10px] text-emerald-300">
                  <Signal className="h-2.5 w-2.5" />
                  {link.direction}
                </span>
              </div>

              <div className="mt-2.5 grid grid-cols-3 gap-2 border-t border-white/6 pt-2 font-mono text-[11px] tabular-nums">
                <div>
                  <div className="text-[9px] uppercase text-zinc-500">Rate</div>
                  <div className="text-zinc-200">{link.data_rate_str || "Carrier"}</div>
                </div>
                <div>
                  <div className="text-[9px] uppercase text-zinc-500">Band</div>
                  <div className="text-sky-300">{link.band || "—"}</div>
                </div>
                <div>
                  <div className="text-[9px] uppercase text-zinc-500">Signal</div>
                  <div className="text-zinc-300">
                    {link.power_dbm != null ? `${link.power_dbm.toFixed(1)} dBm` : "—"}
                  </div>
                </div>
              </div>
            </div>
          ))}
        </div>
      ) : (
        <div className="rounded-lg border border-dashed border-white/10 bg-zinc-950/50 p-5 text-center text-xs text-zinc-500">
          {dsn?.warning
            ? "Live NASA DSN stream is currently unreachable offline. Click Refresh when connected."
            : "No active DSN antenna telemetry loaded yet."}
        </div>
      )}
    </section>
  );
}
