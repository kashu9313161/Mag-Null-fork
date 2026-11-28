import { Profiler, type ProfilerOnRenderCallback, type ReactNode } from "react";

/** Opt-in performance probe: open the console with ?profile=1, then read
 *  window.__magnullPerf in DevTools (or let a test harness read it).
 *  Records React commit time per wrapped section, browser frame rate
 *  (requestAnimationFrame) and long tasks (> 50 ms main-thread blocks). */
export const PROFILE = new URLSearchParams(location.search).has("profile");

interface Section { renders: number; ms: number; maxMs: number }
interface Perf { sections: Record<string, Section>; rafFrames: number; longTasks: number; longTaskMs: number;
  since: number; reset: () => void; report: () => Record<string, unknown> }

function makePerf(): Perf {
  const p: Perf = {
    sections: {}, rafFrames: 0, longTasks: 0, longTaskMs: 0, since: performance.now(),
    reset() { p.sections = {}; p.rafFrames = 0; p.longTasks = 0; p.longTaskMs = 0; p.since = performance.now(); },
    report() {
      const s = (performance.now() - p.since) / 1000;
      return {
        seconds: +s.toFixed(1), fps: +(p.rafFrames / s).toFixed(1),
        longTasksPerS: +(p.longTasks / s).toFixed(2), longTaskMsPerS: +(p.longTaskMs / s).toFixed(1),
        sections: Object.fromEntries(Object.entries(p.sections).map(([k, v]) =>
          [k, { rendersPerS: +(v.renders / s).toFixed(1), msPerS: +(v.ms / s).toFixed(1),
            meanMs: +(v.ms / Math.max(1, v.renders)).toFixed(2), maxMs: +v.maxMs.toFixed(1) }])),
      };
    },
  };
  const tick = () => { p.rafFrames++; requestAnimationFrame(tick); };
  requestAnimationFrame(tick);
  try {
    new PerformanceObserver((list) => {
      for (const e of list.getEntries()) { p.longTasks++; p.longTaskMs += e.duration; }
    }).observe({ type: "longtask", buffered: false });
  } catch { /* longtask not supported */ }
  return p;
}

const perf: Perf | null = PROFILE ? makePerf() : null;
if (perf) (window as unknown as { __magnullPerf: Perf }).__magnullPerf = perf;

const onRender: ProfilerOnRenderCallback = (id, _phase, actualMs) => {
  if (!perf) return;
  const s = (perf.sections[id] ??= { renders: 0, ms: 0, maxMs: 0 });
  s.renders++; s.ms += actualMs; s.maxMs = Math.max(s.maxMs, actualMs);
};

/** Wraps a section in a React Profiler only when ?profile=1 is set. */
export function Prof({ id, children }: { id: string; children: ReactNode }) {
  return PROFILE ? <Profiler id={id} onRender={onRender}>{children}</Profiler> : <>{children}</>;
}
