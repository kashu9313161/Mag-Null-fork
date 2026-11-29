import { type CSSProperties, type PointerEvent as ReactPointerEvent, type RefObject, useCallback, useState } from "react";

const KEY = "magnull.console.layout";
const DEFAULT = { split: 60, rail: true, inspector: true };

function load(): typeof DEFAULT {
  try {
    const v = JSON.parse(localStorage.getItem(KEY) ?? "{}");
    return { ...DEFAULT, ...v, split: Math.min(85, Math.max(20, Number(v.split) || DEFAULT.split)) };
  } catch {
    return DEFAULT;
  }
}

/** Console layout: map / RF split (remembered), map focus, collapsible side panels. */
export function useConsoleLayout(mainRef: RefObject<HTMLElement | null>) {
  const [state, setState] = useState(load);
  const [mapFocus, setMapFocus] = useState(false);
  // Scrolling the RF panels down shrinks the map to 30 % (not saved); back at the top it returns.
  const [compact, setCompact] = useState(false);
  const onCentreScroll = useCallback((e: { currentTarget: HTMLElement }) => {
    setCompact(e.currentTarget.scrollTop > 24);
  }, []);

  const update = useCallback((patch: Partial<typeof DEFAULT>) => {
    setState((s) => {
      const next = { ...s, ...patch };
      try { localStorage.setItem(KEY, JSON.stringify(next)); } catch { /* storage blocked */ }
      return next;
    });
  }, []);

  /** Drag the splitter: map height as a percentage of the centre column. */
  const startDrag = useCallback((e: ReactPointerEvent<HTMLElement>) => {
    const main = mainRef.current;
    if (!main) return;
    e.preventDefault();
    const rect = main.getBoundingClientRect();
    const move = (ev: PointerEvent) => {
      const pct = ((ev.clientY - rect.top) / rect.height) * 100;
      update({ split: Math.round(Math.min(85, Math.max(20, pct))) });
    };
    const up = () => {
      window.removeEventListener("pointermove", move);
      window.removeEventListener("pointerup", up);
    };
    window.addEventListener("pointermove", move);
    window.addEventListener("pointerup", up);
  }, [mainRef, update]);

  const style: CSSProperties = {
    gridTemplateColumns: `${state.rail ? "360px" : "30px"} minmax(0, 1fr) ${state.inspector ? "340px" : "30px"}`,
    gridTemplateRows: mapFocus ? "minmax(0, 1fr) 28px 0px" : `${compact ? Math.min(30, state.split) : state.split}% 28px minmax(0, 1fr)`,
  };
  return { ...state, compact, onCentreScroll, mapFocus, setMapFocus, update, startDrag, style };
}
