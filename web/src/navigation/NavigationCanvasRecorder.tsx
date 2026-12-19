import { useEffect } from "react";
import { navDiagnosticsStore } from "./navDiagnosticsStore";
import { useNavDiagnosticsSettings } from "./useNavDiagnosticsSettings";
import { runNavPick } from "./navPickBridge";

function canvasPointer(el: HTMLCanvasElement, clientX: number, clientY: number) {
  const rect = el.getBoundingClientRect();
  return {
    ndc: [((clientX - rect.left) / rect.width) * 2 - 1, -((clientY - rect.top) / rect.height) * 2 + 1] as [
      number,
      number,
    ],
    canvasXY: [clientX - rect.left, clientY - rect.top] as [number, number],
    rect: { left: rect.left, top: rect.top, width: rect.width, height: rect.height },
  };
}

export function NavigationCanvasRecorder() {
  const { recording } = useNavDiagnosticsSettings();

  useEffect(() => {
    if (!recording) return;
    const el = document.querySelector("canvas[data-engine]") as HTMLCanvasElement | null;
    if (!el) return;

    const down = new Map<number, { x: number; y: number; gestureId: number }>();
    let lastClick = { id: "", t: 0, x: 0, y: 0 };

    const hoverSel = () => ({
      hoverId: navDiagnosticsStore.snapshot.hoveredId,
      selectionId: navDiagnosticsStore.explorerContext.selectedId,
    });

    const recordPointer = (
      ev: PointerEvent,
      domType: string,
      gestureClass: "pointer" | "click" | "dblclick" | "drag" | "cancel" | "ignored",
      gestureId: number,
      pick: ReturnType<typeof runNavPick>,
      extra?: { rejectReason?: string | null; displacementFromDown?: number | null },
    ) => {
      const ptr = canvasPointer(el, ev.clientX, ev.clientY);
      const { hoverId, selectionId } = hoverSel();
      navDiagnosticsStore.recordInput({
        gestureId,
        domType,
        pointerId: ev.pointerId,
        button: ev.button,
        buttons: ev.buttons,
        clientX: ev.clientX,
        clientY: ev.clientY,
        canvasXY: ptr.canvasXY,
        ndc: ptr.ndc,
        canvasRect: ptr.rect,
        dpr: window.devicePixelRatio,
        modifiers: { alt: ev.altKey, ctrl: ev.ctrlKey, shift: ev.shiftKey, meta: ev.metaKey },
        displacementFromDown: extra?.displacementFromDown ?? null,
        gestureClass,
        rejectReason: extra?.rejectReason ?? null,
        pick,
        hoverId,
        selectionId,
        pointerCapture: el.hasPointerCapture(ev.pointerId),
      });
    };

    const onDown = (ev: PointerEvent) => {
      if (!el.contains(ev.target as Node)) return;
      const gid = navDiagnosticsStore.nextGestureId();
      down.set(ev.pointerId, { x: ev.clientX, y: ev.clientY, gestureId: gid });
      const pick = runNavPick(ev.clientX, ev.clientY);
      recordPointer(ev, "pointerdown", "pointer", gid, pick, { displacementFromDown: 0 });
    };

    const onMove = (ev: PointerEvent) => {
      if (!navDiagnosticsStore.settings.recording) return;
      if (!down.has(ev.pointerId)) return;
      const d = down.get(ev.pointerId)!;
      const dist = Math.hypot(ev.clientX - d.x, ev.clientY - d.y);
      if (dist < 2) return;
      const pick = runNavPick(ev.clientX, ev.clientY);
      recordPointer(ev, "pointermove", dist > 4 ? "drag" : "pointer", d.gestureId, pick, { displacementFromDown: dist });
    };

    const onUp = (ev: PointerEvent) => {
      const d = down.get(ev.pointerId);
      if (!d) return;
      down.delete(ev.pointerId);
      const dist = Math.hypot(ev.clientX - d.x, ev.clientY - d.y);
      const pick = runNavPick(ev.clientX, ev.clientY);
      recordPointer(ev, "pointerup", dist > 4 ? "drag" : "pointer", d.gestureId, pick, { displacementFromDown: dist });
      if (ev.button !== 0) return;
      if (dist > 4) return;
      const now = performance.now();
      const hitId = pick.status === "hit" ? pick.primary.id : "";
      if (hitId && lastClick.id === hitId && now - lastClick.t < 320 && Math.hypot(ev.clientX - lastClick.x, ev.clientY - lastClick.y) < 6) {
        const gid = navDiagnosticsStore.nextGestureId();
        recordPointer(ev, "dblclick", "dblclick", gid, pick, { displacementFromDown: dist });
        lastClick = { id: "", t: 0, x: 0, y: 0 };
        return;
      }
      lastClick = { id: hitId, t: now, x: ev.clientX, y: ev.clientY };
      const gid = navDiagnosticsStore.nextGestureId();
      recordPointer(ev, "click", "click", gid, pick, {
        displacementFromDown: dist,
        rejectReason: pick.status === "no_hit" ? "click on empty canvas" : null,
      });
    };

    const onCancel = (ev: PointerEvent) => {
      const d = down.get(ev.pointerId);
      if (!d) return;
      down.delete(ev.pointerId);
      const pick = runNavPick(ev.clientX, ev.clientY);
      recordPointer(ev, "pointercancel", "cancel", d.gestureId, pick, { rejectReason: "pointercancel" });
    };

    el.addEventListener("pointerdown", onDown);
    el.addEventListener("pointermove", onMove);
    el.addEventListener("pointerup", onUp);
    el.addEventListener("pointercancel", onCancel);

    return () => {
      el.removeEventListener("pointerdown", onDown);
      el.removeEventListener("pointermove", onMove);
      el.removeEventListener("pointerup", onUp);
      el.removeEventListener("pointercancel", onCancel);
    };
  }, [recording]);

  return null;
}