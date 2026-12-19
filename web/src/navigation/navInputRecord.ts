import { navDiagnosticsStore } from "./navDiagnosticsStore";
import { runNavPick } from "./navPickBridge";
import { wheelDyPx } from "../scene/semanticZoom";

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

function hoverSel() {
  return {
    hoverId: navDiagnosticsStore.snapshot.hoveredId,
    selectionId: navDiagnosticsStore.explorerContext.selectedId,
  };
}

export function recordWheelInput(ev: WheelEvent, el: HTMLCanvasElement): void {
  if (!navDiagnosticsStore.settings.recording) return;
  const gid = navDiagnosticsStore.nextGestureId();
  const ptr = canvasPointer(el, ev.clientX, ev.clientY);
  const dyPx = wheelDyPx(ev.deltaY, ev.deltaMode, el.clientHeight);
  const pick = runNavPick(ev.clientX, ev.clientY);
  const { hoverId, selectionId } = hoverSel();
  navDiagnosticsStore.recordInput({
    gestureId: gid,
    domType: "wheel",
    pointerId: -1,
    button: 0,
    buttons: 0,
    clientX: ev.clientX,
    clientY: ev.clientY,
    canvasXY: ptr.canvasXY,
    ndc: ptr.ndc,
    canvasRect: ptr.rect,
    dpr: window.devicePixelRatio,
    modifiers: { alt: ev.altKey, ctrl: ev.ctrlKey, shift: ev.shiftKey, meta: ev.metaKey },
    wheel: {
      deltaX: ev.deltaX,
      deltaY: ev.deltaY,
      deltaZ: ev.deltaZ,
      deltaMode: ev.deltaMode,
      dyPx,
      direction: dyPx < -2 ? "in" : dyPx > 2 ? "out" : "none",
    },
    displacementFromDown: null,
    gestureClass: "wheel",
    rejectReason: null,
    pick,
    hoverId,
    selectionId,
    pointerCapture: null,
  });
}