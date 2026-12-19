import type { SideTermination, SideView, TimelineSnapshot } from "./timelineTypes.ts";

export function scrubRange(snapshot: TimelineSnapshot): { min: number; max: number } {
  if (snapshot.scrub) {
    return { min: snapshot.scrub.frozenKMin, max: snapshot.scrub.frozenKMax };
  }
  return { min: snapshot.kMin, max: snapshot.K };
}

export function formatEndNote(note: string | null): string | null {
  if (!note) return null;
  const m = note.match(/^koniec przy k=(\d+)$/);
  if (m) return `ended at k=${m[1]}`;
  return note;
}

export function terminationLabel(term: SideTermination | null): string | null {
  if (!term) return null;
  if (term.reason === "eos") return "EOS";
  if (term.reason === "stop") return "Stop";
  if (term.reason === "limit") {
    return term.limitCause === "context" ? "Context limit" : "Token limit";
  }
  return term.reason;
}

export function sideStatusLine(side: SideView): string {
  const parts: string[] = [`Side ${side.side}`, `p=${side.cursor.position ?? "—"}`];
  if (side.cursor.missing) parts.push("no position");
  parts.push(side.status);
  const term = terminationLabel(side.termination);
  if (term) parts.push(term);
  const note = formatEndNote(side.endNote);
  if (note) parts.push(note);
  return parts.join(" · ");
}

export function cursorAriaValueText(snapshot: TimelineSnapshot): string {
  const { k, K } = snapshot;
  return `step ${k} of ${K}`;
}