import type { VocabularyEntry } from "./vocabulary";
import { hex } from "./VocabularyPanel";

export type VocabularyUsageMaps = [Map<number, number[]>, Map<number, number[]>];

export function buildVocabularyUsage(
  idsA: readonly number[] | null,
  idsB: readonly number[] | null,
): VocabularyUsageMaps {
  return [idsA, idsB].map((ids) => {
    const m = new Map<number, number[]>();
    ids?.forEach((id, p) => m.set(id, [...(m.get(id) ?? []), p]));
    return m;
  }) as VocabularyUsageMaps;
}

export function queryAlias(query: string): string {
  const q = query.toLowerCase();
  if (q === "space") return " ";
  if (q === "tab") return "\t";
  if (q === "lf" || q === "newline") return "\n";
  return q;
}

export function vocabularyEntryMatches(
  e: VocabularyEntry,
  query: string,
  filter: string,
  usage: VocabularyUsageMaps,
): boolean {
  const q = query.toLowerCase();
  const alias = queryAlias(query);
  const h = hex(e.bytes).toLowerCase();
  const emitted = e.emittedByte?.toString(16).padStart(2, "0") ?? "";
  const matches =
    !q ||
    String(e.id).includes(q) ||
    e.text.toLowerCase().includes(alias) ||
    e.display.toLowerCase().includes(q) ||
    h.includes(q) ||
    (e.emittedByte !== null && ("0x" + emitted).includes(q));
  if (!matches) return false;
  return (
    filter === "all" ||
    filter === e.tokenClass ||
    (filter === "A" && usage[0].has(e.id)) ||
    (filter === "B" && usage[1].has(e.id))
  );
}

export function filterVocabularyEntries(
  entries: VocabularyEntry[] | null,
  query: string,
  filter: string,
  usage: VocabularyUsageMaps,
): VocabularyEntry[] {
  return (entries ?? []).filter((e) => vocabularyEntryMatches(e, query, filter, usage));
}