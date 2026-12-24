import { useEffect, useMemo, useRef } from "react";
import type { VocabularyEntry } from "./vocabulary";
import { buildVocabularyUsage, filterVocabularyEntries } from "./vocabularyFilter";
import "./vocabulary.css";
export type VocabularyView = { query: string; filter: string; scroll: number; surface: "3d" | "table" };
type Props = {
  view: VocabularyView;
  onView: (view: VocabularyView) => void;
  entries: VocabularyEntry[] | null;
  idsA: readonly number[] | null;
  idsB: readonly number[] | null;
  selected: number | null;
  onSelect: (id: number) => void;
  visible: boolean;
};
export const hex = (bytes: Uint8Array) => Array.from(bytes, b => b.toString(16).toUpperCase().padStart(2, "0")).join(" ");
export function VocabularyPanel({ entries, idsA, idsB, selected, onSelect, visible, view, onView }: Props) {
  const { query, filter, scroll } = view;
  const list = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (list.current && Math.abs(list.current.scrollTop - scroll) > 1) list.current.scrollTop = scroll;
  }, [scroll, visible]);
  const usage = useMemo(() => buildVocabularyUsage(idsA, idsB), [idsA, idsB]);
  const rows = useMemo(
    () => filterVocabularyEntries(entries, query, filter, usage),
    [entries, query, filter, usage],
  );
  const start = Math.max(0, Math.floor(scroll / 36) - 5),
    end = Math.min(rows.length, start + 35);
  return (
    <div className="gc-vocab" style={{ display: visible ? "flex" : "none" }} data-testid="vocabulary-explorer">
      <h2>Vocabulary Explorer</h2>
      <p>Tokenizer entries · representation is distinct from contextual decoder output.</p>
      <div className="gc-vocab-controls">
        <div className="gc-vocab-surface" role="group" aria-label="View mode">
          <button
            type="button"
            className={view.surface === "3d" ? "active" : ""}
            aria-pressed={view.surface === "3d"}
            onClick={() => onView({ ...view, surface: "3d" })}
          >
            3D
          </button>
          <button
            type="button"
            className={view.surface === "table" ? "active" : ""}
            aria-pressed={view.surface === "table"}
            onClick={() => onView({ ...view, surface: "table" })}
          >
            Table
          </button>
        </div>
        <label>
          Search ID, text or hex{" "}
          <input
            value={query}
            onChange={(e) => onView({ ...view, query: e.target.value, scroll: 0 })}
            placeholder="e.g. 269, space, 0xFF"
          />
        </label>
        <label>
          Filter{" "}
          <select value={filter} onChange={(e) => onView({ ...view, filter: e.target.value, scroll: 0 })}>
            <option value="all">All</option>
            <option value="special">Special</option>
            <option value="byte">Byte fallback</option>
            <option value="normal">Normal</option>
            <option value="A">Used in A</option>
            <option value="B">Used in B</option>
          </select>
        </label>
        <span>{rows.length} / 512</span>
      </div>
      {!entries ? (
        <p>Vocabulary unavailable.</p>
      ) : (
        <>
          <div className="gc-vocab-row gc-vocab-heading">
            <span>ID</span>
            <span>Token text</span>
            <span>Raw bytes (hex)</span>
            <span>Score</span>
            <span>Class</span>
            <span title="Usage in prompt A">A</span>
            <span title="Usage in prompt B">B</span>
          </div>
          <div className="gc-vocab-list" ref={list} onScroll={(e) => onView({ ...view, scroll: e.currentTarget.scrollTop })}>
            <div style={{ height: rows.length * 36, position: "relative" }}>
              {rows.slice(start, end).map((e, i) => (
                <button
                  type="button"
                  className={`gc-vocab-row ${selected === e.id ? "selected" : ""}`}
                  style={{ position: "absolute", top: (start + i) * 36 }}
                  key={e.id}
                  data-vocab-index={start + i}
                  onKeyDown={(event) => {
                    if (event.key !== "ArrowDown" && event.key !== "ArrowUp" && event.key !== "Home" && event.key !== "End")
                      return;
                    event.preventDefault();
                    const index =
                      event.key === "Home"
                        ? 0
                        : event.key === "End"
                          ? rows.length - 1
                          : Math.max(0, Math.min(rows.length - 1, start + i + (event.key === "ArrowDown" ? 1 : -1)));
                    if (list.current) {
                      list.current.scrollTop = Math.max(0, index * 36 - 72);
                      onView({ ...view, scroll: list.current.scrollTop });
                      requestAnimationFrame(() =>
                        list.current?.querySelector<HTMLButtonElement>(`[data-vocab-index="${index}"]`)?.focus(),
                      );
                    }
                  }}
                  onClick={() => onSelect(e.id)}
                  aria-pressed={selected === e.id}
                >
                  <span>{e.id}</span>
                  <strong>{e.display || "∅"}</strong>
                  <span>{hex(e.bytes)}</span>
                  <span>{e.score}</span>
                  <span>{e.tokenClass}</span>
                  <span>{idsA ? (usage[0].get(e.id)?.length ?? 0) : "—"}</span>
                  <span>{idsB ? (usage[1].get(e.id)?.length ?? 0) : "—"}</span>
                </button>
              ))}
            </div>
          </div>
        </>
      )}
    </div>
  );
}
export function VocabularyInspector({
  entry,
  idsA,
  idsB,
  onRanking,
  onEmbedding,
  canRank,
  canEmbed,
  matchesFilter = true,
}: {
  entry: VocabularyEntry | null;
  idsA: readonly number[] | null;
  idsB: readonly number[] | null;
  onRanking: (stage: "logits" | "softmax") => void;
  onEmbedding: () => void;
  canRank: boolean;
  canEmbed: boolean;
  matchesFilter?: boolean;
}) {
  if (!entry)
    return (
      <section className="gc-vocab-inspector">
        <h3>Vocabulary</h3>
        <p>Select a token to inspect it.</p>
      </section>
    );
  const positions = (ids: readonly number[] | null) =>
    ids ? ids.flatMap((id, i) => (id === entry.id ? [i] : [])).join(", ") || "—" : "Unavailable";
  return (
    <section className="gc-vocab-inspector">
      <h3>Token {entry.id}</h3>
      <div className="gc-vocab-token">{entry.display || "∅"}</div>
      {!matchesFilter ? (
        <p className="gc-vocab-filter-note">Selected token is outside the current search or filter.</p>
      ) : null}
      <dl>
        <dt>Class</dt>
        <dd>{entry.tokenClass}</dd>
        <dt>Raw hex</dt>
        <dd>{hex(entry.bytes) || "—"}</dd>
        <dt>Score</dt>
        <dd>{entry.score}</dd>
        <dt>After BOS</dt>
        <dd>
          {entry.tokenClass === "byte"
            ? `byte 0x${entry.emittedByte!.toString(16).toUpperCase().padStart(2, "0")}`
            : entry.display.startsWith("␠")
              ? entry.display.slice(1) || "∅"
              : entry.display || "∅"}
        </dd>
        <dt>Fallback byte</dt>
        <dd>{entry.emittedByte === null ? "—" : `0x${entry.emittedByte.toString(16).toUpperCase().padStart(2, "0")}`}</dd>
        <dt>Prompt A positions</dt>
        <dd>{positions(idsA)}</dd>
        <dt>Prompt B positions</dt>
        <dd>{positions(idsB)}</dd>
      </dl>
      <p>Decoder output can depend on the previous token; byte fallback represents a byte. A NUL byte terminates the C string.</p>
      <button disabled={!canRank} onClick={() => onRanking("logits")}>
        Output logits
      </button>
      <button disabled={!canRank} onClick={() => onRanking("softmax")}>
        Output softmax
      </button>
      <button disabled={!canEmbed} onClick={onEmbedding}>
        Embedding row
      </button>
    </section>
  );
}