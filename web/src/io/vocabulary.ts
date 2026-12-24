export type VocabularyEntry = { id: number; score: number; bytes: Uint8Array; text: string; display: string; tokenClass: "special" | "byte" | "normal"; emittedByte: number | null };

/** Parse the tokenizer asset, preserving its payload separately from decoder output. */
export function parseVocabulary(buffer: ArrayBuffer): VocabularyEntry[] {
  const view = new DataView(buffer);
  if (view.byteLength < 4) throw new Error("Truncated tokenizer header");
  const max = view.getUint32(0, true);
  if (max === 0 || max > buffer.byteLength) throw new Error("Invalid tokenizer maximum length");
  const decoder = new TextDecoder("utf-8", { fatal: false });
  const entries: VocabularyEntry[] = [];
  let offset = 4;
  for (let id = 0; id < 512; id++) {
    if (offset + 8 > view.byteLength) throw new Error("Truncated tokenizer entry");
    const score = view.getFloat32(offset, true);
    const len = view.getInt32(offset + 4, true);
    offset += 8;
    if (!Number.isFinite(score) || len < 0 || len > max || offset + len > view.byteLength) throw new Error("Invalid tokenizer entry");
    const bytes = new Uint8Array(buffer.slice(offset, offset + len));
    offset += len;
    const text = decoder.decode(bytes);
    const expectedByte = id >= 3 && id <= 258 ? id - 3 : null;
    if (expectedByte !== null && text !== `<0x${expectedByte.toString(16).toUpperCase().padStart(2, "0")}>`) throw new Error("Invalid byte fallback vocabulary");
    const tokenClass = id < 3 ? "special" : expectedByte !== null ? "byte" : "normal";
    const display = text.replaceAll(" ", "␠").replaceAll("\t", "⇥").replaceAll("\n", "↵").replaceAll("\r", "␍").replace(/[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]/g, c => `\\x${c.charCodeAt(0).toString(16).padStart(2, "0")}`);
    entries.push({ id, score, bytes, text, display, tokenClass, emittedByte: expectedByte });
  }
  if (offset !== view.byteLength) throw new Error("Trailing tokenizer data");
  return entries;
}
