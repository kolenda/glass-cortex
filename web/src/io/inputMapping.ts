import type { VocabularyEntry } from "./vocabulary.ts";

export type Span = { start:number; end:number };
export type Character = Span & { u:number; text:string };
export type Piece = Span & { id:number; prefix:boolean; generated:boolean };
export const hex = (n:number, width=2) => n.toString(16).toUpperCase().padStart(width,"0");
export const visible = (s:string) => s.replaceAll(" ","␠").replaceAll("\n","↵").replaceAll("\r","␍").replaceAll("\t","⇥")
  .replace(/[\x00-\x1f\u200b-\u200f\u202a-\u202e\u2066-\u2069]/g,c=>"U+"+hex(c.charCodeAt(0),4));
export const overlaps = (a:Span,b:Span) => a.start<b.end && b.start<a.end && a.start<a.end && b.start<b.end;
export type InputMap = ReturnType<typeof mapPrompt>;

export function mapPrompt(text:string, ids:readonly number[], vocab:readonly VocabularyEntry[]|null, segment=true) {
  const encoder=new TextEncoder();
  const invalid=/[\uD800-\uDFFF]/u.test(text);
  const bytes=invalid?new Uint8Array():encoder.encode(text);
  const scalars:Character[]=[], groups:Character[]=[];
  const byteToScalar:number[]=[], byteToGroup:number[]=[], byteToToken:number[]=[];
  let u=0,b=0;
  if(!invalid) for(const ch of text){
    const end=b+encoder.encode(ch).length;
    scalars.push({u,text:ch,start:b,end});
    while(b<end) byteToScalar[b++]=scalars.length-1;
    u+=ch.length;
  }
  const segmented=segment && typeof Intl.Segmenter==="function";
  if(segmented && !invalid){
    let c=0;
    for(const {segment:part,index} of new Intl.Segmenter(undefined,{granularity:"grapheme"}).segment(text)){
      const start=scalars[c].start;
      while(c<scalars.length && scalars[c].u<index+part.length)c++;
      groups.push({u:index,text:part,start,end:scalars[c-1].end});
    }
  } else groups.push(...scalars);
  groups.forEach((g,i)=>{for(let j=g.start;j<g.end;j++)byteToGroup[j]=i});
  const result={text,bytes,groups,scalars,segmented,byteToScalar,byteToGroup,byteToToken};
  const fail=(error:string)=>({...result,error,byteToToken:[] as number[],pieces:ids.map(id=>emptyPiece(id))});
  if(invalid)return fail("Unpaired UTF-16 surrogate · UTF-8 unavailable");
  if(text.includes("\0"))return fail("C stops at NUL · unused from UTF-16 index "+text.indexOf("\0"));
  if(!vocab)return fail("Vocabulary unavailable · IDs only");
  if(ids[0]!==1||ids.length>512)return fail("Invalid BOS or context");
  const pieces:Piece[]=[emptyPiece(1)];
  // The virtual byte at -1 belongs to the dummy prefix, never to the user's text.
  let cursor=bytes.length?-1:0;
  for(let p=1;p<ids.length;p++){
    const id=ids[p], entry=vocab[id];
    if(!entry||entry.id!==id||entry.tokenClass==="special")return fail("Unexpected entry at p"+p);
    const raw=entry.tokenClass==="byte"?[entry.emittedByte]:entry.bytes;
    if(!raw.length || (entry.tokenClass==="byte" && entry.emittedByte!==id-3))return fail("Invalid payload");
    const start=cursor;
    for(const value of raw){
      if(value!==(cursor<0?32:bytes[cursor]))return fail("Byte mismatch at p"+p);
      cursor++;
    }
    pieces.push({id,start:Math.max(0,start),end:cursor,prefix:start<0,generated:false});
    for(let i=Math.max(0,start);i<cursor;i++)byteToToken[i]=p;
  }
  return cursor===bytes.length?{...result,pieces,error:""}:fail("Incomplete byte coverage");
}

export function emptyPiece(id:number,generated=false):Piece {
  return {id,start:0,end:0,prefix:false,generated};
}
