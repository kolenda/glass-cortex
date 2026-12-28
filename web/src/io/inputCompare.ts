import type { InputMap, Span } from "./inputMapping.ts";

// Only align unchanged ends. The middle may have different token boundaries on both sides.
export function alignment(a:InputMap,b:InputMap) {
  const A=a.groups,B=b.groups,n=Math.min(A.length,B.length);
  let left=0,right=0;
  while(left<n && A[left].text===B[left].text)left++;
  while(right<n-left && A[A.length-right-1].text===B[B.length-right-1].text)right++;
  const range=(m:InputMap):Span=>({start:m.groups[left]?.start??m.bytes.length,
    end:m.groups[m.groups.length-right]?.start??m.bytes.length});
  return {left,right,A:range(a),B:range(b)};
}

export function pairedPosition(a:InputMap,b:InputMap,p:number){
  const piece=a.pieces[p];
  if(a.error||b.error||!piece)return null;
  if(!p)return 0;
  const {A}=alignment(a,b);
  const shift=piece.end<=A.start?0:piece.start>=A.end?b.bytes.length-a.bytes.length:null;
  if(shift===null)return null;
  const i=b.pieces.findIndex(t=>t.id===piece.id && t.prefix===piece.prefix &&
    t.start===piece.start+shift && t.end===piece.end+shift);
  return i<0?null:i;
}
