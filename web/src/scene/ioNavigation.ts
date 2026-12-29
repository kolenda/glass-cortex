export const routes = {
  input:"children", "input/text":"text", "input/tokenizer":"pieces", "input/ids":"ids",
  embedding:"lookup", "embedding/table":"table", output:"overview",
  "output/final_rms":"rms", "output/projection":"matrix",
  "output/logits":"logit", "output/softmax":"softmax", "output/prediction":"prediction",
} as const;
export function ioRoute(id:string|null){
  return id && Object.hasOwn(routes,id) ? routes[id as keyof typeof routes] : null;
}
