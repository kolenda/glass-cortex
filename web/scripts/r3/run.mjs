import { spawnSync } from "node:child_process";
import { fileURLToPath } from "node:url";

const gc = ["--experimental-strip-types", "--expose-gc"];
for (const name of ["H11", "H12", "worker-embind"]) {
  const script = fileURLToPath(new URL(`${name}.mjs`, import.meta.url));
  const result = spawnSync(process.execPath, [...gc, script], { stdio: "inherit" });
  if (result.status !== 0) process.exit(result.status ?? 1);
}