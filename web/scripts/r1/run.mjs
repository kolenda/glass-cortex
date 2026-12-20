import { spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
for (const name of ['H01', 'H06', 'H08', 'H10', 'H15', 'forwards', 'H27']) {
  const script = fileURLToPath(new URL(name + '.mjs', import.meta.url));
  const result = spawnSync(process.execPath, ['--experimental-strip-types', script], {
    stdio: 'inherit'
  });
  if (result.error) throw result.error;
  if (result.status !== 0) process.exitCode = 1;
}
