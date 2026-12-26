/**
 * npm test [-- --hardware]
 *
 * Runs checks.ts in a headless Chrome over the DevTools protocol. Chrome draws with SwiftShader, its
 * software GL, so the result is the same with and without a graphics card; --hardware uses the card.
 * CHROME_PATH picks another browser.
 */
import { spawn } from 'node:child_process';
import { existsSync, mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { createServer } from 'vite';
import type { Check } from './checks.ts';

const TIMEOUT = 180_000;
const chrome = [
  process.env.CHROME_PATH,
  '/usr/bin/google-chrome',
  '/usr/bin/chromium',
  '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
  'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe',
].find(p => p && existsSync(p));
if (!chrome) { console.error('No Chrome found: set CHROME_PATH.'); process.exit(2); }

const profile = mkdtempSync(join(tmpdir(), 'fract-gpu-'));
const server = await createServer({
  root: join(import.meta.dirname, '..'), configFile: false, logLevel: 'error', cacheDir: join(profile, 'vite'), server: { port: 0, host: '127.0.0.1', fs: { allow: ['..'] } },
});
await server.listen();
const gl = process.argv.includes('--hardware') ? ['--enable-gpu'] : ['--use-angle=swiftshader', '--enable-unsafe-swiftshader'];
const browser = spawn(chrome, ['--headless=new', '--remote-debugging-port=0', `--user-data-dir=${profile}`, '--no-first-run', '--mute-audio', ...gl, 'about:blank'], { stdio: ['ignore', 'ignore', 'pipe'] });

let failed = 1;
try {
  const endpoint = await new Promise<string>((ok, no) => {
    let log = '';
    browser.stderr.on('data', d => { log += d; const m = /DevTools listening on ws:\/\/([^/]+)/.exec(log); if (m) ok(m[1]); });
    browser.on('exit', code => no(new Error(`Chrome exited with ${code}\n${log}`)));
  });
  const pages = await (await fetch(`http://${endpoint}/json`)).json() as { type: string; webSocketDebuggerUrl: string }[];
  const socket = new WebSocket(pages.find(p => p.type === 'page')!.webSocketDebuggerUrl);
  await new Promise(ok => { socket.onopen = ok; });

  const errors: string[] = [], waiting = new Map<number, (m: any) => void>();
  let id = 0;
  socket.onmessage = e => {
    const m = JSON.parse(e.data);
    if (m.id) { waiting.get(m.id)?.(m); waiting.delete(m.id); }
    else if (m.method === 'Runtime.exceptionThrown') errors.push(m.params.exceptionDetails.exception?.description ?? m.params.exceptionDetails.text);
    else if (m.method === 'Runtime.consoleAPICalled' && m.params.type === 'error') errors.push(m.params.args.map((a: any) => a.value ?? a.description).join(' '));
  };
  const send = (method: string, params = {}) => new Promise<any>(ok => { waiting.set(++id, ok); socket.send(JSON.stringify({ id, method, params })); });
  const evaluate = async (expression: string) => {
    const { result } = await send('Runtime.evaluate', { expression, awaitPromise: true, returnByValue: true });
    if (result.exceptionDetails) throw new Error(result.exceptionDetails.exception?.description ?? result.exceptionDetails.text);
    return result.result.value;
  };

  await send('Runtime.enable');
  const { port } = server.httpServer!.address() as { port: number };
  await send('Page.navigate', { url: `http://127.0.0.1:${port}/test/index.html` });
  const t0 = performance.now();
  const checks: Check[] = await Promise.race([
    evaluate(`(async () => { while (!window.run) await new Promise(r => setTimeout(r, 50)); return window.run(); })()`),
    new Promise<never>((_, no) => setTimeout(() => no(new Error(`no result after ${TIMEOUT / 1000} s\n${errors.join('\n')}`)), TIMEOUT).unref()),
  ]);
  const renderer = await evaluate(`(() => { const g = document.createElement('canvas').getContext('webgl2'); return g.getParameter(g.getExtension('WEBGL_debug_renderer_info')?.UNMASKED_RENDERER_WEBGL ?? g.RENDERER); })()`);
  for (const c of checks) console.log(`${c.pass ? '✔' : '✖'} ${c.name.padEnd(52)} ${c.got.padStart(12)}   ${c.want}`);
  for (const e of errors) console.log(`✖ page error: ${e}`);
  failed = checks.filter(c => !c.pass).length + errors.length;
  console.log(`\n${checks.length} checks, ${failed} failed, ${((performance.now() - t0) / 1000).toFixed(1)} s on ${renderer}`);
  socket.close();
} catch (e) {
  console.error(e instanceof Error ? e.message : e);
} finally {
  browser.removeAllListeners('exit');
  const gone = new Promise(ok => browser.once('exit', ok));
  browser.kill();
  await gone;
  await server.close();
  rmSync(profile, { recursive: true, force: true, maxRetries: 5, retryDelay: 200 });
}
process.exit(failed ? 1 : 0);
