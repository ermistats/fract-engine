/** Lets the page list and open the audio files in songs/. Only the dev server does: a build has none. */
import { createReadStream, existsSync, readdirSync, statSync } from 'node:fs';
import { basename, join } from 'node:path';
import { defineConfig } from 'vite';

const DIR = join(import.meta.dirname, '../songs');
const AUDIO = /\.(mp3|m4a|aac|flac|ogg|opus|wav)$/i;

export default defineConfig({
  // the engine is outside this folder
  server: { fs: { allow: ['..'] } },
  worker: { format: 'es' },
  build: { target: 'es2022' },
  plugins: [{
    name: 'songs',
    apply: 'serve',
    configureServer(server) {
      server.middlewares.use('/songs/', (req, res, next) => {
        const name = basename(decodeURIComponent((req.url ?? '/').split('?')[0]));
        if (!name) {
          const list = existsSync(DIR) ? readdirSync(DIR).filter(f => AUDIO.test(f)).sort((a, b) => a.localeCompare(b)) : [];
          res.setHeader('content-type', 'application/json');
          res.end(JSON.stringify(list));
          return;
        }
        const file = join(DIR, name);
        if (!AUDIO.test(name) || !existsSync(file)) { next(); return; }
        // the player seeks with range requests
        const { size } = statSync(file), m = /^bytes=(\d+)-(\d*)$/.exec(req.headers.range ?? '');
        const start = m ? Number(m[1]) : 0, end = m?.[2] ? Math.min(size - 1, Number(m[2])) : size - 1;
        if (start > end) { res.writeHead(416, { 'content-range': `bytes */${size}` }).end(); return; }
        res.writeHead(m ? 206 : 200, {
          'accept-ranges': 'bytes', 'content-length': end - start + 1, ...(m && { 'content-range': `bytes ${start}-${end}/${size}` }),
        });
        createReadStream(file, { start, end }).on('error', () => res.destroy()).pipe(res);
      });
    },
  }],
});
