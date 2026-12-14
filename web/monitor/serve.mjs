import { createServer } from 'node:http';
import { readFile } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';
import { fixtureReply } from './fixtures.mjs';

const root = new URL('./', import.meta.url);
const assets = new Map([
  ['index.html', 'text/html; charset=utf-8'], ['mark.svg', 'image/svg+xml'],
  ['monitor.css', 'text/css; charset=utf-8'],
  ...['monitor', 'data', 'view', 'charts', 'tree', 'explorer', 'fixtures'].map((name) => [name + '.mjs', 'text/javascript; charset=utf-8']),
]);

export function createLocalServer({ api } = {}) {
  return createServer(async (request, response) => {
    const send = (status, type, body) => {
      response.writeHead(status, {
        'Content-Type': type, 'Cache-Control': 'no-store', 'X-Content-Type-Options': 'nosniff',
      });
      response.end(request.method === 'HEAD' ? undefined : body);
    };
    try {
      const url = new URL(request.url, 'http://127.0.0.1');
      if (url.pathname.startsWith('/api/v1/')) {
        const result = request.method === 'GET' && api ? await api(url, request) : { status: 404, body: {} };
        send(result.status, 'application/json; charset=utf-8', JSON.stringify(result.body));
        return;
      }
      if (!['GET', 'HEAD'].includes(request.method)) {
        send(405, 'text/plain; charset=utf-8', 'Method not allowed');
        return;
      }
      const clean = url.pathname.replace(/^\/(?:web\/monitor\/)?/, '');
      const file = clean || 'index.html';
      if (!assets.has(file)) {
        send(404, 'text/plain; charset=utf-8', 'Not found');
        return;
      }
      send(200, assets.get(file), await readFile(new URL(file, root)));
    } catch {
      send(500, 'text/plain; charset=utf-8', 'Local test server error');
    }
  });
}

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  const port = Number(process.argv[2] ?? 8765);
  const fixture = process.argv[3] === '--fixture-api';
  const api = fixture ? (url) => fixtureReply(url.href) : undefined;
  createLocalServer({ api }).listen(port, '127.0.0.1', () => {
    console.log(`http://127.0.0.1:${port}/ (${fixture ? '模拟 API' : '静态页面'})`);
  });
}
