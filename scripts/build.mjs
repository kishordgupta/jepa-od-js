// Joins the modules in src into scripts, without a bundler: imports and the word `export` are dropped, which works
// because no two modules use the same top-level name (this is checked).
//
//   dist/worker-code.js  the worker as a string, for src/workers.js
//   dist/jepa-od.js      everything as one script that defines the global `JepaOd`
//   site/index.html      the demo page with that script, its font and its real sample inside (not part of the package)
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';

const root = new URL('../', import.meta.url), read = file => readFileSync(new URL(file, root), 'utf8').replaceAll('\r\n', '\n');
const { name, version, license, homepage } = JSON.parse(read('package.json'));
const banner = `/*! ${name} ${version} | ${license} | ${homepage} */\n`;
const REFERENCE = /^(?:import|export) (\{[^}]*\} from )?'(.+?)';\n/gm;

function join(...entries) {
  const seen = new Set(), names = new Map(), parts = [];
  const visit = url => {
    if (seen.has(url.href)) return;
    seen.add(url.href);
    const code = read(url);
    for (const [, , from] of code.matchAll(REFERENCE)) visit(new URL(from, url));
    for (const [, id] of code.matchAll(/^(?:export )?(?:async )?(?:const|let|function\*?|class) (\w+)/gm)) {
      if (names.has(id)) throw new Error(`${id} is a top-level name of ${names.get(id)} and of ${url}`);
      names.set(id, url.href);
    }
    // without imports, comments that fill whole lines, and indentation
    const body = code.replace(REFERENCE, '').replace(/^export (?=async|const|function|class)/gm, '').replace(/^ *\/\*\*(?:(?!\*\/)[^])*\*\/\n/gm, '').replace(/^ *\/\/.*\n/gm, '').replace(/^\s+/gm, '');
    if (/^(?:import|export)\b/m.test(body)) throw new Error('cannot join ' + url);
    parts.push(body);
  };
  for (const entry of entries) visit(new URL(entry, root));
  return parts.join('');
}
const write = (file, text) => { writeFileSync(new URL(file, root), text); console.log(file, (text.length / 1024).toFixed(0) + ' KB'); };

mkdirSync(new URL('dist/', root), { recursive: true });
const worker = `${banner}(() => {\n'use strict';\n${join('src/worker.js')}})();\n`;
write('dist/worker-code.js', `// Made by scripts/build.mjs from src/worker.js\nexport const WORKER_CODE = ${JSON.stringify(worker)};\n`);

const exported = [...read('src/index.js').matchAll(/^export \{ (.+?) \}/gm)].flatMap(m => m[1].split(', '));
const script = `${banner}var JepaOd = (() => {\n'use strict';\n${join('src/index.js', 'src/workers.js')}return { ${[...exported, 'fitInWorkers', 'scoreInWorkers'].join(', ')} };\n})();\n`;
write('dist/jepa-od.js', script);

if (existsSync(new URL('demo/page.html', root))) {
  if (script.includes('</script')) throw new Error('the script would end its own tag');
  const font = readFileSync(new URL('demo/fonts/poppins-600-latin.woff2', root)).toString('base64');
  mkdirSync(new URL('site/', root), { recursive: true });
  write('site/index.html', read('demo/page.html').replace('/*POPPINS*/', font).replace('/*NAB-LICENSE*/', () => `/*\n${read('demo/data/NAB-LICENSE.txt').trim()}\n*/`).replace('/*TAXI*/', () => read('demo/data/nyc-taxi.txt').trim()).replace('/*JEPA-OD*/', () => script));
}
