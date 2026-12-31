// Steps scene.html through the README's hero film and saves every frame as a PNG.
//
//   npm i three puppeteer-core          (in a scratch folder outside the repo)
//   node <repo>/docs/assets/hero/render.mjs               the full film, into ./frames
//   node <repo>/docs/assets/hero/render.mjs 0 4.2 9.8     only these seconds
//   uv run python docs/assets/hero/encode.py <scratch folder>/frames     then encode
//
// Needs Chrome, and Rockwell Extra Bold for the title: set CHROME or TITLE_FONT to override.
import { mkdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { createServer } from "node:http";
import { createRequire } from "node:module";
import { dirname, extname, join } from "node:path";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const modules = process.cwd();
const need = createRequire(join(modules, "package.json"));
const puppeteer = need("puppeteer-core");
const chrome = process.env.CHROME ?? "C:/Program Files/Google/Chrome/Application/chrome.exe";
const titleFont = process.env.TITLE_FONT ?? "C:/Windows/Fonts/ROCKEB.TTF";
const [WIDTH, HEIGHT, FPS] = [1120, 560, 20];
const frames = join(modules, "frames");

const types = { ".html": "text/html", ".js": "text/javascript", ".json": "application/json" };
const server = createServer((req, res) => {
  const path = decodeURIComponent(new URL(req.url, "http://x").pathname);
  const file = path === "/title.ttf" ? titleFont : path.startsWith("/node_modules/") ? join(modules, path) : join(here, path);
  try {
    const body = readFileSync(file);
    res.writeHead(200, { "content-type": types[extname(file)] ?? "application/octet-stream" }).end(body);
  } catch { res.writeHead(404).end(); }
});
await new Promise((ok) => server.listen(0, "127.0.0.1", ok));

const browser = await puppeteer.launch({
  executablePath: chrome, headless: true,
  args: ["--use-angle=d3d11", "--enable-gpu", "--ignore-gpu-blocklist", "--force_high_performance_gpu"],
  defaultViewport: { width: WIDTH, height: HEIGHT, deviceScaleFactor: 1.5 },
});
try {
  const page = await browser.newPage();
  page.on("pageerror", (e) => console.error("page error:", e.message));
  page.on("console", (m) => m.type() === "error" && console.error(m.text()));
  await page.goto(`http://127.0.0.1:${server.address().port}/scene.html?step`);
  await page.waitForFunction("window.ready", { timeout: 60000 });
  rmSync(frames, { recursive: true, force: true });
  mkdirSync(frames, { recursive: true });
  const only = process.argv.slice(2).map(Number);
  const duration = await page.evaluate("DURATION");
  const times = only.length ? only : Array.from({ length: duration * FPS }, (_, i) => i / FPS);
  for (const [i, t] of times.entries()) {
    await page.evaluate((s) => window.renderAt(s), t);
    writeFileSync(join(frames, `${String(i).padStart(4, "0")}.png`), await page.screenshot({ type: "png" }));
  }
} finally {
  await browser.close();
  server.close();
}
