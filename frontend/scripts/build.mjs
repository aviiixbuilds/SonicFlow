/**
 * SONICFLOW — Zero-Dependency Frontend Static Builder (`npm run build`).
 * Packages index.html, src/styles.css, src/App.js, and src/api/client.js into `frontend/dist/`
 * for deployment to the Private S3 Origin served via Amazon CloudFront OAC (PRD §12.7).
 */

import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const rootDir = path.resolve(__dirname, "..");
const distDir = path.join(rootDir, "dist");

function copyRecursive(src, dest) {
  const stat = fs.statSync(src);
  if (stat.isDirectory()) {
    fs.mkdirSync(dest, { recursive: true });
    for (const entry of fs.readdirSync(src)) {
      copyRecursive(path.join(src, entry), path.join(dest, entry));
    }
  } else {
    fs.mkdirSync(path.dirname(dest), { recursive: true });
    fs.copyFileSync(src, dest);
  }
}

fs.rmSync(distDir, { recursive: true, force: true });
fs.mkdirSync(distDir, { recursive: true });

copyRecursive(path.join(rootDir, "index.html"), path.join(distDir, "index.html"));
copyRecursive(path.join(rootDir, "src"), path.join(distDir, "src"));

console.log(`Built SONICFLOW operator dashboard to ${distDir}`);
