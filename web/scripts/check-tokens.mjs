import fs from "node:fs";
import path from "node:path";

const args = process.argv.slice(2);
const dirFlagIdx = args.indexOf("--dir");
const targetDir = path.resolve(
  dirFlagIdx !== -1 && args[dirFlagIdx + 1] ? args[dirFlagIdx + 1] : "src",
);

const HEX_RE = /#[0-9a-fA-F]{3,8}\b/g;
const FUNC_COLOR_RE = /\b(?:rgb|rgba|hsl|hsla)\s*\(/g;
const ARBITRARY_COLOR_RE = /(?:bg|text|border|ring|fill|stroke)-\[[^\]]*(?:#|rgb|hsl)/g;

function walk(dir) {
  const results = [];
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      if (entry.name === "styles" || entry.name === "test" || entry.name === "node_modules") {
        continue;
      }
      results.push(...walk(full));
    } else if (/\.(ts|tsx)$/.test(entry.name) && !/\.test\.(ts|tsx)$/.test(entry.name)) {
      results.push(full);
    }
  }
  return results;
}

const violations = [];
for (const file of walk(targetDir)) {
  const content = fs.readFileSync(file, "utf8");
  const lines = content.split(/\r?\n/);
  lines.forEach((line, idx) => {
    for (const [label, re] of [
      ["hard-coded hex color", HEX_RE],
      ["hard-coded rgb/hsl color", FUNC_COLOR_RE],
      ["arbitrary Tailwind color class", ARBITRARY_COLOR_RE],
    ]) {
      re.lastIndex = 0;
      const m = re.exec(line);
      if (m) {
        violations.push(`${path.relative(process.cwd(), file)}:${idx + 1} (${label}: ${m[0]})`);
      }
    }
  });
}

if (violations.length > 0) {
  console.error("Token check failed:\n" + violations.join("\n"));
  process.exit(1);
}

console.log(`check:tokens passed (${walk(targetDir).length} files scanned).`);
