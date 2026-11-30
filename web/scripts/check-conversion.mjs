import fs from "node:fs";
import path from "node:path";

const args = process.argv.slice(2);
const dirFlagIdx = args.indexOf("--dir");
const targetDir = path.resolve(
  dirFlagIdx !== -1 && args[dirFlagIdx + 1] ? args[dirFlagIdx + 1] : "src",
);

const SAMPLE_STRINGS = [
  "Elena Mercer",
  "Elena Chen",
  "SEC-10K-2024-COMPLEX",
  "CHUNK-8429",
  "HR Leave Policy.pdf",
  "People Ops",
  "Q3 Budget & Headcount Model.xlsx",
  "Incident Runbook - PagerDuty Escalation.docx",
  "SOC2 Security & Data Classification Policy.pdf",
  "AUTHENTICATION KERNEL v2.4.0",
  "128 verified docs",
  "98.4% Match",
  "94.1% Match",
  "412ms",
  "req_01HV8Z79XN2Q4B9C",
  "DOC-FIN-4402",
  "DOC-EXEC-2024-991",
  "LATENT-4 DENSE",
  "L7-EXACT",
  "L7-SYNC",
  "Q-4921",
];

function walk(dir) {
  const results = [];
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      if (entry.name === "test" || entry.name === "node_modules") {
        continue;
      }
      results.push(...walk(full));
    } else if (/\.(ts|tsx|html)$/.test(entry.name) && !/\.test\.(ts|tsx)$/.test(entry.name)) {
      results.push(full);
    }
  }
  return results;
}

const violations = [];
const files = walk(targetDir);

for (const file of files) {
  const content = fs.readFileSync(file, "utf8");
  const rel = path.relative(process.cwd(), file);
  const isTsx = file.endsWith(".tsx");

  if (isTsx && /\bclass=/.test(content)) {
    violations.push(`${rel}: contains HTML 'class=' attribute in TSX`);
  }
  if (/href=["']#["']/.test(content)) {
    violations.push(`${rel}: contains placeholder href="#"`);
  }
  if (content.includes("dangerouslySetInnerHTML")) {
    violations.push(`${rel}: contains dangerouslySetInnerHTML`);
  }
  if (/(?:from\s+["'][^"']*docs\/|["'](?:\.\.\/)*docs\/)/.test(content)) {
    violations.push(`${rel}: references docs/`);
  }
  if (/<(?:link|script)[^>]+https?:\/\//i.test(content)) {
    violations.push(`${rel}: contains external CDN <link> or <script>`);
  }
  for (const sample of SAMPLE_STRINGS) {
    if (content.includes(sample)) {
      violations.push(`${rel}: contains sample string "${sample}"`);
    }
  }
}

if (violations.length > 0) {
  console.error("Conversion check failed:\n" + violations.join("\n"));
  process.exit(1);
}

console.log(`check:conversion passed (${files.length} files scanned).`);
