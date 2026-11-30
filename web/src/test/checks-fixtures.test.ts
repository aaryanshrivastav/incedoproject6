import { execFileSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { describe, expect, it } from "vitest";

describe("Token, conversion, and ESLint security fixtures", () => {
  it("check:tokens fails on hard-coded hex colors", () => {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), "tok-fix-"));
    try {
      fs.writeFileSync(path.join(dir, "bad.tsx"), 'export const x = "#123456";\n');
      expect(() =>
        execFileSync("node", ["scripts/check-tokens.mjs", "--dir", dir], {
          cwd: process.cwd(),
          stdio: "pipe",
        }),
      ).toThrow();
    } finally {
      fs.rmSync(dir, { recursive: true, force: true });
    }
  });

  it("check:conversion fails on each prohibited pattern", () => {
    const cases: Array<[string, string]> = [
      ["bad-class.tsx", '<div class="foo" />'],
      ["bad-href.tsx", '<a href="#">x</a>'],
      ["bad-html.tsx", "<div dangerouslySetInnerHTML={{ __html: 'x' }} />"],
      ["bad-docs.ts", 'import x from "../../docs/DESIGN.md";'],
      ["bad-cdn.html", '<link rel="stylesheet" href="https://cdn.example.com/a.css" />'],
      ["bad-sample.ts", 'export const name = "Elena Mercer";'],
    ];

    for (const [fname, content] of cases) {
      const dir = fs.mkdtempSync(path.join(os.tmpdir(), "conv-fix-"));
      try {
        fs.writeFileSync(path.join(dir, fname), content);
        expect(() =>
          execFileSync("node", ["scripts/check-conversion.mjs", "--dir", dir], {
            cwd: process.cwd(),
            stdio: "pipe",
          }),
        ).toThrow();
      } finally {
        fs.rmSync(dir, { recursive: true, force: true });
      }
    }
  });

  it("ESLint forbids dangerouslySetInnerHTML", () => {
    const dir = fs.mkdtempSync(path.join(process.cwd(), ".tmp-eslint-"));
    try {
      const file = path.join(dir, "bad.tsx");
      fs.writeFileSync(
        file,
        "export function Bad() { return <div dangerouslySetInnerHTML={{ __html: 'x' }} />; }\n",
      );
      const eslintBin = path.resolve(process.cwd(), "node_modules", ".bin", "eslint");
      expect(() =>
        execFileSync(eslintBin, ["--no-ignore", file], {
          cwd: process.cwd(),
          stdio: "pipe",
          shell: true,
        }),
      ).toThrow();
    } finally {
      fs.rmSync(dir, { recursive: true, force: true });
    }
  }, 20_000);
});
