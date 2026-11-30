import { test } from "@playwright/test";
import fs from "node:fs";
import path from "node:path";

const SHOTS_DIR = path.resolve(process.cwd(), "e2e/screenshots");

function loadTokens(): {
  hub_id: string;
  reader_token: string;
  admin_token: string;
} {
  const raw = process.env.E2E_TOKENS_JSON;
  if (raw) {
    return JSON.parse(raw) as { hub_id: string; reader_token: string; admin_token: string };
  }
  const file = path.resolve(process.cwd(), "e2e/.tokens.json");
  return JSON.parse(fs.readFileSync(file, "utf8")) as {
    hub_id: string;
    reader_token: string;
    admin_token: string;
  };
}

test("capture desktop (1440px) and mobile (390px) screenshots", async ({ page }) => {
  fs.mkdirSync(SHOTS_DIR, { recursive: true });
  const tokens = loadTokens();

  // Sign-in 1440px & 390px
  await page.setViewportSize({ width: 1440, height: 900 });
  await page.goto("/signin");
  await page.screenshot({ path: path.join(SHOTS_DIR, "signin-1440.png"), fullPage: true });

  await page.setViewportSize({ width: 390, height: 844 });
  await page.screenshot({ path: path.join(SHOTS_DIR, "signin-390.png"), fullPage: true });

  // Authenticate as admin
  await page.setViewportSize({ width: 1440, height: 900 });
  await page.getByLabel("Paste access token").fill(tokens.admin_token);
  await page.getByRole("button", { name: "Continue" }).click();
  await page.waitForURL(/\/chat/);

  // Chat empty
  await page.screenshot({ path: path.join(SHOTS_DIR, "chat-empty-1440.png"), fullPage: true });

  // Chat answered + Source panel
  await page.getByLabel("Ask a question").fill("How many weeks of parental leave?");
  await page.getByRole("button", { name: "Send question" }).click();
  const chip = page.getByRole("button", { name: /\[1\]/ }).first();
  await chip.waitFor({ state: "visible", timeout: 20_000 });
  await chip.click();
  await page.screenshot({ path: path.join(SHOTS_DIR, "chat-1440.png"), fullPage: true });

  // Mobile chat + evidence bottom sheet
  await page.setViewportSize({ width: 390, height: 844 });
  await page.screenshot({ path: path.join(SHOTS_DIR, "chat-mobile-390.png"), fullPage: true });

  // Knowledge desktop & mobile
  await page.setViewportSize({ width: 1440, height: 900 });
  await page.goto("/knowledge");
  await page.waitForSelector("table");
  await page.screenshot({ path: path.join(SHOTS_DIR, "knowledge-1440.png"), fullPage: true });

  await page.setViewportSize({ width: 390, height: 844 });
  await page.screenshot({ path: path.join(SHOTS_DIR, "knowledge-390.png"), fullPage: true });
});
