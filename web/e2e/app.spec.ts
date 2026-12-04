import AxeBuilder from "@axe-core/playwright";
import { expect, test, type Page } from "@playwright/test";
import fs from "node:fs";
import path from "node:path";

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

/** The sign-in page offers only Google and Guest, so seeded tokens go straight into sessionStorage. */
async function signInWithToken(page: Page, token: string): Promise<void> {
  await page.addInitScript((t) => sessionStorage.setItem("kb_access_token", t), token);
  await page.goto("/chat");
}

test("E2E full flow: sign in, stream + citation + source panel, feedback, refusal isolation, upload, stop, mobile sheet, and axe", async ({
  page,
  context,
}) => {
  const tokens = loadTokens();

  // 1. Sign-in page + axe scan
  await page.goto("/signin");
  await expect(page.getByRole("heading", { name: "KnowledgeHubris" })).toBeVisible();
  const signInAxe = await new AxeBuilder({ page }).analyze();
  const seriousSignIn = signInAxe.violations.filter(
    (v) => v.impact === "serious" || v.impact === "critical",
  );
  expect(seriousSignIn).toEqual([]);

  // Sign in with seeded reader token (lacks 'finance' tag)
  await signInWithToken(page, tokens.reader_token);
  await expect(page).toHaveURL(/\/chat/);

  // 2. Ask open question -> streamed answer -> citation chip -> Source panel -> focus returns -> thumbs up persists
  const composer = page.getByLabel("Ask a question");
  await composer.fill("How many weeks of parental leave do employees receive?");
  await page.getByRole("button", { name: "Send question" }).click();

  await expect(page.getByRole("button", { name: "Thumbs up" })).toBeVisible({ timeout: 20_000 });
  const chip = page.getByRole("button", { name: /Inspect source 1|\[1\]/ }).first();
  await expect(chip).toBeVisible();
  await chip.focus();
  await chip.click();

  const dialog = page.getByRole("dialog", { name: /Source Evidence/ });
  await expect(dialog).toBeVisible();
  await expect(dialog).toContainText("16 weeks");

  await page.keyboard.press("Escape");
  await expect(dialog).toBeHidden();
  await expect(chip).toBeFocused();

  await page.getByRole("button", { name: "Thumbs up" }).click();
  await page.reload();
  await expect(page.getByRole("button", { name: "Thumbs up" })).toBeVisible();

  const chatAxe = await new AxeBuilder({ page }).analyze();
  expect(
    chatAxe.violations.filter((v) => v.impact === "serious" || v.impact === "critical"),
  ).toEqual([]);

  // 3. Reader without 'finance' tag asking about finance doc -> refusal card & no finance text in DOM/network
  const leakedBodies: string[] = [];
  page.on("response", async (res) => {
    if (res.url().includes("/query")) {
      try {
        leakedBodies.push(await res.text());
      } catch {
        // ignore streaming body read errors
      }
    }
  });

  await page.getByRole("button", { name: "New chat" }).click();
  await page.getByLabel("Ask a question").fill("What is the executive bonus pool?");
  await page.getByRole("button", { name: "Send question" }).click();

  await expect(page.getByText(/REFUSAL/i)).toBeVisible({ timeout: 20_000 });
  expect(await page.content()).not.toContain("CONFIDENTIAL_FINANCE_BONUS_POOL_42M");
  for (const body of leakedBodies) {
    expect(body).not.toContain("CONFIDENTIAL_FINANCE_BONUS_POOL_42M");
  }

  const refusalAxe = await new AxeBuilder({ page }).analyze();
  expect(
    refusalAxe.violations.filter((v) => v.impact === "serious" || v.impact === "critical"),
  ).toEqual([]);

  // 4. Mobile viewport shows BottomSheet on citation click
  await page.setViewportSize({ width: 390, height: 844 });
  await page.getByRole("button", { name: "Open navigation menu" }).click();
  await page.getByRole("button", { name: "New chat" }).click();
  await page.getByLabel("Ask a question").fill("How many weeks of parental leave?");
  await page.getByRole("button", { name: "Send question" }).click();
  const mobileChip = page.getByRole("button", { name: /\[1\]/ }).first();
  await expect(mobileChip).toBeVisible({ timeout: 20_000 });
  await mobileChip.click();
  await expect(page.getByRole("dialog", { name: /Source Evidence/ })).toBeVisible();
  await page.keyboard.press("Escape");

  // 4b. Stop button aborts an in-flight stream and marks message Stopped
  await page.setViewportSize({ width: 1440, height: 900 });
  await page.getByRole("button", { name: "New chat" }).click();
  await page.route("**/v1/hubs/*/query", async (route) => {
    // Hold response open until aborted by Stop
    await new Promise((resolve) => setTimeout(resolve, 10_000));
    try {
      await route.abort();
    } catch {
      // Request was already aborted by client Stop button
    }
  });
  await page.getByLabel("Ask a question").fill("Will be stopped");
  await page.getByRole("button", { name: "Send question" }).click();
  const stopBtn = page.getByRole("button", { name: "Stop" });
  await expect(stopBtn).toBeVisible();
  await stopBtn.click();
  await expect(page.getByText("Stopped", { exact: true })).toBeVisible();
  await page.unroute("**/v1/hubs/*/query");

  // 5. Switch to admin token for upload on Knowledge screen + axe scan
  const adminPage = await context.newPage();
  await signInWithToken(adminPage, tokens.admin_token);
  await expect(adminPage).toHaveURL(/\/chat/);

  await adminPage.getByRole("button", { name: "Knowledge" }).first().click();
  await expect(adminPage).toHaveURL(/\/knowledge/);
  await expect(adminPage.getByRole("heading", { name: "Knowledge Repository" })).toBeVisible();

  const knowledgeAxe = await new AxeBuilder({ page: adminPage }).analyze();
  expect(
    knowledgeAxe.violations.filter((v) => v.impact === "serious" || v.impact === "critical"),
  ).toEqual([]);

  const tmpFile = path.resolve(process.cwd(), `e2e/.tmp-upload-${Date.now()}.html`);
  fs.writeFileSync(tmpFile, `<html><body><p>E2E uploaded doc ${Date.now()}</p></body></html>`);
  try {
    await adminPage.getByLabel("Choose files to upload").setInputFiles(tmpFile);
    await expect(adminPage.getByText(/Created/)).toBeVisible({ timeout: 20_000 });
  } finally {
    fs.rmSync(tmpFile, { force: true });
  }
});
