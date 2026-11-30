# KnowledgeHubris Web UI (`web/`)

React 18 + TypeScript + Vite + Tailwind CSS v3 frontend for the Enterprise GenAI Knowledge Assistant.

## Setup

```bash
cp .env.example .env
npm ci
```

Pin Node 20 (see root `.nvmrc`).

## Scripts

- `npm run dev` — Start Vite dev server on `http://localhost:5173` (proxies `/v1`, `/health`, `/openapi.json` to `VITE_API_BASE_URL`, default `http://localhost:8000`).
- `npm run build` — Typecheck (`tsc --noEmit`) and build production bundle into `dist/`.
- `npm run lint` — ESLint (`typescript-eslint`, `jsx-a11y`, `react-hooks`, forbids `dangerouslySetInnerHTML`).
- `npm run typecheck` — Strict TypeScript check.
- `npm run test` — Run Vitest unit & component tests.
- `npm run gen:api` — Regenerate `src/api/schema.d.ts` from `web/openapi.json`.
- `npm run check:tokens` — Fail on hard-coded hex/rgb colors or arbitrary Tailwind color classes in `src/`.
- `npm run check:conversion` — Fail on `class=`, `href="#"`, `dangerouslySetInnerHTML`, `docs/` imports, external CDN tags, or reference sample strings.
- `npm run e2e` — Run Playwright + axe-core E2E suite.
- `npm run e2e:shots` — Capture 1440px and 390px screenshots into `e2e/screenshots/`.

## Structure

- `src/api/` — Generated OpenAPI types (`schema.d.ts`), `ApiError`-aware fetch client (`client.ts`), and `ReadableStream` SSE parser (`sse.ts`).
- `src/components/icons/` — Inline SVG React components (no external icon CDN).
- `src/components/ui/` — 16 tokenized UI primitives (`Button`, `IconButton`, `Chip`, `Badge`, `Card`, `Input`, `Textarea`, `Select`, `Table`, `Dialog`, `Drawer`, `BottomSheet`, `Banner`, `Skeleton`, `Avatar`, `Tooltip`, `Tabs`).
- `src/features/` — `auth`, `shell`, `chat`, `knowledge`.
- `src/pages/` — `SignInPage`, `ChatPage`, `KnowledgePage`, `NotFoundForbiddenPage`, and dev-only `DevComponentsPage` (`/__components`).

## Design Token Mapping (`docs/DESIGN.md` → CSS & Tailwind)

| `docs/DESIGN.md` Concept | CSS Variable (`src/styles/tokens.css`) | Tailwind Utility | Value |
|---|---|---|---|
| Background Canvas | `--bg-canvas` | `bg-canvas` | `#FBFBF9` |
| Surface Level 1 | `--surface-1` | `bg-surface-1` | `#F5F5F0` |
| Surface Level 2 | `--surface-2` | `bg-surface-2` | `#EBEBE5` |
| Verbatim Dark Surface | `--surface-dark` | `bg-surface-dark` | `#18181B` |
| Structural Border | `--border-subtle` | `border-border-subtle` | `#DCDCD4` |
| Primary Text | `--text-primary` | `text-ink-primary` | `#18181B` |
| Secondary Text | `--text-secondary` | `text-ink-secondary` | `#52525B` |
| Primary Accent | `--accent-primary` | `bg-accent-primary` / `text-accent-primary` | `#4338CA` |
| Focus Ring | `--accent-focus` | `ring-accent-focus` | `#4F46E5` |
| Corner Radius (default) | `--radius-default` | `rounded` | `0.5rem` (8px) |
| Corner Radius (chips) | `--radius-sm` | `rounded-sm` | `0.25rem` (4px) |

## Deviations & Deferred Design Elements

Controls and telemetry in the design mockups without backend support (document deletion, search/filter, export, confidence/cosine percentages, latency/token telemetry, `Entity Matrix`, `Citation Inspector`, `Query Ledger`, `Audit Logs`, SSO/email-password) are omitted. See `docs/ui-conversion.md` and `docs/ui-parity.md`.
