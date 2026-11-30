# UI Visual Parity Report

> **Note:** This is a **manual visual comparison** between the design reference screenshots and the captured Playwright screenshots in `web/e2e/screenshots/`, **not** an automated pixel-by-pixel diff.

## 1. Sign-In (`signin-1440.png`, `signin-390.png` vs `knowledgehubris_developer_sign_in`)

- **Matched elements**:
  - Top bar with `KnowledgeHubris` logo lockup and `DEV` badge.
  - Centered status pill (`API: SAME-ORIGIN PROXY` / `VITE_API_BASE_URL`) with green indicator dot.
  - Centered card (`max-w-md`) with `KNOWLEDGEHUBRIS` header, "Development sign-in" subtitle, `Paste access token` + `JWT · BEARER` label row, monospaced textarea, character count + lock caption, and full-width indigo `Continue` button.
- **Deviations**:
  - Added "Local dev token generator" section below the divider when `GET /openapi.json` exposes `/v1/dev/token` (`APP_ENV=local|test`).
  - Replaced hardcoded `LOCAL: 127.0.0.1:8080` with dynamic `API_BASE_URL` / proxy label.
- **Not implemented (no backend support)**:
  - Top-right `Documentation` link; footer links (`Security Policy`, `API Status`, `Contact Support`, `AUTHENTICATION KERNEL v2.4.0`).

## 2. Chat Console (`chat-1440.png`, `chat-empty-1440.png` vs `knowledgehubris_research_synthesis_console`)

- **Matched elements**:
  - Three-pane 1440px desktop layout: left `#F5F5F0` sidebar (hub switcher, Chat/Knowledge nav, `+ New chat`, `TODAY`/`YESTERDAY`/`EARLIER` grouped conversations, bottom user avatar + role badge + sign out), center `#FBFBF9` synthesis stream + composer with 2000-char counter, and right `Source Evidence` drawer (`380px` wide) with document metadata card and dark `#18181B` verbatim snippet block.
  - User message bubble, `Synthesis Engine` header with prompt version badge, inline citation chips, and thumbs-up/down + copy controls.
- **Deviations**:
  - Consolidated the mockup's 2-column left rail (`Workspaces` + `Conversations`) into a single unified left sidebar omitting unsupported nav items.
  - Composer omits paperclip attachment and scope popover (uploads live on Knowledge screen).
- **Not implemented (no backend support)**:
  - `Entity Matrix`, `Citation Inspector`, `Query Ledger`, `Audit Logs`, `ACTIVE CORPUS` dropdown, `INDEX QUERY (CMD+K)`, `ENGINE STATE L7-SYNC`, confidence `%` (`98.4% Match`), latency/token counters, `Share`, `DETERMINISTIC CONSTRAINTS`, `Open in Complete Document Viewer`, `Download PDF Raw`, `sha256` hash.

## 3. Mobile Chat & Evidence Sheet (`chat-mobile-390.png` vs `knowledgehubris_mobile_research_console_evidence_sheet`)

- **Matched elements**:
  - Single-column 390px mobile layout with top header (menu trigger, active hub name, `Sources (N)` button), `Source Evidence` bottom sheet with drag handle, close button, metadata card, and dark verbatim snippet, plus mobile bottom navigation (`Ask`, `Sources`, `Knowledge`).
- **Deviations**:
  - Bottom navigation has 3 supported tabs (`Ask`, `Sources`, `Knowledge`) instead of `Entities`/`Briefs`.
- **Not implemented (no backend support)**:
  - `98.4% COSINE MATCH` pill, `DETERMINISTIC CONSTRAINTS` grid, `Full Viewer` link.

## 4. Knowledge Repository (`knowledge-1440.png`, `knowledge-390.png` vs `knowledgehubris_knowledge_repository_access_control`)

- **Matched elements**:
  - `Knowledge Repository` header with admin-gated `+ Create Hub` button.
  - Two-column top grid: drag-and-drop upload card (with `This hub` / `All hubs` visibility and ACL tag chips) alongside `INGESTION QUEUE` card.
  - Full-width `Table` with document title, `source_name`, version, chunk count, format badge, visibility scope, `Open` / `Restricted` badge, `Edit access` action, and right `Edit Document Access` drawer (`PATCH /v1/documents/{id}`).
- **Deviations**:
  - Numbered pagination (`1 2 3 ... 16`) replaced with cursor-based `Previous` / `Next` matching `GET /v1/hubs/{hub_id}/documents`.
  - `acl_tags` shown for `editor+` only and omitted for `reader` per API contract.
- **Not implemented (no backend support)**:
  - Search/filter bar, `Sort: Last Modified`, `Export`, `Chunk/OCR/Embed` config pills, `Inherit Hub Defaults` toggle, `ROLE PERMISSIONS MATRIX`, `Index Manifest`, document deletion.

## 5. System & Component States (`/__components` dev route vs `knowledgehubris_system_component_state_sheet`)

- **Matched elements**:
  - Streaming provisional state + Stop, neutral `RefusalCard`, error `Banner` with copyable `REQ_ID`, 429 rate-limit countdown, empty chat canvas, empty hub editor/reader variants, `Skeleton` loaders, `403`/`404` page, and offline banner.
- **Not implemented (no backend support)**:
  - Streaming token/s & TTFT telemetry, `Bypass Incomplete Shards`, `Upgrade Tier`, `Request Access Clearance`, `Contact Hub Admin`.
