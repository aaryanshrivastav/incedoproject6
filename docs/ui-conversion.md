# UI Conversion Record (Design Mockups → React + TypeScript)

Every in-scope screen mockup was converted into typed React components under `web/src/`. `knowledge_synthesis_engine` is an empty folder and was not used.

## 1. `knowledgehubris_developer_sign_in`

| Design Element | React Component / File | Status |
|---|---|---|
| Top header bar (`KnowledgeHubris`, `DEV` badge) | `web/src/pages/SignInPage.tsx` (`Badge`) | Converted |
| Top-right `Documentation` link | — | Omitted because no backend/docs route support |
| `LOCAL: 127.0.0.1:8080` status pill | `web/src/pages/SignInPage.tsx` (`Badge`) | Converted (uses `VITE_API_BASE_URL`) |
| Centered sign-in card & `KNOWLEDGEHUBRIS` lockup | `web/src/pages/SignInPage.tsx` (`Card`, `LogoMarkIcon`) | Converted |
| `Paste access token` textarea + character counter | `web/src/pages/SignInPage.tsx` (`Textarea`) | Converted |
| `Continue` submit button | `web/src/pages/SignInPage.tsx` (`Button`) | Converted |
| Footer links (`Security Policy`, `API Status`, `Contact Support`, `AUTHENTICATION KERNEL v2.4.0`) | — | Omitted because no backend support |
| Dev token generator (added for `APP_ENV=local|test`) | `web/src/pages/SignInPage.tsx` (`Input`, `Select`, `Button`) | Added per API contract (`/v1/dev/token`) |

## 2. `knowledgehubris_research_synthesis_console`

| Design Element | React Component / File | Status |
|---|---|---|
| Left navigation rail + Hub switcher | `web/src/features/shell/AppShell.tsx` (`Select`) | Converted |
| Unsupported nav items (`Entity Matrix`, `Citation Inspector`, `Query Ledger`, `Audit Logs`, `ENGINE STATE L7-SYNC`) | — | Omitted because no backend support |
| `+ New chat` button & Today/Yesterday/Earlier history list | `web/src/features/shell/AppShell.tsx` | Converted |
| User chip with initials & role badge | `web/src/features/shell/AppShell.tsx` (`Avatar`, `Badge`) | Converted |
| User message bubble | `web/src/pages/ChatPage.tsx` | Converted |
| Assistant response header & Markdown synthesis | `web/src/pages/ChatPage.tsx`, `web/src/features/chat/MarkdownAnswer.tsx` | Converted |
| Inline citation chips (`[1]`, `[2]`) | `web/src/components/ui/Chip.tsx`, `web/src/features/chat/citations.ts` | Converted |
| Thumbs up / down & Copy buttons | `web/src/features/chat/FeedbackActions.tsx` (`IconButton`) | Converted |
| `Share` button, latency/token telemetry, confidence `%` | — | Omitted because no backend support |
| Composer textarea, 2000-char counter, Send / Stop | `web/src/features/chat/ChatComposer.tsx` | Converted |
| Composer `Attach` / `Scope` popovers | — | Omitted because uploads live on Knowledge screen |
| Right `Source Evidence` inspector drawer (title, section, page, dark verbatim snippet) | `web/src/features/chat/SourcePanel.tsx` (`Drawer`) | Converted |
| `DETERMINISTIC CONSTRAINTS`, `Open in Complete Document Viewer`, `Download PDF Raw`, `sha256` hash | — | Omitted because no backend support |

## 3. `knowledgehubris_mobile_research_console_evidence_sheet`

| Design Element | React Component / File | Status |
|---|---|---|
| Mobile top bar (menu trigger, active hub, `Sources` trigger) | `web/src/features/shell/AppShell.tsx` | Converted |
| Mobile `Source Evidence` bottom sheet with drag handle & `Close` | `web/src/features/chat/SourcePanel.tsx` (`BottomSheet`) | Converted |
| Mobile bottom navigation (`Ask`, `Sources`, `Knowledge`) | `web/src/features/shell/AppShell.tsx` | Converted |
| Mobile `Entities` / `Briefs` tabs & `98.4% COSINE MATCH` | — | Omitted because no backend support |

## 4. `knowledgehubris_knowledge_repository_access_control`

| Design Element | React Component / File | Status |
|---|---|---|
| `Knowledge Repository` header & `Create Hub` (admin) | `web/src/pages/KnowledgePage.tsx`, `web/src/features/knowledge/CreateHubDialog.tsx` | Converted |
| Drag-and-drop upload zone + visibility & ACL tag chips | `web/src/features/knowledge/UploadDropzone.tsx` | Converted |
| `Ingestion Queue` status list (`Created`, `Updated`, `Unchanged`, `Failed`) | `web/src/features/knowledge/UploadDropzone.tsx` (`Badge`) | Converted |
| `Chunk: 512t`, `OCR: Auto`, `Embed: v3-large` config pills | — | Omitted because no backend support |
| Search/filter bar, `Sort: Last Modified`, `Export` button | — | Omitted because no backend support |
| Documents table (title, `source_name`, format, scope, `restricted`, `acl_tags` for editor+) | `web/src/features/knowledge/DocumentsTable.tsx` (`Table`) | Converted |
| Numbered pagination (`1 2 3 ... 16`) | `web/src/features/knowledge/DocumentsTable.tsx` (`Previous` / `Next`) | Converted to cursor paging per API |
| Right `Edit Document Access` drawer (`PATCH /v1/documents/{id}`) | `web/src/features/knowledge/EditAccessDrawer.tsx` (`Drawer`) | Converted |
| `Inherit Hub Defaults` toggle, `ROLE PERMISSIONS MATRIX`, `Index Manifest` | — | Omitted because no backend support |

## 5. `knowledgehubris_system_component_state_sheet`

| Design Element | React Component / File | Status |
|---|---|---|
| `01 Assistant Streaming Response` (provisional state + Stop) | `web/src/pages/ChatPage.tsx`, `web/src/pages/DevComponentsPage.tsx` | Converted |
| `02 Neutral Refusal` card | `web/src/features/chat/RefusalCard.tsx` | Converted |
| `03 Synthesis Timeout Banner` (with copyable `REQ_ID`) | `web/src/components/ui/Banner.tsx` | Converted |
| `04 Rate Limit Throttling Card` (429 countdown) | `web/src/features/chat/ChatComposer.tsx` | Converted |
| `05 Empty Research Session Canvas` | `web/src/features/chat/EmptyChatState.tsx` | Converted |
| `06 Empty Hub RBAC Variants (Editor vs Reader)` | `web/src/features/knowledge/EmptyHubState.tsx` | Converted |
| `07 Shimmer Loading States` | `web/src/components/ui/Skeleton.tsx` | Converted |
| `08 Restricted / Missing Index (403 / 404)` | `web/src/pages/NotFoundForbiddenPage.tsx` | Converted |
| `09 Offline Degraded Network Banner` | `web/src/features/shell/OfflineBanner.tsx` | Converted |
| `Upgrade Tier`, `Request Access Clearance`, `Bypass Incomplete Shards` | — | Omitted because no backend support |

## Sample Content Removed

At least 21 distinctive sample strings from the design HTML exports are blocked by `web/scripts/check-conversion.mjs` and verified absent from `web/src/` (outside `*.test.*`):

- `Elena Mercer`, `Elena Chen`, `SEC-10K-2024-COMPLEX`, `CHUNK-8429`, `HR Leave Policy.pdf`, `People Ops`, `Q3 Budget & Headcount Model.xlsx`, `Incident Runbook - PagerDuty Escalation.docx`, `SOC2 Security & Data Classification Policy.pdf`, `AUTHENTICATION KERNEL v2.4.0`, `128 verified docs`, `98.4% Match`, `94.1% Match`, `412ms`, `req_01HV8Z79XN2Q4B9C`, `DOC-FIN-4402`, `DOC-EXEC-2024-991`, `LATENT-4 DENSE`, `L7-EXACT`, `L7-SYNC`, `Q-4921`.
