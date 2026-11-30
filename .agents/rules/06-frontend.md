# Frontend Rules (`web/`)

1. **`docs/DESIGN.md` is reference only**: Never edit, import, link, or serve anything from `docs/DESIGN.md` at runtime.
2. **Design tokens only**: Colors, fonts, radii, and spacing must come from design tokens (`src/styles/tokens.css` and `tailwind.config.ts`). No hard-coded hex/rgb colors or arbitrary-value color classes in components (`npm run check:tokens` enforces this).
3. **Generated API types**: API types in `src/api/schema.d.ts` are generated from `web/openapi.json` via `npm run gen:api` (`openapi-typescript`) and never hand-written.
4. **No raw HTML / XSS sinks**: Never use `dangerouslySetInnerHTML`, `innerHTML`, or raw HTML markdown plugins. Markdown links are restricted to `http:` and `https:` with `rel="noopener noreferrer"` and `target="_blank"`.
5. **No invented data**: Never display data the API does not return (no invented confidence scores, percentages, page totals, or labels).
6. **No unsupported controls**: Controls without backend support (delete, share, rename, search, export, SSO, email/password) must not be rendered.
7. **Server-side authority**: The server is the sole authority for permissions and access control; the UI only mirrors `/v1/me` and token claims for presentation.
