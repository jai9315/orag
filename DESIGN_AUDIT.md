# ORAG design audit and verification

Scope: the Gradio workspace and its source, chat, evidence, debug, system and
management controls in `ui.py`; generated evidence in `highlight.py`; FastAPI
routes in `api.py`; repository documentation and deployment configuration.
There is no separate marketing site, Tailwind configuration, pricing flow, or
custom modal implementation in this repository. Gradio also supplies its own
components and default assets, which have not been exhaustively visually audited.

## Pattern-by-pattern findings

| # | Pattern | Finding before changes; implementation after |
|---|---|---|
| 1 | Harsh gradients | Present in `ui.py` background and `highlight.py` match bar. Replaced by solid surfaces and a solid bar. |
| 2 | Generic icon-library styling | No Lucide dependency found. The multicolour decorative brand SVG was removed from `ui.py`; Gradio still supplies its own control icons. |
| 3 | Pure white backgrounds | Prior translucent panes depended on layered surfaces; replaced custom surfaces with warm off-white. Gradio-generated components need visual verification. |
| 4 | Excessive multicolour | Purple, pink and orange brand/background/bar replaced by muted green, neutral and earth tones in UI and evidence. |
| 5 | Three feature cards | No marketing feature-card row found; retained the functional three-pane workspace. |
| 6 | Emojis | LLM error strings used warning emoji; removed in `llm.py`. No deliberate emoji remains in application-authored UI copy. |
| 7 | Glassmorphism | `ui.py` frosted panes and backdrop effects removed; solid bordered workspace panes used. |
| 8 | Em dashes | Replaced user-facing status/upload text. The specifically requested browser title `ORAG — Document Intelligence` retains its required em dash. Source documents may contain arbitrary characters. |
| 9 | Inter/Geist/Space Grotesk | No such font imports found; system-ui retained. |
| 10 | Left colour stripes | `highlight.py` evidence-card left border removed. |
| 11 | Fake testimonials | None found; none added. |
| 12 | Bento grids | No bento marketing grid found; workspace columns are functional. |
| 13 | Decorative terminal windows | None found; debug remains an actual retrieval diagnostic. |
| 14 | “Not X, it's Y” copy | None found. |
| 15 | Checkmark bullets | None found. |
| 16 | Three-tier pricing | No pricing page found. |
| 17 | Generic sections without a demo | No marketing section found. Actual upload, filtering, chat, evidence and debug retained as the product demonstration. |
| 18 | Excessive rounding | Custom capsule and 12px cards replaced with 4px surfaces and controls. |
| 19 | Purple and black | Custom purple/dark glass palette replaced by warm neutral and dark green. |
| 20 | Missing skeleton loaders | Added an accessible status with static skeleton bars during the query generator's pending state. Upload/debug still rely on Gradio's default progress feedback. |
| 21 | Radial gradients or orbs | `ui.py` animated radial/glow background removed with old CSS. |
| 22 | Dot grids | None found. |
| 23 | Sparkles | None found. |
| 24 | Decorative animated arrows | None found; background animation removed. |
| 25 | Missing terms | Added `/terms` and in-UI terms notice. These are explicitly draft notices, not operator-approved legal terms. |
| 26 | Missing privacy policy | Added `/privacy` and in-UI technical privacy notice; operator must supply a complete approved policy and contact details. |
| 27 | Unnecessary hover animations | Removed custom animated/hover-heavy CSS. Gradio defaults remain. |
| 28 | Neon | Custom bright colour accents replaced by muted colours. |
| 29 | Generic pastel palette | Used restrained neutral/forest-green surfaces rather than the former multicolour glass treatment. |

## Before and after

The old Prism Reed Glass UI used a layered animated dark gradient, translucent
rounded panes, purple/pink/orange branding, and striped evidence cards. The
new workspace keeps the same source/chat/inspector workflow and evidence but
uses solid warm surfaces, system type, compact corners and a subdued green
accent. The source count, filter and delete selector now refresh on load; the
invalid Row scale was removed. The system panel describes the active mode.
Cloud deployments also have standalone legal-notice routes. No fabricated
reviews, statistics, product capabilities or approved legal claims were added.

## Verification and limitations

- `python -m py_compile` passed for the requested nine files.
- A clean cloud dependency environment imported the mounted application without
  torch, chromadb, whisper or sentence-transformers imported.
- Four offline `unittest` cases exercise all requested API endpoints, DOCX
  ingestion, cloud vector overwrite/filter, mocked provider request structure,
  page-load refresh and the query generator's skeleton state. Providers are
  mocked; real credentials, quotas and provider integration were not tested.
- The live process returned HTTP 200 for `/`, `/health`, `/documents`, `/terms`
  and `/privacy`. Idle observed RSS was approximately 186 MiB on Python 3.11;
  peak memory, Python 3.12 Docker and Render were not tested. Large corpora and
  OCR/audio workloads can exceed 512 MB.
- Ruff's F (Python error) rules pass. A broader Ruff run reports pre-existing
  and project-wide style/security-rule warnings; no configured type checker or
  test suite was present. No browser was available for desktop/mobile visual,
  keyboard, screen-reader, or actual Gradio loading-state verification. CSS
  includes a mobile stacking breakpoint, but responsive rendering and any
  remaining Gradio defaults are unverified. Legal notices require operator and
  legal review; they do not constitute complete production policies.
- Optional `ORAG_AUTH` protects only Gradio, not the public API. Cloud storage
  is ephemeral on Render Free. See README for privacy and deployment limits.

## Subsequent production theme update

The later production fix deliberately restores the requested dark Prism Reed
Glass look, superseding the solid-surface decisions above: radial aurora,
fluted ridges, grain, frosted panels and dark colour tokens are present again.
This restores gradients and glassmorphism by explicit request; the earlier
pattern-elimination findings do not describe the current theme.
