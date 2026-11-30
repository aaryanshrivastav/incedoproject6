---
name: Knowledge Synthesis Engine
colors:
  surface: '#fbf8ff'
  surface-dim: '#dad9e4'
  surface-bright: '#fbf8ff'
  surface-container-lowest: '#ffffff'
  surface-container-low: '#f4f2fd'
  surface-container: '#efecf8'
  surface-container-high: '#e9e7f2'
  surface-container-highest: '#e3e1ec'
  on-surface: '#1a1b23'
  on-surface-variant: '#464554'
  inverse-surface: '#2f3038'
  inverse-on-surface: '#f1effa'
  outline: '#777586'
  outline-variant: '#c7c4d7'
  surface-tint: '#5148d7'
  primary: '#2a14b4'
  on-primary: '#ffffff'
  primary-container: '#4338ca'
  on-primary-container: '#c1beff'
  inverse-primary: '#c3c0ff'
  secondary: '#4b41e1'
  on-secondary: '#ffffff'
  secondary-container: '#645efb'
  on-secondary-container: '#fffbff'
  tertiary: '#692400'
  on-tertiary: '#ffffff'
  tertiary-container: '#8f3400'
  on-tertiary-container: '#ffb393'
  error: '#ba1a1a'
  on-error: '#ffffff'
  error-container: '#ffdad6'
  on-error-container: '#93000a'
  primary-fixed: '#e3dfff'
  primary-fixed-dim: '#c3c0ff'
  on-primary-fixed: '#100069'
  on-primary-fixed-variant: '#372abf'
  secondary-fixed: '#e2dfff'
  secondary-fixed-dim: '#c3c0ff'
  on-secondary-fixed: '#0f0069'
  on-secondary-fixed-variant: '#3323cc'
  tertiary-fixed: '#ffdbcd'
  tertiary-fixed-dim: '#ffb597'
  on-tertiary-fixed: '#360f00'
  on-tertiary-fixed-variant: '#7d2d00'
  background: '#fbf8ff'
  on-background: '#1a1b23'
  surface-variant: '#e3e1ec'
typography:
  headline-lg:
    fontFamily: Inter
    fontSize: 24px
    fontWeight: '600'
    lineHeight: 32px
    letterSpacing: -0.02em
  headline-md:
    fontFamily: Inter
    fontSize: 18px
    fontWeight: '600'
    lineHeight: 24px
    letterSpacing: -0.015em
  headline-sm:
    fontFamily: Inter
    fontSize: 15px
    fontWeight: '600'
    lineHeight: 20px
    letterSpacing: -0.01em
  body-lg:
    fontFamily: Inter
    fontSize: 15px
    fontWeight: '400'
    lineHeight: 24px
    letterSpacing: -0.005em
  body-md:
    fontFamily: Inter
    fontSize: 13px
    fontWeight: '400'
    lineHeight: 20px
    letterSpacing: 0em
  body-sm:
    fontFamily: Inter
    fontSize: 12px
    fontWeight: '400'
    lineHeight: 16px
    letterSpacing: 0em
  label-md:
    fontFamily: JetBrains Mono
    fontSize: 12px
    fontWeight: '500'
    lineHeight: 16px
    letterSpacing: -0.01em
  label-sm:
    fontFamily: JetBrains Mono
    fontSize: 11px
    fontWeight: '500'
    lineHeight: 14px
    letterSpacing: 0em
  code-snippet:
    fontFamily: JetBrains Mono
    fontSize: 12px
    fontWeight: '400'
    lineHeight: 18px
    letterSpacing: 0em
  headline-lg-mobile:
    fontFamily: Inter
    fontSize: 20px
    fontWeight: '600'
    lineHeight: 28px
    letterSpacing: -0.02em
rounded:
  sm: 0.25rem
  DEFAULT: 0.5rem
  md: 0.75rem
  lg: 1rem
  xl: 1.5rem
  full: 9999px
spacing:
  gutter: 1rem
  margin: 1rem
  space-xs: 0.25rem
  space-sm: 0.5rem
  space-md: 0.75rem
  space-lg: 1rem
  space-xl: 1.5rem
---

## Brand & Style

This design system delivers an exacting, distraction-free environment for enterprise-scale synthesis, analysis, and discovery. Drawing inspiration from precision engineering tools like Linear and research notebooks like NotebookLM, the UI embodies quiet confidence: calm, restrained, high-density, and hyper-structured.

The visual language rejects decorative flourishes, gradients, skeuomorphic volume, and illustrative filler. Instead, it relies on structural clarity, rigorous typography, micro-borders, and disciplined whitespace to communicate institutional trust. Information architecture is prioritized above all else; data density is high yet instantly scannable, offering power users an operational canvas where complex multi-document reasoning feels fluid and unburdened.

## Colors

The palette is anchored in warm, archival neutrals paired with a singular purposeful indigo accent. Neutral surfaces avoid cold sterile grays in favor of warm stone pigments, mitigating eye fatigue across sustained research sessions.

- **Background Canvas (`#FBFBF9`)**: Base workspace canvas, creating an inviting, paper-like foundation.
- **Surface Level 1 (`#F5F5F0`)**: Secondary structural panels, toolbars, sidebars, and nested inspector drawers.
- **Surface Level 2 (`#EBEBE5`)**: Muted card interiors, interactive table rows on hover, active state pills, and segmented switch containers.
- **Structural Dividing Lines (`#DCDCD4`)**: Crisp 1px solid boundaries partitioning panels, header rows, and source blocks.
- **Primary Text (`#18181B`)**: Deep zinc charcoal engineered for crisp optical reading across high-density passages (WCAG AAA compliant on primary canvas).
- **Secondary / Supporting Text (`#52525B`)**: Balanced mid-tone charcoal for labels, timestamps, metadata, and deactivated states.
- **Primary Accent (`#4338CA`) & Focus Accent (`#4F46E5`)**: Applied with strict discipline. Reserved exclusively for primary action triggers, keyboard accessibility focus rings, and interactive source citations/anchor chips.

## Typography

Typography establishes an uncompromising hierarchy using two type families: **Inter** for high-legibility UI text and long-form prose synthesis, and **JetBrains Mono** for all data-dense annotations, reference hashes, citation coordinates, numeric indicators, and extracted source snippets.

- **Proportional Scale**: Ranging from 11px to 24px on desktop. Titles remain compact to preserve vertical density.
- **Tabular Figures**: All instances of numeric data, counts, timestamps, and page numbers require `font-variant-numeric: tabular-nums` to maintain aligned column layouts.
- **Monospaced Utility**: Monospace is never decorative. It strictly denotes metadata: citation anchors (`[#REF-04]`), token counts, query timestamps, and verbatim source extraction blocks.

## Layout & Spacing

The layout is built around a rigid 4px base coordinate rhythm optimized for a 1440px desktop viewport, utilizing an asymmetric three-pane fluid work surface:

1. **Left Utility Column (260px Fixed)**: Document collections, project indices, query history.
2. **Center Synthesis Surface (Flexible Canvas, Max 840px)**: The reasoning dialogue, interactive synthesized answers, and contextual source interleaving.
3. **Right Inspector & Citation Panel (380px Fixed)**: Verbatim document viewing, raw extracted chunks, and entity manifests.

Grid gutters and canvas padding are held tightly at compact intervals (4px, 8px, 12px, 16px, 24px) to preserve visual economy. At smaller screens (<1024px), the right inspector collapses into an overlay drawer; below 768px, navigation collapses into a persistent bottom sheet, prioritizing the central reading column.

## Elevation & Depth

This design system deliberately eschews ambient drop shadows and diffusion layers. Depth is constructed exclusively through:

- **Border Hierarchy**: Panels and modules are segmented using 1px solid boundaries in `#DCDCD4`. 
- **Surface Nesting**: Modals and popovers sit atop background canvas layers using tonal shifts (`#FBFBF9` base over `#F5F5F0` paneling, highlighted elements in `#EBEBE5`) rather than blurred drop shadows.
- **Contextual Overlays**: When a floating menu or context dropdown is triggered, elevation is achieved via a hairline 1px border (`#DCDCD4`) combined with an ultra-faint keyline shadow: `0 1px 2px rgba(24, 24, 27, 0.05)`. Strong shadows are forbidden.

## Shapes

The interface balances sharp structural lines with a consistent 8px (`0.5rem`) corner radius for interactive elements, providing tactical affordance without feeling bubbly or informal.

- **Primary Cards & Containers**: Fixed at 8px (`rounded-default`).
- **Input Fields & Action Triggers**: Fixed at 8px (`rounded-default`).
- **Citation Chips & Tag Indicators**: 4px (`rounded-sm`) for compact tag ergonomics.
- **Structural Paneling**: Outer canvas frames and sidebars connect with flat 0px edges against the window frame.

## Components

### Buttons
- **Primary**: Solid `#4338CA` background, white label, 8px border radius, no shadow. Active state shifts to `#3730A3`.
- **Secondary / Ghost**: Background transparent, 1px solid `#DCDCD4` border, `#18181B` label. Hover states shift background to `#EBEBE5`.
- **Icon Utility**: 28x28px or 32x32px square footprint, 6px border radius, borderless until hover.

### Citation Chips
- Compact inline pills directly following referenced claims.
- Monospaced JetBrains Mono 11px label (e.g., `DOC-2 · p.44`).
- Border: 1px solid rgba(67, 56, 202, 0.25); background: rgba(67, 56, 202, 0.06); text: `#4338CA`.
- Focus / Active: `#4338CA` background, white text.

### Cards & Result Blocks
- 1px solid `#DCDCD4` border with `#F5F5F0` or `#FBFBF9` background.
- Zero drop shadows. Content structured via internal horizontal hairline rules.
- Header and body partitioned with strict 12px padding.

### Input Fields & Search Bars
- Background: `#FFFFFF` or `#FBFBF9`.
- Border: 1px solid `#DCDCD4`.
- Focus State: 1px solid `#4338CA` with an external 2px `#4F46E5` outline (offset 1px).
- Placeholder text in `#52525B`.

### Lists & Data Tables
- Row height: 32px (compact) to 40px (standard).
- Separators: 1px solid `#DCDCD4`.
- Hover state: Row background switches to `#F5F5F0`.
- Numeric values right-aligned using tabular figures in JetBrains Mono.

### Checkboxes & Radio Buttons
- 16x16px footprint with 4px border radius for checkboxes, full circle for radios.
- Border: 1px solid `#DCDCD4`.
- Checked state: `#4338CA` fill with a crisp white 1.5px checkmark icon.

### Verbatim Source Snippets
- Inset cards with `#EBEBE5` background, 1px solid `#DCDCD4` left border (accented with 2px `#4338CA` marker if highlighted).
- JetBrains Mono 12px text with exact line-height (18px) for document reproduction fidelity.