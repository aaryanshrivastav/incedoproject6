import type { Config } from "tailwindcss";

const config: Config = {
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        canvas: "var(--bg-canvas)",
        surface: {
          1: "var(--surface-1)",
          2: "var(--surface-2)",
          dark: "var(--surface-dark)",
          "dark-elevated": "var(--surface-dark-elevated)",
        },
        border: {
          subtle: "var(--border-subtle)",
          strong: "var(--border-strong)",
          dark: "var(--border-dark)",
        },
        ink: {
          primary: "var(--text-primary)",
          secondary: "var(--text-secondary)",
          muted: "var(--text-muted)",
          inverse: "var(--text-inverse)",
        },
        accent: {
          primary: "var(--accent-primary)",
          hover: "var(--accent-hover)",
          focus: "var(--accent-focus)",
          soft: "var(--accent-soft)",
          "soft-border": "var(--accent-soft-border)",
          foreground: "var(--accent-foreground)",
        },
        status: {
          error: "var(--status-error)",
          "error-bg": "var(--status-error-bg)",
          "error-border": "var(--status-error-border)",
          warning: "var(--status-warning)",
          "warning-bg": "var(--status-warning-bg)",
          "warning-border": "var(--status-warning-border)",
          success: "var(--status-success)",
          "success-bg": "var(--status-success-bg)",
          "success-border": "var(--status-success-border)",
          info: "var(--status-info)",
          "info-bg": "var(--status-info-bg)",
          "info-border": "var(--status-info-border)",
        },
      },
      fontFamily: {
        sans: ["Inter", "system-ui", "-apple-system", "sans-serif"],
        mono: ["JetBrains Mono", "ui-monospace", "SFMono-Regular", "monospace"],
      },
      borderRadius: {
        sm: "var(--radius-sm)",
        DEFAULT: "var(--radius-default)",
        md: "var(--radius-md)",
        lg: "var(--radius-lg)",
        full: "var(--radius-full)",
      },
      boxShadow: {
        keyline: "var(--shadow-keyline)",
      },
      spacing: {
        "sidebar-nav": "var(--width-sidebar-nav)",
        "sidebar-conv": "var(--width-sidebar-conv)",
        inspector: "var(--width-inspector)",
      },
    },
  },
  plugins: [],
};

export default config;
