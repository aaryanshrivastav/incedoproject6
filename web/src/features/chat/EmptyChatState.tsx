import { SparklesIcon } from "../../components/icons";
import { Badge } from "../../components/ui/Badge";

export interface EmptyChatStateProps {
  hubName: string | null;
  onSelectPrompt: (prompt: string) => void;
}

const STARTER_PROMPTS = [
  "Summarize the key policies in this hub.",
  "What eligibility rules or limits are documented?",
  "List any compliance or escalation procedures.",
];

export function EmptyChatState({ hubName, onSelectPrompt }: EmptyChatStateProps) {
  return (
    <div className="mx-auto flex max-w-2xl flex-col items-center justify-center px-4 py-12 text-center">
      <Badge tone="accent" className="mb-3">
        <SparklesIcon className="h-3 w-3" />
        <span>ACTIVE HUB: {hubName ?? "NONE"}</span>
      </Badge>
      <h1 className="text-xl font-semibold tracking-tight text-ink-primary">
        Synthesize hub knowledge
      </h1>
      <p className="mt-1.5 max-w-lg text-sm text-ink-secondary">
        Ask a question to retrieve passages and generate a cited answer grounded strictly in your
        accessible documents.
      </p>

      <div className="mt-6 grid w-full gap-3 sm:grid-cols-3">
        {STARTER_PROMPTS.map((prompt) => (
          <button
            key={prompt}
            type="button"
            onClick={() => onSelectPrompt(prompt)}
            className="rounded border border-border-subtle bg-surface-1 p-3 text-left text-xs text-ink-primary transition-colors hover:bg-surface-2 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent-focus"
          >
            {prompt}
          </button>
        ))}
      </div>
    </div>
  );
}
