import { APP_NAME } from "../../config";

/** Shown only before the first message; it disappears as soon as a question is sent. */
export function EmptyChatState() {
  return (
    <div className="mx-auto flex max-w-2xl flex-col items-center justify-center px-4 py-24 text-center">
      <h1 className="text-xl font-semibold tracking-tight text-ink-primary">
        Welcome to {APP_NAME}
      </h1>
    </div>
  );
}
