import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { ApiError, type ConversationSummary } from "../api/client";
import { ConversationRow } from "../features/shell/ConversationRow";

const CONVERSATION: ConversationSummary = {
  id: "c1",
  title: "Leave policy",
  updated_at: "2026-12-05T10:00:00Z",
  message_count: 2,
};

function setup(onRename?: (title: string) => Promise<void>) {
  const onSelect = vi.fn();
  render(
    <ConversationRow
      conversation={CONVERSATION}
      isActive={false}
      onSelect={onSelect}
      onRename={onRename}
    />,
  );
  return { onSelect, user: userEvent.setup() };
}

describe("ConversationRow rename", () => {
  it("shows no rename control when the page offers none", () => {
    setup(undefined);

    expect(screen.queryByRole("button", { name: /Rename/i })).not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Leave policy" })).toBeInTheDocument();
  });

  it("saves the trimmed name on Enter and returns to the normal row", async () => {
    const onRename = vi.fn().mockResolvedValue(undefined);
    const { user } = setup(onRename);

    await user.click(screen.getByRole("button", { name: "Rename Leave policy" }));
    const input = screen.getByLabelText("Conversation name");
    expect(input).toHaveValue("Leave policy");
    await user.clear(input);
    await user.type(input, "  Parental leave  {Enter}");

    await waitFor(() => expect(onRename).toHaveBeenCalledWith("Parental leave"));
    await waitFor(() =>
      expect(screen.queryByLabelText("Conversation name")).not.toBeInTheDocument(),
    );
  });

  it("cancels on Escape without calling the API", async () => {
    const onRename = vi.fn().mockResolvedValue(undefined);
    const { user } = setup(onRename);

    await user.click(screen.getByRole("button", { name: "Rename Leave policy" }));
    await user.type(screen.getByLabelText("Conversation name"), " extra{Escape}");

    expect(onRename).not.toHaveBeenCalled();
    expect(screen.queryByLabelText("Conversation name")).not.toBeInTheDocument();
  });

  it("refuses an empty name locally and keeps editing", async () => {
    const onRename = vi.fn().mockResolvedValue(undefined);
    const { user } = setup(onRename);

    await user.click(screen.getByRole("button", { name: "Rename Leave policy" }));
    await user.clear(screen.getByLabelText("Conversation name"));
    await user.keyboard("{Enter}");

    expect(onRename).not.toHaveBeenCalled();
    expect(await screen.findByRole("alert")).toHaveTextContent("Enter a name.");
    expect(screen.getByLabelText("Conversation name")).toBeInTheDocument();
  });

  it("does not call the API when the name is unchanged", async () => {
    const onRename = vi.fn().mockResolvedValue(undefined);
    const { user } = setup(onRename);

    await user.click(screen.getByRole("button", { name: "Rename Leave policy" }));
    await user.keyboard("{Enter}");

    expect(onRename).not.toHaveBeenCalled();
    expect(screen.queryByLabelText("Conversation name")).not.toBeInTheDocument();
  });

  it("shows the server's message and stays in edit mode when the rename fails", async () => {
    const onRename = vi
      .fn()
      .mockRejectedValue(
        new ApiError({ status: 404, code: "not_found", message: "Conversation not found." }),
      );
    const { user } = setup(onRename);

    await user.click(screen.getByRole("button", { name: "Rename Leave policy" }));
    await user.type(screen.getByLabelText("Conversation name"), "x{Enter}");

    expect(await screen.findByRole("alert")).toHaveTextContent("Conversation not found.");
    expect(screen.getByLabelText("Conversation name")).toBeInTheDocument();
  });

  it("opens the conversation when the title is clicked", async () => {
    const { onSelect, user } = setup(vi.fn());

    await user.click(screen.getByRole("button", { name: "Leave policy" }));

    expect(onSelect).toHaveBeenCalledTimes(1);
  });
});
