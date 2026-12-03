import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import type { DocumentItem } from "../api/client";
import { DocumentsTable } from "../features/knowledge/DocumentsTable";

const base: DocumentItem = {
  id: "doc-1",
  title: "Handbook",
  source_name: "handbook.pdf",
  scope: "hub",
  version: 1,
  status: "active",
  restricted: false,
  chunk_count: 3,
  created_at: "2026-12-04T00:00:00Z",
  updated_at: "2026-12-04T00:00:00Z",
};

function renderTable(item: DocumentItem) {
  return render(
    <DocumentsTable
      items={[item]}
      canEdit={false}
      onEditAccess={() => undefined}
      onDelete={() => undefined}
      hasPrevious={false}
      hasNext={false}
      onPrevious={() => undefined}
      onNext={() => undefined}
    />,
  );
}

describe("Partial document badge", () => {
  it("shows pages indexed only when the API reports fewer pages ingested than exist", () => {
    renderTable({ ...base, pages_total: 120, pages_ingested: 40 });
    expect(screen.getByText(/pages indexed/)).toBeInTheDocument();
    expect(screen.getByText("40 of 120")).toBeInTheDocument();
  });

  it("shows nothing for a complete PDF", () => {
    const { container } = renderTable({ ...base, pages_total: 10, pages_ingested: 10 });
    expect(container.textContent).not.toMatch(/pages indexed/);
  });

  it("shows nothing when the API sends no page counts (unknown is never invented)", () => {
    const { container } = renderTable(base);
    expect(container.textContent).not.toMatch(/pages indexed/);
  });
});
