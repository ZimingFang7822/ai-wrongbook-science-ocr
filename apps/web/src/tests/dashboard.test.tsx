import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { DashboardView } from "@/components/DashboardView";

describe("DashboardView", () => {
  it("renders dashboard modes", () => {
    render(<DashboardView ocrMode="mock" gradingMode="mock" />);
    expect(screen.getByText(/OCR mode: mock/)).toBeInTheDocument();
    expect(screen.getByText(/Grading mode: mock/)).toBeInTheDocument();
  });
});
