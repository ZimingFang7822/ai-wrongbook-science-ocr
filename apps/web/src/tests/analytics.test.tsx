import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { AnalyticsView } from "@/components/AnalyticsView";

describe("AnalyticsView", () => {
  it("renders analytics rows", () => {
    render(<AnalyticsView stats={[{ question_no: 1, correct_rate: 0.8, wrong_count: 4, knowledge_point: "fractions" }]} />);
    expect(screen.getByText("fractions")).toBeInTheDocument();
    expect(screen.getByText("80%")).toBeInTheDocument();
  });
});
