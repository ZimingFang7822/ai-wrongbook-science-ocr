import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { WrongbookButton } from "@/components/WrongbookButton";

describe("WrongbookButton", () => {
  it("renders download button", () => {
    render(<WrongbookButton href="/wrongbook.pdf" />);
    expect(screen.getByRole("link", { name: /Download PDF/ })).toBeInTheDocument();
  });
});
