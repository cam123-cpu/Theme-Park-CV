import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import type { RideData } from "../lib/contracts";
import { RideDataBar } from "./RideDataBar";

const data: RideData = {
  source: "camera", people_now: 1, seats_unsure: 0, seats: 2, rides: 3, people_total: 5, unsure_total: 0,
  last_people: 2, last_seconds: 61.6, not_saved: 0,
};
const text = (d: Partial<RideData> = {}) => {
  render(<RideDataBar data={{ ...data, ...d }} />);
  return screen.getByRole("region", { name: "Ride data" }).textContent;
};

describe("RideDataBar", () => {
  it("shows the counts and a link to the file", () => {
    const t = text();
    expect(t).toContain("People seated now 1 of 2");
    expect(t).toContain("Rides sent off 3");
    expect(t).toContain("People carried 5");
    expect(t).toContain("2 on the last ride, 62 s");
    expect(t).not.toContain("Practice");
    expect(screen.getByRole("link", { name: "Download ride data" })).toHaveAttribute("href", "api/rides.csv");
    expect(screen.getByRole("link", { name: "Ride report" })).toHaveAttribute("href", "api/rides/report.html");
  });
  it("never hides a seat it is not sure about", () => {
    const t = text({ people_now: 1, seats_unsure: 1, unsure_total: 2 });
    expect(t).toContain("1 to 2 of 2");
    expect(t).toContain("People carried 5 to 7");
  });
  it("says so when the picture is not good enough to count", () => {
    expect(text({ people_now: null })).toContain("People seated now can't tell");
  });
  it("marks a practice run, and rides that were not saved", () => {
    expect(text({ source: "simulator", not_saved: 1 })).toContain("Practice: simulator1 ride is missing in the file");
  });
});
