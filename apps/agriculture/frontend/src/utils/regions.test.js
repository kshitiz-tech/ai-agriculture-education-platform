import { describe, expect, it } from "vitest";

import { affectedPercentage, polygonPoints } from "./regions.js";

const cluster = {
  coordinates: [
    { x: 0, y: 0 },
    { x: 50, y: 0 },
    { x: 50, y: 20 },
    { x: 0, y: 20 },
  ],
};

describe("region helpers", () => {
  it("converts coordinates to SVG polygon points", () => {
    expect(polygonPoints(cluster.coordinates)).toBe("0,0 50,0 50,20 0,20");
  });

  it("estimates affected image coverage", () => {
    expect(affectedPercentage([cluster], 100, 100)).toBe(10);
  });
});
