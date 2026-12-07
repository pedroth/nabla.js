import { expect, test } from "bun:test";
import { HeatMethod } from "./index.js";
import { Graph } from "../Graph/index.js";
import { NMath } from "../NMath/index.js";

const { vec } = NMath;

// 6x6 grid on the unit square, the neighbor weights are ~0.7
const size = 6;
const grid = Array.from({ length: size * size }, (_, i) => [(i % size) / (size - 1), Math.floor(i / size) / (size - 1)]);
const euclid = (a, b) => Math.hypot(...a.map((x, d) => x - b[d]));

const methods = [
  ["implicit", { method: "implicit" }],
  ["eigen", { method: "eigen", eigen: { count: grid.length, maxIterations: 2000, tolerance: 1e-8 } }],
];

methods.forEach(([name, options]) => {
  test(`${name}: distance is zero at the source and grows away from it`, () => {
    const source = 0;
    const heat = HeatMethod.new(grid, options);
    const distance = heat.distance(source, { time: name === "eigen" ? 1 : 4 });

    expect(distance).toHaveLength(grid.length);
    expect(distance[source]).toBe(0);
    const farthest = grid.length - 1;
    expect(distance[farthest]).toBeGreaterThan(distance[1]);
    expect(distance[farthest]).toBeGreaterThan(distance[size]);
    // monotone along the first row
    for (let i = 1; i < size; i++) expect(distance[i]).toBeGreaterThan(distance[i - 1]);
  });
});

test("accepts arrays and NMath vectors", () => {
  const fromArrays = HeatMethod.new(grid).distance(0);
  const fromVectors = HeatMethod.new(grid.map(point => vec(...point))).distance(0);

  fromArrays.forEach((value, i) => expect(fromVectors[i]).toBeCloseTo(value, 10));
});

test("neighbors and edges follow the kNN graph", () => {
  const heat = HeatMethod.new(grid, { k: 3 });
  const graph = Graph.knn(grid, 3, euclid);

  expect(heat.points).toHaveLength(grid.length);
  heat.neighbors.forEach((row, i) => expect([...row].sort()).toEqual(graph.getNeighbors(i).map(Number).sort()));
  expect(heat.edges.every(({ i, j }) => i < j && heat.neighbors[i].includes(j))).toBe(true);
  expect(heat.edges.length).toBe(heat.neighbors.reduce((sum, row) => sum + row.length, 0) / 2);
});

test("validates the arguments", () => {
  expect(() => HeatMethod.new([])).toThrow();
  expect(() => HeatMethod.new(grid, { method: "explicit" })).toThrow();
  expect(() => HeatMethod.new(grid, { k: 0 })).toThrow();
  expect(() => HeatMethod.new(grid, { sigma: -1 })).toThrow();
  expect(() => HeatMethod.new([[0, 0], [1]])).toThrow();
  expect(() => HeatMethod.new(grid).distance(grid.length)).toThrow();
});

// 15x15 grid in the plane z = 0, the source is the center point
const planeSize = 15;
const plane = Array.from({ length: planeSize * planeSize }, (_, i) => [
  (2 * (i % planeSize)) / (planeSize - 1) - 1,
  (2 * Math.floor(i / planeSize)) / (planeSize - 1) - 1,
  0,
]);
const center = (planeSize * planeSize - 1) / 2;

test("frames are orthonormal and oriented consistently", () => {
  const frames = HeatMethod.new(plane, { k: 8 }).frames();

  expect(frames).toHaveLength(plane.length);
  const sign = Math.sign(frames[0].normal.toArray()[2]);
  frames.forEach(({ e1, e2, normal }) => {
    expect(e1.length()).toBeCloseTo(1, 6);
    expect(e2.length()).toBeCloseTo(1, 6);
    expect(e1.dot(e2)).toBeCloseTo(0, 6);
    expect(normal.toArray()[2] * sign).toBeCloseTo(1, 6);
  });
});

test("param is the geodesic distance and an angle that winds around the source", () => {
  const heat = HeatMethod.new(plane, { k: 8 });
  const { distance, angle } = heat.param(center, { time: 4 });

  expect(distance).toEqual(heat.distance(center, { time: 4 }));
  expect(angle).toHaveLength(plane.length);
  expect(angle.every(Number.isFinite)).toBe(true);

  // the vertices of a ring around the source, in order of their polar angle: the angle changes slowly except at the seam, where it jumps by ~2 pi
  const ring = plane
    .map((p, i) => ({ i, r: Math.hypot(p[0], p[1]), a: Math.atan2(p[1], p[0]) }))
    .filter(({ r }) => r > 0.45 && r < 0.6)
    .sort((a, b) => a.a - b.a)
    .map(({ i }) => angle[i]);
  const steps = ring.map((value, j) => ring[(j + 1) % ring.length] - value);
  expect(steps.filter(step => Math.abs(step) > 3)).toHaveLength(1);
  expect(steps.filter(step => Math.abs(step) <= 3).reduce((sum, step) => sum + Math.abs(step), 0)).toBeLessThan(2 * Math.PI + 2.5);
  expect(Math.max(...ring) - Math.min(...ring)).toBeGreaterThan(5);
});

test("param needs points in 3d", () => {
  expect(() => HeatMethod.new(grid).param(0)).toThrow();
  expect(() => HeatMethod.new(plane, { k: 8 }).param(plane.length)).toThrow();
});
