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

test("implicit heat is positive, largest at the source and cached results are not shared", () => {
  const heat = HeatMethod.new(grid);
  const u = heat.heat(7, 4);

  expect(u.every(x => x > 0)).toBe(true);
  expect(u.indexOf(Math.max(...u))).toBe(7);
  u[7] = -1;
  expect(heat.heat(7, 4)[7]).toBeGreaterThan(0);
});

test("eigen heat with all eigenvectors matches the implicit heat ordering", () => {
  const eigen = HeatMethod.new(grid, methods[1][1]);
  const u = eigen.heat(0, 1);

  expect(u.indexOf(Math.max(...u))).toBe(0);
  expect(u[1]).toBeGreaterThan(u[size * size - 1]);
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
