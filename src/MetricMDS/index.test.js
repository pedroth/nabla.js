import { expect, test } from "bun:test";
import { MetricMDS } from "./index.js";
import { Graph } from "../Graph/index.js";

const squaredDistances = points =>
  points.map(a => points.map(b => a.reduce((sum, x, d) => sum + (x - b[d]) ** 2, 0)));

const lcg = seed => () => {
  seed = (seed * 1664525 + 1013904223) % 4294967296;
  return seed / 4294967296;
};

const points = [[0, 0], [1, 0], [2, 0], [0, 1], [1, 1], [2, 1.5]];

test("gradient descent decreases the stress and recovers a planar configuration", () => {
  const target = squaredDistances(points);
  const mds = MetricMDS.new(target, { random: lcg(1), learningRate: 0.02 });
  const losses = mds.fit({ iterations: 5000 });

  expect(losses[losses.length - 1]).toBeLessThan(losses[0]);
  expect(mds.loss()).toBeLessThan(1e-12);
  squaredDistances(mds.embedding()).forEach((row, i) =>
    row.forEach((value, j) => expect(value).toBeCloseTo(target[i][j], 4))
  );
});

test("update returns the loss before the step and accepts a step size", () => {
  const mds = MetricMDS.new(squaredDistances(points), { random: lcg(2) });
  const before = mds.loss();

  expect(mds.update(0.1)).toBeCloseTo(before);
  expect(mds.loss()).toBeLessThan(before);
});

test("update follows the gradient of the loss", () => {
  const init = points.map(([x, y]) => [x + 0.3, y - 0.2]);
  const target = squaredDistances(points);
  const step = 1e-6;
  const lossAt = embedding => MetricMDS.new(target, { init: embedding }).loss();
  const mds = MetricMDS.new(target, { init });
  mds.update(step);
  const moved = mds.embedding();

  // L(Y - step * G) ~ L(Y) - step |G|^2, and Y - moved = step * G
  const squaredNorm = init.reduce((sum, p, i) => sum + p.reduce((s, x, d) => s + ((x - moved[i][d]) / step) ** 2, 0), 0);
  expect((lossAt(init) - lossAt(moved)) / step).toBeCloseTo(squaredNorm, 3);
});

test("embeds the geodesic distances of a graph in other dimensions", () => {
  const line = [0, 1, 2, 3, 4].map(x => [x, 0]);
  const graph = Graph.knn(line, 2, (a, b) => Math.abs(a[0] - b[0]));
  const squared = graph.distanceMatrix().map(row => row.map(d => d * d));
  const mds = MetricMDS.new(squared, { dim: 1, random: lcg(3), learningRate: 0.01 });
  mds.fit({ iterations: 5000 });

  expect(mds.embedding().every(point => point.length === 1)).toBe(true);
  expect(mds.loss()).toBeLessThan(1e-12);
});

test("validates the distances and the options", () => {
  expect(() => MetricMDS.new([])).toThrow("non-empty");
  expect(() => MetricMDS.new([[0, 1]])).toThrow("square");
  expect(() => MetricMDS.new([[0, Infinity], [Infinity, 0]])).toThrow("connected");
  expect(() => MetricMDS.new([[0]], { dim: 0 })).toThrow("dim");
  expect(() => MetricMDS.new([[0, 1], [1, 0]], { init: [[0]] })).toThrow("init");
});
