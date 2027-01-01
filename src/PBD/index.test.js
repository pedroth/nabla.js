import { expect, test } from "bun:test";
import { PBD } from "./index.js";
import { Graph } from "../Graph/index.js";
import { NMath } from "../NMath/index.js";

const { vec } = NMath;

const square = () => {
    const graph = new Graph();
    [[0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]].forEach((p, i) => graph.addVertex(i, { vertex: vec(...p) }));
    // both directions, as Graph.knn does, plus the two diagonals
    [[0, 1], [1, 0], [1, 2], [2, 3], [3, 0], [0, 2], [1, 3]].forEach(([i, j]) => graph.addEdge(i, j));
    return graph;
};

const gravity = () => [0, 0, -1];
// vertices stay above z = radius(id)
const floorAt = radius => (id, [x, y, z]) => (z < radius(id) ? [x, y, radius(id)] : null);

test("merges duplicated undirected edges and does not mutate the graph", () => {
    const graph = square();
    const before = JSON.stringify([graph.vertices, graph.edges, graph.vertexNeigh]);
    const pbd = PBD.new(graph);
    pbd.update(1 / 60);

    expect(pbd.edgeCount).toBe(6);
    expect(JSON.stringify([graph.vertices, graph.edges, graph.vertexNeigh])).toBe(before);
});

test("has no force unless externalForcesFn defines one", () => {
    const pbd = PBD.new(square());
    for (let i = 0; i < 30; i++) pbd.update(1 / 60);

    expect(pbd.getPosition(2).toArray()).toEqual([1, 1, 1]);
});

test("falls with the external force and keeps the initial edge lengths", () => {
    const pbd = PBD.new(square(), { iterations: 20, externalForcesFn: gravity });
    for (let i = 0; i < 30; i++) pbd.update(1 / 60);

    const { minZ, maxEdgeError } = pbd.stats();
    expect(minZ).toBeLessThan(1);
    expect(maxEdgeError).toBeLessThan(1e-6);
});

test("passes id, position and velocity to externalForcesFn, so a hook law can be defined from outside", () => {
    const target = [0, 0, 5];
    const stiffness = 50;
    const damping = 5;
    const seen = [];
    const pull = (id, position, velocity) => {
        if (id !== "0") return null;
        seen.push(position);
        return position.map((p, k) => stiffness * (target[k] - p) - damping * velocity[k]);
    };
    const pbd = PBD.new(square(), { iterations: 20, externalForcesFn: pull });
    for (let i = 0; i < 120; i++) pbd.update(1 / 60);

    expect(seen[0]).toEqual([0, 0, 1]);
    expect(pbd.getPosition(0).toArray()[2]).toBeGreaterThan(1);
    expect(pbd.stats().maxEdgeError).toBeLessThan(1e-2);
});

test("stops at the collision response and stays finite", () => {
    const pbd = PBD.new(square(), { iterations: 20, collisionResponseFn: floorAt(() => 0), externalForcesFn: gravity });
    for (let i = 0; i < 600; i++) pbd.update(1 / 60);

    const { minZ, maxZ, maxEdgeError } = pbd.stats();
    expect(minZ).toBeGreaterThanOrEqual(0);
    expect(minZ).toBeCloseTo(0, 6);
    expect(maxZ).toBeLessThan(1);
    expect(maxEdgeError).toBeLessThan(1e-3);
});

test("collisionResponseFn sees the vertex id, so each vertex can have its own radius", () => {
    const radius = id => (id === "0" ? 0.5 : 0);
    const pbd = PBD.new(square(), { iterations: 30, collisionResponseFn: floorAt(radius), externalForcesFn: gravity });
    for (let i = 0; i < 600; i++) pbd.update(1 / 60);

    expect(pbd.getPosition(0).toArray()[2]).toBeGreaterThanOrEqual(0.5 - 1e-9);
    expect(pbd.getPosition(2).toArray()[2]).toBeGreaterThanOrEqual(-1e-9);
    expect(pbd.stats().maxEdgeError).toBeLessThan(1e-2);
});

test("rejects a collisionResponseFn that is not a function", () => {
    expect(() => PBD.new(square(), { collisionResponseFn: 0 })).toThrow();
});

test("reset restores the initial state", () => {
    const pbd = PBD.new(square(), { externalForcesFn: gravity });
    pbd.update(1 / 60);
    pbd.reset();

    expect(pbd.getPosition(2).toArray()).toEqual([1, 1, 1]);
    expect(pbd.getVelocity(2).toArray()).toEqual([0, 0, 0]);
});
