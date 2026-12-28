import { describe, expect, test } from "bun:test";
import { NMath } from "../NMath/index.js";
import { Utils } from "./index.js";

const { vec } = NMath;

describe("Utils", () => {
    test("clamp limits a number and works as a map callback", () => {
        expect([-1, 0.5, 2].map(Utils.clamp)).toEqual([0, 0.5, 1]);
        expect(Utils.clamp(-3, { min: -1 })).toBe(-1);
    });

    test("distance and mean accept arrays and vectors", () => {
        expect(Utils.distance([0, 0], [3, 4])).toBe(5);
        expect(Utils.distance(vec(0, 0), vec(3, 4))).toBe(5);
        expect(Utils.mean([[0, 0], [2, 4]])).toEqual([1, 2]);
        expect(Utils.mean([vec(0, 0), vec(2, 4)]).toArray()).toEqual([1, 2]);
    });

    test("normalizeVectors centers, scales and turns the axes", () => {
        const points = [vec(0, 0, 0), vec(4, 2, 0)];
        expect(Utils.normalizeVectors(points).map(p => p.toArray())).toEqual([[-1, -0.5, 0], [1, 0.5, 0]]);
        expect(Utils.normalizeVectors(points, { zUp: true })[1].toArray()).toEqual([0, 1, 0.5]);
    });

    test("rescale maps to [0, 1] and handles flat and non finite values", () => {
        expect(Utils.rescale([2, 4, 3])).toEqual([0, 1, 0.5]);
        expect(Utils.rescale([7, 7])).toEqual([0.5, 0.5]);
        expect(Utils.rescale([100, 101], { flatTolerance: 0.05 })).toEqual([0.5, 0.5]);
        expect(Utils.rescale([0, Infinity, 2])).toEqual([0, 0.5, 1]);
    });

    test("heatColor goes from black to white", () => {
        expect(Utils.heatColor(0)).toEqual([0, 0, 0]);
        Utils.heatColor(1).forEach(channel => expect(channel).toBeCloseTo(1));
    });

    test("faceColors accepts index lists and face objects", () => {
        const colors = ["a", "b", "c"];
        expect(Utils.faceColors([[2, 0, 1]], colors)).toEqual([["c", "a", "b"]]);
        expect(Utils.faceColors([{ vertices: [1, 1, 0] }], colors)).toEqual([["b", "b", "a"]]);
    });

    test("boundingBox and randomInBox", () => {
        const box = Utils.boundingBox([vec(0, 2), vec(1, -1)], 1);
        expect(box).toEqual({ min: [-1, -2], max: [2, 3] });
        const [x, y] = Utils.randomInBox(box).toArray();
        expect(x >= -1 && x <= 2 && y >= -2 && y <= 3).toBe(true);
    });

    test("gradient of a quadratic", () => {
        const [dx, dy] = Utils.gradient(p => p.squareLength(), vec(1, -2)).toArray();
        expect(dx).toBeCloseTo(2);
        expect(dy).toBeCloseTo(-4);
    });

    test("fieldArrows draws 3 segments per grid point with a non zero velocity", () => {
        const lines = Utils.fieldArrows(p => p, { min: [-1, -1], max: [1, 1], divisions: 2 });
        expect(lines.length).toBe(3 * 8);
        const lines3d = Utils.fieldArrows(() => [0, 0, 1], { min: [0, 0, 0], max: [1, 1, 1], divisions: 1 });
        expect(lines3d.length).toBe(3 * 8);
    });

    test("imageToCloud keeps the pixels above the threshold", () => {
        const cloud = Utils.imageToCloud([0, 1, 3, 0]);
        expect(cloud.points.map(p => p.toArray())).toEqual([[0.75, 0.75], [0.25, 0.25]]);
        expect(cloud.pixels).toEqual([[1, 0], [0, 1]]);
        expect(cloud.weights).toEqual([0.25, 0.75]);
        expect(cloud.total).toBe(4);
    });
});
