import { expect, test } from "bun:test";
import { PCA } from "./index.js";
import { NMath } from "../NMath/index.js";

// Points spread along the direction (1, 1) / sqrt(2) with a small orthogonal component.
const lineData = () => {
    const data = [];
    for (let i = -10; i <= 10; i++) {
        const t = i;
        const s = (i % 2 === 0 ? 0.1 : -0.1);
        data.push([1 + (t + s) / Math.SQRT2, 2 + (t - s) / Math.SQRT2]);
    }
    return data;
};

test("PCA computes the data mean", () => {
    const pca = PCA.new([[1, 2], [3, 4], [5, 9]], 1);

    expect(pca.mean.toArray()[0]).toBeCloseTo(3, 12);
    expect(pca.mean.toArray()[1]).toBeCloseTo(5, 12);
});

test("PCA principal values equal the sample covariance eigenvalues", () => {
    // Axis-aligned data: x has variance 10/3, y has variance 1/3 and they are uncorrelated.
    const data = [[-2, 0], [-1, 0], [1, 0], [2, 0], [0, -1], [0, 1]];
    const pca = PCA.new(data, 2);

    // x: sum of squares 10 over n - 1 = 5; y: 2 / 5
    expect(pca.principalValues[0]).toBeCloseTo(2, 5);
    expect(pca.principalValues[1]).toBeCloseTo(0.4, 5);
    expect(Math.abs(pca.components[0].toArray()[0])).toBeCloseTo(1, 5);
    expect(Math.abs(pca.components[1].toArray()[1])).toBeCloseTo(1, 5);
});

test("PCA first component follows the direction of largest variance", () => {
    const pca = PCA.new(lineData(), 1);
    const [cx, cy] = pca.components[0].toArray();

    expect(pca.components.length).toBe(1);
    expect(pca.components[0].length()).toBeCloseTo(1, 6);
    expect(Math.abs(cx)).toBeCloseTo(Math.SQRT1_2, 3);
    expect(Math.abs(cy)).toBeCloseTo(Math.SQRT1_2, 3);
    expect(Math.sign(cx)).toBe(Math.sign(cy));
});

test("PCA gen at the origin returns the mean", () => {
    const pca = PCA.new(lineData(), 2);

    expect(pca.gen([0, 0]).equals(pca.mean)).toBe(true);
    expect(pca.gen([]).equals(pca.mean)).toBe(true);
});

test("PCA proj returns whitened coordinates of the training data", () => {
    const data = lineData();
    const pca = PCA.new(data, 2);
    const coordinates = data.map(pca.proj);

    expect(coordinates[0].length).toBe(2);
    for (let k = 0; k < 2; k++) {
        const values = coordinates.map(c => c[k]);
        const mean = values.reduce((a, b) => a + b, 0) / values.length;
        const variance = values.reduce((a, b) => a + (b - mean) ** 2, 0) / (values.length - 1);
        expect(mean).toBeCloseTo(0, 6);
        expect(variance).toBeCloseTo(1, 4);
    }
});

test("PCA gen inverts proj when all components are kept", () => {
    const data = [[1, 0, 2], [0, 1, 1], [3, 1, 0], [2, 2, 2], [1, 3, 1], [0, 0, 3]];
    const pca = PCA.new(data, 3);

    for (const sample of data) {
        const reconstruction = pca.gen(pca.proj(sample)).toArray();
        reconstruction.forEach((x, i) => expect(x).toBeCloseTo(sample[i], 4));
    }
});

test("PCA with fewer components reconstructs the projection onto the principal subspace", () => {
    const pca = PCA.new(lineData(), 1);
    const direction = pca.components[0];
    const normal = NMath.vec(-direction.toArray()[1], direction.toArray()[0]);
    const onLine = pca.mean.add(direction.scale(3));
    const offLine = onLine.add(normal.scale(0.5));

    expect(pca.proj(onLine.toArray()).length).toBe(1);
    // points on the principal line are reconstructed exactly
    pca.gen(pca.proj(onLine.toArray())).toArray()
        .forEach((x, i) => expect(x).toBeCloseTo(onLine.toArray()[i], 6));
    // the orthogonal offset is discarded
    pca.gen(pca.proj(offLine.toArray())).toArray()
        .forEach((x, i) => expect(x).toBeCloseTo(onLine.toArray()[i], 6));
});
