import { expect, test } from "bun:test";
import { NMath } from "./index.js";

test("sparse matrix-vector product returns a vector", () => {
    const matrix = NMath.smat.builder(2, 3)
        .set(0, 0, 1)
        .set(0, 2, 2)
        .set(1, 1, 3)
        .build();

    const result = matrix.prodVec(NMath.vec(2, 3, 4));

    expect(result.type).toBe(NMath.TYPES.vector);
    expect(result.toArray()).toEqual([10, 9]);
});

test("sparse matrix dot computes the transpose product", () => {
    const matrix = NMath.smat.builder(2, 3)
        .set(0, 0, 1)
        .set(0, 1, 2)
        .set(1, 1, 3)
        .set(1, 2, 4)
        .build();

    expect(matrix.dotVec(NMath.vec(2, 3)).toArray()).toEqual([2, 13, 12]);
    expect(matrix.dot(NMath.smat.builder(2, 2)
        .set(0, 0, 1)
        .set(0, 1, 2)
        .set(1, 0, 3)
        .set(1, 1, 4)
        .build()).toString()).toBe("[[1, 2], [11, 16], [12, 16]]");
});

test("dense matrix dot computes the transpose product", () => {
    const matrix = NMath.mat([1, 2, 3, 4, 5, 6], [2, 3]);

    expect(matrix.dot(NMath.vec(2, 3)).toArray()).toEqual([14, 19, 24]);
    expect(matrix.dot(NMath.mat([1, 2, 3, 4], [2, 2])).data).toEqual([
        13, 18,
        17, 24,
        21, 30,
    ]);
});

test("minimum eigenvalue descent converges with projected Adam", () => {
    const matrix = NMath.smat.builder(2, 2)
        .set(0, 0, 1)
        .set(1, 1, 4)
        .build();

    const result = matrix.eigen({
        maxFirst: false,
        k: 1,
        tolerance: 1e-8,
    });

    expect(result.eigenvalues[0]).toBeCloseTo(1, 6);
    expect(result.eigenvectors[0].length()).toBeCloseTo(1, 12);
});

test("minimum eigenpairs of an ill conditioned graph laplacian converge", () => {
    const n = 60;
    const builder = NMath.smat.builder(n, n);
    for (let i = 0; i < n; i++) {
        const degree = (i > 0 ? 1 : 0) + (i < n - 1 ? 1 : 0);
        builder.set(i, i, degree);
        if (i > 0) builder.set(i, i - 1, -1);
        if (i < n - 1) builder.set(i, i + 1, -1);
    }
    const laplacian = builder.build();

    const { eigenvalues, eigenvectors } = laplacian.eigen({ maxFirst: false, k: 3, tolerance: 1e-8, maxIterations: 5000 });

    // the eigenvalues of a path are 2 - 2 cos(k pi / n)
    eigenvalues.forEach((lambda, k) => expect(lambda).toBeCloseTo(2 - 2 * Math.cos(k * Math.PI / n), 6));
    eigenvectors.forEach((v, k) =>
        expect(laplacian.prodVec(v).sub(v.scale(eigenvalues[k])).length()).toBeLessThan(1e-7));
});

test("solve minimizes a square least-squares system", () => {
    const matrix = NMath.mat([4, 1, 1, 3], [2, 2]);
    const result = matrix.solve(NMath.vec(1, 2));

    expect(result.components[0]).toBeCloseTo(1 / 11, 6);
    expect(result.components[1]).toBeCloseTo(7 / 11, 6);
});

test("solve uses the transpose product for rectangular matrices", () => {
    const matrix = NMath.mat([1, 0, 0, 1, 1, 1], [3, 2]);
    const result = matrix.solve(NMath.vec(1, 2, 3));

    expect(result.components[0]).toBeCloseTo(1, 6);
    expect(result.components[1]).toBeCloseTo(2, 6);
});

test("sparse solve uses the transpose product for rectangular matrices", () => {
    const matrix = NMath.smat.builder(3, 2)
        .set(0, 0, 1)
        .set(1, 1, 1)
        .set(2, 0, 1)
        .set(2, 1, 1)
        .build();
    const result = matrix.solve(NMath.vec(1, 2, 3));

    expect(result.components[0]).toBeCloseTo(1, 6);
    expect(result.components[1]).toBeCloseTo(2, 6);
});

// Scalars

test("real arithmetic, inverse, negation and conjugate", () => {
    const a = NMath.real(6);
    const b = NMath.real(3);

    expect(a.type).toBe(NMath.TYPES.real);
    expect(a.add(b).value).toBe(9);
    expect(a.sub(b).value).toBe(3);
    expect(a.mul(b).value).toBe(18);
    expect(a.div(b).value).toBe(2);
    expect(b.inv().value).toBeCloseTo(1 / 3, 12);
    expect(a.neg().value).toBe(-6);
    expect(a.conj().equals(a)).toBe(true);
    expect(a.equals(NMath.real(6))).toBe(true);
    expect(a.equals(NMath.complex(6, 0))).toBe(false);
    expect(a.toString()).toBe("6");
});

test("real division by zero throws", () => {
    expect(() => NMath.real(1).div(NMath.real(0))).toThrow("division by zero");
    expect(() => NMath.real(0).inv()).toThrow("division by zero");
});

test("complex arithmetic follows i^2 = -1", () => {
    const a = NMath.complex(1, 2);
    const b = NMath.complex(3, -1);

    expect(a.add(b).equals(NMath.complex(4, 1))).toBe(true);
    expect(a.sub(b).equals(NMath.complex(-2, 3))).toBe(true);
    expect(a.mul(b).equals(NMath.complex(5, 5))).toBe(true);
    expect(NMath.complex(0, 1).mul(NMath.complex(0, 1)).equals(NMath.complex(-1, 0))).toBe(true);
    expect(a.conj().equals(NMath.complex(1, -2))).toBe(true);
    expect(a.neg().equals(NMath.complex(-1, -2))).toBe(true);
    expect(a.toString()).toBe("1 + 2i");
});

test("complex division and inverse undo multiplication", () => {
    const a = NMath.complex(1, 2);
    const b = NMath.complex(3, -1);

    const q = a.mul(b).div(b);
    expect(q.real.value).toBeCloseTo(1, 12);
    expect(q.imag.value).toBeCloseTo(2, 12);

    const one = a.mul(a.inv());
    expect(one.real.value).toBeCloseTo(1, 12);
    expect(one.imag.value).toBeCloseTo(0, 12);

    // (1 + 0i) / 2i = -0.5i
    const pure = NMath.complex(1, 0).div(NMath.complex(0, 2));
    expect(pure.real.value).toBeCloseTo(0, 12);
    expect(pure.imag.value).toBeCloseTo(-0.5, 12);

    expect(() => a.div(NMath.complex(0, 0))).toThrow("division by zero");
    expect(() => NMath.complex(0, 0).inv()).toThrow("division by zero");
});

test("dual numbers carry derivatives through arithmetic", () => {
    // f(x) = x^2 at x = 3 gives f = 9, f' = 6
    const x = NMath.dual(3, 1);
    const square = x.mul(x);
    expect(square.real.value).toBe(9);
    expect(square.dual.value).toBe(6);

    // g(x) = 1 / x at x = 2 gives g = 0.5, g' = -0.25
    const inv = NMath.dual(2, 1).inv();
    expect(inv.real.value).toBeCloseTo(0.5, 12);
    expect(inv.dual.value).toBeCloseTo(-0.25, 12);

    // h(x) = x / (x + 1) at x = 1 gives h = 0.5, h' = 1 / (x + 1)^2 = 0.25
    const y = NMath.dual(1, 1);
    const quotient = y.div(y.add(NMath.dual(1, 0)));
    expect(quotient.real.value).toBeCloseTo(0.5, 12);
    expect(quotient.dual.value).toBeCloseTo(0.25, 12);

    expect(x.sub(NMath.dual(1, 1)).equals(NMath.dual(2, 0))).toBe(true);
    expect(x.neg().equals(NMath.dual(-3, -1))).toBe(true);
    expect(x.conj().equals(NMath.dual(3, -1))).toBe(true);
    expect(() => NMath.dual(0, 1).inv()).toThrow("division by zero");
});

test("random scalars have the expected type and lie in [0, 1)", () => {
    const r = NMath.real.random();
    const c = NMath.complex.random();
    const d = NMath.dual.random();

    expect(r.type).toBe(NMath.TYPES.real);
    expect(c.type).toBe(NMath.TYPES.complex);
    expect(d.type).toBe(NMath.TYPES.dual);
    for (const value of [r.value, c.real.value, c.imag.value, d.real.value, d.dual.value]) {
        expect(value).toBeGreaterThanOrEqual(0);
        expect(value).toBeLessThan(1);
    }
});

test("exp and log on reals are inverses", () => {
    expect(NMath.exp(NMath.real(0)).value).toBe(1);
    expect(NMath.log(NMath.exp(NMath.real(1.5))).value).toBeCloseTo(1.5, 12);
    expect(() => NMath.log(NMath.real(0))).toThrow("non-positive");
    expect(() => NMath.log(NMath.real(-1))).toThrow("non-positive");
});

test("exp and log on complex numbers satisfy Euler's formula", () => {
    // e^{i pi} = -1
    const euler = NMath.exp(NMath.complex(0, Math.PI));
    expect(euler.real.value).toBeCloseTo(-1, 12);
    expect(euler.imag.value).toBeCloseTo(0, 12);

    // log(-1) = i pi (principal branch)
    const logMinusOne = NMath.log(NMath.complex(-1, 0));
    expect(logMinusOne.real.value).toBeCloseTo(0, 12);
    expect(logMinusOne.imag.value).toBeCloseTo(Math.PI, 12);

    const z = NMath.complex(0.3, -1.2);
    const roundTrip = NMath.exp(NMath.log(z));
    expect(roundTrip.real.value).toBeCloseTo(0.3, 12);
    expect(roundTrip.imag.value).toBeCloseTo(-1.2, 12);
});

test("exp and log on dual numbers give derivatives", () => {
    // d/dx e^x at x = 2 is e^2
    const e = NMath.exp(NMath.dual(2, 1));
    expect(e.real.value).toBeCloseTo(Math.exp(2), 12);
    expect(e.dual.value).toBeCloseTo(Math.exp(2), 12);

    // d/dx log(x) at x = 4 is 1/4
    const l = NMath.log(NMath.dual(4, 1));
    expect(l.real.value).toBeCloseTo(Math.log(4), 12);
    expect(l.dual.value).toBeCloseTo(0.25, 12);
    expect(() => NMath.log(NMath.dual(0, 1))).toThrow("non-positive");
});

test("exp and log reject unsupported types", () => {
    expect(() => NMath.exp(NMath.vec(1, 2))).toThrow("Unsupported type for exp");
    expect(() => NMath.log(NMath.vec(1, 2))).toThrow("Unsupported type for log");
});

// Vectors

test("vector element-wise operations, scale and dot", () => {
    const u = NMath.vec(1, 2, 3);
    const v = NMath.vec(4, 5, 6);

    expect(u.dim).toBe(3);
    expect(u.add(v).toArray()).toEqual([5, 7, 9]);
    expect(v.sub(u).toArray()).toEqual([3, 3, 3]);
    expect(u.mul(v).toArray()).toEqual([4, 10, 18]);
    expect(v.div(u).toArray()).toEqual([4, 2.5, 2]);
    expect(u.op(v, Math.max).toArray()).toEqual([4, 5, 6]);
    expect(u.scale(2).toArray()).toEqual([2, 4, 6]);
    expect(u.dot(v)).toBe(32);
    expect(u.toString()).toBe("(1, 2, 3)");
});

test("vector operations reject mismatched dimensions and non-vectors", () => {
    const u = NMath.vec(1, 2);
    const v = NMath.vec(1, 2, 3);

    expect(() => u.add(v)).toThrow("dimensions must match");
    expect(() => u.sub(v)).toThrow("dimensions must match");
    expect(() => u.mul(v)).toThrow("dimensions must match");
    expect(() => u.div(v)).toThrow("dimensions must match");
    expect(() => u.dot(v)).toThrow("dimensions must match");
    expect(() => u.add(NMath.real(1))).toThrow("Operand must be a vector");
    expect(() => u.scale(NMath.real(1))).toThrow("Scaling requires a field element");
});

test("vector length, normalize, outer, map, fold and forEach", () => {
    const u = NMath.vec(3, 4);

    expect(u.length()).toBe(5);
    expect(u.squareLength()).toBe(25);
    const unit = u.normalize().toArray();
    expect(unit[0]).toBeCloseTo(0.6, 12);
    expect(unit[1]).toBeCloseTo(0.8, 12);
    expect(() => NMath.vec.zero(2).normalize()).toThrow("Cannot normalize zero vector");

    const outer = u.outer(NMath.vec(1, 2, 3));
    expect(outer.shape).toEqual([2, 3]);
    expect(outer.data).toEqual([3, 6, 9, 4, 8, 12]);

    expect(u.map((x, i) => x * i).toArray()).toEqual([0, 4]);
    expect(u.fold(0, (acc, x) => acc + x)).toBe(7);
    const seen = [];
    u.forEach((x, i) => seen.push([x, i]));
    expect(seen).toEqual([[3, 0], [4, 1]]);
});

test("vector equals compares type, dimension and components", () => {
    expect(NMath.vec(1, 2).equals(NMath.vec(1, 2))).toBe(true);
    expect(NMath.vec(1, 2).equals(NMath.vec(1, 3))).toBe(false);
    expect(NMath.vec(1, 2).equals(NMath.vec(1, 2, 3))).toBe(false);
    expect(NMath.vec(1, 2, 3).equals(NMath.vec(1, 2))).toBe(false);
    expect(NMath.vec(1).equals(NMath.real(1))).toBe(false);
});

test("vector constructors: fromArray, zero, e and random", () => {
    const components = [1, 2, 3];
    const fromArray = NMath.vec.fromArray(components);
    expect(fromArray.toArray()).toBe(components); // takes ownership, no copy
    expect(fromArray.equals(NMath.vec(1, 2, 3))).toBe(true);

    expect(NMath.vec.zero(3).toArray()).toEqual([0, 0, 0]);
    expect(NMath.vec.e(3, 1).toArray()).toEqual([0, 1, 0]);
    expect(NMath.vec.e(3, 5).toArray()).toEqual([0, 0, 0]); // out of range index yields zero

    const random = NMath.vec.random(50);
    expect(random.dim).toBe(50);
    random.forEach(x => {
        expect(x).toBeGreaterThanOrEqual(0);
        expect(x).toBeLessThan(1);
    });
});

// Dense matrices

test("dense matrix element-wise operations, get and map", () => {
    const a = NMath.mat([1, 2, 3, 4], [2, 2]);
    const b = NMath.mat([5, 6, 7, 8], [2, 2]);

    expect(a.get(1, 0)).toBe(3);
    expect(() => a.get(2, 0)).toThrow("Index out of bounds");
    expect(a.add(b).data).toEqual([6, 8, 10, 12]);
    expect(b.sub(a).data).toEqual([4, 4, 4, 4]);
    expect(a.mul(b).data).toEqual([5, 12, 21, 32]);
    expect(b.div(a).data).toEqual([5, 3, 7 / 3, 2]);
    expect(a.scale(10).data).toEqual([10, 20, 30, 40]);
    expect(a.map((x, i, j) => x + 10 * i + 100 * j).data).toEqual([1, 102, 13, 114]);
    expect(() => a.add(NMath.mat([1, 2], [1, 2]))).toThrow("dimensions must match");
    expect(() => NMath.mat([1, 2])).toThrow("Shape must be provided");
});

test("dense matrix product and matrix-vector product", () => {
    const a = NMath.mat([1, 2, 3, 4, 5, 6], [2, 3]);
    const b = NMath.mat([7, 8, 9, 10, 11, 12], [3, 2]);

    const ab = a.prod(b);
    expect(ab.shape).toEqual([2, 2]);
    expect(ab.data).toEqual([58, 64, 139, 154]);
    expect(a.prodVec(NMath.vec(1, 0, -1)).toArray()).toEqual([-2, -2]);
    expect(() => a.prod(a)).toThrow("dimensions must match");
    expect(() => a.prodVec(NMath.vec(1, 2))).toThrow("dimensions must match");
});

test("mat.ofVectors places vectors as columns", () => {
    const m = NMath.mat.ofVectors([NMath.vec(1, 2, 3), [4, 5, 6]]);

    expect(m.shape).toEqual([3, 2]);
    expect(m.toString()).toBe("[[1, 4], [2, 5], [3, 6]]");
});

test("mat.id is a multiplicative identity and mat.zero an additive one", () => {
    const a = NMath.mat([1, 2, 3, 4, 5, 6], [2, 3]);

    expect(NMath.mat.id(3).data).toEqual([1, 0, 0, 0, 1, 0, 0, 0, 1]);
    expect(a.prod(NMath.mat.id(3)).equals(a)).toBe(true);
    expect(NMath.mat.id(2).prod(a).equals(a)).toBe(true);

    const zero = NMath.mat.zero(2, 3);
    expect(zero.shape).toEqual([2, 3]);
    expect(zero.data).toEqual([0, 0, 0, 0, 0, 0]);
    expect(a.add(zero).equals(a)).toBe(true);
});

test("mat.builder sets entries and ignores out of range indices", () => {
    const m = NMath.mat.builder(2, 2).set(0, 1, 5).set(1, 0, 7).set(5, 5, 9).build();

    expect(m.data).toEqual([0, 5, 7, 0]);
});

test("mat.random supports uniform and gaussian sampling", () => {
    const uniform = NMath.mat.random(10, 10);
    expect(uniform.shape).toEqual([10, 10]);
    uniform.data.forEach(x => {
        expect(x).toBeGreaterThanOrEqual(0);
        expect(x).toBeLessThan(1);
    });

    const gaussian = NMath.mat.random(100, 100, { distribution: "gaussian" });
    const mean = gaussian.data.reduce((a, b) => a + b, 0) / gaussian.data.length;
    const variance = gaussian.data.reduce((a, b) => a + (b - mean) ** 2, 0) / gaussian.data.length;
    expect(Math.abs(mean)).toBeLessThan(0.1);
    expect(Math.abs(variance - 1)).toBeLessThan(0.1);

    expect(() => NMath.mat.random(2, 2, { distribution: "cauchy" })).toThrow("Unknown distribution");
});

test("dense maximum eigenpairs of a symmetric matrix", () => {
    // eigenvalues 3 (along (1, 1)) and 1 (along (1, -1))
    const m = NMath.mat([2, 1, 1, 2], [2, 2]);
    const { eigenvalues, eigenvectors } = m.eigen({ k: 2, tolerance: 1e-10 });

    expect(eigenvalues[0]).toBeCloseTo(3, 6);
    expect(eigenvalues[1]).toBeCloseTo(1, 6);
    expect(Math.abs(eigenvectors[0].dot(NMath.vec(1, 1).normalize()))).toBeCloseTo(1, 6);
    expect(Math.abs(eigenvectors[1].dot(NMath.vec(1, -1).normalize()))).toBeCloseTo(1, 6);
});

test("dense matrix equals and toVisual", () => {
    const a = NMath.mat([1, 2, 3, 4], [2, 2]);

    expect(a.equals(NMath.mat([1, 2, 3, 4], [2, 2]))).toBe(true);
    expect(a.equals(NMath.mat([1, 2, 3, 4], [1, 4]))).toBe(false);
    expect(a.equals(NMath.vec(1, 2, 3, 4))).toBe(false);
    expect(a.toVisual().value).toBe("\\begin{bmatrix}1 & 2\\\\3 & 4\\end{bmatrix}");
});

// Sparse matrices

test("sparse matrix get, element-wise operations and conversion to dense", () => {
    const a = NMath.smat.builder(2, 2).set(0, 0, 1).set(1, 1, 2).build();
    const b = NMath.smat.builder(2, 2).set(0, 1, 3).set(1, 1, 4).build();

    expect(a.type).toBe(NMath.TYPES.smatrix);
    expect(a.get(0, 0)).toBe(1);
    expect(a.get(0, 1)).toBe(0);
    expect(a.add(b).toString()).toBe("[[1, 3], [0, 6]]");
    expect(a.sub(b).toString()).toBe("[[1, -3], [0, -2]]");
    expect(a.scale(3).toString()).toBe("[[3, 0], [0, 6]]");
});

test("sparse element-wise operations keep only the non-zero entries", () => {
    const a = NMath.smat.builder(2, 2).set(0, 0, 1).set(1, 1, 2).build();
    const b = NMath.smat.builder(2, 2).set(0, 1, 3).set(1, 1, 2).build();

    expect(a.sub(b).indices).toEqual([0, 1]); // 2 - 2 cancels at (1, 1)
    expect(a.mul(b).toString()).toBe("[[0, 0], [0, 4]]");
    expect(a.scale(0).indices).toEqual([]);
    expect(NMath.smat.diag([1, 2]).toString()).toBe("[[1, 0], [0, 2]]");
    expect(NMath.smat.diag(NMath.vec(1, 2)).add(b).toString()).toBe("[[1, 3], [0, 4]]");

    // a large sparse sum only visits the non-zero entries
    const n = 100000;
    const sum = NMath.smat.diag(new Array(n).fill(1)).scale(2).add(NMath.smat.diag(new Array(n).fill(3)));
    expect(sum.indices.length).toBe(n);
    expect(sum.get(n - 1, n - 1)).toBe(5);
});

test("sparse matrix product matches the dense product", () => {
    const a = NMath.smat.builder(2, 3).set(0, 0, 1).set(0, 2, 2).set(1, 1, 3).build();
    const b = NMath.smat.builder(3, 2).set(0, 1, 4).set(1, 0, 5).set(2, 0, 6).build();
    const dense = NMath.mat([1, 0, 2, 0, 3, 0], [2, 3]).prod(NMath.mat([0, 4, 5, 0, 6, 0], [3, 2]));

    expect(a.prod(b).toString()).toBe(dense.toString());
    expect(a.mul(a).toString()).toBe("[[1, 0, 4], [0, 9, 0]]");
    expect(() => a.prod(a)).toThrow("dimensions must match");
});
