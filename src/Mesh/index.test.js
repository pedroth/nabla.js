import { expect, test } from "bun:test";
import { readFileSync } from "fs";
import { Mesh } from "./index.js";
import { NMath } from "../NMath/index.js";

const { vec } = NMath;

// genus 2 surface of the assets, which has two holes
const twoTorus = () => {
    const vertices = [];
    const faces = [];
    readFileSync(new URL("../../assets/2torus.obj", import.meta.url), "utf8").split("\n").forEach(line => {
        const [type, ...values] = line.trim().split(/\s+/);
        if (type === "v") vertices.push(values.slice(0, 3).map(Number));
        if (type === "f") faces.push(values.map(x => Number.parseInt(x) - 1));
    });
    return Mesh.new(vertices, faces);
};

const tetrahedron = () => Mesh.new(
    [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]],
    [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]]
);

// torus of nu x nv vertices
const torus = (nu = 12, nv = 8) => {
    const vertices = [];
    for (let i = 0; i < nu; i++) {
        for (let j = 0; j < nv; j++) {
            const u = (2 * Math.PI * i) / nu;
            const v = (2 * Math.PI * j) / nv;
            vertices.push([(2 + Math.cos(v)) * Math.cos(u), (2 + Math.cos(v)) * Math.sin(u), Math.sin(v)]);
        }
    }
    const id = (i, j) => (i % nu) * nv + (j % nv);
    const faces = [];
    for (let i = 0; i < nu; i++) {
        for (let j = 0; j < nv; j++) {
            faces.push([id(i, j), id(i + 1, j), id(i + 1, j + 1)], [id(i, j), id(i + 1, j + 1), id(i, j + 1)]);
        }
    }
    return Mesh.new(vertices, faces);
};

const random = size => vec.fromArray(Array.from({ length: size }, () => Math.random() - 0.5));

test("topology of a tetrahedron", () => {
    const mesh = tetrahedron();

    expect([mesh.vertexCount, mesh.edgeCount, mesh.faceCount]).toEqual([4, 6, 4]);
    expect(mesh.eulerCharacteristic()).toBe(2);
    expect(mesh.edgeFaces.every(faces => faces.length === 2)).toBe(true);
    expect(mesh.vertexEdges.every(edges => edges.length === 3)).toBe(true);
    expect(mesh.edgeVertices[mesh.edgeIndex(2, 1)]).toEqual([1, 2]);
});

test("subdivision shares edge midpoints, preserves winding and leaves the input unchanged", () => {
    const mesh = Mesh.new(
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]],
        [[0, 1, 2], [1, 3, 2]]
    );
    const originalVertices = mesh.vertices.map(p => [...p]);
    const originalFaces = mesh.faces.map(face => [...face]);
    const refined = mesh.subdivide();

    expect([refined.vertexCount, refined.edgeCount, refined.faceCount]).toEqual([9, 16, 8]);
    expect(refined.vertices[mesh.vertexCount + mesh.edgeIndex(1, 2)]).toEqual([0.5, 0.5, 0]);
    expect(refined.edgeFaces.filter(faces => faces.length === 1)).toHaveLength(8);
    refined.faces.forEach(face => {
        const [a, b, c] = face.map(i => refined.vertices[i]);
        expect((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])).toBeGreaterThan(0);
    });
    refined.vertices[0][0] = 7;
    refined.faces[0][0] = 7;
    expect(mesh.vertices).toEqual(originalVertices);
    expect(mesh.faces).toEqual(originalFaces);
    expect(mesh.subdivide().subdivide().faceCount).toBe(32);
});

test("rejects non-manifold edges", () => {
    const vertices = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]];
    expect(() => Mesh.new(vertices, [[0, 1, 2], [0, 1, 3], [0, 1, 4]])).toThrow("non-manifold edge");
});

test("Hodge stars are positive and star0 adds up to the surface area", () => {
    const mesh = tetrahedron();
    const area = Array.from(mesh.star2, x => 1 / x).reduce((sum, x) => sum + x, 0);

    expect(area).toBeCloseTo(3 / 2 + Math.sqrt(3) / 2, 10);
    expect(mesh.star0.reduce((sum, x) => sum + x, 0)).toBeCloseTo(area, 10);
    expect([...mesh.star1].every(x => x > 0)).toBe(true);
});

test("area adds up the faces", () => {
    expect(tetrahedron().area()).toBeCloseTo(3 / 2 + Math.sqrt(3) / 2, 10);
});

test("laplacian0Form is symmetric with rows adding up to zero and gives L0 = star0^-1 W", () => {
    const mesh = torus();
    const W = mesh.laplacian0Form();
    const f = random(mesh.vertexCount);
    const g = random(mesh.vertexCount);

    expect(W.prodVec(f).dot(g)).toBeCloseTo(W.prodVec(g).dot(f), 10);
    expect(W.prodVec(vec.fromArray(new Array(mesh.vertexCount).fill(1))).length()).toBeCloseTo(0, 10);
    expect(W.prodVec(f).dot(f)).toBeGreaterThan(0);
    // L0 f = delta1 d0 f
    const L0f = mesh.delta1(mesh.d0(f));
    const Wf = W.prodVec(f).components;
    L0f.components.forEach((x, v) => expect(x).toBeCloseTo(Wf[v] / mesh.star0[v], 10));
});

test("volume of a tetrahedron and of a torus", () => {
    expect(tetrahedron().volume()).toBeCloseTo(1 / 6, 10);
    // a fine torus of radii 2 and 1 approaches 2 pi^2 R r^2, from below as the faces cut inside
    const volume = torus(96, 64).volume();
    expect(volume).toBeLessThan(4 * Math.PI ** 2);
    expect(volume).toBeGreaterThan(0.99 * 4 * Math.PI ** 2);
});

test("volume gradient matches finite differences", () => {
    const vertices = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]];
    const faces = [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]];
    const gradient = Mesh.new(vertices, faces).volumeGradient();
    const h = 1e-6;
    vertices.forEach((_, i) => [0, 1, 2].forEach(d => {
        const moved = sign => vertices.map((p, j) => p.map((x, k) => x + (j === i && k === d ? sign * h : 0)));
        const derivative = (Mesh.new(moved(1), faces).volume() - Mesh.new(moved(-1), faces).volume()) / (2 * h);
        expect(gradient[i].components[d]).toBeCloseTo(derivative, 8);
    }));
});

test("d1 d0 = 0, delta1 delta2 = 0 and L1 is self adjoint and positive semidefinite", () => {
    const mesh = torus();
    const [a, b] = [random(mesh.edgeCount), random(mesh.edgeCount)];

    expect(mesh.d1(mesh.d0(random(mesh.vertexCount))).length()).toBeLessThan(1e-12);
    expect(mesh.delta1(mesh.delta2(random(mesh.faceCount))).length()).toBeLessThan(1e-9);
    expect(mesh.dot1(mesh.laplacian1Form(a), b)).toBeCloseTo(mesh.dot1(a, mesh.laplacian1Form(b)), 6);
    expect(mesh.dot1(mesh.laplacian1Form(a), a)).toBeGreaterThan(0);
});

test("the harmonic forms of a torus are two orthonormal closed and coclosed forms", () => {
    const mesh = torus();
    const { harmonic, eigenvalues } = mesh.harmonicBasis();

    expect(harmonic).toHaveLength(2);
    harmonic.forEach((form, i) => {
        expect(eigenvalues[i]).toBeLessThan(1e-6);
        expect(mesh.d1(form).length()).toBeLessThan(1e-3);
        expect(mesh.delta1(form).length()).toBeLessThan(1e-3);
        harmonic.forEach((other, j) => expect(mesh.dot1(form, other)).toBeCloseTo(i === j ? 1 : 0, 6));
    });
});

test("the number of harmonic forms is twice the genus, 2 - the Euler characteristic", () => {
    const octahedron = Mesh.new(
        [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]],
        [[0, 2, 4], [2, 1, 4], [1, 3, 4], [3, 0, 4], [2, 0, 5], [1, 2, 5], [3, 1, 5], [0, 3, 5]]
    );
    const bigTorus = torus(16, 10);

    expect(octahedron.eulerCharacteristic()).toBe(2);
    expect(octahedron.harmonicBasis().harmonic).toHaveLength(0);
    expect(bigTorus.eulerCharacteristic()).toBe(0);
    expect(bigTorus.harmonicBasis().harmonic).toHaveLength(2);
});

test("a sphere has no harmonic forms", () => {
    expect(tetrahedron().harmonicBasis().harmonic).toHaveLength(0);
});

test("localizing the harmonic forms of the 2-torus puts a pair of forms around each hole", () => {
    const mesh = twoTorus();
    const { harmonic } = mesh.harmonicBasis();
    const forms = mesh.localizeForms(harmonic);
    // share of the energy of a form on the side x < 0 of the surface, where one of the two holes is
    const leftShare = form => {
        const strength = mesh.strength(form);
        const energy = strength.map((x, v) => x * x * mesh.star0[v]);
        return energy.reduce((sum, x, v) => sum + (mesh.vertices[v][0] < 0 ? x : 0), 0) / energy.reduce((sum, x) => sum + x, 0);
    };

    expect(mesh.eulerCharacteristic()).toBe(-2);
    expect(forms).toHaveLength(4);
    forms.forEach((form, i) => {
        expect(mesh.d1(form).length()).toBeLessThan(1e-5);
        expect(mesh.delta1(form).length()).toBeLessThan(1e-5);
        forms.forEach((other, j) => expect(mesh.dot1(form, other)).toBeCloseTo(i === j ? 1 : 0, 8));
    });
    // ordered along the axis of the holes: two forms on the left hole, then two on the right one
    [0, 1].forEach(i => expect(leftShare(forms[i])).toBeGreaterThan(0.9));
    [2, 3].forEach(i => expect(leftShare(forms[i])).toBeLessThan(0.1));
}, 120000);

test("localizing keeps the forms of a torus orthonormal, closed and coclosed", () => {
    const mesh = torus();
    const forms = mesh.localizeForms(mesh.harmonicBasis().harmonic);

    expect(forms).toHaveLength(2);
    forms.forEach((form, i) => {
        expect(mesh.d1(form).length()).toBeLessThan(1e-3);
        expect(mesh.delta1(form).length()).toBeLessThan(1e-3);
        forms.forEach((other, j) => expect(mesh.dot1(form, other)).toBeCloseTo(i === j ? 1 : 0, 6));
    });
});

test("harmonic forms need a closed surface", () => {
    const open = Mesh.new([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2]]);

    expect(() => open.harmonicBasis()).toThrow("closed surface");
});

test("integrating an exact form recovers the function up to a constant", () => {
    const mesh = torus();
    const f = random(mesh.vertexCount);
    const { theta, residuals } = mesh.integrate(mesh.d0(f), 3);

    theta.forEach((value, i) => expect(value).toBeCloseTo(f.components[i] - f.components[3], 10));
    expect(Math.max(...residuals.map(Math.abs))).toBeLessThan(1e-10);
});

test("a harmonic form of a torus is not exact: some edges outside the tree have a non-zero mismatch", () => {
    const mesh = torus();
    const { harmonic } = mesh.harmonicBasis();
    const { residuals } = mesh.integrate(harmonic[0]);

    expect(Math.max(...residuals.map(Math.abs))).toBeGreaterThan(1e-2);
});

test("strength of a 1-form is its pointwise size and adds up to its energy", () => {
    const mesh = torus();
    const omega = random(mesh.edgeCount);
    const strength = mesh.strength(omega);

    expect(strength.every(x => x >= 0)).toBe(true);
    expect(strength.reduce((sum, x, v) => sum + x * x * mesh.star0[v], 0)).toBeCloseTo(mesh.dot1(omega, omega), 8);
    expect(mesh.strength(omega.scale(3))[0]).toBeCloseTo(3 * strength[0], 10);
});
