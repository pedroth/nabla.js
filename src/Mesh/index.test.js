import { expect, test } from "bun:test";
import { readFileSync } from "fs";
import { Mesh } from "./index.js";
import { NMath } from "../NMath/index.js";

const { vec } = NMath;

// mesh of the assets: genus 2 surface (two holes), genus 3 surface
const asset = name => {
    const vertices = [];
    const faces = [];
    readFileSync(new URL(`../../assets/${name}.obj`, import.meta.url), "utf8").split("\n").forEach(line => {
        const [type, ...values] = line.trim().split(/\s+/);
        if (type === "v") vertices.push(values.slice(0, 3).map(Number));
        if (type === "f") faces.push(values.map(x => Number.parseInt(x) - 1));
    });
    return Mesh.new(vertices, faces);
};
const twoTorus = () => asset("2torus");

const tetrahedron = () => Mesh.new(
    [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]],
    [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]]
);

// tetrahedron on the unit sphere, subdivided and projected back to the sphere
const sphere = (levels = 3) => {
    let mesh = Mesh.new(
        [[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]].map(p => vec(...p).normalize().toArray()),
        [[0, 1, 2], [0, 3, 1], [0, 2, 3], [1, 3, 2]]
    );
    for (let level = 0; level < levels; level++) {
        const refined = mesh.subdivide();
        mesh = Mesh.new(refined.vertices.map(p => vec(...p).normalize().toArray()), refined.faces);
    }
    return mesh;
};

// the triangles of a map to the plane have the same orientation if none of them is flipped
const orientations = (uv, faces) => new Set(faces.map(([a, b, c]) =>
    Math.sign((uv[b][0] - uv[a][0]) * (uv[c][1] - uv[a][1]) - (uv[b][1] - uv[a][1]) * (uv[c][0] - uv[a][0]))
));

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

test("spectral parameterization of a sphere gives eigenfunctions of the DEC Laplacian with eigenvalue about 2", () => {
    // the Laplacian eigenvalue of the l = 1 harmonics of the unit sphere is 2
    const mesh = sphere();
    const { eigenvalues, eigenfunctions } = mesh.spectralParam({ k: 2 });
    const mass = (f, g) => f.components.reduce((sum, x, v) => sum + x * g.components[v] * mesh.star0[v], 0);

    eigenfunctions.forEach((f, i) => {
        expect(Math.abs(eigenvalues[i] - 2)).toBeLessThan(0.1);
        // the Rayleigh quotient of delta1 d0 with the operators of the mesh is the eigenvalue
        expect(mass(f, mesh.delta1(mesh.d0(f)))).toBeCloseTo(eigenvalues[i], 6);
        expect(mass(f, vec.fromArray(new Array(mesh.vertexCount).fill(1)))).toBeCloseTo(0, 4);
        eigenfunctions.forEach((g, j) => expect(mass(f, g)).toBeCloseTo(i === j ? 1 : 0, 4));
    });
});

test("spectral parameterization needs a connected mesh and a valid k", () => {
    const twoTetrahedra = Mesh.new(
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [5, 0, 0], [6, 0, 0], [5, 1, 0], [5, 0, 1]],
        [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3], [4, 6, 5], [4, 5, 7], [4, 7, 6], [5, 6, 7]]
    );

    expect(() => twoTetrahedra.spectralParam()).toThrow("connected");
    expect(() => tetrahedron().spectralParam({ k: 0 })).toThrow("k must be");
});

test("cutting a sphere along a tree gives a disk, and its harmonic map has no flipped triangle", () => {
    const mesh = sphere();
    const originalVertices = mesh.vertices.map(p => [...p]);
    const { mesh: disk, origin } = mesh.cut(mesh.treeCut(4));
    const uv = disk.harmonicParam();
    const boundary = new Set(disk.edgeFaces.flatMap((faces, e) => (faces.length === 1 ? disk.edgeVertices[e] : [])));

    expect(mesh.vertices).toEqual(originalVertices);
    expect(disk.eulerCharacteristic()).toBe(1);
    expect(disk.faceCount).toBe(mesh.faceCount);
    expect(disk.vertices).toEqual(origin.map(v => mesh.vertices[v]));
    expect(orientations(uv, disk.faces).size).toBe(1);
    expect(orientations(uv, disk.faces).has(0)).toBe(false);
    uv.forEach((p, v) => {
        if (boundary.has(v)) expect(Math.hypot(...p)).toBeCloseTo(1, 10);
        else expect(Math.hypot(...p)).toBeLessThan(1);
    });
    // harmonic: the weighted sum of the differences with the neighbors, star1 (u_v - u_w), vanishes at the interior vertices
    disk.vertexEdges.forEach((edges, v) => {
        if (boundary.has(v)) return;
        [0, 1].forEach(c => {
            const residual = edges.reduce((sum, e) => sum + disk.star1[e] * (uv[v][c] - uv[disk.edgeVertices[e].find(w => w !== v)][c]), 0);
            expect(Math.abs(residual)).toBeLessThan(1e-6);
        });
    });
});

test("harmonic parameterization needs a disk", () => {
    expect(() => sphere(1).harmonicParam()).toThrow("disk");
    expect(() => torus().harmonicParam()).toThrow("disk");
});

test("circular cut of a torus: the isocurves of its two integral coordinates cut it into a disk", () => {
    const mesh = torus();
    const { coordinates } = mesh.integralCoordinates();
    // the regular grid has the values k / 12 at its vertices: the isocurves must not go through them
    const disk = mesh.circularCut(coordinates, 0.3);
    const uv = disk.harmonicParam();

    expect(coordinates).toHaveLength(2);
    // continuous circle valued functions: the values at the ends of an edge are close on the circle
    coordinates.forEach(coordinate => mesh.edgeVertices.forEach(([a, b]) => {
        const d = Math.abs(coordinate[a] - coordinate[b]);
        expect(Math.min(d, 1 - d)).toBeLessThan(0.3);
    }));
    expect(disk.eulerCharacteristic()).toBe(1);
    expect(disk.faceCount).toBeGreaterThan(mesh.faceCount);
    expect(orientations(uv, disk.faces).size).toBe(1);
    expect(orientations(uv, disk.faces).has(0)).toBe(false);
});

test("circular cut of a genus 3 surface joins the parts that its isocurves separate", () => {
    const mesh = asset("pretzel");
    const disk = mesh.circularCut(mesh.integralCoordinates().coordinates);
    const uv = disk.harmonicParam();

    expect(disk.eulerCharacteristic()).toBe(1);
    expect(orientations(uv, disk.faces).size).toBe(1);
    expect(orientations(uv, disk.faces).has(0)).toBe(false);
}, 120000);

test("circular cut of a genus 0 mesh is a tree cut", () => {
    const mesh = sphere();
    const disk = mesh.circularCut(mesh.integralCoordinates().coordinates);

    expect(disk.eulerCharacteristic()).toBe(1);
    expect(disk.faceCount).toBe(mesh.faceCount);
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
