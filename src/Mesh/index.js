import { NMath } from "../NMath/index.js";
import { PQueue } from "../PQueue/index.js";

const { vec, mat, smat } = NMath;

//========================================================================================
/*                                                                                      *
 *                      TRIANGLE MESH AND DISCRETE EXTERIOR CALCULUS                    *
 *                                                                                      */
//========================================================================================

/**
 * Triangle mesh with the discrete exterior calculus operators on vertices (0-forms), edges (1-forms) and faces (2-forms).
 *
 * Conventions
 *   - every edge {i, j}, i < j, is oriented from i (tail) to j (head);
 *   - B1 (vertices x edges) is the boundary of an edge, head - tail, and B2 (edges x faces) is the boundary of a face;
 *     B1 B2 = 0 and the derivatives are their transposes, d0 = B1^T and d1 = B2^T, which are applied with dotVec and
 *     never built as matrices;
 *   - the Hodge stars are diagonal, stored as arrays: star0 is the barycentric dual area of a vertex, star1 the length
 *     of the barycentric dual edge over the length of the edge, and star2 the inverse of the face area. All of them are
 *     positive, so the inner products are positive definite;
 *   - the codifferentials are the adjoints of d with respect to those inner products,
 *     delta1 = star0^-1 B1 star1 and delta2 = star1^-1 B2 star2, so L1 = d0 delta1 + delta2 d1 is positive semidefinite.
 *
 * @param {number[][]|vec[]} vertices 3D positions
 * @param {Array<number[]|{vertices: number[]}>} faces triangles as index triples or OBJ faces
 */
const Mesh = {};

Mesh.new = function (vertices, faces) {
    const n = vertices.length;
    const positions = vertices.map(vertex => Array.from(vertex?.toArray?.() ?? vertex));
    if (positions.some(p => p.length !== 3 || p.some(x => !Number.isFinite(x)))) {
        throw new Error("vertices must have finite 3D positions");
    }
    const triangles = faces.map(face => Array.from(face.vertices ?? face));
    if (triangles.some(t => t.length !== 3 || t.some(i => !Number.isInteger(i) || i < 0 || i >= n))) {
        throw new Error("faces must be triangles of valid vertex indices");
    }
    const m = triangles.length;

    // topology: edges, and the maps between vertices, edges and faces
    const edgeIndex = new Map();
    const edgeVertices = []; // [tail, head]
    const vertexEdges = Array.from({ length: n }, () => []);
    const edgeFaces = [];
    const faceEdges = new Array(m);
    const faceSigns = new Array(m); // +1 when the face boundary runs along the edge orientation
    triangles.forEach((triangle, f) => {
        faceEdges[f] = [];
        faceSigns[f] = [];
        for (let k = 0; k < 3; k++) {
            const u = triangle[k];
            const v = triangle[(k + 1) % 3];
            if (u === v) throw new Error("degenerate face");
            const tail = Math.min(u, v);
            const head = Math.max(u, v);
            const key = tail * n + head;
            let e = edgeIndex.get(key);
            if (e === undefined) {
                e = edgeVertices.length;
                edgeIndex.set(key, e);
                edgeVertices.push([tail, head]);
                edgeFaces.push([]);
                vertexEdges[tail].push(e);
                vertexEdges[head].push(e);
            }
            if (edgeFaces[e].length === 2) throw new Error("non-manifold edge");
            edgeFaces[e].push(f);
            faceEdges[f].push(e);
            faceSigns[f].push(u === tail ? 1 : -1);
        }
    });
    const edgeCount = edgeVertices.length;

    // boundary matrices
    const boundary1 = smat.builder(n, edgeCount);
    edgeVertices.forEach(([tail, head], e) => {
        boundary1.set(tail, e, -1);
        boundary1.set(head, e, 1);
    });
    const B1 = boundary1.build();
    const boundary2 = smat.builder(edgeCount, m);
    for (let f = 0; f < m; f++) {
        for (let k = 0; k < 3; k++) boundary2.set(faceEdges[f][k], f, faceSigns[f][k]);
    }
    const B2 = boundary2.build();

    // geometry: Hodge stars
    const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    const norm = a => Math.hypot(a[0], a[1], a[2]);
    const area = new Float64Array(m);
    const centroid = new Array(m);
    triangles.forEach((t, f) => {
        const [a, b, c] = t.map(i => positions[i]);
        const u = sub(b, a);
        const w = sub(c, a);
        area[f] = 0.5 * norm([u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]]);
        centroid[f] = [0, 1, 2].map(d => (a[d] + b[d] + c[d]) / 3);
    });
    const star0 = new Float64Array(n);
    triangles.forEach((t, f) => t.forEach(i => { star0[i] += area[f] / 3; }));
    const star2 = Float64Array.from(area, a => 1 / a);
    const star1 = new Float64Array(edgeCount);
    edgeVertices.forEach(([tail, head], e) => {
        const midpoint = [0, 1, 2].map(d => (positions[tail][d] + positions[head][d]) / 2);
        const dual = edgeFaces[e].reduce((sum, f) => sum + norm(sub(centroid[f], midpoint)), 0);
        star1[e] = dual / norm(sub(positions[head], positions[tail]));
    });
    if (![star0, star1, star2].every(star => star.every(x => Number.isFinite(x) && x > 0))) {
        throw new Error("mesh has degenerate faces or edges");
    }

    // the Hodge stars are baked into the codifferentials, so applying them is a single sparse product
    // delta1 = star0^-1 B1 star1 (edges to vertices) and delta2 = star1^-1 B2 star2 (faces to edges)
    const codifferential1 = smat.builder(n, edgeCount);
    edgeVertices.forEach(([tail, head], e) => {
        codifferential1.set(tail, e, -star1[e] / star0[tail]);
        codifferential1.set(head, e, star1[e] / star0[head]);
    });
    const Delta1 = codifferential1.build();
    const codifferential2 = smat.builder(edgeCount, m);
    for (let f = 0; f < m; f++) {
        for (let k = 0; k < 3; k++) {
            const e = faceEdges[f][k];
            codifferential2.set(e, f, (faceSigns[f][k] * star2[f]) / star1[e]);
        }
    }
    const Delta2 = codifferential2.build();
    const star1Vector = vec.fromArray(star1);

    const ans = {
        vertices: positions,
        faces: triangles,
        vertexCount: n,
        edgeCount,
        faceCount: m,
        edgeVertices,
        faceEdges,
        faceSigns,
        vertexEdges,
        edgeFaces,
        B1,
        B2,
        Delta1,
        Delta2,
        star0,
        star1,
        star2,
    };

    ans.eulerCharacteristic = () => n - edgeCount + m;
    ans.edgeIndex = (i, j) => edgeIndex.get(Math.min(i, j) * n + Math.max(i, j));

    /**
     * Splits each triangle into four, sharing one midpoint per edge.
     * The original mesh is not modified and the new faces retain its winding.
     * @returns {object} A new mesh.
     */
    ans.subdivide = () => {
        const midpoints = edgeVertices.map(([a, b]) =>
            vec.fromArray(positions[a]).add(vec.fromArray(positions[b])).scale(0.5).toArray()
        );
        const refinedFaces = triangles.flatMap(([a, b, c], f) => {
            const [ab, bc, ca] = faceEdges[f].map(e => n + e);
            return [[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]];
        });
        return Mesh.new([...positions, ...midpoints], refinedFaces);
    };

    /**
     * Edges of a tree that reaches the extremities of the mesh: the union of the shortest paths along the edges from one
     * extremity to `count` others, each one the farthest vertex from the extremities chosen before (farthest point sampling).
     * Cutting a closed genus 0 mesh along a tree opens it into a disk, and the longer the tree, the more room the disk has.
     * @param {number} [count=6] number of branches of the tree
     * @returns {number[]} edge indices
     */
    ans.treeCut = (count = 6) => {
        if (!Number.isInteger(count) || count < 1) throw new Error("count must be a positive integer");
        const farthest = distance => distance.reduce((best, d, v) => (d > distance[best] ? v : best), 0);
        const root = farthest(shortestPaths(ans, [0]).distance);
        const { distance: fromRoot, via } = shortestPaths(ans, [root]);
        let nearest = fromRoot;
        const cut = new Set();
        for (let i = 0; i < count; i++) {
            const tip = farthest(nearest);
            for (let v = tip; v !== root;) {
                const e = via[v];
                cut.add(e);
                v = edgeVertices[e][0] === v ? edgeVertices[e][1] : edgeVertices[e][0];
            }
            const { distance } = shortestPaths(ans, [tip]);
            nearest = nearest.map((d, v) => Math.min(d, distance[v]));
        }
        return [...cut];
    };

    /**
     * Cuts the mesh open along some edges: the vertices on the cut are duplicated, one copy for each fan of faces around
     * the vertex that the cut does not separate. The original mesh is not modified.
     * @param {number[]} edges indices of the edges to cut
     * @returns {{mesh: object, origin: number[]}} the cut mesh, and the vertex of the original mesh of each of its vertices
     */
    ans.cut = edges => {
        if (edges.some(e => !Number.isInteger(e) || e < 0 || e >= edgeCount)) throw new Error("invalid edge");
        const cutEdges = new Set(edges);
        // a face corner is a vertex of a face; corners that meet across an edge that is not cut are the same vertex
        const parent = Array.from({ length: 3 * m }, (_, i) => i);
        const find = i => {
            while (parent[i] !== i) i = parent[i] = parent[parent[i]];
            return i;
        };
        const corner = (f, v) => 3 * f + triangles[f].indexOf(v);
        edgeFaces.forEach(([f, g], e) => {
            if (g === undefined || cutEdges.has(e)) return;
            for (const v of edgeVertices[e]) parent[find(corner(f, v))] = find(corner(g, v));
        });
        const ids = new Map();
        const origin = [];
        const cutFaces = triangles.map((triangle, f) => triangle.map((v, k) => {
            const id = find(3 * f + k);
            if (!ids.has(id)) {
                ids.set(id, origin.length);
                origin.push(v);
            }
            return ids.get(id);
        }));
        return { mesh: Mesh.new(origin.map(v => positions[v]), cutFaces), origin };
    };

    /**
     * Harmonic parameterization of a disk: the boundary goes to the unit circle, proportionally to its length, and every
     * other vertex to the average of its neighbors, weighted by star1 (the Laplace equation d0^T star1 d0 u = 0, which is
     * the minimizer of the Dirichlet energy for the boundary). The weights are positive and the boundary is convex, so by
     * Tutte's theorem the map has no flipped triangles.
     * The interior system is symmetric positive definite and is solved with smat.solve.
     *
     * @param {Object} options
     * @param {number} [options.maxIterations=20000] iterations of the solver
     * @param {number} [options.tolerance=1e-8] residual of the solver
     * @param {number} [options.momentum=0.99] momentum of the solver
     * @returns {number[][]} the position [x, y] in the unit disk of every vertex
     */
    ans.harmonicParam = (options = {}) => {
        const { maxIterations = 20000, tolerance = 1e-8, momentum = 0.99 } = options;
        const boundary = [];
        const around = Array.from({ length: n }, () => []);
        edgeFaces.forEach((faces, e) => {
            if (faces.length !== 1) return;
            boundary.push(e);
            edgeVertices[e].forEach(v => around[v].push(e));
        });
        if (n - edgeCount + m !== 1 || boundary.length === 0 || around.some(edges => edges.length !== 0 && edges.length !== 2)) {
            throw new Error("harmonic parameterization needs a disk");
        }
        // walk along the boundary loop and accumulate its length
        const start = edgeVertices[boundary[0]][0];
        const loop = [start];
        const arc = [0];
        let previous = -1;
        for (let v = start; ;) {
            const e = around[v].find(edge => edge !== previous);
            const next = edgeVertices[e][0] === v ? edgeVertices[e][1] : edgeVertices[e][0];
            if (next === start) {
                arc.push(arc.at(-1) + Math.hypot(...positions[v].map((x, d) => x - positions[start][d])));
                break;
            }
            loop.push(next);
            arc.push(arc.at(-1) + Math.hypot(...positions[v].map((x, d) => x - positions[next][d])));
            previous = e;
            v = next;
        }
        if (loop.length !== boundary.length) throw new Error("harmonic parameterization needs a disk");
        const uv = Array.from({ length: n }, () => [0, 0]);
        loop.forEach((v, i) => {
            const angle = (2 * Math.PI * arc[i]) / arc.at(-1);
            uv[v] = [Math.cos(angle), Math.sin(angle)];
        });
        // the interior vertices are the unknowns: sum over edges of star1 (u_v - u_w) = 0 with the boundary values moved to the right
        const slot = new Int32Array(n).fill(-1);
        let unknowns = 0;
        for (let v = 0; v < n; v++) if (around[v].length === 0) slot[v] = unknowns++;
        const stiffness = smat.builder(unknowns, unknowns);
        const diagonal = new Float64Array(unknowns);
        const rhs = [new Float64Array(unknowns), new Float64Array(unknowns)];
        edgeVertices.forEach(([a, b], e) => {
            const w = star1[e];
            [[a, b], [b, a]].forEach(([v, other]) => {
                if (slot[v] < 0) return;
                diagonal[slot[v]] += w;
                if (slot[other] >= 0) stiffness.set(slot[v], slot[other], -w);
                else rhs.forEach((r, c) => { r[slot[v]] += w * uv[other][c]; });
            });
        });
        diagonal.forEach((d, i) => stiffness.set(i, i, d));
        const K = stiffness.build();
        const [x, y] = rhs.map(r => K.solve(vec.fromArray(Array.from(r)), { maxIterations, tolerance, momentum }).components);
        for (let v = 0; v < n; v++) if (slot[v] >= 0) uv[v] = [x[slot[v]], y[slot[v]]];
        return uv;
    };

    // d0: vertex values to edges, d1: edge values to faces
    ans.d0 = f => B1.dotVec(f);
    ans.d1 = omega => B2.dotVec(omega);
    // delta1: edges to vertices, delta2: faces to edges
    ans.delta1 = omega => Delta1.prodVec(omega);
    ans.delta2 = eta => Delta2.prodVec(eta);
    ans.laplacian1Form = omega => ans.d0(ans.delta1(omega)).add(ans.delta2(ans.d1(omega)));

    // inner product of two 1-forms
    ans.dot1 = (a, b) => a.mul(star1Vector).dot(b);

    // pointwise size |omega| of a 1-form at every vertex: the square root of its energy density,
    // half of star1 omega^2 of each incident edge over the dual area of the vertex
    ans.strength = omega => {
        const density = new Float64Array(n);
        edgeVertices.forEach(([tail, head], e) => {
            const energy = 0.5 * star1[e] * omega.components[e] ** 2;
            density[tail] += energy;
            density[head] += energy;
        });
        return density.map((x, v) => Math.sqrt(x / star0[v]));
    };

    /**
     * Spectral parameterization: the lowest eigenfunctions of the Laplacian on vertices L0 = delta1 d0 = star0^-1 B1 star1 B1^T,
     * without the constant one, so that vertex i gets the coordinates (f_1[i], ..., f_k[i]).
     * L0 is symmetric for the star0 inner product only. S = star0^1/2 L0 star0^-1/2 = A^T A, with A = star1^1/2 B1^T star0^-1/2,
     * has the same eigenvalues, and f = star0^-1/2 y maps its eigenvectors y back to functions on the vertices.
     * The lowest k + 1 eigenvectors of S are found with smat.eigen, the first one is the constant function (eigenvalue 0,
     * the mesh must be connected) and is dropped. The functions are orthonormal for the star0 inner product.
     *
     * @param {Object} options
     * @param {number} [options.k=2] number of non constant eigenfunctions
     * @param {number} [options.maxIterations=30000] iterations per eigenvector
     * @param {number} [options.tolerance=1e-9] eigenpair residual
     * @param {number} [options.momentum=0.99] momentum of the descent
     * @returns {{eigenvalues: number[], eigenfunctions: vec[]}} the eigenvalues in increasing order and their eigenfunctions
     */
    ans.spectralParam = (options = {}) => {
        const { k = 2, maxIterations = 30000, tolerance = 1e-9, momentum = 0.99 } = options;
        if (!Number.isInteger(k) || k < 1 || k + 1 > n) throw new Error("k must be an integer between 1 and the number of vertices - 1");
        const reached = new Uint8Array(n);
        const stack = [0];
        reached[0] = 1;
        while (stack.length > 0) {
            for (const e of vertexEdges[stack.pop()]) {
                for (const w of edgeVertices[e]) {
                    if (!reached[w]) {
                        reached[w] = 1;
                        stack.push(w);
                    }
                }
            }
        }
        if (reached.some(x => !x)) throw new Error("spectral parameterization needs a connected mesh");
        // entries of S: an edge adds star1 / star0 to the diagonal of its end points and -star1 / sqrt(star0 star0) between them
        const stiffness = smat.builder(n, n);
        const diagonal = new Float64Array(n);
        edgeVertices.forEach(([tail, head], e) => {
            const w = star1[e] / Math.sqrt(star0[tail] * star0[head]);
            diagonal[tail] += star1[e] / star0[tail];
            diagonal[head] += star1[e] / star0[head];
            stiffness.set(tail, head, -w);
            stiffness.set(head, tail, -w);
        });
        diagonal.forEach((d, v) => stiffness.set(v, v, d));
        const { eigenvalues, eigenvectors } = stiffness.build().eigen({ maxFirst: false, k: k + 1, maxIterations, tolerance, momentum });
        const star0InverseSqrt = vec.fromArray(Array.from(star0, x => 1 / Math.sqrt(x)));
        return {
            eigenvalues: eigenvalues.slice(1),
            eigenfunctions: eigenvectors.slice(1).map(y => y.mul(star0InverseSqrt)),
        };
    };

    /**
     * Harmonic 1-forms: the kernel of the Laplacian on 1-forms L1 = d0 delta1 + delta2 d1, that is the eigenvectors
     * with the lowest eigenvalue (zero). Their number is twice the genus: chi = 2 - 2g, so there are 2 - chi of them.
     * That holds for a closed connected orientable surface, anything else throws.
     *
     * L1 is symmetric for the star1 inner product only. S = star1^1/2 L1 star1^-1/2 = A1^T A1 + A2^T A2, with
     * A1 = star0^-1/2 B1 star1^1/2 and A2 = star2^1/2 B2^T star1^-1/2, is a symmetric matrix with the same eigenvalues,
     * and x = star1^-1/2 y maps its eigenvectors y back to forms.
     * The lowest eigenvectors of S are found with smat.eigen. S is badly conditioned, so it is scaled by the inverse
     * square root of its diagonal on both sides, K = D S D: S y = 0 exactly when K z = 0 with y = D z, so the kernel is
     * the same and the descent converges. The kernel vectors are orthonormalized for the star1 inner product.
     *
     * @param {Object} options
     * @param {number} [options.maxIterations=30000] iterations per eigenvector
     * @param {number} [options.tolerance=1e-9] eigenpair residual
     * @param {number} [options.momentum=0.99] momentum of the descent
     * @returns {{eigenvalues: number[], harmonic: vec[]}} the Rayleigh quotient (about zero) of each harmonic form,
     *   and the forms, which are orthonormal for the star1 inner product
     */
    ans.harmonicBasis = (options = {}) => {
        const { maxIterations = 30000, tolerance = 1e-9, momentum = 0.99 } = options;
        if (edgeFaces.some(faces => faces.length !== 2)) throw new Error("harmonic forms need a closed surface");
        const count = Math.max(0, 2 - ans.eulerCharacteristic());
        if (count === 0) return { eigenvalues: [], harmonic: [] };
        // S assembled from the contribution of every vertex (A1^T A1) and every face (A2 A2^T), the sparse product of
        // smat is too slow for this size
        const entries = new Map();
        const gram = (edges, weights) => edges.forEach((i, a) => edges.forEach((j, b) => {
            entries.set(i * edgeCount + j, (entries.get(i * edgeCount + j) ?? 0) + weights[a] * weights[b]);
        }));
        for (let v = 0; v < n; v++) {
            gram(vertexEdges[v], vertexEdges[v].map(e => (edgeVertices[e][1] === v ? 1 : -1) * Math.sqrt(star1[e] / star0[v])));
        }
        for (let f = 0; f < m; f++) {
            gram(faceEdges[f], faceEdges[f].map((e, k) => faceSigns[f][k] * Math.sqrt(star2[f] / star1[e])));
        }
        const scaling = vec.fromArray(Array.from({ length: edgeCount }, (_, e) => 1 / Math.sqrt(entries.get(e * edgeCount + e))));
        const scaled = smat.builder(edgeCount, edgeCount);
        entries.forEach((x, key) => {
            const i = Math.floor(key / edgeCount);
            const j = key % edgeCount;
            scaled.set(i, j, x * scaling.components[i] * scaling.components[j]);
        });
        const { eigenvectors } = scaled.build().eigen({ maxFirst: false, k: count, maxIterations, tolerance, momentum });
        // y = D z is a kernel vector of S, Gram-Schmidt makes the basis orthonormal, and x = star1^-1/2 y is the form
        const star1InverseSqrt = vec.fromArray(Array.from(star1, x => 1 / Math.sqrt(x)));
        const kernel = [];
        eigenvectors.forEach(z => {
            const y = kernel.reduce((sum, other) => sum.sub(other.scale(other.dot(sum))), z.mul(scaling));
            kernel.push(y.normalize());
        });
        const harmonic = kernel.map(y => y.mul(star1InverseSqrt));
        return {
            eigenvalues: harmonic.map(form => ans.dot1(ans.laplacian1Form(form), form)),
            harmonic,
        };
    };

    /**
     * Integrates a closed 1-form over a spanning tree of the mesh edges (breadth first from `root`):
     * theta(head) = theta(tail) + omega(edge) along tree edges.
     * A harmonic form has non-zero periods around the handles, so the values are only defined modulo the periods and
     * the edges outside the tree report the mismatch (`residuals`, zero where the form is exact along the cycle).
     * @returns {{theta: Float64Array, residuals: Float64Array, tree: Uint8Array}} residuals are 0 on tree edges, and tree
     *   marks the edges of the spanning tree
     */
    ans.integrate = (omega, root = 0) => {
        const theta = new Float64Array(n);
        const visited = new Uint8Array(n);
        const inTree = new Uint8Array(edgeCount);
        const queue = [root];
        visited[root] = 1;
        for (let head = 0; head < queue.length; head++) {
            const v = queue[head];
            for (const e of vertexEdges[v]) {
                const [tail, tip] = edgeVertices[e];
                const w = tail === v ? tip : tail;
                if (visited[w]) continue;
                visited[w] = 1;
                inTree[e] = 1;
                theta[w] = theta[v] + (tail === v ? 1 : -1) * omega.components[e];
                queue.push(w);
            }
        }
        const residuals = new Float64Array(edgeCount);
        for (let e = 0; e < edgeCount; e++) {
            if (inTree[e]) continue;
            const [tail, tip] = edgeVertices[e];
            residuals[e] = theta[tail] + omega.components[e] - theta[tip];
        }
        return { theta, residuals, tree: inTree };
    };

    /**
     * Rotates the harmonic forms among themselves so that each one lives around one handle.
     * The eigen solver returns an arbitrary orthonormal basis of the harmonic forms, in which every form is a mix of all
     * the handles. A rotation keeps the forms harmonic and orthonormal, and the one that is wanted is the one that
     * diagonalizes the energy weighted by a function f that changes between the handles: with
     * Q[j, k] = sum over edges of star1 f omega_j omega_k (the matrix of f projected on the harmonic forms), the
     * eigenvectors of the small symmetric matrix Q are combinations of the forms whose energy is concentrated around
     * a single value of f, as the eigenvectors of a projected position operator are. The two forms of a handle (around
     * the hole and through it) share their location, so each handle gives a pair with similar eigenvalues.
     * @param {vec[]} forms orthonormal harmonic forms
     * @param {Object} options
     * @param {number[]|Float64Array} [options.f] a value for every vertex, by default the coordinate along the longest
     *   principal axis of the vertices, which separates the handles when they are spread along it
     * @returns {vec[]} the rotated forms, ordered by the value of f around which they live (increasing)
     */
    ans.localizeForms = (forms, options = {}) => {
        const h = forms.length;
        if (h < 2) return forms;
        let { f } = options;
        if (!f) {
            const mean = [0, 1, 2].map(d => positions.reduce((sum, p) => sum + p[d], 0) / n);
            const covariance = mat(
                [0, 1, 2].flatMap(a => [0, 1, 2].map(b => positions.reduce((sum, p) => sum + (p[a] - mean[a]) * (p[b] - mean[b]), 0) / n)),
                [3, 3]
            );
            // principal axis of the vertices positions
            const axis = covariance.eigen({ k: 1 }).eigenvectors[0].components;
            // project the vertices onto the principal axis to get f
            f = positions.map(p => p.reduce((sum, x, d) => sum + (x - mean[d]) * axis[d], 0));
        }
        // f on the edges, shifted to be non negative so that Q is positive semidefinite
        const onEdges = edgeVertices.map(([tail, head]) => (f[tail] + f[head]) / 2);
        const lowest = Math.min(...onEdges);
        const Q = forms.flatMap(a => forms.map(b => onEdges.reduce((sum, x, e) => sum + star1[e] * (x - lowest) * a.components[e] * b.components[e], 0)));
        const { eigenvalues, eigenvectors } = mat(Q, [h, h]).eigen({ k: h, maxIterations: 10000, tolerance: 1e-12 });
        const order = eigenvalues.map((_, i) => i).sort((i, j) => eigenvalues[i] - eigenvalues[j]);
        return order.map(i => forms.reduce((sum, form, j) => sum.add(form.scale(eigenvectors[i].components[j])), vec.zero(edgeCount)));
    };

    /**
     * Circular coordinates from the harmonic 1-forms, localized around the handles: the integral of each form, wrapped to [0, 1).
     * @param {Object} options same as harmonicBasis, plus `root`
     */
    ans.circularCoordinates = (options = {}) => {
        const { root = 0, ...basisOptions } = options;
        const { eigenvalues, harmonic } = ans.harmonicBasis(basisOptions);
        const forms = ans.localizeForms(harmonic);
        const wrap = x => x;
        return {
            eigenvalues,
            forms,
            coordinates: forms.map(form => Float64Array.from(ans.integrate(form, root).theta, wrap)),
        };
    };

    /**
     * Circle valued coordinates with integer periods, from the harmonic 1-forms: 2g functions (g is the genus) with values in
     * [0, 1) that are continuous on the mesh, and that go once around the circle along the loop of one handle and not at all
     * along the others. The harmonic forms have arbitrary real periods, so their integrals are multivalued: the loops of the
     * generators, the edges that are in neither a spanning tree of the vertices nor a spanning tree of the faces (tree-cotree),
     * give the periods P[j][k] of the form j around the loop k, and the forms with the periods P^-1 P = identity are
     * integrated instead.
     * @param {Object} options same as harmonicBasis
     * @returns {{coordinates: Float64Array[]}} a value in [0, 1) for every vertex, for each coordinate (none if the genus is 0)
     */
    ans.integralCoordinates = (options = {}) => {
        const { harmonic } = ans.harmonicBasis(options);
        if (harmonic.length === 0) return { coordinates: [] };
        const integrals = harmonic.map(form => ans.integrate(form));
        const { tree } = integrals[0];
        const reached = new Uint8Array(m);
        const inCotree = new Uint8Array(edgeCount);
        const stack = [0];
        reached[0] = 1;
        while (stack.length > 0) {
            for (const e of faceEdges[stack.pop()]) {
                if (tree[e]) continue;
                for (const g of edgeFaces[e]) {
                    if (reached[g]) continue;
                    reached[g] = 1;
                    inCotree[e] = 1;
                    stack.push(g);
                }
            }
        }
        const generators = [];
        for (let e = 0; e < edgeCount; e++) if (!tree[e] && !inCotree[e]) generators.push(e);
        if (generators.length !== harmonic.length) throw new Error("the loops of the handles were not found");
        const periods = integrals.map(({ residuals }) => generators.map(e => residuals[e]));
        const combinations = invert(periods);
        return {
            coordinates: combinations.map(row => Float64Array.from(
                integrals[0].theta,
                (_, v) => wrap(row.reduce((sum, c, j) => sum + c * integrals[j].theta[v], 0))
            )),
        };
    };

    /**
     * Cuts a closed mesh into a disk. A genus 0 mesh is cut along a tree (treeCut). Otherwise the mesh is cut along an
     * isocurve of every circle valued coordinate, that goes around one handle and splits the triangles that it crosses
     * (new vertices on the edges, new edges across the triangles). The isocurves can separate the mesh into parts, which are
     * planar since no loop in a part goes around a handle: they are kept joined along a spanning tree of single edges of the
     * curves. The surface that is left is a genus 0 surface, with a hole for every handle, and the holes are joined by
     * cutting along the shortest paths between them.
     * @param {Float64Array[]} coordinates see integralCoordinates
     * @param {number} [offset=0.5] value in [0, 1) of the coordinates along the isocurves, it must not be the value at a
     *   vertex (a regular grid has the values k / n, for example)
     * @returns {object} the disk mesh
     */
    ans.circularCut = (coordinates, offset = 0.5) => {
        if (coordinates.length === 0) return ans.cut(ans.treeCut()).mesh;
        if (coordinates.some(values => values.length !== n)) throw new Error("a coordinate needs a value for each vertex");
        let mesh = ans;
        let values = coordinates.map(coordinate => Array.from(coordinate));
        let curve = [];
        for (let i = 0; i < coordinates.length; i++) {
            ({ mesh, values, curve } = splitAlongIsocurve(mesh, values, i, offset, curve));
        }
        const cut = new Set(curve.map(([u, v]) => mesh.edgeIndex(u, v)));
        // the faces that are glued across the edges that are not cut are the parts, and the cut edges that join two parts
        // in a spanning tree of the parts are not cut
        const parent = Array.from({ length: mesh.faceCount }, (_, f) => f);
        const find = f => {
            while (parent[f] !== f) f = parent[f] = parent[parent[f]];
            return f;
        };
        mesh.edgeFaces.forEach(([f, g], e) => {
            if (!cut.has(e)) parent[find(f)] = find(g);
        });
        cut.forEach(e => {
            const [f, g] = mesh.edgeFaces[e];
            if (find(f) === find(g)) return;
            parent[find(f)] = find(g);
            cut.delete(e);
        });
        return joinBoundaries(mesh.cut([...cut]).mesh);
    };

    return ans;
};

const wrap = x => x - Math.floor(x);

// Gauss-Jordan elimination with partial pivoting
function invert(matrix) {
    const size = matrix.length;
    const rows = matrix.map((row, i) => [...row, ...row.map((_, j) => (i === j ? 1 : 0))]);
    for (let c = 0; c < size; c++) {
        const pivot = rows.reduce((best, row, r) => (r >= c && Math.abs(row[c]) > Math.abs(rows[best][c]) ? r : best), c);
        if (Math.abs(rows[pivot][c]) < 1e-12) throw new Error("singular matrix");
        [rows[c], rows[pivot]] = [rows[pivot], rows[c]];
        rows[c] = rows[c].map(x => x / rows[c][c]);
        rows.forEach((row, r) => {
            if (r !== c) rows[r] = row.map((x, j) => x - row[c] * rows[c][j]);
        });
    }
    return rows.map(row => row.slice(size));
}

// distance along the edges from a set of vertices, and the last edge of the shortest path that reaches each vertex
function shortestPaths(mesh, sources) {
    const { vertices, vertexCount, edgeVertices, vertexEdges } = mesh;
    const length = edgeVertices.map(([a, b]) => Math.hypot(...vertices[a].map((x, d) => x - vertices[b][d])));
    const distance = new Float64Array(vertexCount).fill(Infinity);
    const via = new Int32Array(vertexCount).fill(-1);
    const queue = new PQueue((a, b) => a.distance - b.distance);
    sources.forEach(source => {
        distance[source] = 0;
        queue.push({ vertex: source, distance: 0 });
    });
    while (queue.size() > 0) {
        const { vertex, distance: d } = queue.pop();
        if (d > distance[vertex]) continue;
        for (const e of vertexEdges[vertex]) {
            const next = edgeVertices[e][0] === vertex ? edgeVertices[e][1] : edgeVertices[e][0];
            if (d + length[e] < distance[next]) {
                distance[next] = d + length[e];
                via[next] = e;
                queue.push({ vertex: next, distance: distance[next] });
            }
        }
    }
    return { distance, via };
}

// Splits the triangles that the isocurve `offset` of the circle valued coordinate `index` crosses. Every coordinate in
// `values` (one value in [0, 1) per vertex) is carried to the new vertices. Along an edge, the coordinate changes by the
// shortest way around the circle, which is the change of the 1-form when the edges are short enough.
// `curve` are the edges {u, v} of the isocurves that were split before, they are split too if this isocurve crosses them,
// and the new edges across the triangles are added to them.
function splitAlongIsocurve(mesh, values, index, offset, curve) {
    const positions = mesh.vertices.map(p => [...p]);
    const attributes = values.map(value => [...value]);
    const around = x => wrap(x + 0.5) - 0.5;
    const key = (u, v) => Math.min(u, v) * 2 ** 26 + Math.max(u, v);
    const created = new Map();
    // the new vertex where the isocurve crosses the edge {u, v}, u < v, or -1
    const crossing = (u, v) => {
        if (created.has(key(u, v))) return created.get(key(u, v));
        const delta = around(attributes[index][v] - attributes[index][u]);
        const start = wrap(attributes[index][u] - offset);
        const end = start + delta;
        let vertex = -1;
        if (end >= 1 || end < 0) {
            const t = (end >= 1 ? 1 - start : start) / Math.abs(delta);
            if (t < 1e-9 || t > 1 - 1e-9) throw new Error("the isocurve goes through a vertex, use another offset");
            vertex = positions.length;
            positions.push(positions[u].map((x, d) => x + t * (positions[v][d] - x)));
            attributes.forEach((attribute, j) => {
                attribute.push(j === index ? offset : wrap(attribute[u] + t * around(attribute[v] - attribute[u])));
            });
        }
        created.set(key(u, v), vertex);
        return vertex;
    };
    const faces = [];
    const across = [];
    for (const triangle of mesh.faces) {
        // points[k] is on the edge from triangle[k] to the next corner
        const points = triangle.map((u, k) => {
            const v = triangle[(k + 1) % 3];
            return crossing(Math.min(u, v), Math.max(u, v));
        });
        const crossed = points.filter(p => p >= 0).length;
        if (crossed === 0) faces.push(triangle);
        else if (crossed === 2) {
            // w is the corner between the two crossed edges: the isocurve cuts it off from the edge from a to b
            const k = points.findIndex(p => p < 0);
            const [a, b, w] = [triangle[k], triangle[(k + 1) % 3], triangle[(k + 2) % 3]];
            const [onWA, onBW] = [points[(k + 2) % 3], points[(k + 1) % 3]];
            faces.push([w, onWA, onBW], [onWA, a, b], [onWA, b, onBW]);
            across.push([onWA, onBW]);
        } else {
            throw new Error("the coordinates are not continuous: the isocurve crosses a triangle in one or three edges");
        }
    }
    const split = curve.flatMap(([u, v]) => {
        const p = created.get(key(u, v)) ?? -1;
        return p >= 0 ? [[u, p], [p, v]] : [[u, v]];
    });
    return { mesh: Mesh.new(positions, faces), values: attributes, curve: [...split, ...across] };
}

// Joins the boundary loops of a mesh into one, cutting along the shortest path from the first loop to the closest other loop
function joinBoundaries(mesh) {
    for (; ;) {
        const parent = Array.from({ length: mesh.vertexCount }, (_, v) => v);
        const find = v => {
            while (parent[v] !== v) v = parent[v] = parent[parent[v]];
            return v;
        };
        const boundary = mesh.edgeFaces.flatMap((faces, e) => (faces.length === 1 ? [e] : []));
        boundary.forEach(e => {
            const [a, b] = mesh.edgeVertices[e];
            parent[find(a)] = find(b);
        });
        const onBoundary = [...new Set(boundary.flatMap(e => mesh.edgeVertices[e]))];
        const first = find(onBoundary[0] ?? 0);
        const others = onBoundary.filter(v => find(v) !== first);
        if (others.length === 0) return mesh;
        const { distance, via } = shortestPaths(mesh, onBoundary.filter(v => find(v) === first));
        const target = others.reduce((best, v) => (distance[v] < distance[best] ? v : best));
        const path = [];
        for (let v = target; distance[v] > 0;) {
            const e = via[v];
            path.push(e);
            v = mesh.edgeVertices[e][0] === v ? mesh.edgeVertices[e][1] : mesh.edgeVertices[e][0];
        }
        mesh = mesh.cut(path).mesh;
    }
}

export { Mesh };
