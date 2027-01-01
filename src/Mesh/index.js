import { NMath } from "../NMath/index.js";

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

    // surface area, the sum of the face areas
    ans.area = () => area.reduce((sum, a) => sum + a, 0);

    const vertexVector = i => vec.fromArray(positions[i]);
    const cross = (u, v) => {
        const [a, b] = [u.components, v.components];
        return vec(a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]);
    };

    /**
     * Signed volume enclosed by the mesh, V = 1/6 sum over faces x_a . (x_b x x_c): the sum of the signed volumes of the
     * tetrahedra between the origin and each face. It does not depend on the origin when the surface is closed, and it is
     * positive when the faces are counterclockwise seen from outside (normals pointing out).
     * @returns {number}
     */
    ans.volume = () => triangles.reduce((sum, [a, b, c]) => sum + vertexVector(a).dot(cross(vertexVector(b), vertexVector(c))) / 6, 0);

    /**
     * Gradient of the signed volume with respect to every vertex: each face adds x_b x x_c / 6 to a, and the cyclic
     * permutations to b and c. On a closed surface it is a third of the area weighted normals of the faces around the vertex.
     * @returns {vec[]} one 3D vector per vertex
     */
    ans.volumeGradient = () => {
        const gradient = Array.from({ length: n }, () => vec.zero(3));
        for (const [a, b, c] of triangles) {
            const [xa, xb, xc] = [vertexVector(a), vertexVector(b), vertexVector(c)];
            gradient[a] = gradient[a].add(cross(xb, xc).scale(1 / 6));
            gradient[b] = gradient[b].add(cross(xc, xa).scale(1 / 6));
            gradient[c] = gradient[c].add(cross(xa, xb).scale(1 / 6));
        }
        return gradient;
    };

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

    // d0: vertex values to edges, d1: edge values to faces
    ans.d0 = f => B1.dotVec(f);
    ans.d1 = omega => B2.dotVec(omega);
    // delta1: edges to vertices, delta2: faces to edges
    ans.delta1 = omega => Delta1.prodVec(omega);
    ans.delta2 = eta => Delta2.prodVec(eta);
    ans.laplacian1Form = omega => ans.d0(ans.delta1(omega)).add(ans.delta2(ans.d1(omega)));

    /**
     * Laplacian on vertices (0-forms) as a symmetric matrix W, from the Dirichlet energy of a function f on the vertices:
     *
     *   E(f) = 1/2 (d0 f)^T star1 (d0 f) = 1/2 f^T B1 star1 B1^T f, so W = B1 star1 B1^T
     *
     * which is the classical weighted graph Laplacian of the edges, with weights w_ij = star1 of the edge ij:
     *
     *   E(f) = 1/2 sum over edges ij of w_ij (f_i - f_j)^2,   (W f)_i = sum over the neighbors j of i of w_ij (f_i - f_j)
     *
     * B1^T takes the differences along the edges, star1 weights them by the geometry and B1 adds them back on the vertices.
     * W is symmetric positive semidefinite and its rows add up to zero; L0 = delta1 d0 = star0^-1 W is the Laplacian
     * as an operator, symmetric for the star0 inner product only.
     * It is built from the edges, as the sparse product of smat would visit every entry.
     * @returns {smat} n x n sparse matrix
     */
    ans.laplacian0Form = () => {
        const builder = smat.builder(n, n);
        const diagonal = new Float64Array(n);
        edgeVertices.forEach(([tail, head], e) => {
            diagonal[tail] += star1[e];
            diagonal[head] += star1[e];
            builder.set(tail, head, -star1[e]);
            builder.set(head, tail, -star1[e]);
        });
        diagonal.forEach((d, v) => builder.set(v, v, d));
        return builder.build();
    };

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
        // S = star0^-1/2 W star0^-1/2, scaling the entries of W
        const S = ans.laplacian0Form().map((x, i, j) => x / Math.sqrt(star0[i] * star0[j]));
        const { eigenvalues, eigenvectors } = S.eigen({ maxFirst: false, k: k + 1, maxIterations, tolerance, momentum });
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
     * @returns {{theta: Float64Array, residuals: Float64Array}} residuals are 0 on tree edges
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
        return { theta, residuals };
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

    return ans;
};

export { Mesh };
