import { NMath } from "../NMath/index.js";

const { vec, smat } = NMath;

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
     * Smallest eigenvectors of the Laplacian on 1-forms L1 = d0 delta1 + delta2 d1.
     * The harmonic 1-forms are its kernel, so they are the eigenvectors whose eigenvalue is (numerically) zero;
     * their number is not given, it is found as the number of eigenvalues below `harmonicTolerance`.
     *
     * L1 is symmetric for the star1 inner product only. S = star1^1/2 L1 star1^-1/2 = A1^T A1 + A2^T A2, with
     * A1 = star0^-1/2 B1 star1^1/2 and A2 = star2^1/2 B2^T star1^-1/2, is a symmetric matrix with the same eigenvalues,
     * and x = star1^-1/2 y maps its eigenvectors y back to forms.
     *
     * The spectrum of S spans several orders of magnitude, so descending on the Rayleigh quotient does not converge
     * to the kernel. Instead the largest eigenvectors of (S + shift I)^-1 are computed, which are the smallest of S
     * (eigenvalue 1/(lambda + shift)); every product is a solve with smat. The kernel is separated from the rest of
     * the spectrum by a factor (lambda1 + shift) / shift, so few products are needed.
     *
     * @param {Object} options
     * @param {number} [options.count=3] how many of the smallest eigenpairs to compute first; if all of them are harmonic, one more is computed at a time until a non-harmonic eigenvalue confirms that no harmonic form is missing
     * @param {number} [options.shift] below the smallest non-zero eigenvalue, 1 / area of the surface by default
     * @param {number} [options.harmonicTolerance=shift] eigenvalues below this are harmonic
     * @param {number} [options.maxIterations=10] power iterations per eigenvector
     * @param {number} [options.tolerance=1e-5] relative eigenpair residual
     * @param {number} [options.solverIterations=10000] iterations of smat.solve per solve
     * @param {number} [options.solverTolerance=1e-5] relative residual of the solves
     * @param {number} [options.solverMomentum=0.995] momentum of smat.solve, a high value is needed for the stiff system
     * @returns {{eigenvalues: number[], forms: vec[], harmonic: vec[], harmonicEigenvalues: number[]}}
     *   eigenvalues ascending; forms are unit length for the star1 inner product
     */
    ans.harmonicBasis = (options = {}) => {
        const totalArea = area.reduce((sum, a) => sum + a, 0);
        const {
            count = 3,
            shift = 1 / totalArea,
            harmonicTolerance = shift,
            maxIterations = 10,
            tolerance = 1e-5,
            solverIterations = 10000,
            solverTolerance = 1e-5,
            solverMomentum = 0.995,
        } = options;
        // x = star1^-1/2 y maps an eigenvector y of the symmetric matrix back to a form
        const star1InverseSqrt = vec.fromArray(Array.from(star1, x => 1 / Math.sqrt(x)));
        // S = A1^T A1 + A2^T A2 assembled from the contributions of every vertex and every face, the sparse product
        // of smat is too slow for this size
        // A1[v, e] = +-sqrt(star1[e] / star0[v]) and A2^T[e, f] = +-sqrt(star2[f] / star1[e]), with the signs of B1 and B2
        const entries = new Map();
        const accumulate = (i, j, x) => entries.set(i * edgeCount + j, (entries.get(i * edgeCount + j) ?? 0) + x);
        const gram = (edges, weights) => edges.forEach((i, a) => edges.forEach((j, b) => accumulate(i, j, weights[a] * weights[b])));
        for (let v = 0; v < n; v++) {
            gram(vertexEdges[v], vertexEdges[v].map(e => (edgeVertices[e][1] === v ? 1 : -1) * Math.sqrt(star1[e] / star0[v])));
        }
        for (let f = 0; f < m; f++) {
            gram(faceEdges[f], faceEdges[f].map((e, k) => faceSigns[f][k] * Math.sqrt(star2[f] / star1[e])));
        }
        // the Jacobi preconditioner is baked into the matrix: with D the diagonal of S + shift I, the system
        // (S + shift I) x = b becomes K z = D^-1/2 b with K = D^-1/2 (S + shift I) D^-1/2 and x = D^-1/2 z,
        // which is what makes the gradient solver of smat converge
        const scaling = vec.fromArray(Array.from({ length: edgeCount }, (_, e) => 1 / Math.sqrt((entries.get(e * edgeCount + e) ?? 0) + shift)));
        const scaled = smat.builder(edgeCount, edgeCount);
        entries.forEach((x, key) => {
            const i = Math.floor(key / edgeCount);
            const j = key % edgeCount;
            scaled.set(i, j, (x + (i === j ? shift : 0)) * scaling.components[i] * scaling.components[j]);
        });
        const K = scaled.build();
        const solve = b => {
            const rhs = scaling.mul(b);
            const z = K.solve(rhs, { maxIterations: solverIterations, tolerance: solverTolerance * rhs.length(), momentum: solverMomentum });
            return scaling.mul(z);
        };
        // an empty sparse matrix of the right shape that only provides the eigen solver, the inverse is applied matrix free
        const inverse = smat.builder(edgeCount, edgeCount).build();
        // the eigenvectors found so far are removed from the result, so a later call continues with the next ones
        const found = [];
        inverse.prodVec = b => found.reduce((z, { vector }) => z.sub(vector.scale(z.dot(vector))), solve(b));
        // the number of harmonic forms is unknown: keep computing until a non-harmonic eigenvalue shows up
        let batch = Math.min(count, edgeCount);
        while (batch > 0) {
            const { eigenvalues: inverseValues, eigenvectors } = inverse.eigen({
                k: batch,
                maxIterations,
                tolerance: tolerance / shift,
            });
            inverseValues.forEach((value, i) => found.push({ vector: eigenvectors[i], eigenvalue: 1 / value - shift }));
            batch = found.every(({ eigenvalue }) => eigenvalue < harmonicTolerance) ? Math.min(1, edgeCount - found.length) : 0;
        }
        found.sort((a, b) => a.eigenvalue - b.eigenvalue);
        const eigenvalues = found.map(({ eigenvalue }) => eigenvalue);
        const forms = found.map(({ vector }) => vector.mul(star1InverseSqrt));
        const harmonicCount = eigenvalues.filter(value => value < harmonicTolerance).length;
        return {
            eigenvalues,
            forms,
            harmonic: forms.slice(0, harmonicCount),
            harmonicEigenvalues: eigenvalues.slice(0, harmonicCount),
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
     * Circular coordinates from the harmonic 1-forms: the integral of each form, wrapped to [0, 1).
     * @param {Object} options same as harmonicBasis, plus `root`
     */
    ans.circularCoordinates = (options = {}) => {
        const { root = 0, ...basisOptions } = options;
        const { eigenvalues, harmonic } = ans.harmonicBasis(basisOptions);
        const wrap = x => x - Math.floor(x);
        return {
            eigenvalues,
            forms: harmonic,
            coordinates: harmonic.map(form => Float64Array.from(ans.integrate(form, root).theta, wrap)),
        };
    };

    return ans;
};

export { Mesh };
