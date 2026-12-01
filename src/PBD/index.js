import { NMath } from "../NMath/index.js";

const { vec } = NMath;

//========================================================================================
/*                                                                                      *
 *                            POSITION BASED DYNAMICS (PBD)                             *
 *                                                                                      */
//========================================================================================

/**
 * Position Based Dynamics with distance (edge length) constraints on a graph.
 *
 * Every graph vertex must have a `vertex` field with its 3D position (an NMath vec or an array).
 * The rest length of each edge is the distance between its endpoints at construction time.
 * The graph is only read, never mutated. Edges are treated as undirected and duplicates (i-j, j-i) are merged.
 *
 * Step (Muller et al. 2007), for a time step dt:
 *   v <- v + dt * externalForcesFn(id, x, v);  p <- x + dt * v
 *   repeat `iterations` times: project every edge to its rest length, then apply collisionResponseFn to every vertex
 *   v <- (p - x) / dt;  x <- p
 *
 * Forces and collisions are defined by the caller. Both functions are read on every step, so they
 * may close over state that changes between steps (a dragged vertex, for example).
 *
 * @param {Graph} graph
 * @param {Object} options
 * @param {number} [options.iterations=10] constraint projection passes per step
 * @param {(id: string, position: number[], velocity: number[]) => number[]|vec|null|undefined} [options.externalForcesFn]
 *   acceleration of a vertex (unit mass) given its id, position and velocity; no force by default
 * @param {(id: string, position: number[]) => number[]|vec|null|undefined} [options.collisionResponseFn]
 *   inequality constraint solved together with the edges: given a vertex id and its predicted position, returns the
 *   position pushed out of the obstacle, or null/undefined when there is no contact; no collisions by default
 * @param {number} [options.damping=0] fraction of the velocity removed per step, in [0, 1)
 */
const PBD = {};

PBD.new = function (graph, options = {}) {
    if (!graph || typeof graph.getVertices !== "function") throw new Error("Graph is required");
    const { iterations = 10, externalForcesFn = () => null, collisionResponseFn = null, damping = 0 } = options;
    if (!Number.isInteger(iterations) || iterations < 0) throw new Error("iterations must be a non-negative integer");
    if (typeof externalForcesFn !== "function") throw new Error("externalForcesFn must be a function");
    if (collisionResponseFn !== null && typeof collisionResponseFn !== "function") {
        throw new Error("collisionResponseFn must be a function");
    }
    if (!(damping >= 0 && damping < 1)) throw new Error("damping must be in [0, 1)");

    const vertices = graph.getVertices();
    const n = vertices.length;
    const ids = vertices.map(({ id }) => String(id));
    const indexOf = new Map(ids.map((id, i) => [id, i]));

    const initial = new Float64Array(3 * n);
    vertices.forEach(({ vertex }, i) => initial.set(toArray3(vertex), 3 * i));
    if (initial.some(value => !Number.isFinite(value))) throw new Error("vertices must have finite 3D positions");

    const x = Float64Array.from(initial); // positions
    const v = new Float64Array(3 * n); // velocities
    const p = new Float64Array(3 * n); // predicted positions

    // undirected edges as flat index pairs plus rest lengths
    const seen = new Set();
    const pairs = [];
    ids.forEach((id, a) => {
        graph.getNeighbors(id).forEach(neighbor => {
            const b = indexOf.get(String(neighbor));
            if (b === undefined || b === a) return;
            const key = a < b ? `${a}_${b}` : `${b}_${a}`;
            if (seen.has(key)) return;
            seen.add(key);
            pairs.push(a, b);
        });
    });
    const m = pairs.length / 2;
    const rest = new Float64Array(m);
    for (let e = 0; e < m; e++) rest[e] = distance(x, pairs[2 * e], pairs[2 * e + 1]);

    const ans = {};

    ans.ids = ids;
    ans.edgeCount = m;

    ans.update = dt => {
        if (!(dt > 0)) return ans;
        for (let i = 0; i < n; i++) {
            const force = externalForcesFn(
                ids[i],
                [x[3 * i], x[3 * i + 1], x[3 * i + 2]],
                [v[3 * i], v[3 * i + 1], v[3 * i + 2]]
            );
            if (force === null || force === undefined) continue;
            const [fx, fy, fz] = toArray3(force);
            v[3 * i] += dt * fx;
            v[3 * i + 1] += dt * fy;
            v[3 * i + 2] += dt * fz;
        }
        for (let k = 0; k < 3 * n; k++) p[k] = x[k] + dt * v[k];
        for (let it = 0; it < iterations; it++) {
            for (let e = 0; e < m; e++) {
                const a = 3 * pairs[2 * e];
                const b = 3 * pairs[2 * e + 1];
                const dx = p[b] - p[a];
                const dy = p[b + 1] - p[a + 1];
                const dz = p[b + 2] - p[a + 2];
                const length = Math.sqrt(dx * dx + dy * dy + dz * dz);
                if (length < 1e-12) continue;
                // both endpoints have the same mass: each one moves half of the error along the edge
                const s = (0.5 * (length - rest[e])) / length;
                p[a] += s * dx;
                p[a + 1] += s * dy;
                p[a + 2] += s * dz;
                p[b] -= s * dx;
                p[b + 1] -= s * dy;
                p[b + 2] -= s * dz;
            }
            if (collisionResponseFn !== null) {
                for (let i = 0; i < n; i++) {
                    const response = collisionResponseFn(ids[i], [p[3 * i], p[3 * i + 1], p[3 * i + 2]]);
                    if (response === null || response === undefined) continue;
                    p.set(toArray3(response), 3 * i);
                }
            }
        }
        const keep = 1 - damping;
        for (let k = 0; k < 3 * n; k++) {
            v[k] = (keep * (p[k] - x[k])) / dt;
            x[k] = p[k];
        }
        return ans;
    };

    // restores the initial positions and zero velocities
    ans.reset = () => {
        x.set(initial);
        v.fill(0);
        return ans;
    };

    ans.getPosition = id => read(x, indexOf, id);
    ans.getVelocity = id => read(v, indexOf, id);

    // positions as [[x, y, z], ...] following the order of `ids`
    ans.getPositions = () => Array.from({ length: n }, (_, i) => [x[3 * i], x[3 * i + 1], x[3 * i + 2]]);

    // relative edge length error |len - rest| / rest and height range, to monitor the simulation
    ans.stats = () => {
        let max = 0;
        let sum = 0;
        let count = 0;
        for (let e = 0; e < m; e++) {
            if (rest[e] < 1e-12) continue; // coincident points have no relative error
            const error = Math.abs(distance(x, pairs[2 * e], pairs[2 * e + 1]) - rest[e]) / rest[e];
            if (error > max) max = error;
            sum += error;
            count++;
        }
        let minZ = Infinity;
        let maxZ = -Infinity;
        for (let k = 2; k < 3 * n; k += 3) {
            if (x[k] < minZ) minZ = x[k];
            if (x[k] > maxZ) maxZ = x[k];
        }
        return { maxEdgeError: max, meanEdgeError: count === 0 ? 0 : sum / count, minZ, maxZ };
    };

    return ans;
};

function toArray3(point) {
    const array = Array.isArray(point) ? point : point.toArray();
    if (array.length !== 3) throw new Error("expected a 3D vector");
    return array;
}

function indexOfVertex(indexOf, id) {
    const i = indexOf.get(String(id));
    if (i === undefined) throw new Error(`Unknown vertex ${id}`);
    return i;
}

function read(buffer, indexOf, id) {
    const i = indexOfVertex(indexOf, id);
    return vec(buffer[3 * i], buffer[3 * i + 1], buffer[3 * i + 2]);
}

function distance(x, i, j) {
    const dx = x[3 * i] - x[3 * j];
    const dy = x[3 * i + 1] - x[3 * j + 1];
    const dz = x[3 * i + 2] - x[3 * j + 2];
    return Math.sqrt(dx * dx + dy * dy + dz * dz);
}

export { PBD };
