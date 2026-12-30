const {vec} = NMath;
const {normalizeVectors} = Utils;
// name -> file of each mesh
const MESHES = {
    "Pretzel": "/assets/pretzel.obj",
    "Double torus": "/assets/2torus.obj",
    "Bunny": "/assets/bunny.obj",
    "Spot": "/assets/spot.obj",
    "Rocker": "/assets/rocker.obj",
    "Bob": "/assets/bob.obj",
    "Pelvis": "/assets/pelvis.obj",
    "Tiger": "/assets/tiger.obj",
};

// The distance comes from an implicit Euler heat step of time t, the graph weights are ~1, so t is measured in graph hops (t ~ h^2 with h a few hops)

// A neighboring pair is on opposite sides of a ridge when the tree path joining them is longer than this fraction of their distance to the source
const DIVERGENCE_FRACTION = 1.8;
// Cut locus points closer to the source than this fraction of the maximum distance are discarded
const NEAR_SOURCE_FRACTION = 0.1;
// Connected groups of candidates smaller than this are treated as noise
const MIN_COMPONENT_SIZE = 4;

// Each vertex points to its steepest lower neighbor, forming an approximate shortest path tree rooted at the source.
// Neighbors whose tree paths to the source only merge far from them lie on opposite sides of the cut locus.
// The result does not depend on visiting order.
const traceCutLocus = (d, source, {neighborIdx, neighborLen}) => {
    const n = d.length;
    const parent = new Int32Array(n).fill(-1);
    const parentLen = new Float64Array(n);
    for (let v = 0; v < n; v++) {
        if (v === source) continue;
        let bestSlope = 0;
        const neighbors = neighborIdx[v];
        for (let k = 0; k < neighbors.length; k++) {
            const u = neighbors[k];
            if (d[u] >= d[v]) continue;
            const length = Math.max(neighborLen[v][k], 1e-12);
            const slope = (d[v] - d[u]) / length;
            if (slope > bestSlope) {
                bestSlope = slope;
                parent[v] = u;
                parentLen[v] = length;
            }
        }
    }
    // A parent always has a strictly lower d, so it is processed before its children
    const order = Array.from({length: n}, (_, i) => i).sort((a, b) => d[a] - d[b] || a - b);
    const depth = new Int32Array(n);
    const cumulative = new Float64Array(n);
    const root = new Int32Array(n);
    const branch = new Int32Array(n);
    for (const v of order) {
        const p = parent[v];
        if (p < 0) {
            root[v] = v;
            branch[v] = v;
            continue;
        }
        root[v] = root[p];
        depth[v] = depth[p] + 1;
        cumulative[v] = cumulative[p] + parentLen[v];
        branch[v] = p === source ? v : branch[p];
    }
    // Length of the tree path between u and v; infinite when they hang from different roots (spurious local minima)
    const treePathLength = (u, v) => {
        if (root[u] !== root[v]) return Infinity;
        let a = u;
        let b = v;
        while (depth[a] > depth[b]) a = parent[a];
        while (depth[b] > depth[a]) b = parent[b];
        while (a !== b) {
            a = parent[a];
            b = parent[b];
        }
        return cumulative[u] + cumulative[v] - 2 * cumulative[a];
    };
    let maxDistance = 0;
    for (let i = 0; i < n; i++) maxDistance = Math.max(maxDistance, d[i]);
    const minDistance = NEAR_SOURCE_FRACTION * maxDistance;
    const flagged = new Uint8Array(n);
    for (let v = 0; v < n; v++) {
        const neighbors = neighborIdx[v];
        for (let k = 0; k < neighbors.length; k++) {
            const u = neighbors[k];
            if (u < v || d[u] < minDistance || d[v] < minDistance) continue;
            const meanDistance = (cumulative[u] + cumulative[v]) / 2;
            if (treePathLength(u, v) > DIVERGENCE_FRACTION * meanDistance) {
                flagged[u] = 1;
                flagged[v] = 1;
            }
        }
    }
    // Keep only connected groups of flagged vertices that are large enough
    const candidates = new Uint8Array(n);
    const seen = new Uint8Array(n);
    for (let start = 0; start < n; start++) {
        if (!flagged[start] || seen[start]) continue;
        const component = [start];
        seen[start] = 1;
        for (let head = 0; head < component.length; head++) {
            for (const w of neighborIdx[component[head]]) {
                if (flagged[w] && !seen[w]) {
                    seen[w] = 1;
                    component.push(w);
                }
            }
        }
        if (component.length >= MIN_COMPONENT_SIZE) component.forEach(v => { candidates[v] = 1; });
    }
    // Tree edges colored by the source branch they belong to
    const segments = [];
    for (let v = 0; v < n; v++) {
        if (parent[v] >= 0) segments.push([parent[v], v, branch[v]]);
    }
    return {candidates, segments};
};

const GREEN = [0, 1, 0];
const RED = [1, 0, 0];
const GREY = [0.5, 0.5, 0.5];
const cutLocusColors = (candidates, sourceIndex) => {
    const colors = Array.from(candidates, flag => (flag ? GREEN : GREY));
    colors[sourceIndex] = RED;
    return colors;
};

const pathColor = id => {
    const hue = (id * 0.618034) % 1;
    const channel = offset => 0.5 + 0.5 * Math.cos(2 * Math.PI * (hue + offset));
    return [channel(0), channel(1 / 3), channel(2 / 3)];
};
const pathLines = (segments, points) => ({
    lines: segments.map(([a, b]) => [points[a], points[b]]),
    colors: segments.map(([, , id]) => pathColor(id)),
});

let mesh = "Bunny";
let sourceRatio = 0; // position of the heat source in the vertex list, from 0 to 1, valid for every mesh
let time = 25;
const statusLine = IO.status("", {width: 1000});
const shapes = {}; // the loaded meshes and their neighbor graphs

const loadShape = async name => {
    const {vertices, faces} = await IO.loadMesh(MESHES[name]);
    const pts = normalizeVectors(vertices.map(vertex => vec(...vertex)), {zUp: true});
    const points = pts.map(point => point.toArray());
    const start = performance.now();
    const heat = HeatMethod.new(pts, {method: "implicit"});
    const neighborIdx = heat.neighbors;
    const neighborLen = neighborIdx.map((neighbors, i) => neighbors.map(j => pts[j].sub(pts[i]).length()));
    console.log(`${name}: ${points.length} vertices, ${faces.length} faces, graph in ${Math.round(performance.now() - start)} ms`);
    return {name, points, faces, heat, neighborIdx, neighborLen};
};

// Cut locus of the selected source, reported in the status line and in the console.
const compute = shape => {
    const source = Math.round(sourceRatio * (shape.points.length - 1));
    const start = performance.now();
    const trace = traceCutLocus(shape.heat.distance(source, {time}), source, shape);
    const message = `${shape.name}, t = ${time}, source vertex ${source}, ${trace.candidates.filter(Boolean).length} cut locus vertices, computed in ${Math.round(performance.now() - start)} ms`;
    console.log(message);
    statusLine.set(message);
    return {colors: cutLocusColors(trace.candidates, source), paths: pathLines(trace.segments, shape.points)};
};

shapes[mesh] = await loadShape(mesh);
const initial = compute(shapes[mesh]);
const view = IO.plotMesh(shapes[mesh], {color: initial.colors});
const pathPlot = IO.plotLineCloud(initial.paths.lines, {color: initial.paths.colors});

const updateGeodesic = () => {
    const shape = shapes[mesh];
    if (!shape) return; // still loading, the current values are used when it ends
    try {
        const {colors, paths} = compute(shape);
        view.update(shape, colors);
        pathPlot.update(paths.lines, {color: paths.colors});
        pathPlot.render();
    } catch (error) {
        statusLine.error(error);
    }
};

// A mesh is loaded the first time it is selected.
let request = 0;
const selectMesh = async name => {
    const id = ++request;
    mesh = name;
    try {
        if (!shapes[name]) {
            await statusLine.busy(`Loading ${name}...`);
            shapes[name] ??= await loadShape(name);
        }
        if (id === request) updateGeodesic();
    } catch (error) {
        if (id === request) statusLine.error(error);
    }
};

const ui = IO.UI(
    IO.select("Mesh:", Object.keys(MESHES), {value: mesh, onChange: selectMesh}),
    statusLine,
    IO.row(view.points, view.surface, pathPlot),
    IO.slider("Time t:", {
        min: 1,
        max: 100,
        step: 1,
        value: time,
        onChange: value => { time = Number(value); updateGeodesic(); },
    }),
    IO.slider("Heat source:", {
        min: 0,
        max: 1,
        step: 0.0001,
        value: sourceRatio,
        onChange: value => { sourceRatio = Number(value); updateGeodesic(); },
    }),
);
ui;
