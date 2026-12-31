const {vec, smat} = NMath;
const {normalizeVectors, distance} = Utils;
// name -> file of each mesh, smallest first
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

const k = 8;
const normalLength = 0.05;

// mean of n_i . n_j over the neighbors: 1 is consistent, -1 is flipped w.r.t. neighbors
const orientationScores = (field, neighbors) => field.map((normal, i) =>
    neighbors[i].reduce((sum, j) => sum + normal.dot(field[j]), 0) / Math.max(1, neighbors[i].length)
);

// angular synchronization: the leading eigenvector of W_ij = n_i . n_j gives the sign of each normal
const synchronize = (field, pts, neighbors) => {
    const n = pts.length;
    // the shift makes the matrix positive semidefinite, so the power method finds the largest eigenvalue
    const shift = Math.max(...neighbors.map(list => list.length));
    const builder = smat.builder(n, n);
    for (let i = 0; i < n; i++) {
        builder.set(i, i, shift);
        neighbors[i].forEach(j => builder.set(i, j, field[i].dot(field[j])));
    }
    const {eigenvectors} = builder.build().eigen({k: 1, maxIterations: 2000, tolerance: 1e-4});
    const signs = eigenvectors[0].toArray().map(x => (x < 0 ? -1 : 1));
    const flipped = field.map((normal, i) => normal.scale(signs[i]));
    // the global sign is free, so make most normals point away from the center of the cloud
    const outward = flipped.reduce((sum, normal, i) => sum + normal.dot(pts[i]), 0);
    return outward < 0 ? flipped.map(normal => normal.scale(-1)) : flipped;
};

// green: consistent with neighbors, red: inconsistent
const toColors = scores => scores.map(s => {
    const t = (Math.max(-1, Math.min(1, s)) + 1) / 2;
    return [1 - t, t, 0];
});

const build = async name => {
    const {vertices} = await IO.loadMesh(MESHES[name]);
    const pts = normalizeVectors(vertices.map(vertex => vec(...vertex)), {zUp: true});
    const graph = Graph.knn(pts, k, distance);
    // the normal is the eigenvector with the lowest eigenvalue of the neighborhood covariance
    const estimateNormal = id => {
        const neighborhood = [id, ...graph.getNeighbors(id)].map(j => graph.getVertex(j).vertex.toArray());
        const {components} = PCA.new(neighborhood, 3);
        return components[components.length - 1];
    };
    const normals = pts.map((_, i) => estimateNormal(i));
    const neighbors = pts.map((_, i) => graph.getNeighbors(i).map(Number));
    const oriented = synchronize(normals, pts, neighbors);
    const describe = field => {
        const scores = orientationScores(field, neighbors);
        return {
            inconsistent: scores.filter(s => s < 0).length,
            lines: pts.map((p, i) => [p.toArray(), p.add(field[i].scale(normalLength)).toArray()]),
            colors: toColors(scores),
        };
    };
    return {count: pts.length, before: describe(normals), after: describe(oriented)};
};

// A mesh is loaded and computed the first time it is selected.
let mesh = "Bunny";
const shapes = {};
const statusLine = IO.status("", {width: "auto"});
const report = shape => statusLine.set(`${mesh}: ${shape.count} vertices, inconsistent normals before: ${shape.before.inconsistent}, after: ${shape.after.inconsistent}`);
let request = 0;
const selectMesh = async name => {
    const id = ++request;
    mesh = name;
    try {
        if (!shapes[name]) {
            await statusLine.busy(`Estimating the normals of ${name}, the page freezes for a while...`);
            if (id !== request) return; // another mesh was selected meanwhile
            shapes[name] = await build(name);
        }
        if (id !== request) return;
        beforePlot.update(shapes[name].before.lines, {color: shapes[name].before.colors});
        afterPlot.update(shapes[name].after.lines, {color: shapes[name].after.colors});
        beforePlot.render();
        afterPlot.render();
        report(shapes[name]);
    } catch (error) {
        if (id === request) statusLine.error(error);
    }
};
shapes[mesh] = await build(mesh);
report(shapes[mesh]);

const beforePlot = IO.plotLineCloud(shapes[mesh].before.lines, {color: shapes[mesh].before.colors});
const afterPlot = IO.plotLineCloud(shapes[mesh].after.lines, {color: shapes[mesh].after.colors});

const ui = IO.UI(
    IO.select("Mesh:", Object.keys(MESHES), {value: mesh, onChange: selectMesh}),
    statusLine,
    IO.row(beforePlot, afterPlot),
);
ui;
