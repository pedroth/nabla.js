const {smat} = NMath;
const {distance} = Utils;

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
    const {vectors: pts} = await IO.loadShape(name);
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

const statusLine = IO.status("", {width: "auto"});
// filled when the first mesh is ready
const placeholder = [[[0, 0, 0], [0, 0, 0]]];
const beforePlot = IO.plotLineCloud(placeholder);
const afterPlot = IO.plotLineCloud(placeholder);

const show = ({count, before, after}, name) => {
    beforePlot.update(before.lines, {color: before.colors});
    afterPlot.update(after.lines, {color: after.colors});
    beforePlot.render();
    afterPlot.render();
    return `${name}: ${count} vertices, inconsistent normals before: ${before.inconsistent}, after: ${after.inconsistent}`;
};

// A mesh is loaded and computed the first time it is selected.
const shapes = IO.lazy(build, {
    status: statusLine,
    show,
    message: name => `Estimating the normals of ${name}, the page freezes for a while...`,
});
shapes.select("Bunny");

const ui = IO.UI(
    IO.select("Mesh:", Object.keys(IO.MESHES), {value: "Bunny", onChange: shapes.select}),
    statusLine,
    IO.row(beforePlot, afterPlot),
);
ui;
