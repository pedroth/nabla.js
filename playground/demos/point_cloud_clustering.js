const {vec} = NMath;
const {distance} = Utils;

// ---------- parameters ----------
const K = 10;                 // number of clusters
const eigenK = 16;            // size of the spectral embedding
const knnNeighbors = 4;
const sigma = 0.05;
const kmeansIterations = 30;

// ---------- helpers ----------
// Runs k-means for a fixed number of iterations and returns one cluster label per point.
const runKmeans = (data, k, iterations) => {
    const kmeans = Kmeans.new(data, k, {maxIterations: iterations}).fit();
    return data.map(x => kmeans.predictIndex(x));
};

const randomColors = n => NArray.range(n).map(() => [Math.random(), Math.random(), Math.random()]).toArray();
const colorByLabel = (labels, palette) => labels.map(label => palette[label]);

const palette = randomColors(K);
const build = async name => {
    const {vectors: pts} = await IO.loadShape(name);

    // ---------- spectral embedding ----------
    const graph = Graph.knn(pts, knnNeighbors, distance);
    const laplacian = graph.laplacian((i, j) => Math.exp(-i.vertex.sub(j.vertex).squareLength() / sigma));
    const {eigenvectors} = laplacian.eigen({maxFirst: false, k: Math.min(eigenK, pts.length)});
    // point i  ->  [eigenvector_0[i], ..., eigenvector_{eigenK-1}[i]]
    const eigenArrays = eigenvectors.map(e => e.toArray());
    const spectralCoords = pts.map((_, i) => vec(...eigenArrays.map(e => e[i])));

    // ---------- clustering ----------
    return {
        count: pts.length,
        points: pts.map(p => p.toArray()),
        simple: colorByLabel(runKmeans(pts, K, kmeansIterations), palette),
        spectral: colorByLabel(runKmeans(spectralCoords, K, kmeansIterations), palette),
    };
};

// A mesh is loaded and computed the first time it is selected.
let mesh = "Bob";
const statusLine = IO.status("", {width: "auto"});
const shapes = IO.lazy(build, {
    status: statusLine,
    message: name => `Clustering ${name}, the page freezes for a while...`,
    show: (shape, name) => {
        simpleKmeansPlot.update(shape.points, {color: shape.simple});
        spectralKmeansPlot.update(shape.points, {color: shape.spectral});
        simpleKmeansPlot.render();
        spectralKmeansPlot.render();
        return `${name}: ${shape.count} vertices`;
    },
});
const first = await shapes.get(mesh);

// ---------- plots ----------
const simpleKmeansPlot = IO.plotPointCloud(first.points, {color: first.simple});
const spectralKmeansPlot = IO.plotPointCloud(first.points, {color: first.spectral});
shapes.select(mesh);

const ui = IO.UI(
    IO.select("Mesh:", Object.keys(IO.MESHES), {value: mesh, onChange: shapes.select}),
    statusLine,
    IO.row(simpleKmeansPlot, spectralKmeansPlot),
);
ui;
