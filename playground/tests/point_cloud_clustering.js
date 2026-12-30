const {vec} = NMath;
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
    const {vertices} = await IO.loadMesh(MESHES[name]);
    const pts = normalizeVectors(vertices.map(v => vec(...v)), {zUp: true});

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
const shapes = {};
const statusLine = IO.status("", {width: "auto"});
const report = shape => statusLine.set(`${mesh}: ${shape.count} vertices`);
let request = 0;
const selectMesh = async name => {
    const id = ++request;
    mesh = name;
    try {
        if (!shapes[name]) {
            await statusLine.busy(`Clustering ${name}, the page freezes for a while...`);
            if (id !== request) return; // another mesh was selected meanwhile
            shapes[name] = await build(name);
        }
        if (id !== request) return;
        simpleKmeansPlot.update(shapes[name].points, {color: shapes[name].simple});
        spectralKmeansPlot.update(shapes[name].points, {color: shapes[name].spectral});
        simpleKmeansPlot.render();
        spectralKmeansPlot.render();
        report(shapes[name]);
    } catch (error) {
        if (id === request) statusLine.error(error);
    }
};
shapes[mesh] = await build(mesh);
report(shapes[mesh]);

// ---------- plots ----------
const simpleKmeansPlot = IO.plotPointCloud(shapes[mesh].points, {color: shapes[mesh].simple});
const spectralKmeansPlot = IO.plotPointCloud(shapes[mesh].points, {color: shapes[mesh].spectral});

const ui = IO.UI(
    IO.select("Mesh:", Object.keys(MESHES), {value: mesh, onChange: selectMesh}),
    statusLine,
    IO.row(simpleKmeansPlot, spectralKmeansPlot),
);
ui;
