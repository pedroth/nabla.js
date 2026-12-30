const {vec} = NMath;
const {normalizeVectors, clamp, distance} = Utils;

const ROLL = 'Swiss roll with a hole';
const MESHES = {
    Pretzel: '/assets/pretzel.obj',
    'Double torus': '/assets/2torus.obj',
    Bunny: '/assets/bunny.obj',
    Spot: '/assets/spot.obj',
    Rocker: '/assets/rocker.obj',
    Bob: '/assets/bob.obj',
    Pelvis: '/assets/pelvis.obj',
    Tiger: '/assets/tiger.obj',
};
const DATASET = ROLL; // the dataset shown first: ROLL or a key of MESHES, it can be changed in the UI
const MESH_POINTS = 600; // number of vertices of a mesh that are kept, the graph needs n^2 memory and time

const colorOf = x => [clamp(x), 0.1 + 0.8 * Math.sin(Math.PI * x), 1 - clamp(x)];

// 1. Datasets: points in R^3 and a value in [0, 1] for each point, that gives its color.
// The swiss roll has a square hole in the middle of the unrolled sheet.
// The height must be more than half of the length of the roll, otherwise v3 is the second harmonic along the roll and the maps are a curve.
const swissRoll = () => {
    const {x: points, y: values} = IO.loadSwissRollData();
    return {points, values};
};
// A random subset of the vertices of a mesh, z is up and the color is the height.
const meshPoints = async name => {
    const {vertices} = await IO.loadMesh(MESHES[name]);
    const points = vertices
        .map(vertex => ({point: vec(...vertex), key: Math.random()}))
        .sort((a, b) => a.key - b.key)
        .slice(0, MESH_POINTS)
        .map(({point: {components: [x, y, z]}}) => vec(z, x, y));
    return {points, values: null};
};

// 2. Everything that is computed from the points.
const build = ({points, values}) => {
    const pts = normalizeVectors(points);
    const colors = (values ?? pts.map(point => (point.components[2] + 1) / 2)).map(colorOf);

    // k-nearest-neighbor graph (k grows until the graph is connected) and its geodesic distances (Dijkstra).
    let graph;
    for (let k = 6; k < pts.length; k++) {
        graph = Graph.knn(pts, k, distance);
        if (Object.values(graph.distances(0)).every(Number.isFinite)) break;
    }
    const geodesic = graph.distanceMatrix();
    const maxGeodesic = Math.max(...geodesic.map(row => Math.max(...row)));
    // D_ij is the squared geodesic distance, scaled so that the largest one is 1.
    const squaredGeodesic = geodesic.map(row => row.map(d => (d / maxGeodesic) ** 2));

    // Laplacian maps and diffusion maps: the graph Laplacian with gaussian weights, eigenvectors v2 and v3 (v1 is constant).
    const sigma = 0.05;
    const laplacian = graph.laplacian((a, b) => Math.exp(-a.vertex.sub(b.vertex).squareLength() / sigma));
    const {eigenvalues, eigenvectors} = laplacian.eigen({maxFirst: false, k: 3, tolerance: 1e-9, maxIterations: 5000});
    const [v2, v3] = [eigenvectors[1].toArray(), eigenvectors[2].toArray()];
    const spectralScale = 1 / Math.max(...v2.map(Math.abs), ...v3.map(Math.abs));

    const edges = graph.getVertices().flatMap(({id, vertex}) =>
        graph.getNeighbors(id)
            .filter(neighborId => id < Number(neighborId)) // don't add the second undirected edge
            .map(neighborId => [vertex.toArray(), graph.getVertex(neighborId).vertex.toArray()])
    );
    return {
        points: pts.map(point => point.toArray()), colors, edges, squaredGeodesic,
        v2, v3, lambda2: eigenvalues[1], lambda3: eigenvalues[2], spectralScale,
    };
};
const load = async name => build(name === ROLL ? swissRoll() : await meshPoints(name));

let model = await load(DATASET);

// e^{-Lambda t} (v2, v3), the time t = 0 gives the Laplacian maps. The time is a fraction of 3 / lambda3.
let timeFraction = 1 / 3;
const spectralMap = fraction => {
    const {v2, v3, lambda2, lambda3, spectralScale} = model;
    const time = fraction * 3 / lambda3;
    return v2.map((x, i) => [
        spectralScale * Math.exp(-lambda2 * time) * x,
        spectralScale * Math.exp(-lambda3 * time) * v3[i],
    ]);
};

// 3. Stress minimization with gradient descent: L(Y) = 1/n^2 sum_ij (|y_i - y_j|^2 - D_ij)^2, Y in R^{n x 2}.
let mds;
let lossHistory = [];
let learningRate = 30;
let converged = false;
let loading = false;
const resetGradientDescent = () => {
    mds = MetricMDS.new(model.squaredGeodesic, {dim: 2});
    converged = false;
    lossHistory = [Math.log10(mds.loss())];
};
resetGradientDescent();

// 4. Visualization
const SIZE = 380;
const rollPlot = IO.plotPointCloud(model.points, {color: model.colors, radius: 0.015, width: SIZE, height: SIZE});
const rollEdges = rollPlot.addLines(model.edges, {color: [0.25, 0.25, 0.35], radius: 0.002});
const mapOptions = {color: model.colors, radius: 0.02, aspect: 'equal', width: SIZE, height: SIZE};
const laplacianPlot = IO.plotPointCloud(spectralMap(0), mapOptions);
const diffusionPlot = IO.plotPointCloud(spectralMap(timeFraction), mapOptions);
const stressPlot = IO.plotPointCloud(mds.embedding(), mapOptions);
const lossPlot = IO.plotPointCloud([[0, lossHistory[0]]], {color: [1, 1, 1], radius: 0.02, width: SIZE, height: SIZE});
const lossCurve = lossPlot.addLines([[[0, lossHistory[0]], [0, lossHistory[0]]]], {color: [1, 0.4, 0.5], radius: 0.01});

const label = text => {
    const element = document.createElement('div');
    element.style.fontFamily = 'monospace';
    element.textContent = text;
    return element;
};
const lossLabel = label('');
const panel = (title, plot) => ({type: 'canvas', value: () => {
    plot.render();
    const box = document.createElement('div');
    box.style.width = `${SIZE}px`;
    box.append(title instanceof Element ? title : label(title), plot.canvas.DOM);
    return box;
}});

const draw = () => {
    // the curve keeps at most ~150 segments
    const stride = Math.max(1, Math.ceil(lossHistory.length / 150));
    const samples = lossHistory
        .map((loss, i) => [i, loss])
        .filter(([i]) => i % stride === 0 || i === lossHistory.length - 1);
    const last = samples[samples.length - 1];
    lossPlot.update([last]);
    lossCurve.update(samples.length > 1 ? samples.slice(1).map((point, i) => [samples[i], point]) : [[last, last]]);
    lossLabel.textContent = `5. log10 L vs iteration (${last[0]}: ${last[1].toFixed(2)}${converged ? ', done' : ''})`;
    stressPlot.update(mds.embedding());
    stressPlot.render();
    lossPlot.render();
};

const setDataset = async name => {
    loading = true;
    lossLabel.textContent = `Loading ${name}...`;
    await new Promise(resolve => setTimeout(resolve, 20)); // lets the browser paint the label
    model = await load(name);
    resetGradientDescent();
    rollPlot.update(model.points, {color: model.colors});
    rollEdges.update(model.edges);
    laplacianPlot.update(spectralMap(0), {color: model.colors});
    diffusionPlot.update(spectralMap(timeFraction), {color: model.colors});
    stressPlot.update(mds.embedding(), {color: model.colors});
    [rollPlot, laplacianPlot, diffusionPlot].forEach(plot => plot.render());
    loading = false;
    draw();
};

const STEPS_PER_FRAME = 5;
const frame = () => {
    if (loading || converged) return;
    for (let s = 0; s < STEPS_PER_FRAME; s++) {
        const loss = mds.update(learningRate);
        if (!Number.isFinite(loss)) { // the learning rate is too large
            resetGradientDescent();
            break;
        }
        lossHistory.push(Math.log10(loss));
    }
    const [previous, current] = lossHistory.slice(-2);
    converged = lossHistory.length > 1 && Math.abs(previous - current) < 1e-9;
    draw();
};
const simLoop = await IO.loop(frame);
simLoop.play();

const ui = IO.UI(
    IO.row(
        panel('1. X in R^3 (drag to rotate), k-NN', rollPlot),
        panel('2. Laplacian maps (v2, v3)', laplacianPlot),
        panel('3. Diffusion maps e^(-lambda t) (v2, v3)', diffusionPlot),
        panel('4. Stress GD Y (D: squared geodesic)', stressPlot),
        panel(lossLabel, lossPlot),
    ),
    IO.select('Dataset:', [ROLL, ...Object.keys(MESHES)], {value: DATASET, onChange: setDataset}),
    IO.slider('Learning rate (log10):', {
        min: -1,
        max: 2,
        step: 0.05,
        value: Math.log10(learningRate),
        onChange: value => { learningRate = 10 ** value; converged = false; },
    }),
    IO.slider('Diffusion time (fraction of 3 / lambda3):', {
        min: 0,
        max: 1,
        step: 0.01,
        value: timeFraction,
        onChange: value => {
            timeFraction = value;
            diffusionPlot.update(spectralMap(timeFraction));
            diffusionPlot.render();
        },
    }),
    IO.button('Restart gradient descent', resetGradientDescent),
);
ui;
