const {vec} = NMath;
const {normalizeVectors, rescale, heatColor, distance} = Utils;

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

const toColors = values => rescale(values, {flatTolerance: 0.05}).map(heatColor);
const log = message => {
    console.log(message);
    statusLine.set(message);
};

let mesh = "Bunny";
let sourceRatio = 0; // position of the source in the vertex list, from 0 to 1, valid for every mesh
const statusLine = IO.status("", {width: 1000});
const shapes = {}; // the loaded meshes and their eigenvectors

const loadingMessage = name => `Loading ${name} and computing the eigenvectors of its graph Laplacian, the page freezes for a while...`;

const loadShape = async name => {
    const {vertices, faces} = await IO.loadMesh(MESHES[name]);
    const pts = normalizeVectors(vertices.map(vertex => vec(...vertex)), {zUp: true});
    const points = pts.map(point => point.toArray());
    const start = performance.now();
    const graph = Graph.knn(pts, 4, distance);
    const sigma = 0.05;
    const laplacian = graph.laplacian((i, j) => Math.exp(-i.vertex.sub(j.vertex).squareLength() / sigma));
    const k = Math.min(256, pts.length);
    const {eigenvalues, eigenvectors} = laplacian.eigen({maxFirst: false, k, maxIterations: 200, tolerance: 1e-3});
    const eigenArrays = eigenvectors.map(eigenvector => eigenvector.toArray());
    console.log(`${name}: ${points.length} vertices, ${faces.length} faces, ${k} eigenvectors in ${Math.round(performance.now() - start)} ms`);
    return {name, points, faces, eigenvalues, eigenArrays};
};

shapes[mesh] = await loadShape(mesh);
let shape = shapes[mesh]; // the mesh in the plots
const sourceVertex = () => Math.round(sourceRatio * (shape.points.length - 1));
let time = 0;
const PULSE_RADIUS = 0.2; // the wave starts at rest, as a gaussian bump around the source
let projection = {}; // the initial bump on the eigenvectors, kept while the mesh and the source do not change

const initialCoefficients = () => {
    const index = sourceVertex();
    if (projection.shape !== shape || projection.index !== index) {
        const source = shape.points[index];
        const bump = shape.points.map(point =>
            Math.exp(-point.reduce((sum, value, i) => sum + (value - source[i]) ** 2, 0) / (2 * PULSE_RADIUS ** 2)));
        const coefficients = shape.eigenArrays.map(u => u.reduce((sum, value, p) => sum + value * bump[p], 0));
        projection = {shape, index, coefficients};
    }
    return projection.coefficients;
};

// Each mode of the Laplacian oscillates on its own: x(t) = sum_i cos(sqrt(lambda_i) t) c_i u_i, with c = U^T bump
const currentValues = () => {
    const coefficients = initialCoefficients();
    const x = new Array(shape.points.length).fill(0);
    shape.eigenArrays.forEach((u, i) => {
        const omega = Math.sqrt(Math.max(0, shape.eigenvalues[i]));
        const coefficient = Math.cos(omega * time) * coefficients[i];
        for (let p = 0; p < x.length; p++) x[p] += coefficient * u[p];
    });
    return x;
};

const initialColors = toColors(currentValues());
const view = IO.plotMesh(shape, {color: initialColors});

const updatePlot = () => {
    const colors = toColors(currentValues());
    view.update(shape, colors);
};

const updateWave = () => {
    if (shape.name !== mesh) return; // still loading, the current values are used when it ends
    const start = performance.now();
    updatePlot();
    log(`${mesh}, time = ${time}, source vertex ${sourceVertex()}, computed in ${Math.round(performance.now() - start)} ms`);
};

// A mesh is loaded the first time it is selected.
let request = 0;
const selectMesh = async name => {
    const id = ++request;
    mesh = name;
    try {
        if (!shapes[name]) {
            await statusLine.busy(loadingMessage(name));
            if (id !== request) return; // another mesh was selected meanwhile
            shapes[name] = await loadShape(name);
        }
        if (id !== request) return;
        shape = shapes[name];
        updateWave();
    } catch (error) {
        if (id === request) statusLine.error(error);
    }
};

log(`${mesh}, time = ${time}, source vertex ${sourceVertex()}`);

const ui = IO.UI(
    IO.select("Mesh:", Object.keys(MESHES), {value: mesh, onChange: selectMesh}),
    statusLine,
    view,
    IO.slider("Time:", {
        min: 0,
        max: 100,
        step: 0.05,
        value: time,
        onChange: value => { time = Number(value); updateWave(); },
    }),
    IO.slider("Wave source:", {
        min: 0,
        max: 1,
        step: 0.0001,
        value: sourceRatio,
        onChange: value => {
            sourceRatio = Number(value);
            updateWave();
        },
    }),
);
ui;
