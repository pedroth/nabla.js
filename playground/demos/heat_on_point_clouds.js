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

let mesh = "Bunny";
let sourceRatio = 0; // position of the heat source in the vertex list, from 0 to 1, valid for every mesh
let time = 0;
const statusLine = IO.status("", {width: 1000});
const shapes = {}; // the loaded meshes and their eigenvectors

const loadShape = async name => {
    const {vertices, faces} = await IO.loadMesh(MESHES[name]);
    const pts = normalizeVectors(vertices.map(vertex => vec(...vertex)), {zUp: true});
    const points = pts.map(point => point.toArray());
    const start = performance.now();
    const graph = Graph.knn(pts, 4, distance);
    const sigma = 0.05;
    const laplacian = graph.laplacian((i, j) => Math.exp(-i.vertex.sub(j.vertex).squareLength() / sigma));
    const k = Math.min(128, pts.length);
    const {eigenvalues, eigenvectors} = laplacian.eigen({maxFirst: false, k, maxIterations: 200, tolerance: 1e-2});
    const eigenArrays = eigenvectors.map(eigenvector => eigenvector.toArray());
    console.log(`${name}: ${points.length} vertices, ${faces.length} faces, ${k} eigenvectors in ${Math.round(performance.now() - start)} ms`);
    return {name, points, faces, eigenvalues, eigenArrays};
};

const sourceVertex = shape => Math.round(sourceRatio * (shape.points.length - 1));

// x(t) = U_k exp(-D t) U_k^T e_j, where U_k^T e_j is row j of U_k
const heat = ({points, eigenvalues, eigenArrays}, j, t) => {
    const x = new Array(points.length).fill(0);
    eigenArrays.forEach((u, i) => {
        const coefficient = Math.exp(-eigenvalues[i] * t) * u[j];
        for (let p = 0; p < x.length; p++) x[p] += coefficient * u[p];
    });
    return x;
};

const heatColors = shape => {
    const message = `${shape.name}, t = ${time}, source vertex ${sourceVertex(shape)}`;
    console.log(message);
    statusLine.set(message);
    return toColors(heat(shape, sourceVertex(shape), time));
};

shapes[mesh] = await loadShape(mesh);
const initialColors = heatColors(shapes[mesh]);
const view = IO.plotMesh(shapes[mesh], {color: initialColors});

const updateHeat = () => {
    const shape = shapes[mesh];
    if (!shape) return; // still loading, the current values are used when it ends
    const colors = heatColors(shape);
    view.update(shape, colors);
};

// A mesh is loaded the first time it is selected.
let request = 0;
const selectMesh = async name => {
    const id = ++request;
    mesh = name;
    try {
        if (!shapes[name]) {
            await statusLine.busy(`Loading ${name} and computing the eigenvectors of its graph Laplacian, the page freezes for a while...`);
            if (id !== request) return; // another mesh was selected meanwhile
            shapes[name] = await loadShape(name);
        }
        if (id === request) updateHeat();
    } catch (error) {
        if (id === request) statusLine.error(error);
    }
};

const ui = IO.UI(
    IO.select("Mesh:", Object.keys(MESHES), {value: mesh, onChange: selectMesh}),
    statusLine,
    view,
    IO.slider("Time:", {
        min: 0,
        max: 100,
        step: 1,
        value: time,
        onChange: value => { time = Number(value); updateHeat(); },
    }),
    IO.slider("Heat source:", {
        min: 0,
        max: 1,
        step: 0.0001,
        value: sourceRatio,
        onChange: value => { sourceRatio = Number(value); updateHeat(); },
    }),
);
ui;
