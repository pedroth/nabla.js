const {vec} = NMath;
const {normalizeVectors, rescale, distance} = Utils;
// name -> file of each mesh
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

// linear interpolation in rgb between blue (min) and red (max)
const blue = [0, 0, 1];
const red = [1, 0, 0];
const toColors = values => rescale(values).map(x => blue.map((b, k) => (1 - x) * b + x * red[k]));

let mesh = 'Bunny';
const statusLine = IO.status('', {width: 1000});
const shapes = {}; // the loaded meshes and their graph Laplacians

const loadShape = async name => {
    const {vertices, faces} = await IO.loadMesh(MESHES[name]);
    const pts = normalizeVectors(vertices.map(vertex => vec(...vertex)), {zUp: true});
    const points = pts.map(point => point.toArray());
    const start = performance.now();
    const graph = Graph.knn(pts, 4, distance);
    const weight = (i, j) => Math.exp(-i.vertex.sub(j.vertex).squareLength() / 0.05);
    const laplacian = graph.laplacian(weight);
    console.log(`${name}: ${points.length} vertices, ${faces.length} faces, graph in ${Math.round(performance.now() - start)} ms`);
    return {name, points, faces, laplacian};
};

// Poisson equation on the graph: L x = e_I - e_J (rhs sums to zero, so the singular system is solvable)
const solvePoisson = ({points, laplacian}, I, J) => {
    const rhs = vec.e(points.length, I).sub(vec.e(points.length, J));
    return laplacian.solve(rhs, {maxIterations: 5000, tolerance: 1e-8}).toArray();
};

// solves for a random pair of vertices, reported in the status line and in the console
const sample = shape => {
    const randomIndex = () => Math.floor(Math.random() * shape.points.length);
    const I = randomIndex();
    let J = randomIndex();
    while (J === I) J = randomIndex();
    const start = performance.now();
    const solution = solvePoisson(shape, I, J);
    const message = `${shape.name}, I = ${I}, J = ${J}, solved in ${Math.round(performance.now() - start)} ms`;
    console.log(message);
    statusLine.set(message);
    return toColors(solution);
};

shapes[mesh] = await loadShape(mesh);
const initialColors = sample(shapes[mesh]);
const view = IO.plotMesh(shapes[mesh], {color: initialColors});

const updatePoisson = () => {
    const shape = shapes[mesh];
    if (!shape) return; // still loading
    try {
        const colors = sample(shape);
        view.update(shape, colors);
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
        if (id === request) updatePoisson();
    } catch (error) {
        if (id === request) statusLine.error(error);
    }
};

const ui = IO.UI(
    IO.select('Mesh:', Object.keys(MESHES), {value: mesh, onChange: selectMesh}),
    statusLine,
    view,
    IO.button('Random I, J', updatePoisson),
);
ui;
