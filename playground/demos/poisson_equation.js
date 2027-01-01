const {vec} = NMath;
const {rescale, distance} = Utils;

// linear interpolation in rgb between blue (min) and red (max)
const blue = [0, 0, 1];
const red = [1, 0, 0];
const toColors = values => rescale(values).map(x => blue.map((b, k) => (1 - x) * b + x * red[k]));

let mesh = 'Bunny';
const statusLine = IO.status('', {width: 1000});

const loadShape = async name => {
    const {vectors: pts, points, faces} = await IO.loadShape(name);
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

let shape = await loadShape(mesh); // the mesh in the plots
const view = IO.plotMesh(shape, {color: sample(shape)});

const updatePoisson = () => {
    if (shape.name !== mesh) return; // still loading
    try {
        const colors = sample(shape);
        view.update(shape, colors);
    } catch (error) {
        statusLine.error(error);
    }
};

// A mesh is loaded the first time it is selected.
const shapes = IO.lazy(loadShape, {
    status: statusLine,
    message: name => `Loading ${name}...`,
    show: next => {
        shape = next;
        updatePoisson();
    },
});
shapes.set(mesh, shape);

const ui = IO.UI(
    IO.select('Mesh:', Object.keys(IO.MESHES), {value: mesh, onChange: name => { mesh = name; shapes.select(name); }}),
    statusLine,
    view,
    IO.button('Random I, J', updatePoisson),
);
ui;
