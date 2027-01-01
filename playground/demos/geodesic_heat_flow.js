const {rescale, heatColor} = Utils;

// The distance comes from the heat spread from the source during a time t, computed in one of two ways.
// The graph weights are ~1, so for the implicit step t is measured in graph hops (t ~ h^2, h a few hops),
// for the eigenvectors t multiplies the eigenvalues of the Laplacian.
const IMPLICIT = "Implicit Euler step";
const EIGEN = "Laplacian eigenvectors";
const methods = {
    [IMPLICIT]: {
        setup: "Building the neighbor graph...",
        create: pts => HeatMethod.new(pts, {method: "implicit"}),
    },
    [EIGEN]: {
        setup: "Computing 64 eigenvectors of the graph Laplacian, the page freezes for a while...",
        create: pts => HeatMethod.new(pts, {method: "eigen", eigen: {count: Math.min(64, pts.length), maxIterations: 5000, tolerance: 1e-6}}),
    },
};

// the distance is drawn as 4 periodic bands
const toColors = values => rescale(values).map(x => heatColor(0.5 + 0.5 * Math.sin(2 * Math.PI * 4 * x)));

let mesh = "Bunny";
let method = IMPLICIT;
let sourceRatio = 0; // position of the heat source in the vertex list, from 0 to 1, valid for every mesh
let time = 25;
const statusLine = IO.status("", {width: 1000});

const loadShape = async name => {
    const {vectors: pts, points, faces} = await IO.loadShape(name);
    console.log(`${name} loaded: ${points.length} vertices, ${faces.length} faces`);
    return {name, pts, points, faces, heats: {}};
};

const prepare = (shape, name) => {
    const start = performance.now();
    shape.heats[name] = methods[name].create(shape.pts);
    console.log(`${name} ready in ${Math.round(performance.now() - start)} ms`);
};

// Geodesic distance on the selected mesh with the selected method, its time is reported in the status line and in the console.
const geodesicColors = () => {
    const source = Math.round(sourceRatio * (shape.points.length - 1));
    const start = performance.now();
    const distances = shape.heats[method].distance(source, {time});
    const message = `${mesh}, ${method}, t = ${time}, source vertex ${source}, computed in ${Math.round(performance.now() - start)} ms`;
    console.log(message);
    statusLine.set(message);
    return toColors(distances);
};

let shape = await loadShape(mesh); // the mesh in the plot
prepare(shape, method);
const initialColors = geodesicColors();
const view = IO.plotMesh(shape, {color: initialColors});

const updateGeodesic = () => {
    if (shape.name !== mesh || !shape.heats[method]) return; // still being prepared, the current values are used when it ends
    try {
        const colors = geodesicColors();
        view.update(shape, colors);
    } catch (error) {
        statusLine.error(error);
    }
};

// A mesh is loaded, and a method prepared on it, the first time they are selected.
const meshes = {};
const prepared = IO.lazy(async ([name, method], progress) => {
    const shape = await (meshes[name] ??= loadShape(name));
    if (!shape.heats[method]) {
        await progress(methods[method].setup);
        prepare(shape, method);
    }
    return shape;
}, {
    status: statusLine,
    message: ([name]) => `Loading ${name}...`,
    show: next => {
        shape = next;
        updateGeodesic();
    },
});
meshes[mesh] = shape;
prepared.set([mesh, method], shape);
const select = () => prepared.select([mesh, method]);

const ui = IO.UI(
    IO.select("Mesh:", Object.keys(IO.MESHES), {value: mesh, onChange: name => { mesh = name; select(); }}),
    IO.select("Heat method:", Object.keys(methods), {
        value: method,
        onChange: name => { method = name; select(); },
    }),
    statusLine,
    view,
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
