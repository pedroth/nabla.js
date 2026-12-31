const {vec, smat} = NMath;
const {normalizeVectors, distance} = Utils;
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
const dim = 3;

// Point cloud uniformization: the heat flow dx/dt = -L x of the coordinates, with L the Laplacian of the kNN graph
// of the points, Gaussian weights w_ij = exp(-|x_i - x_j|^2 / sigma); it is the gradient flow of the Dirichlet energy
// 1/2 sum over edges ij of w_ij |x_i - x_j|^2, which pulls every point towards its neighbors and smooths the cloud
const sigma = 0.05;
const loadShape = async name => {
    const {vertices, faces} = await IO.loadMesh(MESHES[name]);
    const originalPts = normalizeVectors(vertices.map(vertex => vec(...vertex)), {zUp: true});
    const n = originalPts.length;
    const graph = Graph.knn(originalPts, 4, distance);
    const laplacianAt = positions => {
        for (let i = 0; i < n; i++) graph.getVertex(i).vertex = positions[i];
        return graph.laplacian((i, j) => Math.exp(-i.vertex.sub(j.vertex).squareLength() / sigma));
    };
    const maxDegree = Math.max(1, ...Object.keys(graph.vertices).map(id => graph.getNeighbors(id).length));
    console.log(`${name}: ${n} vertices, ${faces.length} faces, maximum degree ${maxDegree}`);
    return {name, n, faces, originalPts, laplacianAt, L0: laplacianAt(originalPts), maxStableAlpha: 0.9 / maxDegree};
};

const EXPLICIT = "Explicit Euler";
const IMPLICIT = "Implicit Euler";
const SPECTRAL = "Spectral (32 eigenmodes of L0)";
let method = EXPLICIT;

// Euler steps of size alpha, with L the Laplacian of the original points (L0) or of the current ones
//   explicit: x' = x - alpha L x, a mode of L with eigenvalue mu is multiplied by 1 - alpha mu
//   implicit: x' = x - alpha L x', that is (I + alpha L) x' = x, the mode is multiplied by 1 / (1 + alpha mu)
// both agree for small alpha mu; the weights are at most 1, so mu <= 2 maxDegree, and the explicit step is stable
// (no mode flips sign or blows up) for alpha < 1 / maxDegree, while the implicit one is stable for any alpha.
// alpha is chosen relative to that limit, which depends on the mesh: alpha = alphaRatio * 0.9 / maxDegree
const MAX_ALPHA_RATIO = 10; // past the explicit limit, to compare both
let updateLaplacian = true;

let mesh = "Bob";
const shapes = {}; // the loaded meshes, each one keeps its eigenvectors
shapes[mesh] = await loadShape(mesh);
let shape = shapes[mesh]; // the mesh in the plots
let pts = shape.originalPts.slice();
let alphaRatio = Math.min(1, 0.05 / shape.maxStableAlpha);
let totalSteps = 0;

// Spectral step of time h with the first k eigenvectors of L0 (the smallest eigenvalues), computed at its first use
const k = 32;
const maxH = 10;
let h = 1;
const getSpectral = () => {
    if (!shape.spectral) {
        const {eigenvalues, eigenvectors} = shape.L0.eigen({maxFirst: false, k: Math.min(k, shape.n)});
        shape.spectral = {eigenvalues, eigenArrays: eigenvectors.map(eigenvector => eigenvector.toArray())};
    }
    return shape.spectral;
};

let ite = 1; // Default iterations per click

const points = pts.map(point => point.toArray());
const pointPlot = IO.plotPointCloud(points, {color: [0.5, 0.5, 0.5]});
const rasterPlot = IO.raster(points, shape.faces, {color: [0.5, 0.5, 0.5]});

const updatePlot = () => {
    const newPoints = pts.map(point => point.toArray());
    pointPlot.update(newPoints, {color: [0.5, 0.5, 0.5]});
    rasterPlot.update(newPoints, shape.faces, {color: [0.5, 0.5, 0.5]});
    pointPlot.render();
    rasterPlot.render();
};

const coordinatesOf = positions => Array(dim).fill(0).map((_, d) => positions.map(point => point.components[d]));

const explicitStep = () => {
    const laplacian = updateLaplacian ? shape.laplacianAt(pts) : shape.L0;
    const alpha = alphaRatio * shape.maxStableAlpha;
    return coordinatesOf(pts).map(x => {
        const coordinate = vec.fromArray(x);
        return coordinate.sub(laplacian.prodVec(coordinate).scale(alpha)).toArray();
    });
};

const implicitStep = () => {
    const laplacian = updateLaplacian ? shape.laplacianAt(pts) : shape.L0;
    const alpha = alphaRatio * shape.maxStableAlpha;
    const system = smat.diag(new Array(shape.n).fill(1)).add(laplacian.scale(alpha));
    return coordinatesOf(pts).map(x => system.solve(vec.fromArray(x), {tolerance: 1e-9, maxIterations: 1000}).toArray());
};

// Spectral step: the heat flow for a time h, computed exactly in the eigenbasis of L0
//   write a coordinate as x = sum_m c_m u_m, with u_m the eigenvectors of L0 and c_m = u_m . x
//   the flow dx/dt = -L0 x moves each mode on its own, dc_m/dt = -lambda_m c_m, so after a time h
//   exp(-L0 h) x = sum_m exp(-lambda_m h) c_m u_m
// smooth modes (small lambda) fade slowly and detailed ones fast; only the k smoothest are kept, so the first
// step drops the detail outside them, and then each step shrinks every mode, the cloud never grows
const spectralStep = () => {
    const {eigenvalues, eigenArrays: U} = getSpectral(); // U[m] is the eigenvector u_m, an array of n values
    return coordinatesOf(pts).map(x => {
        // 1. to eigen coordinates: c = U^T x, that is c_m = u_m . x
        const c = U.map(u => u.reduce((sum, value, p) => sum + value * x[p], 0));
        // 2. flow for a time h: each eigen coordinate shrinks on its own, c_m -> exp(-lambda_m h) c_m
        const flowedC = c.map((value, m) => Math.exp(-eigenvalues[m] * h) * value);
        // 3. back to point coordinates: x' = U flowedC = sum_m flowedC_m u_m
        const flowed = new Array(shape.n).fill(0);
        U.forEach((u, m) => { for (let p = 0; p < shape.n; p++) flowed[p] += flowedC[m] * u[p]; });
        return flowed;
    });
};

const steps = {[EXPLICIT]: explicitStep, [IMPLICIT]: implicitStep, [SPECTRAL]: spectralStep};

const takeFlowStep = () => {
    // 1. One step of the heat flow with the selected integrator
    const coordinates = steps[method]();
    const flowedPts = pts.map((_, i) => vec(...coordinates.map(coordinate => coordinate[i])));

    // 2. Center to origin
    const mean = flowedPts.reduce((sum, point) => sum.add(point), vec.zero(dim)).scale(1 / shape.n);
    pts = flowedPts.map(point => point.sub(mean));
};

const statusLine = IO.status("", {width: 1000});
const log = message => {
    console.log(message);
    statusLine.set(message);
};

let integrating = false;
const runIntegration = async () => {
    if (integrating || shape.name !== mesh) return; // busy, or the selected mesh is still loading
    integrating = true;
    try {
        if (method === SPECTRAL && !shape.spectral) {
            await statusLine.busy(`Computing ${k} eigenvectors of L0, the page freezes for some seconds...`);
            if (shape.name !== mesh) return;
            getSpectral();
        }
        const start = performance.now();
        for (let i = 0; i < ite; i++) {
            takeFlowStep();
        }
        totalSteps += ite;
        updatePlot();
        const size = method === SPECTRAL ? `h = ${h}` : `alpha = ${(alphaRatio * shape.maxStableAlpha).toFixed(4)}`;
        log(`${mesh}, ${method}, ${size}, ${totalSteps} steps since reset, computed in ${Math.round(performance.now() - start)} ms`);
    } catch (error) {
        statusLine.error(error);
    } finally {
        integrating = false;
    }
};

const resetSimulation = () => {
    if (shape.name !== mesh) return;
    pts = shape.originalPts.slice();
    totalSteps = 0;
    updatePlot();
    log(`${mesh}, ${shape.n} vertices, press Integrate`);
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
        if (id !== request) return; // another mesh was selected meanwhile
        shape = shapes[name];
        resetSimulation();
    } catch (error) {
        if (id === request) statusLine.error(error);
    }
};

resetSimulation();

const ui = IO.UI(
    IO.select("Mesh:", Object.keys(MESHES), {value: mesh, onChange: selectMesh}),
    IO.row(pointPlot, rasterPlot),
    IO.row(IO.button("Reset", resetSimulation), IO.button("Integrate", runIntegration)),
    statusLine,
    IO.select("Integrator:", [EXPLICIT, IMPLICIT, SPECTRAL], {
        value: method,
        onChange: value => { method = value; },
    }),
    IO.toggle("Fixed L0", "L(x) every step", {
        title: "Laplacian (Euler integrators)",
        value: updateLaplacian,
        onChange: value => { updateLaplacian = value; },
    }),
    IO.slider("Euler step (alpha relative to the explicit limit, stable below 1):", {
        min: 0,
        max: MAX_ALPHA_RATIO,
        step: 0.01,
        value: alphaRatio,
        onChange: value => { alphaRatio = Number(value); },
    }),
    IO.slider("Spectral time step h:", {
        min: 0,
        max: maxH,
        step: maxH / 100,
        value: h,
        onChange: value => { h = value; },
    }),
    IO.slider("Iterations (ite):", {
        min: 1,
        max: 100,
        step: 1,
        value: ite,
        onChange: value => { ite = Math.round(value); },
    }),
);
ui;
