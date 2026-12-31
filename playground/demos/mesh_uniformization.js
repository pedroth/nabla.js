const {vec, smat} = NMath;
const {normalizeVectors} = Utils;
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

let tau = 0.001; // time step
let lambda = 2; // weight of the volume: on Bob, 0 flattens it into a thin ring, 2 gives a round torus after about 100 steps
// with the area fixed, the volume always wins in the long run: the hole closes and the mesh goes towards a sphere
let ite = 1; // Default iterations per click

// Mesh uniformization: minimize E(x) = D(x) - lambda V(x) over the vertex positions x
//   D(x) = 1/2 sum_d x_d^T W x_d = 1/2 sum over edges ij of w_ij |x_i - x_j|^2 is the Dirichlet energy of the embedding,
//   with W = laplacian0Form() the Laplacian of the mesh as a weighted graph Laplacian (w_ij = star1 of the edge ij)
//   V(x) is the volume enclosed by the mesh
// D pulls every vertex towards its neighbors, which smooths the surface and shrinks it, V pushes it out along the normals
// W is the one of the original mesh, kept fixed as in conformalized mean curvature flow (Kazhdan, Solomon, Ben-Chen 2012):
// the flow then cannot pinch, and it goes towards a conformal map of the mesh; with lambda = 0 it is that flow
// D grows like scale^2 and V like scale^3, so E has no minimum over the scale (it shrinks to a point or blows up):
// after each step the mesh is rescaled to the original area, as in conformalized mean curvature flow
const loadShape = async name => {
    const {vertices, faces} = await IO.loadMesh(MESHES[name]);
    const originalPts = normalizeVectors(vertices.map(vertex => vec(...vertex)), {zUp: true});
    const originalMesh = Mesh.new(originalPts, faces);
    console.log(`${name}: ${originalPts.length} vertices, ${faces.length} faces`);
    return {
        name, faces, originalPts,
        W: originalMesh.laplacian0Form(),
        // the orientation of the faces gives the sign of the volume, the volume term must grow the enclosed region
        orientation: Math.sign(originalMesh.volume()) || 1,
        referenceArea: originalMesh.area(),
    };
};

let meshName = "Bob";
const shapes = {}; // the loaded meshes
shapes[meshName] = await loadShape(meshName);
let shape = shapes[meshName]; // the mesh in the plots
let pts = shape.originalPts.slice();
let totalSteps = 0;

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

const takeFlowStep = () => {
    const {faces, W, orientation, referenceArea} = shape;
    const n = pts.length;
    const mesh = Mesh.new(pts, faces);
    const mass = mesh.star0;
    const volumeGradient = mesh.volumeGradient();

    // 1. Gradient flow of E in the metric of the mass matrix M = star0 (the area of each vertex),
    // M dx/dt = -grad E = -W x + lambda grad V, one equation per coordinate
    // implicit in the Laplacian, which is stiff, and explicit in the volume: (M + tau W) x' = M x + tau lambda grad V
    const A = smat.diag(mass).add(W.scale(tau));
    const coordinates = Array(dim).fill(0).map((_, d) => {
        const b = vec.fromArray(pts.map((point, i) =>
            mass[i] * point.components[d] + tau * lambda * orientation * volumeGradient[i].components[d]
        ));
        return A.solve(b, {tolerance: 1e-12, maxIterations: 1000});
    });
    const flowedPts = pts.map((_, i) => vec(...coordinates.map(coordinate => coordinate.components[i])));

    // 2. Center to origin and rescale to the original area
    const mean = flowedPts.reduce((sum, point) => sum.add(point), vec.zero(dim)).scale(1 / n);
    const centered = flowedPts.map(point => point.sub(mean));
    const scale = Math.sqrt(referenceArea / Mesh.new(centered, faces).area());
    pts = centered.map(point => point.scale(scale));
};

const statusLine = IO.status("", {width: 1000});
const log = message => {
    console.log(message);
    statusLine.set(message);
};

const runIntegration = () => {
    if (shape.name !== meshName) return; // the selected mesh is still loading
    try {
        const start = performance.now();
        for (let i = 0; i < ite; i++) {
            takeFlowStep();
        }
        totalSteps += ite;
        updatePlot();
        log(`${meshName}, tau = ${tau}, lambda = ${lambda}, ${totalSteps} steps since reset, computed in ${Math.round(performance.now() - start)} ms`);
    } catch (error) {
        statusLine.error(error);
    }
};

const resetSimulation = () => {
    if (shape.name !== meshName) return;
    pts = shape.originalPts.slice();
    totalSteps = 0;
    updatePlot();
    log(`${meshName}, ${pts.length} vertices, press Integrate`);
};

// A mesh is loaded the first time it is selected.
let request = 0;
const selectMesh = async name => {
    const id = ++request;
    meshName = name;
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
    IO.select("Mesh:", Object.keys(MESHES), {value: meshName, onChange: selectMesh}),
    IO.row(pointPlot, rasterPlot),
    IO.row(IO.button("Reset", resetSimulation), IO.button("Integrate", runIntegration)),
    statusLine,
    IO.slider("Time step (tau):", {
        min: 0.0001,
        max: 0.01,
        step: 0.0001,
        value: tau,
        onChange: value => { tau = value; },
    }),
    IO.slider("Volume weight (lambda):", {
        min: 0,
        max: 10,
        step: 0.1,
        value: lambda,
        onChange: value => { lambda = value; },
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
