const {vec, smat} = NMath;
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

// The wave equation x'' = -L x, with L the graph Laplacian, as a system: x' = v, v' = -L x
const DT = 0.06; // fixed time step
const EXPLICIT_SUBSTEPS = 20; // explicit Euler takes this many smaller steps of DT / EXPLICIT_SUBSTEPS
const PULSE_RADIUS = 0.2; // the wave starts at rest, as a gaussian bump around the source
const MODES = 128;

const SYMPLECTIC = "Symplectic Euler";
const EXPLICIT = "Explicit Euler";
const IMPLICIT = "Implicit Euler";
const SPECTRAL = `Spectral (${MODES} eigenvectors)`;

// Each method makes a simulation from the initial wave, with step(), values() and energy() = (|v|^2 + x^T L x) / 2
const onGraph = advance => (shape, initial) => {
    let x = vec.fromArray(initial);
    let v = vec.fromArray(initial.map(() => 0));
    return {
        step: () => { ({x, v} = advance(shape, x, v)); },
        values: () => x.toArray(),
        energy: () => 0.5 * (v.dot(v) + x.dot(shape.laplacian.prodVec(x))),
    };
};

const methods = {
    // new v from the old x, new x from the new v: the energy stays about constant for a small DT
    [SYMPLECTIC]: onGraph(({laplacian}, x, v) => {
        const nextV = v.sub(laplacian.prodVec(x).scale(DT));
        return {x: x.add(nextV.scale(DT)), v: nextV};
    }),
    // both from the old values: the energy grows for any step, slower the smaller it is
    [EXPLICIT]: onGraph(({laplacian}, x, v) => {
        const dt = DT / EXPLICIT_SUBSTEPS;
        for (let i = 0; i < EXPLICIT_SUBSTEPS; i++) {
            [x, v] = [x.add(v.scale(dt)), v.sub(laplacian.prodVec(x).scale(dt))];
        }
        return {x, v};
    }),
    // both from the new values, (I + DT^2 L) x_new = x + DT v: stable, but the energy decreases
    [IMPLICIT]: onGraph(({system}, x, v) => {
        const nextX = system.solve(x.add(v.scale(DT)), {maxIterations: 500, tolerance: 1e-8});
        return {x: nextX, v: nextX.sub(x).scale(1 / DT)};
    }),
    // the initial wave is projected on the eigenvectors of L, each one oscillates on its own (symplectic Euler)
    [SPECTRAL]: ({points, modes}, initial) => {
        const {eigenvalues, eigenArrays} = modes;
        const y = eigenArrays.map(u => u.reduce((sum, value, p) => sum + value * initial[p], 0));
        const w = y.map(() => 0);
        return {
            step: () => {
                for (let i = 0; i < y.length; i++) {
                    w[i] -= DT * eigenvalues[i] * y[i];
                    y[i] += DT * w[i];
                }
            },
            values: () => {
                const x = new Array(points.length).fill(0);
                eigenArrays.forEach((u, i) => {
                    for (let p = 0; p < x.length; p++) x[p] += u[p] * y[i];
                });
                return x;
            },
            energy: () => 0.5 * y.reduce((sum, value, i) => sum + w[i] ** 2 + eigenvalues[i] * value ** 2, 0),
        };
    },
};

const toColors = values => rescale(values, {flatTolerance: 0.05}).map(heatColor);
const log = message => {
    console.log(message);
    statusLine.set(message);
};

let mesh = "Bunny";
let method = SYMPLECTIC;
let sourceRatio = 0; // position of the source in the vertex list, from 0 to 1, valid for every mesh
const statusLine = IO.status("", {width: 1000});
const shapes = {}; // the loaded meshes and their graphs

const loadShape = async name => {
    const {vertices, faces} = await IO.loadMesh(MESHES[name]);
    const pts = normalizeVectors(vertices.map(vertex => vec(...vertex)), {zUp: true});
    const points = pts.map(point => point.toArray());
    const start = performance.now();
    const graph = Graph.knn(pts, 4, distance);
    const sigma = 0.05;
    const laplacian = graph.laplacian((i, j) => Math.exp(-i.vertex.sub(j.vertex).squareLength() / sigma));
    const identity = smat.builder(pts.length, pts.length);
    for (let i = 0; i < pts.length; i++) identity.set(i, i, 1);
    const system = identity.build().add(laplacian.scale(DT * DT)); // of the implicit step
    console.log(`${name}: ${points.length} vertices, ${faces.length} faces, graph in ${Math.round(performance.now() - start)} ms`);
    return {name, points, faces, laplacian, system};
};

// only the spectral method needs them, computed the first time it is used on a mesh
const computeModes = shape => {
    const start = performance.now();
    const {eigenvalues, eigenvectors} = shape.laplacian.eigen({maxFirst: false, k: Math.min(MODES, shape.points.length), maxIterations: 200, tolerance: 1e-2});
    shape.modes = {eigenvalues, eigenArrays: eigenvectors.map(eigenvector => eigenvector.toArray())};
    console.log(`${shape.name}: ${eigenvalues.length} eigenvectors in ${Math.round(performance.now() - start)} ms`);
};

shapes[mesh] = await loadShape(mesh);
let shape = shapes[mesh]; // the mesh in the plots
let simulation;
let simLoop = null;
let step = 0;
let initialEnergy = 0;

const ready = () => shape.name === mesh && (method !== SPECTRAL || Boolean(shape.modes));
const sourceVertex = () => Math.round(sourceRatio * (shape.points.length - 1));
const report = state => log(`${mesh}, ${method}, ${state}, t = ${(step * DT).toFixed(1)}, energy = ${simulation.energy().toPrecision(4)}`);

const restart = () => {
    const source = shape.points[sourceVertex()];
    const initial = shape.points.map(point =>
        Math.exp(-point.reduce((sum, value, i) => sum + (value - source[i]) ** 2, 0) / (2 * PULSE_RADIUS ** 2)));
    simulation = methods[method](shape, initial);
    initialEnergy = simulation.energy();
    step = 0;
};
restart();

const initialColors = toColors(simulation.values());
const view = IO.plotMesh(shape, {color: initialColors});

const updatePlot = () => {
    const colors = toColors(simulation.values());
    view.update(shape, colors);
};

const stopSimulation = () => {
    if (simLoop) simLoop.stop();
    simLoop = null;
};

const resetSimulation = () => {
    if (!ready()) return; // still being prepared
    stopSimulation();
    restart();
    updatePlot();
    report(`source vertex ${sourceVertex()}, press Start`);
};

const startSimulation = async () => {
    if (simLoop || !ready()) return;
    simLoop = await IO.loop(() => {
        simulation.step();
        step++;
        updatePlot();
        const energy = simulation.energy();
        if (!(energy < 1e6 * initialEnergy)) {
            stopSimulation();
            report("stopped, the energy blew up");
        } else if (step % 25 === 0) {
            report("running");
        }
    });
    simLoop.play();
    report("running");
};

const pauseSimulation = () => {
    if (!simLoop) return;
    stopSimulation();
    report("paused");
};

// A mesh is loaded, and its eigenvectors computed, the first time they are needed.
let request = 0;
const select = async () => {
    const id = ++request;
    const name = mesh;
    stopSimulation();
    try {
        if (!shapes[name]) {
            await statusLine.busy(`Loading ${name}...`);
            shapes[name] ??= await loadShape(name);
        }
        if (id !== request) return; // something else was selected meanwhile
        if (method === SPECTRAL && !shapes[name].modes) {
            await statusLine.busy(`Computing ${MODES} eigenvectors of the graph Laplacian, the page freezes for a while...`);
            if (id !== request) return;
            computeModes(shapes[name]);
        }
        shape = shapes[name];
        resetSimulation();
    } catch (error) {
        if (id === request) statusLine.error(error);
    }
};

report(`source vertex ${sourceVertex()}, press Start`);

const ui = IO.UI(
    IO.select("Mesh:", Object.keys(MESHES), {value: mesh, onChange: name => { mesh = name; select(); }}),
    IO.select("Integrator:", Object.keys(methods), {
        value: method,
        onChange: name => { method = name; select(); },
    }),
    statusLine,
    view,
    IO.row(
        IO.button("Reset", resetSimulation),
        IO.button("Start", startSimulation),
        IO.button("Pause", pauseSimulation),
    ),
    IO.slider("Wave source:", {
        min: 0,
        max: 1,
        step: 0.0001,
        value: sourceRatio,
        onChange: value => {
            sourceRatio = Number(value);
            resetSimulation();
        },
    }),
);
ui;
