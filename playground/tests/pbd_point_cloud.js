const {vec} = NMath;
const {normalizeVectors, distance} = Utils;

// ---- Parameters ----
const SUBSAMPLE = 5;          // keep every 5th mesh vertex as a surface point
const CLUSTER_RATIO = 0.01;   // interior points = 1% of the original mesh vertices (K-means centers)
const KNN_K = 6;              // neighbors per point in the knn graph
const CENTER_LINKS = 4;       // every surface point is also linked to its nearest interior points
const ITERATIONS = 20;        // PBD constraint passes per step
const DAMPING = 0.01;         // fraction of velocity removed per step
const GRAVITY = [0, 0, -1];
const SPRING_STIFFNESS = 2000; // hook law of the dragged vertex (right mouse button)
const SPRING_DAMPING = 40;
const START_HEIGHT = 3;
const DT = 1 / 60;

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

// ---- 4. PBD: external forces + edge length constraints (rest lengths = initial graph edge lengths) + collisions ----
// The forces are defined here, not in PBD: gravity for every vertex, plus a hook law
// (spring towards the mouse target, with damping) on the vertex being dragged.
let handle = null; // {id, index, target} of the dragged vertex
const externalForces = (id, position, velocity) => {
    const force = [...GRAVITY];
    if (handle !== null && id === handle.id) {
        for (let c = 0; c < 3; c++) {
            force[c] += SPRING_STIFFNESS * (handle.target[c] - position[c]) - SPRING_DAMPING * velocity[c];
        }
    }
    return force;
};
// Collision response: a vertex below the floor z = 0 is pushed back onto it
const collisionResponse = (id, [x, y, z]) => (z < 0 ? [x, y, 0] : null);
// The body of a mesh: sections 1 to 4
const build = async name => {
    const start = performance.now();
    // ---- 1. Load the mesh and normalize it to [-1, 1]^3 (z is up) ----
    const {vertices: rawVertices} = await IO.loadMesh(MESHES[name]);
    const normalized = normalizeVectors(rawVertices.map(vertex => vec(...vertex)), {zUp: true});
    const surface = normalized.filter((_, i) => i % SUBSAMPLE === 0);

    // ---- 2. K-means: interior points (centers of the surface clusters) ----
    const k = Math.min(surface.length, Math.ceil(CLUSTER_RATIO * rawVertices.length));
    const kmeans = Kmeans.new(surface, k);
    kmeans.fit();
    const assignments = surface.map(point => kmeans.predictIndex(point));
    const centers = Array.from({length: k}, (_, c) => surface.filter((_, i) => assignments[i] === c))
        .filter(members => members.length > 0)
        .map(members => members.reduce((sum, point) => sum.add(point), vec.zero(3)).scale(1 / members.length));

    // ---- 3. Volumetric knn graph over surface + interior points, started at p + (0, 0, 3) ----
    const points = [...surface, ...centers].map(point => point.add(vec(0, 0, START_HEIGHT)));
    const surfaceCount = surface.length;
    const graph = Graph.knn(points, KNN_K, distance);
    // knn alone only links nearby points (a thin shell that folds). Linking each surface point to its
    // nearest interior points braces the shell, which makes the graph a rigid volume.
    for (let i = 0; i < surfaceCount; i++) {
        centers
            .map((_, c) => ({j: surfaceCount + c, d: distance(points[i], points[surfaceCount + c])}))
            .sort((a, b) => a.d - b.d)
            .slice(0, CENTER_LINKS)
            .forEach(({j}) => graph.addEdge(i, j));
    }
    const pbd = PBD.new(graph, {
        iterations: ITERATIONS,
        damping: DAMPING,
        externalForcesFn: externalForces,
        collisionResponseFn: collisionResponse,
    });
    console.log(`${name}: ${surfaceCount} surface points, ${centers.length} interior points, ready in ${Math.round(performance.now() - start)} ms`);
    return {name, pbd, surfaceCount, centers};
};

let meshName = "Bunny";
const simulations = {}; // the prepared meshes
simulations[meshName] = await build(meshName);
let sim = simulations[meshName]; // the one in the plot

// ---- 5. Visualization ----
// The plot fits its camera to the bounding box of everything it shows, so a static floor grid and
// an invisible marker at the start height keep the view fixed while the body falls.
const split = positions => [positions.slice(0, sim.surfaceCount), positions.slice(sim.surfaceCount)];
const [initialSurface, initialInterior] = split(sim.pbd.getPositions());
const plot = IO.plotPointCloud(initialSurface, {color: [0.2, 0.8, 1], radius: 0.012});
const interiorLayer = plot.add(initialInterior, {color: [1, 0.6, 0.1], radius: 0.025});
const floorPoints = [];
for (let x = -1.5; x <= 1.5; x += 0.25) for (let y = -1.5; y <= 1.5; y += 0.25) floorPoints.push([x, y, 0]);
plot.add(floorPoints, {color: [0.4, 0.4, 0.4], radius: 0.008});
plot.add([[-1.5, -1.5, START_HEIGHT + 1], [1.5, 1.5, START_HEIGHT + 1]], {color: [0, 0, 0], radius: 0.001});
const handleLayer = plot.add([], {color: [1, 0.2, 0.2], radius: 0.035});
const springLayer = plot.addLines([], {color: [1, 0.2, 0.2], radius: 0.004});

// Right mouse button: pick the closest surface point and drag it with the spring. Left button orbits the camera.
const refreshHandle = () => {
    if (handle === null) {
        handleLayer.update([]);
        springLayer.update([]);
        return;
    }
    const position = sim.pbd.getPosition(handle.id).toArray();
    handleLayer.update([position]);
    const length = Math.hypot(...position.map((p, c) => handle.target[c] - p));
    springLayer.update(length > 1e-6 ? [[position, handle.target]] : []);
};
plot.onPointDrag({
    onStart: ({index, point}) => {
        handle = {id: sim.pbd.ids[index], index, target: point};
        refreshHandle();
        plot.render();
    },
    onMove: ({point}) => {
        if (handle === null) return; // restarted while dragging
        handle.target = point;
        refreshHandle();
        plot.render();
    },
    onEnd: () => {
        handle = null;
        refreshHandle();
        plot.render();
    },
});

const statusLine = IO.status("", {width: "auto"});
let frame = 0;
let state = "Ready";
const updateStatus = () => {
    const {minZ, maxZ, maxEdgeError, meanEdgeError} = sim.pbd.stats();
    statusLine.set([
        `Status: ${state}`,
        `Mesh: ${sim.name}`,
        `Surface points: ${sim.surfaceCount}   Interior points: ${sim.centers.length}`,
        `Edges: ${sim.pbd.edgeCount}   Iterations: ${ITERATIONS}   Gravity: ${GRAVITY[2]}`,
        `Drag: ${handle === null ? "right mouse button on a point" : `vertex ${handle.index}`}`,
        `Frame: ${frame}`,
        `Z range: [${minZ.toFixed(3)}, ${maxZ.toFixed(3)}]`,
        `Edge length error: max ${(100 * maxEdgeError).toFixed(2)}%  mean ${(100 * meanEdgeError).toFixed(3)}%`,
    ].join("\n"));
};

const draw = () => {
    const [surfacePositions, interiorPositions] = split(sim.pbd.getPositions());
    plot.update(surfacePositions);
    interiorLayer.update(interiorPositions);
    refreshHandle();
    plot.render();
};

// ---- 6. Animation ----
let simLoop = null;

const play = async () => {
    if (simLoop !== null || sim.name !== meshName) return; // running, or the selected mesh is not ready
    state = "Running";
    simLoop = await IO.loop(() => {
        sim.pbd.update(DT);
        frame++;
        draw();
        if (frame % 5 === 0) updateStatus();
    });
    simLoop.play();
};

const pause = () => {
    if (simLoop === null) return;
    simLoop.stop();
    simLoop = null;
    state = "Paused";
    updateStatus();
};

const restart = async () => {
    if (sim.name !== meshName) return;
    pause();
    sim.pbd.reset();
    handle = null;
    frame = 0;
    draw();
    await play();
};

// A mesh is prepared the first time it is selected, the simulation then starts again from the top.
let request = 0;
const selectMesh = async name => {
    const id = ++request;
    meshName = name;
    pause();
    try {
        if (!simulations[name]) {
            await statusLine.busy(`Preparing ${name}, the page freezes for a while...`);
            if (id !== request) return; // another mesh was selected meanwhile
            simulations[name] = await build(name);
        }
        if (id !== request) return;
        sim = simulations[name];
        await restart();
    } catch (error) {
        if (id === request) statusLine.error(error);
    }
};

updateStatus();
play();

const ui = IO.UI(
    IO.select("Mesh:", Object.keys(MESHES), {value: meshName, onChange: selectMesh}),
    plot,
    statusLine,
    IO.row(
        IO.button("Play", () => play()),
        IO.button("Pause", () => pause()),
        IO.button("Restart", () => restart()),
    )
);
ui;
