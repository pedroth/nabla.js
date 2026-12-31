const {vec, mat} = NMath;
const {normalizeVectors, distance} = Utils;

// ---- Parameters ----
// Skeleton density per mesh: CLUSTER_RATIO is the number of nodes (K-means centers) as a fraction of the mesh
// vertices, KNN_K the neighbors per node. Thin bodies need more neighbors per node: the nearest nodes along a
// limb are nearly collinear, and edges between collinear nodes do not resist bending.
const MESHES = {
    megaman: {path: "/assets/megaman.obj", CLUSTER_RATIO: 0.2, KNN_K: 12},
    pretzel: {path: "/assets/pretzel.obj", CLUSTER_RATIO: 0.1, KNN_K: 8},
    "double torus": {path: "/assets/2torus.obj", CLUSTER_RATIO: 0.1, KNN_K: 8},
    bunny: {path: "/assets/bunny.obj", CLUSTER_RATIO: 0.1, KNN_K: 8},
    spot: {path: "/assets/spot.obj", CLUSTER_RATIO: 0.1, KNN_K: 8},
    rocker: {path: "/assets/rocker.obj", CLUSTER_RATIO: 0.07, KNN_K: 8},
    bob: {path: "/assets/bob.obj", CLUSTER_RATIO: 0.03, KNN_K: 8}, // 5344 vertices: fewer nodes keep the start-up time down
    pelvis: {path: "/assets/pelvis.obj", CLUSTER_RATIO: 0.03, KNN_K: 8},
    tiger: {path: "/assets/tiger.obj", CLUSTER_RATIO: 0.03, KNN_K: 8},
};
const KMEANS_ITERATIONS = 20; // Lloyd iterations (the library runs all of them)
const ITERATIONS = 20;        // PBD constraint passes per step
const DAMPING = 0.01;         // fraction of velocity removed per step
const GRAVITY = [0, 0, -1];
const SPRING_STIFFNESS = 2000; // hook law of the dragged node (right mouse button)
const SPRING_DAMPING = 40;
const PICK_RADIUS = 60;       // pixels: nodes are inside the body, so pick the closest one from afar
const START_HEIGHT = 3;
const DT = 1 / 60;

// ---- 4. PBD: the skeleton is the physical body ----
// Forces: gravity on every node, plus a hook law (spring towards the mouse, with damping) on the dragged node.
// Collisions: a node cannot go below the floor z = 0 plus its radius.
let handle = null; // {id, index, target} of the dragged node
const externalForces = (id, position, velocity) => {
    const force = [...GRAVITY];
    if (handle !== null && id === handle.id) {
        for (let c = 0; c < 3; c++) {
            force[c] += SPRING_STIFFNESS * (handle.target[c] - position[c]) - SPRING_DAMPING * velocity[c];
        }
    }
    return force;
};
// ---- 6. Visualization: raster of the original mesh ----
// The raster fits its camera to the bounding box of all triangles, so a floor quad and a thin pole up to
// the start height keep the view fixed while the body falls. Extra triangles are added with both windings
// because the raster culls back faces.
const MESH_COLOR = [0.8, 0.9, 1];
const HANDLE_COLOR = [1, 0.2, 0.2];
const bothSides = triangles => triangles.flatMap(([a, b, c]) => [[a, b, c], [a, c, b]]);
const staticPoints = [
    [-1.5, -1.5, 0], [1.5, -1.5, 0], [1.5, 1.5, 0], [-1.5, 1.5, 0],
    [-1.5, -1.5, 0], [-1.5, -1.45, 0], [-1.5, -1.5, START_HEIGHT + 1],
];
// The body of a mesh: sections 1 to 5
const build = async name => {
    const start = performance.now();
    const {path, CLUSTER_RATIO, KNN_K} = MESHES[name];
    // ---- 1. Load the mesh and normalize it to [-1, 1]^3 (z is up) ----
    const {vertices: rawVertices, faces} = await IO.loadMesh(path);
    const mesh = normalizeVectors(rawVertices.map(vertex => vec(...vertex)), {zUp: true});

    // ---- 2. K-means: the skeleton nodes are the cluster centers ----
    const clusters = Math.ceil(CLUSTER_RATIO * mesh.length);
    const kmeans = Kmeans.new(mesh, clusters, {maxIterations: KMEANS_ITERATIONS});
    kmeans.fit();
    const assignments = mesh.map(point => kmeans.predictIndex(point));
    const groups = Array.from({length: clusters}, (_, c) => mesh.filter((_, i) => assignments[i] === c));
    const alive = groups.map((_, c) => c).filter(c => groups[c].length > 0); // K-means can leave a cluster empty
    const nodeOfCluster = new Map(alive.map((c, j) => [c, j]));
    const members = alive.map(c => groups[c]);
    const centers = members.map(group => group.reduce((sum, point) => sum.add(point), vec.zero(3)).scale(1 / group.length));
    // a node cannot go below the floor by more than the distance to the lowest vertex of its cluster
    const radius = centers.map((center, j) => Math.max(0, center.components[2] - Math.min(...members[j].map(point => point.components[2]))));

    // ---- 3. Skeleton: knn graph of the cluster centers only, started at p + (0, 0, 3) ----
    const nodes = centers.map(center => center.add(vec(0, 0, START_HEIGHT)));
    const graph = Graph.knn(nodes, KNN_K, distance);
    const collisionResponse = (id, [x, y, z]) => (z < radius[id] ? [x, y, radius[id]] : null);
    const pbd = PBD.new(graph, {
        iterations: ITERATIONS,
        damping: DAMPING,
        externalForcesFn: externalForces,
        collisionResponseFn: collisionResponse,
    });
    // ---- 5. Skinning: the skeleton is a proxy for the original mesh ----
    // Every mesh vertex q is an affine combination of the nodes that surround it: the node of its K-means cluster and
    // that node's neighbors in the skeleton graph, p_j: q = sum_j w_j p_j, sum_j w_j = 1. With more nodes than the
    // 4 equations there are many solutions; mat.solve starts at w = 0 and its gradient steps stay in the row space of A,
    // so it returns the minimum-norm one. Affine combinations follow rigid motions exactly and follow the deformation of
    // the skeleton smoothly. The equations are written around q (sum_j w_j (p_j - q) = 0) and the sum equation is scaled
    // by the mean node distance s (sum_j s w_j = s), so all rows have units of length and the system is well conditioned.
    const meshStart = mesh.map(point => point.add(vec(0, 0, START_HEIGHT)));
    const skin = meshStart.map((q, i) => {
        const own = nodeOfCluster.get(assignments[i]);
        const support = [own, ...graph.getNeighbors(own).map(Number)].map(j => ({j, d: distance(q, nodes[j])}));
        const local = support.map(({j}) => nodes[j].sub(q).toArray());
        const scale = support.reduce((sum, {d}) => sum + d, 0) / support.length;
        const A = mat([...[0, 1, 2].flatMap(c => local.map(l => l[c])), ...support.map(() => scale)], [4, support.length]);
        const weights = A.solve(vec(0, 0, 0, scale), {maxIterations: 1000, tolerance: 1e-10});
        return {ids: support.map(({j}) => j), weights: weights.toArray()};
    });
    const staticFaces = bothSides([[0, 1, 2], [0, 2, 3], [4, 5, 6]]).map(face => face.map(i => i + mesh.length));
    const staticColors = [...[0, 1, 2, 3].map(() => [0.35, 0.45, 0.35]), ...[0, 1].map(() => [0.9, 0.3, 0.3])];
    const meshFaces = [...faces, ...staticFaces];
    const meshColors = [...faces.map(() => MESH_COLOR), ...staticColors];
    console.log(`${name}: ${mesh.length} vertices, ${nodes.length} skeleton nodes, ready in ${Math.round(performance.now() - start)} ms`);
    return {name, mesh, faces, nodes, pbd, skin, meshFaces, meshColors};
};

let meshName = "bunny";
const simulations = {}; // the prepared meshes
simulations[meshName] = await build(meshName);
let sim = simulations[meshName]; // the one in the plot

const skinMesh = () => {
    const positions = sim.pbd.getPositions();
    return sim.skin.map(({ids, weights}) => {
        const point = [0, 0, 0];
        ids.forEach((j, k) => {
            point[0] += weights[k] * positions[j][0];
            point[1] += weights[k] * positions[j][1];
            point[2] += weights[k] * positions[j][2];
        });
        point[2] = Math.max(0, point[2]); // skinning can extrapolate a hair below the floor
        return point;
    });
};

// While dragging: a small tetrahedron at the mouse target and a thin strip from the node to it
const handleGeometry = () => {
    const node = sim.pbd.getPosition(handle.id).toArray();
    const target = handle.target;
    const s = 0.05;
    const corners = [[s, s, s], [s, -s, -s], [-s, s, -s], [-s, -s, s]].map(o => target.map((t, c) => t + o[c]));
    const dir = target.map((t, c) => t - node[c]);
    const length = Math.hypot(...dir);
    const triangles = [[0, 1, 2], [0, 3, 1], [0, 2, 3], [1, 3, 2]];
    const points = [...corners];
    if (length > 1e-6) {
        const axis = Math.abs(dir[2]) > 0.9 * length ? [1, 0, 0] : [0, 0, 1];
        const side = [dir[1] * axis[2] - dir[2] * axis[1], dir[2] * axis[0] - dir[0] * axis[2], dir[0] * axis[1] - dir[1] * axis[0]];
        const sideLength = Math.hypot(...side);
        points.push(node, target, node.map((n, c) => n + 0.02 * side[c] / sideLength));
        triangles.push([4, 5, 6]);
    }
    return {points, triangles};
};
const sceneParts = () => {
    const skinned = skinMesh();
    let points = [...skinned, ...staticPoints];
    let allFaces = sim.meshFaces;
    let colors = sim.meshColors;
    if (handle !== null) {
        const extra = handleGeometry();
        const offset = points.length;
        const extraFaces = bothSides(extra.triangles).map(face => face.map(i => i + offset));
        points = [...points, ...extra.points];
        allFaces = [...sim.meshFaces, ...extraFaces];
        colors = [...sim.meshColors, ...extraFaces.map(() => HANDLE_COLOR)];
    }
    return {points, faces: allFaces, colors};
};
const initialScene = sceneParts();
const raster = IO.raster(initialScene.points, initialScene.faces, {color: initialScene.colors});

const draw = () => {
    const scene = sceneParts();
    raster.update(scene.points, scene.faces, {color: scene.colors});
    raster.render();
};

// Right mouse button: pick the closest skeleton node and drag it with the spring. Left button orbits the camera.
raster.onPointDrag({
    pickRadius: PICK_RADIUS,
    points: () => sim.pbd.getPositions(),
    onStart: ({index, point}) => {
        handle = {id: sim.pbd.ids[index], index, target: point};
        draw();
    },
    onMove: ({point}) => {
        if (handle === null) return; // restarted while dragging
        handle.target = point;
        draw();
    },
    onEnd: () => {
        handle = null;
        draw();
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
        `Mesh vertices: ${sim.mesh.length}   Faces: ${sim.faces.length}`,
        `Skeleton nodes: ${sim.nodes.length}   Edges: ${sim.pbd.edgeCount}   Iterations: ${ITERATIONS}`,
        `Drag: ${handle === null ? "right mouse button near the body" : `node ${handle.index}`}`,
        `Frame: ${frame}`,
        `Node z range: [${minZ.toFixed(3)}, ${maxZ.toFixed(3)}]`,
        `Skeleton edge error: max ${(100 * maxEdgeError).toFixed(2)}%  mean ${(100 * meanEdgeError).toFixed(3)}%`,
    ].join("\n"));
};

// ---- 7. Animation ----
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
    raster,
    statusLine,
    IO.row(
        IO.button("Play", () => play()),
        IO.button("Pause", () => pause()),
        IO.button("Restart", () => restart()),
    )
);
ui;
