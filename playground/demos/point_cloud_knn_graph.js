const {vec} = NMath;
const {normalizeVectors, distance} = Utils;

// name -> file of each mesh, smallest first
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

const build = async name => {
    const {vertices} = await IO.loadMesh(MESHES[name]);
    const pts = normalizeVectors(vertices.map(vertex => vec(...vertex)), {zUp: true});
    const graph = Graph.knn(pts, 4, distance);
    const lines = graph.getVertices().flatMap(({id, vertex}) =>
        graph.getNeighbors(id)
            .filter(neighborId => id < Number(neighborId)) // don't add second undirected edge
            .map(neighborId => [vertex.toArray(), graph.getVertex(neighborId).vertex.toArray()])
    );
    return {count: pts.length, lines};
};

// A mesh is loaded and computed the first time it is selected.
let mesh = "Bunny";
const shapes = {};
const statusLine = IO.status("", {width: "auto"});
const report = shape => statusLine.set(`${mesh}: ${shape.count} vertices`);
let request = 0;
const selectMesh = async name => {
    const id = ++request;
    mesh = name;
    try {
        if (!shapes[name]) {
            await statusLine.busy(`Building the graph of ${name}, the page freezes for a while...`);
            if (id !== request) return; // another mesh was selected meanwhile
            shapes[name] = await build(name);
        }
        if (id !== request) return;
        plot.update(shapes[name].lines, {color});
        plot.render();
        report(shapes[name]);
    } catch (error) {
        if (id === request) statusLine.error(error);
    }
};
shapes[mesh] = await build(mesh);
report(shapes[mesh]);

const color = [0.2, 0.8, 1];
const plot = IO.plotLineCloud(shapes[mesh].lines, {color});

const ui = IO.UI(
    IO.select("Mesh:", Object.keys(MESHES), {value: mesh, onChange: selectMesh}),
    statusLine,
    plot,
);
ui;
