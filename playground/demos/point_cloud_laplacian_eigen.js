const {vec} = NMath;
const {normalizeVectors, rescale, heatColor, distance} = Utils;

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

const sigma = 0.05;
const build = async name => {
    const {vertices, faces} = await IO.loadMesh(MESHES[name]);
    const pts = normalizeVectors(vertices.map(vertex => vec(...vertex)), {zUp: true});
    const graph = Graph.knn(pts, 4, distance);
    const laplacian = graph.laplacian((i, j) => Math.exp(-i.vertex.sub(j.vertex).squareLength() / sigma));
    const k = Math.min(32, pts.length);
    const {eigenvectors} = laplacian.eigen({maxFirst: false, k});
    const colors = eigenvectors.map(eigenvector =>
        rescale(eigenvector.toArray(), {flatTolerance: 0.05}).map(heatColor)
    );
    const points = pts.map(point => point.toArray());
    return {count: pts.length, faces, points, colors};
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
            await statusLine.busy(`Computing the eigenvectors of ${name}, the page freezes for a while...`);
            if (id !== request) return; // another mesh was selected meanwhile
            shapes[name] = await build(name);
        }
        if (id !== request) return;
        updateEigenvector(index);
        report(shapes[name]);
    } catch (error) {
        if (id === request) statusLine.error(error);
    }
};
shapes[mesh] = await build(mesh);
report(shapes[mesh]);

let index = 0; // the eigenvector in the plots
const view = IO.plotMesh(shapes[mesh], {color: shapes[mesh].colors[index]});

const updateEigenvector = next => {
    index = next;
    const shape = shapes[mesh];
    if (!shape) return; // still being computed
    view.update(shape, shape.colors[index]);
};

const ui = IO.UI(
    IO.select("Mesh:", Object.keys(MESHES), {value: mesh, onChange: selectMesh}),
    statusLine,
    view,
    IO.slider("Eigenvector:", {
        min: 0,
        max: shapes[mesh].colors.length - 1,
        step: 1,
        value: index,
        onChange: value => updateEigenvector(Math.round(value)),
    }),
);
ui;
