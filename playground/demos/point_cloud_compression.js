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

const k = 50; // number of eigenvectors
const sigma = 0.05;
const build = async name => {
    const {vertices, faces} = await IO.loadMesh(MESHES[name]);
    const pts = normalizeVectors(vertices.map(vertex => vec(...vertex)), {zUp: true});
    const coords = [0, 1, 2].map(d => vec(...pts.map(point => point.components[d])));
    const graph = Graph.knn(pts, 4, distance);
    const laplacian = graph.laplacian((i, j) => Math.exp(-i.vertex.sub(j.vertex).squareLength() / sigma));
    const {eigenvectors} = laplacian.eigen({maxFirst: false, k});
    return {count: pts.length, faces, pts, coords, eigenvectors, points: pts.map(x => x.toArray())};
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

const color = [0.5, 0.5, 0.5];
const pointPlot = IO.plotPointCloud(shapes[mesh].points, {color});
const rasterPlot = IO.raster(shapes[mesh].points, shapes[mesh].faces, {color});

let index = 0; // number of eigenvectors in the reconstruction, 0 shows the original mesh until the slider moves
const updateEigenvector = next => {
    index = next;
    const shape = shapes[mesh];
    if (!shape) return; // still being computed
    const {pts, coords, eigenvectors, faces} = shape;
    const newCoords = coords.map(coord => {
        let newCoord = vec.zero(pts.length);
        for (let j = 0; j < index; j++) {
            newCoord = newCoord.add(eigenvectors[j].scale(eigenvectors[j].dot(coord)));
        }
        return newCoord;
    });
    const newPoints = index === 0
        ? shape.points
        : pts.map((_, i) => newCoords.map(coord => coord.components[i]));
    pointPlot.update(newPoints, {color});
    pointPlot.render();
    rasterPlot.update(newPoints, faces, {color});
    rasterPlot.render();
};

const ui = IO.UI(
    IO.select("Mesh:", Object.keys(MESHES), {value: mesh, onChange: selectMesh}),
    statusLine,
    IO.row(pointPlot, rasterPlot),
    IO.slider("Eigenvector:", {
        min: 0,
        max: k,
        step: 1,
        value: index,
        onChange: value => updateEigenvector(Math.round(value)),
    }),
);
ui;
