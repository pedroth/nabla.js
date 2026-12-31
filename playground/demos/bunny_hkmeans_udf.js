const {vec} = NMath;
const {normalizeVectors} = Utils;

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

const neighbors = 8;
const smoothing = 64;
const radius = 0.05;
const smoothUnion = (a, b) => HKmeans.CombinationFn.SMOOTH_UNION(a, b, smoothing);
const build = async name => {
    const {vertices} = await IO.loadMesh(MESHES[name]);
    const normalized = normalizeVectors(vertices.map(vertex => vec(...vertex)), {zUp: true});
    return {count: normalized.length, model: HKmeans.new(normalized, {rho: 0.1, kmeansIter: 2}).fit()};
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
            await statusLine.busy(`Clustering ${name}, the page freezes for a while...`);
            if (id !== request) return; // another mesh was selected meanwhile
            shapes[name] = await build(name);
        }
        if (id !== request) return;
        shape = shapes[name];
        view.render();
        report(shapes[name]);
    } catch (error) {
        if (id === request) statusLine.error(error);
    }
};
shapes[mesh] = await build(mesh);
report(shapes[mesh]);

let shape = shapes[mesh]; // the mesh in the view
const field = point => shape.model.udf(vec(...point), neighbors, smoothUnion) - radius;

// Include the full zero-set support of the offset smooth union in the clip box, every mesh is inside [-1, 1]^3.
const size = 1 + radius + Math.log(neighbors) / smoothing + 0.01;
const view = IO.sdfView(field, {
    width: 640/3, height: 480/3, scale: 3,
    epsilon: 0.002, maxIterations: 100,
    aabbClip: {min: [-size, -size, -size], max: [size, size, size]},
});
const ui = IO.UI(
    IO.select("Mesh:", Object.keys(MESHES), {value: mesh, onChange: selectMesh}),
    statusLine,
    view,
);
ui;
