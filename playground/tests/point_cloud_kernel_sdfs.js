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

function smin(a, b, k = 32) {
    const res = Math.exp(-k * a) + Math.exp(-k * b);
    return -Math.log(res) / k;
}

const distanceToVertices = (point, vectors) => {
    let min = Number.POSITIVE_INFINITY;
    for (let i = 0; i < vectors.length; i++) {
        min = smin(min, point.sub(vectors[i]).length() - 0.05);
    }
    return min;
};

const trainXs = NArray.range(1024).map(() => vec.random(3).map(value => 2 * value - 1));
const inputs = trainXs.map(point => point.toArray()).toArray();

// A positive baseline prevents the Gaussian prediction from approaching zero far from the data.
const baseline = 0.2;
const build = async name => {
    const {vertices} = await IO.loadMesh(MESHES[name]);
    const normalized = normalizeVectors(vertices.map(vertex => vec(...vertex)), {zUp: true});
    const targets = trainXs.map(point => distanceToVertices(point, normalized) - baseline).toArray();
    return {count: normalized.length, targets};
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
            await statusLine.busy(`Computing the distances to ${name}, the page freezes for a while...`);
            if (id !== request) return; // another mesh was selected meanwhile
            shapes[name] = await build(name);
        }
        if (id !== request) return;
        image.setExpression(fit());
        report(shapes[name]);
    } catch (error) {
        if (id === request) statusLine.error(error);
    }
};
shapes[mesh] = await build(mesh);
report(shapes[mesh]);

let sigma = 0.18;
let lambda = 0.05;
let shape = shapes[mesh]; // the mesh in the image
const fit = () => {
    shape = shapes[mesh] ?? shape; // the last one, while the selected one is computed
    const model = KernelRegression.new(inputs, shape.targets, {sigma, lambda}).fit();
    return model.predictSym().add(Symbolic.real(baseline));
};
const image = IO.sdfViewSymGL(fit(), {aabbClip: {min: [-1.2, -1.2, -1.2], max: [1.2, 1.2, 1.2]}});

const update = IO.debounce(() => image.setExpression(fit()), 150);
const ui = IO.UI(
    IO.select("Mesh:", Object.keys(MESHES), {value: mesh, onChange: selectMesh}),
    statusLine,
    image,
    IO.slider("Sigma:", {
        min: 0.05,
        max: 0.3,
        step: 0.01,
        value: sigma,
        onChange: value => { sigma = value; update(); },
    }),
    IO.slider("Lambda:", {
        min: 0.05,
        max: 0.5,
        step: 0.01,
        value: lambda,
        onChange: value => { lambda = value; update(); },
    }),
);
ui;
