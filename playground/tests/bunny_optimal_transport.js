const { vec } = NMath;
const {normalizeVectors, boundingBox, randomInBox} = Utils;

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

// Center and scale the vertices; rotate them so the mesh is upright in the 3D plot.
const build = async name => {
    const { vertices } = await IO.loadMesh(MESHES[name]);
    if (vertices.length === 0) throw new Error(`The ${name} mesh contains no vertices`);
    const all = normalizeVectors(vertices.map(vertex => vec(...vertex)), {zUp: true});

    // Sinkhorn is quadratic in the number of points, so use a random subset of the vertices.
    const count = Math.min(800, all.length);
    const targets = [...all].sort(() => Math.random() - 0.5).slice(0, count);
    const box = boundingBox(all);
    const randomPoint = () => randomInBox(box);
    const initial = Array.from({ length: count }, randomPoint);

    const ot = OptimalTransport.new(
        { points: initial },
        { points: targets },
        { entropy: 0.002 },
    ).fit();
    console.log(`${name}: Sinkhorn iterations: ${ot.iterations}, transport cost: ${ot.cost().toFixed(4)}`);
    return {all, initial, ot};
};

let mesh = "Bunny";
const fits = {}; // the computed transports
fits[mesh] = await build(mesh);
let fit = fits[mesh]; // the one in the plot
let time = 0;

const plot = IO.plotPointCloud(fit.all, { aspect: "equal", radius: 0.008, color: [0.4, 0.4, 0.4] });
const moving = plot.add(fit.initial, { radius: 0.012, color: [1, 0, 0] });
// Invisible points keep a stable view while the samples move.
plot.add([[-1.3, -1.3, -1.3], [1.3, 1.3, 1.3]], { color: [0, 0, 0] });

const showTime = t => {
    time = t;
    moving.update(fit.ot.interpolate(t), { color: [1 - t, t, 0] });
    plot.render();
};

const statusLine = IO.status("", {width: "auto"});
const report = () => statusLine.set(`${mesh}: transport cost ${fit.ot.cost().toFixed(4)}`);
let request = 0;
const selectMesh = async name => {
    const id = ++request;
    mesh = name;
    try {
        if (!fits[name]) {
            await statusLine.busy(`Computing the transport to ${name}, the page freezes for a while...`);
            if (id !== request) return; // another mesh was selected meanwhile
            fits[name] = await build(name);
        }
        if (id !== request) return;
        fit = fits[name];
        plot.update(fit.all, { color: [0.4, 0.4, 0.4] });
        showTime(time);
        report();
    } catch (error) {
        if (id === request) statusLine.error(error);
    }
};
report();

const ui = IO.UI(
    IO.select("Mesh:", Object.keys(MESHES), {value: mesh, onChange: selectMesh}),
    statusLine,
    plot,
    IO.slider("t:", {min: 0, max: 1, step: 0.01, value: 0, onChange: showTime}),
);
showTime(0);
ui;
