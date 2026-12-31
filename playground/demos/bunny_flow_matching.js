const {fitDataAsync, OPTIMIZERS} = DataScience;
const {vec} = NMath;
const {normalizeVectors, boundingBox, randomInBox, fieldArrows} = Utils;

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

const steps = 100;
// Center and scale the vertices; rotate them so the mesh is upright in the 3D plot.
const load = async name => {
    const {vertices} = await IO.loadMesh(MESHES[name]);
    if (vertices.length === 0) throw new Error(`The ${name} mesh contains no vertices`);
    const targets = normalizeVectors(vertices.map(vertex => vec(...vertex)), {zUp: true});
    const box = boundingBox(targets);
    const randomPoint = () => randomInBox(box);
    return {targets, randomPoint, initial: Array.from({length: 800}, randomPoint)};
};

const plot = IO.plotPointCloud([[0, 0, 0]], {aspect: "equal", radius: 0.008, color: [0.4, 0.4, 0.4]});
const moving = plot.add([], {radius: 0.012, color: [1, 0, 0]});
const arrows = plot.addLines([], {color: [0.35, 0.65, 1], radius: 0.003});
// Invisible points keep a stable view while the samples and arrows move.
plot.add([[-1.3, -1.3, -1.3], [1.3, 1.3, 1.3]], {color: [0, 0, 0]});

let time = 0;
let current; // the fit in the plot, undefined while the selected mesh is training

// Show a sparse 3D grid of capped velocity arrows.
const fieldLines = (field, t) => fieldArrows(
    point => field.eval(vec(...point.components, t)),
    {min: [-1, -1, -1], max: [1, 1, 1], divisions: 4, maxLength: 0.2}
);

const showTime = t => {
    time = t;
    if (!current) return;
    moving.update(current.trajectory[Math.round(t * steps)], {color: [1 - t, t, 0]});
    arrows.update(fieldLines(current.field, t));
    plot.render();
};

const train = async (name, id) => {
    const {targets, randomPoint, initial} = await load(name);
    if (id !== request) return;
    current = undefined;
    plot.update(targets, {color: [0.4, 0.4, 0.4]});
    moving.update(initial, {color: [1, 0, 0]});
    arrows.update([]);
    plot.render();

    // Match the velocity of straight paths from random bounding-box points to the mesh vertices.
    const samples = Array.from({length: 12000}, () => {
        const x0 = randomPoint();
        const x1 = targets[Math.floor(Math.random() * targets.length)];
        const t = Math.random();
        return {
            input: vec(...x0.scale(1 - t).add(x1.scale(t)).components, t),
            velocity: x1.sub(x0),
        };
    });

    // A single symbolic network predicts all three velocity components.
    const field = NeuralNet.builder()
        .input(4)
        .layer(24)
        .layer(24)
        .layer(3, NeuralNet.ACTIVATIONS.linear)
        .build();

    const {theta} = await fitDataAsync(
        samples.map(sample => sample.input),
        samples.map(sample => sample.velocity),
        field.model,
        {
            epochs: 5000,
            batch: 32,
            optimizer: OPTIMIZERS.ADAMW({learningRate: 0.005}),
            continuationEvery: 50, // short steps, the page must answer to the selector while it trains
            continuationFn: ({epoch, loss}) => {
                if (id !== request) throw new Error("Replaced by another mesh"); // stops the fit
                statusLine.busy(`Training on ${name}: epoch ${epoch + 1}/5000, loss ${loss.toFixed(4)}`);
            },
        },
    );
    field.setWeights(theta);

    // Cache the Euler trajectories so the slider can move forwards and backwards.
    const trajectory = [initial];
    for (let step = 0; step < steps; step++) {
        const t = step / steps;
        trajectory.push(trajectory[step].map(point => {
            const velocity = vec(...field.eval(vec(...point.components, t)));
            return point.add(velocity.scale(1 / steps));
        }));
    }
    return {targets, field, trajectory};
};

let mesh = "Bunny";
const statusLine = IO.status("", {width: "auto"});
const trained = {}; // the finished fits
let request = 0;
const selectMesh = async name => {
    const id = ++request;
    mesh = name;
    try {
        if (!trained[name]) {
            await statusLine.busy(`Preparing ${name}, the page freezes for a while...`);
            if (id !== request) return; // another mesh was selected meanwhile
            const result = await train(name, id);
            if (id !== request) return;
            trained[name] = result;
        }
        current = trained[name];
        plot.update(current.targets, {color: [0.4, 0.4, 0.4]});
        showTime(time);
        statusLine.set(`${mesh}: trained, move the slider`);
    } catch (error) {
        if (id === request) statusLine.error(error);
    }
};

const ui = IO.UI(
    IO.select("Mesh:", Object.keys(MESHES), {value: mesh, onChange: selectMesh}),
    statusLine,
    plot,
    IO.slider("t:", {min: 0, max: 1, step: 1 / steps, value: 0, onChange: showTime}),
);
selectMesh(mesh);
ui;
