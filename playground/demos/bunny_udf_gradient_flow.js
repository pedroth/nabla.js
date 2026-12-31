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

const neighbors = 4;
const smoothing = 16;
const smoothUnion = (a, b) => HKmeans.CombinationFn.SMOOTH_UNION(a, b, smoothing);
const padding = 0.1;
const steps = 100;

const plot = IO.plotPointCloud([[0, 0, 0]], {aspect: "equal", radius: 0.008, color: [0.4, 0.4, 0.4]});
const moving = plot.add([], {radius: 0.012, color: [1, 0, 0]});
const arrows = plot.addLines([], {color: [0.35, 0.65, 1], radius: 0.003});
const corners = plot.add([], {color: [0, 0, 0]}); // invisible, they keep the view fixed

let time = 0;
let noiseLevel = 0.1;
let current; // the fit in the plot, undefined while the selected mesh is training
let trajectory;

const showTime = t => {
    time = t;
    if (!current) return;
    moving.update(trajectory[Math.round(t * steps)], {color: [1 - t, t, 0]});
    plot.render();
};

// Precompute trajectories so the sliders can move both forwards and backwards.
const generateTrajectory = () => {
    const {field, initial} = current;
    trajectory = [initial];
    for (let step = 0; step < steps; step++) {
        trajectory.push(trajectory[step].map(point => {
            const velocity = vec(...field.eval(point)).scale(-1);
            const noise = vec.fromArray(NMath.mat.random(1, point.dim, {distribution: "gaussian"}).data);
            const noiseScale = noiseLevel * (1 - step / (steps - 1)) / Math.sqrt(steps);
            return point.add(velocity.scale(1 / steps)).add(noise.scale(noiseScale));
        }));
    }
};

const showScene = ({targets, min, max}) => {
    plot.update(targets, {color: [0.4, 0.4, 0.4]});
    corners.update([min, max], {color: [0, 0, 0]});
};

const train = async (name, id) => {
    // Center, scale, and orient the mesh as in the flow-matching demo.
    const {vertices} = await IO.loadMesh(MESHES[name]);
    if (vertices.length === 0) throw new Error(`The ${name} mesh contains no vertices`);
    if (id !== request) return;
    const targets = normalizeVectors(vertices.map(vertex => vec(...vertex)), {zUp: true});
    const model = HKmeans.new(targets, {rho: 0.1, kmeansIter: 2}).fit();
    const udf = point => model.udf(point, neighbors, smoothUnion);

    const {min, max} = boundingBox(targets, padding);
    const randomPoint = () => randomInBox({min, max});

    // Central differences approximate the UDF gradient away from its non-differentiable points.
    const h = 0.001;
    const gradient = point => Utils.gradient(udf, point, h);
    const samples = Array.from({length: 10000}, () => {
        const point = randomPoint();
        return {point, gradient: gradient(point)};
    });

    // The network learns the gradient; its negative is used as the flow velocity.
    const field = NeuralNet.builder()
        .input(3)
        .layer(24)
        .layer(24)
        .layer(3, NeuralNet.ACTIVATIONS.linear)
        .build();
    const initial = Array.from({length: 800}, randomPoint);
    current = undefined;
    showScene({targets, min, max});
    moving.update(initial, {color: [1, 0, 0]});
    arrows.update([]);
    plot.render();

    const {theta} = await fitDataAsync(
        samples.map(sample => sample.point),
        samples.map(sample => sample.gradient),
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

    // Show a sparse grid of capped negative-gradient arrows.
    const lines = fieldArrows(
        point => vec(...field.eval(point)).scale(-1),
        {min, max, divisions: 4, maxLength: 0.2}
    );
    return {targets, min, max, initial, field, lines};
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
        showScene(current);
        arrows.update(current.lines);
        generateTrajectory();
        showTime(time);
        statusLine.set(`${mesh}: trained, move the sliders`);
    } catch (error) {
        if (id === request) statusLine.error(error);
    }
};

const ui = IO.UI(
    IO.select("Mesh:", Object.keys(MESHES), {value: mesh, onChange: selectMesh}),
    statusLine,
    plot,
    IO.slider("t:", {min: 0, max: 1, step: 1 / steps, value: 0, onChange: showTime}),
    IO.slider("Noise:", {
        min: 0,
        max: 1,
        step: 0.01,
        value: noiseLevel,
        onChange: value => {
            noiseLevel = value;
            if (!current) return;
            generateTrajectory();
            showTime(time);
        },
    }),
);
selectMesh(mesh);
ui;
