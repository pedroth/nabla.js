const {fitDataAsync, OPTIMIZERS} = DataScience;
const {vec} = NMath;
const {boundingBox, randomInBox, fieldArrows} = Utils;
// Fewer turns make the spiral easy to learn with a small network.
const {x: spiral} = IO.loadSpiralData({turns: 0.5});
const targets = spiral;
const box = boundingBox(spiral);
const randomPoint = () => randomInBox(box);

// For independent source and target samples, the straight path has velocity x1 - x0.
const samples = Array.from({length: 12000}, () => {
    const x0 = randomPoint();
    const x1 = targets[Math.floor(Math.random() * targets.length)];
    const t = Math.random();
    return {
        input: vec(...x0.scale(1 - t).add(x1.scale(t)).components, t),
        velocity: x1.sub(x0),
    };
});

// One symbolic neural network predicts the 2D time-dependent vector field.
const field = NeuralNet.builder()
    .input(3)
    .layer(24)
    .layer(24)
    .layer(2, NeuralNet.ACTIVATIONS.linear)
    .build();

const initial = Array.from({length: 400}, randomPoint);
// Keep the target cloud visible in gray, behind the moving samples.
const plot = IO.plotPointCloud(targets, {aspect: "equal", radius: 0.012, color: [0.4, 0.4, 0.4]});
const moving = plot.add(initial, {radius: 0.015, color: [1, 0, 0]});
const arrows = plot.addLines([], {color: [0.35, 0.65, 1]});
// Invisible anchors keep the coordinate system fixed as the cloud moves.
plot.add([[-1.2, -1.2], [1.2, 1.2]], {color: [0, 0, 0]});
const steps = 100;
let time = 0;
let noiseLevel = 0;
let trajectory;

// Integrate the learned field from the same starting points; the noise fades to zero at t = 1.
const generateTrajectory = () => {
    trajectory = [initial];
    for (let step = 0; step < steps; step++) {
        const t = step / steps;
        const noiseScale = noiseLevel * (1 - step / (steps - 1)) / Math.sqrt(steps);
        trajectory.push(trajectory[step].map(point => {
            const velocity = vec(...field.eval(vec(...point.components, t)));
            const noise = vec.fromArray(NMath.mat.random(1, point.dim, {distribution: "gaussian"}).data);
            return point.add(velocity.scale(1 / steps)).add(noise.scale(noiseScale));
        }));
    }
};

// Draw velocity arrows on a fixed grid, with their length capped to limit overlap.
const fieldLines = t => fieldArrows(point => field.eval(vec(...point.components, t)), {min: [-1, -1], max: [1, 1]});

const showTime = t => {
    if (!trajectory) return;
    time = t;
    moving.update(trajectory[Math.round(t * steps)], {color: [1 - t, t, 0]});
    arrows.update(fieldLines(t));
    plot.render();
};

const ui = IO.UI(
    plot,
    IO.slider("t:", {min: 0, max: 1, step: 1 / steps, value: 0, onChange: showTime}),
    IO.slider("Noise:", {
        min: 0,
        max: 1,
        step: 0.01,
        value: noiseLevel,
        onChange: value => {
            noiseLevel = value;
            if (!trajectory) return; // still training, the value is used when it ends
            generateTrajectory();
            showTime(time);
        },
    }),
);

// Train on random path positions and their known vector velocities using squared error.
const {theta} = await fitDataAsync(
    samples.map(sample => sample.input),
    samples.map(sample => sample.velocity),
    field.model,
    {
        epochs: 5000,
        batch: 32,
        optimizer: OPTIMIZERS.ADAMW({learningRate: 0.005}),
        continuationEvery: 250,
        continuationFn: ({epoch, loss}) => console.log(`Epoch ${epoch + 1}, loss ${loss.toFixed(4)}`),
    },
);
field.setWeights(theta);

// Precompute the trajectory so the time slider can move both ways.
generateTrajectory();
showTime(0);
ui;
