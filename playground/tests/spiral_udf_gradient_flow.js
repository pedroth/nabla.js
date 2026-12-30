const {fitDataAsync, OPTIMIZERS} = DataScience;
const {vec} = NMath;
const {boundingBox, randomInBox, fieldArrows} = Utils;
const {x: spiral} = IO.loadSpiralData({turns: 0.5});
const model = HKmeans.new(spiral, {rho: 0.1, kmeansIter: 2}).fit();
const neighbors = 4;
const smoothing = 16;
const smoothUnion = (a, b) => HKmeans.CombinationFn.SMOOTH_UNION(a, b, smoothing);
const udf = point => model.udf(point, neighbors, smoothUnion);

const padding = 0.1;
const {min, max} = boundingBox(spiral, padding);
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
    .input(2)
    .layer(24)
    .layer(24)
    .layer(2, NeuralNet.ACTIVATIONS.linear)
    .build();
const initial = Array.from({length: 400}, randomPoint);
const plot = IO.plotPointCloud(spiral, {aspect: "equal", radius: 0.012, color: [0.4, 0.4, 0.4]});
const moving = plot.add(initial, {radius: 0.015, color: [1, 0, 0]});
const arrows = plot.addLines([], {color: [0.35, 0.65, 1]});
plot.add([min, max], {color: [0, 0, 0]});
const steps = 100;
let time = 0;
let noiseLevel = 0.1;
let trajectory;

const fieldLines = () => fieldArrows(point => vec(...field.eval(point)).scale(-1), {min, max});
const showTime = t => {
    if (!trajectory) return;
    time = t;
    moving.update(trajectory[Math.round(t * steps)], {color: [1 - t, t, 0]});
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

const {theta} = await fitDataAsync(
    samples.map(sample => sample.point),
    samples.map(sample => sample.gradient),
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

// Precompute trajectories so the sliders can move both forwards and backwards.
const generateTrajectory = () => {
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
generateTrajectory();
arrows.update(fieldLines());
showTime(0);
ui;
