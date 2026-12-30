const {fitDataAsync, OPTIMIZERS} = DataScience;
const {vec} = NMath;
const {clamp} = Utils;
const components = 30;
const EPOCHS = 1000; // training steps, one mini-batch each
const neighbors = 4;
const smoothing = 16;
// set by train()
let pca;
let udf;
let field;
let ready = false;
const statusLine = IO.status("", {width: 280});
const log = message => {
    console.log(message);
    statusLine.set(message);
};
// shows a message with a spinner, awaiting it lets the page repaint before a long computation
const stage = message => {
    console.log(message);
    return statusLine.busy(message);
};
const seconds = start => ((performance.now() - start) / 1000).toFixed(0);

const steps = 100;
let time = 0;
let noiseLevel = 0.1;
let initial;
let trajectory;
const image = IO.paintMNIST(new Float32Array(28 * 28));
const showTime = () => {
    if (!trajectory) return;
    const pixels = pca.gen(trajectory[Math.round(time * steps)].components).toArray();
    image.update(Float32Array.from(pixels, value => clamp(value)));
};
const generateTrajectory = () => {
    if (!initial) return;
    // Smooth union can be negative, so shift it before using it as a time scale.
    const flowLength = Math.max(0, udf(initial) + Math.log(neighbors) / smoothing);
    trajectory = [initial];
    for (let step = 0; step < steps; step++) {
        const point = trajectory[step];
        const direction = vec(...field.eval(point)).scale(-1);
        const noise = vec.fromArray(NMath.mat.random(1, components, {distribution: "gaussian"}).data);
        const noiseScale = noiseLevel * (1 - step / (steps - 1)) / Math.sqrt(steps);
        trajectory.push(point.add(direction.scale(flowLength / steps)).add(noise.scale(noiseScale)));
    }
};
const drawing = IO.drawMNIST({
    randomButton: true,
    onSubmit: data => {
        if (!ready) return log("Still preparing, submit again when the training ends");
        initial = vec(...pca.proj(data));
        generateTrajectory();
        showTime();
        log("Flow integrated, move the t slider");
    },
});
const ui = IO.UI(
    statusLine,
    drawing,
    image,
    IO.slider("t:", {
        min: 0,
        max: 1,
        step: 1 / steps,
        value: 0,
        onChange: value => { time = value; showTime(); },
    }),
    IO.slider("Noise:", {
        min: 0,
        max: 1,
        step: 0.01,
        value: noiseLevel,
        onChange: value => { noiseLevel = value; generateTrajectory(); showTime(); },
    }),
);

const train = async () => {
    await stage("Loading MNIST...");
    const samples = await IO.loadMNIST();
    if (samples.length < neighbors) throw new Error("At least four MNIST images are required");
    await stage("Computing the PCA, the page freezes for some seconds...");
    let start = performance.now();
    pca = PCA.new(samples, components);
    console.log(`PCA of ${samples.length} digits in ${seconds(start)} s`);
    const targets = samples.map(sample => vec(...pca.proj(sample)));
    const model = HKmeans.new(targets, {rho: 0.1, kmeansIter: 2}).fit();
    const smoothUnion = (a, b) => HKmeans.CombinationFn.SMOOTH_UNION(a, b, smoothing);
    udf = point => model.udf(point, neighbors, smoothUnion);

    const randomImage = () => Float32Array.from({length: 28 * 28}, () => Math.random());

    const h = 0.001;
    const gradient = point => Utils.gradient(udf, point, h);
    // Sample the same random-image-to-digit paths as the flow-matching demo.
    const training = [];
    start = performance.now();
    for (let i = 0; i < targets.length; i++) {
        if (i % 100 === 0) await stage(`Gradients of the distance field: digit ${i}/${targets.length}, ${seconds(start)} s elapsed`);
        for (let j = 0; j < 2; j++) {
            const source = vec(...pca.proj(randomImage()));
            const t = Math.random();
            const point = source.scale(1 - t).add(targets[i].scale(t));
            training.push({point, gradient: gradient(point)});
        }
    }
    console.log(`${training.length} gradients in ${seconds(start)} s`);

    // Learn the PCA-space gradient; integration follows its negative.
    await stage("Building the network and its gradient...");
    field = NeuralNet.builder()
        .input(components)
        .layer(32)
        .layer(32)
        .layer(components, NeuralNet.ACTIVATIONS.linear)
        .build();
    const trainingStart = performance.now();
    let firstStepTime; // the first step includes the setup, the time left is estimated from the steps after it
    const {theta} = await fitDataAsync(
        training.map(sample => sample.point),
        training.map(sample => sample.gradient),
        field.model,
        {
            epochs: EPOCHS,
            batch: 32,
            optimizer: OPTIMIZERS.ADAMW({learningRate: 0.005}),
            continuationEvery: 10,
            continuationFn: ({ epoch, loss }) => {
                const done = epoch + 1;
                firstStepTime ??= performance.now();
            const left = (performance.now() - firstStepTime) / 1000 / Math.max(1, done - 1) * (EPOCHS - done);
                log(`Training: step ${done}/${EPOCHS}, mini-batch loss ${loss.toFixed(4)}, ${seconds(trainingStart)} s elapsed` +
                    (done > 1 ? `, about ${Math.ceil(left)} s left` : ""));
            },
        },
    );
    field.setWeights(theta);
    ready = true;
    log(`Trained in ${seconds(trainingStart)} s, draw a digit or take a random image, then submit`);
};
train().catch(error => statusLine.error(error));
ui;
