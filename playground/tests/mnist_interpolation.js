const {fitDataAsync, OPTIMIZERS} = DataScience;
const {clamp} = Utils;
const KERNEL_MODE = "Kernel ridge regression";
const NEURAL_MODE = "Neural network";

// An image is a function from the pixel coordinates to the gray level. Both methods learn the functions of two images,
// and interpolate between what they learned.
const samples = await IO.loadMNIST();
// MNIST is 28x28 = 784 1-array we want to map it into a [0,1]^2
const coordinates = Array.from(samples[0], (_, i) => [(i % 28) / 27, 1 - Math.floor(i / 28) / 27]);

let mode = KERNEL_MODE;
let exampleA = 32; // 1-based positions in the dataset
let exampleB = 88;
let t = 0;
let sigma = 0.06;
let lambda = 0.01;

const statusLine = IO.status();
let middle = new Float32Array(28 * 28); // the interpolation, between the two originals
const image = IO.paintMNIST([samples[exampleA - 1], middle, samples[exampleB - 1]]);
const paint = () => image.update([samples[exampleA - 1], middle, samples[exampleB - 1]]);

// 1. Kernel ridge regression: fitted on 1/4 of the pixels (even rows and columns), interpolates the predictions.
const trainIndices = coordinates.map((_, i) => i).filter(i => Math.floor(i / 28) % 2 === 0 && (i % 28) % 2 === 0);
const kernelInterpolation = () => {
    const trainXs = trainIndices.map(i => coordinates[i]);
    const [predictionsA, predictionsB] = [exampleA, exampleB].map(example => {
        const trainYs = trainIndices.map(i => samples[example - 1][i]);
        const model = KernelRegression.new(trainXs, trainYs, {sigma, lambda}).fit();
        return coordinates.map(point => model.predict(point));
    });
    return t => Float32Array.from(coordinates, (_, i) =>
        clamp((1 - t) * predictionsA[i] + t * predictionsB[i]));
};

// 2. Neural network: trained on all the pixels of each image, interpolates the weights.
const nn = NeuralNet.builder()
    .input(2)
    .positionalEncoding(2)
    .layer(25)
    .layer(25)
    .layer(1, NeuralNet.ACTIVATIONS.sigmoid)
    .build();
const generateWith = weights => {
    nn.setWeights(weights);
    return Float32Array.from(coordinates, point => nn.eval(point));
};
const trainedWeights = new Map(); // example -> weights, so each example is trained only once
const trainExample = async (example, checkCurrent) => {
    if (trainedWeights.has(example)) return trainedWeights.get(example);
    const epochs = 1000;
    await statusLine.busy(`Preparing the network of example ${example}...`);
    checkCurrent();
    const {theta} = await fitDataAsync(coordinates, Array.from(samples[example - 1]), nn.model, {
        epochs,
        batch: 20,
        optimizer: OPTIMIZERS.ADAMW({learningRate: 0.01}),
        continuationEvery: 25,
        continuationFn: ({epoch, loss, theta}) => {
            checkCurrent();
            middle = generateWith(theta);
            paint();
            statusLine.busy(`Training on example ${example}: ${epoch + 1}/${epochs} (loss ${loss.toFixed(4)})`);
        },
    });
    checkCurrent();
    trainedWeights.set(example, theta);
    return theta;
};
const neuralInterpolation = async checkCurrent => {
    const weightsA = await trainExample(exampleA, checkCurrent);
    const weightsB = await trainExample(exampleB, checkCurrent);
    return t => generateWith(Object.fromEntries(Object.keys(weightsA).map(key =>
        [key, (1 - t) * weightsA[key] + t * weightsB[key]])));
};

const methods = {[KERNEL_MODE]: kernelInterpolation, [NEURAL_MODE]: neuralInterpolation};

let interpolate; // t -> image, undefined while it is not ready
const showInterpolation = () => {
    if (!interpolate) return;
    middle = interpolate(t);
    paint();
};

// Only the last run counts: a change in the UI makes checkCurrent throw in the previous one, which stops its training.
let currentRun = 0;
// waits for the slider to stop
const computeSoon = IO.debounce(async (run, checkCurrent) => {
    try {
        const result = await methods[mode](checkCurrent);
        checkCurrent();
        interpolate = result;
        showInterpolation();
        statusLine.set(`Example ${exampleA} (left), interpolation (middle), example ${exampleB} (right)`);
    } catch (error) {
        if (run === currentRun) statusLine.error(error);
    }
}, 150);
const compute = () => {
    const run = ++currentRun;
    const checkCurrent = () => {
        if (run !== currentRun) throw new Error("Replaced by a newer run");
    };
    interpolate = undefined;
    paint(); // the originals change right away, the interpolation when there is a new one
    computeSoon(run, checkCurrent);
};
compute();

const ui = IO.UI(
    IO.select("Method:", Object.keys(methods), {value: mode, onChange: value => { mode = value; compute(); }}),
    statusLine,
    image,
    IO.slider("t:", {
        min: 0,
        max: 1,
        step: 0.01,
        value: t,
        onChange: value => { t = value; showInterpolation(); },
    }),
    IO.slider("Example A (left):", {
        min: 1,
        max: samples.length,
        step: 1,
        value: exampleA,
        onChange: value => { exampleA = value; compute(); },
    }),
    IO.slider("Example B (right):", {
        min: 1,
        max: samples.length,
        step: 1,
        value: exampleB,
        onChange: value => { exampleB = value; compute(); },
    }),
    IO.slider("Kernel sigma:", {
        min: 0.02,
        max: 0.2,
        step: 0.01,
        value: sigma,
        onChange: value => { sigma = value; if (mode === KERNEL_MODE) compute(); },
    }),
    IO.slider("Kernel lambda:", {
        min: 0.01,
        max: 0.5,
        step: 0.01,
        value: lambda,
        onChange: value => { lambda = value; if (mode === KERNEL_MODE) compute(); },
    }),
);
ui;
