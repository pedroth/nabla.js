const {OPTIMIZERS} = DataScience;
const {clamp} = Utils;
const NEURAL_MODE = "Neural network";
const KERNEL_MODE = "Kernel ridge regression";
const FACE_COUNT = 1000;

// An image is a function from the pixel coordinates to the color. Both methods learn the functions of two faces,
// and interpolate between what they learned.
const faceSize = 32;
const coordinates = Array.from({length: faceSize * faceSize}, (_, i) => [
    (i % faceSize) / (faceSize - 1),
    1 - Math.floor(i / faceSize) / (faceSize - 1),
]);
const colorsOf = face => coordinates.map((_, i) => [face[3 * i], face[3 * i + 1], face[3 * i + 2]]);

let samples; // loaded the first time it is needed
let mode = NEURAL_MODE;
let exampleA = 32; // 1-based positions in the dataset
let exampleB = 88;
let t = 0;
let sigma = 0.06;
let lambda = 0.01;

const statusLine = IO.status();
// the interpolation is between the two originals
const [imageA, image, imageB] = [0, 1, 2].map(() => IO.paintCelebrityFace(new Float32Array(faceSize * faceSize * 3), 8));
const showOriginals = () => {
    imageA.update(samples[exampleA - 1]);
    imageB.update(samples[exampleB - 1]);
};

// 1. Neural network: trained on all the pixels of each face, interpolates the weights.
const nn = NeuralNet.builder()
    .input(2)
    .positionalEncoding(2)
    .layer(25)
    .layer(25)
    .layer(3, NeuralNet.ACTIVATIONS.sigmoid)
    .build();
const evaluate = () => Float32Array.from(coordinates.flatMap(point => Array.from(nn.eval(point))));
const generateWith = weights => {
    nn.setWeights(weights);
    return evaluate();
};
const trainedWeights = new Map(); // face -> weights, so each face is trained only once
const trainFace = async (face, checkCurrent) => {
    if (trainedWeights.has(face)) return trainedWeights.get(face);
    await statusLine.busy(`Preparing the network of face ${face}...`);
    checkCurrent();
    const theta = await IO.train(coordinates, colorsOf(samples[face - 1]), nn, {
        label: `Training on face ${face}`,
        progress: statusLine.busy,
        check: checkCurrent,
        onStep: () => image.update(evaluate()),
        epochs: 1000,
        batch: 20,
        optimizer: OPTIMIZERS.ADAMW({learningRate: 0.01}),
        continuationEvery: 25,
    });
    trainedWeights.set(face, theta);
    return theta;
};
const neuralInterpolation = async checkCurrent => {
    const weightsA = await trainFace(exampleA, checkCurrent);
    const weightsB = await trainFace(exampleB, checkCurrent);
    return t => generateWith(Object.fromEntries(Object.keys(weightsA).map(key =>
        [key, (1 - t) * weightsA[key] + t * weightsB[key]])));
};

// 2. Kernel ridge regression: one model per color channel, fitted on 1/4 of the pixels (even rows and columns),
// interpolates the predictions.
const trainIndices = coordinates.map((_, i) => i).filter(i => Math.floor(i / faceSize) % 2 === 0 && (i % faceSize) % 2 === 0);
const kernelInterpolation = async checkCurrent => {
    await statusLine.busy("Fitting the kernel ridge regressions...");
    checkCurrent();
    const trainXs = trainIndices.map(i => coordinates[i]);
    const [predictionsA, predictionsB] = [exampleA, exampleB].map(face => {
        const colors = colorsOf(samples[face - 1]);
        const channels = [0, 1, 2].map(channel =>
            KernelRegression.new(trainXs, trainIndices.map(i => colors[i][channel]), {sigma, lambda}).fit());
        return coordinates.flatMap(point => channels.map(model => model.predict(point)));
    });
    return t => Float32Array.from(predictionsA, (a, i) => clamp((1 - t) * a + t * predictionsB[i]));
};

const methods = {[NEURAL_MODE]: neuralInterpolation, [KERNEL_MODE]: kernelInterpolation};

let interpolate; // t -> face, undefined while it is not ready
const showInterpolation = () => {
    if (interpolate) image.update(interpolate(t));
};

// Only the last run counts: a change in the UI makes checkCurrent throw in the previous one, which stops its training.
const recompute = IO.latest(async checkCurrent => {
    if (!samples) {
        await statusLine.busy("Loading celebrity faces...");
        const faces = await IO.loadCelebrityFaces(FACE_COUNT);
        if (faces.length < FACE_COUNT) throw new Error(`At least ${FACE_COUNT} faces are required`);
        samples = faces;
        showOriginals();
        checkCurrent();
    }
    const result = await methods[mode](checkCurrent);
    checkCurrent();
    interpolate = result;
    showInterpolation();
    return `Face ${exampleA} (left), interpolation (middle), face ${exampleB} (right)`;
}, {status: statusLine});
const compute = () => {
    interpolate = undefined;
    if (samples) showOriginals(); // they change right away, the interpolation when there is a new one
    recompute();
};
compute();

const ui = IO.UI(
    IO.select("Method:", Object.keys(methods), {value: mode, onChange: value => { mode = value; compute(); }}),
    statusLine,
    IO.row(imageA, image, imageB),
    IO.slider("t:", {
        min: 0,
        max: 1,
        step: 0.01,
        value: t,
        onChange: value => { t = value; showInterpolation(); },
    }),
    IO.slider("Example A (left):", {
        min: 1,
        max: FACE_COUNT,
        step: 1,
        value: exampleA,
        onChange: value => { exampleA = value; compute(); },
    }),
    IO.slider("Example B (right):", {
        min: 1,
        max: FACE_COUNT,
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
