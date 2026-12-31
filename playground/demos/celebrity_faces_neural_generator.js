const {OPTIMIZERS} = DataScience;
const {clamp} = Utils;
const NEURAL_MODE = "Neural network";
const KERNEL_MODE = "Kernel ridge regression";
const FACE_COUNT = 1000;

// Both generators learn a function from the pixel coordinates to the color of one face.
const faceSize = 32;
const coordinates = Array.from({length: faceSize * faceSize}, (_, i) => [
    (i % faceSize) / (faceSize - 1),
    1 - Math.floor(i / faceSize) / (faceSize - 1),
]);

let samples; // loaded the first time it is needed
let mode = NEURAL_MODE;
let example = 32; // 1-based position in the dataset
let sigma = 0.06;
let lambda = 0.01;

const statusLine = IO.status();
const [original, image] = [0, 1].map(() => IO.paintCelebrityFace(new Float32Array(faceSize * faceSize * 3), 8));
const colorsOf = face => coordinates.map((_, i) => [face[3 * i], face[3 * i + 1], face[3 * i + 2]]);
// predict: pixel coordinates -> RGB
const paint = predict => image.update(Float32Array.from(coordinates.flatMap(point => Array.from(predict(point)))));

// 1. Neural network: trained on all the pixels.
const nn = NeuralNet.builder()
    .input(2)
    .positionalEncoding(2)
    .layer(25)
    .layer(25)
    .layer(3, NeuralNet.ACTIVATIONS.sigmoid)
    .build();
const neuralGenerator = async (colors, checkCurrent) => {
    const paintNetwork = () => paint(point => nn.eval(point));
    await statusLine.busy("Preparing the neural network...");
    checkCurrent();
    await IO.train(coordinates, colors, nn, {
        label: `Training on face ${example}`,
        progress: statusLine.busy,
        check: checkCurrent,
        onStep: paintNetwork,
        epochs: 1000,
        batch: 10,
        optimizer: OPTIMIZERS.ADAMW({learningRate: 0.01}),
        continuationEvery: 25,
    });
    paintNetwork();
};

// 2. Kernel ridge regression: one model per color channel, fitted on 1/4 of the pixels (even rows and columns),
// it fills in the others.
const trainIndices = coordinates.map((_, i) => i).filter(i => Math.floor(i / faceSize) % 2 === 0 && (i % faceSize) % 2 === 0);
const kernelGenerator = async (colors, checkCurrent) => {
    await statusLine.busy("Fitting the kernel ridge regressions...");
    checkCurrent();
    const trainXs = trainIndices.map(i => coordinates[i]);
    const channels = [0, 1, 2].map(channel =>
        KernelRegression.new(trainXs, trainIndices.map(i => colors[i][channel]), {sigma, lambda}).fit());
    paint(point => channels.map(model => clamp(model.predict(point))));
};

const generators = {[NEURAL_MODE]: neuralGenerator, [KERNEL_MODE]: kernelGenerator};

// Only the last run counts: a change in the UI makes checkCurrent throw in the previous one, which stops its training.
const regenerate = IO.latest(async checkCurrent => {
    if (!samples) {
        await statusLine.busy("Loading celebrity faces...");
        const faces = await IO.loadCelebrityFaces(FACE_COUNT);
        if (faces.length < FACE_COUNT) throw new Error(`At least ${FACE_COUNT} faces are required`);
        samples = faces;
        original.update(samples[example - 1]);
        checkCurrent();
    }
    await generators[mode](colorsOf(samples[example - 1]), checkCurrent);
    return `Face ${example} of ${FACE_COUNT}: original (left), generated (right)`;
}, {status: statusLine});
const generate = () => {
    if (samples) original.update(samples[example - 1]); // it changes right away, the generated face when there is a new one
    regenerate();
};
generate();

const ui = IO.UI(
    IO.select("Generator:", Object.keys(generators), {
        value: mode,
        onChange: value => { mode = value; generate(); },
    }),
    statusLine,
    IO.row(original, image),
    IO.slider("Example:", {
        min: 1,
        max: FACE_COUNT,
        step: 1,
        value: example,
        onChange: value => { example = value; generate(); },
    }),
    IO.slider("Kernel sigma:", {
        min: 0.02,
        max: 0.2,
        step: 0.01,
        value: sigma,
        onChange: value => { sigma = value; if (mode === KERNEL_MODE) generate(); },
    }),
    IO.slider("Kernel lambda:", {
        min: 0.01,
        max: 0.5,
        step: 0.01,
        value: lambda,
        onChange: value => { lambda = value; if (mode === KERNEL_MODE) generate(); },
    }),
);
ui;
