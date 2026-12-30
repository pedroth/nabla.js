const {fitDataAsync, OPTIMIZERS} = DataScience;
const {clamp} = Utils;
const NEURAL_MODE = "Neural network";
const KERNEL_MODE = "Kernel ridge regression";

// Both generators learn a function from the pixel coordinates to the gray level of one image.
const samples = await IO.loadMNIST();
// MNIST is 28x28 = 784 1-array we want to map it into a [0,1]^2
const coordinates = Array.from(samples[0], (_, i) => [(i % 28) / 27, 1 - Math.floor(i / 28) / 27]);

let mode = NEURAL_MODE;
let example = 32; // 1-based position in the dataset
let sigma = 0.06;
let lambda = 0.01;

const statusLine = IO.status();
const image = IO.paintMNIST([samples[example - 1], new Float32Array(28 * 28)]);
const paint = (sample, predict) => image.update([sample, Float32Array.from(coordinates, predict)]);

// 1. Neural network: trained on all the pixels.
const nn = NeuralNet.builder()
    .input(2)
    .positionalEncoding(2)
    .layer(25)
    .layer(25)
    .layer(1, NeuralNet.ACTIVATIONS.sigmoid)
    .build();
const neuralGenerator = async (sample, checkCurrent) => {
    const epochs = 1000;
    const paintNetwork = theta => {
        nn.setWeights(theta);
        paint(sample, point => nn.eval(point));
    };
    await statusLine.busy("Preparing the neural network...");
    checkCurrent();
    const {theta} = await fitDataAsync(coordinates, Array.from(sample), nn.model, {
        epochs,
        batch: 10,
        optimizer: OPTIMIZERS.ADAMW({learningRate: 0.01}),
        continuationEvery: 25,
        continuationFn: ({epoch, loss, theta}) => {
            checkCurrent();
            paintNetwork(theta);
            statusLine.busy(`Training on example ${example}: ${epoch + 1}/${epochs} (loss ${loss.toFixed(4)})`);
        },
    });
    checkCurrent();
    paintNetwork(theta);
};

// 2. Kernel ridge regression: fitted on 1/4 of the pixels (even rows and columns), it fills in the others.
const trainIndices = coordinates.map((_, i) => i).filter(i => Math.floor(i / 28) % 2 === 0 && (i % 28) % 2 === 0);
const kernelGenerator = sample => {
    const trainXs = trainIndices.map(i => coordinates[i]);
    const trainYs = trainIndices.map(i => sample[i]);
    const model = KernelRegression.new(trainXs, trainYs, {sigma, lambda}).fit();
    paint(sample, point => clamp(model.predict(point)));
};

const generators = {[NEURAL_MODE]: neuralGenerator, [KERNEL_MODE]: kernelGenerator};

// Only the last run counts: a change in the UI makes checkCurrent throw in the previous one, which stops its training.
let currentRun = 0;
// waits for the slider to stop
const generateSoon = IO.debounce(async (sample, run, checkCurrent) => {
    try {
        await generators[mode](sample, checkCurrent);
        if (run === currentRun) statusLine.set(`Example ${example} of ${samples.length}: original (left), generated (right)`);
    } catch (error) {
        if (run === currentRun) statusLine.error(error);
    }
}, 150);
const generate = () => {
    const run = ++currentRun;
    const checkCurrent = () => {
        if (run !== currentRun) throw new Error("Replaced by a newer run");
    };
    const sample = samples[example - 1];
    image.update([sample]); // the original changes right away, the generated image when there is a new one
    generateSoon(sample, run, checkCurrent);
};
generate();

const ui = IO.UI(
    IO.select("Generator:", Object.keys(generators), {
        value: mode,
        onChange: value => { mode = value; generate(); },
    }),
    statusLine,
    image,
    IO.slider("Example:", {
        min: 1,
        max: samples.length,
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
