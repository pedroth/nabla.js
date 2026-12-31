const {fitDataAsync, OPTIMIZERS} = DataScience;
const {vec} = NMath;
const network = NeuralNet.builder()
    .input(2)
    .positionalEncoding(2)
    .layer(8)
    .layer(8)
    .layer(1, NeuralNet.ACTIVATIONS.sigmoid)
    .build();
const coordinates = Array.from({length: 28 * 28}, (_, i) =>
    [(i % 28) / 27, 1 - Math.floor(i / 28) / 27]);
const weightKeys = Object.keys(network.weightsMap).sort();
const initialWeights = OPTIMIZERS.ADAMW().initTheta(weightKeys);

// Shared initialization aligns parameter names, but does not make weights translation-invariant.
const fitImage = async pixels => {
    const optimizer = OPTIMIZERS.ADAMW({learningRate: 0.01});
    optimizer.initTheta = () => ({...initialWeights});
    const {theta} = await fitDataAsync(coordinates, pixels, network.model, {
        epochs: 300,
        batch: 32,
        optimizer,
        continuationEvery: 50,
        continuationFn: () => {},
    });
    return theta;
};
const weightVector = theta => vec(...weightKeys.map(key => theta[key]));

const statusLine = IO.status("", {width: 280});
const reconstruction = IO.paintMNIST(new Float32Array(28 * 28));
const image = IO.paintMNIST(new Float32Array(28 * 28));
let model;
let sampleForTarget;
let initializationFailed = false;
let busy = false;

const initialize = () => statusLine.run("Loading MNIST...", async () => {
    const samples = await IO.loadMNIST();
    if (samples.length < 2) throw new Error("At least two MNIST images are required");
    const targets = [];
    for (let i = 0; i < samples.length; i++) {
        statusLine.busy(`Training image networks: ${i + 1}/${samples.length}`);
        targets.push(weightVector(await fitImage(samples[i])));
    }
    sampleForTarget = new Map(targets.map((target, index) => [target, samples[index]]));
    await statusLine.busy("Building nearest-neighbor index...");
    model = HKmeans.new(targets, {rho: 0.1, kmeansIter: 2}).fit();
    return "Ready. Draw or randomize an image, then submit.";
});

const drawing = IO.drawMNIST({
    randomButton: true,
    onSubmit: data => {
        if (!model) {
            if (!initializationFailed) statusLine.busy("Still training; submit again when ready.");
            return;
        }
        if (busy) {
            statusLine.busy("A submitted image is already training.");
            return;
        }
        const pixels = Float32Array.from(data);
        busy = true;
        statusLine.run("Training submitted image...", async () => {
            const theta = await fitImage(pixels);
            network.setWeights(theta);
            reconstruction.update(Float32Array.from(coordinates.map(point => network.eval(point))));
            image.update(sampleForTarget.get(model.findNN(weightVector(theta))));
            return "Showing the submitted image reconstruction and its nearest MNIST sample.";
        }).finally(() => {
            busy = false;
        });
    },
});
const displayImage = visual => {
    const canvas = visual.toVisual().value()[0];
    canvas.DOM.style.display = "block";
    return canvas;
};
const ui = IO.UI(
    statusLine,
    drawing,
    displayImage(reconstruction),
    displayImage(image),
);

initialize().then(() => { initializationFailed = !model; });
ui;
