const {fitDataAsync, OPTIMIZERS} = DataScience;
const PCA_MODE = "PCA (50D)";
const AUTOENCODER_MODE = "PCA (50D) -> autoencoder (10D)";
const dimensions = 50; // PCA components, the input of the autoencoder
const codeDimensions = 10; // bottleneck of the autoencoder

let pca, coordinates; // set by initialize
let mode = PCA_MODE;
let drawn; // the last submitted drawing
const statusLine = IO.status("", {width: 280});
const image = IO.paintMNIST(new Float32Array(28 * 28));

// A method maps a drawing to its reconstruction.
// 1. PCA: projection on the 50 components and back.
const pcaMethod = () => data => new Float32Array(pca.gen(pca.proj(data)).toArray());

// 2. Autoencoder 50 -> 32 -> 10 -> 32 -> 50 on the 50 PCA coordinates: the digit is compressed to the 10 bottleneck values.
// The relu layers around the bottleneck let it learn a curved surface, where PCA can only keep a flat one.
const autoencoderMethod = async setProgress => {
    const epochs = 2000;
    const hiddenDimensions = 32;
    const {linear} = NeuralNet.ACTIVATIONS;
    const network = NeuralNet.builder()
        .input(dimensions)
        .layer(hiddenDimensions)
        .layer(codeDimensions, linear)
        .layer(hiddenDimensions)
        .layer(dimensions, linear)
        .build();
    // pca.proj gives standardized coordinates, where every component counts the same. Scaled back by the standard
    // deviation of its component, the error of the network is the error in pixels: the network spends its 10 values
    // on the strokes that matter, not on the faint details of the last components.
    const deviations = pca.principalValues.map(value => Math.sqrt(value));
    const toPixelScale = point => point.map((value, i) => value * deviations[i]);
    const fromPixelScale = point => Array.from(point, (value, i) => value / deviations[i]);
    const scaled = coordinates.map(toPixelScale);
    const {theta} = await fitDataAsync(scaled, scaled, network.model, {
        epochs,
        batch: 100,
        optimizer: OPTIMIZERS.ADAMW({learningRate: 0.01}),
        continuationEvery: 4, // short steps, the page must answer to the clicks while it trains
        continuationFn: ({epoch, loss}) => setProgress(`Training autoencoder: ${epoch + 1}/${epochs} (mini-batch loss ${loss.toFixed(3)})`),
    });
    if (Object.values(theta).some(value => !Number.isFinite(value))) throw new Error("Training produced non-finite weights");
    network.setWeights(theta);
    return data => {
        const decoded = fromPixelScale(network.eval(toPixelScale(pca.proj(data))));
        if (decoded.some(value => !Number.isFinite(value))) throw new Error("Autoencoder produced non-finite coordinates");
        return new Float32Array(pca.gen(decoded).toArray());
    };
};

const methods = {
    [PCA_MODE]: {create: pcaMethod, progress: "Preparing PCA..."},
    [AUTOENCODER_MODE]: {create: autoencoderMethod, progress: "Preparing autoencoder..."},
};

const show = () => {
    const {reconstruct, progress} = methods[mode];
    if (!reconstruct) {
        image.update(new Float32Array(28 * 28));
        return statusLine.busy(progress);
    }
    if (!drawn) return statusLine.set("Ready. Draw a digit, then submit.");
    try {
        image.update(reconstruct(drawn));
        statusLine.set(`Showing the ${mode === PCA_MODE ? "PCA" : "autoencoder"} reconstruction.`);
    } catch (error) {
        statusLine.error(error);
    }
};

// Each method is created the first time it is selected, and shown if it is still the selected one when it is ready.
const select = async name => {
    mode = name;
    if (!pca) return; // initialize selects the mode when it ends
    const method = methods[name];
    await show();
    if (method.reconstruct || method.running) return;
    method.running = true;
    try {
        method.reconstruct = await method.create(text => {
            method.progress = text;
            if (mode === name) statusLine.busy(text);
        });
        if (mode === name) show();
    } catch (error) {
        if (mode === name) statusLine.error(error);
        else console.error(error); // selecting it again tries again
    }
    method.running = false;
};

// Loads the digits and computes the PCA that both methods use.
const initialize = async () => {
    await statusLine.run("Loading the digits...", async () => {
        const samples = await IO.loadMNIST();
        await statusLine.busy(`Computing PCA of ${samples.length} digits, the page freezes for some seconds...`);
        const newPca = PCA.new(samples, dimensions);
        coordinates = samples.map(sample => newPca.proj(sample));
        pca = newPca;
    });
    if (pca) select(mode);
};
initialize();

const drawing = IO.drawMNIST({
    onSubmit: data => {
        drawn = Float32Array.from(data);
        if (methods[mode].reconstruct) show();
        else if (pca) statusLine.busy(`${methods[mode].progress} The drawing is shown when it is ready.`);
    },
});
const displayImage = () => {
    const canvas = image.toVisual().value()[0];
    canvas.DOM.style.display = "block";
    return canvas;
};
const ui = IO.UI(
    IO.select("Method:", Object.keys(methods), {value: mode, onChange: select}),
    statusLine,
    drawing,
    displayImage(),
);
ui;
