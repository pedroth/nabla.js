const {OPTIMIZERS} = DataScience;
const PCA_MODE = "PCA (50D)";
const AUTOENCODER_MODE = "PCA (50D) -> autoencoder (10D)";
const dimensions = 50; // PCA components, the input of the autoencoder
const codeDimensions = 10; // bottleneck of the autoencoder

let pca, coordinates; // set by prepare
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
    await IO.train(scaled, scaled, network, {
        label: "Training autoencoder",
        progress: setProgress,
        epochs,
        batch: 100,
        optimizer: OPTIMIZERS.ADAMW({learningRate: 0.01}),
        continuationEvery: 4, // short steps, the page must answer to the clicks while it trains
    });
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

// Loads the images and computes the PCA that both methods use.
const prepare = async progress => {
    await progress("Loading the digits...");
    const samples = await IO.loadMNIST();
    await progress(`Computing PCA of ${samples.length} digits, the page freezes for some seconds...`);
    pca = PCA.new(samples, dimensions);
    coordinates = samples.map(sample => pca.proj(sample));
};

// Each method is created the first time it is selected.
const loader = IO.lazy((name, progress) => methods[name].create(progress), {
    status: statusLine,
    prepare,
    message: name => methods[name].progress,
    hide: () => image.update(new Float32Array(28 * 28)),
    show: (reconstruct, name) => {
        if (!drawn) return "Ready. Draw a digit, then submit.";
        image.update(reconstruct(drawn));
        return `Showing the ${name === PCA_MODE ? "PCA" : "autoencoder"} reconstruction.`;
    },
});
loader.select(PCA_MODE);

const drawing = IO.drawMNIST({
    onSubmit: data => {
        drawn = Float32Array.from(data);
        loader.refresh(); // while the method is not ready, it shows the drawing when it is
    },
});
const displayImage = () => {
    const canvas = image.toVisual().value()[0];
    canvas.DOM.style.display = "block";
    return canvas;
};
const ui = IO.UI(
    IO.select("Method:", Object.keys(methods), {value: PCA_MODE, onChange: loader.select}),
    statusLine,
    drawing,
    displayImage(),
);
ui;
