const {fitDataAsync, OPTIMIZERS} = DataScience;
const PCA_MODE = "PCA (10D)";
const AUTOENCODER_MODE = "PCA (50D) -> autoencoder (10D)";
const dimensions = 50;
const latentDimensions = 10;

let pca, coordinates; // set by initialize
let mode = PCA_MODE;
const sliderValues = new Array(latentDimensions).fill(0); // in standard deviations from the mean, shared by the decoders
const statusLine = IO.status("", {width: 400});
const image = IO.paintMNIST(new Float32Array(28 * 28));

// A decoder maps the slider values to an image.
// 1. PCA: the first 10 of the 50 components. pca.gen already takes its coordinates in standard deviations.
const pcaDecoder = () => values => new Float32Array(pca.gen(values).toArray());

// 2. Autoencoder 50 -> 10 -> 32 -> 50 on the PCA coordinates, the sliders move in its bottleneck.
const autoencoderDecoder = async setProgress => {
    const hiddenDimensions = 32;
    const epochs = 2000;
    const {linear} = NeuralNet.ACTIVATIONS;
    const autoencoder = NeuralNet.builder()
        .input(dimensions)
        .layer(latentDimensions, linear)
        .layer(hiddenDimensions)
        .layer(dimensions, linear)
        .build();
    const {theta} = await fitDataAsync(coordinates, coordinates, autoencoder.model, {
        epochs,
        batch: 100,
        optimizer: OPTIMIZERS.ADAMW({learningRate: 0.003}),
        continuationEvery: 4, // short steps, the page must answer to the sliders while it trains
        continuationFn: ({epoch, loss}) => setProgress(`Training autoencoder: ${epoch + 1}/${epochs} (mini-batch loss ${loss.toFixed(3)})`),
    });
    if (Object.values(theta).some(value => !Number.isFinite(value))) throw new Error("Training produced non-finite weights");

    // The encoder is the first layer of the autoencoder and the decoder the last two, they share its weights.
    const encoder = NeuralNet.builder().input(dimensions).layer(latentDimensions, linear).build();
    encoder.setWeights(theta);
    const decoder = NeuralNet.builder().input(latentDimensions).layer(hiddenDimensions).layer(dimensions, linear).build();
    decoder.setWeights(Object.fromEntries(Object.keys(decoder.weightsMap).map(key => [
        key,
        theta[key.replace(/^([Wb])(\d+)_/, (_, prefix, layer) => `${prefix}${Number(layer) + 1}_`)],
    ])));

    // Mean and standard deviation of each bottleneck value over the images, the units of the sliders.
    const latents = coordinates.map(point => Array.from(encoder.eval(point)));
    const average = values => values.reduce((sum, x) => sum + x, 0) / values.length;
    const means = sliderValues.map((_, k) => average(latents.map(latent => latent[k])));
    const deviations = means.map((mean, k) => Math.sqrt(average(latents.map(latent => (latent[k] - mean) ** 2))));
    return values => {
        const latent = values.map((value, k) => means[k] + value * deviations[k]);
        return new Float32Array(pca.gen(Array.from(decoder.eval(latent))).toArray());
    };
};

const decoders = {
    [PCA_MODE]: {create: pcaDecoder, progress: "Preparing PCA..."},
    [AUTOENCODER_MODE]: {create: autoencoderDecoder, progress: "Preparing autoencoder..."},
};

const show = () => {
    const {decode, progress} = decoders[mode];
    if (!decode) {
        image.update(new Float32Array(28 * 28));
        return statusLine.busy(progress);
    }
    image.update(decode(sliderValues));
    statusLine.set("Ready. Use the sliders to explore, in standard deviations from the mean.");
};

// Each decoder is created the first time it is selected, and shown if it is still the selected one when it is ready.
const select = async name => {
    mode = name;
    if (!pca) return; // initialize selects the mode when it ends
    const decoder = decoders[name];
    await show();
    if (decoder.decode || decoder.running) return;
    decoder.running = true;
    try {
        decoder.decode = await decoder.create(text => {
            decoder.progress = text;
            if (mode === name) statusLine.busy(text);
        });
        if (mode === name) show();
    } catch (error) {
        if (mode === name) statusLine.error(error);
        else console.error(error); // selecting it again tries again
    }
    decoder.running = false;
};

// Loads the images and computes the PCA that both decoders use.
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

const ui = IO.UI(
    IO.select("Decoder:", Object.keys(decoders), {value: mode, onChange: select}),
    statusLine,
    image,
    ...sliderValues.map((_, k) => (IO.slider(`w_${k + 1}:`, {
        min: -3,
        max: 3,
        step: 0.01,
        value: 0,
        onChange: value => {
            sliderValues[k] = value;
            if (decoders[mode].decode) show();
        },
    }))),
);
ui;
