const {OPTIMIZERS} = DataScience;
const PCA_MODE = "PCA (10D)";
const AUTOENCODER_MODE = "PCA (50D) -> autoencoder (10D)";
const dimensions = 50;
const latentDimensions = 10;

let pca, coordinates; // set by prepare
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
    await IO.train(coordinates, coordinates, autoencoder, {
        label: "Training autoencoder",
        progress: setProgress,
        epochs,
        batch: 100,
        optimizer: OPTIMIZERS.ADAMW({learningRate: 0.003}),
        continuationEvery: 4, // short steps, the page must answer to the sliders while it trains
    });

    // The encoder is the first layer of the autoencoder and the decoder the last two, with their weights.
    const encoder = autoencoder.slice(0, 1);
    const decoder = autoencoder.slice(1);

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

// Loads the images and computes the PCA that both decoders use.
const prepare = async progress => {
    await progress("Loading the digits...");
    const samples = await IO.loadMNIST();
    await progress(`Computing PCA of ${samples.length} digits, the page freezes for some seconds...`);
    pca = PCA.new(samples, dimensions);
    coordinates = samples.map(sample => pca.proj(sample));
};

// Each decoder is created the first time it is selected.
const loader = IO.lazy((name, progress) => decoders[name].create(progress), {
    status: statusLine,
    prepare,
    message: name => decoders[name].progress,
    hide: () => image.update(new Float32Array(28 * 28)),
    show: decode => {
        image.update(decode(sliderValues));
        return "Ready. Use the sliders to explore, in standard deviations from the mean.";
    },
});
loader.select(PCA_MODE);

const ui = IO.UI(
    IO.select("Decoder:", Object.keys(decoders), {value: PCA_MODE, onChange: loader.select}),
    statusLine,
    image,
    ...sliderValues.map((_, k) => (IO.slider(`w_${k + 1}:`, {
        min: -3,
        max: 3,
        step: 0.01,
        value: 0,
        onChange: value => {
            sliderValues[k] = value;
            loader.refresh();
        },
    }))),
);
ui;
