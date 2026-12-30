const {fitDataAsync, OPTIMIZERS} = DataScience;
const {distance, mean} = Utils;
const PCA_MODE = "PCA (2D)";
const MDS_MODE = "PCA (50D) -> metric MDS (2D)";
const AUTOENCODER_MODE = "PCA (50D) -> autoencoder (2D)";
const dimensions = 50;
const latentDimensions = 2;
const hiddenDimensions = 32;
const epochs = 2000; // training for longer overfits the 1000 faces
const batchSize = 25;
const lambda = 1; // regularization of the MDS decoder
let sigma = 0.5; // kernel width of the MDS decoder, the MDS points are scaled to unit spread
const SIZE = 400;
const faceSize = 32;
const blankFace = () => new Float32Array(faceSize * faceSize * 3);

const statusLine = IO.status();

// An embedding has the 2D points of the images, a decoder from a 2D point to an image, and the last picked point.
const embeddings = {};
const errors = {};
let mode = PCA_MODE;
const progress = {
    [PCA_MODE]: "Loading celebrity faces...",
    [MDS_MODE]: "Waiting for PCA...",
    [AUTOENCODER_MODE]: "Waiting for PCA...",
};
// Await it before a long computation, it lets the browser paint and answer to the clicks even if the embedding is not selected.
const setProgress = async (name, text) => {
    progress[name] = text;
    if (mode === name) statusLine.busy(text);
    await new Promise(resolve => setTimeout(resolve, 100));
};

const image = IO.paintCelebrityFace(blankFace(), SIZE / faceSize);
const decodePoint = point => {
    const embedding = embeddings[mode];
    if (!embedding) return;
    embedding.picked = point;
    image.update(embedding.decode(point));
    statusLine.set(`Decoded point: (${point.map(x => x.toFixed(2)).join(", ")})`);
};
const plot = IO.plotPointCloud([[0, 0]], {color: [0.3, 0.75, 1], radius: 0.015, width: SIZE, height: SIZE, onPick: decodePoint});
plot.hide(); // until PCA is ready

const show = () => {
    const embedding = embeddings[mode];
    if (!embedding) {
        // nothing to pick until the embedding is ready
        plot.hide();
        image.update(blankFace());
        if (errors[mode]) statusLine.error(errors[mode]);
        else statusLine.busy(progress[mode]);
        return;
    }
    plot.show();
    plot.update(embedding.points);
    plot.setMarker(embedding.picked);
    plot.render();
    decodePoint(embedding.picked);
};

// 1. PCA: the first 2 of the 50 components are the 2D embedding.
const pcaEmbedding = (pca, coordinates) => ({
    points: coordinates.map(point => point.slice(0, 2)),
    decode: point => new Float32Array(pca.gen(point).toArray()),
    picked: [0, 0],
});

// 2. Metric MDS of the geodesic distances in the k-nearest-neighbor graph of the PCA coordinates.
// MDS only gives the points, the decoder is a kernel ridge regression from them to the PCA coordinates.
const mdsEmbedding = async (pca, coordinates) => {
    // pca.proj whitens the coordinates (divides by the standard deviation), undo it to keep the distances.
    const latent = coordinates.map(point => point.map((value, i) => value * Math.sqrt(pca.principalValues[i])));
    let graph;
    for (let k = 6; k < latent.length; k++) { // k grows until the graph is connected
        graph = Graph.knn(latent, k, distance);
        if (Object.values(graph.distances(0)).every(Number.isFinite)) break;
    }
    const geodesic = graph.distanceMatrix();
    const maxGeodesic = Math.max(...geodesic.map(row => Math.max(...row)));
    await setProgress(MDS_MODE, "Computing metric MDS...");
    const mds = MetricMDS.new(geodesic.map(row => row.map(d => (d / maxGeodesic) ** 2)), {dim: latentDimensions});
    mds.fit({iterations: 1000, learningRate: 30});
    const raw = mds.embedding();
    const spread = Math.sqrt(raw.flat().reduce((sum, x) => sum + x * x, 0) / (latentDimensions * raw.length));
    const points = raw.map(point => point.map(x => x / spread));

    await setProgress(MDS_MODE, "Fitting kernel ridge regression...");
    const embedding = {
        points,
        picked: mean(points),
        fit: () => {
            const regression = KernelRegression.new(points, coordinates, {sigma, lambda, tolerance: 1e-2, residualTolerance: 2e-2}).fit();
            embedding.decode = point => new Float32Array(pca.gen(regression.gen(point)).toArray());
        },
    };
    embedding.fit();
    return embedding;
};
const refitMds = IO.debounce(() => {
    const embedding = embeddings[MDS_MODE];
    if (!embedding) return; // the first fit uses the new sigma
    embedding.fit();
    if (mode === MDS_MODE) decodePoint(embedding.picked);
}, 150);
const setSigma = value => {
    sigma = value;
    refitMds();
};

// 3. Autoencoder 50 -> 32 -> 2 -> 32 -> 50 on the PCA coordinates.
const autoencoderEmbedding = async (pca, coordinates) => {
    // pca.proj whitens the coordinates (divides by the standard deviation), undo it so that the loss is
    // proportional to the pixel error and the first components matter more than the last ones.
    const scales = pca.principalValues.map(value => Math.sqrt(value / pca.principalValues[0]));
    const data = coordinates.map(point => point.map((value, i) => value * scales[i]));

    const {linear} = NeuralNet.ACTIVATIONS;
    const autoencoder = NeuralNet.builder()
        .input(dimensions)
        .layer(hiddenDimensions)
        .layer(latentDimensions, linear)
        .layer(hiddenDimensions)
        .layer(dimensions, linear)
        .build();
    const {theta} = await fitDataAsync(data, data, autoencoder.model, {
        epochs,
        batch: batchSize,
        optimizer: OPTIMIZERS.ADAMW({learningRate: 0.003}),
        continuationEvery: 4, // short steps, the page must answer to the clicks while it trains
        continuationFn: ({epoch, loss}) => {
            // not awaited, it would slow down the training
            setProgress(AUTOENCODER_MODE, `Training autoencoder: ${epoch + 1}/${epochs} (mini-batch loss ${loss.toFixed(3)})`);
        },
    });
    if (Object.values(theta).some(value => !Number.isFinite(value))) throw new Error("Training produced non-finite weights");

    // The encoder is the first two layers of the autoencoder and the decoder the last two, they share its weights.
    const encoder = NeuralNet.builder().input(dimensions).layer(hiddenDimensions).layer(latentDimensions, linear).build();
    encoder.setWeights(theta);
    const decoder = NeuralNet.builder().input(latentDimensions).layer(hiddenDimensions).layer(dimensions, linear).build();
    decoder.setWeights(Object.fromEntries(Object.keys(decoder.weightsMap).map(key => [
        key,
        theta[key.replace(/^([Wb])(\d+)_/, (_, prefix, layer) => `${prefix}${Number(layer) + 2}_`)],
    ])));

    const points = data.map(point => Array.from(encoder.eval(point)));
    return {
        points,
        decode: point => {
            const decoded = Array.from(decoder.eval(point));
            return new Float32Array(pca.gen(decoded.map((value, i) => value / scales[i])).toArray());
        },
        picked: mean(points),
    };
};

// Computes an embedding and shows it if it is the selected one.
const prepare = async (name, text, compute) => {
    try {
        await setProgress(name, text);
        embeddings[name] = await compute();
    } catch (error) {
        errors[name] = error;
        if (mode !== name) console.error(`Could not compute ${name}:`, error); // show logs it when it is selected
    }
    if (mode === name) show();
};
const initialize = async () => {
    let pca, coordinates;
    await prepare(PCA_MODE, "Loading celebrity faces...", async () => {
        const samples = await IO.loadCelebrityFaces();
        await setProgress(PCA_MODE, `Computing PCA of ${samples.length} faces, the page freezes for some seconds...`);
        pca = PCA.new(samples, dimensions);
        coordinates = samples.map(sample => pca.proj(sample));
        return pcaEmbedding(pca, coordinates);
    });
    if (!embeddings[PCA_MODE]) {
        // the other embeddings need the PCA
        errors[MDS_MODE] = errors[AUTOENCODER_MODE] = errors[PCA_MODE];
        if (mode !== PCA_MODE) show();
        return;
    }
    setProgress(AUTOENCODER_MODE, "Waiting for metric MDS...");
    await prepare(MDS_MODE, "Computing geodesic distances...", () => mdsEmbedding(pca, coordinates));
    await prepare(AUTOENCODER_MODE, "Preparing autoencoder...", () => autoencoderEmbedding(pca, coordinates));
};
initialize();

const ui = IO.UI(
    IO.row(plot, image),
    IO.select("Embedding:", [PCA_MODE, MDS_MODE, AUTOENCODER_MODE], {
        value: mode,
        onChange: value => { mode = value; show(); },
    }),
    IO.slider("MDS decoder sigma (sharp - smooth):", {
        min: 0.05,
        max: 1,
        step: 0.05,
        value: sigma,
        onChange: setSigma,
    }),
    statusLine,
);
ui;
