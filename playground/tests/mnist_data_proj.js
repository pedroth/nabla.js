const {mat} = NMath;
const {fitDataAsync, OPTIMIZERS} = DataScience;
const {distance} = Utils;
const PCA_MODE = "PCA (3D)";
const RANDOM_MODE = "Random projection (50D) -> PCA (3D)";
const MDS_MODE = "PCA (50D) -> metric MDS (3D)";
const AUTOENCODER_MODE = "PCA (50D) -> autoencoder (3D)";
const dimensions = 50;
const latentDimensions = 3;

let samples, pca, coordinates; // set by initialize

// 1. PCA: the first 3 of the 50 components.
const pcaProjection = () => coordinates.map(point => point.slice(0, latentDimensions));

// 2. Gaussian random projection from 784 to 50 dimensions, it almost preserves the distances. Then PCA to 3 dimensions.
const randomProjection = () => {
    // scaled by 1 / sqrt(50) to preserve the lengths
    const R = mat.random(dimensions, samples[0].length, {distribution: "gaussian"}).scale(1 / Math.sqrt(dimensions));
    const Y = R.prod(mat.ofVectors(samples)); // one column per sample
    const projected = samples.map((_, j) => Array.from({length: dimensions}, (_, i) => Y.get(i, j)));
    const projectedPca = PCA.new(projected, latentDimensions);
    return projected.map(point => projectedPca.proj(point));
};

// 3. Metric MDS of the geodesic distances in the k-nearest-neighbor graph of the PCA coordinates.
const mdsProjection = () => {
    // pca.proj whitens the coordinates (divides by the standard deviation), undo it to keep the distances.
    const latent = coordinates.map(point => point.map((value, i) => value * Math.sqrt(pca.principalValues[i])));
    let graph;
    for (let k = 6; k < latent.length; k++) { // k grows until the graph is connected
        graph = Graph.knn(latent, k, distance);
        if (Object.values(graph.distances(0)).every(Number.isFinite)) break;
    }
    const geodesic = graph.distanceMatrix();
    const maxGeodesic = Math.max(...geodesic.map(row => Math.max(...row)));
    // 3D points whose squared distances match the squared geodesic distances, found with gradient descent.
    const mds = MetricMDS.new(geodesic.map(row => row.map(d => (d / maxGeodesic) ** 2)), {dim: latentDimensions});
    const losses = mds.fit({iterations: 1000, learningRate: 30});
    console.log(`MDS stress: ${losses[0].toExponential(2)} -> ${losses[losses.length - 1].toExponential(2)}`);
    return mds.embedding();
};

// 4. Autoencoder 50 -> 32 -> 3 -> 32 -> 50 on the PCA coordinates, the projection is its bottleneck.
const autoencoderProjection = async setProgress => {
    const hiddenDimensions = 32;
    const epochs = 1500;
    const {linear} = NeuralNet.ACTIVATIONS;
    const autoencoder = NeuralNet.builder()
        .input(dimensions)
        .layer(hiddenDimensions)
        .layer(latentDimensions, linear)
        .layer(hiddenDimensions)
        .layer(dimensions, linear)
        .build();
    const {theta} = await fitDataAsync(coordinates, coordinates, autoencoder.model, {
        epochs,
        batch: 100,
        optimizer: OPTIMIZERS.ADAMW({learningRate: 0.003}),
        continuationEvery: 4, // short steps, the page must answer to the clicks while it trains
        continuationFn: ({epoch, loss}) => setProgress(`Training autoencoder: ${epoch + 1}/${epochs} (mini-batch loss ${loss.toFixed(3)})`),
    });
    if (Object.values(theta).some(value => !Number.isFinite(value))) throw new Error("Training produced non-finite weights");

    // The encoder is the first two layers of the autoencoder, so it shares their weights.
    const encoder = NeuralNet.builder().input(dimensions).layer(hiddenDimensions).layer(latentDimensions, linear).build();
    encoder.setWeights(theta);
    return coordinates.map(point => Array.from(encoder.eval(point)));
};

const projections = {
    [PCA_MODE]: {compute: pcaProjection, progress: "Projecting..."},
    [RANDOM_MODE]: {compute: randomProjection, progress: "Computing random projection..."},
    [MDS_MODE]: {compute: mdsProjection, progress: "Computing metric MDS (the page freezes for a moment)..."},
    [AUTOENCODER_MODE]: {compute: autoencoderProjection, progress: "Preparing autoencoder..."},
};

let mode = PCA_MODE;
let cloud; // set by initialize
const cloudHolder = document.createElement("div");
const statusLine = IO.status();

const show = () => {
    const {points, progress} = projections[mode];
    if (points) cloud.show();
    else cloud.hide();
    if (!points) return statusLine.busy(progress);
    cloud.update(points);
    statusLine.set("Drag to rotate, scroll to zoom");
};

// Each projection is computed the first time it is selected, and shown if it is still the selected one when it is ready.
const select = async name => {
    mode = name;
    if (!cloud) return; // initialize selects the mode when it ends
    const projection = projections[name];
    await show();
    if (projection.points || projection.running) return;
    projection.running = true;
    try {
        projection.points = await projection.compute(text => {
            projection.progress = text;
            if (mode === name) statusLine.busy(text);
        });
        if (mode === name) show();
    } catch (error) {
        if (mode === name) statusLine.error(error);
        else console.error(error); // selecting it again tries again
    }
    projection.running = false;
};

// Loads the images and computes the PCA that all the projections use.
const initialize = async () => {
    await statusLine.run("Loading the digits...", async () => {
        samples = await IO.loadMNIST();
        await statusLine.busy(`Computing PCA of ${samples.length} digits, the page freezes for some seconds...`);
        pca = PCA.new(samples, dimensions);
        coordinates = samples.map(sample => pca.proj(sample));
        projections[PCA_MODE].points = pcaProjection();
        cloud = IO.projectImages(samples, projections[PCA_MODE].points);
        cloudHolder.append(cloud.canvas.DOM);
    });
    if (cloud) select(mode);
};
initialize();

const ui = IO.UI(
    IO.select("Projection:", Object.keys(projections), {value: mode, onChange: select}),
    statusLine,
    cloudHolder,
);
ui;
