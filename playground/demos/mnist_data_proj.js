const {mat} = NMath;
const {OPTIMIZERS} = DataScience;
const {distance} = Utils;
const PCA_MODE = "PCA (3D)";
const RANDOM_MODE = "Random projection (50D) -> PCA (3D)";
const MDS_MODE = "PCA (50D) -> metric MDS (3D)";
const AUTOENCODER_MODE = "PCA (50D) -> autoencoder (3D)";
const dimensions = 50;
const latentDimensions = 3;

let samples, pca, coordinates; // set by prepare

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
    await IO.train(coordinates, coordinates, autoencoder, {
        label: "Training autoencoder",
        progress: setProgress,
        epochs,
        batch: 100,
        optimizer: OPTIMIZERS.ADAMW({learningRate: 0.003}),
        continuationEvery: 4, // short steps, the page must answer to the clicks while it trains
    });

    // The encoder is the first two layers of the autoencoder, with their weights.
    const encoder = autoencoder.slice(0, 2);
    return coordinates.map(point => Array.from(encoder.eval(point)));
};

const projections = {
    [PCA_MODE]: {compute: pcaProjection, message: "Projecting..."},
    [RANDOM_MODE]: {compute: randomProjection, message: "Computing random projection..."},
    [MDS_MODE]: {compute: mdsProjection, message: "Computing metric MDS (the page freezes for a moment)..."},
    [AUTOENCODER_MODE]: {compute: autoencoderProjection, message: "Preparing autoencoder..."},
};

let cloud; // set by prepare
const cloudHolder = document.createElement("div");
const statusLine = IO.status();

// Loads the images and computes the PCA that all the projections use.
const prepare = async progress => {
    await progress("Loading the digits...");
    samples = await IO.loadMNIST();
    await progress(`Computing PCA of ${samples.length} digits, the page freezes for some seconds...`);
    pca = PCA.new(samples, dimensions);
    coordinates = samples.map(sample => pca.proj(sample));
    cloud = IO.projectImages(samples, pcaProjection());
    cloud.hide();
    cloudHolder.append(cloud.canvas.DOM);
};

// Each projection is computed the first time it is selected.
const loader = IO.lazy((name, progress) => projections[name].compute(progress), {
    status: statusLine,
    prepare,
    message: name => projections[name].message,
    hide: () => cloud?.hide(),
    show: points => {
        cloud.update(points);
        cloud.show();
        return "Drag to rotate, scroll to zoom";
    },
});
loader.select(PCA_MODE);

const ui = IO.UI(
    IO.select("Projection:", Object.keys(projections), {value: PCA_MODE, onChange: loader.select}),
    statusLine,
    cloudHolder,
);
ui;
