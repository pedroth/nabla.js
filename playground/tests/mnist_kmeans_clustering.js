const {vec} = NMath;
const {fitDataAsync, OPTIMIZERS} = DataScience;
const {distance} = Utils;
const K = 10; // number of clusters
const SIDE = 28;
const PIXELS = SIDE * SIDE;

// K-means groups vectors by their Euclidean distance, so the clusters depend on how a digit is turned into a vector.
// Each method maps the digits to points, one for each digit, and k-means runs on the points.
// A method returns {points, decode}: decode is optional and draws a cluster from the mean of its points,
// without it a cluster is drawn as the mean of its digits.

// 1. The 784 pixel values.
const pixelPoints = samples => ({points: samples});

// Methods 3 and 4 share one PCA of the digits, computed by the first of them that runs.
const PCA_DIMENSIONS = 50;
let sharedPca;
const getPca = async (samples, busy) => {
    if (!sharedPca) {
        await busy("Computing PCA, the page freezes for some seconds...");
        sharedPca = PCA.new(samples, PCA_DIMENSIONS);
    }
    return sharedPca;
};

// 2. The 32 smoothest eigenvectors of the Laplacian of the pixel grid: each digit is its coordinates on them.
const gridLaplacianPoints = async (samples, busy) => {
    const eigenK = 32;
    const sigma = 0.25;
    await busy("Computing the eigenvectors of the pixel grid...");
    // four-neighbor pixel grid with undirected edges
    const graph = new Graph();
    for (let i = 0; i < PIXELS; i++) graph.addVertex(i);
    const connect = (i, j) => { graph.addEdge(i, j); graph.addEdge(j, i); };
    for (let row = 0; row < SIDE; row++) {
        for (let col = 0; col < SIDE; col++) {
            const i = row * SIDE + col;
            if (col + 1 < SIDE) connect(i, i + 1);
            if (row + 1 < SIDE) connect(i, i + SIDE);
        }
    }
    // one graph for all the digits: two neighbor pixels are close when they have similar values across the digits
    const laplacian = graph.laplacian((a, b) => {
        let squaredDifference = 0;
        for (const sample of samples) squaredDifference += (sample[a.id] - sample[b.id]) ** 2;
        return Math.exp(-squaredDifference / (samples.length * 2 * sigma ** 2));
    });
    const {eigenvectors} = laplacian.eigen({maxFirst: false, k: eigenK});
    const basis = eigenvectors.map(vector => vector.toArray());
    return {points: samples.map(sample => basis.map(vector => vector.reduce((sum, v, i) => sum + v * sample[i], 0)))};
};

// 3. Spectral clustering: the nearest neighbor graph of the digits, in PCA coordinates. Digit i is the entry i of the
// first 16 eigenvectors of its Laplacian, so digits joined by many short paths are close.
const spectralPoints = async (samples, busy) => {
    const eigenK = 16;
    const neighbors = 10;
    const pca = await getPca(samples, busy);
    // not whitened, unlike pca.proj: the distances keep the scale of each component
    const coordinates = samples.map(sample => {
        const centered = vec.fromArray(Array.from(sample)).sub(pca.mean);
        return vec.fromArray(pca.components.map(component => component.dot(centered)));
    });
    await busy("Computing the nearest neighbor graph and its eigenvectors...");
    const graph = Graph.knn(coordinates, neighbors, distance);
    const edges = graph.getEdges();
    const sigma = edges.reduce((sum, edge) => sum + edge.weight, 0) / edges.length;
    const laplacian = graph.laplacian((a, b) => Math.exp(-(graph.getEdge(a.id, b.id).weight ** 2) / (2 * sigma ** 2)));
    const {eigenvectors} = laplacian.eigen({maxFirst: false, k: eigenK});
    const eigenArrays = eigenvectors.map(vector => vector.toArray());
    return {points: samples.map((_, i) => eigenArrays.map(vector => vector[i]))};
};

// 4. The hidden layer of an autoencoder trained on the PCA coordinates. Its decoder draws the cluster centers.
const autoencoderPoints = async (samples, busy) => {
    const latentDimensions = 64;
    const epochs = 300;
    const pca = await getPca(samples, busy);
    const coordinates = samples.map(sample => pca.proj(sample));

    await busy("Preparing the autoencoder...");
    const {linear} = NeuralNet.ACTIVATIONS;
    const autoencoder = NeuralNet.builder().input(PCA_DIMENSIONS).layer(latentDimensions).layer(PCA_DIMENSIONS, linear).build();
    const {theta} = await fitDataAsync(coordinates, coordinates, autoencoder.model, {
        epochs,
        batch: 100,
        optimizer: OPTIMIZERS.ADAMW({learningRate: 0.01}),
        continuationEvery: 10,
        continuationFn: ({epoch, loss}) => {
            busy(`Training the autoencoder: ${epoch + 1}/${epochs} (mini-batch loss ${loss.toFixed(2)})`);
        },
    });

    // the encoder is the first layer of the autoencoder, the decoder is the second one
    const encoder = NeuralNet.builder().input(PCA_DIMENSIONS).layer(latentDimensions).build();
    encoder.setWeights(theta);
    const decoder = NeuralNet.builder().input(latentDimensions).layer(PCA_DIMENSIONS, linear).build();
    decoder.setWeights(Object.fromEntries(Object.keys(decoder.weightsMap)
        .map(key => [key, theta[key.replace(/^W0_/, "W1_").replace(/^b0_/, "b1_")]])));
    return {
        points: coordinates.map(point => encoder.eval(point)),
        decode: center => {
            const input = Object.fromEntries(center.map((value, i) => [`x_${i}`, value]));
            return new Float32Array(pca.gen(decoder.compiledNN({...input, ...decoder.weightsMap})).toArray());
        },
    };
};

const methods = {
    "Pixels (784D)": {createPoints: pixelPoints, iterations: 20},
    "Pixel grid Laplacian (32D)": {createPoints: gridLaplacianPoints, iterations: 20},
    "PCA + spectral (16D)": {createPoints: spectralPoints, iterations: 30},
    "PCA + autoencoder (64D)": {createPoints: autoencoderPoints, iterations: 20},
};

const meanOf = vectors => {
    const mean = new Array(vectors[0].length).fill(0);
    for (const vector of vectors) vector.forEach((value, i) => { mean[i] += value / vectors.length; });
    return mean;
};

// One image for each cluster, the largest cluster first; an empty cluster is black.
const cluster = (samples, {points, decode}, iterations) => {
    if (points.some(point => point.some(value => !Number.isFinite(value)))) throw new Error("The points are not finite");
    const kmeans = Kmeans.new(points, K, {maxIterations: iterations}).fit();
    const members = Array.from({length: K}, () => []);
    points.forEach((point, i) => members[kmeans.predictIndex(point)].push(i));
    members.sort((a, b) => b.length - a.length);
    const images = members.map(indices => {
        if (indices.length === 0) return new Float32Array(PIXELS);
        return decode ? decode(meanOf(indices.map(i => points[i]))) : meanOf(indices.map(i => samples[i]));
    });
    return {images, sizes: members.map(indices => indices.length)};
};

let mode = Object.keys(methods)[0];
const blank = Array.from({length: K}, () => new Float32Array(PIXELS));
const statusLine = IO.status();
const images = IO.paintMNIST(blank, 5);

// Shows the state of the selected method: its error, its progress or its clusters.
const show = () => {
    const {error, progress, result} = methods[mode];
    images.update(result?.images ?? blank);
    if (error) return statusLine.error(error);
    if (progress) return statusLine.busy(progress);
    statusLine.set(`${methods[mode].space.decode ? "Decoded cluster centers" : "Mean digit of each cluster"}. Cluster sizes: ${result.sizes.join(", ")}`);
};

// Each method keeps its points and its clusters, so it only computes them the first time it is selected.
// A method goes on when another one is selected, but only the selected one is shown.
const run = async name => {
    const method = methods[name];
    if (method.progress) return; // already running
    const busy = text => {
        method.progress = text;
        return name === mode ? statusLine.busy(text) : new Promise(resolve => setTimeout(resolve));
    };
    method.error = undefined;
    try {
        await busy("Loading MNIST...");
        const samples = await IO.loadMNIST();
        if (samples.length <= 50) throw new Error("At least 51 MNIST images are required");
        method.space ??= await method.createPoints(samples, busy);
        await busy("Clustering...");
        method.result = cluster(samples, method.space, method.iterations);
    } catch (error) {
        method.error = error; // selecting it again, or the button, tries again
    }
    method.progress = undefined;
    if (name === mode) show();
};

const select = name => {
    mode = name;
    if (methods[name].result) return show();
    images.update(blank);
    if (methods[name].progress) return show();
    run(name);
};
select(mode);

const ui = IO.UI(
    IO.select("Cluster by:", Object.keys(methods), {value: mode, onChange: select}),
    statusLine,
    images,
    // k-means starts at random digits, so each run can end at different clusters
    IO.button("Cluster again", () => run(mode)),
);
ui;
