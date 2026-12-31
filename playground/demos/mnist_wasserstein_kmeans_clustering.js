const {imageToCloud} = Utils;
const K = 10;
const grid = 28;
const samples = await IO.loadMNIST();
if (samples.length < K) throw new Error("At least 10 MNIST images are required");

// An image is a density over the pixel grid: pixel (x, y) carries a mass equal to its intensity.
// The distance is computed on 14x14 images, much faster than on 28x28: 2x2 average pooling.
const half = image => {
    const x = image.components ?? image;
    return Float32Array.from({ length: 14 * 14 }, (_, i) => {
        const p = 2 * grid * Math.floor(i / 14) + 2 * (i % 14);
        return (x[p] + x[p + 1] + x[p + grid] + x[p + grid + 1]) / 4;
    });
};

// 2-Wasserstein distance between two images.
const wasserstein = (a, b) =>
    OptimalTransport.wasserstein(imageToCloud(half(a)), imageToCloud(half(b)), { entropy: 0.01, maxIterations: 30 });

const cluster = () => {
    const kmeans = Kmeans.new(samples, K, { maxIterations: 5, distance: wasserstein }).fit();
    const means = Array.from({ length: K }, () => new Float32Array(28 * 28));
    const counts = new Array(K).fill(0);
    for (const sample of samples) {
        const cluster = kmeans.predictIndex(sample);
        counts[cluster]++;
        for (let i = 0; i < sample.length; i++) means[cluster][i] += sample[i];
    }
    for (let cluster = 0; cluster < K; cluster++) {
        if (counts[cluster] === 0) continue; // an empty cluster is black
        for (let i = 0; i < means[cluster].length; i++) means[cluster][i] /= counts[cluster];
    }
    return { means, counts };
};

const statusLine = IO.status();
const images = IO.paintMNIST(Array.from({ length: K }, () => new Float32Array(28 * 28)), 5);

let running = false;
const run = async () => {
    if (running) return;
    running = true;
    await statusLine.run("Clustering, the page freezes while it computes...", () => {
        const { means, counts } = cluster();
        images.update(means);
        return `Mean digit of each cluster. Cluster sizes: ${counts.join(", ")}`;
    });
    running = false;
};
run();

const ui = IO.UI(
    statusLine,
    images,
    // k-means starts at random digits, so each run can end at different clusters
    IO.button("Cluster again", run),
);
ui;
