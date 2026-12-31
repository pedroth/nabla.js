const {vec} = NMath;
const PIXEL_MODE = "Pixels (784D)";
const PCA_MODE = "PCA (50D)";
const components = 50;

let samples; // set by prepare
let drawn; // the last submitted drawing
const statusLine = IO.status("", {width: 280});
const image = IO.paintMNIST(new Float32Array(28 * 28));

// A space maps an image to a vector. The nearest neighbor is searched with a hierarchical k-means tree (HKmeans)
// over the vectors of all the samples.
// 1. Pixels: the 784 pixel values.
const pixelSpace = () => data => vec(...data);
// 2. PCA: the coordinates on the first 50 principal components.
const pcaSpace = async progress => {
    await progress(`Computing PCA of ${samples.length} digits, the page freezes for some seconds...`);
    const pca = PCA.new(samples, components);
    return data => vec(...pca.proj(data));
};

const spaces = {
    [PIXEL_MODE]: {create: pixelSpace, progress: "Preparing pixel index..."},
    [PCA_MODE]: {create: pcaSpace, progress: "Preparing PCA index..."},
};

// The index of a space: its map and the tree of the sample vectors, each vector knows its sample.
const createIndex = async (space, progress) => {
    const toVector = await space.create(progress);
    await progress("Building the nearest-neighbor tree...");
    const targets = samples.map(sample => toVector(sample));
    const sampleForTarget = new Map(targets.map((target, index) => [target, samples[index]]));
    const tree = HKmeans.new(targets, {rho: 0.1, kmeansIter: 2}).fit();
    return data => sampleForTarget.get(tree.findNN(toVector(data)));
};

const prepare = async progress => {
    await progress("Loading the digits...");
    const loaded = await IO.loadMNIST();
    if (loaded.length < 2) throw new Error("At least two MNIST images are required");
    samples = loaded;
};

// Each index is created the first time it is selected.
const loader = IO.lazy((name, progress) => createIndex(spaces[name], progress), {
    status: statusLine,
    prepare,
    message: name => spaces[name].progress,
    show: (nearest, name) => {
        if (!drawn) return "Ready. Draw or randomize a digit, then submit.";
        image.update(nearest(drawn));
        return `Showing the nearest MNIST sample in ${name === PIXEL_MODE ? "pixel" : "PCA"} space.`;
    },
});
loader.select(PIXEL_MODE);

const drawing = IO.drawMNIST({
    randomButton: true,
    onSubmit: data => {
        drawn = Float32Array.from(data);
        loader.refresh(); // while the index is not ready, it searches the drawing when it is
    },
});
const displayImage = () => {
    const canvas = image.toVisual().value()[0];
    canvas.DOM.style.display = "block";
    return canvas;
};
const ui = IO.UI(
    IO.select("Space:", Object.keys(spaces), {value: PIXEL_MODE, onChange: loader.select}),
    statusLine,
    drawing,
    displayImage(),
);
ui;
