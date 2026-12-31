const {vec} = NMath;
const PIXEL_MODE = "Pixels (784D)";
const PCA_MODE = "PCA (50D)";
const components = 50;

let samples; // set by initialize
let mode = PIXEL_MODE;
let drawn; // the last submitted drawing
const statusLine = IO.status("", {width: 280});
const image = IO.paintMNIST(new Float32Array(28 * 28));

// A space maps an image to a vector. The nearest neighbor is searched with a hierarchical k-means tree (HKmeans)
// over the vectors of all the samples.
// 1. Pixels: the 784 pixel values.
const pixelSpace = () => data => vec(...data);
// 2. PCA: the coordinates on the first 50 principal components.
const pcaSpace = async () => {
    await statusLine.busy(`Computing PCA of ${samples.length} digits, the page freezes for some seconds...`);
    const pca = PCA.new(samples, components);
    return data => vec(...pca.proj(data));
};

const spaces = {
    [PIXEL_MODE]: {create: pixelSpace, progress: "Preparing pixel index..."},
    [PCA_MODE]: {create: pcaSpace, progress: "Preparing PCA index..."},
};

// The index of a space: its map and the tree of the sample vectors, each vector knows its sample.
const createIndex = async space => {
    const toVector = await space.create();
    await statusLine.busy("Building the nearest-neighbor tree...");
    const targets = samples.map(sample => toVector(sample));
    const sampleForTarget = new Map(targets.map((target, index) => [target, samples[index]]));
    const tree = HKmeans.new(targets, {rho: 0.1, kmeansIter: 2}).fit();
    return data => sampleForTarget.get(tree.findNN(toVector(data)));
};

const show = () => {
    const {nearest, progress} = spaces[mode];
    if (!nearest) return statusLine.busy(progress);
    if (!drawn) return statusLine.set("Ready. Draw or randomize a digit, then submit.");
    try {
        image.update(nearest(drawn));
        statusLine.set(`Showing the nearest MNIST sample in ${mode === PIXEL_MODE ? "pixel" : "PCA"} space.`);
    } catch (error) {
        statusLine.error(error);
    }
};

// Each index is created the first time its space is selected, and shown if it is still the selected one when it is ready.
const select = async name => {
    mode = name;
    if (!samples) return; // initialize selects the mode when it ends
    const space = spaces[name];
    await show();
    if (space.nearest || space.running) return;
    space.running = true;
    try {
        space.nearest = await createIndex(space);
        if (mode === name) show();
    } catch (error) {
        if (mode === name) statusLine.error(error);
        else console.error(error); // selecting it again tries again
    }
    space.running = false;
};

const initialize = async () => {
    await statusLine.run("Loading the digits...", async () => {
        const loaded = await IO.loadMNIST();
        if (loaded.length < 2) throw new Error("At least two MNIST images are required");
        samples = loaded;
    });
    if (samples) select(mode);
};
initialize();

const drawing = IO.drawMNIST({
    randomButton: true,
    onSubmit: data => {
        drawn = Float32Array.from(data);
        if (spaces[mode].nearest) show();
        else if (samples) statusLine.busy(`${spaces[mode].progress} The drawing is searched when it is ready.`);
    },
});
const displayImage = () => {
    const canvas = image.toVisual().value()[0];
    canvas.DOM.style.display = "block";
    return canvas;
};
const ui = IO.UI(
    IO.select("Space:", Object.keys(spaces), {value: mode, onChange: select}),
    statusLine,
    drawing,
    displayImage(),
);
ui;
