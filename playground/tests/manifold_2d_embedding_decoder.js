const {fitDataAsync, OPTIMIZERS} = DataScience;
const {vec} = NMath;
const {normalizeVectors, clamp, distance, mean} = Utils;
const PCA_MODE = "PCA (2D)";
const MDS_MODE = "Metric MDS of geodesic distances (2D)";
const AUTOENCODER_MODE = "Autoencoder (2D)";
const latentDimensions = 2;
const hiddenDimensions = 32;
const epochs = 5000;
const lambda = 0.1; // regularization of the MDS decoder
let sigma = 0.1; // kernel width of the MDS decoder, the MDS points are scaled to unit spread
const GRID = 15; // the decoded surface is drawn as a GRID x GRID net over the embedding
const SIZE = 380;

const statusLine = IO.status("", {width: 2 * SIZE});

// 1. Datasets: points in R^3 scaled to [-1, 1]^3, a color for each point, and how the 3D plot looks at them.
const ROLL = "Swiss roll with a hole";
const MESHES = {
    "Pretzel": "/assets/pretzel.obj",
    "Double torus": "/assets/2torus.obj",
    "Bunny": "/assets/bunny.obj",
    "Spot": "/assets/spot.obj",
    "Rocker": "/assets/rocker.obj",
    "Bob": "/assets/bob.obj",
    "Pelvis": "/assets/pelvis.obj",
    "Tiger": "/assets/tiger.obj",
};
const MESH_POINTS = 600; // number of vertices of a mesh that are kept, the graph needs n^2 memory and time

// The value of a swiss roll point, that gives its color, is its position along the roll.
const swissRoll = () => {
    const {x, y: values} = IO.loadSwissRollData();
    return {points: x.map(point => point.toArray()), values};
};
// A random subset of the vertices of a mesh, turned so that z is up, the value of a point is its height.
const meshPoints = async name => {
    const {vertices} = await IO.loadMesh(MESHES[name]);
    const points = vertices
        .map(vertex => ({vertex, key: Math.random()}))
        .sort((a, b) => a.key - b.key)
        .slice(0, MESH_POINTS)
        .map(({vertex: [x, y, z]}) => [z, x, y]);
    return {points, values: null};
};
// Centers the points and scales them to fit the box [-1, 1]^3.
const normalize = points => normalizeVectors(points.map(point => vec(...point))).map(point => point.toArray());
const colorOf = x => [clamp(x), 0.1 + 0.8 * Math.sin(Math.PI * x), 1 - clamp(x)];
// The 3D plot looks along its first axis with z up: the roll is turned so that it is seen from the end, a little tilted.
const TILT = 0.35;
const tilted = ([x, y, z]) => [z * Math.cos(TILT) + y * Math.sin(TILT), x, y * Math.cos(TILT) - z * Math.sin(TILT)];
const load = async name => {
    const {points, values} = name === ROLL ? swissRoll() : await meshPoints(name);
    const normalized = normalize(points);
    const colors = (values ?? normalized.map(point => (point[2] + 1) / 2)).map(colorOf);
    return {points: normalized, colors, toView: name === ROLL ? tilted : point => point};
};
let data; // the loaded dataset

// An embedding has the 2D points of the dataset, a decoder from a 2D point to a 3D point, and the last picked point.
// They are computed again for each dataset: run counts the datasets, the computations of an older one stop.
let embeddings = {};
let errors = {};
let progress = {};
let mode = PCA_MODE;
let run = 0;
const checkRun = id => {
    if (id !== run) throw new Error("Replaced by another dataset");
};
const report = (name, text) => {
    progress[name] = text;
    if (mode === name) statusLine.busy(text);
};
// Await it before a long computation, it lets the browser paint and answer to the clicks even if the embedding is not selected.
const setProgress = async (name, text, id) => {
    checkRun(id);
    report(name, text);
    await new Promise(resolve => setTimeout(resolve, 100));
    checkRun(id);
};

// 2. Plots: the embedding on the left (click or drag to decode), the dataset in 3D on the right (drag to rotate),
// with the decoded surface and the decoded point.
const embeddingPlot = IO.plotPointCloud([[0, 0]], {color: [0.3, 0.75, 1], radius: 0.02, aspect: "equal", width: SIZE, height: SIZE, onPick: point => decodePoint(point)});
embeddingPlot.hide(); // until PCA is ready
const NO_LINES = [[[0, 0, 0], [0, 0, 0]]];
const shapePlot = IO.plotPointCloud([[0, 0, 0]], {color: [0, 0, 0], radius: 0.012, width: SIZE, height: SIZE});
const surface = shapePlot.addLines(NO_LINES, {color: [0.55, 0.55, 0.55], radius: 0.002});
const marker = shapePlot.add([[0, 0, 0]], {color: [0, 0, 0], radius: 0.05});

// The decoded surface: the images of the lines of a grid over the embedding, only where there are enough embedded points
// (the decoders are only trained there, far from the points the kernel decoder goes to the center).
// For the nonlinear decoders, also only where the decoded point lands on the shape: a closed surface cannot be
// flattened, and between its overlapped parts they decode to points inside it.
const MIN_NEIGHBORS = 4;
const ON_SHAPE = 0.1; // largest distance from a decoded point to the points of the dataset
const MAX_LINE = 0.4; // longest line of the net, the datasets fit in [-1, 1]^3
const decodedSurface = (embedding, onShapeOnly) => {
    const [min, max] = [Math.min, Math.max].map(f => [0, 1].map(k => f(...embedding.points.map(point => point[k]))));
    const step = [0, 1].map(k => (max[k] - min[k]) / (GRID - 1));
    const nodes = Array.from({length: GRID}, (_, i) => Array.from({length: GRID}, (_, j) => {
        const point = [min[0] + i * step[0], min[1] + j * step[1]];
        const radius = Math.max(...step);
        const near = embedding.points.filter(p => Math.hypot(p[0] - point[0], p[1] - point[1]) < radius).length >= MIN_NEIGHBORS;
        if (!near) return null;
        const decoded = embedding.decode(point);
        const onShape = data.points.some(p => Math.hypot(...p.map((x, k) => x - decoded[k])) < ON_SHAPE);
        return onShape || !onShapeOnly ? data.toView(decoded) : null;
    }));
    const lines = [];
    for (let i = 0; i < GRID; i++) {
        for (let j = 0; j < GRID; j++) {
            if (!nodes[i][j]) continue;
            if (nodes[i + 1]?.[j]) lines.push([nodes[i][j], nodes[i + 1][j]]);
            if (nodes[i][j + 1]) lines.push([nodes[i][j], nodes[i][j + 1]]);
        }
    }
    // the lines that jump far, over a fold, across the hole or between overlapped parts, are not part of the surface
    const length = ([a, b]) => Math.hypot(...a.map((x, k) => x - b[k]));
    const median = lines.map(length).sort((a, b) => a - b)[Math.floor(lines.length / 2)];
    const kept = lines.filter(line => length(line) < Math.min(3 * median, MAX_LINE));
    return kept.length ? kept : NO_LINES;
};

const decodePoint = point => {
    const embedding = embeddings[mode];
    if (!embedding) return;
    embedding.picked = point;
    const decoded = embedding.decode(point);
    marker.update([data.toView(decoded)], {color: [1, 1, 1]});
    shapePlot.render();
    statusLine.set(`Decoded point: (${point.map(x => x.toFixed(2)).join(", ")}) -> (${decoded.map(x => x.toFixed(2)).join(", ")})`);
};

const show = () => {
    const embedding = embeddings[mode];
    if (!embedding) {
        // nothing to pick until the embedding is ready
        embeddingPlot.hide();
        if (errors[mode]) statusLine.error(errors[mode]);
        else statusLine.busy(progress[mode]);
        return;
    }
    embeddingPlot.show();
    embeddingPlot.update(embedding.points, {color: data.colors});
    embeddingPlot.setMarker(embedding.picked);
    embeddingPlot.render();
    surface.update(embedding.surface);
    decodePoint(embedding.picked);
};

const withSurface = (embedding, onShapeOnly = true) => Object.assign(embedding, {surface: decodedSurface(embedding, onShapeOnly)});

// 3. PCA: the plane of the 2 largest components, the decoder can only give points of that plane.
const pcaEmbedding = () => {
    const pca = PCA.new(data.points, latentDimensions);
    const points = data.points.map(point => pca.proj(point));
    return withSurface({points, decode: point => pca.gen(point).toArray(), picked: mean(points)}, false);
};

// 4. Metric MDS of the geodesic distances in the k-nearest-neighbor graph, it unrolls the roll.
// MDS only gives the points, the decoder is a kernel ridge regression from them to each coordinate of the points.
const mdsEmbedding = async id => {
    const vectors = data.points.map(point => vec(...point));
    let graph;
    // Few neighbors: with more, some of them are on the next layer of the roll and the geodesics take shortcuts
    // between the layers, that bend the unrolled sheet into its hole. k grows only if the graph is not connected.
    for (let k = 4; k < vectors.length; k++) {
        graph = Graph.knn(vectors, k, distance);
        if (Object.values(graph.distances(0)).every(Number.isFinite)) break;
    }
    const geodesic = graph.distanceMatrix();
    const maxGeodesic = Math.max(...geodesic.map(row => Math.max(...row)));
    await setProgress(MDS_MODE, "Computing metric MDS...", id);
    const mds = MetricMDS.new(geodesic.map(row => row.map(d => (d / maxGeodesic) ** 2)), {dim: latentDimensions});
    mds.fit({iterations: 1000, learningRate: 30});
    const raw = mds.embedding();
    const spread = Math.sqrt(raw.flat().reduce((sum, x) => sum + x * x, 0) / (latentDimensions * raw.length));
    const points = raw.map(point => point.map(x => x / spread));

    await setProgress(MDS_MODE, "Fitting kernel ridge regression...", id);
    const embedding = {
        points,
        picked: mean(points),
        fit: () => {
            const regressions = [0, 1, 2].map(k => KernelRegression.new(points, data.points.map(point => point[k]), {sigma, lambda}).fit());
            embedding.decode = point => regressions.map(regression => regression.gen(point));
            withSurface(embedding);
        },
    };
    embedding.fit();
    return embedding;
};
const refitMds = IO.debounce(() => {
    const embedding = embeddings[MDS_MODE];
    if (!embedding) return; // the first fit uses the new sigma
    try {
        embedding.fit();
        if (mode === MDS_MODE) show();
    } catch (error) {
        if (mode === MDS_MODE) statusLine.error(error);
        else console.error(error);
    }
}, 150);
const setSigma = value => {
    sigma = value;
    refitMds();
};

// 5. Autoencoder 3 -> 32 -> 32 -> 2 -> 32 -> 32 -> 3, it must learn to unroll the roll by itself.
const autoencoderEmbedding = async id => {
    const {linear} = NeuralNet.ACTIVATIONS;
    const autoencoder = NeuralNet.builder()
        .input(3)
        .layer(hiddenDimensions)
        .layer(hiddenDimensions)
        .layer(latentDimensions, linear)
        .layer(hiddenDimensions)
        .layer(hiddenDimensions)
        .layer(3, linear)
        .build();
    const {theta} = await fitDataAsync(data.points, data.points, autoencoder.model, {
        epochs,
        batch: 25,
        optimizer: OPTIMIZERS.ADAMW({learningRate: 0.01}),
        continuationEvery: 10, // short steps, the page must answer to the clicks while it trains
        continuationFn: ({epoch, loss}) => {
            checkRun(id); // stops the training when the dataset changes
            report(AUTOENCODER_MODE, `Training autoencoder: ${epoch + 1}/${epochs} (mini-batch loss ${loss.toFixed(4)})`);
        },
    });
    if (Object.values(theta).some(value => !Number.isFinite(value))) throw new Error("Training produced non-finite weights");

    // The encoder is the first three layers of the autoencoder and the decoder the last three, they share its weights.
    const encoder = NeuralNet.builder().input(3).layer(hiddenDimensions).layer(hiddenDimensions).layer(latentDimensions, linear).build();
    encoder.setWeights(theta);
    const decoder = NeuralNet.builder().input(latentDimensions).layer(hiddenDimensions).layer(hiddenDimensions).layer(3, linear).build();
    decoder.setWeights(Object.fromEntries(Object.keys(decoder.weightsMap).map(key => [
        key,
        theta[key.replace(/^([Wb])(\d+)_/, (_, prefix, layer) => `${prefix}${Number(layer) + 3}_`)],
    ])));

    const points = data.points.map(point => Array.from(encoder.eval(point)));
    return withSurface({points, decode: point => Array.from(decoder.eval(point)), picked: mean(points)});
};

// Computes an embedding and shows it if it is the selected one.
const prepare = async (name, text, compute, id) => {
    try {
        await setProgress(name, text, id);
        const embedding = await compute(id);
        checkRun(id);
        embeddings[name] = embedding;
    } catch (error) {
        if (id !== run) return; // a newer dataset replaced this one
        errors[name] = error;
        if (mode !== name) console.error(`Could not compute ${name}:`, error); // show logs it when it is selected
    }
    if (mode === name) show();
};
const setDataset = async name => {
    const id = ++run;
    embeddings = {};
    errors = {};
    progress = {
        [PCA_MODE]: `Loading ${name}...`,
        [MDS_MODE]: "Waiting for PCA...",
        [AUTOENCODER_MODE]: "Waiting for metric MDS...",
    };
    show();
    try {
        await new Promise(resolve => setTimeout(resolve, 100)); // lets the browser paint the status
        const loaded = await load(name);
        checkRun(id);
        data = loaded;
    } catch (error) {
        if (id !== run) return;
        [PCA_MODE, MDS_MODE, AUTOENCODER_MODE].forEach(name => { errors[name] = error; });
        return show();
    }
    shapePlot.update(data.points.map(data.toView), {color: data.colors});
    surface.update(NO_LINES);
    marker.update([[0, 0, 0]], {color: [0, 0, 0]});
    shapePlot.render();
    await prepare(PCA_MODE, "Computing PCA...", pcaEmbedding, id);
    await prepare(MDS_MODE, "Computing geodesic distances...", mdsEmbedding, id);
    await prepare(AUTOENCODER_MODE, "Preparing autoencoder...", autoencoderEmbedding, id);
};
setDataset(ROLL);

const ui = IO.UI(
    IO.row(embeddingPlot, shapePlot),
    IO.select("Dataset:", [ROLL, ...Object.keys(MESHES)], {value: ROLL, onChange: setDataset}),
    IO.select("Embedding:", [PCA_MODE, MDS_MODE, AUTOENCODER_MODE], {
        value: mode,
        onChange: value => { mode = value; show(); },
    }),
    IO.slider("MDS decoder sigma (sharp - smooth):", {
        min: 0.05,
        max: 0.4,
        step: 0.01,
        value: sigma,
        onChange: setSigma,
    }),
    statusLine,
);
ui;
