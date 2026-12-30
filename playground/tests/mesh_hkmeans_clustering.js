const {vec} = NMath;
const {normalizeVectors} = Utils;

// ---------- parameters ----------
const meshes = ["pretzel", "2torus", "bunny", "spot", "rocker", "bob", "pelvis", "tiger"]; // smallest first
const rho = 0.5;          // each level has about rho times the clusters of the finer one
const kmeansIter = 2;
const maxDepth = 12;      // deepest level of the largest mesh, smaller meshes stop earlier

// ---------- helpers ----------
// Colors spaced by the golden ratio, so consecutive colors are easy to tell apart.
const color = i => {
    const hue = (i * 0.61803398875) % 1;
    return [0, 8, 4].map(shift => {
        const k = (shift + hue * 12) % 12;
        return 0.6 - 0.35 * Math.max(-1, Math.min(k - 3, 9 - k, 1));
    });
};

// One color per point, for each level from the coarsest to the finest.
// When a cluster splits, its largest child keeps the color of the parent.
const colorLevels = labels => {
    let used = 1;
    let parentColors = [color(0)];
    let parentLabels = labels[0];
    return labels.map(level => {
        const sizes = [];
        const parents = [];
        level.forEach((label, i) => {
            sizes[label] = (sizes[label] ?? 0) + 1;
            parents[label] = parentLabels[i];
        });
        const heirs = [];
        sizes.forEach((size, label) => {
            const heir = heirs[parents[label]];
            if (heir === undefined || size > sizes[heir]) heirs[parents[label]] = label;
        });
        const colors = sizes.map((_, label) =>
            heirs[parents[label]] === label ? parentColors[parents[label]] : color(used++)
        );
        parentColors = colors;
        parentLabels = level;
        return level.map(label => colors[label]);
    });
};

// ---------- data ----------
const cache = new Map(); // mesh name -> its points and the clustering at every level
const loadClustering = async name => {
    if (!cache.has(name)) {
        const {vertices} = await IO.loadMesh(`/assets/${name}.obj`);
        const pts = normalizeVectors(vertices.map(v => vec(...v)), {zUp: true});
        const model = HKmeans.new(pts, {rho, kmeansIter}).fit();
        const labels = model.getLabels().reverse(); // coarsest first
        cache.set(name, {
            points: pts.map(p => p.toArray()),
            sizes: model.getLevels().reverse().map(level => level.length),
            colors: colorLevels(labels),
        });
    }
    return cache.get(name);
};

// ---------- ui ----------
let mesh = "bob";
let depth = 3;
let data = await loadClustering(mesh);
const levelOf = () => Math.min(depth, data.sizes.length - 1);
const describe = () => `${mesh}: level ${levelOf()} of ${data.sizes.length - 1}, ${data.sizes[levelOf()]} clusters of ${data.points.length} points`;

const plot = IO.plotPointCloud(data.points, {color: data.colors[levelOf()]});
const status = IO.status(describe());
const draw = () => {
    plot.update(data.points, {color: data.colors[levelOf()]});
    plot.render();
    status.set(describe());
};

let request = 0; // only the last selected mesh is shown
const selectMesh = async name => {
    const current = ++request;
    try {
        if (!cache.has(name)) await status.busy(`Clustering ${name}...`);
        if (current !== request) return;
        const next = await loadClustering(name);
        if (current !== request) return;
        mesh = name;
        data = next;
        draw();
    } catch (error) {
        status.error(error);
    }
};

const ui = IO.UI(
    plot,
    status,
    IO.select("Mesh:", meshes, {value: mesh, onChange: selectMesh}),
    IO.slider("Level, from coarse to fine:", {
        min: 0,
        max: maxDepth,
        step: 1,
        value: depth,
        onChange: value => {
            depth = value;
            draw();
        },
    }),
);
ui;
