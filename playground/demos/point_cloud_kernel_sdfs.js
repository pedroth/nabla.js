const {vec} = NMath;

function smin(a, b, k = 32) {
    const res = Math.exp(-k * a) + Math.exp(-k * b);
    return -Math.log(res) / k;
}

const distanceToVertices = (point, vectors) => {
    let min = Number.POSITIVE_INFINITY;
    for (let i = 0; i < vectors.length; i++) {
        min = smin(min, point.sub(vectors[i]).length() - 0.05);
    }
    return min;
};

const trainXs = NArray.range(1024).map(() => vec.random(3).map(value => 2 * value - 1));
const inputs = trainXs.map(point => point.toArray()).toArray();

// A positive baseline prevents the Gaussian prediction from approaching zero far from the data.
const baseline = 0.2;
const build = async name => {
    const {vectors: normalized} = await IO.loadShape(name);
    const targets = trainXs.map(point => distanceToVertices(point, normalized) - baseline).toArray();
    return {count: normalized.length, targets};
};

// A mesh is loaded and computed the first time it is selected.
let mesh = "Bunny";
const statusLine = IO.status("", {width: "auto"});
const shapes = IO.lazy(build, {
    status: statusLine,
    message: name => `Computing the distances to ${name}, the page freezes for a while...`,
    show: (next, name) => {
        shape = next;
        image.setExpression(fit());
        return `${name}: ${shape.count} vertices`;
    },
});

let sigma = 0.18;
let lambda = 0.05;
let shape = await shapes.get(mesh); // the last computed mesh, the one in the image
const fit = () => {
    const model = KernelRegression.new(inputs, shape.targets, {sigma, lambda}).fit();
    return model.predictSym().add(Symbolic.real(baseline));
};
const image = IO.sdfViewSymGL(fit(), {aabbClip: {min: [-1.2, -1.2, -1.2], max: [1.2, 1.2, 1.2]}});

const update = IO.debounce(() => image.setExpression(fit()), 150);
shapes.select(mesh);

const ui = IO.UI(
    IO.select("Mesh:", Object.keys(IO.MESHES), {value: mesh, onChange: shapes.select}),
    statusLine,
    image,
    IO.slider("Sigma:", {
        min: 0.05,
        max: 0.3,
        step: 0.01,
        value: sigma,
        onChange: value => { sigma = value; update(); },
    }),
    IO.slider("Lambda:", {
        min: 0.05,
        max: 0.5,
        step: 0.01,
        value: lambda,
        onChange: value => { lambda = value; update(); },
    }),
);
ui;
