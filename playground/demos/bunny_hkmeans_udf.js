const {vec} = NMath;

const neighbors = 8;
// Smooth union sharpness, higher values smooth less.
let smoothing = 64;
const minSmoothing = 16;
// Offset of the surface from the vertices.
let radius = 0.05;
const maxRadius = 0.15;
const smoothUnion = (a, b) => HKmeans.CombinationFn.SMOOTH_UNION(a, b, smoothing);
const build = async name => {
    const {vectors: normalized} = await IO.loadShape(name);
    return {count: normalized.length, model: HKmeans.new(normalized, {rho: 0.1, kmeansIter: 2}).fit()};
};

// A mesh is loaded and computed the first time it is selected.
let mesh = "Bunny";
const statusLine = IO.status("", {width: "auto"});
const shapes = IO.lazy(build, {
    status: statusLine,
    message: name => `Clustering ${name}, the page freezes for a while...`,
    show: (next, name) => {
        shape = next;
        view.render();
        return `${name}: ${shape.count} vertices`;
    },
});

let shape = await shapes.get(mesh); // the mesh in the view
const field = point => shape.model.udf(vec(...point), neighbors, smoothUnion) - radius;

// Include the full zero-set support of the offset smooth union in the clip box, every mesh is inside [-1, 1]^3.
const size = 1 + maxRadius + Math.log(neighbors) / minSmoothing + 0.01;
const view = IO.sdfView(field, {
    width: 640/3, height: 480/3, scale: 3,
    epsilon: 0.002, maxIterations: 100,
    aabbClip: {min: [-size, -size, -size], max: [size, size, size]},
});
shapes.select(mesh);

const render = IO.debounce(() => view.render(), 100);

const ui = IO.UI(
    IO.select("Mesh:", Object.keys(IO.MESHES), {value: mesh, onChange: shapes.select}),
    statusLine,
    view,
    IO.slider("Smoothing k:", {
        min: minSmoothing,
        max: 128,
        step: 1,
        value: smoothing,
        onChange: value => { smoothing = value; render(); },
    }),
    IO.slider("Radius:", {
        min: 0.01,
        max: maxRadius,
        step: 0.005,
        value: radius,
        onChange: value => { radius = value; render(); },
    }),
);
ui;
