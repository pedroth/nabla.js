const {rescale, heatColor, distance} = Utils;

const sigma = 0.05;
const build = async name => {
    const {vectors: pts, points, faces} = await IO.loadShape(name);
    const graph = Graph.knn(pts, 4, distance);
    const laplacian = graph.laplacian((i, j) => Math.exp(-i.vertex.sub(j.vertex).squareLength() / sigma));
    const k = Math.min(32, pts.length);
    const {eigenvectors} = laplacian.eigen({maxFirst: false, k});
    const colors = eigenvectors.map(eigenvector =>
        rescale(eigenvector.toArray(), {flatTolerance: 0.05}).map(heatColor)
    );
    return {count: pts.length, faces, points, colors};
};

// A mesh is loaded and computed the first time it is selected.
let mesh = "Bunny";
const statusLine = IO.status("", {width: "auto"});
const shapes = IO.lazy(build, {
    status: statusLine,
    message: name => `Computing the eigenvectors of ${name}, the page freezes for a while...`,
    hide: () => { shape = undefined; },
    show: (next, name) => {
        shape = next;
        updateEigenvector(index);
        return `${name}: ${shape.count} vertices`;
    },
});
let shape = await shapes.get(mesh); // the mesh in the plots, undefined while the selected one is computed

let index = 0; // the eigenvector in the plots
const view = IO.plotMesh(shape, {color: shape.colors[index]});

const updateEigenvector = next => {
    index = next;
    if (!shape) return; // still being computed
    view.update(shape, shape.colors[index]);
};
shapes.select(mesh);

const ui = IO.UI(
    IO.select("Mesh:", Object.keys(IO.MESHES), {value: mesh, onChange: shapes.select}),
    statusLine,
    view,
    IO.slider("Eigenvector:", {
        min: 0,
        max: shape.colors.length - 1,
        step: 1,
        value: index,
        onChange: value => updateEigenvector(Math.round(value)),
    }),
);
ui;
