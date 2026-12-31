const {vec} = NMath;
const {distance} = Utils;

const k = 50; // number of eigenvectors
const sigma = 0.05;
const build = async name => {
    const {vectors: pts, faces} = await IO.loadShape(name);
    const coords = [0, 1, 2].map(d => vec(...pts.map(point => point.components[d])));
    const graph = Graph.knn(pts, 4, distance);
    const laplacian = graph.laplacian((i, j) => Math.exp(-i.vertex.sub(j.vertex).squareLength() / sigma));
    const {eigenvectors} = laplacian.eigen({maxFirst: false, k});
    return {count: pts.length, faces, pts, coords, eigenvectors, points: pts.map(x => x.toArray())};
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

const color = [0.5, 0.5, 0.5];
const pointPlot = IO.plotPointCloud(shape.points, {color});
const rasterPlot = IO.raster(shape.points, shape.faces, {color});

let index = 0; // number of eigenvectors in the reconstruction, 0 shows the original mesh until the slider moves
const updateEigenvector = next => {
    index = next;
    if (!shape) return; // still being computed
    const {pts, coords, eigenvectors, faces} = shape;
    const newCoords = coords.map(coord => {
        let newCoord = vec.zero(pts.length);
        for (let j = 0; j < index; j++) {
            newCoord = newCoord.add(eigenvectors[j].scale(eigenvectors[j].dot(coord)));
        }
        return newCoord;
    });
    const newPoints = index === 0
        ? shape.points
        : pts.map((_, i) => newCoords.map(coord => coord.components[i]));
    pointPlot.update(newPoints, {color});
    pointPlot.render();
    rasterPlot.update(newPoints, faces, {color});
    rasterPlot.render();
};
shapes.select(mesh);

const ui = IO.UI(
    IO.select("Mesh:", Object.keys(IO.MESHES), {value: mesh, onChange: shapes.select}),
    statusLine,
    IO.row(pointPlot, rasterPlot),
    IO.slider("Eigenvector:", {
        min: 0,
        max: k,
        step: 1,
        value: index,
        onChange: value => updateEigenvector(Math.round(value)),
    }),
);
ui;
