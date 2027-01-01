const {distance} = Utils;

const build = async name => {
    const {vectors: pts} = await IO.loadShape(name);
    const graph = Graph.knn(pts, 4, distance);
    const lines = graph.getVertices().flatMap(({id, vertex}) =>
        graph.getNeighbors(id)
            .filter(neighborId => id < Number(neighborId)) // don't add second undirected edge
            .map(neighborId => [vertex.toArray(), graph.getVertex(neighborId).vertex.toArray()])
    );
    return {count: pts.length, lines};
};

// A mesh is loaded and computed the first time it is selected.
let mesh = "Bunny";
const statusLine = IO.status("", {width: "auto"});
const shapes = IO.lazy(build, {
    status: statusLine,
    message: name => `Building the graph of ${name}, the page freezes for a while...`,
    show: (shape, name) => {
        plot.update(shape.lines, {color});
        plot.render();
        return `${name}: ${shape.count} vertices`;
    },
});
const first = await shapes.get(mesh);

const color = [0.2, 0.8, 1];
const plot = IO.plotLineCloud(first.lines, {color});
shapes.select(mesh);

const ui = IO.UI(
    IO.select("Mesh:", Object.keys(IO.MESHES), {value: mesh, onChange: shapes.select}),
    statusLine,
    plot,
);
ui;
