const {vec} = NMath;
const {normalizeVectors, distance} = Utils;
// name -> file of each mesh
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

// Spectral coordinates: the two lowest non constant eigenvectors of a Laplacian of the vertices, of the mesh or of a graph.
const eigenvectors = {
    // the DEC Laplacian of the mesh, with the areas and the dual edge lengths of its triangles
    mesh: ({points, faces}) => Mesh.new(points, faces).spectralParam({k: 2}).eigenfunctions.map(eigenfunction => eigenfunction.toArray()),
    // the Laplacian of the k-nearest-neighbor graph of the vertices, that does not know the triangles
    graph: ({pts}) => {
        const graph = Graph.knn(pts, 4, distance);
        const laplacian = graph.laplacian((a, b) => Math.exp(-a.vertex.sub(b.vertex).squareLength() / 0.05));
        return laplacian.eigen({maxFirst: false, k: 3}).eigenvectors.slice(1).map(eigenvector => eigenvector.toArray());
    },
};

// Normalize each coordinate to [0, 1].
const normalize = functions => functions.map(values => {
    const min = Math.min(...values);
    const max = Math.max(...values);
    if (!Number.isFinite(min) || !Number.isFinite(max) || max - min < 1e-12) {
        throw new Error("Spectral coordinate is constant or non-finite");
    }
    return values.map(value => (value - min) / (max - min));
});

// The checker is a texture in the (u, v) square: the rasterizer interpolates the vertex (u, v) per pixel and looks the color up.
const checker = IO.texture(1024, 1024, (u, v) => {
    const [x, y] = vec(u, v).scale(16).map(value => value % 1).toArray();
    return (x < 0.5 && y < 0.5) || (x > 0.5 && y > 0.5)
        ? [0, 0, 0]
        : [x, y, 1 - x * y];
});
let mesh = "Pelvis";
let laplacian = "mesh";
const statusLine = IO.status("", {width: 1000});
const shapes = {}; // the loaded meshes, each one keeps the coordinates already computed for it

// Center the vertices and scale them to fit the box [-1, 1]^3.
const loadShape = async name => {
    const {vertices, faces} = await IO.loadMesh(MESHES[name]);
    const pts = normalizeVectors(vertices.map(vertex => vec(...vertex)), {zUp: true});
    console.log(`${name}: ${pts.length} vertices, ${faces.length} faces`);
    return {name, faces, pts, points: pts.map(point => point.toArray()), computed: {}};
};

// The coordinates of each Laplacian are computed the first time that it is used on a mesh.
const texCoordsOf = (shape, laplacian) => {
    if (!shape.computed[laplacian]) {
        const start = performance.now();
        shape.computed[laplacian] = normalize(eigenvectors[laplacian](shape));
        console.log(`${shape.name}: eigenvectors of the ${laplacian} Laplacian in ${Math.round(performance.now() - start)} ms`);
    }
    const [u, v] = shape.computed[laplacian];
    return shape.pts.map((_, i) => [u[i], v[i]]);
};
const report = () => statusLine.set(`${mesh}, ${laplacian === "mesh" ? "DEC mesh Laplacian" : "graph Laplacian"}`);

shapes[mesh] = await loadShape(mesh);
const plot = IO.raster(shapes[mesh].points, shapes[mesh].faces, {texture: checker, texCoords: texCoordsOf(shapes[mesh], laplacian)});
report();

// A mesh is loaded, and its coordinates computed, the first time they are selected.
let request = 0;
const update = async () => {
    const id = ++request;
    const name = mesh;
    try {
        if (!shapes[name]?.computed[laplacian]) {
            await statusLine.busy(`Computing the coordinates of ${name}, the page freezes for a while...`);
            if (id !== request) return; // something else was selected meanwhile
            shapes[name] ??= await loadShape(name);
        }
        if (id !== request) return;
        const shape = shapes[name];
        const texCoords = texCoordsOf(shape, laplacian);
        plot.update(shape.points, shape.faces, {texCoords});
        plot.render();
        report();
    } catch (error) {
        if (id === request) statusLine.error(error);
    }
};

const ui = IO.UI(
    IO.select('Mesh:', Object.keys(MESHES), {value: mesh, onChange: name => { mesh = name; update(); }}),
    statusLine,
    plot,
    IO.toggle('Graph Laplacian', 'DEC mesh Laplacian', {
        value: true,
        title: 'Laplacian of the spectral coordinates',
        onChange: checked => { laplacian = checked ? 'mesh' : 'graph'; update(); },
    }),
);
ui;
