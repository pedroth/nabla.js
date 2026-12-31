const {vec} = NMath;
const {normalizeVectors} = Utils;

const MESHES = {
    Pretzel: '/assets/pretzel.obj',
    'Double torus': '/assets/2torus.obj',
    Bunny: '/assets/bunny.obj',
    Spot: '/assets/spot.obj',
    Rocker: '/assets/rocker.obj',
    Bob: '/assets/bob.obj',
    Pelvis: '/assets/pelvis.obj',
    Tiger: '/assets/tiger.obj',
};
const DATASET = 'Bunny'; // the mesh shown first, it can be changed in the UI

// Geodesic polar coordinates around a source vertex, computed from the points only, the faces are just used to draw the texture:
//   first coordinate:  the geodesic distance from the source (heat method)
//   second coordinate: the angle around the source, the 1-form of the unit gradient of the distance rotated by 90 degrees in the
//                      local PCA frames of the neighbors, divided by the distance, and fitted on the graph cut along a seam.
// The angle jumps by 2 pi along the seam, the checker wraps around there.
// Centers the vertices and scales them to fit the box [-1, 1]^3, z is up.
const load = async name => {
    const {vertices, faces} = await IO.loadMesh(MESHES[name]);
    const rawPoints = vertices.map(vertex => vec(...vertex));
    const pts = normalizeVectors(rawPoints, {zUp: true});
    return {points: pts.map(point => point.toArray()), faces, heat: HeatMethod.new(pts, {k: 8})};
};
let model = await load(DATASET);

// Normalize each coordinate to [0, 1].
const normalize = values => {
    const min = Math.min(...values);
    const max = Math.max(...values);
    return values.map(value => (max - min < 1e-12 ? 0.5 : (value - min) / (max - min)));
};
const texCoordsOf = (source, time) => {
    const {distance, angle} = model.heat.param(source, {time});
    const u = normalize(distance);
    const v = normalize(angle);
    return model.points.map((_, i) => [u[i], v[i]]);
};

// The checker is a texture in the (u, v) square: the rasterizer interpolates the vertex (u, v) per pixel and looks the color up.
const checker = IO.texture(1024, 1024, (u, v) => {
    const [x, y] = vec(u, v).scale(16).map(value => value % 1).toArray();
    return (x < 0.5 && y < 0.5) || (x > 0.5 && y > 0.5)
        ? [0, 0, 0]
        : [x, y, 1 - x * y];
});

// The source is a fraction of the vertices, because the number of vertices changes with the mesh.
let sourceFraction = 0;
let time = 8;
const sourceIndex = () => Math.round(sourceFraction * (model.points.length - 1));

const plot = IO.raster(model.points, model.faces, {texture: checker, texCoords: texCoordsOf(sourceIndex(), time)});
const update = () => {
    plot.update(model.points, model.faces, {texCoords: texCoordsOf(sourceIndex(), time)});
    plot.render();
};
const setDataset = async name => {
    model = await load(name);
    update();
};

const ui = IO.UI(
    plot,
    IO.select('Mesh:', Object.keys(MESHES), {value: DATASET, onChange: setDataset}),
    IO.slider('Time t:', {
        min: 1,
        max: 100,
        step: 1,
        value: time,
        onChange: value => { time = Number(value); update(); },
    }),
    IO.slider('Source vertex (fraction of the vertices):', {
        min: 0,
        max: 1,
        step: 0.001,
        value: 0,
        onChange: value => { sourceFraction = Number(value); update(); },
    }),
);
ui;
