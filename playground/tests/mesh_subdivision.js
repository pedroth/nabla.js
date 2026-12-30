const {vec} = NMath;

// A centered tetrahedron with vertices on the unit sphere.
const vertices = [[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]]
    .map(p => vec(...p).normalize().toArray());
const faces = [[0, 1, 2], [0, 3, 1], [0, 2, 3], [1, 3, 2]];
const levels = [Mesh.new(vertices, faces)];

// Project the shared midpoints to the sphere after each subdivision.
const meshAtLevel = level => {
    while (levels.length <= level) {
        const refined = levels[levels.length - 1].subdivide();
        const spherical = refined.vertices.map(p => vec(...p).normalize().toArray());
        levels.push(Mesh.new(spherical, refined.faces));
    }
    return levels[level];
};

// Alternating colors make the individual triangles visible.
const colors = mesh => mesh.faces.map((_, i) =>
    i % 4 === 3 ? [0.2, 0.65, 0.8] : [0.35, 0.8, 0.75]
);
const initial = levels[0];
const plot = IO.raster(initial.vertices, initial.faces, {color: colors(initial)});
const ui = IO.UI(
    plot,
    IO.slider("Subdivision level (drag to orbit, scroll to zoom):", {
        min: 0,
        max: 5,
        step: 1,
        value: 0,
        onChange: level => {
            const mesh = meshAtLevel(level);
            plot.update(mesh.vertices, mesh.faces, {color: colors(mesh)});
            plot.render();
        },
    }),
);
ui;
