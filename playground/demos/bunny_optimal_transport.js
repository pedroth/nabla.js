const {boundingBox, randomInBox} = Utils;

// Center and scale the vertices; rotate them so the mesh is upright in the 3D plot.
const build = async name => {
    const {vectors: all} = await IO.loadShape(name);

    // Sinkhorn is quadratic in the number of points, so use a random subset of the vertices.
    const count = Math.min(800, all.length);
    const targets = [...all].sort(() => Math.random() - 0.5).slice(0, count);
    const box = boundingBox(all);
    const randomPoint = () => randomInBox(box);
    const initial = Array.from({ length: count }, randomPoint);

    const ot = OptimalTransport.new(
        { points: initial },
        { points: targets },
        { entropy: 0.002 },
    ).fit();
    console.log(`${name}: Sinkhorn iterations: ${ot.iterations}, transport cost: ${ot.cost().toFixed(4)}`);
    return {all, initial, ot};
};

let mesh = "Bunny";
let fit = await build(mesh); // the one in the plot
let time = 0;

const plot = IO.plotPointCloud(fit.all, { aspect: "equal", radius: 0.008, color: [0.4, 0.4, 0.4] });
const moving = plot.add(fit.initial, { radius: 0.012, color: [1, 0, 0] });
// Invisible points keep a stable view while the samples move.
plot.add([[-1.3, -1.3, -1.3], [1.3, 1.3, 1.3]], { color: [0, 0, 0] });

const showTime = t => {
    time = t;
    moving.update(fit.ot.interpolate(t), { color: [1 - t, t, 0] });
    plot.render();
};

const statusLine = IO.status("", {width: "auto"});
const transports = IO.lazy(build, {
    status: statusLine,
    message: name => `Computing the transport to ${name}, the page freezes for a while...`,
    show: (next, name) => {
        fit = next;
        plot.update(fit.all, { color: [0.4, 0.4, 0.4] });
        showTime(time);
        return `${name}: transport cost ${fit.ot.cost().toFixed(4)}`;
    },
});
transports.set(mesh, fit);

const ui = IO.UI(
    IO.select("Mesh:", Object.keys(IO.MESHES), {value: mesh, onChange: transports.select}),
    statusLine,
    plot,
    IO.slider("t:", {min: 0, max: 1, step: 0.01, value: 0, onChange: showTime}),
);
transports.select(mesh);
ui;
