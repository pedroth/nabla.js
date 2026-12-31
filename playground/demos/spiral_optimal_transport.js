const {boundingBox, randomInBox} = Utils;
const {vec} = NMath;
const { x: spiral } = IO.loadSpiralData({ turns: 0.5 });
const targets = spiral;
const box = boundingBox(spiral);
const randomPoint = () => randomInBox(box);
const initial = Array.from({ length: targets.length }, randomPoint);

// Entropic optimal transport (Sinkhorn) gives a plan; each source goes straight to its barycentric match.
const ot = OptimalTransport.new(
    { points: initial },
    { points: targets },
    { entropy: 0.002 },
).fit();
console.log(`Sinkhorn iterations: ${ot.iterations}, transport cost: ${ot.cost().toFixed(4)}`);

const plot = IO.plotPointCloud(targets, { aspect: "equal", radius: 0.012, color: [0.4, 0.4, 0.4] });
const moving = plot.add(initial, { radius: 0.015, color: [1, 0, 0] });
// Invisible anchors keep the coordinate system fixed as the cloud moves.
plot.add([[-1.2, -1.2], [1.2, 1.2]], { color: [0, 0, 0] });

const steps = 100;
let time = 0;
let noiseLevel = 0;

// One Brownian bridge per point, B_t = W_t - t W_1: a random walk pinned to zero at t = 0 and t = 1.
// They are drawn once, so the same paths show when the sliders move back and forth.
const bridges = initial.map(point => {
    const walk = [vec.zero(point.dim)];
    for (let step = 0; step < steps; step++) {
        const increment = vec.fromArray(NMath.mat.random(1, point.dim, { distribution: "gaussian" }).data);
        walk.push(walk[step].add(increment.scale(1 / Math.sqrt(steps))));
    }
    const end = walk[steps];
    return walk.map((w, step) => w.sub(end.scale(step / steps)));
});

const showTime = t => {
    time = t;
    const step = Math.round(t * steps);
    const points = ot.interpolate(t).map((point, i) => point.add(bridges[i][step].scale(noiseLevel)));
    moving.update(points, { color: [1 - t, t, 0] });
    plot.render();
};

const ui = IO.UI(
    plot,
    IO.slider("t:", {min: 0, max: 1, step: 1 / steps, value: 0, onChange: showTime}),
    IO.slider("Noise:", {
        min: 0,
        max: 1,
        step: 0.01,
        value: noiseLevel,
        onChange: value => { noiseLevel = value; showTime(time); },
    }),
);
showTime(0);
ui;
