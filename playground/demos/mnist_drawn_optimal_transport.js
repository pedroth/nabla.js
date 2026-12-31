const {imageToCloud} = Utils;
const SIZE = 28;

// Displacement interpolation: the plan P_ij says how much mass goes from pixel i of the start drawing
// to pixel j of the end one; at time t that mass sits at (1 - t) x_i + t y_j, and it is spread over the
// four nearest pixels. t = 0 gives the start drawing and t = 1 the end one; the ink grows linearly between
// their totals, since the transport itself moves normalized mass.
const interpolate = ({plan, source, target}, t) => {
    const image = new Float32Array(SIZE * SIZE);
    const m = target.pixels.length;
    const ink = (1 - t) * source.total + t * target.total;
    const addMass = (col, row, mass) => {
        if (col >= 0 && col < SIZE && row >= 0 && row < SIZE) image[row * SIZE + col] += mass;
    };
    source.pixels.forEach(([x0, y0], i) => {
        for (let j = 0; j < m; j++) {
            const mass = plan.data[i * m + j] * ink;
            if (mass < 1e-6) continue;
            const [x1, y1] = target.pixels[j];
            const x = (1 - t) * x0 + t * x1, y = (1 - t) * y0 + t * y1;
            const col = Math.floor(x), row = Math.floor(y), fx = x - col, fy = y - row;
            addMass(col, row, mass * (1 - fx) * (1 - fy));
            addMass(col + 1, row, mass * fx * (1 - fy));
            addMass(col, row + 1, mass * (1 - fx) * fy);
            addMass(col + 1, row + 1, mass * fx * fy);
        }
    });
    return image.map(value => Math.min(1, value));
};

const statusLine = IO.status("Draw a start and an end image, then press Submit under either of them.");
const view = IO.paintMNIST(new Float32Array(SIZE * SIZE), 10);
let transport;
let time = 0;
const show = () => { if (transport) view.update(interpolate(transport, time)); };

const startPad = IO.drawMNIST({onSubmit: () => computeTransport()});
const endPad = IO.drawMNIST({onSubmit: () => computeTransport()});

// A drawing is a density on the pixel grid: imageToCloud puts a point at the center of every inked pixel, in the
// unit square (y up), weighted by its normalized intensity; the pixel coordinates are kept to draw the interpolation.
const computeTransport = () => statusLine.run("Computing the optimal transport...", () => {
    const source = imageToCloud(startPad.getData());
    const target = imageToCloud(endPad.getData());
    if (source.total === 0 || target.total === 0) throw new Error("Draw both images first");
    // entropy is relative to the largest squared distance: small values give a sharp plan but need more iterations
    const ot = OptimalTransport.new(source, target, {entropy: 0.0005, maxIterations: 1000}).fit();
    transport = {plan: ot.plan, source, target};
    show();
    return `${source.pixels.length} pixels to ${target.pixels.length} pixels, ${ot.iterations} Sinkhorn iterations, ` +
        `2-Wasserstein distance ${ot.wasserstein().toFixed(3)} (in units of the image side)`;
});

const ui = IO.UI(
    IO.row(startPad, endPad),
    statusLine,
    view,
    IO.slider("t:", {min: 0, max: 1, step: 0.01, value: time, onChange: t => { time = t; show(); }}),
);
ui;
