const {x, y} = IO.loadSpiralData();
const points = x.map(point => point.toArray());
const n = points.length;
let sigma = 0.18;
let lambda = 0.05;

const fit = (sigma, lambda) => {
    const gaussianKernel = (a, b) => {
        const dx = a[0] - b[0];
        const dy = a[1] - b[1];
        return Math.exp(-(dx * dx + dy * dy) / (2 * sigma * sigma));
    };
    const model = KernelRegression.new(points, y, {kernelFn: gaussianKernel, lambda}).fit();
    const correct = points.reduce((count, point, i) => count + (model.predict(point) * y[i] > 0 ? 1 : 0), 0);
    console.log(`Training accuracy: ${(100 * correct / n).toFixed(1)}%`);
    return model.predict;
};

let predict = fit(sigma, lambda);
const plot = IO.plotPointCloud(x, {
    aspect: "equal",
    radius: 0.022,
    color: y.map(label => label === 1 ? [1, 0, 0] : [0, 0, 1]),
    backgroundSampleSize: 4,
    background: point => {
        const prediction = predict(point);
        const strength = 0.3 * Math.min(1, Math.abs(prediction));
        const base = 0.04;
        return prediction >= 0 ? [base + strength, base, base] : [base, base, base + strength];
    },
});

const update = IO.debounce(() => {
    predict = fit(sigma, lambda);
    plot.render();
}, 150);
const ui = IO.UI(
    plot,
    IO.slider("Sigma:", {
        min: 0.05,
        max: 0.5,
        step: 0.01,
        value: sigma,
        onChange: value => { sigma = value; update(); },
    }),
    IO.slider("Lambda:", {
        min: 0.05,
        max: 0.5,
        step: 0.01,
        value: lambda,
        onChange: value => { lambda = value; update(); },
    }),
);
ui;
