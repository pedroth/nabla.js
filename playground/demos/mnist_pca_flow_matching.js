const {fitDataAsync, OPTIMIZERS} = DataScience;
const { vec } = NMath;
const {clamp} = Utils;
const components = 30;
const EPOCHS = 1000; // training steps, one mini-batch each

// set by train()
let pca;
let field;
let ready = false;
const statusLine = IO.status("", {width: 280});
const log = message => {
    console.log(message);
    statusLine.set(message);
};
// shows a message with a spinner, awaiting it lets the page repaint before a long computation
const stage = message => {
    console.log(message);
    return statusLine.busy(message);
};
const seconds = start => ((performance.now() - start) / 1000).toFixed(0);

const steps = 100;
let time = 0;
let trajectory;
const image = IO.paintMNIST(new Float32Array(28 * 28));
const showTime = () => {
    if (!trajectory) return;
    // PCA reconstruction can exceed the display range.
    const pixels = pca.gen(trajectory[Math.round(time * steps)].components).toArray();
    image.update(Float32Array.from(pixels, value => clamp(value)));
};

const drawing = IO.drawMNIST({
    randomButton: true,
    onSubmit: data => {
        if (!ready) return log("Still preparing, submit again when the training ends");
        // Cache Euler steps from the submitted image so the slider can move both ways.
        trajectory = [vec(...pca.proj(data))];
        for (let step = 0; step < steps; step++) {
            const point = trajectory[step];
            const velocity = vec(...field.eval(vec(...point.components, step / steps)));
            trajectory.push(point.add(velocity.scale(1 / steps)));
        }
        showTime();
        log("Flow integrated, move the t slider");
    },
});

const ui = IO.UI(
    statusLine,
    drawing,
    image,
    IO.slider("t:", {
        min: 0,
        max: 1,
        step: 1 / steps,
        value: 0,
        onChange: value => { time = value; showTime(); },
    }),
);

const train = async () => {
    // Use the same MNIST sample set as the compression example, with a smaller PCA.
    await stage("Loading MNIST...");
    const samples = await IO.loadMNIST();
    await stage("Computing the PCA, the page freezes for some seconds...");
    let start = performance.now();
    pca = PCA.new(samples, components);
    console.log(`PCA of ${samples.length} digits in ${seconds(start)} s`);
    await stage("Preparing the training paths...");
    const targets = samples.map(sample => vec(...pca.proj(sample)));
    const randomImage = () => Float32Array.from({ length: 28 * 28 }, () => Math.random());

    // A projected random image and a digit define a straight path and its velocity.
    const training = targets.flatMap(target => Array.from({ length: 2 }, () => {
        const source = vec(...pca.proj(randomImage()));
        const t = Math.random();
        return {
            input: vec(...source.scale(1 - t).add(target.scale(t)).components, t),
            velocity: target.sub(source),
        };
    }));

    // Predict all the PCA-space velocity components with one symbolic network.
    await stage("Building the network and its gradient, the page freezes for some seconds...");
    field = NeuralNet.builder()
        .input(components + 1)
        .layer(32)
        .layer(32)
        .layer(components, NeuralNet.ACTIVATIONS.linear)
        .build();
    const trainingStart = performance.now();
    let firstStepTime; // the first step includes the setup, the time left is estimated from the steps after it
    const { theta } = await fitDataAsync(
        training.map(sample => sample.input),
        training.map(sample => sample.velocity),
        field.model,
        {
            epochs: EPOCHS,
            batch: 32,
            optimizer: OPTIMIZERS.ADAMW({
                learningRate: 0.005,
                beta1: 0.9,
                beta2: 0.99,
                weightDecay: 0.01,
            }),
            continuationEvery: 10,
            continuationFn: ({ epoch, loss }) => {
                const done = epoch + 1;
                firstStepTime ??= performance.now();
            const left = (performance.now() - firstStepTime) / 1000 / Math.max(1, done - 1) * (EPOCHS - done);
                log(`Training: step ${done}/${EPOCHS}, mini-batch loss ${loss.toFixed(4)}, ${seconds(trainingStart)} s elapsed` +
                    (done > 1 ? `, about ${Math.ceil(left)} s left` : ""));
            },
        },
    );
    field.setWeights(theta);
    ready = true;
    log(`Trained in ${seconds(trainingStart)} s, draw a digit or take a random image, then submit`);
};
train().catch(error => statusLine.error(error));
ui;
