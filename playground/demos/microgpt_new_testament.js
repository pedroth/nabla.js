const {clamp} = Utils;
const BLOCK_SIZE = 16, N_EMBD = 16, N_HEAD = 4, N_LAYER = 1; // the sizes of microGPT
const BATCH_SIZE = 8; // windows of text per training step
const STORAGE_KEY = 'microgpt_new_testament_weights';
const SAMPLE_PROMPT = 'And Jesus said';

// 1. Data: the New Testament (Douay-Rheims, Project Gutenberg), 1.2 MB of text.
// The tokens are the characters, the vocabulary is the 64 most frequent ones.
const raw = await IO.loadText('/assets/new_testament.txt');
const text = raw.replace(/\r/g, '');
const model = MicroGPT.fromText(text, {maxVocab: 64, nLayer: N_LAYER, nEmbd: N_EMBD, nHead: N_HEAD, blockSize: BLOCK_SIZE});
const ids = model.encode(text);

// 2. State of the demo, changed by the UI.
let stepsToTrain = 5000, numChars = 200, temperature = 0.5;
let training = false, stopRequested = false;
let prompt = SAMPLE_PROMPT;
let lossHistory = [];

// 3. Views.
const element = (tag, style = {}, text = '') => {
    const node = document.createElement(tag);
    Object.assign(node.style, style);
    node.textContent = text;
    return node;
};
const WIDTH = 600;
const statusLine = IO.status(`${model}`, {width: WIDTH});
const lossCanvas = element('canvas', {width: `${WIDTH}px`, height: '120px', border: '1px solid #555'});
lossCanvas.width = WIDTH;
lossCanvas.height = 120;
const trainingSample = element('pre', {width: `${WIDTH}px`, whiteSpace: 'pre-wrap', opacity: 0.7, margin: '0.5rem 0'});
const monitor = element('div');
monitor.append(statusLine.toVisual().value(), lossCanvas, trainingSample);

const promptInput = element('input', {flex: 1, minWidth: 0});
promptInput.type = 'text';
promptInput.value = prompt;
promptInput.addEventListener('input', () => { prompt = promptInput.value; });
const promptRow = element('div', {display: 'flex', alignItems: 'center', gap: '0.5rem', width: '100%'});
promptRow.append(element('span', {}, 'Prompt:'), promptInput);

const output = element('pre', {width: `${WIDTH}px`, whiteSpace: 'pre-wrap', margin: '0.5rem 0', minHeight: '6rem'});

const drawLoss = () => {
    const context = lossCanvas.getContext('2d');
    context.clearRect(0, 0, WIDTH, 120);
    if (lossHistory.length < 2) return;
    const top = Math.log(model.vocabSize); // loss of the uniform distribution
    context.strokeStyle = 'rgb(52, 152, 219)';
    context.lineWidth = 2;
    context.beginPath();
    lossHistory.forEach((loss, i) => {
        const x = (WIDTH - 1) * i / (lossHistory.length - 1);
        const y = 120 - 120 * clamp(loss / top);
        if (i === 0) context.moveTo(x, y); else context.lineTo(x, y);
    });
    context.stroke();
};

// 4. Inference: next characters with the current weights.
const generate = () => {
    const sample = model.generate(prompt, numChars, temperature);
    output.replaceChildren(element('span', {opacity: 0.6}, prompt), sample);
};

// 5. Training: Adam with linear learning rate decay on random windows of the text.
const train = async () => {
    if (training) return;
    training = true;
    stopRequested = false;
    lossHistory = [];
    let smoothLoss = null;
    const steps = stepsToTrain;
    let progress = `step 0 / ${steps}`;
    await statusLine.busy('Compiling the symbolic graphs, the first steps take a few seconds...');
    const start = performance.now();
    try {
        await model.fit(ids, {
            steps,
            batchSize: BATCH_SIZE,
            learningRate: 0.01,
            onStep: ({step, loss}) => {
                smoothLoss = smoothLoss === null ? loss : 0.97 * smoothLoss + 0.03 * loss;
                if (step % 10 === 0) lossHistory.push(smoothLoss);
                if (step % 25 === 0 || step === steps) {
                    const seconds = (performance.now() - start) / 1000;
                    progress = `step ${step} / ${steps} | loss ${smoothLoss.toFixed(3)} | ${seconds.toFixed(0)}s`;
                    statusLine.busy(progress);
                    drawLoss();
                }
                if (step % 250 === 0) trainingSample.textContent = SAMPLE_PROMPT + model.generate(SAMPLE_PROMPT, 100, 0.5);
                return !stopRequested;
            },
        });
        statusLine.set(progress + (stopRequested ? ' | stopped' : ' | done'));
    } catch (error) {
        statusLine.error(error);
    }
    training = false;
    generate();
};

const save = () => {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(model.toJSON().theta));
    statusLine.set(`Weights saved in the browser (${model.numParams} parameters)`);
};
const load = () => {
    const saved = localStorage.getItem(STORAGE_KEY);
    if (training) return;
    if (!saved) {
        statusLine.set('There are no saved weights');
        return;
    }
    model.setWeights(JSON.parse(saved));
    statusLine.set('Weights loaded');
    generate();
};
const reset = () => {
    if (training) return;
    model.reset();
    lossHistory = [];
    drawLoss();
    statusLine.set(`${model} | weights reset`);
    trainingSample.textContent = '';
    generate();
};

generate(); // an untrained model babbles noise

const ui = IO.UI(
    monitor,
    IO.row(
        IO.button('Train', train),
        IO.button('Stop', () => { stopRequested = true; }),
        IO.button('Reset weights', reset),
        IO.button('Save weights', save),
        IO.button('Load weights', load),
    ),
    IO.slider('Training steps:', {
        min: 500,
        max: 20000,
        step: 500,
        value: stepsToTrain,
        onChange: value => { stepsToTrain = value; },
    }),
    promptRow,
    IO.slider('Next characters to predict (M):', {
        min: 10,
        max: 500,
        step: 10,
        value: numChars,
        onChange: value => { numChars = value; },
    }),
    IO.slider('Temperature:', {
        min: 0.1,
        max: 1,
        step: 0.05,
        value: temperature,
        onChange: value => { temperature = value; },
    }),
    IO.button('Predict next characters', generate),
    output,
);
ui;
