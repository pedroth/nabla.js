import { Symbolic } from "../Symbolic/index.js";
import { NeuralNet } from "../NeuralNet/index.js";

const { real, realVar, vec, exp, log } = Symbolic;

// A character level GPT, a port of https://gist.github.com/karpathy/8627fe009c40f57531cb18360106ce95 totally made by ClaudeAI  with src/Symbolic 
//
// The architecture is the same as microGPT: token + position embeddings, rmsnorm, multi-head causal self-attention,
// a relu MLP, residual connections and a linear head, trained with Adam (linear learning rate decay) on the next character.
// Simplifications:
// - The tokens are characters and there is no BOS token, the text is cut in random windows of `blockSize` characters.
// - There is no max-subtraction in the softmax.
// - relu is the smooth relu of NeuralNet.ACTIVATIONS.
//
// The autograd is the Symbolic engine (Symbolic.backward + Symbolic.compile). A single symbolic graph of the whole network
// has too many nodes, so the network is split into modules (embed, qkv, attention, mlp, head) with a small symbolic graph each.
// A module is compiled once and applied to every position of the window.
// The gradient between modules is chained by hand: the backward of a module is the symbolic gradient of <cotangent, module(x)>,
// where the cotangent is the gradient of the loss with respect to the module output (vector-Jacobian product).
//
// Speed: the parameters live in one Float64Array (theta). Each module has its own Float64Array buffer laid out as
// [weights | inputs | cotangents], and its functions are compiled with Symbolic.compile(expr, { argNames }),
// so they read buffer[i] instead of copying a { name: value } object into an array on every call.

// ---------------------------------------------------------------------------------------------------------------------
// Symbolic building blocks, they work with arrays of symbolic scalars (like the python lists of Value in microGPT)
// ---------------------------------------------------------------------------------------------------------------------

// Balanced tree instead of a chain: graph depth is O(log n), so the recursive Symbolic traversals don't overflow the stack.
const sum = terms => {
    if (terms.length === 1) return terms[0];
    const half = terms.length >> 1; // floor(n / 2)
    return sum(terms.slice(0, half)).add(sum(terms.slice(half)));
};
const dot = (a, b) => sum(a.map((ai, i) => ai.mul(b[i])));
const linear = (x, w) => w.map(row => dot(row, x));
const softmax = logits => {
    const exps = logits.map(logit => exp(logit));
    const total = sum(exps);
    return exps.map(e => e.div(total));
};
const rmsnorm = x => {
    const meanSquare = sum(x.map(xi => xi.mul(xi))).div(real(x.length));
    const scale = exp(real(-0.5).mul(log(meanSquare.add(real(1e-5))))); // (ms + eps)^(-1/2)
    return x.map(xi => xi.mul(scale));
};
const residual = (x, y) => x.map((xi, i) => xi.add(y[i]));

// ---------------------------------------------------------------------------------------------------------------------
// Module: a differentiable function with a small symbolic graph, compiled lazily.
// inputs: [{ dim, constant }], inputs are the variables `in{group}_{index}`, constant inputs (e.g. targets) have no gradient.
// build(inputs, matrix): returns the outputs, matrix(name, rows, cols) declares weights named `{name}_{row}_{col}`.
// Before use, bind(keyIndex) maps the weights to their index in theta, and sync(theta) copies their values.
// ---------------------------------------------------------------------------------------------------------------------
function createModule({ inputs: inputSpecs, build }) {
    const weights = new Map();
    const matrix = (name, rows, cols) => Array.from({ length: rows }, (_, i) => Array.from({ length: cols }, (_, j) => {
        const weightName = `${name}_${i}_${j}`;
        if (!weights.has(weightName)) weights.set(weightName, realVar(weightName));
        return weights.get(weightName);
    }));
    const inputNames = inputSpecs.map(({ dim }, group) => Array.from({ length: dim }, (_, j) => `in${group}_${j}`));
    const inputVars = inputSpecs.map(({ constant }, group) => inputNames[group].map(name => realVar(name, Boolean(constant))));
    const outputs = build(inputVars, matrix);
    const weightNames = [...weights.keys()];
    const cotangentNames = outputs.map((_, j) => `cot_${j}`);

    // buffer layout: [weights | inputs | cotangents]
    const argNames = [...weightNames, ...inputNames.flat(), ...cotangentNames];
    const slot = new Map(argNames.map((name, i) => [name, i]));
    const inputOffsets = inputNames.map(names => slot.get(names[0]));
    const cotangentOffset = weightNames.length + inputNames.flat().length;
    const buffer = new Float64Array(argNames.length);
    let thetaIndex = null; // thetaIndex[i] is the index in theta of the i-th weight
    const setInputs = values => values.forEach((group, g) => buffer.set(group, inputOffsets[g]));

    let compiledForward = null;
    let compiledBackward = null;
    // Routing of the gradient components, as typed arrays for speed:
    // gradient[weightFrom[i]] goes to grads[weightTo[i]] (theta index), gradient[inputFrom[i]] goes to the flat input inputTo[i].
    let weightFrom, weightTo, inputFrom, inputTo;
    const inputDims = inputSpecs.map(({ dim }) => dim);
    const inputStarts = inputDims.map((_, g) => inputDims.slice(0, g).reduce((a, b) => a + b, 0));
    const prepareBackward = () => {
        // s = <cot, outputs>, its gradient with respect to the variables is the vector-Jacobian product.
        const cotangents = cotangentNames.map(name => realVar(name, true));
        const scalar = dot(cotangents, outputs);
        const weightCount = weightNames.length;
        const gradientNames = scalar.vars.filter(variable => !variable.isParam).map(variable => variable.name);
        const isWeight = gradientNames.map(name => slot.get(name) < weightCount);
        const indicesOf = flag => gradientNames.map((_, i) => i).filter(i => isWeight[i] === flag);
        weightFrom = Int32Array.from(indicesOf(true));
        weightTo = Int32Array.from(weightFrom, i => thetaIndex[slot.get(gradientNames[i])]);
        inputFrom = Int32Array.from(indicesOf(false));
        inputTo = Int32Array.from(inputFrom, i => slot.get(gradientNames[i]) - weightCount);
        const compiled = Symbolic.compile(Symbolic.backward(scalar), { argNames });
        compiledBackward = gradientNames.length === 1 ? x => [compiled(x)] : compiled;
    };

    return {
        weightNames,
        bind(keyIndex) {
            thetaIndex = weightNames.map(name => keyIndex.get(name));
        },
        sync(theta) {
            for (let i = 0; i < thetaIndex.length; i++) buffer[i] = theta[thetaIndex[i]];
        },
        forward(values) {
            compiledForward ??= Symbolic.compile(vec(...outputs), { argNames });
            setInputs(values);
            return compiledForward(buffer);
        },
        // Returns the gradient with respect to each input group, the gradient of the weights is added to `grads` (indexed like theta).
        backward(values, cotangent, grads) {
            if (compiledBackward === null) prepareBackward();
            setInputs(values);
            buffer.set(cotangent, cotangentOffset);
            const gradient = compiledBackward(buffer);
            for (let i = 0; i < weightFrom.length; i++) grads[weightTo[i]] += gradient[weightFrom[i]];
            const flatInputGrads = new Float64Array(inputStarts[inputStarts.length - 1] + inputDims[inputDims.length - 1]);
            for (let i = 0; i < inputFrom.length; i++) flatInputGrads[inputTo[i]] = gradient[inputFrom[i]];
            const inputGrads = inputDims.map((dim, g) => Array.from(flatInputGrads.subarray(inputStarts[g], inputStarts[g] + dim)));
            return inputGrads;
        },
    };
}

const gaussian = () => Math.sqrt(-2 * Math.log(1 - Math.random())) * Math.cos(2 * Math.PI * Math.random());
const add = (a, b) => a.map((ai, i) => ai + b[i]);

export class MicroGPT {
    // vocab: string with one character per token.
    constructor({ vocab, nLayer = 1, nEmbd = 16, nHead = 4, blockSize = 16, theta = null }) {
        if (typeof vocab !== "string" || vocab.length === 0) throw new Error("vocab must be a non empty string");
        if (nEmbd % nHead !== 0) throw new Error("nEmbd must be divisible by nHead");
        Object.assign(this, { vocab: [...new Set(vocab)].join(""), nLayer, nEmbd, nHead, blockSize });
        this.vocabSize = this.vocab.length;
        this.tokenOf = new Map([...this.vocab].map((char, id) => [char, id]));
        this.buildModules();
        this.initParameters();
        if (theta) this.setWeights(theta);
    }

    // The vocabulary is the `maxVocab` most frequent characters of the text, sorted.
    static fromText(text, config = {}) {
        const { maxVocab = 64, ...rest } = config;
        const counts = new Map();
        for (const char of text) counts.set(char, (counts.get(char) ?? 0) + 1);
        const vocab = [...counts.entries()].sort((a, b) => b[1] - a[1]).slice(0, maxVocab).map(([char]) => char).sort().join("");
        return new MicroGPT({ vocab, ...rest });
    }

    static fromJSON(json) {
        return new MicroGPT({ ...json.config, theta: json.theta });
    }

    toJSON() {
        const { vocab, nLayer, nEmbd, nHead, blockSize } = this;
        return { config: { vocab, nLayer, nEmbd, nHead, blockSize }, theta: this.getWeights() };
    }

    get numParams() {
        return this.thetaKeys.length;
    }

    // Weights as { [name]: value }.
    getWeights() {
        return Object.fromEntries(this.thetaKeys.map((key, i) => [key, this.theta[i]]));
    }

    setWeights(weights) {
        this.thetaKeys.forEach((key, i) => {
            if (weights[key] !== undefined) this.theta[i] = weights[key];
        });
        this.syncModules();
    }

    encode(text) {
        return [...text].filter(char => this.tokenOf.has(char)).map(char => this.tokenOf.get(char));
    }

    decode(ids) {
        return ids.map(id => this.vocab[id]).join("");
    }

    buildModules() {
        const { vocabSize: V, nLayer, nEmbd: E, nHead, blockSize } = this;
        const headDim = E / nHead;
        // x = rmsnorm(token embedding + position embedding)
        this.embed = createModule({
            inputs: [{ dim: E }, { dim: E }],
            build: ([tokenEmbedding, positionEmbedding]) => rmsnorm(residual(tokenEmbedding, positionEmbedding)),
        });
        // x -> [q, k, v]
        this.qkv = Array.from({ length: nLayer }, (_, layer) => createModule({
            inputs: [{ dim: E }],
            build: ([x], matrix) => {
                const xn = rmsnorm(x);
                return ["wq", "wk", "wv"].flatMap(name => linear(xn, matrix(`layer${layer}.attn_${name}`, E, E)));
            },
        }));
        // (q_t, k_0..t, v_0..t) -> multi-head attention output at position t, there is no weight so it is shared by the layers.
        this.attention = Array.from({ length: blockSize }, (_, t) => createModule({
            inputs: [{ dim: E }, { dim: (t + 1) * E }, { dim: (t + 1) * E }],
            build: ([q, k, v]) => {
                const out = [];
                for (let head = 0; head < nHead; head++) {
                    const start = head * headDim;
                    const slice = (vector, position) => vector.slice(position * E + start, position * E + start + headDim);
                    const scores = Array.from({ length: t + 1 }, (_, position) =>
                        dot(q.slice(start, start + headDim), slice(k, position)).div(real(Math.sqrt(headDim)))
                    );
                    const weightsOfHead = softmax(scores);
                    for (let j = 0; j < headDim; j++) {
                        out.push(sum(weightsOfHead.map((w, position) => w.mul(v[position * E + start + j]))));
                    }
                }
                return out;
            },
        }));
        // (attention output, x) -> x of the next layer: output projection, residual, mlp, residual.
        this.mlp = Array.from({ length: nLayer }, (_, layer) => createModule({
            inputs: [{ dim: E }, { dim: E }],
            build: ([attention, x], matrix) => {
                const afterAttention = residual(linear(attention, matrix(`layer${layer}.attn_wo`, E, E)), x);
                const hidden = linear(rmsnorm(afterAttention), matrix(`layer${layer}.mlp_fc1`, 4 * E, E))
                    .map(NeuralNet.ACTIVATIONS.relu.symbolic);
                return residual(linear(hidden, matrix(`layer${layer}.mlp_fc2`, E, 4 * E)), afterAttention);
            },
        }));
        // x -> logits
        this.logitsHead = createModule({
            inputs: [{ dim: E }],
            build: ([x], matrix) => linear(x, matrix("lm_head", V, E)),
        });
        // (x, one hot target) -> cross entropy: log(sum exp(logits)) - logit of the target
        this.lossHead = createModule({
            inputs: [{ dim: E }, { dim: V, constant: true }],
            build: ([x, target], matrix) => {
                const logits = linear(x, matrix("lm_head", V, E));
                return [log(sum(logits.map(logit => exp(logit)))).sub(dot(target, logits))];
            },
        });
        this.modules = [this.embed, ...this.qkv, ...this.attention, ...this.mlp, this.logitsHead, this.lossHead];
    }

    initParameters() {
        const { vocabSize: V, nEmbd: E, blockSize } = this;
        const names = [
            ...Array.from({ length: V * E }, (_, i) => `wte_${Math.floor(i / E)}_${i % E}`),
            ...Array.from({ length: blockSize * E }, (_, i) => `wpe_${Math.floor(i / E)}_${i % E}`),
            ...this.modules.flatMap(module => module.weightNames),
        ];
        this.thetaKeys = [...new Set(names)];
        this.keyIndex = new Map(this.thetaKeys.map((key, i) => [key, i]));
        this.wteOffset = 0;
        this.wpeOffset = V * E;
        this.theta = new Float64Array(this.thetaKeys.length);
        this.modules.forEach(module => module.bind(this.keyIndex));
        this.reset();
    }

    // Copies theta into the buffers of the modules, call it after changing theta.
    syncModules() {
        this.modules.forEach(module => module.sync(this.theta));
    }

    // Random weights, N(0, 0.08^2) like microGPT.
    reset() {
        for (let i = 0; i < this.theta.length; i++) this.theta[i] = 0.08 * gaussian();
        this.syncModules();
    }

    tokenEmbedding(id) {
        const start = this.wteOffset + id * this.nEmbd;
        return this.theta.subarray(start, start + this.nEmbd);
    }

    positionEmbedding(t) {
        const start = this.wpeOffset + t * this.nEmbd;
        return this.theta.subarray(start, start + this.nEmbd);
    }

    // Runs the network over the ids (at most blockSize), returns what the backward pass needs.
    forwardPass(ids) {
        const { nLayer, nEmbd: E } = this;
        let x = ids.map((id, t) => this.embed.forward([this.tokenEmbedding(id), this.positionEmbedding(t)]));
        const layers = [];
        for (let layer = 0; layer < nLayer; layer++) {
            const qkv = x.map(xt => this.qkv[layer].forward([xt]));
            const q = qkv.map(row => row.slice(0, E));
            const k = qkv.map(row => row.slice(E, 2 * E));
            const v = qkv.map(row => row.slice(2 * E));
            const attention = x.map((_, t) => this.attention[t].forward([q[t], k.slice(0, t + 1).flat(), v.slice(0, t + 1).flat()]));
            const next = x.map((xt, t) => this.mlp[layer].forward([attention[t], xt]));
            layers.push({ x, q, k, v, attention });
            x = next;
        }
        return { layers, x };
    }

    // Logits of the next character, `ids` is the context.
    logits(ids) {
        const context = ids.slice(-this.blockSize);
        const { x } = this.forwardPass(context);
        return this.logitsHead.forward([x[context.length - 1]]);
    }

    // Mean cross entropy of predicting window[1..] from window[..-1].
    // Adds scale * gradient of the loss to `grads` (a Float64Array indexed like theta).
    lossAndGradient(window, grads, scale = 1) {
        const { vocabSize: V, nLayer, nEmbd: E } = this;
        const ids = window.slice(0, -1);
        const targets = window.slice(1);
        const n = ids.length;
        const { layers, x } = this.forwardPass(ids);
        const oneHot = target => Array.from({ length: V }, (_, i) => i === target ? 1 : 0);

        let loss = 0;
        let dx = x.map((xt, t) => {
            const input = [xt, oneHot(targets[t])];
            loss += this.lossHead.forward(input)[0] / n;
            return this.lossHead.backward(input, [scale / n], grads)[0];
        });

        for (let layer = nLayer - 1; layer >= 0; layer--) {
            const { x: xs, q, k, v, attention } = layers[layer];
            const dAttention = [];
            const dResidual = [];
            xs.forEach((xt, t) => {
                const [da, dr] = this.mlp[layer].backward([attention[t], xt], dx[t], grads);
                dAttention.push(da);
                dResidual.push(dr);
            });
            const dq = xs.map(() => new Array(E).fill(0));
            const dk = xs.map(() => new Array(E).fill(0));
            const dv = xs.map(() => new Array(E).fill(0));
            xs.forEach((_, t) => {
                const input = [q[t], k.slice(0, t + 1).flat(), v.slice(0, t + 1).flat()];
                const [gq, gk, gv] = this.attention[t].backward(input, dAttention[t], grads);
                dq[t] = add(dq[t], gq);
                for (let position = 0; position <= t; position++) {
                    dk[position] = add(dk[position], gk.slice(position * E, (position + 1) * E));
                    dv[position] = add(dv[position], gv.slice(position * E, (position + 1) * E));
                }
            });
            dx = xs.map((xt, t) => {
                const [fromQkv] = this.qkv[layer].backward([xt], [...dq[t], ...dk[t], ...dv[t]], grads);
                return add(dResidual[t], fromQkv);
            });
        }

        ids.forEach((id, t) => {
            const [dToken, dPosition] = this.embed.backward([this.tokenEmbedding(id), this.positionEmbedding(t)], dx[t], grads);
            const tokenStart = this.wteOffset + id * E;
            const positionStart = this.wpeOffset + t * E;
            for (let j = 0; j < E; j++) {
                grads[tokenStart + j] += dToken[j];
                grads[positionStart + j] += dPosition[j];
            }
        });
        return loss;
    }

    // Trains on random windows of the text (a string or an array of ids) with Adam and linear learning rate decay, like microGPT.
    // onStep({ step, steps, loss }) is called after every step, if it returns false the training stops.
    // It yields to the event loop regularly, so it can run next to a UI.
    async fit(text, { steps = 1000, batchSize = 1, learningRate = 0.01, beta1 = 0.85, beta2 = 0.99, onStep } = {}) {
        const ids = typeof text === "string" ? this.encode(text) : text;
        const windowSize = this.blockSize + 1;
        if (ids.length < windowSize) throw new Error(`The text needs at least ${windowSize} known characters`);
        const { theta } = this;
        const grads = new Float64Array(theta.length);
        const m = new Float64Array(theta.length);
        const v = new Float64Array(theta.length);
        const eps = 1e-8;
        let lastYield = Date.now();
        let loss = NaN;
        for (let step = 0; step < steps; step++) {
            grads.fill(0);
            loss = 0;
            for (let b = 0; b < batchSize; b++) {
                const start = Math.floor(Math.random() * (ids.length - windowSize + 1));
                loss += this.lossAndGradient(ids.slice(start, start + windowSize), grads, 1 / batchSize) / batchSize;
            }
            if (!Number.isFinite(loss)) throw new Error("Loss must be finite, try a smaller learning rate");
            // Adam with bias correction and linear learning rate decay
            const lr = learningRate * (1 - step / steps);
            const correction1 = 1 - beta1 ** (step + 1);
            const correction2 = 1 - beta2 ** (step + 1);
            for (let i = 0; i < theta.length; i++) {
                m[i] = beta1 * m[i] + (1 - beta1) * grads[i];
                v[i] = beta2 * v[i] + (1 - beta2) * grads[i] * grads[i];
                theta[i] -= lr * (m[i] / correction1) / (Math.sqrt(v[i] / correction2) + eps);
            }
            this.syncModules();
            if (onStep && (await onStep({ step: step + 1, steps, loss })) === false) break;
            if (Date.now() - lastYield > 30) {
                await new Promise(resolve => setTimeout(resolve));
                lastYield = Date.now();
            }
        }
        return loss;
    }

    // Samples `numChars` characters after the prompt, temperature in (0, 1] goes from conservative to creative.
    generate(prompt, numChars, temperature = 0.5) {
        const ids = this.encode(prompt);
        if (ids.length === 0) ids.push(this.tokenOf.get("\n") ?? 0);
        let output = "";
        for (let i = 0; i < numChars; i++) {
            const logits = this.logits(ids);
            const max = Math.max(...logits);
            const weights = logits.map(logit => Math.exp((logit - max) / temperature));
            let threshold = Math.random() * weights.reduce((a, b) => a + b, 0);
            let next = weights.findIndex(weight => (threshold -= weight) <= 0);
            if (next < 0) next = weights.length - 1;
            ids.push(next);
            output += this.vocab[next];
        }
        return output;
    }

    toString() {
        return `MicroGPT(vocab=${this.vocabSize}, layers=${this.nLayer}, embd=${this.nEmbd}, heads=${this.nHead}, block=${this.blockSize}, params=${this.numParams})`;
    }
}
