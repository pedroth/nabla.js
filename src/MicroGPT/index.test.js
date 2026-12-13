import { expect, test } from "bun:test";
import { MicroGPT } from "./index.js";

const smallConfig = { vocab: "abcd", nLayer: 2, nEmbd: 8, nHead: 2, blockSize: 5 };

test("encodes and decodes with the vocabulary of the text", () => {
    const model = MicroGPT.fromText("hello world", { nEmbd: 8, nHead: 2, blockSize: 4 });
    expect(model.vocab).toBe(" dehlorw");
    expect(model.decode(model.encode("hello"))).toBe("hello");
    expect(model.encode("hex!")).toHaveLength(2); // unknown characters are dropped
});

test("maxVocab keeps the most frequent characters", () => {
    const model = MicroGPT.fromText("aaaabbbc", { maxVocab: 2, nEmbd: 8, nHead: 2, blockSize: 4 });
    expect(model.vocab).toBe("ab");
});

test("validates its configuration", () => {
    expect(() => new MicroGPT({ vocab: "", nEmbd: 8, nHead: 2 })).toThrow("vocab must be a non empty string");
    expect(() => new MicroGPT({ vocab: "ab", nEmbd: 7, nHead: 2 })).toThrow("nEmbd must be divisible by nHead");
});

test("an untrained model is close to uniform", () => {
    const model = new MicroGPT(smallConfig);
    const loss = model.lossAndGradient([0, 1, 2, 3, 0, 1], new Float64Array(model.numParams));
    expect(loss).toBeCloseTo(Math.log(4), 0);
});

test("the gradient of the symbolic modules matches finite differences", () => {
    const model = new MicroGPT(smallConfig);
    const window = [0, 1, 2, 3, 1, 2];
    const zeros = () => new Float64Array(model.numParams);
    const grads = zeros();
    model.lossAndGradient(window, grads);
    const indices = [...grads.keys()].filter(i => grads[i] !== 0);
    expect(indices.length).toBeGreaterThan(0.9 * model.numParams);
    const h = 1e-5;
    for (let i = 0; i < 30; i++) {
        const key = indices[Math.floor(Math.random() * indices.length)];
        const value = model.theta[key];
        model.theta[key] = value + h;
        model.syncModules();
        const up = model.lossAndGradient(window, zeros());
        model.theta[key] = value - h;
        model.syncModules();
        const down = model.lossAndGradient(window, zeros());
        model.theta[key] = value;
        model.syncModules();
        expect(grads[key]).toBeCloseTo((up - down) / (2 * h), 5);
    }
});

test("fit learns a periodic text and generate continues it", async () => {
    const model = new MicroGPT(smallConfig);
    const text = "abcd".repeat(50);
    const losses = [];
    await model.fit(text, { steps: 150, batchSize: 2, learningRate: 0.02, onStep: ({ loss }) => { losses.push(loss); } });
    expect(losses).toHaveLength(150);
    expect(losses[losses.length - 1]).toBeLessThan(0.5 * losses[0]);
    expect(model.generate("abcdabc", 6, 0.1)).toBe("dabcda");
});

test("fit stops when onStep returns false", async () => {
    const model = new MicroGPT(smallConfig);
    let calls = 0;
    await model.fit("abcd".repeat(10), { steps: 50, onStep: () => ++calls < 3 });
    expect(calls).toBe(3);
});

test("fit needs enough text", async () => {
    const model = new MicroGPT(smallConfig);
    await expect(model.fit("abc", { steps: 1 })).rejects.toThrow("at least 6 known characters");
});

test("weights survive a JSON round trip", () => {
    const model = new MicroGPT(smallConfig);
    const copy = MicroGPT.fromJSON(JSON.parse(JSON.stringify(model)));
    expect(copy.vocab).toBe(model.vocab);
    const context = [0, 1, 2];
    expect(copy.logits(context)).toEqual(model.logits(context));
});

test("generate returns the requested number of characters of the vocabulary", () => {
    const model = new MicroGPT(smallConfig);
    const output = model.generate("ab", 12);
    expect(output).toHaveLength(12);
    expect([...output].every(char => model.vocab.includes(char))).toBe(true);
    expect(model.generate("", 3)).toHaveLength(3);
});
