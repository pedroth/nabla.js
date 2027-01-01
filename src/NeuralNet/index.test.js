import { expect, test } from "bun:test";
import { NeuralNet } from "./index.js";
import { NMath } from "../NMath/index.js";

test("positional encoding expands each coordinate with Fourier features", () => {
    const network = NeuralNet.builder()
        .input(2)
        .positionalEncoding(0)
        .layer(1, NeuralNet.ACTIVATIONS.linear)
        .build();
    const weights = Object.fromEntries(
        Object.keys(network.weightsMap).map(key => [key, 0])
    );

    expect(Object.keys(weights).filter(key => key.startsWith("W1")).length).toBe(6);

    weights["W1_{0}^{0}"] = 1;
    weights["W1_{0}^{1}"] = 2;
    weights["W1_{0}^{2}"] = 3;
    network.setWeights(weights);

    expect(network.eval([0.5, 0])).toBeCloseTo(0.5 + 2);
});

test("positional encoding validates its frequency count", () => {
    expect(() => NeuralNet.builder().positionalEncoding(-1)).toThrow(
        "Number of positional encoding frequency bands must be a non-negative integer"
    );
});

test("evaluates NMath vectors as network inputs", () => {
    const network = NeuralNet.builder()
        .input(3)
        .layer(1, NeuralNet.ACTIVATIONS.linear)
        .build();
    const weights = Object.fromEntries(
        Object.keys(network.weightsMap).map(key => [key, 0])
    );

    weights["W0_{0}^{0}"] = 1;
    weights["W0_{0}^{1}"] = 2;
    weights["W0_{0}^{2}"] = 3;
    network.setWeights(weights);

    expect(network.eval(NMath.vec(1, 2, 3))).toBe(14);
});
test("df returns the gradient with respect to the weights", () => {
    const network = NeuralNet.builder()
        .input(2)
        .layer(1, NeuralNet.ACTIVATIONS.linear)
        .build();
    network.setWeights({ "W0_{0}^{0}": 2, "W0_{0}^{1}": 3, "b0_0": 1 });

    // f = W00 * x0 + W01 * x1 + b0 => df/dW = (x0, x1, 1)
    expect(network.df([5, 7])).toEqual([5, 7, 1]);
    // compiled gradient is cached and reused
    const cached = network.dfSymbolicNN;
    expect(network.df([-1, 4])).toEqual([-1, 4, 1]);
    expect(network.dfSymbolicNN).toBe(cached);
});

test("df through a sigmoid activation", () => {
    const network = NeuralNet.builder()
        .input(1)
        .layer(1, NeuralNet.ACTIVATIONS.sigmoid)
        .build();
    network.setWeights({ "W0_{0}^{0}": 0.5, "b0_0": -0.25 });
    const x = 2;
    const s = network.eval([x]);
    const z = 0.5 * x - 0.25;
    expect(s).toBeCloseTo(1 / (1 + Math.exp(-z)));
    const [dW, db] = network.df([x]);
    expect(dW).toBeCloseTo(s * (1 - s) * x);
    expect(db).toBeCloseTo(s * (1 - s));
});

test("toString and toVisual", () => {
    const network = NeuralNet.builder()
        .input(2)
        .layer(1, NeuralNet.ACTIVATIONS.linear)
        .build();
    expect(network.toString()).toBe(
        'NeuralNet(inputDim=2, hiddenLayers=[{"numberOfNeurons":1,"activation":{"name":"linear"}}])'
    );
    const visual = network.toVisual();
    expect(visual.type).toBe("latex");
    expect(visual.value).toContain("W0_{0}^{0}");
    expect(visual.value).toContain("x_0");
    expect(visual.value).toContain("b0_0");
});

describe("slice", () => {
    const { linear } = NeuralNet.ACTIVATIONS;
    const network = NeuralNet.builder().input(3).layer(4).layer(2, linear).layer(4).layer(3, linear).build();

    test("composing the two parts gives the whole network", () => {
        const input = [0.1, -0.5, 0.7];
        const encoder = network.slice(0, 2);
        const decoder = network.slice(2);
        const output = Array.from(decoder.eval(Array.from(encoder.eval(input))));
        Array.from(network.eval(input)).forEach((value, i) => expect(output[i]).toBeCloseTo(value, 10));
    });

    test("copies the weights", () => {
        const encoder = network.slice(0, 2);
        const before = { ...network.weightsMap };
        encoder.setWeights(Object.fromEntries(Object.keys(encoder.weightsMap).map(key => [key, 1])));
        expect(network.weightsMap).toEqual(before);
    });

    test("rejects invalid layers", () => {
        expect(() => network.slice(2, 2)).toThrow();
        expect(() => network.slice(0, 5)).toThrow();
        const encoded = NeuralNet.builder().input(2).positionalEncoding(1).layer(2).build();
        expect(() => encoded.slice(1)).toThrow("positional encoding");
    });
});
