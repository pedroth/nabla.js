import { Symbolic } from "../Symbolic/index.js";
import { DataScience } from "../DataScience/index.js";
const { buildInput } = DataScience;
const { vectorVar, matrixVar, div, real, add, exp, log, sin, cos, vec } = Symbolic;

export class NeuralNet {
    constructor(inputDim, hiddenLayers) {
        this.inputDim = inputDim;
        this.hiddenLayers = hiddenLayers;
        this.outputDim = hiddenLayers[hiddenLayers.length - 1].numberOfNeurons;
        this.symbolicNN = vectorVar("x", this.inputDim);
        this.symbolicNN.components.forEach(realVar => {
            realVar.isParam = true;
        });
        this.hiddenLayers.forEach((layer, index) => {
            if (layer.type === "positionalEncoding") {
                const components = this.symbolicNN.components.flatMap(value => {
                    const encoding = [value];
                    for (let frequencyIndex = 0; frequencyIndex <= layer.numberOfNeurons; frequencyIndex++) {
                        const frequency = real((2 ** frequencyIndex) * Math.PI);
                        encoding.push(sin(frequency.mul(value)), cos(frequency.mul(value)));
                    }
                    return encoding;
                });
                this.symbolicNN = vec(...components);
                return;
            }

            const inDim = this.symbolicNN.dim;
            const weights = matrixVar(`W${index}`, layer.numberOfNeurons, inDim);
            const biases = vectorVar(`b${index}`, layer.numberOfNeurons);
            this.symbolicNN = weights.prod(this.symbolicNN).add(biases).map(layer.activation.symbolic);
        });
        this.symbolicNN = this.symbolicNN.dim === 1 ? this.symbolicNN.components[0] : this.symbolicNN;
        this.compiledNN = Symbolic.compile(this.symbolicNN);
        this.model = this.symbolicNN;

        this.weightsMap = {};
        this.symbolicNN.vars.forEach((v) => {
            if (!v.isParam) {
                this.weightsMap[v.name] = (2 * Math.random() - 1) * 0.01;
            }
        });
    }

    setWeights(weights) {
        Object.keys(weights).forEach((key) => {
            if (this.weightsMap[key] !== undefined) {
                this.weightsMap[key] = weights[key];
            }
        });
    }

    eval(input) {
        const argMap = buildInput(input, this.symbolicNN);
        return this.compiledNN({ ...argMap, ...this.weightsMap });
    }

    df(input) {
        if(this.dfSymbolicNN === undefined) {
            this.dfSymbolicNN =  Symbolic.compile(Symbolic.backward(this.symbolicNN));
        }
        const argMap = buildInput(input, this.symbolicNN);
        return this.dfSymbolicNN({ ...argMap, ...this.weightsMap });
    }

    /**
     * The layers from `from` up to, not including, `to`, as a network of their own with a copy of their weights.
     * For example the encoder and the decoder of an autoencoder. A positional encoding counts as a layer, and the
     * network cannot start just after one.
     */
    slice(from, to = this.hiddenLayers.length) {
        if (!Number.isInteger(from) || !Number.isInteger(to) || from < 0 || from >= to || to > this.hiddenLayers.length) {
            throw new Error(`Invalid layers ${from} to ${to} of ${this.hiddenLayers.length}`);
        }
        const previous = this.hiddenLayers[from - 1];
        if (previous?.type === "positionalEncoding") {
            throw new Error("A network cannot start just after a positional encoding");
        }
        const network = new NeuralNet(previous?.numberOfNeurons ?? this.inputDim, this.hiddenLayers.slice(from, to));
        network.setWeights(Object.fromEntries(Object.keys(network.weightsMap).map(key => {
            const source = key.replace(/^([Wb])(\d+)/, (_, name, layer) => `${name}${Number(layer) + from}`);
            return [key, this.weightsMap[source]];
        })));
        return network;
    }

    toString() {
        return `NeuralNet(inputDim=${this.inputDim}, hiddenLayers=${JSON.stringify(this.hiddenLayers)})`;
    }

    toVisual() {
        return {
            type: "latex",
            value: this.symbolicNN.toVisual().value,
        };
    }

    static fromJSON(json) {
        return new NeuralNet(json.inputLayer, json.hiddenLayers);
    }

    static builder() {
        return new NeuralNetBuilder();
    }

    static ACTIVATIONS = {
        sigmoid: {
            name: "sigmoid",
            symbolic: x => div(real(1), add(real(1), exp(x.mul(real(-1))))),
        },
        relu: {
            name: "relu",
            symbolic: x => real(1 / 10).mul(log(real(1).add(exp(x.mul(real(10)))))),
        },
        linear: {
            name: "linear",
            symbolic: x => x,
        },
    }
}

class NeuralNetBuilder {
    constructor() {
        this.inputLayer = null;
        this.hiddenLayers = [];
    }

    input(numberOfNeurons) {
        this.inputLayer = numberOfNeurons;
        return this;
    }

    layer(numberOfNeurons, activation = NeuralNet.ACTIVATIONS.relu) {
        this.hiddenLayers.push({
            numberOfNeurons,
            activation,
        });
        return this;
    }

    positionalEncoding(numberOfNeurons) {
        if (!Number.isInteger(numberOfNeurons) || numberOfNeurons < 0) {
            throw new Error("Number of positional encoding frequency bands must be a non-negative integer");
        }
        this.hiddenLayers.push({
            type: "positionalEncoding",
            numberOfNeurons,
        });
        return this;
    }

    build() {
        if (this.inputLayer === null) {
            throw new Error("Input layer must be defined");
        }
        return new NeuralNet(this.inputLayer, this.hiddenLayers);
    }
}
