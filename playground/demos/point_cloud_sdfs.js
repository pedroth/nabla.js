const {OPTIMIZERS} = DataScience;
const {vec} = NMath;

// name -> hidden layers of each architecture, the first one is the default
const ARCHITECTURES = {
    "3 layers of 20": builder => builder.layer(20).layer(20).layer(20),
    "Positional encoding + 3 layers of 20": builder => builder.positionalEncoding(2).layer(20).layer(20).layer(20),
    "Small: 2 layers of 8": builder => builder.layer(8).layer(8),
};

const createNetwork = name => ARCHITECTURES[name](NeuralNet.builder().input(3))
    .layer(1, NeuralNet.ACTIVATIONS.linear)
    .build();

function smin(a, b, k = 32) {
        const res = Math.exp(-k * a) + Math.exp(-k * b);
        return -Math.log(res) / k;
}

const distanceToVertices = (point, vectors) => {
  let min = Number.POSITIVE_INFINITY;
  for(let i = 0; i < vectors.length; i++) {
    min = smin(min, point.sub(vectors[i]).length() - 0.05);
  }
  return min;
}

const trainXs = NArray.range(10000).map(() => vec.random(3).map(value => 2 * value - 1));

let mesh = "Bunny";
let architecture = Object.keys(ARCHITECTURES)[0];
const image = IO.sdfViewSymGL(createNetwork(architecture), {aabbClip: {min: [-1.2,-1.2,-1.2], max: [1.2,1.2,1.2]}});
//const image = IO.sdfViewSym(nn);
//const image = IO.sdfView(point => nn.eval(point))

const train = async ([name, architecture], progress, check) => {
    const {vectors: normalizedVertices} = await IO.loadShape(name);
    check();
    const trainYs = trainXs.map(point => distanceToVertices(point, normalizedVertices));
    const nn = createNetwork(architecture);
    await IO.train(trainXs, trainYs, nn, {
        label: `Training on ${name}`,
        progress,
        check, // stops the fit
        onStep: () => image.setExpression(nn),
        epochs: 5000,
        batch: 50,
        optimizer: OPTIMIZERS.ADAMW({learningRate: 0.01}),
        continuationEvery: 50,
    });
    return nn;
};

const statusLine = IO.status("", {width: "auto"});
// Shows the network of the selected mesh and architecture, training it first if needed.
const networks = IO.lazy(train, {
    status: statusLine,
    cancel: true,
    message: key => `Preparing ${key.join(", ")}, the page freezes for a while...`,
    show: (nn, key) => {
        image.setExpression(nn);
        return `${key.join(", ")}: trained`;
    },
});
const select = () => networks.select([mesh, architecture]);

const ui = IO.UI(
    IO.select("Mesh:", Object.keys(IO.MESHES), {value: mesh, onChange: name => { mesh = name; select(); }}),
    IO.select("Network:", Object.keys(ARCHITECTURES), {
        value: architecture,
        onChange: name => { architecture = name; select(); },
    }),
    statusLine,
    image,
);
setTimeout(select);
ui;
