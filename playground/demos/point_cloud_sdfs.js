const {fitDataAsync, OPTIMIZERS} = DataScience;
const {vec} = NMath;
const {normalizeVectors} = Utils;

// name -> file of each mesh, smallest first
const MESHES = {
    "Pretzel": "/assets/pretzel.obj",
    "Double torus": "/assets/2torus.obj",
    "Bunny": "/assets/bunny.obj",
    "Spot": "/assets/spot.obj",
    "Rocker": "/assets/rocker.obj",
    "Bob": "/assets/bob.obj",
    "Pelvis": "/assets/pelvis.obj",
    "Tiger": "/assets/tiger.obj",
};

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

const train = async (name, architecture, id) => {
    const {vertices} = await IO.loadMesh(MESHES[name]);
    if (id !== request) return;
    const normalizedVertices = normalizeVectors(vertices.map(vertex => vec(...vertex)), {zUp: true});
    const trainYs = trainXs.map(point => distanceToVertices(point, normalizedVertices));
    const nn = createNetwork(architecture);
    const show = theta => {
        nn.setWeights(theta);
        image.setExpression(nn);
    };
    const {theta} = await fitDataAsync(trainXs, trainYs, nn.model, {
        epochs: 5000,
        batch: 50,
        optimizer: OPTIMIZERS.ADAMW({learningRate: 0.01}),
        continuationEvery: 50,
        continuationFn: ({epoch, theta, loss}) => {
            if (id !== request) throw new Error("Replaced by another selection"); // stops the fit
            statusLine.busy(`Training on ${name}: epoch ${epoch + 1}/5000, loss ${loss.toFixed(4)}`);
            show(theta);
        },
    });
    nn.setWeights(theta);
    return nn;
};

const statusLine = IO.status("", {width: "auto"});
const trained = {}; // the finished fits, one for each mesh and architecture
let request = 0;
// Shows the network of the selected mesh and architecture, training it first if needed.
const select = async () => {
    const id = ++request;
    const key = `${mesh}, ${architecture}`;
    try {
        if (!trained[key]) {
            await statusLine.busy(`Preparing ${key}, the page freezes for a while...`);
            if (id !== request) return; // something else was selected meanwhile
            const result = await train(mesh, architecture, id);
            if (id !== request) return;
            trained[key] = result;
        }
        image.setExpression(trained[key]);
        statusLine.set(`${key}: trained`);
    } catch (error) {
        if (id === request) statusLine.error(error);
    }
};

const ui = IO.UI(
    IO.select("Mesh:", Object.keys(MESHES), {value: mesh, onChange: name => { mesh = name; select(); }}),
    IO.select("Network:", Object.keys(ARCHITECTURES), {
        value: architecture,
        onChange: name => { architecture = name; select(); },
    }),
    statusLine,
    image,
);
setTimeout(select);
ui;
