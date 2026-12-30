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

const createNetwork = () => NeuralNet
    .builder()
    .input(3)
    //.positionalEncoding(2)
    .layer(20)
    .layer(20)
    .layer(20)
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

const image = IO.sdfViewSymGL(createNetwork(), {aabbClip: {min: [-1.2,-1.2,-1.2], max: [1.2,1.2,1.2]}});
//const image = IO.sdfViewSym(nn);
//const image = IO.sdfView(point => nn.eval(point))

const train = async (name, id) => {
    const {vertices} = await IO.loadMesh(MESHES[name]);
    if (id !== request) return;
    const normalizedVertices = normalizeVectors(vertices.map(vertex => vec(...vertex)), {zUp: true});
    const trainYs = trainXs.map(point => distanceToVertices(point, normalizedVertices));
    const nn = createNetwork();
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
            if (id !== request) throw new Error("Replaced by another mesh"); // stops the fit
            statusLine.busy(`Training on ${name}: epoch ${epoch + 1}/5000, loss ${loss.toFixed(4)}`);
            show(theta);
        },
    });
    nn.setWeights(theta);
    return nn;
};

let mesh = "Bunny";
const statusLine = IO.status("", {width: "auto"});
const trained = {}; // the finished fits
let request = 0;
const selectMesh = async name => {
    const id = ++request;
    mesh = name;
    try {
        if (!trained[name]) {
            await statusLine.busy(`Preparing ${name}, the page freezes for a while...`);
            if (id !== request) return; // another mesh was selected meanwhile
            const result = await train(name, id);
            if (id !== request) return;
            trained[name] = result;
        }
        image.setExpression(trained[name]);
        statusLine.set(`${mesh}: trained`);
    } catch (error) {
        if (id === request) statusLine.error(error);
    }
};

const ui = IO.UI(
    IO.select("Mesh:", Object.keys(MESHES), {value: mesh, onChange: selectMesh}),
    statusLine,
    image,
);
setTimeout(() => selectMesh(mesh));
ui;
