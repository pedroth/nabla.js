const {clamp} = Utils;
// A celebrity face as an NDArray of shape [32, 32, 3]: rows (top to bottom), columns, color channels (r, g, b).
const SIZE = 32;
const DISPLAY = 256; // width of the faces on the page, in pixels
const f = x => Number(x.toFixed(2));

// 3 x 3 color matrices for face.prod(M).
// prod sums over the last axis of face (the 3 channels) and the first axis of M: out[y, x, j] = sum_l face[y, x, l] * M[l, j].
// So for each pixel (y, x), its color [r, g, b] is a row vector multiplied by M, giving the new color:
//   [r', g', b'] = [r, g, b] . M
// The same as face.reshape([1024, 3]).prod(M).reshape([32, 32, 3]): no pixel looks at its neighbors.
// Row l of M is input channel l, column j is the recipe for output channel j. For example, towards(SWAP_RB, 0.4) is
//   [[0.6, 0, 0.4],
//    [0,   1, 0  ],     ->  r' = 0.6 r + 0.4 b,  g' = g,  b' = 0.4 r + 0.6 b
//    [0.4, 0, 0.6]]
const GRAY = NDArray.of([[0.299, 0.299, 0.299], [0.587, 0.587, 0.587], [0.114, 0.114, 0.114]]);
const SEPIA = NDArray.of([[0.393, 0.349, 0.272], [0.769, 0.686, 0.534], [0.189, 0.168, 0.131]]);
const SWAP_RB = NDArray.of([[0, 0, 1], [0, 1, 0], [1, 0, 0]]);
// The identity matrix when t = 0, M when t = 1.
const towards = (M, t) => NDArray.eye(3).mul(1 - t).add(M.mul(t));

// Each operation takes the face and the amount t in [0, 1], and gives the result and the expression that computed it.
const operations = {
    "Crop (slice)": (face, t) => {
        const size = Math.round(SIZE - t * 24);
        const a = Math.floor((SIZE - size) / 2), b = a + size - 1;
        const expression = `face.get("${a}:${b}, ${a}:${b}, :")`;
        return {expression, result: face.get(`${a}:${b}, ${a}:${b}, :`)};
    },
    "One channel (slice + broadcast)": (face, t) => {
        const channel = Math.min(2, Math.floor(t * 3));
        const expression = `face.get(":, :, ${channel}").reshape([${SIZE}, ${SIZE}, 1]).mul(NDArray.ones([3]))`;
        return {expression, result: face.get(`:, :, ${channel}`).reshape([SIZE, SIZE, 1]).mul(NDArray.ones([3]))};
    },
    "Tint (broadcast mul)": (face, t) => {
        const tint = [1, f(1 - t), f(1 - t)];
        return {expression: `face.mul(NDArray.of([${tint.join(", ")}]))`, result: face.mul(NDArray.of(tint))};
    },
    "Brightness (broadcast add)": (face, t) => ({
        expression: `face.add(${f(t - 0.5)})`,
        result: face.add(t - 0.5),
    }),
    "Grayscale (prod with a 3x3 matrix)": (face, t) => ({
        expression: `face.prod(NDArray.eye(3).mul(${f(1 - t)}).add(GRAY.mul(${f(t)})))`,
        result: face.prod(towards(GRAY, t)),
    }),
    "Sepia (prod with a 3x3 matrix)": (face, t) => ({
        expression: `face.prod(NDArray.eye(3).mul(${f(1 - t)}).add(SEPIA.mul(${f(t)})))`,
        result: face.prod(towards(SEPIA, t)),
    }),
    "Swap red and blue (prod)": (face, t) => ({
        expression: `face.prod(NDArray.eye(3).mul(${f(1 - t)}).add(SWAP_RB.mul(${f(t)})))`,
        result: face.prod(towards(SWAP_RB, t)),
    }),
    "Mirror (mapWithIndex)": (face, t) => ({
        // blends each pixel with the one at the mirrored column: t = 1 flips the face, t = 0.5 makes it symmetric
        expression: `face.mapWithIndex((v, [y, x, c]) => ${f(1 - t)} * v + ${f(t)} * face.get([y, ${SIZE - 1} - x, c]))`,
        result: face.mapWithIndex((v, [y, x, c]) => (1 - t) * v + t * face.get([y, SIZE - 1 - x, c])),
    }),
    "Vignette (mapWithIndex)": (face, t) => {
        const c = (SIZE - 1) / 2;
        return {
            expression: `face.mapWithIndex((v, [y, x]) => v * (1 - ${f(t)} * ((y - ${c}) ** 2 + (x - ${c}) ** 2) / ${2 * c * c}))`,
            result: face.mapWithIndex((v, [y, x]) => v * (1 - t * ((y - c) ** 2 + (x - c) ** 2) / (2 * c * c))),
        };
    },
    "Gradient blend (range + reshape + broadcast)": (face, t) => {
        // a ramp along the columns, shape [1, 32, 1], times a color, shape [3]: broadcast to [1, 32, 3]
        const ramp = NDArray.range(0, SIZE).div(SIZE - 1).reshape([1, SIZE, 1]);
        const gradient = ramp.mul(NDArray.of([0.2, 0.5, 1]));
        return {
            expression: `face.mul(${f(1 - t)}).add(NDArray.range(0, ${SIZE}).div(${SIZE - 1}).reshape([1, ${SIZE}, 1]).mul(NDArray.of([0.2, 0.5, 1])).mul(${f(t)}))`,
            result: face.mul(1 - t).add(gradient.mul(t)),
        };
    },
};

let faces; // set when the faces are loaded
let example = 32;
let operation = "Crop (slice)";
let amount = 0.5;
const statusLine = IO.status("Loading celebrity faces...", {width: 2 * DISPLAY + 16});

const label = text => {
    const element = document.createElement("div");
    element.style.fontFamily = "monospace";
    element.textContent = text;
    return element;
};
const expressionLine = label("");
expressionLine.style.maxWidth = `${2 * DISPLAY + 16}px`;
expressionLine.style.overflowWrap = "anywhere";
// The faces are painted again at each change: a crop changes their size.
const panel = title => {
    const box = document.createElement("div");
    const holder = document.createElement("div");
    box.append(label(title), holder);
    return {box, paint: array => {
        const [height, width] = array.shape();
        const visual = IO.paintCelebrityFace(new Float32Array(array.map(clamp).array), DISPLAY / width).toVisual().value()[0];
        holder.replaceChildren(visual.DOM);
        if (height !== width) throw new Error("the faces are painted square");
    }};
};
const original = panel("face");
const result = panel("result");

const render = () => {
    if (!faces) return;
    try {
        const face = NDArray.of(Array.from(faces[example - 1]), [SIZE, SIZE, 3]);
        const {expression, result: array} = operations[operation](face, amount);
        original.paint(face);
        result.paint(array);
        expressionLine.textContent = `${expression}\n// shape [${array.shape().join(", ")}]`;
        expressionLine.style.whiteSpace = "pre-wrap";
        statusLine.set("");
    } catch (error) {
        statusLine.error(error);
    }
};

IO.loadCelebrityFaces().then(loaded => {
    faces = loaded;
    render();
}).catch(error => statusLine.error(error));
statusLine.busy("Loading celebrity faces...");

const ui = IO.UI(
    IO.row(original.box, result.box),
    expressionLine,
    IO.select("Operation:", Object.keys(operations), {
        value: operation,
        onChange: value => { operation = value; render(); },
    }),
    IO.slider("Amount:", {
        min: 0,
        max: 1,
        step: 0.01,
        value: amount,
        onChange: value => { amount = value; render(); },
    }),
    IO.slider("Example:", {
        min: 1,
        max: 1000,
        step: 1,
        value: example,
        onChange: value => { example = value; render(); },
    }),
    statusLine,
);
ui;
