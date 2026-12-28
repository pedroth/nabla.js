import { NMath } from "../NMath/index.js";

const vec = NMath.vec;

/**
 * x limited to [min, max]. The bounds are an object, so that clamp also works as a callback: values.map(clamp).
 */
const clamp = (x, {min = 0, max = 1} = {}) => Math.min(max, Math.max(min, x));

/** Euclidean distance between two points, given as vectors or arrays. */
const distance = (a, b) => {
    const p = a.components ?? a;
    const q = b.components ?? b;
    let sum = 0;
    for (let i = 0; i < p.length; i++) sum += (p[i] - q[i]) ** 2;
    return Math.sqrt(sum);
};

/** Average of the points, a vector for vectors and an array for arrays. */
const mean = points => {
    const first = points[0].components ?? points[0];
    const sum = new Array(first.length).fill(0);
    for (const point of points) {
        const components = point.components ?? point;
        for (let i = 0; i < sum.length; i++) sum[i] += components[i];
    }
    const average = sum.map(x => x / points.length);
    return points[0].components ? vec.fromArray(average) : average;
};

/**
 * Centers the vectors and scales them to fit the box [-1, 1]^n.
 * With zUp, 3D points of a y up mesh are turned into z up ones: (x, y, z) -> (z, x, y).
 */
const normalizeVectors = (vectors, {zUp = false} = {}) => {
    const center = mean(vectors);
    const centered = vectors.map(v => v.sub(center));
    const extent = centered.reduce(
        (largest, v) => v.components.reduce((max, x) => Math.max(max, Math.abs(x)), largest),
        0
    );
    const scaled = extent === 0 ? centered : centered.map(v => v.scale(1 / extent));
    if (!zUp) return scaled;
    return scaled.map(({components: [x, y, z]}) => vec(z, x, y));
};

/**
 * Maps the values linearly to [0, 1]. Non finite values, and all the values of a (nearly) constant field, go to 0.5.
 * A field is nearly constant when its range is not above flatTolerance times its largest magnitude.
 */
const rescale = (values, {flatTolerance = 0} = {}) => {
    let min = Number.POSITIVE_INFINITY;
    let max = Number.NEGATIVE_INFINITY;
    for (const value of values) {
        if (!Number.isFinite(value)) continue;
        min = Math.min(min, value);
        max = Math.max(max, value);
    }
    const range = max - min;
    const isFlat = !(range > flatTolerance * Math.max(Math.abs(max), Math.abs(min)));
    return Array.from(values, value => (isFlat || !Number.isFinite(value) ? 0.5 : (value - min) / range));
};

/** RGB color of x in [0, 1]: black, red, yellow, white. */
const heatColor = x => {
    const r = 10 / 4;
    return [clamp(r * x), clamp(r * (x - 0.4)), clamp(5 * (x - 0.8))];
};

/** Colors of each face from the colors of its vertices. A face is a list of indices, or {vertices: indices}. */
const faceColors = (faces, vertexColors) =>
    faces.map(face => (face.vertices ?? face).map(i => vertexColors[i]));

/** Smallest axis aligned box {min, max} that holds the points, grown by padding on every side. */
const boundingBox = (points, padding = 0) => {
    const first = points[0].components ?? points[0];
    const min = Array.from(first);
    const max = Array.from(first);
    for (const point of points) {
        const components = point.components ?? point;
        for (let i = 0; i < min.length; i++) {
            min[i] = Math.min(min[i], components[i]);
            max[i] = Math.max(max[i], components[i]);
        }
    }
    return {min: min.map(x => x - padding), max: max.map(x => x + padding)};
};

/** Uniform random vector in the box {min, max}. */
const randomInBox = ({min, max}) =>
    vec.fromArray(min.map((value, i) => value + Math.random() * (max[i] - value)));

/** Central differences approximation of the gradient of f at the vector point. */
const gradient = (f, point, h = 1e-3) =>
    vec.fromArray(point.components.map((_, axis) => {
        const offset = vec.e(point.dim, axis).scale(h);
        return (f(point.add(offset)) - f(point.sub(offset))) / (2 * h);
    }));

/**
 * Line segments drawing a 2D or 3D vector field as arrows, on a grid with divisions + 1 points per axis of the box.
 * An arrow is the velocity times scale, with its length capped to maxLength.
 */
const fieldArrows = (velocityFn, {min, max, divisions = 8, scale = 0.1, maxLength = 0.14}) => {
    const starts = min.reduce(
        (points, low, axis) => points.flatMap(point =>
            Array.from({length: divisions + 1}, (_, i) => [...point, low + i * (max[axis] - low) / divisions])
        ),
        [[]]
    );
    return starts.flatMap(components => {
        const start = vec.fromArray(components);
        const value = velocityFn(start);
        const velocity = value.components ? value : vec.fromArray(Array.from(value));
        const length = velocity.length();
        if (length < 1e-8) return [];
        const delta = velocity.scale(Math.min(scale, maxLength / length));
        const end = start.add(delta);
        const [dx, dy, dz] = delta.components;
        let normal;
        if (dz === undefined) normal = vec(-dy, dx);
        else normal = Math.abs(dx) + Math.abs(dy) > 1e-8 ? vec(-dy, dx, 0) : vec(0, -dz, dy);
        const side = normal.scale(0.15 * delta.length() / normal.length());
        const base = end.sub(delta.scale(0.3));
        return [[start, end], [end, base.add(side)], [end, base.sub(side)]];
    });
};

/**
 * A grayscale image, as a density over the unit square: each pixel above the threshold becomes a point at its
 * center (y up) weighted by its intensity. The weights add to 1, total is the mass before normalizing and pixels
 * are the [column, row] of the points.
 */
const imageToCloud = (image, {threshold = 0} = {}) => {
    const values = image.components ?? image;
    const size = Math.round(Math.sqrt(values.length));
    const points = [];
    const pixels = [];
    const weights = [];
    values.forEach((value, i) => {
        if (value <= threshold) return;
        const column = i % size;
        const row = Math.floor(i / size);
        points.push(vec((column + 0.5) / size, 1 - (row + 0.5) / size));
        pixels.push([column, row]);
        weights.push(value);
    });
    const total = weights.reduce((sum, w) => sum + w, 0);
    return {points, pixels, weights: weights.map(w => w / total), total};
};

export const Utils = {
    clamp,
    distance,
    mean,
    normalizeVectors,
    rescale,
    heatColor,
    faceColors,
    boundingBox,
    randomInBox,
    gradient,
    fieldArrows,
    imageToCloud,
};
