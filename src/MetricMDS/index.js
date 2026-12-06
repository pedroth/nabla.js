const MetricMDS = {};

// Metric multidimensional scaling with gradient descent on the squared distances (s-stress):
//
//   L(Y) = 1 / n^2 * sum_ij (|y_i - y_j|^2 - D_ij)^2,   Y in R^{n x dim}
//
// distances: n x n matrix of target *squared* distances D_ij, e.g. the squared output of Graph.distanceMatrix().
//   Isomap is classical MDS (an eigendecomposition) of the geodesic distances, this minimizes the s-stress instead.
// options.dim: dimension of the embedding, defaults to 2.
// options.learningRate: default step of update() and fit(), defaults to 1. The largest stable step shrinks with the scale of D and grows with n, because L is divided by n^2.
// options.random: () => number in [0, 1), used by the random initialization, defaults to Math.random.
// options.initRadius: the initial points are uniform in [-initRadius, initRadius]^dim, defaults to a tenth of the largest target distance.
// options.init: initial points, n arrays of length dim, overrides the random initialization.
MetricMDS.new = function (distances, options = {}) {
  const { dim = 2, learningRate = 1, random = Math.random, init } = options;
  if (!Array.isArray(distances) || distances.length === 0) {
    throw new Error("distances must be a non-empty matrix");
  }
  const n = distances.length;
  const D = distances.map(row => Float64Array.from(row));
  if (D.some(row => row.length !== n)) {
    throw new Error("distances must be a square matrix");
  }
  if (D.some(row => row.some(value => !Number.isFinite(value) || value < 0))) {
    throw new Error("distances must be finite and non-negative, is the graph connected?");
  }
  if (!Number.isInteger(dim) || dim <= 0) {
    throw new Error("dim must be a positive integer");
  }
  if (!Number.isFinite(learningRate) || learningRate <= 0) {
    throw new Error("learningRate must be a positive number");
  }
  if (typeof random !== "function") {
    throw new Error("random must be a function");
  }
  const maxDistance = Math.sqrt(Math.max(...D.map(row => Math.max(...row))));
  const { initRadius = 0.1 * maxDistance } = options;

  const Y = new Float64Array(n * dim);
  const G = new Float64Array(n * dim);
  if (init !== undefined) {
    if (!Array.isArray(init) || init.length !== n || init.some(point => point.length !== dim)) {
      throw new Error(`init must be ${n} points of dimension ${dim}`);
    }
    init.forEach((point, i) => Y.set(point, i * dim));
  } else {
    for (let q = 0; q < Y.length; q++) Y[q] = (2 * random() - 1) * initRadius;
  }

  // fills G with the gradient of L, dL/dy_i = 8 / n^2 sum_j (|y_i - y_j|^2 - D_ij)(y_i - y_j), and returns L
  const gradient = () => {
    G.fill(0);
    let loss = 0;
    for (let i = 0; i < n; i++) {
      for (let j = i + 1; j < n; j++) {
        let squaredLength = 0;
        for (let d = 0; d < dim; d++) {
          const diff = Y[i * dim + d] - Y[j * dim + d];
          squaredLength += diff * diff;
        }
        const e = squaredLength - D[i][j];
        loss += 2 * e * e; // the pairs (i, j) and (j, i)
        const factor = (8 * e) / (n * n);
        for (let d = 0; d < dim; d++) {
          const diff = Y[i * dim + d] - Y[j * dim + d];
          G[i * dim + d] += factor * diff;
          G[j * dim + d] -= factor * diff;
        }
      }
    }
    return loss / (n * n);
  };

  const ans = {};

  // current value of L
  ans.loss = () => gradient();

  // one step of gradient descent, Y <- Y - stepSize * dL/dY, returns the loss before the step
  ans.update = (stepSize = learningRate) => {
    const loss = gradient();
    for (let q = 0; q < Y.length; q++) Y[q] -= stepSize * G[q];
    return loss;
  };

  // runs up to `iterations` steps, stops when the loss changes less than `tolerance`, returns the losses before each step
  ans.fit = ({ iterations = 1000, tolerance = 0, learningRate: stepSize = learningRate } = {}) => {
    const losses = [];
    for (let it = 0; it < iterations; it++) {
      losses.push(ans.update(stepSize));
      if (it > 0 && Math.abs(losses[it - 1] - losses[it]) <= tolerance) break;
    }
    return losses;
  };

  // the points of the embedding, n arrays of length dim
  ans.embedding = () => Array.from({ length: n }, (_, i) => Array.from(Y.subarray(i * dim, (i + 1) * dim)));

  return ans;
};

export { MetricMDS };
