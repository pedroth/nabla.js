import { NMath } from "../NMath/index.js";
import { Graph } from "../Graph/index.js";

const { vec, mat, smat } = NMath;

const HeatMethod = {};

// Geodesic distance on a point cloud with the heat method (Crane et al.):
//
//   1. heat:     u = exp(-t L) delta_source
//   2. direction: X = -grad u / |grad u|
//   3. Poisson:  L phi = div X, phi is the geodesic distance up to a constant
//
// L is the Laplacian of the kNN graph of the points, with Gaussian weights exp(-|x_i - x_j|^2 / sigma).
// points: n arrays of length D, or n NMath vectors.
// options.method: how the heat u is computed.
//   "implicit": one implicit Euler step, (I + t L) u = delta_source, solved with conjugate gradients, this is the default.
//   "eigen": u is approximated with the first k eigenvectors of L, and the Poisson equation is inverted on the same eigenvectors.
//   The graph weights are ~1, so for "implicit" t is measured in graph hops (t ~ h^2, h a few hops), for "eigen" t multiplies the eigenvalues of L.
// options.k: number of nearest neighbors of the graph, defaults to 4.
// options.sigma: bandwidth of the Gaussian weights, defaults to 0.05.
// options.time: default time of heat() and distance(), defaults to 4 for "implicit" and 100 for "eigen".
// options.eigen: { count, maxIterations, tolerance } of the eigen decomposition, defaults to 64, 5000 and 1e-6. Only used by "eigen".
// options.solver: { maxIterations, poissonIterations, tolerance } of the conjugate gradients of the heat step and of the Poisson equation, defaults to 500, 2000 and 1e-8. Only used by "implicit".
HeatMethod.new = function (points, options = {}) {
  const { method = "implicit", k = 4, sigma = 0.05 } = options;
  const { count = 64, maxIterations: eigenIterations = 5000, tolerance: eigenTolerance = 1e-6 } = options.eigen ?? {};
  const { maxIterations: solverIterations = 500, poissonIterations = 2000, tolerance: solverTolerance = 1e-8 } = options.solver ?? {};
  const { time: defaultTime = method === "eigen" ? 100 : 4 } = options;
  if (!Array.isArray(points) || points.length === 0) {
    throw new Error("points must be a non-empty array");
  }
  if (method !== "implicit" && method !== "eigen") {
    throw new Error('method must be "implicit" or "eigen"');
  }
  if (!Number.isInteger(k) || k <= 0) {
    throw new Error("k must be a positive integer");
  }
  if (!Number.isFinite(sigma) || sigma <= 0) {
    throw new Error("sigma must be a positive number");
  }
  if (!Number.isInteger(count) || count <= 0) {
    throw new Error("eigen.count must be a positive integer");
  }
  const n = points.length;
  const pts = points.map(point => (point.components ? point : vec(...point)));
  const dim = pts[0].dim;
  if (pts.some(point => point.dim !== dim)) {
    throw new Error("points must have the same dimension");
  }

  const graph = Graph.knn(pts, Math.min(k, n - 1), (x, y) => x.sub(y).length());
  const weight = (i, j) => Math.exp(-i.vertex.sub(j.vertex).squareLength() / sigma);
  const laplacian = graph.laplacian(weight);
  const gradient = graph.gradient(weight);
  const ids = Object.keys(graph.vertices);
  const index = {};
  ids.forEach((id, i) => { index[id] = i; });
  const neighbors = ids.map(id => graph.getNeighbors(id).map(neighbor => index[neighbor]));
  const edges = [];
  neighbors.forEach((row, i) => row.forEach(j => { if (i < j) edges.push({ i, j }); }));

  let heat;
  let poisson;
  if (method === "eigen") {
    const { eigenvalues, eigenvectors } = laplacian.eigen({
      maxFirst: false,
      k: Math.min(count, n),
      maxIterations: eigenIterations,
      tolerance: eigenTolerance,
    });
    const eigenArrays = eigenvectors.map(eigenvector => eigenvector.toArray());
    // u = U exp(-D t) U^T delta_source, U^T delta_source is the row `source` of U
    heat = (source, time) => {
      const values = new Array(n).fill(0);
      eigenArrays.forEach((u, i) => {
        const coefficient = Math.exp(-eigenvalues[i] * time) * u[source];
        for (let j = 0; j < n; j++) values[j] += coefficient * u[j];
      });
      return values;
    };
    // pseudo inverse of L on the span of the eigenvectors, the constant eigenvector is skipped
    poisson = rhs => {
      const values = new Array(n).fill(0);
      eigenvectors.forEach((eigenvector, i) => {
        if (Math.abs(eigenvalues[i]) < 1e-8) return;
        const coefficient = eigenvector.dot(rhs) / eigenvalues[i];
        for (let j = 0; j < n; j++) values[j] += coefficient * eigenArrays[i][j];
      });
      return values;
    };
  } else {
    const identity = (() => {
      const builder = smat.builder(n, n);
      for (let i = 0; i < n; i++) builder.set(i, i, 1);
      return builder.build();
    })();
    // one implicit Euler step, the last solution is cached because the demos change the source and time one at a time
    let cache = null;
    heat = (source, time) => {
      if (cache === null || cache.source !== source || cache.time !== time) {
        const delta = vec.fromArray(pts.map((_, i) => (i === source ? 1 : 0)));
        const system = identity.add(laplacian.scale(time));
        const value = system.solve(delta, { maxIterations: solverIterations, tolerance: solverTolerance }).toArray();
        cache = { source, time, value };
      }
      return cache.value;
    };
    poisson = rhs => laplacian.solve(rhs, { maxIterations: poissonIterations, tolerance: solverTolerance }).toArray();
  }

  // unit direction of steepest ascent of `field` at a vertex, from a least squares fit over its neighbors
  const localGradient = (i, field) => {
    if (neighbors[i].length === 0) return vec.zero(dim);
    const systemData = [];
    const target = [];
    for (const j of neighbors[i]) {
      systemData.push(...pts[j].sub(pts[i]).toArray());
      target.push(field[j] - field[i]);
    }
    // only the direction is used, so rescale the target: the solver tolerance is absolute and the heat decays far from the source
    const scale = Math.sqrt(target.reduce((sum, x) => sum + x * x, 0));
    if (scale < 1e-300) return vec.zero(dim);
    const direction = mat(systemData, [neighbors[i].length, dim]).solve(
      vec.fromArray(target.map(x => x / scale)),
      { tolerance: 1e-10, maxIterations: 500 }
    );
    return direction.length() < 1e-12 ? vec.zero(dim) : direction.normalize();
  };

  const ans = {};

  // the points as NMath vectors, the graph and its Laplacian L = D - W
  ans.points = pts;
  ans.graph = graph;
  ans.laplacian = laplacian;
  // neighbors[i]: indices of the neighbors of point i, edges: the undirected edges {i, j} with i < j
  ans.neighbors = neighbors;
  ans.edges = edges;

  // the heat at every point after time `time` when the heat starts concentrated on point `source`
  ans.heat = (source, time = defaultTime) => heat(source, time).slice();

  // geodesic distance from point `source` to every point, with distance[source] = 0
  ans.distance = (source, { time = defaultTime } = {}) => {
    if (!Number.isInteger(source) || source < 0 || source >= n) {
      throw new Error(`source must be an integer in [0, ${n})`);
    }
    // for the implicit euler step u decays exponentially away from the source, log u keeps the local fits scale invariant
    const field = method === "implicit" ? heat(source, time).map(x => Math.log(Math.max(x, 1e-300))) : heat(source, time);
    const directions = pts.map((_, i) => localGradient(i, field).scale(-1));
    const edgeDirection = edges.map(({ i, j }) => {
      const direction = pts[j].sub(pts[i]);
      if (direction.length() === 0) return 0;
      return directions[i].add(directions[j]).scale(0.5).dot(direction.normalize());
    });
    const divergence = gradient.dot(vec.fromArray(edgeDirection));
    const values = poisson(divergence);
    const offset = values[source];
    return values.map(value => value - offset);
  };

  return ans;
};

export { HeatMethod };
