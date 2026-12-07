import { NMath } from "../NMath/index.js";
import { Graph } from "../Graph/index.js";
import { PCA } from "../Pca/index.js";
import { PQueue } from "../PQueue/index.js";

const { vec, mat, smat } = NMath;

const HeatMethod = {};

// Geodesic distance on a point cloud with the heat method (Crane et al.):
//
//   1. heat:     u = exp(-t L) delta_source
//   2. direction: X = -grad u / |grad u|
//   3. Poisson:  L phi = div X, phi is the geodesic distance up to a constant
//
// The geodesic polar parameterization of 3d points, param(), reuses the same pieces. The first coordinate is the geodesic distance psi from a source point,
// the second one is the angle theta around the source:
//
//   1. rotate:    at each point the gradient of psi is expressed in the tangent frame of the local PCA of its neighbors, and rotated by 90 degrees, (x, y) -> (-y, x), this is J grad psi
//   2. scale:     grad theta = J grad psi / psi, the rotated gradient is divided by psi
//   3. integrate: the 1-form of grad theta on the edges is integrated along a shortest path tree that starts next to the source
//   4. cut:       the edges where the tree integral disagrees with the form by a large amount, the seam, are removed from the graph, and the 1-form is fitted again
//                 by least squares on the cut graph, L_cut theta = div_cut (J grad psi / psi), which spreads the errors of the tree instead of accumulating them along its paths
//
// A Poisson solve without the cut, L theta = div (J grad psi / psi), does not work: both J grad psi and grad theta are divergence free, so the right hand side is ~0 and theta comes out constant.
// theta is not a function, it winds by 2 pi around the source, so the seam is needed, the tree finds it and theta jumps there.
//
// L is the Laplacian of the kNN graph of the points, with Gaussian weights exp(-|x_i - x_j|^2 / sigma).
// points: n arrays of length D, or n NMath vectors.
// options.method: how the heat u is computed.
//   "implicit": one implicit Euler step, (I + t L) u = delta_source, this is the default.
//   "eigen": u is approximated with the first k eigenvectors of L, and the Poisson equation is inverted on the same eigenvectors.
//   The graph weights are ~1, so for "implicit" t is measured in graph hops (t ~ h^2, h a few hops), for "eigen" t multiplies the eigenvalues of L.
// options.k: number of nearest neighbors of the graph, defaults to 4.
// options.sigma: bandwidth of the Gaussian weights, defaults to 0.05.
// options.time: default time of distance() and param(), defaults to 4 for "implicit" and 100 for "eigen".
// options.eigen: { count, maxIterations, tolerance } of the eigen decomposition, defaults to 64, 5000 and 1e-6. Only used by "eigen".
// options.solver: { maxIterations, poissonIterations, tolerance } of the linear solves of the heat step and of the Poisson equation, defaults to 500, 2000 and 1e-8. Only used by "implicit".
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

  // per vertex vectors -> 1-form on the edges, the average of the vectors of the endpoints projected on the edge direction
  const edgeForm = vectors =>
    edges.map(({ i, j }) => {
      const direction = pts[j].sub(pts[i]);
      if (direction.length() === 0) return 0;
      return vectors[i].add(vectors[j]).scale(0.5).dot(direction.normalize());
    });

  // the potential phi of a 1-form on the edges, L phi = div form, with phi[source] = 0
  const solvePotential = (form, source) => {
    const values = poisson(gradient.dot(vec.fromArray(form)));
    const offset = values[source];
    return values.map(value => value - offset);
  };

  // Integrates a 1-form on the edges along a shortest path tree (Euclidean edge lengths) rooted at `root`, with value 0 at the root and skipping the vertices in `skip`.
  // The form is only closed away from the source, so the integral jumps where the paths of the tree reach a vertex from different sides of the source: the seam.
  const integrateForm = (form, root, skip) => {
    const incident = pts.map(() => []);
    edges.forEach(({ i, j }, e) => {
      const length = pts[j].sub(pts[i]).length();
      incident[i].push({ to: j, e, sign: 1, length });
      incident[j].push({ to: i, e, sign: -1, length });
    });
    const values = new Array(n).fill(0);
    const best = new Array(n).fill(Infinity);
    best[root] = 0;
    const queue = new PQueue((a, b) => a.distance - b.distance);
    queue.push({ vertex: root, distance: 0 });
    while (queue.size() > 0) {
      const { vertex, distance } = queue.pop();
      if (distance > best[vertex]) continue;
      for (const { to, e, sign, length } of incident[vertex]) {
        if (skip.has(to) || distance + length >= best[to]) continue;
        best[to] = distance + length;
        values[to] = values[vertex] + sign * form[e];
        queue.push({ vertex: to, distance: best[to] });
      }
    }
    return values;
  };

  // The potential of a 1-form on the graph without the edges in `cut`, a weighted least squares min sum_e w_e (d phi_e - form_e)^2 over the edges that are not cut, up to a constant.
  // The gradient matrix has the weights sqrt(w_e) in its rows, so the form is multiplied by sqrt(w_e).
  const solveOnCut = (form, cut) => {
    const cutWeight = (a, b) => (cut.has(Math.min(a.id, b.id) * n + Math.max(a.id, b.id)) ? 0 : weight(a, b));
    const rhs = edges.map(({ i, j }, e) => (cut.has(i * n + j) ? 0 : form[e] * Math.sqrt(weight(graph.vertices[i], graph.vertices[j]))));
    return graph.laplacian(cutWeight).solve(
      graph.gradient(cutWeight).dot(vec.fromArray(rhs)),
      { maxIterations: poissonIterations, tolerance: solverTolerance }
    ).toArray();
  };

  const checkSource = source => {
    if (!Number.isInteger(source) || source < 0 || source >= n) {
      throw new Error(`source must be an integer in [0, ${n})`);
    }
  };

  const cross = (a, b) => {
    const [ax, ay, az] = a.toArray();
    const [bx, by, bz] = b.toArray();
    return vec(ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx);
  };

  // Tangent frames of 3d points: e1, e2 are the two main axes of the local PCA of a point and its neighbors, the normal is e1 x e2.
  // The sign of e2 is flipped, spreading from point 0 through the neighbors, until all the normals agree, so that the rotation by 90 degrees in
  // the frame, (x, y) -> (-y, x), is the same rotation n x v everywhere. The surface must be orientable.
  let framesCache = null;
  const computeFrames = () => {
    if (dim !== 3) throw new Error("the frames need points in 3d");
    const frames = pts.map((point, i) => {
      const cloud = [point, ...neighbors[i].map(j => pts[j])].map(x => x.toArray());
      const [e1, e2] = cloud.length > 2 ? PCA.new(cloud, 2).components : [vec(1, 0, 0), vec(0, 1, 0)];
      return { e1, e2, normal: cross(e1, e2) };
    });
    const visited = new Array(n).fill(false);
    for (let root = 0; root < n; root++) {
      if (visited[root]) continue;
      visited[root] = true;
      const queue = [root];
      for (let head = 0; head < queue.length; head++) {
        const i = queue[head];
        for (const j of neighbors[i]) {
          if (visited[j]) continue;
          visited[j] = true;
          if (frames[j].normal.dot(frames[i].normal) < 0) {
            frames[j].e2 = frames[j].e2.scale(-1);
            frames[j].normal = frames[j].normal.scale(-1);
          }
          queue.push(j);
        }
      }
    }
    return frames;
  };

  const ans = {};

  // the points as NMath vectors, the graph and its Laplacian L = D - W
  ans.points = pts;
  ans.graph = graph;
  ans.laplacian = laplacian;
  // neighbors[i]: indices of the neighbors of point i, edges: the undirected edges {i, j} with i < j
  ans.neighbors = neighbors;
  ans.edges = edges;

  // the oriented tangent frames {e1, e2, normal} of every point, only for points in 3d
  ans.frames = () => {
    framesCache ??= computeFrames();
    return framesCache;
  };

  // geodesic distance from point `source` to every point, with distance[source] = 0
  ans.distance = (source, { time = defaultTime } = {}) => {
    checkSource(source);
    // for the implicit euler step u decays exponentially away from the source, log u keeps the local fits scale invariant
    const field = method === "implicit" ? heat(source, time).map(x => Math.log(Math.max(x, 1e-300))) : heat(source, time);
    const directions = pts.map((_, i) => localGradient(i, field).scale(-1));
    return solvePotential(edgeForm(directions), source);
  };

  // Geodesic polar coordinates around the point `source`, only for points in 3d: { distance, angle }, two arrays with one value per point.
  // options.time: heat time of the distance, like distance().
  // options.minDistance: the rotated gradient is divided by max(distance, minDistance * max distance), to tame the singularity at the source, defaults to 0.05.
  // options.seamFraction: an edge is on the seam when the form differs from the tree integral by more than this fraction of the largest difference, defaults to 0.5.
  // The discrete form winds by less than 2 pi around the source when the source has few neighbors, so the angle is scaled to make the jump of the seam 2 pi.
  // The angle is 0 at the nearest neighbor of the source, which also gives the value of the source, it grows around the normals of ans.frames() and jumps by ~2 pi along a seam.
  // The angle is only defined up to the sign of the frames, which is arbitrary.
  ans.param = (source, { time = defaultTime, minDistance = 0.05, seamFraction = 0.5 } = {}) => {
    checkSource(source);
    const frames = ans.frames();
    const distance = ans.distance(source, { time });
    const floor = Math.max(minDistance * Math.max(...distance), 1e-12);
    // grad theta = J grad psi / psi, the gradient of psi in the frame of each point rotated by 90 degrees, zero at the source where the gradient is not defined
    const polar = pts.map((_, i) => {
      if (i === source) return vec.zero(dim);
      const { e1, e2 } = frames[i];
      const direction = localGradient(i, distance);
      return e1.scale(-direction.dot(e2)).add(e2.scale(direction.dot(e1))).scale(1 / Math.max(distance[i], floor));
    });
    const root = neighbors[source].reduce((a, b) => (pts[a].sub(pts[source]).length() <= pts[b].sub(pts[source]).length() ? a : b));
    const form = edgeForm(polar);
    const tree = integrateForm(form, root, new Set([source]));
    // the seam: edges that the tree integral does not explain, the edges of the source are singular and are cut as well
    const residual = edges.map(({ i, j }, e) => Math.abs(form[e] - (tree[j] - tree[i])));
    const usable = edges.map(({ i, j }) => i !== source && j !== source);
    const largest = residual.reduce((max, r, e) => (usable[e] ? Math.max(max, r) : max), 0);
    const cut = new Set();
    const jumps = [];
    edges.forEach(({ i, j }, e) => {
      if (!usable[e]) cut.add(i * n + j);
      else if (residual[e] > seamFraction * largest) {
        cut.add(i * n + j);
        jumps.push(residual[e]);
      }
    });
    const values = solveOnCut(form, cut);
    const jump = jumps.sort((a, b) => a - b)[Math.floor(jumps.length / 2)] ?? 0;
    const scale = jump > 0 ? (2 * Math.PI) / jump : 1;
    const angle = values.map(value => scale * (value - values[root]));
    angle[source] = 0;
    return { distance, angle };
  };

  return ans;
};

export { HeatMethod };
