// Fibonacci numbers with a matrix: [f_n, f_{n-1}] = F . [f_{n-1}, f_{n-2}], with F = [[1, 1], [1, 0]].
// Applying F n - 1 times to [f_1, f_0] = [1, 0] gives [f_n, f_{n-1}] = F^(n-1) . [1, 0].
// The powers hold the sequence too: F^k = [[f_{k+1}, f_k], [f_k, f_{k-1}]].
// Numbers are exact up to 2^53, and f_78 is the last Fibonacci number below that.
// The cells of a page run together: cell k runs the code of cells 1 ... k, so each demo lives in its own function.
const fibonacciDemo = () => {
    const F = NDArray.of([[1, 1], [1, 0]]);
    const MAX_N = 78;
    let n = 10;

    const fibonacci = n => {
        let power = NDArray.eye(2); // F^0
        for (let k = 1; k < n; k++) power = F.prod(power); // F^k = F . F^(k-1)
        const [fn, fnMinus1] = power.prod(NDArray.of([1, 0])).toArray();
        return {power, fn, fnMinus1};
    };

    const formula = IO.markdown();
    const matrix = rows => `\\begin{pmatrix} ${rows.map(row => row.join(" & ")).join(" \\\\ ")} \\end{pmatrix}`;

    const render = () => {
        const {power, fn, fnMinus1} = fibonacci(n);
        const latex = [
            `F = ${matrix(F.toArray())}`,
            `F^{${n - 1}} = ${matrix(power.toArray())}`,
            `${matrix([[`f_{${n}}`], [`f_{${n - 1}}`]])} = F^{${n - 1}} ${matrix([[1], [0]])} = ${matrix([[fn], [fnMinus1]])}`,
            `f_{${n}} = ${fn}`,
        ];
        formula.set(latex.map(line => `$$${line}$$`).join("\n\n"));
    };
    render();

    return IO.UI(
        formula,
        IO.slider("n:", {min: 1, max: MAX_N, step: 1, value: n, onChange: value => { n = value; render(); }}),
    );
};
fibonacciDemo();

// %%
// Rotate the points of a mesh with exp(R t), where R = u v^T - v u^T for two orthonormal vectors u and v.
// R is antisymmetric (R^T = -R), so exp(R t) is a rotation by the angle t in the plane of u and v:
// R v = u and R u = -v, so exp(R t) v = cos(t) v + sin(t) u, and R w = 0 for w orthogonal to both (the rotation axis).
// exp(R t) is computed with its series Id + R t + (R t)^2 / 2! + ... + (R t)^K / K!, cut after K terms.
// With few terms it is not a rotation: the mesh stretches or shrinks, more so for a large t. The error of the series is about
// t^(K+1) / (K+1)!, below 1% for K a bit above e t: K = 4 is enough for t = 1, K = 10 for t = pi and K = 20 for t = 2 pi.
const rotationDemo = async () => {
    const MAX_TERMS = 30;
    let t = 1;
    let terms = 20; // a rotation for every t of the slider, down to see the series break

    const norm = x => Math.sqrt(x.prod(x));
    const outer = (a, b) => a.reshape([3, 1]).prod(b.reshape([1, 3])); // a b^T, shape [3, 3]

    // Two random unit vectors: v loses its part along u, then both are normalized.
    const randomOrthonormal = () => {
        const a = NDArray.random([3], -1, 1);
        const u = a.div(norm(a));
        const b = NDArray.random([3], -1, 1);
        const w = b.sub(u.mul(u.prod(b))); // v - (u . v) u is orthogonal to u
        return {u, v: w.div(norm(w))};
    };

    // Id + A + A^2 / 2! + ... + A^K / K!, each term is the previous one times A / k.
    const expSeries = (A, K) => {
        let term = NDArray.eye(3);
        let sum = NDArray.eye(3);
        for (let k = 1; k <= K; k++) {
            term = term.prod(A).div(k);
            sum = sum.add(term);
        }
        return sum;
    };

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
    const statusLine = IO.status("Loading Spot...", {width: "auto"});
    const formula = IO.markdown();

    const toPoints = columns => {
        const [xs, ys, zs] = columns.toArray();
        return xs.map((x, i) => [x, ys[i], zs[i]]);
    };
    const load = async name => {
        const {vertices} = await IO.loadMesh(MESHES[name]);
        // The points are the columns of P, shape [3, N], so exp(R t).prod(P) is p' = exp(R t) p for every point p.
        // (As rows, shape [N, 3], P.prod(M) would be the row vector p times M, that is M^T p, the rotation by -t.)
        // The mesh is y up and the camera z up: a point [x, y, z] becomes [z, x, y].
        const N = vertices.length;
        const raw = NDArray.of([vertices.map(p => p[2]), vertices.map(p => p[0]), vertices.map(p => p[1])]);
        const center = raw.prod(NDArray.ones([N])).div(N); // mean of the columns, shape [3]
        const P = raw.sub(center.reshape([3, 1])); // broadcast over the columns
        const squaredNorms = NDArray.ones([3]).prod(P.mul(P)); // sum over each column, shape [N]
        const radius = Math.sqrt(Math.max(...squaredNorms.toArray()));
        // colored by height before the rotation, to follow the points
        const heights = P.get("2, :").toArray();
        const colors = heights.map(z => {
            const s = (z / radius + 1) / 2;
            return [0.2 + 0.8 * s, 0.4 + 0.3 * s, 1 - 0.7 * s];
        });
        return {name, N, P, radius, colors};
    };
    let mesh = "Spot";
    let shape = await load(mesh); // the mesh in the plot

    const plot = IO.plotPointCloud(toPoints(shape.P), {color: shape.colors, radius: 0.012});
    // 8 dark corners of a fixed cube keep the zoom fixed while the mesh is inside it; the plot zooms out to fit a mesh
    // stretched past it, so the stretch is also given as a number
    const cornersOf = ({radius}) => {
        const box = 0.75 * radius; // most meshes are longer than wide: a cube of side 2 radius leaves them small
        return [-1, 1].flatMap(x => [-1, 1].flatMap(y => [-1, 1].map(z => [x * box, y * box, z * box])));
    };
    const cube = plot.add(cornersOf(shape), {color: [0, 0, 0], radius: 0.001});
    const axes = plot.addLines([], {color: [1, 1, 1], radius: 0.006});

    let u, v, R;
    const pickPlane = () => {
        ({u, v} = randomOrthonormal());
        R = outer(u, v).sub(outer(v, u));
        drawAxes();
    };
    const drawAxes = () => {
        const length = 1.2 * shape.radius;
        axes.update([
            [[0, 0, 0], u.mul(length).toArray()],
            [[0, 0, 0], v.mul(length).toArray()],
        ]);
    };

    const matrix = rows => `\\begin{pmatrix} ${rows.map(row => row.map(x => x.toFixed(3)).join(" & ")).join(" \\\\ ")} \\end{pmatrix}`;
    const column = vector => matrix(vector.toArray().map(x => [x]));
    const scientific = x => {
        const [mantissa, exponent] = x.toExponential(2).split("e");
        return x === 0 ? "0" : `${mantissa} \\times 10^{${Number(exponent)}}`;
    };
    const render = () => {
        const M = expSeries(R.mul(t), terms);
        plot.update(toPoints(M.prod(shape.P)), {color: shape.colors});
        plot.render();
        // M^T is the series of R^T t = -R t, so M^T M = Id exactly for a rotation
        const E = expSeries(R.mul(-t), terms).prod(M).sub(NDArray.eye(3));
        const error = Math.sqrt(E.mul(E).fold(0, (a, b) => a + b));
        formula.set([
            `$$u = ${column(u)}, \\qquad v = ${column(v)}, \\qquad R = u v^T - v u^T = ${matrix(R.toArray())}$$`,
            `$$M = \\sum_{k=0}^{${terms}} \\frac{(R t)^k}{k!} = ${matrix(M.toArray())}, \\qquad t = ${t.toFixed(2)}$$`,
            `$$\\|M^T M - I\\| = ${scientific(error)}, \\qquad \\|M u\\| = ${norm(M.prod(u)).toFixed(3)}$$`,
            `A rotation has $\\|M^T M - I\\| = 0$ and $\\|M u\\| = 1$: a short series scales the plane of $u$ and $v$.`,
        ].join("\n\n"));
    };

    pickPlane();
    render();
    const report = () => statusLine.set(`${shape.name}: ${shape.N} points. The white lines are u and v, drag to orbit the camera.`);
    report();

    let request = 0;
    const selectMesh = async name => {
        const id = ++request;
        mesh = name;
        try {
            await statusLine.busy(`Loading ${name}...`);
            const next = await load(name);
            if (id !== request) return; // another mesh was selected meanwhile
            shape = next;
            cube.update(cornersOf(shape), {color: [0, 0, 0]});
            drawAxes();
            render();
            report();
        } catch (error) {
            if (id === request) statusLine.error(error);
        }
    };

    return IO.UI(
        IO.select("Mesh:", Object.keys(MESHES), {value: mesh, onChange: selectMesh}),
        plot,
        formula,
        IO.slider("t:", {
            min: 0,
            max: Number((2 * Math.PI).toFixed(2)),
            step: 0.01,
            value: t,
            onChange: value => { t = value; render(); },
        }),
        IO.slider("Terms K:", {
            min: 0,
            max: MAX_TERMS,
            step: 1,
            value: terms,
            onChange: value => { terms = value; render(); },
        }),
        IO.button("New u, v", () => { pickPlane(); render(); }),
        statusLine,
    );
};
await rotationDemo();

// %%
// The L-shaped membrane: the square [-1, 1]^2 without its top right quadrant, as a grid with spacing h.
// The height x is 0 on the border, and at each inner grid point the Laplacian with the 1 / h^2 mass matrix is
//   (L x)_i = (4 x_i - x_left - x_right - x_down - x_up) / h^2,
// one row of a symmetric positive definite matrix L, built here as a dense NDArray.
// Poisson problem: L x = y for a density y. It is the minimum of E(x) = 0.5 x . L x - y . x, found by gradient descent:
//   x <- x - eta (L x - y), since the gradient of E is L x - y.
// Eigenmode: the same step with y = 0, then x / |x|, a power iteration of Id - eta L. It ends at the eigenvector of the
// smallest eigenvalue of L, the first vibration mode of the membrane, the shape of a well-known L-shaped logo.
const membraneDemo = () => {
    const M = 8; // grid points 0 ... 2M along each axis
    const h = 1 / M;
    // eta below 2 / (largest eigenvalue of L, almost 8 / h^2) is stable; h^2 / 8 also keeps the eigenvalues of Id - eta L
    // positive, which the power iteration needs: a mode near -1 would compete with the first one
    const ETA = h * h / 8;
    const STEPS_PER_FRAME = 20;
    const MAX_STEPS = 3000;
    const TOLERANCE = 1e-4;
    const POISSON_MODES = ["Constant density", "Two point sources", "Source near the inner corner"];
    const EIGEN_MODE = "Eigenmode (L-shaped membrane)";

    // ---- Grid ----
    // (i, j) is the point (-1 + i h, -1 + j h); the quadrant i > M, j > M is removed.
    const inShape = (i, j) => i >= 0 && j >= 0 && i <= 2 * M && j <= 2 * M && !(i > M && j > M);
    const isInner = (i, j) => i > 0 && j > 0 && i < 2 * M && j < 2 * M && !(i >= M && j >= M);
    const meshPoints = []; // [i, j] of every grid point of the shape, border included
    const meshIndex = new Map();
    const unknown = new Map(); // unknown index of each inner point
    for (let j = 0; j <= 2 * M; j++) {
        for (let i = 0; i <= 2 * M; i++) {
            if (!inShape(i, j)) continue;
            meshIndex.set(`${i},${j}`, meshPoints.length);
            meshPoints.push([i, j]);
            if (isInner(i, j)) unknown.set(`${i},${j}`, unknown.size);
        }
    }
    const N = unknown.size;
    // two triangles for each grid square of the shape
    const faces = [];
    for (let j = 0; j < 2 * M; j++) {
        for (let i = 0; i < 2 * M; i++) {
            if (i >= M && j >= M) continue;
            const [a, b, c, d] = [[i, j], [i + 1, j], [i + 1, j + 1], [i, j + 1]].map(([p, q]) => meshIndex.get(`${p},${q}`));
            faces.push([a, b, c], [a, c, d]);
        }
    }

    // ---- Laplacian ----
    const L = NDArray.zeros([N, N]);
    for (const [key, k] of unknown) {
        const [i, j] = key.split(",").map(Number);
        L.set([k, k], 4 / (h * h));
        for (const [p, q] of [[i - 1, j], [i + 1, j], [i, j - 1], [i, j + 1]]) {
            const neighbor = unknown.get(`${p},${q}`);
            if (neighbor !== undefined) L.set([k, neighbor], -1 / (h * h)); // a border neighbor is 0 and drops out
        }
    }

    // ---- Densities ----
    // a point source is a unit mass at one grid point: density 1 / h^2 there
    const pointSources = sources => {
        const y = NDArray.zeros([N]);
        for (const [i, j] of sources) y.set([unknown.get(`${i},${j}`)], 1 / (h * h));
        return y;
    };
    const densities = {
        "Constant density": () => NDArray.ones([N]),
        "Two point sources": () => pointSources([[M / 2, 3 * M / 2], [3 * M / 2, M / 2]]),
        "Source near the inner corner": () => pointSources([[M - 1, M - 1]]),
    };

    // ---- Drawing ----
    // the floor is the xy plane and z is the height
    const HEIGHT = 0.8; // the highest point is drawn at this height
    const heightColor = s => [0.15 + 0.85 * s, 0.35 + 0.35 * Math.sin(Math.PI * s), 0.9 - 0.8 * s];

    const surface = x => {
        const values = x.toArray();
        const peak = Math.max(...values.map(Math.abs)) || 1;
        // grid heights, 0 on the border, scaled so that the peak is at HEIGHT
        const z = meshPoints.map(([i, j]) => {
            const k = unknown.get(`${i},${j}`);
            return k === undefined ? 0 : values[k] / peak;
        });
        const points = meshPoints.map(([i, j], k) => [-1 + i * h, -1 + j * h, HEIGHT * z[k]]);
        const color = faces.map(face => face.map(i => heightColor(Math.max(0, z[i]))));
        return {points, color};
    };

    // ---- Solver ----
    let mode = EIGEN_MODE;
    let x, y, step, loop;
    const statusLine = IO.status("", {width: "auto"});
    const formula = IO.markdown();
    const initial = surface(NDArray.zeros([N]));
    const raster = IO.raster(initial.points, faces, {color: initial.color, width: 500, height: 400});

    const draw = () => {
        const {points, color} = surface(x);
        raster.update(points, faces, {color});
        raster.render();
    };

    // one gradient step, and the residual that tells how far x is from the solution
    const solverStep = () => {
        const Lx = L.prod(x);
        if (mode === EIGEN_MODE) {
            x = x.sub(Lx.mul(ETA));
            x = x.div(Math.sqrt(x.prod(x)));
            const Lx1 = L.prod(x);
            const lambda = x.prod(Lx1); // Rayleigh quotient x . L x, with |x| = 1
            const r = Lx1.sub(x.mul(lambda));
            return {residual: Math.sqrt(r.prod(r)) / lambda, lambda};
        }
        const gradient = Lx.sub(y);
        x = x.sub(gradient.mul(ETA));
        return {residual: Math.sqrt(gradient.prod(gradient) / y.prod(y))};
    };

    const scientific = x => {
        const [mantissa, exponent] = x.toExponential(2).split("e");
        return `${mantissa} \\times 10^{${Number(exponent)}}`;
    };
    const describe = ({residual, lambda}) => {
        const eta = `\\eta = \\frac{h^2}{8} = ${ETA.toFixed(5)}`;
        formula.set([
            mode === EIGEN_MODE
                ? `$$x \\leftarrow \\frac{x - \\eta L x}{\\|x - \\eta L x\\|}, \\qquad ${eta}$$`
                : `$$x \\leftarrow x - \\eta \\, (L x - y), \\qquad ${eta}$$`,
            `$$h = \\frac{1}{${M}}, \\qquad L \\in \\mathbb{R}^{${N} \\times ${N}}$$`,
            mode === EIGEN_MODE
                ? `$$\\frac{\\|L x - \\lambda x\\|}{\\lambda} = ${scientific(residual)}, \\qquad \\lambda = x^T L x = ${lambda.toFixed(4)}$$`
                : `$$\\frac{\\|L x - y\\|}{\\|y\\|} = ${scientific(residual)}$$`,
            ...(mode === EIGEN_MODE ? ["The exact membrane has $\\lambda = 9.6397$."] : []),
        ].join("\n\n"));
        statusLine.set(residual < TOLERANCE ? `Converged at step ${step}.` : step >= MAX_STEPS ? `Stopped at the step limit, ${MAX_STEPS}.` : `Step ${step}...`);
    };

    const restart = async () => {
        loop?.stop();
        step = 0;
        if (mode === EIGEN_MODE) {
            y = NDArray.zeros([N]);
            x = NDArray.ones([N]).div(Math.sqrt(N)); // any start that is not orthogonal to the first mode
        } else {
            y = densities[mode]();
            x = NDArray.zeros([N]);
        }
        draw();
        const thisLoop = loop = await IO.loop(() => {
            let info;
            for (let s = 0; s < STEPS_PER_FRAME; s++, step++) info = solverStep();
            // the sign of an eigenvector is arbitrary: keep the bump up
            if (mode === EIGEN_MODE && x.fold(0, (a, b) => a + b) < 0) x = x.mul(-1);
            draw();
            describe(info);
            if (info.residual < TOLERANCE || step >= MAX_STEPS) thisLoop.stop();
        });
        thisLoop.play();
    };
    restart();

    return IO.UI(
        raster,
        IO.select("Problem:", [EIGEN_MODE, ...POISSON_MODES], {
            value: mode,
            onChange: value => { mode = value; restart(); },
        }),
        IO.button("Restart", () => restart()),
        formula,
        statusLine,
    );
};
membraneDemo();
