const {vec} = NMath;
const {normalizeVectors, clamp, faceColors} = Utils;
// name -> file of each mesh, closed surfaces with holes: a sphere-like surface has no circular coordinates
const MESHES = {
    "Pretzel": "/assets/pretzel.obj",
    "Double torus": "/assets/2torus.obj",
    "Rocker": "/assets/rocker.obj",
    "Bob": "/assets/bob.obj",
    "Pelvis": "/assets/pelvis.obj",
    "Tiger": "/assets/tiger.obj",
};
const MAX_FORMS = 6; // two forms per hole, at most 3 holes in these meshes

// DEC on the mesh: the harmonic 1-forms are the eigenvectors of the 1-form Laplacian d0 delta1 + delta2 d1 with eigenvalue 0.
// Their number is twice the genus, g = (2 - chi) / 2, so the 2 - chi eigenvectors with the lowest eigenvalue are computed.
// the eigen solver returns an arbitrary basis of the harmonic forms, in which every form is a mix of all the holes
// the basis is rotated so that each form lives around one hole: the forms come ordered along the axis that joins the holes, two per hole
const loadShape = async name => {
    const {vertices, faces} = await IO.loadMesh(MESHES[name]);
    const points = normalizeVectors(vertices.map(vertex => vec(...vertex)), {zUp: true}).map(point => point.toArray());
    const start = performance.now();
    const mesh = Mesh.new(points, faces);
    console.log(`${name}: ${points.length} vertices, ${faces.length} faces, Euler characteristic ${mesh.eulerCharacteristic()}`);
    const {eigenvalues, harmonic} = mesh.harmonicBasis();
    console.log(`eigenvalues of the harmonic 1-forms: ${eigenvalues.map(x => x.toExponential(2)).join(", ")}`);
    const forms = mesh.localizeForms(harmonic);
    console.log(`${name}: ${forms.length} harmonic 1-forms in ${Math.round(performance.now() - start)} ms`);
    return {name, faces, points, mesh, forms};
};

// hue in [0, 1) to RGB, the coordinate is circular so the color wraps around; low saturation fades to white
const hsv = (hue, saturation = 1) => {
    const channel = offset => 1 - saturation + saturation * clamp(Math.abs(((hue + offset) % 1) * 6 - 3) - 1);
    return [channel(0), channel(2 / 3), channel(1 / 3)];
};

// a harmonic form is strongest around the handles, where the coordinate changes fastest: |omega| = |grad theta|
// the size is taken relative to a high percentile so that a few spikes on thin triangles do not wash out the rest
const normalizedStrength = form => {
    const strength = shape.mesh.strength(form);
    const sorted = Float64Array.from(strength).sort();
    const reference = sorted[Math.floor(0.95 * (sorted.length - 1))] || 1;
    return Array.from(strength, x => Math.sqrt(Math.min(1, x / reference)));
};

// 0 shows the hue only, 1 fades the color to white where the form is weak
let strengthWeight = 0.7;

// the form is a mix of a localized form and the next one, and its integral over a spanning tree is the coordinate
let formNumber = 0; // wraps around when the mesh has fewer forms
let mix = 0;
let meshName = "Bob";
const statusLine = IO.status("", {width: 1000});
const shapes = {}; // the loaded meshes and their forms
shapes[meshName] = await loadShape(meshName);
let shape = shapes[meshName]; // the mesh in the plots

const formIndex = () => formNumber % Math.max(1, shape.forms.length);
const currentForm = () => {
    const {forms} = shape;
    const first = forms[formIndex()];
    if (forms.length < 2) return first;
    const second = forms[(formIndex() + 1) % forms.length];
    return first.scale(Math.cos(mix)).add(second.scale(Math.sin(mix)));
};
const circularColors = () => {
    // a genus 0 surface (a sphere, for example) has no harmonic 1-forms, so there are no circular coordinates
    if (shape.forms.length === 0) return shape.points.map(() => [0.5, 0.5, 0.5]);
    const form = currentForm();
    const {theta} = shape.mesh.integrate(form, 0);
    const strength = normalizedStrength(form);
    return Array.from(theta, (value, i) => hsv(value - Math.floor(value), 1 - strengthWeight * (1 - strength[i])));
};

const report = () => {
    const message = `${shape.name}, ${shape.forms.length} harmonic 1-forms, showing form ${formIndex() + 1}`;
    console.log(message);
    statusLine.set(message);
};

const initialColors = circularColors();
const pointPlot = IO.plotPointCloud(shape.points, {color: initialColors});
const rasterPlot = IO.raster(shape.points, shape.faces, {color: faceColors(shape.faces, initialColors)});
report();

const updateColors = () => {
    if (shape.name !== meshName) return; // the selected mesh is still loading
    try {
        const colors = circularColors();
        pointPlot.update(shape.points, {color: colors});
        rasterPlot.update(shape.points, shape.faces, {color: faceColors(shape.faces, colors)});
        pointPlot.render();
        rasterPlot.render();
        report();
    } catch (error) {
        statusLine.error(error);
    }
};

// A mesh is loaded, and its forms computed, the first time it is selected.
let request = 0;
const selectMesh = async name => {
    const id = ++request;
    meshName = name;
    try {
        if (!shapes[name]) {
            await statusLine.busy(`Loading ${name} and computing its harmonic 1-forms, the page freezes for a while...`);
            if (id !== request) return; // another mesh was selected meanwhile
            shapes[name] = await loadShape(name);
        }
        if (id !== request) return;
        shape = shapes[name];
        updateColors();
    } catch (error) {
        if (id === request) statusLine.error(error);
    }
};

const ui = IO.UI(
    IO.select("Mesh:", Object.keys(MESHES), {value: meshName, onChange: selectMesh}),
    statusLine,
    IO.row(pointPlot, rasterPlot),
    IO.slider("Localized harmonic 1-form (two per hole):", {
        min: 0,
        max: MAX_FORMS - 1,
        step: 1,
        value: formNumber,
        onChange: value => { formNumber = Math.round(value); updateColors(); },
    }),
    IO.slider("Mix with the next localized form (angle):", {
        min: 0,
        max: Math.PI,
        step: Math.PI / 100,
        value: 0,
        onChange: value => { mix = Number(value); updateColors(); },
    }),
    IO.slider("Fade where the form is weak (0 = hue only):", {
        min: 0,
        max: 1,
        step: 0.01,
        value: strengthWeight,
        onChange: value => { strengthWeight = Number(value); updateColors(); },
    }),
);
ui;
