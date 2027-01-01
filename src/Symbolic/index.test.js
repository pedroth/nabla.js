import { expect, test } from "bun:test";
import { Symbolic } from "./index.js";

test("backward accumulates distinct variable nodes with the same name", () => {
	const x = Symbolic.realVar("x");
	const otherX = Symbolic.realVar("x");
	const expression = x.mul(otherX).add(x);
	const gradient = Symbolic.compile(Symbolic.backward(expression));

	expect(gradient({ x: 3 })).toBe(7);
});

test("backward differentiates nested simplified expressions", () => {
	const x = Symbolic.realVar("x");
	const polynomial = x.mul(x).simplify();
	const ratio = x.div(x.add(Symbolic.real(1))).simplify();
	const expression = Symbolic.exp(polynomial).add(Symbolic.sin(ratio));
	const gradient = Symbolic.compile(Symbolic.backward(expression));

	expect(gradient({ x: 1 })).toBeCloseTo(2 * Math.E + Math.cos(0.5) / 4);
});

test("pullbacks are memoized per expression node", () => {
	const x = Symbolic.realVar("x");
	const y = Symbolic.realVar("y");
	const nodes = [
		Symbolic.real(2),
		x,
		Symbolic.complex(x, y),
		x.add(y),
		x.sub(y),
		x.mul(y),
		x.div(y),
		Symbolic.vec(x, y),
		Symbolic.covec(x, y),
		Symbolic.exp(x),
		Symbolic.log(x),
	];

	for (const node of nodes) {
		const pullback = node.pullback();
		expect(node._pullback).toBe(pullback);
		expect(node.pullback()).toBe(pullback);
	}
});

test("derivatives are memoized per expression node", () => {
	const x = Symbolic.realVar("x");
	const expression = Symbolic.exp(x.mul(x));
	const derivative = expression.derivative();

	expect(expression._derivative).toBe(derivative);
	expect(expression.derivative()).toBe(derivative);
});


function gaussian2d() {
	const x = Symbolic.realVar("x");
	const y = Symbolic.realVar("y");
	const r = Symbolic.vec(x, y);
	return { x, y, gaussian: Symbolic.exp(r.dot(r).mul(Symbolic.real(-1))) };
}


test("exp derivative keeps atomic visual metadata after simplification", () => {
	const x = Symbolic.realVar("x");

	expect(Symbolic.exp(x).simplify().derivative().simplify().toVisual().value).toBe("e^{x}");
});

test("exp derivative simplifies to the original exponential", () => {
	const x = Symbolic.realVar("x");

	expect(Symbolic.exp(x).simplify().derivative().simplify().toString()).toBe("exp(x)");
});

test("trigonometric functions simplify zero and expose LaTeX", () => {
	expect(Symbolic.cos(Symbolic.real(0)).toString()).toBe("1");
	expect(Symbolic.sin(Symbolic.real(0)).toString()).toBe("0");
	expect(Symbolic.tan(Symbolic.real(0)).toString()).toBe("0");
	expect(Symbolic.sin(Symbolic.realVar("x")).toVisual().value).toBe("\\sin(x)");
});

test("trigonometric functions differentiate using the chain rule", () => {
	const x = Symbolic.realVar("x");

	expect(Symbolic.cos(x).derivative().simplify().toString()).toBe("-sin(x)");
	expect(Symbolic.sin(x).derivative().simplify().toString()).toBe("cos(x)");
	expect(Symbolic.tan(x).derivative().simplify().toString()).toBe("(1) / (\\left(cos(x)\\right)^{2})");
});

test("trigonometric functions evaluate and compile numerically", () => {
	const x = Symbolic.realVar("x");
	const input = Math.PI / 4;

	for (const [func, nativeFunc] of [
		[Symbolic.cos, Math.cos],
		[Symbolic.sin, Math.sin],
		[Symbolic.tan, Math.tan],
	]) {
		const expression = func(x);
		expect(expression.eval({ x: input }).value).toBeCloseTo(nativeFunc(input));
		expect(Symbolic.compile(expression)({ x: input })).toBeCloseTo(nativeFunc(input));
	}
});

test("gaussian sum derivative simplifies without recursion errors", () => {
	const { gaussian } = gaussian2d();

	expect(gaussian.add(gaussian).derivative().simplify().toString()).toBe(
		"covec(-4xexp(-x^{2} - y^{2}), -4yexp(-x^{2} - y^{2}))",
	);
});

test("identical gaussian expressions simplify to zero", () => {
	const { gaussian } = gaussian2d();

	expect(gaussian.sub(gaussian).simplify().toString()).toBe("0");
});

test("simplified covector outer products render repeated variables as powers", () => {
	const x = Symbolic.covectorVar("x", 3);
	const result = x.prod(x).simplify();

	expect(result.components.map(row => row.components.map(entry => entry.toString()))).toEqual([
		["x_0^{2}", "x_0x_1", "x_0x_2"],
		["x_0x_1", "x_1^{2}", "x_1x_2"],
		["x_0x_2", "x_1x_2", "x_2^{2}"],
	]);
});

test("exp derivative keeps atomic visual metadata after simplification", () => {
	const x = Symbolic.realVar("x");

	expect(Symbolic.exp(x).simplify().derivative().simplify().toVisual().value).toBe("e^{x}");
});

test("triple derivative of r^3 contracted with unit vectors equals 48", () => {
	const { realVar, real, vec } = Symbolic;
	const r = realVar("x").add(realVar("y"));

	const result = r.mul(r).mul(r)
		.derivative().derivative().derivative()
		.simplify()
		.prod(vec(real(1), real(1)))
		.prod(vec(real(1), real(1)))
		.prod(vec(real(1), real(1)));

	expect(result.toString()).toBe("48");
});

test("poly derivative differentiates monomials directly", () => {
	const x = Symbolic.realVar("x");
	const y = Symbolic.realVar("y");
	const expr = x.mul(x).mul(y).simplify();

	expect(expr.type).toBe("poly");
	expect(expr.derivative().simplify().toString()).toBe("covec(2xy, x^{2})");
});

test("poly derivative preserves chain rule for atomic flattened factors", () => {
	const x = Symbolic.realVar("x");
	const expr = Symbolic.exp(x).mul(x).simplify();

	expect(expr.type).toBe("poly");
	expect(expr.derivative().simplify().toString()).toBe("xexp(x) + exp(x)");
});

test("poly eval computes numeric values directly", () => {
	const x = Symbolic.realVar("x");
	const y = Symbolic.realVar("y");
	const expr = x.mul(x).mul(y).simplify();

	expect(expr.type).toBe("poly");
	expect(expr.eval({ x: 3, y: 2 }).toString()).toBe("18");
});

test("poly eval supports partial substitution with atomic factors", () => {
	const x = Symbolic.realVar("x");
	const y = Symbolic.realVar("y");
	const expr = Symbolic.exp(x).mul(y).simplify();

	expect(expr.type).toBe("poly");
	expect(expr.eval({ y: 2 }).simplify().toString()).toBe("2exp(x)");
});

test("ratioPoly derivative uses quotient rule directly", () => {
	const x = Symbolic.realVar("x");
	const y = Symbolic.realVar("y");
	const expr = x.div(y).simplify();

	expect(expr.type).toBe("ratioPoly");
	const grad = expr.derivative().simplify();
	expect(grad.toString()).toBe("covec((1) / (y), (-x) / (y^{2}))");
	// d(x/y)/dx = 1/y, d(x/y)/dy = -x/y^2 at (x, y) = (6, 2)
	expect(grad.components.map(c => c.eval({ x: 6, y: 2 }).toString())).toEqual(["0.5", "-1.5"]);
});

test("ratioPoly eval computes numeric values directly", () => {
	const x = Symbolic.realVar("x");
	const y = Symbolic.realVar("y");
	const expr = x.div(y).simplify();

	expect(expr.type).toBe("ratioPoly");
	expect(expr.eval({ x: 6, y: 2 }).toString()).toBe("3");
});

test("ratioPoly eval supports partial substitution with atomic denominator", () => {
	const x = Symbolic.realVar("x");
	const y = Symbolic.realVar("y");
	const expr = y.div(Symbolic.exp(x)).simplify();

	expect(expr.type).toBe("ratioPoly");
	expect(expr.eval({ y: 2 }).simplify().toString()).toBe("(2) / (exp(x))");
});

test("complex product derivative does not crash and returns a covector", () => {
	const x = Symbolic.realVar("x");
	const y = Symbolic.realVar("y");
	const z = Symbolic.realVar("z");
	const w = Symbolic.realVar("w");
	const expr = Symbolic.complex(x, y).mul(Symbolic.complex(z, w));

	const grad = expr.derivative().simplify();
	expect(grad.type).toBe("covector");
	expect(grad.components.length).toBe(4);
});

test("single-variable complex derivative returns a complex scalar", () => {
	const x = Symbolic.realVar("x");
	const expr = Symbolic.complex(x.mul(x), x);

	// d(x^2 + ix)/dx = 2x + i, a single scalar rather than a covector.
	// simplify flattens complex expressions into polys with complex coefficients.
	const grad = expr.derivative().simplify();
	expect(grad.type).not.toBe("covector");
	const value = grad.eval({ x: 3 });
	expect(value.type).toBe("complex");
	expect(value.toString()).toBe("(6 + i)");
});

test("compile reads objects or indexed arrays, in chunks too", () => {
	const { realVar, real, exp, vec } = Symbolic;
	const x = realVar("x");
	const y = realVar("y");
	let expr = x.mul(y);
	for (let i = 0; i < 20; i++) expr = expr.add(exp(expr.mul(real(0.01))).mul(x));
	const named = Symbolic.compile(expr)({ x: 0.3, y: -0.7 });
	const argNames = ["y", "x"];
	expect(Symbolic.compile(expr, { argNames })(new Float64Array([-0.7, 0.3]))).toBeCloseTo(named, 12);
	expect(Symbolic.compile(expr, { argNames, chunkSize: 3 })([-0.7, 0.3])).toBeCloseTo(named, 12);

	const vector = vec(expr, x.sub(y), real(2));
	const compiled = Symbolic.compile(vector, { argNames, chunkSize: 2 });
	const [a, b, c] = compiled([-0.7, 0.3]);
	expect(a).toBeCloseTo(named, 12);
	expect(b).toBeCloseTo(1, 12);
	expect(c).toBe(2);

	const gradient = Symbolic.compile(Symbolic.backward(expr), { argNames, chunkSize: 4 })([-0.7, 0.3]);
	const namedGradient = Symbolic.compile(Symbolic.backward(expr))({ x: 0.3, y: -0.7 });
	gradient.forEach((value, i) => expect(value).toBeCloseTo(namedGradient[i], 10));
});
