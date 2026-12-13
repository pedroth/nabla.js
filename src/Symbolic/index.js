import { NArray } from "../NArray/index.js";
import { Maybe } from "../Maybe/index.js";

/**
 * Symbolic is a library for symbolic maths. Main features are symbolic simplification and automatic differentiation.
 * Expressions are represented as trees of objects, where each object has a type and methods for basic operations
 * (add, sub, mul, div) that return new expression objects.
 * The library supports real numbers, variables, complex numbers, vectors, covectors, and transcendental functions (exp, log).
 * The simplify function applies algebraic simplification rules to an expression, and the derivative function computes
 * the symbolic derivative of an expression with respect to its variables.
 *
 * Concrete expression types:
 *   - real(value: number)                          — scalar real constant
 *   - realVar(name: string)                        — scalar real variable
 *   - complex(real: expression, imag: expression)  — complex number
 *   - vec(...components: expression[])             — column vector
 *   - covec(...components: expression[])           — row covector
 *   - exp(value: expression)                       — e^value
 *   - log(value: expression)                       — natural logarithm
 *   - cos(value: expression)                       — cosine
 *   - sin(value: expression)                       — sine
 *   - tan(value: expression)                       — tangent
 *   - vectorVar(name: string, dim: number)         — vec of realVars named `name_i`
 *   - covectorVar(name: string, dim: number)       — covec of realVars named `name_i`
 *   - matrixVar(name: string, rows: number, cols: number) — vec of covecs named `name_i^j`
 *
 * An expression :: {
 *     type: string,
 *     value?: number | expression,
 *
 *     children: NArray<expression>,
 *     vars: NArray<variable>,
 *
 *     add(other: expression) => expression
 *     sub(other: expression) => expression
 *     mul(other: expression) => expression
 *     div(denominator: expression) => expression
 *     prod(other: expression) => expression   — same as mul for scalars; tensor product for vec/covec
 *
 *     flat() => poly | ratioPoly | vec | covec
 *     simplify() => poly | ratioPoly | expression
 *     
 *  
 *     pullback() => covector of partial derivatives with respect to children
 *     derivative() => covector of partial derivatives with respect to vars
 *     eval(variableValues: { [variableName: string]: expression }) => expression
 *
 *     toString() => string
 *     toVisual() => { type: "latex", value: string }
 *     equals(other: expression) => boolean
 * }
 *
 * Additional properties/methods on vec and covec:
 *     dim: number
 *     components: NArray<expression>
 *     transpose() => vec | covec
 *     prod(other: vec | covec | expression) => expression | vec | covec
 *     dot(other: vec | covec) => expression
 *     map(fn: (c: expression) => expression) => vec | covec
 *
 * Additional method on complex:
 *     conj() => complex           — complex conjugate
 *
 * Public API: Symbolic.{ real, realVar, complex, vec, covec, add, sub, mul, div, poly,
 *                         exp, log, cos, sin, tan, derivative, simplify, vectorVar, covectorVar, matrixVar }
 */

// =============================================================================
// Constants
// =============================================================================

const TYPES = {
    real: "real",
    realVar: "realVar",
    complex: "complex",
    vector: "vector",
    covector: "covector",
    add: "add",
    sub: "sub",
    mul: "mul",
    div: "div",
    poly: "poly",
    exp: "exp",
    log: "log",
    cos: "cos",
    sin: "sin",
    tan: "tan",
    ratioPoly: "ratioPoly",
};

// =============================================================================
// Helpers
// =============================================================================

function mergeSortedVars(leftVars, rightVars) {
    const merged = [];
    let leftIndex = 0;
    let rightIndex = 0;
    while (leftIndex < leftVars.length || rightIndex < rightVars.length) {
        const left = leftVars[leftIndex];
        const right = rightVars[rightIndex];
        if (!right || (left && left.name < right.name)) {
            merged.push(left);
            leftIndex++;
        } else if (!left || right.name < left.name) {
            merged.push(right);
            rightIndex++;
        } else {
            merged.push(left);
            leftIndex++;
            rightIndex++;
        }
    }
    return merged;
}

function mergeVars(...expressions) {
    let mergedVars = [];
    for (const expression of expressions) {
        mergedVars = mergeSortedVars(mergedVars, expression.vars);
    }
    return mergedVars;
}

function mergeAtomicExprMaps(...expressions) {
    const mergedMap = new Map();
    expressions.forEach((expression) => {
        if (!expression?.atomicExprMap) return;
        expression.atomicExprMap.forEach((atomicExpr, atomicKey) => {
            mergedMap.set(atomicKey, atomicExpr);
        });
    });
    return mergedMap;
}

// Generic sign/magnitude helpers for atomic field coefficients (real or complex)
function coeffIsNegative(coeff) {
    if (coeff.type === TYPES.real) return coeff.value < 0;
    if (coeff.type === TYPES.complex) {
        // Sign is driven by whichever component is non-zero (real takes priority),
        // matching the convention that complex() collapses to real when imag is zero.
        if (coeff.real.type === TYPES.real && coeff.real.value !== 0) {
            return coeff.real.value < 0;
        }
        if (coeff.imag.type === TYPES.real) {
            return coeff.imag.value < 0;
        }
    }
    return false;
}

function coeffAbs(coeff) {
    if (!coeffIsNegative(coeff)) return coeff;
    if (coeff.type === TYPES.real) return real(Math.abs(coeff.value));
    if (coeff.type === TYPES.complex) return atomicFieldMul(coeff, real(-1));
    return coeff;
}

function polyToString(polyExpr, exprToStr) {
    if (polyExpr.varCombCoeffsMap.size === 0) {
        return exprToStr(real(0));
    }
    const nonZeroEntries = [...polyExpr.varCombCoeffsMap.entries()]
        .filter(([, coeff]) => !isZero(coeff));

    if (nonZeroEntries.length === 0) {
        return exprToStr(real(0));
    }

    return nonZeroEntries
        .map(([varComb, coeff], i) => {
            const varCombStr = NArray.fromArray(varComb.split("*"))
                .groupBy(v => v)
                .getEntries()
                .sort((a, b) => {
                    const aIsAtomic = a.left().startsWith("__atomic__");
                    const bIsAtomic = b.left().startsWith("__atomic__");
                    if (aIsAtomic !== bIsAtomic) return aIsAtomic - bIsAtomic;
                    return a.left().localeCompare(b.left());
                })
                .map(pair => {
                    const [varName, occurrences] = [pair.left(), pair.right()];
                    let finalVarName = varName;
                    if (polyExpr.atomicExprMap.has(varName)) {
                        finalVarName = exprToStr(polyExpr.atomicExprMap.get(varName));
                    }
                    if (occurrences.length > 1) {
                        const base = varName.startsWith("__atomic__") ? `\\left(${finalVarName}\\right)` : finalVarName;
                        return `${base}^{${occurrences.length}}`;
                    }
                    return finalVarName;
                })
                .join("");

            const isNegative = coeffIsNegative(coeff);
            const absCoeff = coeffAbs(coeff);
            const sign = isNegative ? "-" : "+";
            const coeffStr = (absCoeff.type === TYPES.real && absCoeff.value === 1 && varCombStr)
                ? ""
                : exprToStr(absCoeff);

            return i === 0
                ? `${isNegative ? "-" : ""}${coeffStr}${varCombStr}`
                : `${sign} ${coeffStr}${varCombStr}`;
        }).join(" ");
}

function hash_str(s) {
    let hash = 0;
    let prime = 1;
    for (let i = 0; i < s.length; i++) {
        hash = hash + s.charCodeAt(i) * prime;
        prime = prime * 31;
    }
    return hash;
}

function hashAtomic(expr) {
    return hash_str(expr.toString());
}

function gcd(a, b) {
    const posA = Math.abs(a);
    const posB = Math.abs(b);
    if (posA < posB) return gcd(posB, posA);
    if (posB === 0) return posA;
    return gcd(posB, posA % posB);
}

function simplifyRatioPoly(numeratorPoly, denominatorPoly) {
    // Simplify the ratio of two polynomials by factoring out common factors.
    return extractReal(numeratorPoly.flat())
        .flatMap(num =>
            extractReal(denominatorPoly.flat())
                .map(denom => {
                    const commonDiv = gcd(num.value, denom.value);
                    let simplifiedNum = num.value / commonDiv;
                    let simplifiedDenom = denom.value / commonDiv;
                    // Normalize sign: keep denominator positive
                    if (simplifiedDenom < 0) {
                        simplifiedNum = -simplifiedNum;
                        simplifiedDenom = -simplifiedDenom;
                    }
                    return [poly(new Map([["", real(simplifiedNum)]])), poly(new Map([["", real(simplifiedDenom)]]))];
                })
        )
        // For now, we will just return the numerator and denominator .
        .orElse(() => [numeratorPoly, denominatorPoly]);
}

function extractReal(expr) {
    if (expr.type === TYPES.real) return Maybe.some(expr);
    if (expr.type === TYPES.ratioPoly) {
        return extractReal(expr.numeratorPoly)
            .flatMap(num =>
                extractReal(expr.denominatorPoly)
                    .map(denom => real(num.value / denom.value))
            );
    }
    const flatExpr = expr.flat();
    // constant poly with no variables,
    if (
        flatExpr.type === TYPES.poly &&
        flatExpr.varCombCoeffsMap.has("") &&
        flatExpr.varCombCoeffsMap.size === 1
    ) {
        const coeff = flatExpr.varCombCoeffsMap.get("");
        if (coeff.type === TYPES.real) return Maybe.some(coeff);
    }
    return Maybe.none();
}

function isPolyJustAReal(poly, value) {
    if (poly.varCombCoeffsMap.size === 0 && value === 0) return true;
    return extractReal(poly).map(r => r.value === value).orElse(() => false);
}

function isZero(expr) {
    return isReal(expr, 0);
}

function isLiteralReal(expr, value) {
    return expr.type === TYPES.real && expr.value === value;
}

function isReal(expr, value = 0) {
    if (expr.type === TYPES.real && expr.value === value) return true;
    if (
        expr.type === TYPES.complex &&
        expr.vars.length === 0 &&
        isReal(expr.real, 0) &&
        isReal(expr.imag, 0)
    ) return true;
    const flatExpr = expr.flat();
    if (flatExpr.type === TYPES.poly) {
        return isPolyJustAReal(flatExpr, value);
    }
    return false;
}

function isAtomicField(expr) {
    return expr.type === TYPES.real || (expr.type === TYPES.complex && expr.vars.length === 0);

}

function toComplexPair(a) {
    if (a.type === TYPES.real) return [a.value, 0];
    return [a.real.value, a.imag.value];
}

function atomicFieldAdd(a, b) {
    const [ar, ai] = toComplexPair(a);
    const [br, bi] = toComplexPair(b);
    return complex(real(ar + br), real(ai + bi));
}

function atomicFieldSub(a, b) {
    const [ar, ai] = toComplexPair(a);
    const [br, bi] = toComplexPair(b);
    return complex(real(ar - br), real(ai - bi));
}

function atomicFieldMul(a, b) {
    const [ar, ai] = toComplexPair(a);
    const [br, bi] = toComplexPair(b);
    // Avoid NaN * 0 = NaN (IEEE 754): short-circuit for pure-real inputs
    if (ai === 0 && bi === 0) return complex(real(ar * br), real(0));
    return complex(real(ar * br - ai * bi), real(ar * bi + ai * br));
}

function atomicFieldDiv(a, b) {
    const [ar, ai] = toComplexPair(a);
    const [br, bi] = toComplexPair(b);
    const denom = br * br + bi * bi;
    if (denom === 0) throw new Error("division by zero");
    return complex(real((ar * br + ai * bi) / denom), real((ai * br - ar * bi) / denom));
}

// Determine sign and magnitude string for a complex number's imaginary component.
// Only collapses "1"/"−1" to a bare sign when the imag part is a literal real;
// for anything else (variables, expressions) we just print it with a leading "+".
function formatImagPart(imagExpr, toStr) {
    if (imagExpr.type === TYPES.real) {
        const isNeg = imagExpr.value < 0;
        const absVal = Math.abs(imagExpr.value);
        const magStr = absVal === 1 ? "" : toStr(real(absVal));
        return { sign: isNeg ? "-" : "+", magStr };
    }
    return { sign: "+", magStr: toStr(imagExpr) };
}

// =============================================================================
// Atomic expressions
// =============================================================================

function real(value) {
    if (typeof value !== "number") { throw new Error("Value must be a number"); }
    const ans = { type: TYPES.real, value: value };
    ans.children = [];
    ans.vars = [];

    ans.add = (other) => add(ans, other);
    ans.sub = (other) => sub(ans, other);
    ans.mul = (other) => mul(ans, other);
    ans.prod = ans.mul;
    ans.div = (denominator) => div(ans, denominator);

    ans.flat = () => poly(new Map([["", ans]]));
    ans.simplify = () => ans;

    ans.pullback = () => {
        if (ans._pullback != null) return ans._pullback;
        ans._pullback = covec(real(0));
        return ans._pullback;
    };
    ans.derivative = () => {
        return derivative(ans);
    };
    ans.eval = () => ans;

    ans.toString = () => ans.value.toString();
    ans.toVisual = () => ({ type: "latex", value: ans.value.toString() });
    ans.equals = (other) => other?.type === TYPES.real && other.value === value;
    return ans;
}

function realVar(name, isParam = false) {
    const ans = { type: TYPES.realVar, name, isParam };

    ans.children = [];
    ans.vars = [ans];

    ans.add = (other) => add(ans, other);
    ans.sub = (other) => sub(ans, other);
    ans.mul = (other) => mul(ans, other);
    ans.prod = ans.mul;
    ans.div = (denominator) => div(ans, denominator);

    ans.flat = () => poly(new Map([[name, real(1)]]), ans.vars);
    ans.simplify = () => ans;

    ans.pullback = () => {
        if (ans._pullback != null) return ans._pullback;
        ans._pullback = real(1);
        return ans._pullback;
    };
    ans.derivative = () => {
        return derivative(ans);
    };
    ans.eval = (variableValues) => {
        // return itself if value not provided, instead of throwing an error, to allow partial evaluation.
        if (!(ans.name in variableValues)) {
            return ans;
        }
        // check if is native number transforms to real, otherwise return the value as is.
        const value = variableValues[ans.name];
        if (typeof value === "number") {
            return real(value);
        }
        return value;
    };


    ans.toString = () => name;
    ans.toVisual = () => ({ type: "latex", value: name });
    ans.equals = (other) => other?.type === ans.type && other.name === name;
    return ans;
}

// real: real , imag: real 
function complex(realPart, imagPart) {
    if (typeof realPart === "number") realPart = real(realPart);
    if (typeof imagPart === "number") imagPart = real(imagPart);
    if (isZero(imagPart)) {
        return realPart;
    }
    const ans = { type: TYPES.complex, real: realPart, imag: imagPart };
    ans.children = [ans.real, ans.imag];
    ans.vars = mergeVars(ans.real, ans.imag);

    ans.add = (other) => add(ans, other);
    ans.sub = (other) => sub(ans, other);
    ans.mul = (other) => mul(ans, other);
    ans.prod = ans.mul;
    ans.div = (denominator) => div(ans, denominator);

    ans.conj = () => complex(ans.real, mul(ans.imag, real(-1)));

    ans.flat = () => {
        const realFlat = ans.real.flat();
        const imagFlat = ans.imag.flat();
        const varCoeffsMap = new Map();
        realFlat.varCombCoeffsMap.forEach((coeff, varComb) => {
            if (imagFlat.varCombCoeffsMap.has(varComb)) {
                varCoeffsMap.set(varComb, complex(coeff, imagFlat.varCombCoeffsMap.get(varComb)));
            } else {
                varCoeffsMap.set(varComb, coeff);
            }
        })
        imagFlat.varCombCoeffsMap.forEach((imagCoeff, imagVarComb) => {
            if (!varCoeffsMap.has(imagVarComb)) {
                varCoeffsMap.set(imagVarComb, complex(real(0), imagCoeff));
            }
        })
        return poly(varCoeffsMap, ans.vars, mergeAtomicExprMaps(realFlat, imagFlat));

    };
    ans.simplify = () => {
        return ans.flat();
    };
    ans.pullback = () => {
        if (ans._pullback != null) return ans._pullback;
        // d(real + i*imag)/d(real, imag) = [1, i]
        ans._pullback = covec(real(1), complex(real(0), real(1)));
        return ans._pullback;
    };
    ans.derivative = () => {
        return derivative(ans);
    };
    ans.eval = (variableValues) => {
        const result = complex(ans.real.eval(variableValues), ans.imag.eval(variableValues));
        result.vars = ans.vars;
        return result;
    };

    ans.toString = () => {
        const { sign, magStr } = formatImagPart(ans.imag, e => e.toString());
        if (isZero(ans.real)) {
            return sign === "-" ? `(-${magStr}i)` : `(${magStr}i)`;
        }
        return `(${ans.real.toString()} ${sign} ${magStr}i)`;
    };

    ans.toVisual = () => {
        const { sign, magStr } = formatImagPart(ans.imag, e => e.toVisual().value);
        if (isZero(ans.real)) {
            if (magStr === "") {
                return { type: "latex", value: sign === "-" ? `-\\imath ` : `\\imath ` };
            }
            return { type: "latex", value: sign === "-" ? `-\\imath ${magStr}` : `\\imath ${magStr}` };
        }
        if (magStr === "") {
            return { type: "latex", value: `(${ans.real.toVisual().value} ${sign} \\imath)` };
        }
        return { type: "latex", value: `(${ans.real.toVisual().value} ${sign} \\imath ${magStr})` };
    }
    ans.equals = (other) => other?.type === TYPES.complex && other.real.equals(ans.real) && other.imag.equals(ans.imag);
    return ans;
}

// =============================================================================
// Binary operations
// =============================================================================

// type: {name: string, symbol: string}, left: expression, right: expression
function binaryOp({ name, symbol }, left, right) {
    const ans = { type: name, left, right };

    ans.children = [left, right];
    ans.vars = mergeVars(left, right);

    ans.add = (other) => add(ans, other);
    ans.sub = (other) => sub(ans, other);
    ans.mul = (other) => mul(ans, other);
    ans.prod = ans.mul;
    ans.div = (denominator) => div(ans, denominator);

    ans.flat = () => {
        return ans; // default implementation.
    };
    ans.simplify = () => {
        return ans; // default implementation.
    };

    ans.pullback = () => {
        throw new Error(`pullback not implemented for ${name}`);
    };
    ans.derivative = () => {
        return derivative(ans);
    };
    ans.eval = () => {
        throw new Error(`eval not implemented for ${name}`);
    }

    ans.toString = () => `(${left.toString()} ${symbol} ${right.toString()})`;
    ans.toVisual = () => ({ type: "latex", value: `(${left.toVisual().value} ${symbol} ${right.toVisual().value})` });
    ans.equals = (other) => {
        if (other?.type !== name) return false;
        if (!left.equals(other.left)) return false;
        if (!right.equals(other.right)) return false;
        return true;
    };
    return ans;
}

function add(a, b) {
    if (isLiteralReal(a, 0)) return b;
    if (isLiteralReal(b, 0)) return a;

    const ans = binaryOp({ name: TYPES.add, symbol: "+" }, a, b);

    ans.flat = () => {
        const flatA = a.flat();
        const flatB = b.flat();
        return flatA.add(flatB);
    };
    ans.simplify = () => {
        if (isAtomicField(a) && isAtomicField(b)) return atomicFieldAdd(a, b);
        return ans.flat().simplify();
    };

    ans.pullback = () => {
        if (ans._pullback != null) return ans._pullback;
        ans._pullback = covec(real(1), real(1));
        return ans._pullback;
    };
    ans.eval = (variableValues) => {
        const evalA = a.eval(variableValues);
        const evalB = b.eval(variableValues);
        return evalA.add(evalB);
    }

    return ans;
}

function sub(a, b) {
    if (isLiteralReal(b, 0)) return a;

    const ans = binaryOp({ name: TYPES.sub, symbol: "-" }, a, b);

    ans.flat = () => {
        const flatA = a.flat();
        const flatB = b.flat();
        return flatA.sub(flatB);
    };
    ans.simplify = () => {
        if (isAtomicField(a) && isAtomicField(b)) return atomicFieldSub(a, b);
        return ans.flat().simplify();
    };

    ans.pullback = () => {
        if (ans._pullback != null) return ans._pullback;
        ans._pullback = covec(real(1), real(-1));
        return ans._pullback;
    };

    ans.eval = (variableValues) => {
        const evalA = a.eval(variableValues);
        const evalB = b.eval(variableValues);
        return evalA.sub(evalB);

    }
    return ans;
}

function mul(a, b) {
    if (isLiteralReal(a, 1)) return b;
    if (isLiteralReal(b, 1)) return a;
    if (isLiteralReal(a, 0) || isLiteralReal(b, 0)) return real(0);

    const ans = binaryOp({ name: TYPES.mul, symbol: "\\cdot" }, a, b);

    ans.flat = () => {
        const flatA = a.flat();
        const flatB = b.flat();
        return flatA.mul(flatB);
    };
    ans.simplify = () => {
        if (isAtomicField(a) && isAtomicField(b)) return atomicFieldMul(a, b);
        return ans.flat().simplify();
    };

    ans.pullback = () => {
        if (ans._pullback != null) return ans._pullback;
        ans._pullback = covec(b, a);
        return ans._pullback;
    };
    ans.eval = (variableValues) => {
        const evalA = a.eval(variableValues);
        const evalB = b.eval(variableValues);
        return evalA.mul(evalB);
    }
    return ans;
}

function div(numerator, denominator) {
    if (isLiteralReal(denominator, 1)) return numerator;

    const ans = binaryOp({ name: TYPES.div, symbol: "/" }, numerator, denominator);

    ans.flat = () => {
        const flatNumerator = numerator.flat();
        const flatDenominator = denominator.flat();
        return flatNumerator.div(flatDenominator);
    };
    ans.simplify = () => {
        if (isAtomicField(numerator) && isAtomicField(denominator)) return atomicFieldDiv(numerator, denominator);
        return ans.flat().simplify();
    };

    ans.pullback = () => {
        if (ans._pullback != null) return ans._pullback;
        ans._pullback = covec(div(real(1), denominator), div(mul(real(-1), numerator), mul(denominator, denominator)));
        return ans._pullback;
    };
    ans.eval = (variableValues) => {
        const evalNumerator = numerator.eval(variableValues);
        const evalDenominator = denominator.eval(variableValues);
        return evalNumerator.div(evalDenominator);
    };

    ans.toVisual = () => ({ type: "latex", value: `\\frac{${numerator.toVisual().value}}{${denominator.toVisual().value}}` });
    return ans;
}

// =============================================================================
// Polynomial expressions
// =============================================================================
function evaluatePoly(polyExpr, variableValues) {
    let acc = real(0);

    polyExpr.varCombCoeffsMap.forEach((coeff, varComb) => {
        let term = coeff.eval(variableValues);
        if (varComb !== "") {
            varComb.split("*").forEach((varName) => {
                const originalVar = polyExpr.vars.find(varObj => varObj.name === varName);
                const factor = polyExpr.atomicExprMap.has(varName)
                    ? polyExpr.atomicExprMap.get(varName)
                    : realVar(varName, originalVar?.isParam ?? false);
                term = term.mul(factor.eval(variableValues));
            });
        }
        acc = acc.add(term).simplify();
    });

    return acc;
}

function poly(varCombCoeffsMap, vars = [], atomicExprMap = new Map()) {
    // varCombCoeffsMap: Map<varComb: string, coeff>, varComb example: "x*x*y*y*y", "", coeff: field_expr
    const ans = { type: TYPES.poly, varCombCoeffsMap };
    ans.children = [];
    ans.vars = vars;
    ans.atomicExprMap = atomicExprMap; // Map<hash: string, expr: expression> for atomic expressions that are not polynomials, e.g., exp, log, etc.

    ans.add = (expr) => {
        // always creates a poly.
        const flatExpr = expr.flat();

        if (flatExpr.type === TYPES.ratioPoly) {
            // poly + num/denom = (poly * denom + num) / denom
            return ratioPoly(ans.mul(flatExpr.denominatorPoly).add(flatExpr.numeratorPoly), flatExpr.denominatorPoly);
        }

        if (flatExpr.type === TYPES.vector || flatExpr.type === TYPES.covector) {
            return flatExpr.add(ans);
        }

        const newVars = mergeVars(ans, expr);
        const newAtomicExprMap = mergeAtomicExprMaps(ans, flatExpr);
        const newVarCombCoeffsMap = new Map(ans.varCombCoeffsMap);
        flatExpr.varCombCoeffsMap.keys().forEach((varComb) => {
            const coeff = flatExpr.varCombCoeffsMap.get(varComb);
            if (ans.varCombCoeffsMap.has(varComb)) {
                const newCoeff = ans.varCombCoeffsMap.get(varComb).add(coeff).simplify();
                newVarCombCoeffsMap.set(varComb, newCoeff);
            } else {
                newVarCombCoeffsMap.set(varComb, coeff);
            }
        });
        // remove zero coeff terms        
        newVarCombCoeffsMap.forEach((coeff, varComb) => {
            if (coeff.type === TYPES.real && coeff.value === 0) {
                newVarCombCoeffsMap.delete(varComb);
            }
        });
        const newPoly = poly(newVarCombCoeffsMap, newVars, newAtomicExprMap);
        return newPoly;
    };
    ans.sub = (expr) => {
        // always creates a poly.
        const flatExpr = expr.flat();

        if (flatExpr.type === TYPES.ratioPoly) {
            // poly - num/denom = (poly * denom - num) / denom
            return ratioPoly(ans.mul(flatExpr.denominatorPoly).sub(flatExpr.numeratorPoly), flatExpr.denominatorPoly);
        }

        if (flatExpr.type === TYPES.vector || flatExpr.type === TYPES.covector) {
            return flatExpr.mul(real(-1)).add(ans);
        }

        const newVars = mergeVars(ans, expr);
        const newAtomicExprMap = mergeAtomicExprMaps(ans, flatExpr);
        const newVarCombCoeffsMap = new Map(ans.varCombCoeffsMap);
        flatExpr.varCombCoeffsMap.keys().forEach((varComb) => {
            const coeff = flatExpr.varCombCoeffsMap.get(varComb);
            if (ans.varCombCoeffsMap.has(varComb)) {
                const newCoeff = ans.varCombCoeffsMap.get(varComb).sub(coeff).simplify();
                newVarCombCoeffsMap.set(varComb, newCoeff);
            } else {
                newVarCombCoeffsMap.set(varComb, mul(real(-1), coeff).simplify());
            }
        });
        // remove zero coeff terms        
        newVarCombCoeffsMap.forEach((coeff, varComb) => {
            if (coeff.type === TYPES.real && coeff.value === 0) {
                newVarCombCoeffsMap.delete(varComb);
            }
        });
        const newPoly = poly(newVarCombCoeffsMap, newVars, newAtomicExprMap);
        return newPoly;
    };
    ans.mul = (expr) => {
        // always creates a poly.
        const flatExpr = expr.flat();

        if (flatExpr.type === TYPES.ratioPoly) {
            // poly * (num/denom) = (poly * num) / denom
            return ratioPoly(ans.mul(flatExpr.numeratorPoly), flatExpr.denominatorPoly);
        }

        if (flatExpr.type === TYPES.vector || flatExpr.type === TYPES.covector) {
            return flatExpr.mul(ans);
        }

        const newVars = mergeVars(ans, expr);
        const newAtomicExprMap = mergeAtomicExprMaps(ans, flatExpr);
        const newVarCombCoeffsMap = new Map();
        ans.varCombCoeffsMap.keys().forEach((varComb1) => {
            const coeff1 = ans.varCombCoeffsMap.get(varComb1);
            flatExpr.varCombCoeffsMap.keys().forEach((varComb2) => {
                const coeff2 = flatExpr.varCombCoeffsMap.get(varComb2);
                //Note that: [].join("*") => ""
                const newVarComb = [...varComb1.split("*"), ...varComb2.split("*")].filter(v => v !== "").sort().join("*");
                const newCoeff = coeff1.mul(coeff2).simplify();
                if (newVarCombCoeffsMap.has(newVarComb)) {
                    const existingCoeff = newVarCombCoeffsMap.get(newVarComb);
                    newVarCombCoeffsMap.set(newVarComb, existingCoeff.add(newCoeff).simplify());
                } else {
                    newVarCombCoeffsMap.set(newVarComb, newCoeff);
                }
            });
        });
        // remove zero coeff terms        
        newVarCombCoeffsMap.forEach((coeff, varComb) => {
            if (coeff.type === TYPES.real && coeff.value === 0) {
                newVarCombCoeffsMap.delete(varComb);
            }
        });
        const newPoly = poly(newVarCombCoeffsMap, newVars, newAtomicExprMap);
        return newPoly;
    };
    ans.div = (denominator) => {
        const flatDenominator = denominator.flat();
        if (flatDenominator.type === TYPES.ratioPoly) {
            // poly / (n/d) = (poly * d) / n
            return ratioPoly(ans.mul(flatDenominator.denominatorPoly), flatDenominator.numeratorPoly);
        }
        return ratioPoly(ans, flatDenominator);
    };

    ans.flat = () => ans;
    ans.unFlat = () => {
        const entries = [...ans.varCombCoeffsMap.entries()];
        let acc = real(0);
        entries.forEach(([varComb, coeff]) => {
            const varCombParts = varComb === "" ? [] : varComb.split("*");
            let mulAcc = coeff;
            varCombParts.forEach(v => {
                const originalVar = ans.vars.find(varObj => varObj.name === v);
                const monoid = ans.atomicExprMap.has(v) ? ans.atomicExprMap.get(v) : realVar(v, originalVar?.isParam ?? false);
                mulAcc = mulAcc.mul(monoid);
            });
            acc = acc.add(mulAcc);
        });
        return acc;
    };
    ans.simplify = () => ans;

    ans.pullback = () => {
        throw new Error("Pullback of polynomials not implemented");
    };
    ans.derivative = () => {
        return ans.unFlat().derivative();
    };
    ans.eval = (variableValues) => evaluatePoly(ans, variableValues)

    ans.toString = () => polyToString(ans, coeff => coeff.toString());
    ans.toVisual = () => ({ type: "latex", value: polyToString(ans, coeff => coeff.toVisual().value) });
    ans.equals = (other) => {
        if (other?.type !== TYPES.poly) return false;
        if (ans.vars.length !== other.vars.length) return false;
        for (let i = 0; i < ans.vars.length; i++) {
            if (!ans.vars[i].equals(other.vars[i])) return false;
        }
        if (ans.varCombCoeffsMap.size !== other.varCombCoeffsMap.size) return false;
        for (let [varComb, coeff] of ans.varCombCoeffsMap.entries()) {
            if (!other.varCombCoeffsMap.has(varComb)) return false;
            if (!coeff.equals(other.varCombCoeffsMap.get(varComb))) return false;
        }
        return true;
    }
    return ans;
}

// numerator and denominator must be polynomials.
function ratioPoly(numeratorPoly, denominatorPoly) {
    if (numeratorPoly.type !== TYPES.poly || denominatorPoly.type !== TYPES.poly) {
        throw new Error("ratioPoly only accepts polynomials as numerator and denominator");
    }
    [numeratorPoly, denominatorPoly] = simplifyRatioPoly(numeratorPoly, denominatorPoly);
    const ans = { type: TYPES.ratioPoly, numeratorPoly, denominatorPoly };

    ans.vars = mergeVars(numeratorPoly, denominatorPoly);
    ans.children = [numeratorPoly, denominatorPoly];

    // Normalize any flat expression to {numeratorPoly, denominatorPoly}
    function asRatio(expr) {
        const f = expr.flat();
        if (f.type === TYPES.ratioPoly) return f;
        if (f.type === TYPES.poly) return ratioPoly(f, poly(new Map([["", real(1)]]), f.vars));
        throw new Error(`Cannot convert ${f.type} to ${TYPES.ratioPoly}`);
    }

    ans.add = (other) => {
        // (n1/d1) + (n2/d2) = (n1*d2 + n2*d1) / (d1*d2)
        const { numeratorPoly: n2, denominatorPoly: d2 } = asRatio(other);
        return ratioPoly(
            numeratorPoly.mul(d2).add(n2.mul(denominatorPoly)),
            denominatorPoly.mul(d2)
        );
    };
    ans.sub = (other) => {
        // (n1/d1) - (n2/d2) = (n1*d2 - n2*d1) / (d1*d2)
        const { numeratorPoly: n2, denominatorPoly: d2 } = asRatio(other);
        return ratioPoly(
            numeratorPoly.mul(d2).sub(n2.mul(denominatorPoly)),
            denominatorPoly.mul(d2)
        );
    };
    ans.mul = (other) => {
        // (n1/d1) * (n2/d2) = (n1*n2) / (d1*d2)
        const { numeratorPoly: n2, denominatorPoly: d2 } = asRatio(other);
        return ratioPoly(
            numeratorPoly.mul(n2),
            denominatorPoly.mul(d2)
        );
    };
    ans.div = (other) => {
        // (n1/d1) / (n2/d2) = (n1*d2) / (d1*n2)
        const { numeratorPoly: n2, denominatorPoly: d2 } = asRatio(other);
        return ratioPoly(
            numeratorPoly.mul(d2),
            denominatorPoly.mul(n2)
        );
    };

    ans.flat = () => ratioPoly(numeratorPoly.flat(), denominatorPoly.flat());
    ans.unFlat = () => div(numeratorPoly.unFlat(), denominatorPoly.unFlat());
    ans.simplify = () => {
        const flat = ans.flat();
        if (isPolyJustAReal(flat.numeratorPoly, 0)) {
            return real(0);
        }
        if (isPolyJustAReal(flat.denominatorPoly, 1)) {
            return flat.numeratorPoly;
        }
        return flat;
    };

    ans.pullback = () => {
        throw new Error(`pullback not implemented for ratioPoly`);
    };
    ans.derivative = () => ans.unFlat().derivative();
    ans.eval = (variableValues) => {
        const evaluatedNumerator = evaluatePoly(numeratorPoly, variableValues);
        const evaluatedDenominator = evaluatePoly(denominatorPoly, variableValues);
        return evaluatedNumerator.div(evaluatedDenominator).simplify();
    };

    ans.toString = () => `(${numeratorPoly.toString()}) / (${denominatorPoly.toString()})`;
    ans.toVisual = () => ({ type: "latex", value: `\\frac{${numeratorPoly.toVisual().value}}{${denominatorPoly.toVisual().value}}` });
    ans.equals = (other) => {
        if (other?.type !== TYPES.ratioPoly) return false;
        if (!numeratorPoly.equals(other.numeratorPoly)) return false;
        if (!denominatorPoly.equals(other.denominatorPoly)) return false;
        return true;
    };
    return ans;
}

// =============================================================================
// Vector and covector expressions
// =============================================================================

function _is_tensor(expr) {
    return expr.type === TYPES.vector || expr.type === TYPES.covector;
}

function _tensor_mul(a, b) {
    if (_is_tensor(a) && _is_tensor(b)) return a.prod(b);
    if (_is_tensor(a)) return a.map(c => c.mul(b));
    if (_is_tensor(b)) return b.map(c => a.mul(c));
    return a.mul(b);
}

function _tensor_contraction(a, b) {
    // Recursively multiply and accumulate across the matching dimensions
    let acc = _tensor_mul(a.components[0], b.components[0]);
    for (let i = 1; i < a.components.length; i++) {
        acc = acc.add(_tensor_mul(a.components[i], b.components[i]));
    }
    return acc;
}

function _tensor_outer(a, b) {
    const nextComponents = a.components.map(comp => _tensor_mul(comp, b));
    return a.type === TYPES.covector ? covec(...nextComponents) : vec(...nextComponents);
}

function covec(...components) {
    components = components.map(c => typeof c === "number" ? real(c) : c);

    const ans = { type: TYPES.covector, components };
    ans.dim = components.length;
    ans.children = components;
    ans.vars = mergeVars(...components);
    components.forEach(c => c.vars = ans.vars);

    ans.shape = () => {
        const shapeAns = [];
        let current = ans;
        while (current && typeof current.dim === "number") {
            shapeAns.push(current.dim);
            current = current.components[0];
        }
        return shapeAns;
    };

    ans.add = (other) => {
        if (components?.length === other?.components?.length) {
            return covec(...components.map((c, i) => c.add(other.components[i])));
        }
        return covec(...components.map(c => c.add(other)));
    };
    ans.sub = (other) => {
        if (components?.length === other?.components?.length) {
            return covec(...components.map((c, i) => c.sub(other.components[i])));
        }
        return covec(...components.map(c => c.sub(other)));
    }
    ans.mul = (other) => {
        if (components?.length === other?.components?.length) {
            return covec(...components.map((c, i) => c.mul(other.components[i])));
        }
        return covec(...components.map(c => c.mul(other)));
    };
    ans.div = (denominator) => {
        if (components?.length === denominator?.components?.length) {
            return covec(...components.map((c, i) => c.div(denominator.components[i])));
        }
        return covec(...components.map(c => c.div(denominator)));
    };
    ans.prod = (other) => {
        if (other.type === TYPES.vector) return _tensor_contraction(ans, other);
        if (other.type === TYPES.covector) return _tensor_outer(ans, other);
        return covec(...components.map(c => c.prod(other)));
    };
    ans.transpose = () => {
        return vec(...components);
    };
    ans.dot = (otherVec) => {
        return ans.transpose().prod(otherVec);
    }
    ans.map = (fn) => {
        const newComponents = components.map(c => fn(c));
        return covec(...newComponents);
    }
    ans.flatMap = (fn) => {
        const newComponents = components.flatMap(c => fn(c).components);
        return covec(...newComponents);
    }

    ans.flat = () => {
        const flatComponents = components.map(c => c.flat());
        return covec(...flatComponents);
    }
    ans.simplify = () => {
        const simplifiedComponents = components.map(c => c.simplify());
        const result = covec(...simplifiedComponents);
        result.vars = ans.vars;
        return result;
    };

    ans.pullback = () => {
        if (ans._pullback != null) return ans._pullback;
        const components = ans.components.map(c => c.pullback());
        ans._pullback = covec(...components);
        return ans._pullback;
    }
    ans.derivative = () => {
        return derivative(ans);
    };
    ans.eval = (variableValues) => {
        return covec(...components.map(c => c.eval(variableValues)));
    }

    ans.toString = () => `covec(${components.map(c => c.toString()).join(", ")})`;
    ans.toVisual = () => ({ type: "latex", value: `\\left [${components.map(c => c.toVisual().value).join(", ")}\\right ]` });
    ans.equals = (other) => {
        if (other?.type !== TYPES.covector || other.components.length !== components.length) {
            return false;
        }
        for (let i = 0; i < components.length; i++) {
            if (!components[i].equals(other.components[i])) {
                return false;
            }
        }
        return true;
    };
    return ans;
}

function vec(...components) {
    components = components.map(c => typeof c === "number" ? real(c) : c);
    const ans = { type: TYPES.vector, components };

    ans.dim = components.length;
    ans.children = components;
    ans.vars = mergeVars(...components);
    components.forEach(c => c.vars = ans.vars);

    ans.shape = () => {
        const shapeAns = [];
        let current = ans;
        while (current && typeof current.dim === "number") {
            shapeAns.push(current.dim);
            current = current.components[0];
        }
        return shapeAns;
    };

    ans.add = (other) => {
        if (components?.length === other?.components?.length) {
            return vec(...components.map((c, i) => c.add(other.components[i])));
        }
        return vec(...components.map(c => c.add(other)));
    };
    ans.sub = (other) => {
        if (components?.length === other?.components?.length) {
            return vec(...components.map((c, i) => c.sub(other.components[i])));
        }
        return vec(...components.map(c => c.sub(other)));
    }
    ans.mul = (other) => {
        if (components?.length === other?.components?.length) {
            return vec(...components.map((c, i) => c.mul(other.components[i])));
        }
        return vec(...components.map(c => c.mul(other)));
    };
    ans.div = (denominator) => {
        if (components?.length === denominator?.components?.length) {
            return vec(...components.map((c, i) => c.div(denominator.components[i])));
        }
        return vec(...components.map(c => c.div(denominator)));
    };
    ans.prod = (other) => {
        if (other.type === TYPES.covector) return _tensor_contraction(ans, other);
        if (other.type === TYPES.vector) return _tensor_outer(ans, other);
        return vec(...components.map(c => c.prod(other)));
    };
    ans.transpose = () => {
        return covec(...components);
    };
    ans.dot = (otherVec) => {
        return ans.transpose().prod(otherVec);
    }
    ans.map = (fn) => {
        const newComponents = components.map(c => fn(c));
        return vec(...newComponents);
    }
    ans.flatMap = (fn) => {
        const newComponents = components.flatMap(c => fn(c).components);
        return vec(...newComponents);
    }


    ans.flat = () => {
        const flatComponents = components.map(c => c.flat());
        return vec(...flatComponents);
    }
    ans.simplify = () => {
        const simplifiedComponents = components.map(c => c.simplify());
        const result = vec(...simplifiedComponents);
        result.vars = ans.vars;
        return result;
    };

    ans.pullback = () => {
        if (ans._pullback != null) return ans._pullback;
        const components = ans.components.map(c => c.pullback());
        ans._pullback = covec(...components);
        return ans._pullback;
    }
    ans.derivative = () => {
        return derivative(ans);
    }
    ans.eval = (variableValues) => {
        return vec(...components.map(c => c.eval(variableValues)));
    }

    ans.toString = () => `vec(${components.map(c => c.toString()).join(", ")})`;
    ans.toVisual = () => ({ type: "latex", value: `\\begin{pmatrix}${components.map(c => c.toVisual().value).join(" \\\\ ")}\\end{pmatrix}` });
    ans.equals = (other) => {
        if (other?.type !== TYPES.vector || other.components.length !== components.length) {
            return false;
        }
        for (let i = 0; i < components.length; i++) {
            if (!components[i].equals(other.components[i])) {
                return false;
            }
        }
        return true;
    }
    return ans;
}

// =============================================================================
// Unary functions
// =============================================================================

function singleArgFunc({ name }, arg) {
    const ans = { type: name, value: arg };
    ans.children = [arg];
    ans.vars = arg.vars;

    ans.add = (other) => add(ans, other);
    ans.sub = (other) => sub(ans, other);
    ans.mul = (other) => mul(ans, other);
    ans.prod = ans.mul;
    ans.div = (denominator) => div(ans, denominator);

    ans.flat = () => {
        return ans; // default implementation.
    };
    ans.simplify = () => {
        return ans; // default implementation.
    };

    ans.pullback = () => {
        throw new Error(`pullback not implemented for ${name}`);
    };
    ans.derivative = () => {
        return derivative(ans);
    };

    ans.toString = () => `${name}(${arg.toString()})`;
    ans.toVisual = () => ({ type: "latex", value: `${name}(${arg.toVisual().value})` });
    ans.equals = (other) => {
        if (other?.type !== name) return false;
        if (!arg.equals(other.value)) return false;
        return true;
    };

    return ans;
}

function exp(value) {
    const ans = singleArgFunc({ name: TYPES.exp }, value);

    if (isLiteralReal(value, 0)) {
        return real(1);
    }

    ans.flat = () => {
        const flat = exp(value.flat());
        const hash = hashAtomic(flat);
        const atomicVarStr = `__atomic__${hash}`;
        return poly(new Map([[atomicVarStr, real(1)]]), flat.vars, new Map([[atomicVarStr, flat]]));
    };

    ans.simplify = () => {
        return ans.flat();
    };

    ans.pullback = () => {
        if (ans._pullback != null) return ans._pullback;
        // d(e^value)/d(value) = e^value
        ans._pullback = covec(ans);
        return ans._pullback;
    };
    ans.eval = (variableValues) => {
        const evaluatedValue = value.eval(variableValues);
        return extractReal(evaluatedValue)
            .map((realValue) => real(Math.exp(realValue.value))
            ).orElse(() => {
                return exp(evaluatedValue);
            });
    }

    ans.toVisual = () => ({ type: "latex", value: `e^{${value.toVisual().value}}` });

    return ans;
}

function log(value) {
    const ans = singleArgFunc({ name: TYPES.log }, value);

    if (isLiteralReal(value, 1)) {
        return real(0);
    }

    ans.flat = () => {
        const flat = log(value.flat());
        const hash = hashAtomic(flat);
        const atomicVarStr = `__atomic__${hash}`;
        return poly(new Map([[atomicVarStr, real(1)]]), flat.vars, new Map([[atomicVarStr, flat]]));
    };

    ans.simplify = () => {
        return ans.flat();
    };

    ans.pullback = () => {
        if (ans._pullback != null) return ans._pullback;
        // d(log(value))/d(value) = 1/value
        ans._pullback = covec(div(real(1), value));
        return ans._pullback;
    };
    ans.eval = (variableValues) => {
        const evaluatedValue = value.eval(variableValues);
        return extractReal(evaluatedValue)
            .map((realValue) => real(Math.log(realValue.value))
            ).orElse(() => {
                return log(evaluatedValue);
            });
    }

    ans.toVisual = () => ({ type: "latex", value: `\\log(${value.toVisual().value})` });

    return ans;
}

function trigFunc({ name, mathFunc, pullback }, value) {
    const ans = singleArgFunc({ name }, value);

    if (isLiteralReal(value, 0)) {
        return real(mathFunc(0));
    }

    ans.flat = () => {
        const flat = trigFunc({ name, mathFunc, pullback }, value.flat());
        const hash = hashAtomic(flat);
        const atomicVarStr = `__atomic__${hash}`;
        return poly(new Map([[atomicVarStr, real(1)]]), flat.vars, new Map([[atomicVarStr, flat]]));
    };

    ans.simplify = () => ans.flat();

    ans.pullback = () => {
        if (ans._pullback != null) return ans._pullback;
        ans._pullback = covec(pullback(value));
        return ans._pullback;
    };
    ans.eval = (variableValues) => {
        const evaluatedValue = value.eval(variableValues);
        return extractReal(evaluatedValue)
            .map(realValue => real(mathFunc(realValue.value)))
            .orElse(() => trigFunc({ name, mathFunc, pullback }, evaluatedValue));
    };

    ans.toVisual = () => ({ type: "latex", value: `\\${name}(${value.toVisual().value})` });
    return ans;
}

function cos(value) {
    return trigFunc({
        name: TYPES.cos,
        mathFunc: Math.cos,
        pullback: input => mul(real(-1), sin(input)),
    }, value);
}

function sin(value) {
    return trigFunc({
        name: TYPES.sin,
        mathFunc: Math.sin,
        pullback: cos,
    }, value);
}

function tan(value) {
    return trigFunc({
        name: TYPES.tan,
        mathFunc: Math.tan,
        pullback: input => div(real(1), mul(cos(input), cos(input))),
    }, value);
}

// =============================================================================
// Vector and covector vars
// =============================================================================

function vectorVar(name, dim) {
    if (dim <= 0) {
        throw new Error("Dimension must be a positive integer");
    }
    const components = [];
    for (let i = 0; i < dim; i++) {
        components.push(realVar(`${name}_${i}`));
    }
    return vec(...components);
}

function covectorVar(name, dim) {
    if (dim <= 0) {
        throw new Error("Dimension must be a positive integer");
    }
    const components = [];
    for (let i = 0; i < dim; i++) {
        components.push(realVar(`${name}_${i}`));
    }
    return covec(...components);
}

function matrixVar(name, rows, cols) {
    const components = [];
    for (let i = 0; i < rows; i++) {
        const rowComponents = [];
        for (let j = 0; j < cols; j++) {
            rowComponents.push(realVar(`${name}_{${i}}^{${j}}`));
        }
        components.push(covec(...rowComponents));
    }
    return vec(...components);
}

// =============================================================================
// Differentiation
// =============================================================================

// Reverse-mode differentiation (backpropagation).
// Computes dE/dNode for every node in the computational graph,
// then returns the gradient with respect to the expression's non-parameter variables.
function backward(expression) {
    if (
        expression.type === TYPES.vector ||
        expression.type === TYPES.covector ||
        expression.type === TYPES.complex ||
        expression.type === TYPES.poly ||
        expression.type === TYPES.ratioPoly
    ) {
        return derivative(expression);
    }

    // Collect the computational graph nodes in topological order.
    // DFS postorder visits children before their parents, so leaves/variables
    // appear first. Processing this order in reverse propagates derivatives
    // from the expression back toward the variables.
    const nodes = [];
    const visited = new Set();

    function buildTopo(node) {
        if (visited.has(node)) return;

        visited.add(node);
        node.children.forEach(buildTopo);
        nodes.push(node);
    }

    buildTopo(expression);
    // Flattened expressions hide their variable nodes from the reverse-mode graph.
    if (nodes.some(node => node.type === TYPES.poly || node.type === TYPES.ratioPoly)) {
        return derivative(expression);
    }

    // Initialize dE/dE = 1.
    // derivatives maps each node to its reverse-mode derivative dE/dNode.
    const derivatives = new Map([[expression, real(1)]]);

    // Propagate derivatives backward through the graph
    // in reverse topological order.
    for (let nodeIndex = nodes.length - 1; nodeIndex >= 0; nodeIndex--) {
        const node = nodes[nodeIndex];

        const dEdNode = derivatives.get(node); // dE/dNode
        if (!dEdNode || node.children.length === 0) continue;

        // Covector of local derivatives dNode/dChild_i.
        const pullback = node.pullback();

        node.children.forEach((child, childIndex) => {
            // Apply the chain rule:
            // dE/dChild_i = dE/dNode * dNode/dChild_i.
            const dEdChild = dEdNode.mul(
                pullback.components[childIndex]
            );

            // A child can have multiple parents, so accumulate
            // all contributions to dE/dChild.
            const current = derivatives.get(child);

            derivatives.set(
                child,
                current ? current.add(dEdChild) : dEdChild
            );
        });
    }

    const variables = expression.vars.filter(variable => !variable.isParam);
    const derivativesByName = new Map();
    nodes.forEach(node => {
        if (node.type !== TYPES.realVar || !derivatives.has(node)) return;
        const contribution = derivatives.get(node);
        const current = derivativesByName.get(node.name);
        derivativesByName.set(node.name, current ? current.add(contribution) : contribution);
    });
    const partials = variables.map(variable => derivativesByName.get(variable.name) ?? real(0));
    const result = partials.length === 1
        ? partials[0]
        : covec(...partials);
    result.vars = expression.vars;
    return result;
}


function partial(expression, variable, cache = new Map()) {
    if (cache.has(expression)) {
        return cache.get(expression);
    }
    // variable is not included
    if (!expression.vars.some(x => x.name === variable.name)) {
        return real(0);
    }
    if (expression.type === TYPES.poly || expression.type === TYPES.ratioPoly) {
        return partial(expression.unFlat(), variable, cache);
    }
    // partial of atomics like real and realVar.
    if (expression.children.length === 0) {
        return expression.equals(variable) ? real(1) : real(0);
    }
    const dExprDChildren = expression.pullback();
    const dChildrenDVariable = vec(...expression.children.map(c => partial(c, variable, cache)));
    const result = dExprDChildren.prod(dChildrenDVariable);
    cache.set(expression, result);
    return result;
}

function derivative(expression) {
    if (expression._derivative != null) return expression._derivative;

    if (expression.type === TYPES.covector) {
        expression._derivative = covec(...expression.components.map(c => derivative(c)));
        return expression._derivative;
    }
    if (expression.type === TYPES.vector) {
        expression._derivative = vec(...expression.components.map(c => derivative(c)));
        return expression._derivative;
    }
    // Capture the exact variables BEFORE differentiating collapses them
    const parentVars = [...expression.vars];
    const partials = parentVars.filter(v => !v.isParam).map(v => partial(expression, v));
    let result = partials.length === 1 ? partials[0] : covec(...partials);
    result.vars = parentVars;
    expression._derivative = result;
    return expression._derivative;
}


// =============================================================================
// Compile
// =============================================================================

// compile(expression, { argNames, chunkSize }) returns a JS function x => value.
// x is either an object { [varName]: number } or an array (e.g. Float64Array) where x[i] is the value of argNames[i].
// argNames defaults to the names of expression.vars. Arrays are faster: an object is copied into an array on every call.
// A vector or covector (possibly nested, e.g. a jacobian) returns nested JS arrays, any other expression returns a number.
//
// The generated code is split into chunks of at most `chunkSize` statements: JS engines do not optimize very big functions
// (V8 skips functions above ~60KB of bytecode), so big graphs (e.g. the gradient of a neural network layer) run several times
// faster in chunks.
//
// Example: compile(realVar("x").add(realVar("y"))) generates a single chunk
//   function (x, t, o) {
//     const v0 = x[0] + x[1];
//     o[0] = v0;
//   }
// (x: arguments, t: temporaries shared between chunks, o: outputs) and returns x => run(x)[0], where run converts x to
// an array, runs every chunk in order and returns o.
function compile(expression, { argNames = expression.vars.map(v => v.name), chunkSize = 1000 } = {}) {
    const { statements, shape, outputSize } = compileStatements(expression, argNames);
    const { chunks, sharedSize } = compileChunks(statements, chunkSize);

    const shared = new Float64Array(sharedSize); // temporaries passed between chunks
    const input = new Float64Array(argNames.length); // used when x is an object
    const toArray = x => {
        if (Array.isArray(x) || ArrayBuffer.isView(x)) return x;
        for (let i = 0; i < argNames.length; i++) input[i] = x[argNames[i]];
        return input;
    };
    const run = x => {
        const values = toArray(x);
        const outputs = new Array(outputSize);
        for (let i = 0; i < chunks.length; i++) chunks[i](values, shared, outputs);
        return outputs;
    };

    if (typeof shape === "number") return x => run(x)[0];
    if (shape.every(entry => typeof entry === "number")) return run;
    const rebuild = (entry, outputs) => typeof entry === "number" ? outputs[entry] : entry.map(e => rebuild(e, outputs));
    return x => rebuild(shape, run(x));
}

// Turns an expression into a list of statements, one per distinct node of the graph, children before parents
// (a node shared by several parents is computed once). A statement is { kind, index, parts }:
//   kind "temp":   defines the temporary v<index>;
//   kind "output": writes the outputs array at o[index];
//   parts: pieces of code, strings or references { ref: temp } to other temporaries.
// shape mirrors the nesting of the output vectors, with output indices as leaves (a number for a scalar expression).
const COMPILE_BINARY_OPS = { [TYPES.add]: "+", [TYPES.sub]: "-", [TYPES.mul]: "*", [TYPES.div]: "/" };
const COMPILE_MATH_FNS = { [TYPES.exp]: "exp", [TYPES.log]: "log", [TYPES.cos]: "cos", [TYPES.sin]: "sin", [TYPES.tan]: "tan" };

function compileStatements(expression, argNames) {
    const argIndex = new Map(argNames.map((name, i) => [name, i]));
    const tempIndex = new Map(); // expression node -> index of its temporary
    const statements = [];

    // Returns the code that reads expr's value: a literal, an argument or a reference to a temporary.
    function emit(expr) {
        if (expr.type === TYPES.real) return `(${Number(expr.value).toString()})`;
        if (expr.type === TYPES.realVar) {
            if (!argIndex.has(expr.name)) throw new Error(`Variable ${expr.name} not found in compile variable map`);
            return `x[${argIndex.get(expr.name)}]`;
        }
        if (!tempIndex.has(expr)) {
            const parts = operation(expr); // emits the children first
            const temp = tempIndex.size;
            tempIndex.set(expr, temp);
            statements.push({ kind: "temp", index: temp, parts });
        }
        return { ref: tempIndex.get(expr) };
    }

    const isVector = expr => expr.type === TYPES.vector || expr.type === TYPES.covector;

    // Returns the parts that compute expr from its children.
    function operation(expr) {
        const op = COMPILE_BINARY_OPS[expr.type];
        if (op) return [emit(expr.left), ` ${op} `, emit(expr.right)];
        const fn = COMPILE_MATH_FNS[expr.type];
        if (fn) return [`Math.${fn}(`, emit(expr.value), ")"];
        if (expr.type === TYPES.poly || expr.type === TYPES.ratioPoly) return [emit(expr.unFlat())];
        if (isVector(expr)) throw new Error("compile supports vectors only as outputs, not inside other expressions");
        throw new Error(`Unsupported expression type in compile: ${expr.type}`);
    }

    let outputSize = 0;
    function outputShape(expr) {
        if (isVector(expr)) return expr.components.map(outputShape);
        const parts = [emit(expr)];
        statements.push({ kind: "output", index: outputSize, parts });
        return outputSize++;
    }
    const shape = outputShape(expression);

    return { statements, shape, outputSize };
}

// Splits the statements into functions (x, t, o) => void of at most chunkSize statements each, run in order.
// A temporary is a local const v<temp> of the chunk that defines it; when a later chunk reads it,
// it is also stored in the shared Float64Array t. Outputs are written to o.
function compileChunks(statements, chunkSize) {
    const chunkOf = statementIndex => Math.floor(statementIndex / chunkSize);
    const isRef = part => typeof part !== "string";

    const definingChunk = new Map(); // temp -> chunk that defines it
    statements.forEach(({ kind, index }, i) => { if (kind === "temp") definingChunk.set(index, chunkOf(i)); });

    const sharedSlot = new Map(); // temp read by another chunk -> its index in t
    statements.forEach(({ parts }, i) => parts.forEach(part => {
        const crossesChunks = isRef(part) && definingChunk.get(part.ref) !== chunkOf(i);
        if (crossesChunks && !sharedSlot.has(part.ref)) sharedSlot.set(part.ref, sharedSlot.size);
    }));

    const render = (part, chunk) => {
        if (!isRef(part)) return part;
        return definingChunk.get(part.ref) === chunk ? `v${part.ref}` : `t[${sharedSlot.get(part.ref)}]`;
    };
    const toLine = ({ kind, index, parts }, chunk) => {
        const code = parts.map(part => render(part, chunk)).join("");
        if (kind === "output") return `o[${index}] = ${code};`;
        const line = `const v${index} = ${code};`;
        return sharedSlot.has(index) ? `${line}\nt[${sharedSlot.get(index)}] = v${index};` : line;
    };

    const chunks = [];
    for (let start = 0; start < statements.length; start += chunkSize) {
        const chunk = chunkOf(start);
        const body = statements.slice(start, start + chunkSize).map(statement => toLine(statement, chunk)).join("\n");
        chunks.push(new Function("x", "t", "o", body));
    }
    return { chunks, sharedSize: sharedSlot.size };
}

// =============================================================================
// Public API
// =============================================================================


const Symbolic = {
    real,
    complex,
    realVar,
    vec,
    covec,
    add,
    sub,
    mul,
    div,
    poly,
    exp,
    log,
    cos,
    sin,
    tan,
    derivative,
    backward,
    simplify: (expr) => expr.simplify(),
    vectorVar,
    covectorVar,
    matrixVar,
    TYPES,
    extractReal,
    compile,
};

export { Symbolic };