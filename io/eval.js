
import * as nabla from "../src/index.js";
import { parse, render } from "https://cdn.jsdelivr.net/npm/nabladown.js/dist/web/index.js";
import DOM from "./DomBuilder.js";

function returnLastExpression(code) {
    const lines = code.trimEnd().split("\n");
    let i = lines.length - 1;
    // Walk back past empty lines
    while (i >= 0 && lines[i].trim() === "") i--;
    if (i < 0) return code;
    // Walk back past method chain continuation lines
    while (i > 0 && lines[i].trim().startsWith(".")) i--;
    const last = lines[i].trim();
    const noReturn = ["return ", "if ", "for ", "while ", "do ", "switch ",
        "try ", "throw ", "const ", "let ", "var ", "function ", "class ", "{", "}"];
    if (!noReturn.some(p => last.startsWith(p))) {
        lines[i] = "return " + lines[i];
    }
    return lines.join("\n");
}

export async function codeEval(code) {
    const declarations = Object.entries(nabla)
        .map(([name]) => `var ${name} = nabla["${name}"];`)
        .join("\n");
    // Wrap object destructuring assignment statements in parens to avoid SyntaxError
    // e.g.  {a, b} = expr  →  ({a, b} = expr)
    code = code.split('\n').map(line => {
        if (/^\s*\{[^{}]*\}\s*=(?!=)/.test(line)) {
            const indent = line.match(/^\s*/)[0];
            return indent + '(' + line.trimStart() + ')';
        }
        return line;
    }).join('\n');
    code = `(async () => {
    var IO = await import("./io.js");
    IO = IO.default;
    ${declarations}
    ${returnLastExpression(code)}
    })()`;
    let evaluation;
    try {
        evaluation = await eval(code);
    } catch (e) {
        evaluation = e.message;
    }
    return serializeEvaluation(evaluation);
}

function renderMaps(map) {
    const entries = Array.from(map.entries());
    const renderedEntries = entries.map(([key, value]) => {
        const renderedValue = (typeof value?.toVisual === "function")
            ? renderType(value.toVisual())
            : String(value);
        return `${key}: ${renderedValue}`;
    });
    return `{ ${renderedEntries.join(", ")} }`;
}

export function serializeEvaluation(evaluation) {
    if (evaluation instanceof Map) return renderMaps(evaluation);
    if (Array.isArray(evaluation)) return formatArray(evaluation);
    if (typeof evaluation !== "object") return String(evaluation);
    if (typeof evaluation?.toVisual === "function") {
        const visual = evaluation.toVisual();
        return renderType(visual);
    }
    return evaluation.toString();
}

function formatArray(array) {
    const formatValue = value => Array.isArray(value)
        ? `(${value.map(formatValue).join(",")})`
        : String(value);
    return array.map(formatValue).join(", ");
}

const renderHandlers = {
    latex: (value) => render(parse(`$${value}$\n`)),
    canvas: async (value) => {
        const canvas = await value();
        if (canvas?.DOM) return canvas.DOM;
        if (typeof canvas?.toVisual === "function") return renderType(canvas.toVisual());
        return canvas;
    },
    canvases: async (value) => {
        const container = document.createElement("div");
        container.className = "canvas-output";
        container.append(...(await value()).map(canvas => canvas.DOM));
        return container;
    },
    ui: async (value) => {
        const container = DOM.of("div").addClass("ui-output");
        for (const control of value()) {
            container.appendChild(await renderControl(control));
        }
        return container.build();
    },
};

async function renderControl(control) {
    if (control.type === "canvas") {
        return renderHandlers.canvas(control.value);
    }
    if (control.type === "button") {
        const options = control.value();
        const button = DOM.of("button")
            .addClass("ui-button")
            .inner(options.title ?? "Button")
            .event("click", () => options.onClick?.());
        return button.build();
    }
    if (control.type === "toggle") {
        const options = control.value();
        const labels = [options.left ?? "", options.right ?? ""].map(text => DOM.of("span").addClass("ui-toggle-label").inner(text));
        const highlight = checked => labels.forEach((label, i) => label.map(element => element.classList.toggle("active", checked === (i === 1))));
        const checkbox = DOM.of("input")
            .attr("type", "checkbox")
            .attr("role", "switch")
            .attr("aria-label", options.title ?? `${options.left ?? ""} / ${options.right ?? ""}`)
            .addClass("ui-toggle-input")
            .map(element => { element.checked = Boolean(options.value); })
            .event("change", event => {
                highlight(event.target.checked);
                options.onChange?.(event.target.checked);
            });
        highlight(Boolean(options.value));
        return DOM.of("label")
            .addClass("ui-toggle")
            .appendChild(labels[0], checkbox, DOM.of("span").addClass("ui-toggle-track"), labels[1])
            .build();
    }
    if (control.type === "group") {
        const group = DOM.of("div").addClass("ui-group");
        for (const childControl of control.value()) {
            group.appendChild(await renderControl(childControl));
        }
        return group.build();
    }
    if (control.type === "select") {
        const options = control.value();
        const choices = options.options ?? [];
        const title = DOM.of("span").inner(options.title ?? "");
        const select = DOM.of("select")
            .addClass("ui-select")
            .appendChild(...choices.map(choice => DOM.of("option").attr("value", choice).inner(choice)))
            .map(element => { if (options.value != null) element.value = options.value; })
            .event("change", event => options.onChange?.(event.target.value));
        return DOM.of("div").addClass("ui-select-control").appendChild(title, select).build();
    }
    if (control.type === "slider") {
        const options = control.value();
        const controlRow = DOM.of("div").addClass("ui-slider-control");
        const title = DOM.of("span").inner(options.title ?? "");
        const value = DOM.of("span").addClass("ui-slider-value");
        // decimals from the order of magnitude of the step (0.0001 gives 4), at least 2; a computed step such as
        // max / 100 has no short decimal form, so its exact digits are not used
        const step = Number(options.step ?? 0.01);
        const stepDecimals = step > 0 ? Math.ceil(-Math.log10(step) - 1e-9) : 2;
        const formatValue = value => Number(value).toFixed(Math.min(20, Math.max(2, stepDecimals)));
        const slider = DOM.of("input")
            .attr("type", "range")
            .attr("min", options.min ?? 0)
            .attr("max", options.max ?? 1)
            .attr("step", options.step ?? 0.01)
            .event("input", event => {
                value.inner(formatValue(event.target.value));
                options.onChange?.(Number(event.target.value));
            });
        if (options.value != null) slider.attr("value", options.value);
        value.inner(formatValue(slider.build().value));
        controlRow.appendChild(title, slider, value);
        return controlRow.build();
    }
    return document.createComment(`unknown ui control type: ${control.type}`);
}

function renderType(visualObj) {
    const handler = renderHandlers[visualObj.type];
    if (handler) return handler(visualObj.value);
    return String(visualObj.value);
}