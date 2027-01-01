export async function svg(url, style = "") {
    const data = await fetch(url);
    let svgText = await data.text();
    if (style) {
        svgText = svgText.replace('<svg', `<svg style="${style}"`);
    }
    return svgText;
}

export function debounce(lambda, debounceTimeInMillis = 500) {
    let timerId;
    return function (...vars) {
        if (timerId) {
            clearTimeout(timerId);
        }
        timerId = setTimeout(() => {
            lambda(...vars);
        }, debounceTimeInMillis);
        return true;
    };
}

export const NablaStorage = (() => {
    const namespace = "nabla.js";
    return {
        getItem: key => {
            const ls = localStorage.getItem(namespace);
            return !ls ? ls : JSON.parse(ls)[key];
        },
        setItem: (key, value) => {
            const ls = JSON.parse(localStorage.getItem(namespace)) || {};
            ls[key] = value;
            localStorage.setItem(namespace, JSON.stringify(ls));
            return this;
        }
    };
})();

// A demo is a .js file, its cells are separated by lines that are exactly `// %%`.
export function parseCells(source) {
    return source
        .replace(/\r\n/g, "\n")
        .split(/^\/\/ %%[ \t]*$/m)
        .map(cell => cell.replace(/^\n+/, "").trimEnd());
}

export function useState(defaultState) {
    let state = defaultState;
    let onChangeLambda = [];
    const onChange = lambda => {
        onChangeLambda.push(lambda);
    }
    const setState = lambda => {
        const newPartialState = lambda(state);
        state = { ...state, ...newPartialState };
        onChangeLambda.forEach(func => {
            func(state)
        });
    }

    const getState = () => state;

    return [getState, setState, onChange];
}

const isGithub = window.location.host === "pedroth.github.io";
export const SOURCE = isGithub ? "/nabla.js" : "";