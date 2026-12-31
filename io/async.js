// Async plumbing of the demos: what to compute when the UI changes, which result to show, and training a network.
// `lazy` and `latest` report to a status line, see IO.status.
import { DataScience } from "../src/DataScience/index.js";

// lets the browser handle events and paint
const pause = () => new Promise(resolve => setTimeout(resolve));

/**
 * Computes a value the first time its key is selected, keeps it, and shows it while the key is the selected one.
 * By default a computation that already started goes on when another key is selected, so it is ready when selected
 * again. A key is a string, or an array such as `[mesh, method]`.
 * @param {(key: *, progress: (text: string) => Promise, check: () => void) => *} load - Computes the value of a
 * key, it can be async. `progress(text)` shows the text while the key is selected, await it before a long synchronous
 * computation. With `cancel`, `check()` throws when the computation is no longer wanted, call it in training callbacks.
 * @param {object} options
 * @param {object} options.status - Status line.
 * @param {(value: *, key: *) => (string|void)} options.show - Shows a value, the text it returns goes to the status
 * line. Otherwise it must set the status line itself.
 * @param {(key: *) => void} [options.hide] - Called when the selected key has no value yet.
 * @param {(key: *) => string} [options.message] - Status while the value of a key is computed.
 * @param {(progress: (text: string) => Promise) => *} [options.prepare] - Work shared by all the keys, done once
 * before the first computation. It runs again if it fails.
 * @param {boolean} [options.cancel=false] - Selecting a key drops the computations of the others.
 * @returns {object} With:
 * - `select(key)`: shows the value of the key, computing it if needed.
 * - `get(key)`: resolves to the value of the key without showing it, for what is needed to build the UI. Errors throw.
 * - `refresh()`: shows the selected value again, if there is one. For what `show` reads besides the value.
 * - `reload(key)`: computes the value of the key again and shows it.
 * - `set(key, value)`: keeps a value computed elsewhere, so it is not computed again.
 */
export function lazy(load, { status, show, hide, message = key => `Loading ${key}...`, prepare, cancel = false }) {
    const values = new Map();
    const running = new Map(); // id of a key -> its computation
    let selected; // {id, key}
    let preparation;
    const idOf = key => JSON.stringify(key);

    const display = () => {
        try {
            const text = show(values.get(selected.id), selected.key);
            if (typeof text === "string") status.set(text);
        } catch (error) {
            status.error(error);
        }
    };
    const prepareOnce = () => {
        preparation ??= Promise.resolve(prepare?.(text => status.busy(text))).catch(error => {
            preparation = undefined;
            throw error;
        });
        return preparation;
    };

    const select = async key => {
        const id = idOf(key);
        selected = { id, key };
        if (cancel) [...running.keys()].filter(other => other !== id).forEach(other => running.delete(other));
        if (values.has(id)) return display();
        hide?.(key);
        if (running.has(id)) return void status.busy(running.get(id).text);
        const computation = {};
        running.set(id, computation);
        const wanted = () => running.get(id) === computation;
        const check = () => {
            if (!wanted()) throw new Error("Replaced by another selection");
        };
        const progress = text => {
            computation.text = text;
            return wanted() && selected.id === id ? status.busy(text) : pause();
        };
        try {
            await progress(message(key));
            if (prepare) {
                await prepareOnce();
                await progress(message(key));
            }
            if (selected.id !== id) return; // not started, nothing is lost
            const value = await load(key, progress, check);
            check();
            values.set(id, value);
            if (selected.id === id) display();
        } catch (error) {
            if (!wanted()) return;
            if (selected.id === id) status.error(error);
            else console.error(error); // selecting it again tries again
        } finally {
            if (wanted()) running.delete(id);
        }
    };

    const get = async key => {
        const id = idOf(key);
        if (!values.has(id)) {
            await prepareOnce();
            values.set(id, await load(key, pause, () => { }));
        }
        return values.get(id);
    };
    const refresh = () => {
        if (selected && values.has(selected.id)) display();
    };
    const reload = key => {
        values.delete(idOf(key));
        return select(key);
    };

    const set = (key, value) => { values.set(idOf(key), value); };

    return { select, get, refresh, reload, set };
}

/**
 * Debounced task where only the last call counts: a new call makes `check` throw in the previous run, which stops it.
 * @param {(check: () => void, ...args: any[]) => *} task - Call `check()` after each await, and in training callbacks.
 * The text it returns goes to the status line.
 * @param {object} options
 * @param {object} options.status - Status line, it shows the errors of the last run.
 * @param {number} [options.delay=150] - Quiet time in milliseconds before the task starts.
 * @returns {(...args: any[]) => void} Function that schedules the task.
 */
export function latest(task, { status, delay = 150 }) {
    let lastRun = 0;
    let timer;
    return (...args) => {
        const run = ++lastRun;
        const check = () => {
            if (run !== lastRun) throw new Error("Replaced by a newer run");
        };
        clearTimeout(timer);
        timer = setTimeout(async () => {
            try {
                const text = await task(check, ...args);
                if (run === lastRun && typeof text === "string") status.set(text);
            } catch (error) {
                if (run === lastRun) status.error(error);
            }
        }, delay);
    };
}

/**
 * Fits a neural network with `DataScience.fitDataAsync`, keeping its weights up to date while it trains.
 * @param {Array} X - Inputs.
 * @param {Array} Y - Targets.
 * @param {object} network - A `NeuralNet`, it ends with the trained weights.
 * @param {object} options - The options of `fitDataAsync` (epochs, batch, optimizer, continuationEvery), and:
 * @param {string} [options.label="Training"] - Start of the progress text.
 * @param {(text: string) => *} [options.progress] - Shows the progress text. The training does not wait for it.
 * @param {(step: {epoch: number, loss: number, epochs: number}) => string} [options.describe] - Progress text of a
 * step, instead of the default one.
 * @param {() => void} [options.check] - Throws to stop the training.
 * @param {() => void} [options.onStep] - Called at each step, the network already has the latest weights.
 * @returns {Promise<object>} The trained weights.
 */
export async function train(X, Y, network, { label = "Training", progress, describe, check = () => { }, onStep, ...options }) {
    const { epochs = 2000 } = options;
    const message = describe ?? (({ epoch, loss }) => `${label}: ${epoch + 1}/${epochs} (mini-batch loss ${loss.toFixed(3)})`);
    const { theta } = await DataScience.fitDataAsync(X, Y, network.model, {
        ...options,
        epochs,
        continuationFn: step => {
            check();
            network.setWeights(step.theta);
            onStep?.();
            progress?.(message({ ...step, epochs }));
        },
    });
    check();
    if (Object.values(theta).some(value => !Number.isFinite(value))) {
        throw new Error("Training produced non-finite weights");
    }
    network.setWeights(theta);
    return theta;
}
