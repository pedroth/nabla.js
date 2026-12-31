import { describe, expect, test } from "bun:test";
import { NeuralNet } from "../src/NeuralNet/index.js";
import { latest, lazy, train } from "./async.js";

const sleep = millis => new Promise(resolve => setTimeout(resolve, millis));

const fakeStatus = () => {
    const log = [];
    return {
        log,
        set: text => log.push(["set", text]),
        busy: async text => { log.push(["busy", text]); },
        error: error => log.push(["error", error.message]),
    };
};

// a load that ends when the test says so
const manualLoad = () => {
    const calls = [];
    const load = key => new Promise((resolve, reject) => calls.push({ key, resolve, reject }));
    return { calls, load };
};

describe("lazy", () => {
    test("computes a key once and shows it again from memory", async () => {
        const shown = [];
        let computations = 0;
        const loader = lazy(key => `${key}${++computations}`, {
            status: fakeStatus(),
            show: value => { shown.push(value); },
        });
        await loader.select("a");
        await loader.select("a");
        expect(computations).toBe(1);
        expect(shown).toEqual(["a1", "a1"]);
    });

    test("shows only the selected key, and keeps the others that started", async () => {
        const shown = [];
        const { calls, load } = manualLoad();
        const loader = lazy(load, { status: fakeStatus(), show: value => { shown.push(value); } });
        const first = loader.select("a");
        await sleep(5);
        const second = loader.select("b");
        await sleep(5);
        calls[0].resolve("A");
        calls[1].resolve("B");
        await Promise.all([first, second]);
        expect(shown).toEqual(["B"]);
        await loader.select("a");
        expect(calls.length).toBe(2);
        expect(shown).toEqual(["B", "A"]);
    });

    test("does not compute a key that is replaced before it starts", async () => {
        const started = [];
        const loader = lazy(key => { started.push(key); }, { status: fakeStatus(), show: () => { } });
        await Promise.all([loader.select("a"), loader.select("b")]);
        expect(started).toEqual(["b"]);
    });

    test("does not start a running key twice", async () => {
        const { calls, load } = manualLoad();
        const loader = lazy(load, { status: fakeStatus(), show: () => { } });
        const first = loader.select("a");
        await sleep(5);
        await loader.select("a");
        expect(calls.length).toBe(1);
        calls[0].resolve("A");
        await first;
    });

    test("reports an error and tries again", async () => {
        const status = fakeStatus();
        let attempts = 0;
        const loader = lazy(() => {
            if (++attempts === 1) throw new Error("boom");
            return "ok";
        }, { status, show: value => value });
        await loader.select("a");
        expect(status.log.at(-1)).toEqual(["error", "boom"]);
        await loader.select("a");
        expect(status.log.at(-1)).toEqual(["set", "ok"]);
    });

    test("prepares once, and again after a failure", async () => {
        let preparations = 0;
        const loader = lazy(key => key, {
            status: fakeStatus(),
            show: () => { },
            prepare: () => { if (++preparations === 1) throw new Error("offline"); },
        });
        await loader.select("a");
        await loader.select("a");
        await loader.select("b");
        expect(preparations).toBe(2);
    });
});

describe("lazy options", () => {
    test("cancel drops the computation of the other keys, and starts it again when selected", async () => {
        const shown = [];
        const calls = [];
        const loader = lazy((key, progress, check) => new Promise((resolve, reject) => calls.push(() => {
            try {
                check();
                resolve(key);
            } catch (error) {
                reject(error);
            }
        })), { status: fakeStatus(), show: value => { shown.push(value); }, cancel: true });
        const first = loader.select("a");
        await sleep(5);
        const second = loader.select("b");
        await sleep(5);
        const third = loader.select("a");
        await sleep(5);
        expect(calls.length).toBe(3);
        calls.forEach(end => end());
        await Promise.all([first, second, third]);
        expect(shown).toEqual(["a"]);
    });

    test("takes array keys", async () => {
        let computations = 0;
        const shown = [];
        const loader = lazy(([a, b]) => `${a}-${b}-${++computations}`, {
            status: fakeStatus(),
            show: value => { shown.push(value); },
        });
        await loader.select(["x", "y"]);
        await loader.select(["x", "y"]);
        expect(shown).toEqual(["x-y-1", "x-y-1"]);
    });

    test("get, refresh and reload", async () => {
        let computations = 0;
        const shown = [];
        const loader = lazy(() => ++computations, { status: fakeStatus(), show: value => { shown.push(value); } });
        loader.refresh(); // nothing selected yet
        expect(await loader.get("a")).toBe(1);
        expect(shown).toEqual([]);
        await loader.select("a");
        loader.refresh();
        await loader.reload("a");
        loader.set("b", 10);
        await loader.select("b");
        expect(shown).toEqual([1, 1, 2, 10]);
    });
});

describe("latest", () => {
    test("runs only the last of quick calls", async () => {
        const status = fakeStatus();
        const ran = [];
        const task = latest((check, x) => { ran.push(x); return `done ${x}`; }, { status, delay: 5 });
        task(1);
        task(2);
        await sleep(20);
        expect(ran).toEqual([2]);
        expect(status.log).toEqual([["set", "done 2"]]);
    });

    test("stops a running task without reporting it", async () => {
        const status = fakeStatus();
        const finished = [];
        const task = latest(async (check, x) => {
            await sleep(20);
            check();
            finished.push(x);
        }, { status, delay: 1 });
        task(1);
        await sleep(10);
        task(2);
        await sleep(50);
        expect(finished).toEqual([2]);
        expect(status.log).toEqual([]);
    });

    test("reports the error of the last run", async () => {
        const status = fakeStatus();
        latest(() => { throw new Error("boom"); }, { status, delay: 1 })();
        await sleep(15);
        expect(status.log).toEqual([["error", "boom"]]);
    });
});

describe("train", () => {
    const network = () => NeuralNet.builder().input(1).layer(1, NeuralNet.ACTIVATIONS.linear).build();
    const X = [0, 0.5, 1];
    const Y = [1, 2, 3];

    test("leaves the trained weights in the network and reports the progress", async () => {
        const nn = network();
        const texts = [];
        const theta = await train(X, Y, nn, { label: "Fit", epochs: 3, continuationEvery: 1, progress: text => texts.push(text) });
        expect(nn.weightsMap).toEqual(theta);
        expect(texts.length).toBe(3);
        expect(texts[0]).toStartWith("Fit: 1/3 (mini-batch loss ");
    });

    test("does not wait for the progress", async () => {
        await train(X, Y, network(), { epochs: 2, continuationEvery: 1, progress: () => new Promise(() => { }) });
    });

    test("stops when check throws", async () => {
        let steps = 0;
        const run = train(X, Y, network(), {
            epochs: 10,
            continuationEvery: 1,
            check: () => { if (steps === 2) throw new Error("stop"); },
            onStep: () => { steps++; },
        });
        await expect(run).rejects.toThrow("stop");
        expect(steps).toBe(2);
    });

    test("rejects data that does not give finite values", async () => {
        await expect(train(X, [NaN, NaN, NaN], network(), { epochs: 2 })).rejects.toThrow("finite");
    });
});
