Try.success(42).map(x => x + 1).orCatch();

// %%
// turns code that throws into a value
const attempt = f => {
    try {
        return Try.success(f());
    } catch (error) {
        return Try.fail(error.message);
    }
};
const parse = text => attempt(() => JSON.parse(text));
parse('{"port": 8080}').map(config => config.port).orCatch(() => 3000);

// %%
// a broken input takes the fallback, map is skipped
parse("{port: oops").map(config => config.port).orCatch(() => 3000);

// %%
// failMap recovers from a failure and goes on
parse("8080;9090")
    .failMap(() => attempt(() => JSON.parse("[" + "8080;9090".replace(";", ",") + "]")))
    .map(ports => "ports: " + ports.join(" and "))
    .orCatch(error => "Error: " + error);

// %%
// flatMap chains steps that can each fail
const sqrt = x => x < 0 ? Try.fail("no real square root of " + x) : Try.success(Math.sqrt(x));
["16", "-4", "four"]
    .map(text => text + " -> " + parse(text).flatMap(sqrt).orCatch(error => "failed, " + error))
    .join("\n");
