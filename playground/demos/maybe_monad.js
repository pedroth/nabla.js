Maybe.of(null).orElse(() => "nothing here");

// %%
// 0, "" and false are values, only null and undefined are nothing
[Maybe.of(0).isSome(), Maybe.of("").isSome(), Maybe.of(undefined).isSome()];

// %%
// any step may be missing, without a single if
const users = new HashMap()
    .put("teresa", { address: { city: "Porto" } })
    .put("francis", { address: {} })
    .put("clare", {});
const cityOf = name => users.get(name)
    .map(user => user.address)
    .map(address => address.city)
    .map(city => city.toUpperCase())
    .orElse(() => "no city");
["teresa", "francis", "clare", "augustine"].map(name => name + ": " + cityOf(name)).join("\n");

// %%
// flatMap chains steps that may themselves give nothing
const boss = new HashMap().put("augustine", "clare").put("clare", "teresa");
Maybe.of("augustine")
    .flatMap(name => boss.get(name))
    .flatMap(name => boss.get(name))
    .orElse(() => "no such boss");
