Tuple.of(1, 2, 3).add(4);

// %%
// vectors: add and dot product
const u = Tuple.of(1, 2, 3);
const v = Tuple.of(4, 5, 6);
const added = u.zip(v).map(pair => pair.left() + pair.right());
const dot = u.zip(v).fold(0, (total, pair) => total + pair.left() * pair.right());
["u + v = " + added, "u . v = " + dot].join("\n");

// %%
// blend two colors, from orange to blue
const orange = Tuple.of(255, 140, 0);
const blue = Tuple.of(0, 90, 255);
const blend = t => orange.zip(blue).map(pair => Math.round((1 - t) * pair.left() + t * pair.right()));
[0, 0.25, 0.5, 0.75, 1].map(t => "t = " + t + "  rgb" + blend(t)).join("\n");
