Pair.of(1, 2).mapLeft(x => x * 10);

// %%
[Pair.of("hello", "world").left(), Pair.of("hello", "world").right()];

// %%
// minimum and maximum in one pass
const range = [7, 2, 9, 4, 11, 3].reduce(
    (best, x) => Pair.of(Math.min(best.left(), x), Math.max(best.right(), x)),
    Pair.of(Infinity, -Infinity)
);
range;

// %%
// average, carrying the sum and the count together
[7, 2, 9, 4, 11, 3]
    .reduce((acc, x) => Pair.of(acc.left() + x, acc.right() + 1), Pair.of(0, 0))
    .fold(0, (sum, count) => sum / count);

// %%
// Fibonacci: each step turns (a, b) into (b, a + b)
let step = Pair.of(0, 1);
for (let i = 0; i < 20; i++) step = Pair.of(step.right(), step.left() + step.right());
step;
