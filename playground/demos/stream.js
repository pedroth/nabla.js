// infinite lists: elements are computed only when asked for
Stream.range(1).map(x => x * x).filter(x => x % 2 === 1).take(8);

// %%
const fibonacci = (a, b) => new Stream(a, () => fibonacci(b, a + b));
fibonacci(0, 1).take(15);

// %%
// twin primes: the primes zipped with their own tail
const primes = Stream.primes();
primes.zip(primes.tail()).filter(pair => pair.right() - pair.left() === 2).take(8);

// %%
// Newton's method: an endless stream of better approximations of the square root of 2
const iterate = (x, next) => new Stream(x, () => iterate(next(x), next));
iterate(1, x => (x + 2 / x) / 2).take(6).toArray().join("\n");

// %%
// Collatz: halve if even, else triple and add one, until reaching 1
const collatz = n => new Stream(n, () => n === 1 ? new Stream() : collatz(n % 2 === 0 ? n / 2 : 3 * n + 1));
collatz(27).take(20);
