[Either.left(1).map(x => x + 1), Either.right(1).map(x => x + 1)];

// %%
const parseIntE = s => {
    const n = Number(s);
    return isNaN(n) ? Either.left("Not a number") : Either.right(Math.trunc(n));
};
const reciprocal = x => x === 0 ? Either.left("Division by zero") : Either.right(1.0 / x);
parseIntE("5").flatMap(reciprocal);

// %%
parseIntE("0").flatMap(reciprocal).orRight(() => 0);

// %%
// validation: the first error stops the chain
const require = (test, message) => value => test(value) ? Either.right(value) : Either.left(message);
const checkAge = text => parseIntE(text)
    .flatMap(require(age => age >= 0, "Age cannot be negative"))
    .flatMap(require(age => age >= 18, "Too young"));
["42", "7", "-1", "abc"].map(text => text + " -> " + checkAge(text)).join("\n");

// %%
// split a batch into the good and the bad rows
const results = ["30", "x", "55", "12"].map(checkAge);
const accepted = results.filter(r => r.isRight()).map(r => r.orRight());
const rejected = results.filter(r => r.isLeft()).map(r => r.orLeft());
["accepted: " + accepted.join(", "), "rejected: " + rejected.join(", ")].join("\n");
