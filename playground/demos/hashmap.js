const ages = new HashMap().put("teresa", 31).put("francis", 25);
[ages.get("teresa").orElse(), ages.get("jude").orElse(() => "unknown"), ages.has("francis")];

// %%
// anagrams share the same sorted letters
const anagrams = new HashMap();
"listen stop silent pots enlist tops cat act".split(" ").forEach(word => {
    const key = [...word].sort().join("");
    anagrams.put(key, anagrams.get(key).orElse(() => []).concat(word));
});
anagrams.getEntries().map(entry => entry.right().join(" = ")).join("\n");

// %%
// memoization: each Fibonacci number is computed only once
const memo = new HashMap();
const fibonacci = n => memo.get(n).orElse(() => {
    const value = n < 2 ? BigInt(n) : fibonacci(n - 1) + fibonacci(n - 2);
    memo.put(n, value);
    return value;
});
"fibonacci(90) = " + fibonacci(90) + ", values stored: " + memo.size();

// %%
// the 10 most common words of the New Testament, leaving out the everyday ones
const testament = await IO.loadText("/assets/new_testament.txt");
const frequency = new HashMap();
testament.toLowerCase().match(/[a-z]+/g)
    .forEach(word => frequency.put(word, frequency.get(word).orElse(() => 0) + 1));
// words to skip: they are everywhere and say little about the text ("s" is left over from "lord's")
const common = NSet.fromArray(`a an the and or but nor if then than so as because of to in on at by for from with without into unto
upon out up down over under about after before against among through between i me my we us our you your he him his she her
it its they them their thou thee thy thine ye who whom whose which what that this these those there here is am are was were
be been being have has had hath do does did doth done shall will should would may might can could must let not no all any
some one also when where how why now even yet again more most other such same own very only said saith say saying came come
went go s`.split(/\s+/));
frequency.getEntries()
    .filter(entry => !common.contains(entry.left()))
    .sort((a, b) => b.right() - a.right())
    .slice(0, 10)
    .map(entry => entry.left() + ": " + entry.right())
    .join("\n");
