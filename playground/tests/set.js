// repeated elements are kept once
NSet.of(1, 2, 2, 3, 3);

// %%
// friends of friends
const teresa = NSet.of("francis", "clare", "augustine");
const cecilia = NSet.of("clare", "augustine", "benedict");
["in common: " + teresa.intersection(cecilia), "everyone: " + teresa.union(cecilia), "only teresa: " + teresa.filter(x => !cecilia.contains(x))].join("\n");

// %%
// Jaccard similarity: shared words over all words
const wordsOf = sentence => NSet.fromArray(sentence.split(" "));
const similarity = (a, b) => wordsOf(a).intersection(wordsOf(b)).size() / wordsOf(a).union(wordsOf(b)).size();
[similarity("the cat sat on the mat", "the cat sat on the hat"), similarity("the cat sat", "a dog ran")];

// %%
// every possible pizza: all the subsets of the toppings
const toppings = NSet.of("basil", "ham", "olives");
NSet.powerSet(toppings).toArray().map(pizza => "tomato " + pizza).join("\n");
