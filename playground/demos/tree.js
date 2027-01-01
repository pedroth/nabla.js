new Tree().put(5, "five").put(2, "two").put(8, "eight").get(2).orElse();

// %%
// entries come out sorted by key, however they were put in
function highestFirst(a, b) {
    return b - a;
}
const board = new Tree(highestFirst);
board.put(720, "Teresa");
board.put(450, "Francis");
board.put(910, "Clare");
board.put(680, "Augustine");
board.put(830, "Cecilia");
const ranking = [];
for (const entry of board.getEntries().toArray()) {
    ranking.push(entry.right() + " " + entry.left());
}
ranking.join("\n");

// %%
// a dictionary kept in order gives autocomplete
function alphabetical(a, b) {
    return a.localeCompare(b);
}
const words = new Tree(alphabetical);
for (const word of "car cat cart dog carbon door cargo apple".split(" ")) {
    words.put(word, word.length);
}
const matches = [];
for (const entry of words.getEntries().toArray()) {
    if (entry.left().startsWith("car")) matches.push(entry.left());
}
matches;

// %%
// random balancing: sorted insertions still give a shallow tree
const big = new Tree();
for (let i = 0; i < 1023; i++) big.put(i, i);
function depth(node) {
    if (node === null) return 0;
    return 1 + Math.max(depth(node.left), depth(node.right));
}
"size: " + big.size() + ", depth: " + depth(big.root) + " (a naive search tree would have depth 1023)";
