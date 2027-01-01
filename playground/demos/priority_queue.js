// the smallest element is always the next one out
PQueue.ofArray([5, 3, 8, 1, 9, 2]).peek();

// %%
const q = PQueue.ofArray([5, 3, 8, 1, 9, 2], (a, b) => b - a); // reversed: largest first
const sorted = [];
while (q.size() > 0) sorted.push(q.pop());
sorted;

// %%
// emergency room: the most urgent patient goes first, not the one who arrived first
const room = new PQueue((a, b) => b.urgency - a.urgency);
room.push({ name: "Teresa", urgency: 2 });
room.push({ name: "Francis", urgency: 5 });
room.push({ name: "Clare", urgency: 1 });
room.push({ name: "Augustine", urgency: 4 });
const order = [];
while (room.size() > 0) order.push(room.pop().name);
order.join(" -> ");

// %%
// Huffman coding: join the two rarest groups until one is left, frequent letters end up with shorter codes
const counts = {};
for (const c of "abracadabra") counts[c] = (counts[c] ?? 0) + 1;
const groups = PQueue.ofArray(
    Object.entries(counts).map(([char, count]) => ({ count, codes: { [char]: "" } })),
    (a, b) => a.count - b.count
);
const prefix = (bit, codes) => Object.fromEntries(Object.entries(codes).map(([c, code]) => [c, bit + code]));
while (groups.size() > 1) {
    const a = groups.pop(), b = groups.pop();
    groups.push({ count: a.count + b.count, codes: { ...prefix("0", a.codes), ...prefix("1", b.codes) } });
}
Object.entries(groups.peek().codes).map(([c, code]) => `${c}=${code}`).join(" ");
