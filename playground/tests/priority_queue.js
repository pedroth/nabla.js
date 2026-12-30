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
// keep only the 3 best scores: when there are 4, the smallest one leaves
const podium = new PQueue();
[12, 4, 98, 33, 7, 61, 45, 2].forEach(score => {
    podium.push(score);
    if (podium.size() > 3) podium.pop();
});
[podium.pop(), podium.pop(), podium.pop()].reverse();
