// first in, first out
new Queue().enqueue("a").enqueue("b").enqueue("c").dequeue().orElse();

// %%
new Queue().dequeue().orElse(() => "queue is empty");

// %%
// Josephus: people in a circle, every third one leaves
const circle = new Queue();
["Teresa", "Francis", "Clare", "Augustine", "Cecilia", "Benedict", "Dominic"].forEach(name => circle.enqueue(name));
const leaving = [];
while (circle.size() > 1) {
    circle.enqueue(circle.dequeue().orElse());
    circle.enqueue(circle.dequeue().orElse());
    leaving.push(circle.dequeue().orElse());
}
["out: " + leaving.join(", "), "last one: " + circle.peek().orElse()].join("\n");

// %%
// counting in binary: take a number from the front, put it back twice with a 0 and a 1 added
const binary = new Queue().enqueue("1");
const numbers = [];
while (numbers.length < 10) {
    const number = binary.dequeue().orElse();
    numbers.push(number);
    binary.enqueue(number + "0").enqueue(number + "1");
}
numbers;
