// last in, first out
new Stack().push(1).push(2).push(3).pop().orElse();

// %%
const balanced = str => {
    const s = new Stack();
    const pairs = { ")": "(", "]": "[", "}": "{" };
    for (const c of str) {
        if ("([{".includes(c)) s.push(c);
        else if (c in pairs && s.pop().orElse(() => null) !== pairs[c]) return false;
    }
    return s.isEmpty();
};
[balanced("{[()()]}"), balanced("([)]"), balanced("((")];

// %%
// postfix calculator: a number is pushed, an operator takes the two on top
const operations = { "+": (a, b) => a + b, "-": (a, b) => a - b, "*": (a, b) => a * b, "/": (a, b) => a / b };
const calculate = tokens => {
    const stack = new Stack();
    for (const token of tokens) {
        if (token in operations) {
            const right = stack.pop().orElse();
            const left = stack.pop().orElse();
            stack.push(operations[token](left, right));
        } else {
            stack.push(Number(token));
        }
    }
    return stack.peek().orElse();
};
calculate("3 4 + 5 *".split(" "));

// %%
// undo: each edit puts a new version on top, undo throws the top one away
const versions = new Stack().push("");
const type = words => versions.push(versions.peek().orElse() + words);
type("Hello");
type(" world");
type("!!!");
versions.pop(); // undo
versions.peek().orElse();

// %%
// the back and forward buttons of a browser are two stacks
const back = new Stack();
const forward = new Stack();
let page = "home";
const visit = next => { back.push(page); page = next; };
const goBack = () => { forward.push(page); page = back.pop().orElse(); };
const goForward = () => { back.push(page); page = forward.pop().orElse(); };
visit("news");
visit("sports");
goBack();
goBack();
goForward();
"you are on: " + page;
