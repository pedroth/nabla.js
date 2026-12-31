// A tiny symbolic language, APL style: no operator precedence.
// Expressions group right to left (2*3+4 = 2*(3+4)); use ( ) to change it.
// "-" in front of a term negates it: -2, -x, -(1+2).
//
// Start    -> Program $
// Program  -> Stmt More
// More     -> ; Program | ; | ε
// Stmt     -> Let | Decl | E
// Let      -> let " " Id = E
// Decl     -> Kind " " Id Dim
// Kind     -> varcovec | varvec | var
// Dim      -> " " Num | ε
// E        -> T Rest
// Rest     -> Op E | ε
// T        -> Atom Primes
// Primes   -> ' Primes | ε             (x' = transpose of x)
// Atom     -> ( E ) | Neg | Call | Num | Id
// Neg      -> - T
// Call     -> Fn ( Args )
// Fn       -> sin | cos | exp | log | vec | covec
// Args     -> E MoreArgs
// MoreArgs -> , Args | ε
// Op       -> + | - | * | / | .
// Num      -> Digits . Digits | Digits
// Digits   -> D Digits | D
// D        -> 0 | 1 | ... | 9
// Id       -> L IdTail
// IdTail   -> (L | D) IdTail | ε
// L        -> a | ... | z | A | ... | Z | _
const { builder, rule, symbol, or, dot, token, tokenize, epsilon } = Parser;
const S = symbol;
const word = w => dot(...[...w].map(token));
const anyOf = (...words) => or(...words.map(word));
const R = (name, expr) => rule(S(name), expr);
const lang = builder()
    .addRule(R("Start", dot(S("Program"), token("$"))))
    .addRule(R("Program", dot(S("Stmt"), S("More"))))
    .addRule(R("More", or(dot(token(";"), S("Program")), token(";"), epsilon())))
    .addRule(R("Stmt", or(S("Let"), S("Decl"), S("E"))))
    .addRule(R("Let", dot(word("let"), token(" "), S("Id"), token("="), S("E"))))
    .addRule(R("Decl", dot(S("Kind"), token(" "), S("Id"), S("Dim"))))
    .addRule(R("Kind", anyOf("varcovec", "varvec", "var")))
    .addRule(R("Dim", or(dot(token(" "), S("Num")), epsilon())))
    .addRule(R("E", dot(S("T"), S("Rest"))))
    .addRule(R("Rest", or(dot(S("Op"), S("E")), epsilon())))
    .addRule(R("T", dot(S("Atom"), S("Primes"))))
    .addRule(R("Primes", or(dot(token("'"), S("Primes")), epsilon())))
    .addRule(R("Atom", or(dot(token("("), S("E"), token(")")), S("Neg"), S("Call"), S("Num"), S("Id"))))
    .addRule(R("Neg", dot(token("-"), S("T"))))
    .addRule(R("Call", dot(S("Fn"), token("("), S("Args"), token(")"))))
    .addRule(R("Fn", anyOf("sin", "cos", "exp", "log", "vec", "covec")))
    .addRule(R("Args", dot(S("E"), S("MoreArgs"))))
    .addRule(R("MoreArgs", or(dot(token(","), S("Args")), epsilon())))
    .addRule(R("Op", anyOf(..."+-*/.")))
    .addRule(R("Num", or(dot(S("Digits"), token("."), S("Digits")), S("Digits"))))
    .addRule(R("Digits", or(dot(S("D"), S("Digits")), S("D"))))
    .addRule(R("D", anyOf(..."0123456789")))
    .addRule(R("Id", dot(S("L"), S("IdTail"))))
    .addRule(R("IdTail", or(dot(or(S("L"), S("D")), S("IdTail")), epsilon())))
    .addRule(R("L", anyOf(..."abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ_")))
    .build();
// Spaces only matter between words ("var x"), so drop the rest before tokenizing
const parse = s => {
    const clean = s.trim().replace(/\s+/g, " ").replace(/ ?([^\w ]) ?/g, "$1");
    const tree = lang.parse(tokenize(clean + "$"));
    if (tree instanceof Error) throw Error("syntax error in: " + s);
    return tree;
};
// Tree helpers: the sub-rules of a rule node and its source text
const kids = node => {
    let b = node.value;
    while (b.type === "rule" && b.symbol === node.symbol) b = b.value;
    return (b.type === "dot" ? b.elements : [b]).filter(e => e.type === "rule");
};
const text = node => node.type === "token" ? node.token
    : node.type === "dot" ? node.elements.map(text).join("")
    : node.type === "rule" ? text(node.value) : "";
const { real, realVar, vectorVar, covectorVar, vec, covec, sin, cos, exp, log } = Symbolic;
const FNS = { sin, cos, exp, log, vec, covec };
const DECLS = { var: realVar, varvec: vectorVar, varcovec: covectorVar };
const prod = (a, b) => b.components && !a.components ? b.prod(a) : a.prod(b); // scalar * vec distributes over vec
const OPS = { "+": (a, b) => a.add(b), "-": (a, b) => a.sub(b), "/": (a, b) => a.div(b), "*": prod, ".": (a, b) => a.dot ? a.dot(b) : prod(a, b) };
const toSymbolic = tree => {
    const env = {};
    const args = node => {
        const [e, more] = kids(node);
        return [go(e), ...kids(more).flatMap(args)];
    };
    const go = node => {
        const [a, b, c] = kids(node);
        switch (node.symbol) {
            case "Program": { const v = go(a); return kids(b).length ? go(kids(b)[0]) : v; }
            case "Decl": {
                const name = text(b);
                const dim = kids(c).length ? Number(text(c).trim()) : 3;
                return env[name] = DECLS[text(a)](name, dim);
            }
            case "Let": return env[text(a)] = go(b);
            case "E": { const rest = kids(b); return rest.length ? OPS[text(rest[0])](go(a), go(rest[1])) : go(a); }
            case "T": return [...text(b)].reduce(v => v.transpose ? v.transpose() : v, go(a)); // scalars: a' = a
            case "Neg": return prod(real(-1), go(a));
            case "Call": return FNS[text(a)](...args(b));
            case "Num": return real(Number(text(node)));
            case "Id": {
                const name = text(node);
                if (!(name in env)) throw Error(`unknown variable "${name}", declare it with "var ${name}" or "let ${name} = ..."`);
                return env[name];
            }
            default: return go(a); // Start, Stmt, Atom
        }
    };
    return go(tree).simplify();
};
toSymbolic(parse("8/(4/2)+1"));

// %%
// var declares a scalar variable; sin, cos, exp, log are available
toSymbolic(parse("var x; sin(x)/x"));

// %%
// varvec / varcovec declare vector variables (3 entries by default, "varvec x 2" sets it)
// x * y = x.prod(y)
toSymbolic(parse("varvec x; varcovec y; x * y"));

// %%
// x . y = x.dot(y)
toSymbolic(parse("var x; var y; var z; vec(1,2,3) . vec(x,y,z)"));

// %%
// "-" negates the term on its right: -2 * x - -3 = (-2) * (x - (-3))
toSymbolic(parse("var x; -2 * x - -3"));

// %%
toSymbolic(parse("var x; -vec(1, -x)"));

// %%
// let names a value: the matrix with columns x and y, built from outer products
toSymbolic(parse("varvec x 2; varvec y 2; let e1 = vec(1, 0); let e2 = vec(0, 1); ((x * e1) + y * e2)'"));

// %%
// first column of M back as a vector: (M . e1') * I, with I = e1 e1ᵀ + e2 e2ᵀ
const program = "varvec x 2; varvec y 2; let e1 = vec(1, 0); let e2 = vec(0, 1); let M = (x * e1) + y * e2; let I = (e1 * e1) + e2 * e2; (M . e1') * I";
toSymbolic(parse(program));
