const {realVar, real, complex, vec, covec, add, sub, mul, div, poly, exp, log, derivative, vectorVar, covectorVar, compile} = Symbolic;

// %%
realVar("x").add(realVar("y"));

// %%
realVar("x").sub(realVar("y"));

// %%
realVar("x").mul(realVar("y"));

// %%
realVar("x").div(realVar("y"));

// %%
realVar("x").add(realVar("y")).mul(realVar("x").sub(realVar("y")));

// %%
realVar("x").mul(real(3)).div(realVar("y").add(realVar("x")));
