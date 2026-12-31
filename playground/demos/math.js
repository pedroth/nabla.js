const {real, complex, dual} = NMath;
// Real numbers
real(2).add(real(3));

// %%
real(6).div(real(4));

// %%
real(3).mul(real(3)).add(real(4).mul(real(4)));

// %%
// Complex numbers
complex(1, 2).add(complex(3, 4));

// %%
complex(1, 2).mul(complex(3, 4));

// %%
complex(1, 2).div(complex(3, 4));

// %%
complex(1, 2).conj();

// %%
complex(0, 1).mul(complex(0, 1)); // i² = -1

// %%
// Dual numbers (automatic differentiation)
// dual(f(x), f'(x)) — dual part tracks the derivative
const f = x => x.mul(x); // f(x) = x²
f(dual(3, 1)); // f(3)=9, f'(3)=6

// %%
const g = x => x.mul(x).mul(x); // g(x) = x³
g(dual(2, 1)); // g(2)=8, g'(2)=12

// %%
const h = x => x.mul(x).add(dual(2,0).mul(x)).add(dual(1,0)); // h(x) = x²+2x+1
h(dual(3, 1)); // h(3)=16, h'(3)=8
