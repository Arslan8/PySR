# Square and fourth-power exports

These are the files emitted by three scalar Float32 fits. The square donor learned `x*x` on 101 samples in [-3, 3]. Both subsequent searches imported that same donor with addition and multiplication available and no equation guesses.

| Directory | Fourth-power training data | Selected expression (abbreviated) |
|---|---|---|
| fourth-grid | 101 evenly spaced values k/32 for integer k from -50 through 50 | square(square(x)) |
| fourth-random | 192 uniform samples in [-3, 3] | x * (square(x) * x) |

The grid model matched all 50 held-out points k/64 for odd k from -49 through 49. From this directory, run the nested result with Julia Base:

```julia
m = include("fourth-grid/component.jl")
m.entry(-2f0)  # 16.0f0
```
