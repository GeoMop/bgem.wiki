```
>>> p = np.random.randn(30000).reshape((3,10000))
>>> M = np.array([[1,2,3],[2,4,5],[3,5,6]])
```

Set of points in a non-local format (good for cache, bad for vectorization).

```
>>> import timeit
>>> def f():
...   return M @ p
... 
>>> timeit.timeit(f)
45.83092940799543
```
Calling `f` milion times. 15 FLOPS per matrix-point multiplication, 
average power: 3.27 GFlop/s on a notebook with top clock speed 3384 MHz.
Seems that SIMD instruction are not in use, or overhead is still dominating.
Using AVX2 one can do 4 double FLOPs per CPU cycle giving theoretical top power over 12 GFlop/s.

``` 
>>> pt = p.reshape((10000,3))
>>> def h():
...   return pt @ M
... 
>>> timeit.timeit(h)
65.4572424020007
```
The column based storage (good for cache, bad for SIMD) is worse.
Equivalent to 2.29 GFlop/s.