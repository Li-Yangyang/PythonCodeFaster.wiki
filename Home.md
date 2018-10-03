# Welcome to the PythonCodeFaster wiki!
## 2018.10.03
*  Numba is an open source JIT compiler that translates a subset of Python and NumPy code into fast machine code.\\
From [Numba ZhiHu](https://www.zhihu.com/search?type=content&q=numba), two basic usage for Numba to accelerate python code is:
1. jit to speed up python for loop(Is is just for loop? Need to check more usages)
jit means 'just-in-time', while in numba it means 'Just-in-time compilation' specifically.
See the examples to add a constant to every elements in an array:
`
import numba as nb
import numpy as np

# 普通的 for
def add1(x, c):
    rs = [0.] * len(x)
    for i, xx in enumerate(x):
        rs[i] = xx + c
    return rs

# list comprehension
def add2(x, c):
    return [xx + c for xx in x]

# 使用 jit 加速后的 for
@nb.jit(nopython=True)
def add_with_jit(x, c):
    rs = [0.] * len(x)
    for i, xx in enumerate(x):
        rs[i] = xx + c
    return rs

y = np.random.random(10**5).astype(np.float32)
x = y.tolist()

assert np.allclose(add1(x, 1), add2(x, 1), add_with_jit(x, 1))
%timeit add1(x, 1)
%timeit add2(x, 1)
%timeit add_with_jit(x, 1)
print(np.allclose(wrong_add(x, 1), 1))`
