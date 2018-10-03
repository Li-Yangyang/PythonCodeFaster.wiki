# Welcome to the PythonCodeFaster wiki!
## 2018.10.03
*  Numba is an open source JIT compiler that translates a subset of Python and NumPy code into fast machine code.
From [Numba ZhiHu](https://www.zhihu.com/search?type=content&q=numba), two basic usage for Numba to accelerate python code is:
1. jit to speed up python for loop(Is it just for loop? Need to check more usages):  
jit means 'just-in-time', while in numba it means 'Just-in-time compilation' specifically.
See the examples to add a constant to every elements in an array:  
~~~~
import numba as nb
import numpy as np

#普通的 for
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
print(np.allclose(wrong_add(x, 1), 1))
~~~~  
The results are:  
~~~~
9.92 ms ± 188 µs per loop (mean ± std. dev. of 7 runs, 100 loops each)
5.77 ms ± 347 µs per loop (mean ± std. dev. of 7 runs, 100 loops each)
3.48 ms ± 171 µs per loop (mean ± std. dev. of 7 runs, 100 loops each)
~~~~
Some points you must pay attention to:  
* numba不支持 list comprehension  
* jit能够加速的不限于for，但一般而言加速for会比较常见、效果也比较显著  
* jit会在某种程度上“预编译”你的代码，这意味着它会在某种程度上固定住各个变量的数据类型；所以在jit下定义数组时，如果想要使用的是float数组的话，就不能用[0] * len(x)定义、而应该像上面那样在0后面加一个小数点：[0.] * len(x)  
2. vectorize to make the Ufunc achieved  
~~~~
@nb.vectorize(nopython=True)
def add_with_vec(yy, c):
    return yy + c

assert np.allclose(y + 1, add_with_vec(y, 1), add_with_vec(y, 1.))
%timeit add_with_vec(y, 1)
%timeit add_with_vec(y, 1.)
%timeit y + 1
%timeit y + 1
~~~~