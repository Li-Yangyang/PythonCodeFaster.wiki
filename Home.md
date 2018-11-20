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
## 2018.10.08
1.@jit装饰器  
使用@jit可以利用Numba的JIT编译器优化函数。这里单独提一下指定变量类型：
~~~
from numba import jit, int32

@jit(int32(int32, int32))
def f(x, y):
    # A somewhat trivial example
    return x + y
~~~  
如果结果没有指定，Numba会推断输出的类型。jit修饰的函数还可以有叠加功能：
~~~
@jit
def square(x):
    return x ** 2

@jit
def hypot(x, y):
    return math.sqrt(square(x) + square(y))
~~~  
jit修饰的都是库函数，这样才能使代码加速，否则代码的运行效率甚至可能下降。  
Numba的编译模式有两种：nopython和object，一般在jit中设为jit（nopython=True）。如果numba作用于原生的变量和类型时，可以将nogil设为True（允许多线程处理单个变量）。如果避免运行时多次编译，可以设置cache=True将编译结果存入缓存中。使用并行的话：parallel=True。   

## 2018.11.19
1.@generated_jit修饰器     
允许用户在编译时控制特殊化输入，同时保留jit的运行速度     
这里有几点要注意：
* 装饰函数使用参数的Numba类型调用，而不是它们的值。
* 装饰函数实际上不计算结果，它返回一个可调用的实现给定类型的函数的实际定义。
* 可以在编译时预先计算一些数据（上面缺少的变量），以便在编译的实现中重用它们。
* 函数定义使用与修饰函数中的参数相同的名称，这是必需的，以确保通过名称传递参数按预期工作。    
编译可选项， 可以加入比如nopython， 或者cache   
2.@vectorize 以及@guvectorize   
vectorize(向量化计算)是指是一种特殊的并行计算的方式，相比于一般程序在同一时间只执行一个操作的方式，它可以在同一时间执行多次操作，通常是对不同的数据执行同样的一个或一批指令，或者说把指令应用于一个数组/向量。 

