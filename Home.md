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

3.@gitclass   
Numba 支持用numba.jitclass装饰的代码。对每一个变量的特殊化能够使得类得到优化，jitclass的所有方法都被编译成nopython的模式。所有数据像c的结构一样被储存在堆栈里。访问属性直接从C的结构中提取的。从解释器中使用jitclass是和解释器中直接调用numba编译的函数拥有一样的系统开销的。参数和返回值必须得在python类或者原生表示之间不打包或者打包。当jitclass的类型被传递到解释器中时，被jitclass打包的数值没用一起打包传递给python的类。  
* 一个jitclass类对象在numba编译函数中被当作一个函数（构造函数）。
* isinstance()只在解释器中工作。但在解释器中操作jitclass实例尚未优化。
* jitclasse目前仅在CPU上可用。

4. 创建C回调函数：@cfunc   
基本用法：传递函数和参数的标识是必须的，决定了可见的C回调函数的标识：  
~~~
from numba import cfunc

@cfunc("float64(float64, float64)")
def add(x, y):
    return x + y
~~~
返回一个ctypes属性，指向回调函数以及其值：
~~~
>>> import numpy as np
>>> from numba import cfunc
>>> def integrand(t):
        return np.exp(-t) / t**2
   ...:
>>> nb_integrand = cfunc("float64(float64)")(integrand)
>>> import scipy.integrate as si
>>> def do_integrate(func):
        """
        Integrate the given function from 1.0 to +inf.
        """
        return si.quad(func, 1, np.inf)
   ...:
>>> do_integrate(integrand)
(0.14849550677592208, 3.8736750296130505e-10)
>>> do_integrate(nb_integrand.ctypes)
(0.14849550677592208, 3.8736750296130505e-10)
>>> %timeit do_integrate(integrand)
1000 loops, best of 3: 242 µs per loop
>>> %timeit do_integrate(nb_integrand.ctypes)
100000 loops, best of 3: 13.5 µs per loop
~~~
处理指针和数组内存
一种稍微复杂一点的C回调的用法就是对数组进行操作。由于C没有高层的
A less trivial use case of C callbacks involves doing operation on some array of data passed by the caller. As C doesn’t have a high-level abstraction similar to Numpy arrays, the C callback’s signature will pass low-level pointer and size arguments. Nevertheless, the Python code for the callback will expect to exploit the power and expressiveness of Numpy arrays.

In the following example, the C callback is expected to operate on 2-d arrays, with the signature void(double *input, double *output, int m, int n). You can implement such a callback thusly:
