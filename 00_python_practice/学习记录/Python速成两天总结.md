# Python 速成两天总结

2026-10-11

## 第 1 天：语法

目标是读懂并改写 PyTorch 教程代码，所以只记 Python 和 C 不一样的地方。

### 程序结构

- 没有 `main` 入口，文件从第一行往下逐行执行；不用编译，`python3 文件名.py` 直接运行。
- `def` 也是一条执行语句，作用是创建函数；函数体在被调用时才运行。函数要先定义后调用，不需要函数声明。
- `if __name__ == "__main__":` 表示只有直接运行这个文件时才执行下面的代码，被别的文件 `import` 时不执行。
- 一个 `.py` 文件就是一个模块，没有头文件。

```python
import re                      # 1. 导入

TOP_N = 10                     # 2. 常量

def read_words(text):          # 3. 函数定义
    return re.findall(r"[a-z-]+", text.lower())

def main():
    ...

if __name__ == "__main__":     # 4. 入口
    main()
```

### 缩进

- 带冒号的行（`for`、`if`、`while`、`def`、`with`、`class`）开启一个代码块，之后多缩进一层的行都属于它，缩进退回去代码块就结束。
- 判断某一行属于谁：从这一行往上找，第一个缩进比它少、带冒号的行就是它的主人。
- 每层 4 个空格，同一块内必须对齐，空格和 Tab 不能混用。空代码块用 `pass` 占位。

### 变量、类型、运算

- 变量不声明类型，赋值即创建。类型跟着值走：`x = 5` 之后可以 `x = "hello"`。
- 没赋过值的名字不存在，访问会报错，不会像 C 那样有个不确定的值。
- `/` 永远是浮点除法，整除用 `//`，乘方用 `**`。没有 `x++`，写 `x += 1`。
- 逻辑运算写 `and`、`or`、`not`。可以连写 `3 < x < 10`。
- 交换两个变量：`a, b = b, a`。
- 类型不会自动转换：`"age: " + 5` 报错，要写 `"age: " + str(5)`。`int("42")`、`float("3.5")`、`str(42)` 用于手动转换。

| 类型 | 例子 | 说明 |
| --- | --- | --- |
| `int` | `5` | 不会溢出 |
| `float` | `3.14` | 相当于 C 的 `double` |
| `bool` | `True`、`False` | 首字母大写 |
| `str` | `"hi"`、`'hi'` | 单双引号等价，没有单独的 `char` |
| `list` | `[1, 2, 3]` | 可变长数组，可混类型 |
| `tuple` | `(1, 2, 3)` | 不可修改的列表 |
| `dict` | `{"a": 1}` | 键值对，哈希表 |
| `None` | `None` | 类似 `NULL` |

### 循环

```python
for i in range(5):            # 0 1 2 3 4，含头不含尾
for i in range(2, 6):         # 2 3 4 5
for i in range(0, 10, 3):     # 0 3 6 9，第三个是步长
for name in names:            # 直接拿元素
for i, name in enumerate(names):        # 同时要下标和元素
for name, score in zip(names, scores):  # 同时遍历两个列表
```

- `for x in 东西`：每次从“东西”里拿出一个放进 `x`。列表交出元素，字符串交出字符，字典交出键，文件交出一行。
- `in` 后面必须是可遍历的东西。循环 n 次写 `for i in range(n)`，不能写 `for i in n`。
- 次数确定用 `for`，不确定用 `while`。`break`、`continue` 和 C 一样。

### print 和 f-string

- `print` 自动换行；多个值用逗号隔开，输出时以空格分隔；`print(x, end=" ")` 改成以空格结尾；`print()` 只输出换行。
- f-string：引号前加 `f`，把变量或算式写在 `{}` 里它该出现的位置。不加 `f`，花括号按原样输出。
- 格式写在冒号后，和 C 的 `%` 后面一样：`{pi:.2f}`、`{n:5d}`。
- f-string 本身就是字符串，可以赋给变量、传给 `f.write()`。
- `print(repr(s))` 把字符串显示成代码里的写法，带引号并显示 `\n`，用来查看不到的空格和换行。打印列表或字典时里面的字符串自动带单引号。

### 列表和切片

```python
a.append(9)    a.pop()    a.insert(0, 7)    a.remove(8)    a.sort()
len(a)         8 in a     a + [5, 6]        [0] * 5
```

切片 `a[起点:终点:步长]`，含头不含尾，得到新列表：

| 写法 | 含义 |
| --- | --- |
| `a[1:3]` | 下标 1 和 2 |
| `a[:n]` | 前 n 个 |
| `a[-n:]` | 后 n 个 |
| `a[-1]` | 最后一个 |
| `a[::2]` | 每隔一个取 |
| `a[::-1]` | 倒序 |

列表底层是连续内存，按下标访问和 C 数组一样快；它存的是元素的引用，长度可变，越界会报 `IndexError`。

### 元组

不能修改的列表。主要用途是解包：`c, h, w = t`、`h, w = image.shape`、函数返回多个值、`enumerate` 交出的每一对。

### 字典

```python
d["cat"]             # 读，键不存在报 KeyError
d["bird"] = 2        # 键不存在则新增，存在则修改
d.get("fish", 0)     # 键不存在时返回默认值 0，只读不写
"cat" in d           # 判断键在不在
for k, v in d.items():     # 遍历键值对
for k in d:                # 只遍历键，值用 d[k] 取
```

- 字典存的是一对一对的“键 → 值”，内部是哈希表，查找不用从头比。键可以是字符串、整数、元组，值可以是任何东西。
- 计数的标准写法：`counts[w] = counts.get(w, 0) + 1`。等价于“见过就加 1，没见过就记为 1”的 `if/else`。
- 按值排序：`sorted(counts.items(), key=lambda kv: kv[1], reverse=True)`，结果是 `(键, 值)` 元组的列表。

### 函数

- 参数和返回值都不写类型。没有 `return` 的函数返回 `None`。
- 默认参数 `def power(x, n=2)`，有默认值的排在后面。
- 可以按名字传参：`power(n=3, x=2)`。PyTorch 里几乎都这样写。
- 返回多个值 `return a, b`，实际是一个元组，用 `x, y = f()` 接收。
- 函数里创建的变量是局部的，外面看不到。
- `return` 把结果交回给调用处，可以继续用；`print` 只是显示在屏幕上。函数负责算和返回，打印留给调用的地方。
- `东西.函数()` 是方法调用，可以连着写：`f.read().lower().split()` 从左到右依次执行。

### import 和 pip

```python
import math                  # 用时带前缀：math.sqrt(2)
import numpy as np           # 起别名
from math import sqrt        # 只拿一个，直接用
from counts import count_chars   # 导入同目录下自己写的 counts.py
```

`math`、`sys`、`re` 是自带的。numpy、torch 是第三方库，要先在终端 `pip install`。没装就导入会报 `ModuleNotFoundError`。

### 文件

```python
with open("text.txt", "r", encoding="utf-8") as f:
    content = f.read()        # 整个文件读成一个字符串

with open("text.txt") as f:
    for line in f:            # 逐行读，只按换行分，不按空格分
        line = line.strip()   # 去掉行尾的 \n 和首尾空白

with open("out.txt", "w") as f:
    f.write(f"{name}: {age}\n")    # 只接受字符串，不自动换行
```

- `with ... as f` 在缩进块结束时自动关闭文件。
- 模式：`"r"` 读（默认），`"w"` 写并清空原内容，`"a"` 追加。
- `open()` 得到的是文件对象，要 `f.read()` 或遍历它才拿到内容。读出来的都是字符串。
- 相对路径以运行命令时所在的目录为准。
- `s.split()` 不带参数时按所有空白切分。`re.findall(r"[a-z-]+", text)` 找出所有单词，标点自动跳过。

## 第 2 天（上）：类

类把数据和操作它的函数捆在一起，相当于 C 的 `struct` 加上一组以它为第一个参数的函数。

```python
class Student:
    def __init__(self, name):     # 创建对象时自动调用
        self.name = name          # 存到对象身上
        self.scores = []          # 不在参数里，但同样在对象上

    def add_score(self, score):
        self.scores.append(score)

    def average(self):
        return sum(self.scores) / len(self.scores)

a = Student("Tom")
a.add_score(90)
print(a.average())
```

### `__init__` 和 `self`

- `Student("Tom")` 分两步：Python 先造一个空对象，再调用 `Student.__init__(那个对象, "Tom")`。`self` 由 Python 自动填，你传的参数从第二个位置开始依次对应。
- `self` 就是这个对象自己，相当于 C 的 `struct Student *p`；`self.name` 相当于 `p->name`。
- 同一个对象在方法里叫 `self`，在外面叫你起的变量名。外面写 `a.name`，里面写 `self.name`，是同一个东西。`self` 只是参数名，不是属性，不能写 `a.self`。
- 带 `self.` 的赋值才会留在对象上。`w = w` 或 `size = 0` 只是局部变量，方法结束就没了。
- 对象身上有什么，只看写了哪些 `self.xxx = ...`，与参数列表无关。
- 访问对象上不存在的名字会报 `AttributeError: 'Xxx' object has no attribute 'yyy'`。
- 调用规则：`对象.方法(...)` 不写 `self`，`类名.方法(对象, ...)` 要写。
- `a.average()` 带括号是调用；`a.average` 不带括号是方法本身，打印出来是 `<bound method ...>`。
- 每个对象的数据各自独立。

### 默认参数不要用 `[]`

默认值只在定义函数时创建一次，之后所有调用共用同一个。写 `def __init__(self, name, scores=[])` 会让所有学生共用同一个成绩列表。

```python
def __init__(self, name, scores=None):
    self.name = name
    if scores is None:
        scores = []
    self.scores = scores
```

### 继承和 `super()`

```python
class GradStudent(Student):               # 括号里写父类
    def __init__(self, name, advisor):
        super().__init__(name)            # 让父类完成它那部分初始化
        self.advisor = advisor            # 再加自己的

    def info(self):
        print(f"{self.name}，导师 {self.advisor}")

b = GradStudent("Tom", "Ng")
b.add_score(90)        # 继承来的方法可以直接用
```

- 继承不是嵌套。只有一个对象，`name` 和 `advisor` 并排存在它身上，可以用 `b.__dict__` 查看。继承连接的是类，规定的是找方法的顺序：先在子类找，找不到去父类找。
- `super()` 的名字来自 superclass（父类）。它是“还是这个对象，但方法从父类开始找”的临时中间人。
- `super().__init__(name)` 等价于 `Student.__init__(self, name)`。父类收到的 `self` 和子类的是同一个对象，用 `id(self)` 可以验证地址相同。
- 不写 `super().__init__(...)`，父类里的 `self.xxx = ...` 就不会执行。
- 参数顺序的习惯：父类的在前，新加的在后。

### 在 PyTorch 里的样子

```python
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(1, 8, 3)

    def forward(self, x):
        return self.conv(x)
```

继承的主要用途是拿到父类已写好的方法。继承 `nn.Module` 后，`model(x)`、`model.parameters()`、`model.to("cuda")`、`model.state_dict()` 都自动可用，你只需填“有哪些层”和“数据怎么流”。`Dataset` 是同一个套路，填 `__len__` 和 `__getitem__`。

## 第 2 天（下）：numpy

numpy 数组的元素类型相同、内存连续，本质是 C 数组加一层方便的操作。PyTorch 的 tensor 用法几乎照搬。

### 创建

```python
import numpy as np

np.array([[1, 2, 3], [4, 5, 6]])   # 从列表创建
np.zeros((2, 3))                   # 全 0，形状用元组传，所以是两层括号
np.ones((3, 3))
np.arange(6)                       # [0 1 2 3 4 5]，从 0 开始
np.random.rand(2, 3)
```

### shape 和 reshape

- `m.shape` 是元组，表示每一维的大小。元组不能直接做算术，先取出来：`h, w = image.shape` 或 `image.shape[0]`。
- `m.ndim` 是维数，`m.size` 是元素总数，`m.dtype` 是元素类型。
- `x.reshape(3, 4)` 换形状，元素按行依次填入，总数必须相等。`x.reshape(3, -1)` 中 `-1` 表示这一维自动算。
- 调试形状问题的第一步是 `print(x.shape)`。

### 索引

以 `m = np.arange(12).reshape(3, 4)` 为例：

| 写法 | 结果 | shape |
| --- | --- | --- |
| `m[1, 2]` | 第 1 行第 2 列的元素 | 标量 |
| `m[0]` | 第 0 行 | `(4,)` |
| `m[:, 0]` | 第 0 列 | `(3,)` |
| `m[0:1]` | 第 0 行，保留为二维 | `(1, 4)` |
| `m[:, 0:1]` | 第 0 列，保留为二维 | `(3, 1)` |
| `m[0:2, 1:3]` | 子矩阵 | `(2, 2)` |
| `m[-1, -1]` | 右下角 | 标量 |

- 各维用逗号隔开，每一维的写法和列表切片相同，单独的 `:` 表示这一维全要。
- 某一维用整数取，这一维消失；用切片取，这一维保留。`(4,)` 是一维数组，`(1, 4)` 是只有一行的二维矩阵，两者不同。

### 整块运算

```python
a * 2      a + b      a * b      a ** 2      np.sqrt(a)
a > 2                # [False False True True]
(a > 2).sum()        # 满足条件的个数，True 算 1
a[a > 2]             # 只留下满足条件的元素
a[a > 2].sum()       # 满足条件的元素之和
A @ B                # 矩阵乘法
```

- 运算默认作用到每个元素。`a * b` 是对应位置相乘，不是矩阵乘法。
- 列表做不了这些：`[1, 2, 3] * 2` 得到的是重复两遍的列表。

### 广播

形状不同也能运算。标量自动扩展到每个元素；矩阵与一个长度等于其列数的一维数组运算时，该数组作用到每一行。例如 `m - m.mean(axis=0)` 是每列减去该列的平均值。凑不上时报 `operands could not be broadcast together`。

### axis

```python
m.sum()           # 全部元素，得到一个数
m.sum(axis=0)     # shape (2, 3) → (3,)，每列一个数
m.sum(axis=1)     # shape (2, 3) → (2,)，每行一个数
m.mean()  m.max()  m.argmax()    # 同样可以带 axis
```

记法：`axis=几`，shape 里的第几个数就被消掉。PyTorch 里参数名是 `dim`。

### 卷积

kernel 盖在输入的一个窗口上，对应位置相乘后全部相加，得到输出的一个数；然后逐格滑动。输出边长 = 输入边长 − kernel 边长 + 1。

```python
import numpy as np

def conv2d(image, kernel):
    h, w = image.shape
    kh, kw = kernel.shape
    out_r = h - kh + 1
    out_c = w - kw + 1
    out = np.zeros((out_r, out_c))
    for i in range(out_r):
        for j in range(out_c):
            out[i, j] = (image[i:i+kh, j:j+kw] * kernel).sum()
    return out

image = np.arange(25).reshape(5, 5)
print(conv2d(image, np.ones((3, 3))))
# [[ 54.  63.  72.]
#  [ 99. 108. 117.]
#  [144. 153. 162.]]
```

竖直边缘 kernel `[[1, 0, -1]] * 3` 在这张图上处处得 −6：它用窗口的左列减右列，而同一行相隔两列的数相差 2，三行共 3 × (−2) = −6。数值均匀变化的地方没有边缘，所以输出是常数。

## 练习错题记录

两天里的错误集中在三类，复习时优先看这三类：

1. **下标从 0 开始**：`nums[1:4]` 当成前三个、`m[3]` 当成第三行、`np.arange(6)` 当成 1 到 6。
2. **调用和返回值**：函数里用 `print` 代替 `return`、`scores.max` 漏括号、把 `put()` 的返回值当成列表。
3. **沿用 C 的习惯**：`for i in out_r`、认为没赋值的属性可能是 0、手动累加计数、循环变量先写 `ch = 0`。

### 第 1 天

| 题目 | 出的问题 | 正确做法 |
| --- | --- | --- |
| 缩进读程序（`for` 里套 `if`） | 把和 `if` 对齐的 `print("A")` 算进了 `if`，答 2 次 | 它属于 `for`，打印 4 次。往上找第一个缩进更少的带冒号的行 |
| `while` 求 1 到 100 的和 | 变量名用了 `sum`，盖掉了内置函数 | 用 `total`。同类的还有 `list`、`max`、`min`、`len`、`str`、`input`、`type` |
| `enumerate` 找最大值 | 初值 `maximum = 0`，列表全为负数时答案错 | 初值用 `nums[0]` |
| 九九乘法表 | `print("")` | 直接 `print()` |
| 切片取前三个 | 写成 `nums[1:4]`，得到的是第 2 到第 4 个 | `nums[:3]`。`a[:n]` 是前 n 个，`a[-n:]` 是后 n 个 |
| 字典读程序 | 输出写成方括号 `["x": 3, "y": 5]` | 字典是花括号 `{'x': 3, 'y': 5}` |
| 统计 `mississippi` | 输出 `s 4`，没按要求的 `s: 4` | `print(f"{ch}: {n}")` |
| 函数 `count_chars`、`stats` | 函数里直接 `print`，没有 `return`，调用处拿到的是 `None` | 函数 `return` 结果，打印放在调用处 |
| 同上 | 参数名叫 `list`；文件、函数、内部字典都叫 `counts` | 参数用 `nums`，函数用动词命名如 `count_chars` |
| 综合练习：单词计数 | 多套一层 `for ch in w`，统计成了字母次数 | 去掉内层循环，直接 `counts[w] = counts.get(w, 0) + 1` |
| 同上 | 循环前写了 `ch = 0` | 不需要，`for` 自己创建循环变量 |
| 同上 | `re.split(r"[.\s]+", text)` 在结尾句号后多出一个空字符串 `""` | `re.findall(r"[a-z-]+", text.lower())` |
| 同上 | 没排序、没取前 10、输出没用 f-string | `sorted(counts.items(), key=lambda kv: kv[1], reverse=True)[:10]` |
| 同上 | 文件末尾直接写 `main()` | 放在 `if __name__ == "__main__":` 下面 |

### 第 2 天

| 题目 | 出的问题 | 正确做法 |
| --- | --- | --- |
| `Counter` 读程序 | 答 `7 12`，两个都多 1 | `6 11`。`a` 从 0 开始：0 → 1 → 6；`b`：10 → 11 |
| `Rect` 找错 | 看出 `self.w` 没定义，但认为它的值可能是 0 | 没赋过值的属性不存在，报 `AttributeError` |
| `Student` | 创建时要求传成绩列表 `Student("Tom", [100])` | `__init__` 只收 `name`，内部写 `self.scores = []` |
| 同上 | `average` 里手动累加和计数 | `sum(self.scores) / len(self.scores)` |
| `GradStudent` | `info()` 里只有 `return`，打印写在了类外面 | 方法内 `print(f"{self.name}，导师 {self.advisor}")` |
| 同上 | 成绩传成整数 `100`，之后 `add_score` 会报 `'int' object has no attribute 'append'` | 父类内部建空列表后此问题消失 |
| 同上 | 先创建 `a`，再把 `a.name` 传给 `b`；`advisor` 排在 `name` 前面 | 直接 `GradStudent("Tom", "Ng")`，父类参数在前 |
| `Box` 读程序 | 把 `n = b1.put("b")` 答成列表 `[a, b]` | `put` 返回 `len(self.items)`，是 2。只看 `return` 后面的表达式 |
| numpy 索引 | `m[3]` 答成 `[10 … 14]`；漏答 `m.shape` | `m[3]` 是最后一行 `[15 … 19]`；`m.shape` 是 `(4, 5)` |
| numpy 写 shape | 把 `m` 当成上一行那个 4×6 的矩阵 | `m` 一直是 4×5 |
| 同上 | `m[0]` 写成 1×6，`m[:, 0]` 写成 1×4 | 整数索引使这一维消失：`(5,)` 和 `(4,)`，是一维数组 |
| 整块运算读程序 | `(a > 2).sum()` 答 7，把满足条件的数加起来了 | 结果是 2，求和的对象是 True/False。7 对应的写法是 `a[a > 2].sum()` |
| axis 读程序 | 把 `np.arange(6).reshape(2, 3)` 当成 1 到 6 | 从 0 开始：`[[0 1 2] [3 4 5]]` |
| 同上 | `m.mean()` 答成三个数 | 不带 `axis` 是全部元素的平均，一个数。三个数的是 `m.mean(axis=0)` |
| 成绩矩阵 | `scores.sum(axis=1)/4`，把 4 和 3 写死 | `scores.mean(axis=1)`、`scores.mean(axis=0)` |
| 同上 | `scores.max` 漏括号，打印出 `<built-in method max …>` | `scores.max()` |
| 同上 | 不会数“不低于 80 的个数” | `(scores >= 80).sum()`，结果 5 |
| 卷积 | `for i in out_r`，报 `TypeError: 'int' object is not iterable` | `for i in range(out_r)` |
| 同上 | 切片写成 `image[i:i+kw, j:j+kh]`，高和宽反了，方形 kernel 测不出来 | `image[i:i+kh, j:j+kw]`，行用高度，列用宽度 |
| 同上 | `kernel` 拼成 `kernal` | PyTorch 参数名是 `kernel_size`，拼错会报错 |

## 你写在注释里的要点

九条注释里八条正确，一条需要改。

| 你的注释 | 判断 | 补充 |
| --- | --- | --- |
| `text = text.lower()` 前面要套一层等号 | 对 | 字符串不能原地修改，`lower()`、`strip()`、`split()` 都返回新值，要用变量接住 |
| 定义一个字典用 `{}` | 对 | 空列表是 `[]`，空元组是 `()` |
| `.get()` 里的 `ch` 不要打引号 | 对 | 带引号是字面字符串 `"ch"`，不带引号才是变量 `ch` 的值 |
| 要先 `f.read()`，不然存的只是对象 | 对 | `open()` 返回文件对象，内容要读出来才有 |
| `.items` 也可以用 `ch`，`items[ch]` | 需要改 | 另一种写法是 `for k in counts:` 配合 `counts[k]`。方括号跟在字典后面，不是跟在 `items` 后面 |
| `Student("Tom", [100])` 这里的输入要列表 | 在当时那版代码里对 | 改成内部 `self.scores = []` 后，调用的人不用再传列表 |
| `add_score(70)` 用的是 `append`，输入不用列表 | 对 | `append` 一次加一个元素 |
| `a.average()` 要打括号才会调用 | 对 | 不带括号得到的是方法本身 |
| 输入必须严格对应初始化的参数数量 | 对 | 有默认值的参数可以不传 |

## 从 C 过来的速查

### 写法对照

| C 的写法或习惯 | Python |
| --- | --- |
| `for (i = 0; i < n; i++)` | `for i in range(n)` |
| `{ }` | 冒号加缩进 |
| `&&`、`\|\|`、`!` | `and`、`or`、`not` |
| `x++` | `x += 1` |
| `7 / 2` 得 3 | `7 // 2` 得 3，`7 / 2` 得 3.5 |
| `printf("%s: %d\n", w, n)` | `print(f"{w}: {n}")` |
| 变量先声明再用 | 赋值即创建，循环变量也不用提前写 |
| 未初始化的变量有不确定的值 | 没赋值的名字不存在，访问就报错 |
| 结构体赋值 `b = a` 是复制 | `b = a` 是同一个对象的两个名字，改 `b` 会改到 `a`。要复制用 `a.copy()` |
| 逐元素写循环处理数组 | numpy 整块运算，`a * 2`、`m.sum(axis=0)`，快几十倍 |
| 函数里 `printf` 输出结果 | 函数 `return` 结果，调用处再决定打印 |
| `m[1][2]` | numpy 写 `m[1, 2]` |

### 报错怎么读

从最后一行往上读。最后一行是错误类型和原因，上面是调用路径和出错的行号。

| 报错 | 通常的原因 |
| --- | --- |
| `IndentationError` | 缩进没对齐，或空格和 Tab 混用 |
| `SyntaxError` | 漏了冒号、括号没配对 |
| `NameError` | 用了没定义的变量名，或在函数外用了函数内的局部变量 |
| `TypeError: 'int' object is not iterable` | `for i in n`，应为 `range(n)` |
| `TypeError: missing 1 required positional argument` | 调用时少传了参数 |
| `AttributeError: … has no attribute …` | 漏了 `self.`、属性名拼错，或对象类型不是你以为的（如对整数调用 `append`） |
| `KeyError` | 用方括号读字典里不存在的键，改用 `get` |
| `IndexError` | 下标越界 |
| `FileNotFoundError` | 相对路径以运行目录为准，检查当前目录 |
| `ModuleNotFoundError` | 库没装，或虚拟环境没激活 |
| `operands could not be broadcast together` | 两个数组形状对不上，先打印 `shape` |

## 附录：虚拟环境配置

每个项目一个虚拟环境，库装在项目自己的 `.venv` 文件夹里，不碰系统的 Python。下面以 Python 自带的 `venv` 为准，用 conda 的对照见末尾。

### Ubuntu

```bash
sudo apt install python3-venv python3-pip   # 只需一次

mkdir ~/py-learn && cd ~/py-learn
python3 -m venv .venv            # 创建
source .venv/bin/activate        # 激活，提示符前出现 (.venv)

pip install numpy                # 装到当前环境里，不需要 sudo
python count.py                  # 激活后 python 就是环境里的 python3

deactivate                       # 退出
```

在虚拟环境里用 `pip` 不会遇到 `externally-managed-environment` 报错，也不需要用 `apt` 装 numpy。

### Windows（PowerShell）

```powershell
mkdir py-learn; cd py-learn
python -m venv .venv
.venv\Scripts\Activate.ps1

pip install numpy
python count.py

deactivate
```

激活时如果提示“禁止运行脚本”，执行一次 `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` 后重开终端。用 cmd 则运行 `.venv\Scripts\activate.bat`。

### 确认环境是否生效

```bash
which python        # Ubuntu，路径应在项目的 .venv 里
where python        # Windows，第一行应在 .venv 里
pip list            # 当前环境装了哪些库
python -c "import numpy; print(numpy.__version__)"
```

装了库却报 `ModuleNotFoundError`，绝大多数是没激活环境，或编辑器用的不是这个环境的解释器。

### 编辑器

VS Code：`Ctrl+Shift+P` → `Python: Select Interpreter` → 选项目里的 `.venv`。之后它的终端会自动激活，运行按钮也用这个环境。

### 记录和重建环境

```bash
pip freeze > requirements.txt       # 导出当前的库和版本
pip install -r requirements.txt     # 在新环境或另一台电脑上照着装
```

`.venv` 文件夹不要复制到别的电脑，也不要提交到 git（在 `.gitignore` 里加一行 `.venv/`）。换机器时带上 `requirements.txt` 重建。环境坏了直接删掉 `.venv` 重新创建。

### 安装 PyTorch

在激活的环境里，使用 [pytorch.org 的安装选择器](https://pytorch.org/get-started/locally/) 生成的 `pip` 命令：按操作系统选择，没有 NVIDIA 显卡的机器选 CPU，有的选最新的 CUDA 版本。CPU 版足够跑入门教程。

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

第二个值为 `True` 表示能用显卡。

### conda 对照

| 操作 | venv | conda |
| --- | --- | --- |
| 创建 | `python3 -m venv .venv` | `conda create -n py-learn python=3.12` |
| 激活 | `source .venv/bin/activate` | `conda activate py-learn` |
| 退出 | `deactivate` | `conda deactivate` |
| 装库 | `pip install numpy` | 同样可用 `pip install numpy` |
| 导出 | `pip freeze > requirements.txt` | `conda env export > environment.yml` |
| 删除 | 删掉 `.venv` 文件夹 | `conda env remove -n py-learn` |
