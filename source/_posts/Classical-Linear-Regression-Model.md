---
title: Linear Regression Model
date: 2026-07-12 17:40:35
categories:
  - 回归模型
tags:
  - Classical Linear Regression Model
mathjax: true
---


# Introduction

Classical Linear Regression（经典线性回归）应该是统计学和机器学习中最经典的模型之一，而 Ordinary Least Squares (OLS，普通最小二乘法) 则是求解该模型参数最常用的方法。我也一直觉得它并不复杂，在写这篇 blog 之前，对 OLS 的理解仅停留在“最小化残差平方和”，也就是误差越小，模型拟合得越好。至于为什么要这样做，以及为什么最终能够得到一个 closed-form 解，其实并没有认真思考过。

后来重新学习这部分内容时，我才发现，在线性、高斯误差假设下，可以利用最大似然估计（Maximum Likelihood Estimation, MLE）推导出 OLS，而 OLS 又恰好具有解析解（closed-form solution）。整个推导过程涉及概率论、矩阵微积分、线性代数以及凸优化等内容，十分优雅。

本文主要记录 Classical Linear Regression 中 OLS 的完整数学推导过程。


<!-- more -->

# Mathematical derivation of Classical Linear Regression Model

<figure>
  <img src="F1.png" alt="F1.png">
  <figcaption>图1 推导过程 1</figcaption>
</figure>


<figure>
  <img src="F2.png" alt="F2.png">
  <figcaption>图2 推导过程 2</figcaption>
</figure>



# Brief introduction to GLM
在经典线性回归模型（Classical Linear Regression Model）中，响应变量 $Y$ 是连续型随机变量。模型通常假设，在给定自变量后，响应变量服从正态分布，并且不同样本之间相互独立、具有相同的方差：

$$
Y_i\mid X_i
\sim
N(\mu_i,\sigma^2)
$$

其中：

$$
\mu_i=X_i^\mathrm{T}\beta
$$

广义线性模型（Generalized Linear Model，GLM）则进一步扩展了经典线性回归的适用范围。例如，当响应变量服从 Bernoulli 分布，即：

$$
Y_i\in\{0,1\}
$$

此时经典线性回归就不再适合，因为线性预测量 $X_i^\mathrm{T}\beta$ 可以取任意实数，而 Bernoulli 分布的条件均值实际上是一个概率，只能位于 $0$ 和 $1$ 之间。

因此，GLM 引入了链接函数（link function），将响应变量的条件均值与线性预测量联系起来：

$$
g(\mu_i)
=
\eta_i
=
X_i^\mathrm{T}\beta
$$

其中：

$$
\mu_i
=
E(Y_i\mid X_i)
$$

等价地：

$$
\mu_i
=
g^{-1}(X_i^\mathrm{T}\beta)
$$

也就是说，真正将实数范围内的线性预测量映射到条件均值合法范围的是逆链接函数 $g^{-1}$。经典 GLM 通常要求响应变量的条件分布属于指数分布族，并允许方差随均值变化：

$$
\operatorname{Var}(Y_i\mid X_i)
=
\phi V(\mu_i)
$$

因此，不同样本可以具有不同的条件方差。

GLM 的参数估计同样可以从最大似然估计出发。对对数似然函数求一阶导，可以得到得分函数：

$$
U(\beta)
=
\frac{\partial \ell(\beta)}{\partial\beta}
$$

对于 GLM，得分函数可以写成：

$$
U(\beta)
=
X^\mathrm{T}D\Sigma^{-1}(Y-\mu)
$$

其中：

$$
D
=
\operatorname{diag}
\left(
\frac{d\mu_i}{d\eta_i}
\right)
$$

$$
\Sigma
=
\operatorname{diag}
\left(
\operatorname{Var}(Y_i\mid X_i)
\right)
$$

极大似然估计需要满足：

$$
U(\hat\beta)=0
$$

但是由于 $\mu$ 是 $\beta$ 的非线性函数，一般无法像经典线性回归那样直接得到一次性的闭式解，因此需要迭代求解。这个过程大致可以从下面三个角度理解。

第一种思路，是把 GLM 的得分函数改写成加权最小二乘的一阶条件。

定义权重矩阵：

$$
W
=
D\Sigma^{-1}D
$$

并构造伪响应变量：

$$
z
=
X\beta+D^{-1}(Y-\mu)
$$

则可以得到：

$$
U(\beta)
=
X^\mathrm{T}W(z-X\beta)
$$

在第 $t$ 次迭代中，根据当前的 $\beta^{(t)}$ 计算 $W^{(t)}$ 和 $z^{(t)}$，然后将它们暂时固定，求解一次加权最小二乘：

$$
\beta^{(t+1)}
=
\left(
X^\mathrm{T}W^{(t)}X
\right)^{-1}
X^\mathrm{T}W^{(t)}z^{(t)}
$$

虽然每一步都有加权最小二乘的解析解，但是 $W^{(t)}$ 和 $z^{(t)}$ 都依赖于当前的参数，因此需要不断迭代。这个过程称为迭代加权最小二乘法（Iteratively Reweighted Least Squares，IRLS）。

将上式展开，可以得到：

$$
\beta^{(t+1)}
=
\beta^{(t)}
+
\left(
X^\mathrm{T}W^{(t)}X
\right)^{-1}
U\left(\beta^{(t)}\right)
$$

这个更新形式实际上就是 Fisher scoring。因此，IRLS 可以看作 Fisher scoring 的加权最小二乘表达。

第二种思路，是直接计算对数似然函数的二阶导数，得到 Hessian 矩阵：

$$
H(\beta)
=
\frac{\partial^2\ell(\beta)}
{\partial\beta\partial\beta^\mathrm{T}}
$$

然后使用 Newton–Raphson 方法更新参数：

$$
\beta^{(t+1)}
=
\beta^{(t)}
-
H\left(\beta^{(t)}\right)^{-1}
U\left(\beta^{(t)}\right)
$$

Newton–Raphson 的思想是在当前位置附近，用二次函数近似原来的对数似然函数，然后跳到这个局部二次近似的极值点。

第三种思路，是在 Newton–Raphson 的基础上，用 Hessian 的条件期望代替实际的 Hessian。

Fisher 信息矩阵定义为：

$$
\mathcal{I}(\beta)
=
-E
\left[
H(\beta)\mid X
\right]
$$

将：

$$
H(\beta)
\approx
-\mathcal{I}(\beta)
$$

代入 Newton–Raphson 更新公式，可以得到 Fisher scoring：

$$
\beta^{(t+1)}
=
\beta^{(t)}
+
\mathcal{I}\left(\beta^{(t)}\right)^{-1}
U\left(\beta^{(t)}\right)
$$

对于一般的链接函数，Fisher scoring 相当于使用期望曲率代替当前观测数据对应的实际曲率，因此可以看作对 Newton–Raphson 的一种修改或近似。

而当 GLM 使用典范链接函数时，线性预测量等于指数分布族的自然参数，此时通常有：

$$
H(\beta)
=
-\mathcal{I}(\beta)
$$

因此：

$$
\text{Newton--Raphson}
=
\text{Fisher scoring}
=
\text{IRLS}
$$

至少在每一步的参数更新公式上完全一致。

总的来说，经典线性回归可以看作 GLM 的一个特殊情况，而 GLM 则通过改变响应变量的条件分布和链接函数，将线性模型推广到了二分类、计数数据等更加广泛的任务中。




# Last
学习这部分内容时，我最大的收获并不是 OLS 的解析解，而是对凸优化有了一个更直观的理解。以前我一直不明白，为什么求解最优点时还要去判断 Hessian 矩阵是否正定。后来结合方向导数（directional derivative）的推导才意识到，Hessian 矩阵描述的是函数在各个方向上的曲率：如果 Hessian 正定，那么函数沿任意方向的二阶导数都大于零，也就意味着目标函数是严格凸的，因此梯度为零的点一定是唯一的全局最小值。(粗浅的理解)

回过头来看，一个看似简单的线性回归模型，其实已经包含了统计学、线性代数、矩阵微积分和凸优化等多个领域的基础知识，也算是给后续学习 GLM 打下了一个不错的基础，relly man? hahaha