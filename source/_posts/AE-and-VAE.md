---
title: Limitations of AE and How VAE Works
date: 2026-12-20 23:53:46
tags:
  - Deep Learning
  - VAE
mathjax: true
---

# 1 Introduction

之前一直好奇 VAE，尤其是好奇名字里的 **“Variational”** 到底是什么意思。最近正好看了篇发表在 *Bioinformatics* 上的文章——*scLDM: a conditional diffusion framework for single-cell perturbation prediction*，用到了 VAE，那就索性从头推导一下吧。

这次的 blog 采用一个新形式：我先在 A4 纸上推导，再让 Codex 把手稿整理成 LaTeX，补上示意图和必要的过渡说明。7 页手写原稿完整放在文末，可以左右滑动查看。

这篇笔记沿着一条线展开：**AE 为什么不方便直接用来生成数据 → 引入潜变量模型 → 用变分推断近似后验 → 推导 ELBO → 得到可以训练的 VAE loss。**

<!-- more -->

# 2 Limitations of AutoEncoder

## 2.1 AE 在学习什么？

先从最普通的 Autoencoder（AE）开始。给定输入 $x\in\mathbb{R}^D$，encoder 把它映射到一个低维表示 $z\in\mathbb{R}^d$，decoder 再将这个表示还原到输入空间。这里考虑常见的 $d<D$ 情形。

{% raw %}
$$
\begin{aligned}
f_\phi &: \mathbb{R}^D\longrightarrow\mathbb{R}^d, &z&=f_\phi(x),\\
g_\theta &: \mathbb{R}^d\longrightarrow\mathbb{R}^D, &\hat{x}&=g_\theta(z).
\end{aligned}
$$
{% endraw %}

其中，$\phi$ 和 $\theta$ 分别是 encoder 与 decoder 的参数。重建结果 $\hat{x}$ 和原输入 $x$ 的维度相同。

<figure class="vae-illustration"><a href="{% asset_path ae-flow.svg %}" target="_blank" rel="noopener"><img src="{% asset_path ae-flow.svg %}" width="1160" height="340" alt="AE：输入经 encoder 压缩为一个潜在向量，再由 decoder 重建输入" loading="lazy" decoding="async"></a><figcaption>AE 的编码与重建：矩形表示向量，收缩与扩张的梯形分别表示 encoder 和 decoder。</figcaption></figure>

对于单个样本，可以用平方误差衡量重建得好不好：

{% raw %}
$$
\ell(x_i,\hat{x}_i)=\lVert x_i-\hat{x}_i\rVert_2^2.
$$
{% endraw %}

对于包含 $N$ 个样本的数据集，训练目标就是：

{% raw %}
$$
\begin{aligned}
\mathcal{L}_{\mathrm{AE}}(\theta,\phi)
&=\frac{1}{N}\sum_{i=1}^N\lVert x_i-\hat{x}_i\rVert_2^2\\
&=\frac{1}{N}\sum_{i=1}^N\lVert x_i-g_\theta(f_\phi(x_i))\rVert_2^2,\\
(\theta^*,\phi^*)&\in\underset{\theta,\phi}{\arg\min}\;\mathcal{L}_{\mathrm{AE}}(\theta,\phi).
\end{aligned}
$$
{% endraw %}

也就是说，AE 希望输入经过一次“压缩—还原”之后，仍然尽可能接近原来的自己。

## 2.2 重建得好，不代表可以随便采样

上面的目标只要求 $g_\theta(f_\phi(x_i))\approx x_i$，并没有规定这些潜在表示应该服从什么分布。

想象一个二维 latent space：训练样本的编码集中在 A、C 两片区域，而它们之间的 B 区域几乎没有被覆盖。decoder 在 A、C 附近接受过训练，但我们随意在 B 区域取一个点，未必能得到合理的输出。这就是我在手稿第 2 页画的示意图想表达的意思。

<figure class="vae-illustration"><a href="{% asset_path latent-space.svg %}" target="_blank" rel="noopener"><img src="{% asset_path latent-space.svg %}" width="860" height="520" alt="AE 潜在空间的概念示意：两簇训练编码之间，金色叉号标记的采样点缺少训练支持" loading="lazy" decoding="async"></a><figcaption>两簇编码对应手稿中的 A、C 区域，金色叉号对应 B 区域中的采样点。若自行选择一个分布 p(z) 采样，采样点可能落在训练编码稀少的区域。这是概念示意，不是实际训练结果。</figcaption></figure>

因此，普通 AE 的困难并不是“完全不能生成新样本”，而是：**重建目标本身没有给出一个方便采样、且与训练编码相匹配的潜在分布。** 在已知编码之间插值也许有效，但仅凭重建误差小，不能保证任意采样或插值都有效。

VAE 接下来要做的，是把这个问题放进一个概率生成模型中。它明确指定潜变量的先验，并学习如何从潜变量生成数据。不过，这也不意味着 VAE 会自动消除所有空洞，或保证每一个采样结果都很好。

# 3 The Principles of Variational AutoEncoder

## 3.1 从重建输入，到建模数据分布

假设数据集 $\mathcal{D}=\{x_1,\ldots,x_N\}$ 中的样本独立同分布地来自 $p_{\mathrm{data}}(x)$。我们希望学习一个生成分布 $p_\theta(x)$，使它能够描述这些数据。

最大似然估计的出发点是：让观察到的这些数据在模型下尽可能“有可能出现”。

{% raw %}
$$
\begin{aligned}
L(\theta;\mathcal{D})&=\prod_{i=1}^N p_\theta(x_i),\\
\log L(\theta;\mathcal{D})&=\sum_{i=1}^N\log p_\theta(x_i),\\
\theta_{\mathrm{MLE}}&\in\underset{\theta}{\arg\max}\;\sum_{i=1}^N\log p_\theta(x_i).
\end{aligned}
$$
{% endraw %}

为了构造 $p_\theta(x)$，引入潜变量 $z$。生成过程分成两步：

{% raw %}
$$
z\sim p(z)=\mathcal{N}(0,I_d),\qquad x\sim p_\theta(x\mid z).
$$
{% endraw %}

这里，$p(z)$ 是预先选定的先验分布，$p_\theta(x\mid z)$ 是 decoder 定义的条件分布。因此，联合分布与边缘分布分别为：

{% raw %}
$$
\begin{aligned}
p_\theta(x,z)&=p_\theta(x\mid z)p(z),\\
p_\theta(x)&=\int p_\theta(x\mid z)p(z)\,\mathrm{d}z.
\end{aligned}
$$
{% endraw %}

注意，VAE 的 decoder 定义的是**分布**。在后面的高斯例子中，神经网络输出的是这个分布的均值，而不只是一个没有概率含义的重建向量。

## 3.2 难点在哪里？

把边缘分布代回最大似然目标，会得到：

{% raw %}
$$
\sum_{i=1}^N\log p_\theta(x_i)
=\sum_{i=1}^N\log\int p_\theta(x_i\mid z)p(z)\,\mathrm{d}z.
$$
{% endraw %}

当 decoder 是非线性神经网络时，这个积分通常没有容易计算的解析形式。另一个自然的问题是：已经看到一个 $x$，哪些 $z$ 可能生成了它？根据 Bayes 公式：

{% raw %}
$$
p_\theta(z\mid x)=\frac{p_\theta(x\mid z)p(z)}{p_\theta(x)}.
$$
{% endraw %}

这个真实后验也包含刚才难以计算的分母 $p_\theta(x)$。于是，我们找一个容易处理的分布 $q_\phi(z\mid x)$ 来近似它。

## 3.3 “Variational” 到底是什么意思？

先固定生成模型参数 $\theta$。变分推断的想法是：从一个可处理的分布族 $\mathcal{Q}$ 中，找出最接近真实后验的分布，例如最小化下面的 KL 散度：

{% raw %}
$$
q^*\in\underset{q\in\mathcal{Q}}{\arg\min}\;
D_{\mathrm{KL}}\bigl(q(z\mid x)\Vert p_\theta(z\mid x)\bigr).
$$
{% endraw %}

变分法可以从**泛函分析**的角度理解：普通函数将数值映射为数值，而泛函将函数映射为标量。对于固定的目标分布，上面的 KL 散度可以看作以概率密度函数 $q$ 为输入、以一个标量为输出的泛函。变分推断就是在允许的分布范围内寻找合适的 $q$，使这个 KL 散度尽可能小。

例如，选取对角高斯分布族：

{% raw %}
$$
\mathcal{Q}=\left\{
\mathcal{N}\bigl(\mu,\operatorname{diag}(\sigma^2)\bigr):
\mu\in\mathbb{R}^d,\;\sigma\in\mathbb{R}_{>0}^d
\right\}.
$$
{% endraw %}

这时，寻找一个分布就转化成了寻找均值 $\mu$ 与标准差 $\sigma$。VAE 再向前走一步：让同一个 encoder 根据不同输入，输出各自的分布参数：

{% raw %}
$$
q_\phi(z\mid x)=\mathcal{N}\!\left(
\mu_\phi(x),\operatorname{diag}\bigl(\sigma_\phi^2(x)\bigr)
\right).
$$
{% endraw %}

## 3.4 一步一步推导 ELBO

从近似后验与真实后验之间的 KL 开始。为简化这一段的公式，记 $q=q_\phi(z\mid x)$，$\mathbb{E}_q$ 表示对该分布取期望。

{% raw %}
$$
\begin{aligned}
D_{\mathrm{KL}}\bigl(q_\phi(z\mid x)\Vert p_\theta(z\mid x)\bigr)
&=\int q_\phi(z\mid x)\log\frac{q_\phi(z\mid x)}{p_\theta(z\mid x)}\,\mathrm{d}z\\
&=\mathbb{E}_q\!\left[\log q_\phi(z\mid x)-\log p_\theta(z\mid x)\right].
\end{aligned}
$$
{% endraw %}

代入 Bayes 公式，并把对数展开：

{% raw %}
$$
\begin{aligned}
D_{\mathrm{KL}}\bigl(q_\phi(z\mid x)\Vert p_\theta(z\mid x)\bigr)
&=\mathbb{E}_q[\log q_\phi(z\mid x)]
-\mathbb{E}_q\!\left[\log\frac{p_\theta(x\mid z)p(z)}{p_\theta(x)}\right]\\
&=\mathbb{E}_q[\log q_\phi(z\mid x)]-\mathbb{E}_q[\log p_\theta(x\mid z)]\\
&\quad-\mathbb{E}_q[\log p(z)]+\log p_\theta(x)\\
&=\log p_\theta(x)
+\mathbb{E}_q\!\left[\log\frac{q_\phi(z\mid x)}{p(z)}\right]
-\mathbb{E}_q[\log p_\theta(x\mid z)]\\
&=\log p_\theta(x)
+D_{\mathrm{KL}}\bigl(q_\phi(z\mid x)\Vert p(z)\bigr)
-\mathbb{E}_q[\log p_\theta(x\mid z)].
\end{aligned}
$$
{% endraw %}

其中 $x$ 是已经观察到的输入，所以 $\log p_\theta(x)$ 与积分变量 $z$ 无关，可以直接移出期望。整理后得到：

{% raw %}
$$
\begin{aligned}
\log p_\theta(x)
&=D_{\mathrm{KL}}\bigl(q_\phi(z\mid x)\Vert p_\theta(z\mid x)\bigr)\\
&\quad+\mathbb{E}_{q_\phi(z\mid x)}[\log p_\theta(x\mid z)]
-D_{\mathrm{KL}}\bigl(q_\phi(z\mid x)\Vert p(z)\bigr).
\end{aligned}
$$
{% endraw %}

由于 KL 散度非负，后面两项构成了对数边缘似然的下界。我们将其记为 **Evidence Lower Bound（ELBO）**：

{% raw %}
$$
\begin{aligned}
\operatorname{ELBO}(x;\theta,\phi)
&=\mathbb{E}_{q_\phi(z\mid x)}[\log p_\theta(x\mid z)]
-D_{\mathrm{KL}}\bigl(q_\phi(z\mid x)\Vert p(z)\bigr),\\
\log p_\theta(x)&\geq\operatorname{ELBO}(x;\theta,\phi).
\end{aligned}
$$
{% endraw %}

下界与真实对数似然之间的差距，恰好就是后验近似误差：

{% raw %}
$$
\log p_\theta(x)-\operatorname{ELBO}(x;\theta,\phi)
=D_{\mathrm{KL}}\bigl(q_\phi(z\mid x)\Vert p_\theta(z\mid x)\bigr).
$$
{% endraw %}

**这里有一个需要特别小心的地方。** 固定 $\theta$ 时，$\log p_\theta(x)$ 不随 $\phi$ 改变，所以最大化 ELBO 与最小化后验 KL 等价：

{% raw %}
$$
\underset{\phi}{\arg\max}\;\operatorname{ELBO}(x;\theta,\phi)
=\underset{\phi}{\arg\min}\;
D_{\mathrm{KL}}\bigl(q_\phi(z\mid x)\Vert p_\theta(z\mid x)\bigr).
$$
{% endraw %}

但是，当 $\theta$ 也变化时，这个 KL 差距本身也可能变化。因此，**一般不能把“最大化 ELBO”写成与“最大化真实对数似然”完全等价。** VAE 实际上联合优化 $\theta$ 和 $\phi$，提高一个可计算的变分下界；当近似后验等于真实后验时，下界才是紧的。

训练时习惯最小化 loss，因此取 ELBO 的负值：

{% raw %}
$$
\begin{aligned}
\mathcal{L}_{\mathrm{VAE}}(x;\theta,\phi)
&=-\operatorname{ELBO}(x;\theta,\phi)\\
&=\underbrace{-\mathbb{E}_{q_\phi(z\mid x)}[\log p_\theta(x\mid z)]}_{\text{reconstruction term}}
+\underbrace{D_{\mathrm{KL}}\bigl(q_\phi(z\mid x)\Vert p(z)\bigr)}_{\text{prior KL term}}.
\end{aligned}
$$
{% endraw %}

## 3.5 Reconstruction loss 为什么会变成 MSE？

MSE 并不是所有 VAE 都必须使用的重建损失，它来自具体的观测分布假设。这里沿用手稿中的连续数据例子，假设 decoder 定义一个各向同性高斯分布：

{% raw %}
$$
p_\theta(x\mid z)=\mathcal{N}\bigl(g_\theta(z),\sigma_x^2 I_D\bigr).
$$
{% endraw %}

$g_\theta(z)$ 是 decoder 输出的均值；$\sigma_x^2$ 是观测方差，与 encoder 输出的潜变量方差 $\sigma_\phi^2(x)$ 不同。这里先把观测方差固定。于是：

{% raw %}
$$
\log p_\theta(x\mid z)
=-\frac{D}{2}\log(2\pi\sigma_x^2)
-\frac{1}{2\sigma_x^2}\lVert x-g_\theta(z)\rVert_2^2.
$$
{% endraw %}

取负期望后：

{% raw %}
$$
\begin{aligned}
-\mathbb{E}_{q_\phi(z\mid x)}[\log p_\theta(x\mid z)]
&=\frac{1}{2\sigma_x^2}\mathbb{E}_{q_\phi(z\mid x)}\!\left[\lVert x-g_\theta(z)\rVert_2^2\right]+C,\\
C&=\frac{D}{2}\log(2\pi\sigma_x^2).
\end{aligned}
$$
{% endraw %}

因此，在固定方差的高斯假设下，重建项等价于一个带系数的平方误差期望，加上与网络参数无关的常数。如果把观测方差也作为可学习参数，这个 $C$ 就不能直接丢掉。其他数据类型需要选择相应的 likelihood，而不是一律套用 MSE。

## 3.6 KL 项为什么有解析解？

这里的近似后验是对角高斯，先验是标准高斯。省略 $\mu$、$\sigma$ 对输入 $x$ 和参数 $\phi$ 的依赖，有：

{% raw %}
$$
q_\phi(z\mid x)=\mathcal{N}\bigl(\mu,\operatorname{diag}(\sigma^2)\bigr),
\qquad p(z)=\mathcal{N}(0,I_d).
$$
{% endraw %}

由于两者都按维度分解，可以分别计算每一维的对数密度比：

{% raw %}
$$
\log\frac{q_\phi(z\mid x)}{p(z)}
=\frac12\sum_{j=1}^d\left[
-\log\sigma_j^2-\frac{(z_j-\mu_j)^2}{\sigma_j^2}+z_j^2
\right].
$$
{% endraw %}

在 $q_\phi(z\mid x)$ 下，$\mathbb{E}_q[(z_j-\mu_j)^2]=\sigma_j^2$，且 $\mathbb{E}_q[z_j^2]=\mu_j^2+\sigma_j^2$，所以：

{% raw %}
$$
D_{\mathrm{KL}}\bigl(q_\phi(z\mid x)\Vert p(z)\bigr)
=\frac12\sum_{j=1}^d\left(\mu_j^2+\sigma_j^2-\log\sigma_j^2-1\right).
$$
{% endraw %}

这项不需要通过采样估计，可以直接由 encoder 输出的均值与方差计算。

## 3.7 从期望到 Monte Carlo 采样

把两项合起来，得到手稿中的单样本目标：

{% raw %}
$$
\begin{aligned}
\mathcal{L}_{\mathrm{VAE}}(x;\theta,\phi)
&=\frac{1}{2\sigma_x^2}\mathbb{E}_{q_\phi(z\mid x)}\!\left[\lVert x-g_\theta(z)\rVert_2^2\right]\\
&\quad+\frac12\sum_{j=1}^d\left(\mu_j^2+\sigma_j^2-\log\sigma_j^2-1\right)+C.
\end{aligned}
$$
{% endraw %}

剩下的重建期望仍然不容易精确计算，可以用 Monte Carlo 采样近似：

{% raw %}
$$
\begin{aligned}
z^{(m)}&\sim q_\phi(z\mid x),\qquad m=1,\ldots,M,\\
\mathbb{E}_{q_\phi(z\mid x)}\!\left[\lVert x-g_\theta(z)\rVert_2^2\right]
&\approx\frac1M\sum_{m=1}^M\lVert x-g_\theta(z^{(m)})\rVert_2^2.
\end{aligned}
$$
{% endraw %}

<figure class="vae-illustration"><a href="{% asset_path vae-flow.svg %}" target="_blank" rel="noopener"><img src="{% asset_path vae-flow.svg %}" width="1350" height="520" alt="VAE：训练时 encoder 输出均值和标准差，确定近似后验分布，采样潜在向量后由 decoder 重建" loading="lazy" decoding="async"></a><figcaption>Encoder 输出均值与标准差，从对应的近似后验中采样 z，再由 decoder 得到重建均值。下方虚线表示近似后验与先验之间的 KL 正则项；钟形曲线仅作一维高斯示意。</figcaption></figure>

## 3.8 最终训练目标，以及如何生成新样本

取 $M=1$、固定 $\sigma_x^2=1$，并丢掉常数项，就得到常见的单样本随机损失估计：

{% raw %}
$$
\widehat{\mathcal{L}}_{\mathrm{VAE}}(x)
=\frac12\lVert x-g_\theta(z)\rVert_2^2
+\frac12\sum_{j=1}^d\left(\mu_j^2+\sigma_j^2-\log\sigma_j^2-1\right).
$$
{% endraw %}

对大小为 $B$ 的 mini-batch，可以取样本平均：

{% raw %}
$$
\begin{aligned}
z_i&\sim q_\phi(z\mid x_i),\\
\widehat{\mathcal{L}}_{\mathrm{batch}}
&=\frac1B\sum_{i=1}^B\left[
\frac12\lVert x_i-g_\theta(z_i)\rVert_2^2
+\frac12\sum_{j=1}^d\left(\mu_{ij}^2+\sigma_{ij}^2-\log\sigma_{ij}^2-1\right)
\right].
\end{aligned}
$$
{% endraw %}

训练时，我们用 $x$ 得到近似后验，再采样并重建。**生成新样本时则不需要 encoder**，直接：

{% raw %}
$$
z\sim\mathcal{N}(0,I_d),\qquad x_{\mathrm{new}}\sim p_\theta(x\mid z).
$$
{% endraw %}

如果只输出 $g_\theta(z)$，得到的是条件均值；严格从上面的高斯观测模型生成样本，还应加入观测噪声：$x_{\mathrm{new}}=g_\theta(z)+\sigma_x\eta$，其中 $\eta\sim\mathcal{N}(0,I_D)$，且与 $z$ 独立。

# 4 Conclusion

VAE 的重建项和 KL 正则项，都来自负的变分下界，即 $-\mathrm{ELBO}$。

也终于明白名字里的 “Variational” 在说什么了。它的核心是对难以求解的后验做变分近似，而不只是给 AE 的潜在表示加一点噪声。

终于也是真正弄明白了 VAE 是咋工作的，原理是什么。我记得费曼说过：“I learned very early the difference between knowing the name of something and knowing something.” 知道一个事物的名字跟真正了解一个事物之间的差距太大了。

# 5 Raw Derivations · 手写推导

下面是这次推导的 7 页 A4 原稿。**左右滑动，或使用箭头和页码切换；点击图片可以打开原图放大查看。**

整理说明：正文统一了符号，修正了第 1 页重建输出的维度，以及第 6 页将最大化 ELBO 与最大化真实似然直接等同的表述；补充了高斯 KL 的中间步骤。第 7 页最后的 batch 损失本意是求平均，手稿漏写了除以 batch 大小 $B$，正文已修正。原图保持原样，方便对照。

{% raw %}
<handwritten-gallery class="derivation-gallery" role="region" aria-label="AE 与 VAE 的 7 页手写推导">
  <div class="derivation-gallery__toolbar">
    <span class="derivation-gallery__eyebrow">FROM MY NOTEBOOK</span>
    <span class="derivation-gallery__counter" aria-live="polite" aria-atomic="true">1 / 7</span>
  </div>
  <div class="derivation-gallery__track" tabindex="0" aria-label="手写推导图片，使用左右方向键或滑动翻页">
{% endraw %}
<figure class="derivation-gallery__page" id="ae-notes-1"><a href="{% asset_path 1.jpg %}" target="_blank" rel="noopener" aria-label="打开第 1 页原图"><img src="{% asset_path 1.jpg %}" alt="第 1 页：AE 的 encoder、decoder 与重建损失推导" loading="lazy" decoding="async" width="3024" height="4032"></a><figcaption>01 / AE 的结构与重建目标</figcaption></figure>
<figure class="derivation-gallery__page" id="ae-notes-2"><a href="{% asset_path 2.jpg %}" target="_blank" rel="noopener" aria-label="打开第 2 页原图"><img src="{% asset_path 2.jpg %}" alt="第 2 页：AE 潜在空间中缺少训练支持的区域示意" loading="lazy" decoding="async" width="3024" height="4032"></a><figcaption>02 / 潜在空间与 AE 的局限</figcaption></figure>
<figure class="derivation-gallery__page" id="ae-notes-3"><a href="{% asset_path 3.jpg %}" target="_blank" rel="noopener" aria-label="打开第 3 页原图"><img src="{% asset_path 3.jpg %}" alt="第 3 页：数据分布、最大似然估计与潜变量生成过程" loading="lazy" decoding="async" width="3024" height="4032"></a><figcaption>03 / 最大似然与潜变量模型</figcaption></figure>
<figure class="derivation-gallery__page" id="ae-notes-4"><a href="{% asset_path 4.jpg %}" target="_blank" rel="noopener" aria-label="打开第 4 页原图"><img src="{% asset_path 4.jpg %}" alt="第 4 页：边缘似然积分、Bayes 后验与变分近似" loading="lazy" decoding="async" width="3024" height="4032"></a><figcaption>04 / 难以计算的后验</figcaption></figure>
<figure class="derivation-gallery__page" id="ae-notes-5"><a href="{% asset_path 5.jpg %}" target="_blank" rel="noopener" aria-label="打开第 5 页原图"><img src="{% asset_path 5.jpg %}" alt="第 5 页：变分分布族、encoder 参数化与后验 KL 的逐步展开" loading="lazy" decoding="async" width="3024" height="4032"></a><figcaption>05 / Variational 与 KL 展开</figcaption></figure>
<figure class="derivation-gallery__page" id="ae-notes-6"><a href="{% asset_path 6.jpg %}" target="_blank" rel="noopener" aria-label="打开第 6 页原图"><img src="{% asset_path 6.jpg %}" alt="第 6 页：ELBO 下界及高斯重建损失，正文修正了原稿中的优化等价关系" loading="lazy" decoding="async" width="3024" height="4032"></a><figcaption>06 / ELBO 与重建项</figcaption></figure>
<figure class="derivation-gallery__page" id="ae-notes-7"><a href="{% asset_path 7.jpg %}" target="_blank" rel="noopener" aria-label="打开第 7 页原图"><img src="{% asset_path 7.jpg %}" alt="第 7 页：高斯 KL 的解析式、Monte Carlo 估计及 batch 损失" loading="lazy" decoding="async" width="3024" height="4032"></a><figcaption>07 / KL 解析解与最终 loss</figcaption></figure>
{% raw %}
  </div>
  <nav class="derivation-gallery__nav" aria-label="手写推导翻页">
    <button type="button" data-gallery-prev aria-label="上一页" hidden>←</button>
    <a href="#ae-notes-1" aria-label="第 1 页" aria-current="true">1</a>
    <a href="#ae-notes-2" aria-label="第 2 页">2</a>
    <a href="#ae-notes-3" aria-label="第 3 页">3</a>
    <a href="#ae-notes-4" aria-label="第 4 页">4</a>
    <a href="#ae-notes-5" aria-label="第 5 页">5</a>
    <a href="#ae-notes-6" aria-label="第 6 页">6</a>
    <a href="#ae-notes-7" aria-label="第 7 页">7</a>
    <button type="button" data-gallery-next aria-label="下一页" hidden>→</button>
  </nav>
</handwritten-gallery>
{% endraw %}
