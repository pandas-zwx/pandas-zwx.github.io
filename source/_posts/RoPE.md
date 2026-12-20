---
title: RoPE的数学原理及代码实现
date: 2026-06-12 16:11:29
categories:
  - 机器学习(搬运自我的简书)
tags:
  - PositionEncoding
mathjax: true
---

这部分的内容是在 2025年 11 月发布在简书上的，现在搬运到我的 blog 上面。

# 1 起源
由于经典的位置编码，也就是正弦余弦位置编码，主要是给每个 token 加上一个绝对位置表示。它告诉模型“这个 token 在第几个位置”，但是没有直接把“两个 token 相隔多远”写进 attention 计算中。因此，模型需要从数据中间接学习相邻词、远距离词等相对位置关系。RoPE 的改进点在于，它不是简单地把位置编码加到 token embedding 上，而是在计算 attention 的时候，对 query 和 key 做旋转变换。这样一来，attention score 中会自然带有两个 token 之间的相对位置信息。也就是说，模型在判断两个 token 是否相关时，不只看它们的语义，也会更直接地感知它们之间的距离。


<!-- more -->

# 2 数学原理
我们期望找到一个函数，使得
<figure>
  <img src="image1.png" alt="image1.png">
  <figcaption>图1 image1.png</figcaption>
</figure>



我就不卖关子了，现在我们都知道了这个函数就是一个旋转矩阵：
<figure>
  <img src="image2.png" alt="image2.png">
  <figcaption>图2 旋转矩阵</figcaption>
</figure>

什么是旋转矩阵呢？
<figure>
  <img src="image3.png" alt="image3.png">
  <figcaption>图3 旋转矩阵</figcaption>
</figure>


那么证明一下，为什么旋转矩阵能够编码相对位置：
<figure>
  <img src="image4.png" alt="image4.png">
  <figcaption>图4 旋转矩阵与相对位置</figcaption>
</figure>

为了便于在计算机上计算，旋转矩阵的计算还能再简化一下：
<figure>
  <img src="image5.png" alt="image5.png">
  <figcaption>图5 旋转矩阵的简化计算</figcaption>
</figure>

下面演示一下如何旋转Query：
<figure>
  <img src="image6.png" alt="image6.png">
  <figcaption>图6 旋转Query</figcaption>
</figure>
其中我用了线性代数中的分块矩阵来表示了一下矩阵乘法。

那么最终回到注意力分数上来，使用我们这个方法，能否将注意力分数表示成关于相对位置差的函数呢？
<figure>
  <img src="image7.png" alt="image7.png">
  <figcaption>图7 注意力分数表示成关于相对位置差的函数</figcaption>
</figure>


# 3 代码实现：
```

import torch
import numpy as np
import matplotlib.pyplot as plt


def precompute_rope_freqs(dim: int, seq_len: int, theta: float = 10000.0):
    """
    预计算 RoPE 的 cos 和 sin 缓存。

    返回:
        cos: [seq_len, dim]
        sin: [seq_len, dim]
    """
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2).float() / dim))

    positions = torch.arange(seq_len).float()

    # [seq_len, dim // 2]
    angles = torch.outer(positions, freqs)

    # 每个二维子空间的角度重复两次，对应一组中的两个维度
    angles = angles.repeat_interleave(2, dim=-1)

    return torch.cos(angles), torch.sin(angles)


def precompute_sinusoidal_pe(dim: int, seq_len: int, theta: float = 10000.0):
    """
    预计算经典 Transformer 的 sinusoidal positional encoding。

    返回:
        pe: [seq_len, dim]
    """
    positions = torch.arange(seq_len).float().unsqueeze(1)

    div_term = 1.0 / (theta ** (torch.arange(0, dim, 2).float() / dim))

    pe = torch.zeros(seq_len, dim)

    pe[:, 0::2] = torch.sin(positions * div_term)
    pe[:, 1::2] = torch.cos(positions * div_term)

    return pe


def rotate_half(x):
    """
    对最后一维做二维旋转中的 [-y, x] 操作。
    """
    dim = x.shape[-1]
    original_shape = x.shape

    x = x.view(*x.shape[:-1], dim // 2, 2)

    x1 = x[..., 0]
    x2 = x[..., 1]

    x_rot = torch.stack([-x2, x1], dim=-1)

    return x_rot.reshape(*original_shape)


def apply_rope(x, cos, sin):
    """
    对 x 应用 RoPE。

    x:   [seq_len, dim]
    cos: [seq_len, dim]
    sin: [seq_len, dim]
    """
    return x * cos + rotate_half(x) * sin


def plot_rope_and_sinusoidal_score_vs_relative_position(
    dim=256,
    seq_len=512,
    query_position=256,
    theta=10000.0,
):
    """
    对比 RoPE 和经典 sinusoidal positional encoding 中，
    attention score 与相对位置的关系。

    为了观察位置影响，这里令所有位置的 q_base 和 k_base 都相同。
    """
    torch.manual_seed(0)

    q_base = torch.ones(dim)
    k_base = torch.ones(dim)

    q = q_base.unsqueeze(0).repeat(seq_len, 1)
    k = k_base.unsqueeze(0).repeat(seq_len, 1)

    key_positions = torch.arange(seq_len)
    relative_positions = key_positions - query_position

    # -------------------------
    # 1. RoPE
    # -------------------------
    cos, sin = precompute_rope_freqs(dim, seq_len, theta)

    q_rope = apply_rope(q, cos, sin)
    k_rope = apply_rope(k, cos, sin)

    rope_scores = q_rope @ k_rope.T / np.sqrt(dim)
    rope_score_for_fixed_query = rope_scores[query_position]

    # -------------------------
    # 2. 经典 sinusoidal PE
    # -------------------------
    pe = precompute_sinusoidal_pe(dim, seq_len, theta)

    # 经典位置编码是：token embedding + position encoding
    q_sin = q + pe
    k_sin = k + pe

    sin_scores = q_sin @ k_sin.T / np.sqrt(dim)
    sin_score_for_fixed_query = sin_scores[query_position]

    # -------------------------
    # 3. plot
    # -------------------------
    plt.figure(figsize=(12, 5))

    plt.plot(
        relative_positions.numpy(),
        rope_score_for_fixed_query.numpy(),
        label="RoPE"
    )

    plt.plot(
        relative_positions.numpy(),
        sin_score_for_fixed_query.numpy(),
        label="Sinusoidal PE"
    )

    plt.title("Attention Score vs Relative Position")
    plt.xlabel("Relative Position: key position - query position")
    plt.ylabel("Attention Score")
    plt.legend()
    plt.grid()
    plt.show()


plot_rope_and_sinusoidal_score_vs_relative_position()



```


# 4 Figures
固定一个 query 位置，看它和所有 key 位置的 score，并且 q 和 k都是torch.ones(dim)。
<figure>
  <img src="attention_rp.png" alt="attention_rp.png">
  <figcaption>图8 注意力分数与相对位置</figcaption>
</figure>

从图中也可以看到，经典 sinusoidal positional encoding 在相对位置为 0 的地方同样会出现峰值。这说明正弦余弦位置编码本身确实包含相对位置信息。区别在于，经典位置编码是通过加法混入 token embedding 中，而 RoPE 是直接作用在 query 和 key 上，使 attention score 的位置部分天然依赖于相对位置差。