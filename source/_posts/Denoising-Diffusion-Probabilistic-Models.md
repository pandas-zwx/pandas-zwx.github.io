---
title: Denoising Diffusion Probabilistic Models
date: 2026-06-03 20:57:07
categories:
  - 机器学习
tags:
  - Diffusion model
mathjax: true
---

# 1.Introduction
扩散模型现在大家都耳熟能详，但是扩散模型具体是如何工作的，背后的数学原理是什么，我是不清楚的。所以在这个 blog 中，我会尽力的向大家讲清楚，扩散模型是如何工作的。简而言之，扩散模型分为两个步骤，一个步骤是加噪音（add noise），加的是高斯噪音，另一个步骤是预测噪音,是使用 U-net去预测噪音。训练时，我们会随机选择一个时间步，然后把真实图片加噪到这个时间步，得到一张 noisy image。接着，把这张 noisy image 和对应的时间步输入到 U-Net 中，让 U-Net 预测加入到图片里的噪声，把模型预测的噪声和真实加入的噪声之差的 L2范数作为损失函数。在 sample 阶段，直接从高斯噪音中取样出一张 pure image，然后在 这张 纯噪音图片 上逐步去除掉这个噪音，最后生成一张图片。

再开始阅读这个 blog 之前，我需要先证明和介绍一些需要用到的结论。

<!-- more -->

# 2.Background knowledge

## 2.1 协方差矩阵为单位矩阵的高斯分布，每一个维度是相互独立的。

<figure>
  <img src="B1covariant_matrix.png" alt="B1covariant_matrix.png">
  <figcaption>图1 证明协方差矩阵为单位矩阵的高斯分布，每一个维度是相互独立的</figcaption>
</figure>

这个证明主要是为了说明，扩散模型中的 forward process 中所加的噪音ϵ，是服从N(0,I)，这个 I 是单位矩阵，也就是意味着加到每一个 pixel 的噪音相互独立。
协方差矩阵为 I，意味着，Cov(xi,xj),当 i==j时，为 1，当 i!=j时,为 0。

但是需要特别强调的一点是，如果 Cov(X,Y)==0，只能说明 X与 Y没有线性关系，但可能有非线性关系，也不能推出来 X 与 Y相互独立。
但是在高维高斯分布中，协方差矩阵为单位矩阵的时候，各个随机变量相互独立。


## 2.2 Jensen’s Inequality

<figure>
  <img src="jensen_1.png" alt="jensen_1.png">
  <figcaption>图2 Jensen’s Inequality</figcaption>
</figure>

Jensen 不等式 描述了 凸函数 的函数值与函数值的期望之间的关系。
这是一个关于凸函数的性质，那什么是凸函数呢？
从函数图像上看，连接曲线上两点的弦（线段）位于曲线的 上方（或重合）的函数是凸函数。
这个不等式将会在损失函数部分用到。


## 2.3 KL divergence（Kullback-Leibler divergence）

<figure>
  <img src="DKL_积分.png" alt="DKL_积分.png">
  <figcaption>图3 KL散度的积分形式</figcaption>
</figure>


<figure>
  <img src="DKL_expectation.png" alt="DKL_expectation.png">
  <figcaption>图4 KL散度也是期望</figcaption>
</figure>

KL 散度是用来衡量两个分布，P 和 Q 之间的相似性的，如果 P==Q，KL散度为零。

KL 散度还有以下两个性质：

<figure>
  <img src="KL_asym.png" alt="KL_asym.png">
  <figcaption>图5 KL散度的非对称性</figcaption>
</figure>

<figure>
  <img src="KLmore0.png" alt="KLmore0.png">
  <figcaption>图6 KL散度的非负性</figcaption>
</figure>

KL 散度的非负性将会在损失函数中的Evidence Lower Bound中用到。


## 2.4 KL divergence and Gaussian distribution

如果我们要衡量的两个分布 P 和 Q都是高斯分布的话，这两个高斯分布之间的 KL 散度有解析闭式解！

<figure>
  <img src="normal_KL.png" alt="normal_KL.png">
  <figcaption>图7 两个正态分布的KL散度</figcaption>
</figure>
引用自: (https://kexue.fm/archives/8512)


特别的当：
$$
\Sigma_p = \sigma_p^2 I, \quad \Sigma_q = \sigma_q^2 I
$$

有：
<figure>
  <img src="KL_normal2.png" alt="KL_normal2.png">
  <figcaption>图8 两个正态分布的特殊情况的KL散度</figcaption>
</figure>

## 2.5 U-Net architecture

<figure>
  <img src="U_net.png" alt="U_net.png">
  <figcaption>图8.2 U-Net 架构</figcaption>
</figure>

U-Net 的整体结构可以分成三部分：

1. downsample，下采样部分；
2. bottleneck，中间瓶颈层；
3. upsample，上采样部分。

downsample 也就是下采样。在这个阶段，图片的空间尺寸会逐渐变小，与此同时，通道数会逐渐增加。

这可以理解为：图片的分辨率变低了，但是每个位置包含的信息变多了。网络不再只关注很小范围内的局部像素，而是可以看到更大范围的图像内容。越往深层走，每个特征点对应原图中的区域就越大，因此模型更容易理解整体结构。

bottleneck 是 U-Net 中间最窄的部分。在这一层，图片尺寸最小，通道数最多。它可以看成是整个网络中信息最浓缩的位置。经过前面的多次下采样之后，模型已经有了比较大的感受野，所以这一层更适合提取高层语义信息和全局结构信息。

upsample 也就是上采样。在这个阶段，图片的空间尺寸会逐渐恢复，与此同时，通道数会逐渐减少。

对于扩散模型来说，U-Net 的输入通常是一张带噪声的图片，输出通常是对噪声的预测，或者是对去噪后图像的预测。因此，输出的大小需要和输入图片保持一致。所以网络不能只停留在 bottleneck 的低分辨率特征上，而必须通过上采样把空间尺寸恢复回来。

U-Net 中还有一个非常重要的设计，叫 skip connection。
在上采样过程中，网络会把下采样阶段中相同分辨率的特征图传过来，和当前上采样得到的特征结合在一起。这个设计非常关键。

skip connection 的第一个好处是保留细节信息。下采样虽然可以帮助模型理解整体结构，但是也会损失一些空间细节，比如边缘、纹理和局部位置关系。如果上采样时只依赖 bottleneck 中被压缩过的信息，恢复出来的结果可能会比较模糊。skip connection 可以把浅层的高分辨率细节直接传给后面的上采样层，帮助模型恢复更精细的图像结构。

第二个好处是融合局部信息和全局信息。浅层特征更关注局部细节，深层特征更关注整体语义。U-Net 通过 skip connection 把这两种信息结合起来：一边知道图像整体应该长什么样，一边也保留局部细节应该怎么摆放。

第三个好处是让训练更加稳定。深层网络在训练时，梯度可能会在反向传播过程中逐渐变弱。skip connection 提供了一条更短的传播路径，让前面的层更容易接收到训练信号，因此模型更容易训练。

OK，那么，为什么 U-Net 要先下采样再上采样？直接用普通 CNN 预测不行吗？

理论上，直接用普通 CNN 也可以。比如输入一张带噪声的图片，然后输出一张预测噪声，只要输入和输出尺寸一样，就可以训练。

但是普通 CNN 有一个问题：如果一直保持原图分辨率，卷积核通常只能看到比较局部的区域。比如一个小卷积核，一开始只能关注附近很小的一块区域。虽然多叠几层之后感受野会变大，但这样计算量会增加，而且模型理解大尺度结构也会更困难。

下采样的作用，就是让模型更高效地获得大范围上下文。图片尺寸变小以后，同样大小的卷积核就可以覆盖原图中更大的区域。这样模型更容易理解整张图像的布局，比如物体的大致轮廓、不同区域之间的关系，以及整体结构。

但是只下采样也不行。因为扩散模型最终要输出和输入图像一样大小的结果，所以还需要上采样，把低分辨率的高级特征一步步恢复到原始分辨率。

因此，U-Net 的设计可以理解为：先压缩，获得全局理解；再恢复，生成像素级输出。

downsample 负责扩大感受野，让模型看得更远；bottleneck 负责理解整体结构；upsample 负责恢复图像分辨率；skip connection 负责把早期的细节信息补回来。

在扩散模型中，U-Net 通常接收带噪声的图像和时间步信息，然后输出模型预测的噪声。因为输入和输出都具有图像结构，所以 U-Net 很适合作为扩散模型中的去噪网络。



# 3.Math principle of diffusion model

## 3.1 Forward process (Add Gaussian noise)

<figure>
  <img src="forward_1.png" alt="forward_1.png">
  <figcaption>图9 扩散模型的 forward process 1</figcaption>
</figure>

<figure>
  <img src="forward_2.png" alt="forward_2.png">
  <figcaption>图10 扩散模型的 forward process 2</figcaption>
</figure>


## 3.2 Reverse process

关于反向过程推导的思路，我借鉴了**Deepia**的关于 diffusion 模型的视频中的思路。

推导的思路大致是从 negative log likelihood 开始，其中用到了一些 trick，包括 Jensen’s Inequality,Evidence lower bound, KL divergence, 最后用到了辛钦大数定律(n趋近于无穷大时，算数平均数依概率收敛于期望)

**篇幅较长，其中重要的公式我会标记一下的。开始我们的推导吧！**


<figure>
  <img src="R1.jpg" alt="R1.jpg">
  <figcaption>图11 扩散模型的 Reverse process 1</figcaption>
</figure>

<figure>
  <img src="R2.jpg" alt="R2.jpg">
  <figcaption>图12 扩散模型的 Reverse process 2</figcaption>
</figure>

<figure>
  <img src="R3.jpg" alt="R3.jpg">
  <figcaption>图13 扩散模型的 Reverse process 3</figcaption>
</figure>

<figure>
  <img src="R4.jpg" alt="R4.jpg">
  <figcaption>图14 扩散模型的 Reverse process 4</figcaption>
</figure>

<figure>
  <img src="R5.jpg" alt="R5.jpg">
  <figcaption>图15 扩散模型的 Reverse process 5</figcaption>
</figure>

<figure>
  <img src="R6.jpg" alt="R6.jpg">
  <figcaption>图16 扩散模型的 Reverse process 6</figcaption>
</figure>

<figure>
  <img src="R7.jpg" alt="R7.jpg">
  <figcaption>图17 扩散模型的 Reverse process 7</figcaption>
</figure>

<figure>
  <img src="R8.png" alt="R8.png">
  <figcaption>图18 扩散模型的 Reverse process 8</figcaption>
</figure>

<figure>
  <img src="R9.jpg" alt="R9.jpg">
  <figcaption>图19 扩散模型的 Reverse process 9</figcaption>
</figure>

<figure>
  <img src="R10.jpg" alt="R10.jpg">
  <figcaption>图20 扩散模型的 Reverse process 10</figcaption>
</figure>

<figure>
  <img src="R11.jpg" alt="R11.jpg">
  <figcaption>图21 扩散模型的 Reverse process 11</figcaption>
</figure>

累死我了！！！

简而言之，最终的损失函数就是，将 predicted ϵ 和 ground truth ϵ 之差的L2范数作为损失函数。
**损失Loss越小，Ex0~qdata[p_theta(x0)]就越大**

我觉得一个比较有意思的点是：
**diffusion model是一个既 auto-regressive 又 non-autoregressive的 model，non-autoregressive是指它在每一步重建的时候是一次性生成的，autoregressive是指它在得到最终的 x0 的时候，是分成了 n 步完成的**

除此之外，我们可以看到，在反向去噪的过程中，**x_t-1实际上是从一个高斯分布中抽样出来**, 这就能够极大的丰富 diffusion model在生成图片的时候的多样性。


关于第5页的③项(原文中叫 L0)，在 DDPM 中的原文中给出了精确计算的公式：
<figure>
  <img src="R12.png" alt="R12.png">
  <figcaption>图22 L0的计算方式</figcaption>
</figure>

但是在原文中的训练中并没有这么做，而是把时间步t:从1 到 T，统一处理了：
<figure>
  <img src="R13.png" alt="R13.png">
  <figcaption>图23 实际训练的损失函数</figcaption>
</figure>
从这张图中也可以看出，预测出来的ϵ是从 x0 到 xt的总的噪音强度,而在重建的过程中是从 xt 中每一次剥离一部分的预测的总噪音。

如此，我们的数学推导部分已全部完成，如有不足还请多多包含！

下一部分是代码实现，主要是分几个模块：
1. Set up environment.
2. Set configuration parameter.
3. Prepare dataset.
4. Make a dataloader.
5. Diffusion part.
6. Model structure.
7. Train model.
8. Model inference.

Let's do it, sounds fun, right? hhh

# 4 Code implementation

## 4.1 Environment setup

```bash

eval "$(conda shell.bash hook)"

conda create -n diffusion_gpu python=3.10 -y
conda activate diffusion_gpu


pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124


conda install numpy pillow scikit-learn tqdm matplotlib -c conda-forge -y

```

## 4.2 config.py

```config.py
from dataclasses import dataclass
from pathlib import Path


# with this decrator, __init__ will be automatically generated.

@dataclass
class DataConfig:
    data_root: str = "/home/u24211510018/workspace/DL/Diffusion_model/data"

    image_size: int = 64
    batch_size: int = 16
    num_workers: int = 20
    pin_memory: bool = True

    @property
    def image_dir(self) -> str:
        return str(Path(self.data_root) / "lfw_home" / "lfw_funneled")
    
@dataclass
class DiffusionConfig:
    num_timesteps: int = 1000
    beta_start: float = 1e-4
    beta_end: float = 0.02
    
    
@dataclass
class ModelConfig:
    image_channels: int = 3
    base_channels: int = 64
    time_emb_dim: int = 256
    num_heads: int = 4

@dataclass
class TrainConfig:
    learning_rate: float = 2e-4
    weight_decay: float = 1e-4

    max_train_steps: int = 50000
    log_every: int = 20
    save_every: int = 500

    checkpoint_dir: str = "checkpoints"
    checkpoint_name: str = "unet_lfw_64.pt"

    use_amp: bool = True # auto mixed precison 
    grad_clip: float = 1.0
```



## 4.3 Download dataset
```prepare_lfw.py
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.datasets import fetch_lfw_people

from config import DataConfig


def export_lfw_to_image_folder(config: DataConfig, force: bool = False) -> None:
    output_dir = Path(config.image_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    existing_images = list(output_dir.rglob("*.png")) # recursive find images

    if len(existing_images) > 0 and not force:
        print(f"LFW images already exist in: {output_dir}")
        print(f"Number of existing images: {len(existing_images)}")
        print("Skip exporting. If you want to export again, set force=True.")
        return

    print("Downloading / loading LFW dataset...")

    lfw = fetch_lfw_people(
        data_home=config.data_root,
        color=True,
        resize=0.5,
        min_faces_per_person=0,
        download_if_missing=True,
    )
    
    print("Downloading / loading LFW dataset finished...")


if __name__ == "__main__":
    config = DataConfig()
    export_lfw_to_image_folder(config)
```



## 4.4 Make a dataloader
```dataset.py
from pathlib import Path
from typing import List

import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from torchvision import transforms
from torchvision.utils import save_image

from config import DataConfig


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}



class FaceImageDataset(Dataset):
    """
    get paths of images from data/faces/lfw 
    process image from [0-255] to [-1, 1] and resize to (image_size, image_size)
    And need a getitem function to fit for dataloder
    output:
        image shape: [3, image_size, image_size]
        image range: [-1, 1]
    """

    def __init__(self, image_dir: str, image_size: int = 64):
        self.image_dir = Path(image_dir)

        if not self.image_dir.exists():
            raise FileNotFoundError(
                f"Image directory not found: {self.image_dir}\n"
                f"Please run: python prepare_lfw.py"
            )

        self.image_paths: List[Path] = sorted(
            [
                path
                for path in self.image_dir.rglob("*")
                if path.suffix.lower() in IMAGE_EXTENSIONS # .suffix get the extension name of file, like ".jpg"
            ]
        )

        if len(self.image_paths) == 0:
            raise RuntimeError(
                f"No images found in: {self.image_dir}\n"
                f"Please run: python prepare_lfw.py"
            )

        self.transform = transforms.Compose(
            [
                transforms.Resize(image_size),
                transforms.CenterCrop(image_size),
                transforms.RandomHorizontalFlip(p=0.5), # data augmentation
                transforms.ToTensor(), # from 0-255 to 0-1
                transforms.Normalize( # from 0-1 to -1 to 1
                    mean=[0.5, 0.5, 0.5],
                    std=[0.5, 0.5, 0.5],
                ),
            ]
        )

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, index: int) -> torch.Tensor:
        image_path = self.image_paths[index]

        image = Image.open(image_path).convert("RGB")
        image = self.transform(image)

        return image


def get_dataloader(config: DataConfig, shuffle: bool = True) -> DataLoader:
    dataset = FaceImageDataset(
        image_dir=config.image_dir,
        image_size=config.image_size,
    )
    # dataset return (C, H, W)
    # dataloader automatically stack samples along the batch dimension, so the output shape is (B, C, H, W)
    dataloader = DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=shuffle,
        num_workers=config.num_workers,
        pin_memory=config.pin_memory,
        drop_last=True,
    )

    return dataloader


def denormalize(images: torch.Tensor) -> torch.Tensor:
    """
    convert [-1, 1] to [0, 1], suitable for visualization.
    """
    return (images + 1.0) / 2.0


if __name__ == "__main__":
    config = DataConfig()

    print("Image directory:", config.image_dir)

    dataloader = get_dataloader(config)

    images = next(iter(dataloader))

    print("Batch shape:", images.shape)
    print("Min value:", images.min().item())
    print("Max value:", images.max().item())

    save_image(
        denormalize(images),
        "dataset_test.png",
        nrow=4,
    )

    print("Saved image grid to: dataset_test.png")
```



## 4.5 Diffusion part
```diffusion.py
import torch
import torch.nn as nn
from torchvision.utils import save_image

from config import DataConfig, DiffusionConfig
from dataset import get_dataloader, denormalize


def linear_beta_schedule(
    num_timesteps: int,
    beta_start: float,
    beta_end: float,
) -> torch.Tensor:
    """
    linear beta schedule。

    beta_t increase linearly from beta_start to beta_end.
    
    we can also try other schedules, such as cosine schedule.
    """
    # create a tensor containing evenly spaced values from beta_start to beta_end, with num_timesteps values in total.
    return torch.linspace(beta_start, beta_end, num_timesteps)


class GaussianDiffusion(nn.Module):
    """
    Forward diffusion process(Add Guassian noise)

    目前这个文件只负责:
        1. 生成 beta / alpha / alpha_bar
        2. 根据 closed-form formula 生成 x_t

    q(x_t | x_0):
        x_t = sqrt(alpha_bar_t) * x_0
              + sqrt(1 - alpha_bar_t) * noise
    """

    def __init__(self, config: DiffusionConfig):
        # this class inherits from nn.module, so we need to call super().__init__() to initialize the parent class.
        # so we can use some function like register_buffer, which is defined in nn.module.
        super().__init__()

        betas = linear_beta_schedule(
            num_timesteps=config.num_timesteps,
            beta_start=config.beta_start,
            beta_end=config.beta_end,
        )

        alphas = 1.0 - betas
        alpha_bars = torch.cumprod(alphas, dim=0) # cumulative product

        self.num_timesteps = config.num_timesteps

        # register_buffer for some value that need be saved, moved to GPU and NOT trainable
        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alpha_bars", alpha_bars)

        self.register_buffer("sqrt_alpha_bars", torch.sqrt(alpha_bars))
        self.register_buffer(
            "sqrt_one_minus_alpha_bars",
            torch.sqrt(1.0 - alpha_bars),
        )

    def extract(
        self,
        values: torch.Tensor,
        timesteps: torch.Tensor,
        x_shape: torch.Size,
    ) -> torch.Tensor:
        """
        Get the coefficient of x0 and noise

        values shape:
            [num_timesteps], in here is  [1000]
            example:
            [alpha_bar_0, alpha_bar_1, ..., alpha_bar_999]

        timesteps shape:
            [batch_size]
            
        x_shape:
            [batch_size, C, H, W]

        output shape:
            [batch_size, 1, 1, 1] 
        """
        batch_size = timesteps.shape[0]

        out = values.gather(dim=0, index=timesteps)

        # for broadcasting to the shape of x_t
        return out.reshape(batch_size, *((1,) * (len(x_shape) - 1)))

    def q_sample(
        self,
        x_start: torch.Tensor,
        timesteps: torch.Tensor,
        noise: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Get x_t from x_0 according to the closed-form formula.

        Args:
            x_start:
                original image, x_0, shape = [B, 3, H, W], range = [-1, 1]

            timesteps:
                timestep of each image, shape = [B]

            noise:
                Gaussian noise

        Returns:
            x_t:
                image with noise, the shape of which is the same as x_start
        """
        if noise is None:
            noise = torch.randn_like(x_start)

        sqrt_alpha_bar_t = self.extract(
            self.sqrt_alpha_bars,
            timesteps,
            x_start.shape,
        )

        sqrt_one_minus_alpha_bar_t = self.extract(
            self.sqrt_one_minus_alpha_bars,
            timesteps,
            x_start.shape,
        )

        x_t = sqrt_alpha_bar_t * x_start + sqrt_one_minus_alpha_bar_t * noise

        return x_t


if __name__ == "__main__":
    data_config = DataConfig()
    diffusion_config = DiffusionConfig()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("Device:", device)

    dataloader = get_dataloader(data_config)
    diffusion = GaussianDiffusion(diffusion_config).to(device)

    # Gets the next item from the iterator, a batch
    images = next(iter(dataloader)).to(device)

    print("Original batch shape:", images.shape)
    print("Original image min:", images.min().item())
    print("Original image max:", images.max().item())

    timesteps = torch.tensor(
        [0, 50, 100, 200, 400, 600, 800, 999],
        device=device,
        dtype=torch.long,
    )

    num_steps = len(timesteps)

    one_image = images[0:1] # shape: [1, 3, H, W] 


    # repeat the same image for num_steps times, shape: [num_steps, 3, H, W]
    repeated_image = one_image.repeat(num_steps, 1, 1, 1)

    noisy_images = diffusion.q_sample(
        x_start=repeated_image,
        timesteps=timesteps
    )

    print("Repeated image shape:", repeated_image.shape)
    print("Noisy image shape:", noisy_images.shape)
    print("Noisy image min:", noisy_images.min().item())
    print("Noisy image max:", noisy_images.max().item())

    comparison = torch.cat(
        [
            denormalize(repeated_image.cpu()),
            denormalize(noisy_images.cpu()).clamp(0.0, 1.0),
        ],
        dim=0,
    )

    save_image(
        comparison,
        "diffusion_test.png",
        nrow=num_steps,
    )

    print("Saved diffusion test image to: diffusion_test.png")
    print("Top row: same original image repeated")
    print("Bottom row: same image with t = 0, 50, 100, 200, 400, 600, 800, 999")
```


<figure>
  <img src="Add_noise.png" alt="Add_noise.png">
  <figcaption>图24 逐渐加噪的过程(diffusion_test.png)</figcaption>
</figure>



## 4.6 Model structure
```model.py
import math

import torch
import torch.nn as nn

from config import ModelConfig, DiffusionConfig


def make_group_norm(num_channels: int) -> nn.GroupNorm:
    """
    choose the number of groups for GroupNorm based on num_channels.
    Groupnorm requires num_channels to be divisible by num_groups.
    """
    for num_groups in [32, 16, 8, 4, 2, 1]:
        if num_channels % num_groups == 0:
            return nn.GroupNorm(num_groups=num_groups, num_channels=num_channels)

    return nn.GroupNorm(num_groups=1, num_channels=num_channels)


class SinusoidalTimeEmbedding(nn.Module):
    """
    embedding for timestep t.

    input:
        timesteps shape: [B]

    output:
        embedding shape: [B, dim]
    """

    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        device = timesteps.device
        half_dim = self.dim // 2

        # calculate the frequencies
        exponent = -math.log(10000.0) * torch.arange(
            half_dim,
            device=device,
            dtype=torch.float32,
        ) / max(half_dim - 1, 1)

        frequencies = torch.exp(exponent)  # [half_dim]

        # t * frequency
        angles = timesteps.float()[:, None] * frequencies[None, :]  # [B, half_dim]

        # Initialize the embedding tensor
        embeddings = torch.zeros(
            timesteps.shape[0], 
            self.dim, 
            device=device, 
            dtype=torch.float32
        )
        
        # sin in the even position (0, 2, 4, ...)
        embeddings[:, 0::2] = torch.sin(angles)
        
        # cos in the odd position (1, 3, 5, ...)
        embeddings[:, 1::2] = torch.cos(angles)

        return embeddings

class ResidualBlock(nn.Module):
    """
    ResBlock

    F(x) = x + f(x)、
    
    Only change the channel number, keep the H and W unchanged, and add time embedding to the feature map.
    
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        time_emb_dim: int,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.norm1 = make_group_norm(in_channels)
        self.act1 = nn.SiLU()
        self.conv1 = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            padding=1,
        )

        self.time_mlp = nn.Sequential(
            nn.SiLU(),
            nn.Linear(time_emb_dim, out_channels),
        )

        self.norm2 = make_group_norm(out_channels)
        self.act2 = nn.SiLU()
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size=3,
            padding=1,
        )

        if in_channels != out_channels:
            # 1x1 convolution(change channel number without changing H, W) for residual connection
            self.residual_conv = nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=1,
            )
        else:
            self.residual_conv = nn.Identity()

    def forward(
        self,
        x: torch.Tensor,
        time_emb: torch.Tensor,
    ) -> torch.Tensor:
        residual = self.residual_conv(x)

        h = self.conv1(self.act1(self.norm1(x)))

        time_emb = self.time_mlp(time_emb) # [batch_size, time_emb_dim] -> [batch_size, out_channels]
        h = h + time_emb[:, :, None, None]

        h = self.conv2(self.dropout(self.act2(self.norm2(h))))

        return h + residual


class AttentionBlock(nn.Module):
    """
    Self-attention block

    input:
        x shape: [B, C, H, W]
    
    output:
        shape: [B, C, H, W]
    
    shape remains unchanged, but the content of x is updated by self-attention.

    logic:
        flatten H*W,and consider H*W as a sequence, every pixel position is a token.
    """
    
    def __init__(
        self,
        channels: int,
        num_heads: int = 4,
    ):
        super().__init__()

        self.norm = make_group_norm(channels)

        self.attention = nn.MultiheadAttention(
            embed_dim=channels,
            num_heads=num_heads,
            batch_first=True,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x

        b, c, h, w = x.shape

        x = self.norm(x)

        # [B, C, H, W] -> [B, H * W, C]
        x = x.reshape(b, c, h * w).transpose(1, 2)

        # attention_output, attention_weights = self.attention()
        x, _ = self.attention(
            x,
            x,
            x,
            need_weights=False, # Compute the attention output, but do not return the attention-weight matrix.
        )

        # [B, H * W, C] -> [B, C, H, W]
        x = x.transpose(1, 2).reshape(b, c, h, w)

        return x + residual


class Downsample(nn.Module):
    """
    H and W are halved. channels is unchanged.
    """

    def __init__(self, channels: int):
        super().__init__()

        self.conv = nn.Conv2d(
            channels,
            channels,
            kernel_size=4,
            stride=2,
            padding=1,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class Upsample(nn.Module):
    """
    H and W are doubled. channels is unchanged.
    """

    def __init__(self, channels: int):
        super().__init__()
        # channels is unchanged, but H and W are doubled.
        self.conv = nn.ConvTranspose2d(
            channels,
            channels,
            kernel_size=4,
            stride=2,
            padding=1,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class DownBlock(nn.Module):
    
    """
    
    Downblock is composed of residual blocks and attention blocks.
    so Downblock don't change the H and W, but can change the channel number. So is Upblock.
    Generates features for skip connections
    
    """
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        time_emb_dim: int,
        use_attention: bool = False,
        num_heads: int = 4,
    ):
        super().__init__()

        self.res1 = ResidualBlock(
            in_channels=in_channels,
            out_channels=out_channels,
            time_emb_dim=time_emb_dim,
        )

        self.res2 = ResidualBlock(
            in_channels=out_channels,
            out_channels=out_channels,
            time_emb_dim=time_emb_dim,
        )

        if use_attention:
            self.attention = AttentionBlock(
                channels=out_channels,
                num_heads=num_heads,
            )
        else:
            self.attention = nn.Identity()

    def forward(
        self,
        x: torch.Tensor,
        time_emb: torch.Tensor,
    ) -> torch.Tensor:
        x = self.res1(x, time_emb)
        x = self.res2(x, time_emb)
        x = self.attention(x)

        return x


class UpBlock(nn.Module):
    """
    
    Upblock is composed of residual blocks and attention blocks.
    so Upblock don't change the H and W, but can change the channel number. So is Upblock.
    Merges the main path (x) with the skip connection through concatenation.
    
    """    

    def __init__(
        self,
        in_channels: int,
        skip_channels: int,
        out_channels: int,
        time_emb_dim: int,
        use_attention: bool = False,
        num_heads: int = 4,
    ):
        super().__init__()

        self.res1 = ResidualBlock(
            in_channels=in_channels + skip_channels,
            out_channels=out_channels,
            time_emb_dim=time_emb_dim,
        )

        self.res2 = ResidualBlock(
            in_channels=out_channels,
            out_channels=out_channels,
            time_emb_dim=time_emb_dim,
        )

        if use_attention:
            self.attention = AttentionBlock(
                channels=out_channels,
                num_heads=num_heads,
            )
        else:
            self.attention = nn.Identity()

    def forward(
        self,
        x: torch.Tensor,
        skip: torch.Tensor,
        time_emb: torch.Tensor,
    ) -> torch.Tensor:
        x = torch.cat([x, skip], dim=1)

        x = self.res1(x, time_emb)
        x = self.res2(x, time_emb)
        x = self.attention(x)

        return x


class UNet(nn.Module):
    """
    U-net

    input:
        x_t shape: [B, 3, 64, 64]
        timesteps shape: [B]

    output:
        predicted_noise shape: [B, 3, 64, 64]
    """

    def __init__(self, config: ModelConfig):
        super().__init__()

        image_channels = config.image_channels
        base_channels = config.base_channels
        time_emb_dim = config.time_emb_dim
        num_heads = config.num_heads

        c1 = base_channels
        c2 = base_channels * 2
        c3 = base_channels * 4
        c4 = base_channels * 8

        # Multi-Layer Perceptron: linear transform -> activation function -> linear transform -> output

        self.time_mlp = nn.Sequential(
            SinusoidalTimeEmbedding(base_channels),
            nn.Linear(base_channels, time_emb_dim),
            nn.SiLU(),
            nn.Linear(time_emb_dim, time_emb_dim),
        )

        self.init_conv = nn.Conv2d(
            image_channels,
            c1,
            kernel_size=3,
            padding=1,
        )

        # 64 x 64
        self.down1 = DownBlock(
            in_channels=c1,
            out_channels=c1,
            time_emb_dim=time_emb_dim,
            use_attention=False,
            num_heads=num_heads,
        )
        self.downsample1 = Downsample(c1)

        # 32 x 32
        self.down2 = DownBlock(
            in_channels=c1,
            out_channels=c2,
            time_emb_dim=time_emb_dim,
            use_attention=False,
            num_heads=num_heads,
        )
        self.downsample2 = Downsample(c2)

        # 16 x 16
        self.down3 = DownBlock(
            in_channels=c2,
            out_channels=c3,
            time_emb_dim=time_emb_dim,
            use_attention=True,
            num_heads=num_heads,
        )
        self.downsample3 = Downsample(c3)

        # 8 x 8
        self.down4 = DownBlock(
            in_channels=c3,
            out_channels=c4,
            time_emb_dim=time_emb_dim,
            use_attention=True,
            num_heads=num_heads,
        )

        # middle, 8 x 8 bottleneck
        self.mid_res1 = ResidualBlock(
            in_channels=c4,
            out_channels=c4,
            time_emb_dim=time_emb_dim,
        )
        self.mid_attn = AttentionBlock(
            channels=c4,
            num_heads=num_heads,
        )
        self.mid_res2 = ResidualBlock(
            in_channels=c4,
            out_channels=c4,
            time_emb_dim=time_emb_dim,
        )

        # 8 x 8
        self.up4 = UpBlock(
            in_channels=c4,
            skip_channels=c4,
            out_channels=c3,
            time_emb_dim=time_emb_dim,
            use_attention=True,
            num_heads=num_heads,
        )
        self.upsample4 = Upsample(c3)

        # 16 x 16
        self.up3 = UpBlock(
            in_channels=c3,
            skip_channels=c3,
            out_channels=c2,
            time_emb_dim=time_emb_dim,
            use_attention=True,
            num_heads=num_heads,
        )
        self.upsample3 = Upsample(c2)

        # 32 x 32
        self.up2 = UpBlock(
            in_channels=c2,
            skip_channels=c2,
            out_channels=c1,
            time_emb_dim=time_emb_dim,
            use_attention=False,
            num_heads=num_heads,
        )
        self.upsample2 = Upsample(c1)

        # 64 x 64
        self.up1 = UpBlock(
            in_channels=c1,
            skip_channels=c1,
            out_channels=c1,
            time_emb_dim=time_emb_dim,
            use_attention=False,
            num_heads=num_heads,
        )

        self.final_norm = make_group_norm(c1)
        self.final_act = nn.SiLU()
        self.final_conv = nn.Conv2d(
            c1,
            image_channels,
            kernel_size=3,
            padding=1,
        )

    def forward(
        self,
        x: torch.Tensor,
        timesteps: torch.Tensor,
    ) -> torch.Tensor:
        time_emb = self.time_mlp(timesteps)

        x = self.init_conv(x)

        # Down path
        skip1 = self.down1(x, time_emb)          # [B, c1, 64, 64]
        x = self.downsample1(skip1)              # [B, c1, 32, 32]

        skip2 = self.down2(x, time_emb)          # [B, c2, 32, 32]
        x = self.downsample2(skip2)              # [B, c2, 16, 16]

        skip3 = self.down3(x, time_emb)          # [B, c3, 16, 16]
        x = self.downsample3(skip3)              # [B, c3, 8, 8]

        skip4 = self.down4(x, time_emb)          # [B, c4, 8, 8]

        # Middle
        x = self.mid_res1(skip4, time_emb)
        x = self.mid_attn(x)
        x = self.mid_res2(x, time_emb)           # [B, c4, 8, 8]

        # Up path
        x = self.up4(x, skip4, time_emb)         # [B, c3, 8, 8]
        x = self.upsample4(x)                    # [B, c3, 16, 16]

        x = self.up3(x, skip3, time_emb)         # [B, c2, 16, 16]
        x = self.upsample3(x)                    # [B, c2, 32, 32]

        x = self.up2(x, skip2, time_emb)         # [B, c1, 32, 32]
        x = self.upsample2(x)                    # [B, c1, 64, 64]

        x = self.up1(x, skip1, time_emb)         # [B, c1, 64, 64]

        x = self.final_conv(self.final_act(self.final_norm(x)))

        return x


def count_parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


if __name__ == "__main__":
    model_config = ModelConfig()
    diffusion_config = DiffusionConfig()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("Device:", device)

    model = UNet(model_config).to(device)

    batch_size = 4
    image_size = 64

    x = torch.randn(
        batch_size,
        model_config.image_channels,
        image_size,
        image_size,
        device=device,
    )

    timesteps = torch.randint(
        low=0,
        high=diffusion_config.num_timesteps,
        size=(batch_size,),
        device=device,
        dtype=torch.long,
    )

    output = model(x, timesteps)

    print("Input shape:", x.shape)
    print("Timesteps shape:", timesteps.shape)
    print("Output shape:", output.shape)
    print("Number of parameters:", count_parameters(model))

    target_noise = torch.randn_like(output)
    loss = torch.mean((output - target_noise) ** 2)
    loss.backward()

    print("Test loss:", loss.item())
    print("Backward test: OK")
```


## 4.7 Train process
```train.py
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.cuda.amp import autocast, GradScaler
from tqdm import tqdm

from config import DataConfig, DiffusionConfig, ModelConfig, TrainConfig
from dataset import get_dataloader
from diffusion import GaussianDiffusion
from model import UNet, count_parameters


# In this train.py, we just save the model at a certain steps, no early stopping or best model saving, just for simplicity.

def save_checkpoint(
    checkpoint_path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: GradScaler,
    step: int,
    loss: float,
) -> None:
    checkpoint = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict(),
        "step": step,
        "loss": loss,
    }

    torch.save(checkpoint, checkpoint_path)


def train() -> None:
    data_config = DataConfig()
    diffusion_config = DiffusionConfig()
    model_config = ModelConfig()
    train_config = TrainConfig()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("Device:", device)
    print("Image directory:", data_config.image_dir)

    checkpoint_dir = Path(train_config.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_path = checkpoint_dir / train_config.checkpoint_name

    dataloader = get_dataloader(data_config, shuffle=True)

    diffusion = GaussianDiffusion(diffusion_config).to(device)
    model = UNet(model_config).to(device)

    optimizer = AdamW(
        model.parameters(),
        lr=train_config.learning_rate,
        weight_decay=train_config.weight_decay,
    )

    scaler = GradScaler(
        enabled=train_config.use_amp and device.type == "cuda"
    )

    print("Number of parameters:", count_parameters(model))
    print("Max train steps:", train_config.max_train_steps)

    model.train()

    global_step = 0
    running_loss = 0.0

    progress_bar = tqdm(
        total=train_config.max_train_steps,
        desc="Training",
    )

    while global_step < train_config.max_train_steps:
        for x_start in dataloader:
            if global_step >= train_config.max_train_steps:
                break

            x_start = x_start.to(device, non_blocking=True)

            batch_size = x_start.shape[0]

            timesteps = torch.randint(
                low=0,
                high=diffusion_config.num_timesteps,
                size=(batch_size,),
                device=device,
                dtype=torch.long,
            )

            noise = torch.randn_like(x_start)

            x_noisy = diffusion.q_sample(
                x_start=x_start,
                timesteps=timesteps,
                noise=noise,
            )

            optimizer.zero_grad(set_to_none=True)

            with autocast(
                enabled=train_config.use_amp and device.type == "cuda"
            ):
                predicted_noise = model(x_noisy, timesteps)
                loss = F.mse_loss(predicted_noise, noise)

            scaler.scale(loss).backward()

            scaler.unscale_(optimizer)

            if train_config.grad_clip is not None:
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    train_config.grad_clip,
                )

            scaler.step(optimizer)
            scaler.update()

            loss_value = loss.item()
            running_loss += loss_value

            global_step += 1
            progress_bar.update(1)

            if global_step % train_config.log_every == 0:
                avg_loss = running_loss / train_config.log_every
                running_loss = 0.0

                # set_postfix can add additional information of the process bar
                progress_bar.set_postfix(
                    {
                        "step": global_step,
                        "loss": f"{avg_loss:.6f}",
                    }
                )

                print(f"Step [{global_step}/{train_config.max_train_steps}] Loss: {avg_loss:.6f}")

            if global_step % train_config.save_every == 0:
                save_checkpoint(
                    checkpoint_path=checkpoint_path,
                    model=model,
                    optimizer=optimizer,
                    scaler=scaler,
                    step=global_step,
                    loss=loss_value,
                )

                print(f"Saved checkpoint to: {checkpoint_path}")

    progress_bar.close()

    save_checkpoint(
        checkpoint_path=checkpoint_path,
        model=model,
        optimizer=optimizer,
        scaler=scaler,
        step=global_step,
        loss=loss_value,
    )

    print("Training finished.")
    print(f"Final checkpoint saved to: {checkpoint_path}")


if __name__ == "__main__":
    train()
```



## 4.8 Sample process(from pure noise to image)


```sample.py
from pathlib import Path

import torch
from torchvision.utils import save_image
from tqdm import tqdm

from config import DiffusionConfig, ModelConfig
from diffusion import GaussianDiffusion
from model import UNet
from dataset import denormalize


@torch.no_grad()
def p_sample(
    model: UNet,
    diffusion: GaussianDiffusion,
    x: torch.Tensor,
    timesteps: torch.Tensor,
) -> torch.Tensor:
    predicted_noise = model(x, timesteps)

    beta_t = diffusion.extract(diffusion.betas, timesteps, x.shape)
    alpha_t = diffusion.extract(diffusion.alphas, timesteps, x.shape)
    alpha_bar_t = diffusion.extract(diffusion.alpha_bars, timesteps, x.shape)

    sqrt_recip_alpha_t = torch.rsqrt(alpha_t) # reciprocal square root
    model_mean = sqrt_recip_alpha_t * (
        x - beta_t / torch.sqrt(1.0 - alpha_bar_t) * predicted_noise
    )

    alpha_bars_prev = torch.cat(
        [
            torch.ones(1, device=x.device),
            diffusion.alpha_bars[:-1], # delete the last one 
        ],
        dim=0,
    )

    alpha_bar_prev_t = diffusion.extract(
        alpha_bars_prev,
        timesteps,
        x.shape,
    )

    # this variance derived from true posterior q(x_{t-1} | x_t, x_0)
    posterior_variance_t = beta_t * (1.0 - alpha_bar_prev_t) / (1.0 - alpha_bar_t)
    # posterior_variance_t = torch.zeros_like(beta_t)
    posterior_variance_t = posterior_variance_t.clamp(min=1e-20)

    noise = torch.randn_like(x)

    # at t=0, we don't add noise, so the output is deterministic
    
    nonzero_mask = (timesteps != 0).float()
    nonzero_mask = nonzero_mask.reshape(x.shape[0], *((1,) * (len(x.shape) - 1)))

    x_prev = model_mean + nonzero_mask * torch.sqrt(posterior_variance_t) * noise

    return x_prev


@torch.no_grad()
def sample_with_trajectory(
    model: UNet,
    diffusion: GaussianDiffusion,
    image_size: int = 64,
    num_images: int = 8,
    image_channels: int = 3,
    device: torch.device | str = "cuda",
    save_timesteps: list[int] | None = None,
):
    """
    output:
        final_images: predicted clean image
        trajectory: dict[timestep] = images at that timestep
    """
    if save_timesteps is None:
        save_timesteps = [999, 900, 800, 700, 600, 500, 400, 300, 200, 100, 50, 0]

    save_timesteps = sorted(save_timesteps, reverse=True)

    model.eval()

    x = torch.randn(
        num_images,
        image_channels,
        image_size,
        image_size,
        device=device,
    )

    trajectory = {}

    # One point is a bit confusing: when t = 0, the image is still noisy, so we need to denoise it one more time.
    
    for t in tqdm(
        reversed(range(diffusion.num_timesteps)),
        total=diffusion.num_timesteps,
        desc="Sampling",
    ):
        timesteps = torch.full(
            size=(num_images,),
            fill_value=t,
            device=device,
            dtype=torch.long,
        )

        x = p_sample(
            model=model,
            diffusion=diffusion,
            x=x,
            timesteps=timesteps,
        )

        if t in save_timesteps:
            trajectory[t] = x.detach().cpu().clone()

    return x, trajectory


def load_checkpoint(
    checkpoint_path: str,
    model: UNet,
    device: torch.device,
) -> None:
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model"])

    print(f"Loaded checkpoint from: {checkpoint_path}")
    print(f"Checkpoint step: {checkpoint.get('step', 'unknown')}")
    print(f"Checkpoint loss: {checkpoint.get('loss', 'unknown')}")


def save_trajectory_grid(
    trajectory: dict[int, torch.Tensor],
    output_path: Path,
    num_show: int = 8,
) -> None:
    """
    
    Combine the results of different timesteps into one graph: 
    Each line corresponds to a timestep 
    Each column corresponds to a sample
    
    """
    rows = []

    for t in sorted(trajectory.keys(), reverse=True):
        images = trajectory[t][:num_show]
        images = denormalize(images).clamp(0.0, 1.0)
        rows.append(images)

    grid_tensor = torch.cat(rows, dim=0)

    save_image(
        grid_tensor,
        output_path,
        nrow=num_show,
    )


def main() -> None:
    diffusion_config = DiffusionConfig()
    model_config = ModelConfig()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    checkpoint_path = "checkpoints/unet_lfw_64.pt"
    output_dir = Path("samples")
    output_dir.mkdir(parents=True, exist_ok=True)

    diffusion = GaussianDiffusion(diffusion_config).to(device)
    model = UNet(model_config).to(device)

    load_checkpoint(
        checkpoint_path=checkpoint_path,
        model=model,
        device=device,
    )

    save_timesteps = [999, 900, 800, 700, 600, 500, 400, 300, 200, 100, 50, 0]

    final_images, trajectory = sample_with_trajectory(
        model=model,
        diffusion=diffusion,
        image_size=64,
        num_images=8,
        image_channels=model_config.image_channels,
        device=device,
        save_timesteps=save_timesteps,
    )

    final_images = final_images.clamp(-1.0, 1.0)

    final_path = output_dir / "sample_final.png"
    save_image(
        denormalize(final_images.cpu()),
        final_path,
        nrow=4,
    )

    trajectory_path = output_dir / "sample_trajectory.png"
    save_trajectory_grid(
        trajectory=trajectory,
        output_path=trajectory_path,
        num_show=8,
    )

    print(f"Saved final samples to: {final_path}")
    print(f"Saved trajectory grid to: {trajectory_path}")


if __name__ == "__main__":
    main()

```

<figure>
  <img src="sample_trajectory.png" alt="sample_trajectory.png">
  <figcaption>图25 从pure noise 逐渐 denoise 得到最终的照片(sample_trajectory.png)</figcaption>
</figure>




## 做一个小小的实验
如果在 denoise 的时候，把posterior_variance_t设置为 0，会怎么样呢？

```
# posterior_variance_t = beta_t * (1.0 - alpha_bar_prev_t) / (1.0 - alpha_bar_t)
posterior_variance_t = torch.zeros_like(beta_t)
# posterior_variance_t = posterior_variance_t.clamp(min=1e-20)

```

结果如图 26，模型丧失了 the ablity of image generation
<figure>
  <img src="no_var_sample_trajectory.png" alt="no_var_sample_trajectory.png">
  <figcaption>图26 逐步去噪过程中不加posterior_variance_t,只使用 model_mean</figcaption>
</figure>

我是用熵来理解蛮有意思的，在每一步都要使这张照片有一定的熵，熵大了系统更活跃，更能向着不同的方向发展。



# 5 Last

Very exciting — we actually generated some images from pure noise! Even though they're a bit ugly, stiff, and unnatural, we can see that our tiny model actually learned something, which proves our approach is on the right track. And as they say, "a sparrow may be small, but it has all the vital organs." In this little project, I learned how to actually train a model.

Honestly, before I started writing this blog, I had no idea what diffusion was or what role the math played in it. When I first looked at the DDPM paper, I felt a bit hopeless — way too many formulas, haha. But I pushed through it. Maybe I still don't fully understand all the theory, but I did actually learn something.




# 6 Ref

[1] https://doi.org/10.48550/arXiv.2208.11970
[2] https://doi.org/10.48550/arXiv.2006.11239
[3] https://kexue.fm/archives/8512
[4] https://doi.org/10.48550/arXiv.1505.04597


# Codes
https://github.com/pandas-zwx/TinySmallDiffusionModel