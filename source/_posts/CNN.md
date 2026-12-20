---
title: 卷积神经网络
date: 2026-06-12 11:13:08
categories:
  - 机器学习(搬运自我的简书)
tags:
  - CNN
mathjax: true
---

CNN的部分是在 2025年 9 月发在简书上了，现在搬运到我的 blog 上面。



# 1 CNN中的一些重要的概念

## 1.1 
关于卷积，就是卷积核（kernel）在figure上移动，对应位置相乘然后求和（加权和）再加一个 bias 。

## 1.2
关于池化，分为最大池化和平均池化，是一种下采样（降维），池化核（不知道能否这样叫），会计算它所覆盖的面积下的最大值/平均值。

<!-- more -->

## 1.3
关于经过卷积或者池化之后，产生的特征图的维度的计算：
输出尺寸 = (输入尺寸 - 卷积核尺寸 + 2 * 填充) / 步幅 + 1 
填充由padding控制，步幅由stride控制，由上面的公式我们可以计算出输出的特征值的尺寸。

## 1.4
self.conv1 = nn.Conv2d(1, 32, kernel_size=3, stride=1, padding=1) 
这行代码要仔细理解哦，输入1通道，输出32通道。因为数据集是黑白的，也就是单通道，所以是1，如果是彩色的就是RGB三通道。输出通道是32要怎么理解呢？实际上就是32个卷积核，分别在图片上滑动得到的32张特征图。
即：
模型有 32 个卷积核；
每个卷积核的形状是 [输入通道, 高度, 宽度] = [1, 3, 3]；
每个卷积核会在整张输入图像上滑动（卷积操作），再加上 bias, 生成一张 特征图；
最终 32 个卷积核就得到 32 张特征图，对应输出的 32 个通道。

如果输入是彩色图像（RGB）:

输入通道会是 3；
那么每个卷积核的形状就是 [3, 3, 3]，每个卷积核会在 3 个通道上同时做卷积，然后再加上一个 bias，得到一个输出通道的 feature map；
输出通道数仍然可以自由设置，比如 32，则输出 32 张 feature map。

## 1.5
1×1的卷积核:
1×1 的卷积核可以在不改变高度和宽度的前提下，改变通道数量。这个特性蛮有用。

转置卷积（transposed convolution）
转置卷积使用在上采样过程中，可以理解成卷积矩阵的转置矩阵，让输出的特征图尺寸增加。




# 2 CNN demo

```
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms
import matplotlib.pyplot as plt

# 1. 数据加载与预处理
transform = transforms.Compose([
    transforms.ToTensor(),  # 转为张量
    transforms.Normalize((0.5,), (0.5,))  # 归一化到 [-1, 1]
])

# 加载 MNIST 数据集
train_dataset = datasets.MNIST(root='./data', train=True, transform=transform, download=True)
test_dataset = datasets.MNIST(root='./data', train=False, transform=transform, download=True)

train_loader = torch.utils.data.DataLoader(dataset=train_dataset, batch_size=64, shuffle=True)
test_loader = torch.utils.data.DataLoader(dataset=test_dataset, batch_size=64, shuffle=False)

# 2. 定义 CNN 模型
class SimpleCNN(nn.Module):
    def __init__(self):
        super(SimpleCNN, self).__init__()
        # 定义卷积层
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, stride=1, padding=1)  # 输入1通道，输出32通道
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1)  # 输入32通道，输出64通道
        # 定义全连接层
        self.fc1 = nn.Linear(64 * 7 * 7, 128)  # 展平后输入到全连接层
        self.fc2 = nn.Linear(128, 10)  # 10 个类别
        
        # 用于控制是否可视化
        self.visualize = False

    def forward(self, x):
        if self.visualize:
            self.visualize_feature_map(x, 'Input Image', "./")

        # 第一层卷积 + ReLU
        x = F.relu(self.conv1(x))  
        if self.visualize:
            self.visualize_feature_map(x, 'Conv1', "./")
        
        # 最大池化
        x = F.max_pool2d(x, 2)     
        if self.visualize:
            self.visualize_feature_map(x, 'MaxPool1', "./")

        # 第二层卷积 + ReLU
        x = F.relu(self.conv2(x))  
        if self.visualize:
            self.visualize_feature_map(x, 'Conv2', "./")
        
        # 最大池化
        x = F.max_pool2d(x, 2)     
        if self.visualize:
            self.visualize_feature_map(x, 'MaxPool2', "./")

        # 展平
        x = x.view(-1, 64 * 7 * 7) 
        x = F.relu(self.fc1(x))    # 全连接层 + ReLU
        x = self.fc2(x)            # 最后一层输出
        return x
    
    # 可视化特征图的函数
    def visualize_feature_map(self, feature_map, layer_name, save_path=None):
        # the shape of feature map  is (batch_size, channels, height, width)
        # feature_map[0] is the first image in the batch,so its shape is (channels, height, width)
        feature_map = feature_map[0]
        
        # num_channels is the number of channels in the feature map, like 32 or 64
        num_channels = feature_map.size(0)

        images_per_row = 8
        num_rows = (num_channels + images_per_row - 1) // images_per_row

        plt.figure(figsize=(15, num_rows * 2))
        for i in range(num_channels):
            # plt.subplot() 是 matplotlib 中的一个函数，用于将多个子图（subplot）放置在一个图形窗口中
            plt.subplot(num_rows, images_per_row, i+1)
            # plt.imshow() 是 matplotlib 中用于显示图像的函数
            feature_image = feature_map[i].cpu().detach().numpy() 
            feature_image = (feature_image + 1) / 2
            plt.imshow(feature_image, cmap='gray')
            plt.axis('off')
        # plt.suptitle is used to set the title for the entire figure
        plt.suptitle(f'{layer_name} Feature Maps', fontsize=16)

        if save_path:
            plt.savefig(f"{save_path}/{layer_name}_feature_maps.png")
            print(f"Feature maps of {layer_name} saved to {save_path}/{layer_name}_feature_maps.png")
        else:
            plt.show()

# 创建模型实例
model = SimpleCNN()

# 3. 定义损失函数与优化器
criterion = nn.CrossEntropyLoss()  # 多分类交叉熵损失
optimizer = optim.SGD(model.parameters(), lr=0.01, momentum=0.9)

# 4. 模型训练
num_epochs = 5
model.train()  # 设置模型为训练模式

for epoch in range(num_epochs):
    total_loss = 0
    for images, labels in train_loader:
        outputs = model(images)  
        loss = criterion(outputs, labels)  

        optimizer.zero_grad()  
        loss.backward()  
        optimizer.step()  

        total_loss += loss.item()

    print(f"Epoch [{epoch+1}/{num_epochs}], Loss: {total_loss / len(train_loader):.4f}")

# 5. 模型测试
model.eval()  # 设置模型为评估模式
model.visualize = False  

correct = 0
total = 0

with torch.no_grad():  # 关闭梯度计算
    for images, labels in test_loader:
        outputs = model(images)
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

accuracy = 100 * correct / total
print(f"Test Accuracy: {accuracy:.2f}%")


# visualize the feature map of each layer for one image
model.visualize = True  
dataiter = iter(test_loader)
images, labels = next(dataiter)

one_image = images[2].unsqueeze(0)
one_image_label = labels[2]
one_image.shape
one_image_label.shape

outputs = model(one_image)



# visualize result of test
model.visualize = False  
dataiter = iter(test_loader)
images, labels = next(dataiter)
outputs = model(images)
_, predicted = torch.max(outputs, 1)

fig, axes = plt.subplots(1, 6, figsize=(12, 4))
for i in range(6):
    axes[i].imshow(images[i].squeeze(), cmap='gray')
    axes[i].set_title(f'True: {labels[i]}\nPred: {predicted[i]}')
    axes[i].axis('off')
plt.tight_layout()
plt.show()


```


# 3 可视化特征图（feature map）

单独拎出来一个数字看看它在经过卷积层/池化层的变化，能够帮助我们理解CNN具体是怎么工作的。
<figure>
  <img src="input.png" alt="input.png">
  <figcaption>图1 input.png</figcaption>
</figure>



<figure>
  <img src="Conv1_feature_map.png" alt="Conv1_feature_map.png">
  <figcaption>图2 Conv1_feature_map.png</figcaption>
</figure>



<figure>
  <img src="Maxpool1_feature_map.png" alt="Maxpool1_feature_map.png">
  <figcaption>图3 Maxpool1_feature_map.png</figcaption>
</figure>



<figure>
  <img src="Conv2_feature_map.png" alt="Conv2_feature_map.png">
  <figcaption>图4 Conv2_feature_map.png</figcaption>
</figure>


<figure>
  <img src="Maxpool2_feature_map.png" alt="Maxpool2_feature_map.png">
  <figcaption>图5 Maxpool2_feature_map.png</figcaption>
</figure>



可以看出，特征图在不断的变得抽象，且图片中的某些细节会在某些通道中额外关注（我的理解）。


#4 测试结果的可视化

<figure>
  <img src="test_result.png" alt="test_result.png">
  <figcaption>图6 test_result.png</figcaption>
</figure>