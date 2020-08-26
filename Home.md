# RoboMaster 2020 人工智能挑战赛感知部分
<img src="https://github.com/DRL-CASIA/Perception/blob/master/images/logo.png" alt="Logo" width="200" height="200" align="center">

- [机器人感知部分](#机器人感知部分)
   - [雷达检测](#雷达检测)
   - [相机检测](#相机检测)
   - [位置获取](#位置获取)
- [哨兵感知部分](##哨兵感知部分)
  	- [检测模型](#检测模型)
  	- [Robot分类模型](#Robot分类模型)
  	- [位置获取](#位置获取)
  	- [姿态估计](#姿态估计)
  	- [基于卡尔曼的多机器人轨迹预测](#基于卡尔曼的多机器人轨迹预测)

## 机器人感知部分

机器人的感知算法架构包括雷达检测、前视相机检测和后视相机检测。感知算法流程为：雷达通过点云和地图匹配检测障碍物，前视相机和后视相机分别经过基于图像的检测方法得到障碍物位置信息。三者的检测结果经过融合后发送给控制节点。

<p align="center"><img src="https://github.com/DRL-CASIA/Perception/blob/master/images/robot_sense_wiki/snap01720..jpg" width="48%" align=middle/>

### 雷达检测

#### 1 检测算法流程

激光雷达检测模块是利用激光雷达数据和地图数据，检测出地图上没有标出的障碍物。检测算法的核心思想是利用ICP方法将当前采集到的激光雷达数据和地图数据做匹配，对于没有匹配到地图上的点，采用聚类的方法计算点簇，作为检测到的物体，从而计算物体的空间坐标。

<p align="center"><img src="https://github.com/DRL-CASIA/Perception/blob/master/images/robot_sense_wiki/snap01721..jpg" width="35%" align=middle />

激光雷达检测算法的输入为激光雷达数据、定位数据、传感器配置数据；算法的输出为动态障碍物点云、当前匹配到地图的点云和检测到的运动物体。

#### 2 检测结果

<p align="center"><img src="https://github.com/DRL-CASIA/Perception/blob/master/images/robot_sense_wiki/snap01722..jpg" width="28%" align=middle />

雷达检测速度为0.001s，而雷达的采集频率为12Hz。检测距离精度误差是6.8%。

雷达检测的效果如下，图中本车的角度和位置，白色的点是雷达检测到的Robot。本车跟随检测到的Robot移动。

<p align="center"><img src="https://github.com/DRL-CASIA/Perception/blob/master/images/robot_sense_wiki/laser 00_00_03-00_01_21 00_00_00-00_00_30.gif" width="53%" align=middle />

### 相机检测

#### 1 检测算法流程

如图所示，图像检测模块包括前视相机和后视相机2个传感器，采集的图像输入到Yolov3-tiny网络，输出检测结果，采用tensorRT加速，检测速度达到100Hz以上。对于前视相机，采用深度学习检测机器人和装甲板，结合传统方法提取灯条具体位置解算机器人相对于相机坐标系下的距离，发送给云台控制设计模块。后视相机主要目的是为了弥补前视相机和激光雷达的视野盲区，通过检测算法，检测结果反馈给控制节点。

<p align="center"><img src="https://github.com/DRL-CASIA/Perception/blob/master/images/robot_sense_wiki/snap01723..jpg" width="50%" align=middle />

#### 2 装甲板检测算法

##### 2.1 算法流程

算法采用Yolov3-tiny网络对敌方装甲板位置进行检测，画出矩形框，然后再将矩形框区域作为ROI区域进行裁剪，再将裁剪完成后的图片输入到一个图片分类网络，用于识别装甲板上的数字。另外，由于Yolov3-tiny网络识别目标之后只能确定矩形区域，不同角度时无法完全贴合装甲板形状，因此再将裁剪完成后的图片利用传统方法对灯条进行检测，以灯条的外轮廓为准，画出四边形框，然后根据相机内外参数计算出目标物体与相机之间的距离，用作射击的参数。 

<p align="center"><img src="https://github.com/DRL-CASIA/Perception/blob/master/images/robot_sense_wiki/snap01724..jpg" width="47%" align=middle />

##### 2.2 装甲板检测结果

<p align="center"><img src="https://github.com/DRL-CASIA/Perception/blob/master/images/robot_sense_wiki/snap01726..jpg" width="30%" align=middle />

其中Yolo检测速度达到100Hz以上，检测平均准确率mAP达到96%，整体检测速度8ms。距离解算的误差随着距离本车相机的远近有差异，如图所示，在距离本车2m的时候，误差0.3m以内，距离本车越远，误差越大。

<p align="center"><img src="https://github.com/DRL-CASIA/Perception/blob/master/images/robot_sense_wiki/monocular.jpg" width="50%" align=middle />

装甲板检测效果如下:

<p align="center"><img src="https://github.com/DRL-CASIA/Perception/blob/master/images/robot_sense_wiki/armor_ 00_00_00-00_00_47 00_00_00-00_00_30.gif" width="55%" align=middle />

#### 3 装甲板分类算法

提取的YOLO检测框经过卷积分类网络，分成5个类别：红1，红2，蓝1，蓝2和死车。

<p align="center"><img src="https://github.com/DRL-CASIA/Perception/blob/master/images/robot_sense_wiki/snap01727..jpg" width="50%" align=middle />

### 位置获取

#### 1 基于激光雷达的定位算法 

对于不同位置，激光雷达扫描到静态障碍物的可能性也是不同的，从而引起激光雷达的数据分布的不同。因此，当收集到一帧激光雷达数据时，对于地图上的不同位置，收集到的数据符合当前激光雷达数据分布的可能性也是不同的，而数据分布最吻合的位置，是当前最有可能出现的位置。因此，基于激光雷达的定位算法核心在于根据当前激光雷达数据，计算不同位置出现这种数据的可能性。 

当前激光雷达测量模型实现中采用的是概率机器人一书中的似然域模型。 该部分的算法实现在官方公布的框架中基本实现。除此之外，官方在实现时与标准的粒子滤波（蒙特卡洛定位）有部分不同，官方采用的是Augmentd_MCL算法，该算法加入了似然的长期因子![](http://latex.codecogs.com/svg.latex?\alpha_{slow})和短期因子
![](http://latex.codecogs.com/svg.latex?\alpha_{fast})，用来缓解定位算法在某些情况下定位失败的情况，具体参考概率机器人P206-207。


粒子滤波的算法流程如下：

Algorithm MCL(![](http://latex.codecogs.com/svg.latex?{X_{t-1}}), ![](http://latex.codecogs.com/svg.latex?{\mu_t}), 
![](http://latex.codecogs.com/svg.latex?{z_t})):

![](http://latex.codecogs.com/svg.latex?{\overline{X_t}={X}_t=0})

for ![](http://latex.codecogs.com/svg.latex?{m=1}) to ![](http://latex.codecogs.com/svg.latex?{M}):

![](http://latex.codecogs.com/svg.latex?{x_t^{[m]}={\rm{motion\\_update}}(\mu_t,x_{t-1}^{[m]})})

![](http://latex.codecogs.com/svg.latex?{w_t^{[m]}={\rm{sensor\\_update}}(z_t,x_{t-1}^{[m]})})

​![](http://latex.codecogs.com/svg.latex?{\overline{X}=\overline{X}+<{x_t^{[m]}},{w_t^{[m]}}>})

end for

for ![](http://latex.codecogs.com/svg.latex?{m=1}) to ![](http://latex.codecogs.com/svg.latex?{M}):

draw ![](http://latex.codecogs.com/svg.latex?{x_t^{[m]}}) from ![](http://latex.codecogs.com/svg.latex?{\overline{X}_t}) with probability 
![](http://latex.codecogs.com/svg.latex?{\propto{w_t^{[m]}}})

​![](http://latex.codecogs.com/svg.latex?{X_t=X_t+x_t^{[m]}})

end for

return ![](http://latex.codecogs.com/svg.latex?{X_t})

#### 2 基于相机的定位算法

在常用的机器人系统中，二维码经常被用于视觉辅助定位，密歇根大学开发了一套非常稳定的二维码检测系统AprilTag，被各种机器人广泛使用。该系统可以根据检测相机图像中的二维码以及相机的内参，计算相机和二维码的相对姿态。在当前的机器人系统中，也采用了AprilTag检测库，进行检测二维码在相机中的位姿。由于二维码在场地中的位置是固定且已知的，因此可以推算相机在场地中的位置。从而得到机器人的定位。 

算法流程如图所示：

<p align="center"><img src="https://github.com/DRL-CASIA/Perception/blob/master/images/robot_sense_wiki/snap01730..jpg" width="37%" align=middle />

算法输入为相机参数和相机图片，算法输出为数组形式的二维码检测结果、图片形式的二维码检测、geometry_msgs形式的检测结果。

检测结果如图所示：

<p align="center"><img src="https://github.com/DRL-CASIA/Perception/blob/master/images/robot_sense_wiki/snap01731..jpg" width="37%" align=middle />

#### 3 多目标距离融合

融合过程如下：

<p align="center"><img src="https://github.com/DRL-CASIA/Perception/blob/master/images/robot_sense_wiki/snap01733..jpg" width="35%" align=middle />

如图所示，前视相机图像检测目标和激光雷达检测目标的距离融合得到前方270度范围内的Robot。雷达检测的点投影到相机坐标系，若机器人区域有雷达点，则得到机器人的位置；后视相机得到后方100度内机器人。两者对重叠区域融合，传输给控制节点。重叠区域存在2个机器人位置小于1m内，合并其结果，采用用雷达距离。

<p align="center"><img src="https://github.com/DRL-CASIA/Perception/blob/master/images/robot_sense_wiki/snap01734..jpg" width="33%" align=middle />

## 哨兵感知部分
### 检测模型
#### 1 检测算法流程

基于yolov3-boosting算法的检测流程：

<p align="center"><img src="https://github.com/DRL-CASIA/Perception/blob/master/images/yolo/snap01711..jpg" width="95%" align=middle />

优化后的yolov3-boosting是在原始yolov3模型的基础上进行残差块和卷积通道剪枝得到的，剪枝后的模型在保证原有精度的情况下，具有更少的计算量和更快的前向推理速度。在yolov3模型中，anchor框的预测机制是：与真值IOU最大的单个anchor框参与预测；而此在剪枝过程中借鉴了yolov4中anchor的处理方式：大于一定IOU阈值的anchor框都参与预测。这样做可以保证剪枝前稀疏训练的精度，进而保证剪枝过程中对应剪枝部分判断的准确性。得到剪枝模型后，该模型可以输出每帧图片的机器人和装甲板检测框坐标，并进行配对。

#### 2 模型剪枝流程

如图所示，Yolov3模型的剪枝位置分为残差模块剪枝和卷积通道剪枝。

<p align="center"><img src="https://github.com/DRL-CASIA/Perception/blob/master/images/yolo/snap01714..jpg" width="38%" align=middle />

剪枝的流程是先进行残差模块剪枝，再进行迭代式的卷积通道剪枝。两个位置的剪枝步骤均是针对性的稀疏训练→剪枝→微调。

<p align="center"><img src="https://github.com/DRL-CASIA/Perception/blob/master/images/yolo/snap01713..jpg" width="60%" align=middle />



##### 2.1 残差模块剪枝的具体流程

 残差模块剪枝的具体流程如下：

<p align="center"><img src="https://github.com/DRL-CASIA/Perception/blob/master/images/yolo/snap01715..jpg" width="%" align=middle />

首先在残差模块前手动加入参数$\lambda$：
$$
R^{i+1}=R^i+\lambda^i F^i (R^i,W^i)
$$


式中，$R^{i+1}$ 为第$i$个残差模块的输出，$R^i$为第$i$个残差模块的输入，$F^i (R^i,W^i)$为残差模块的计算函数，$\lambda^i$为加在该残差模块之前的权重参数，如下图所示。

<p align="center"><img src="https://github.com/DRL-CASIA/Perception/blob/master/images/yolo/resnet.jpg" width="20%" align=middle />

通过对$\lambda$实现L1正则化对其进行稀疏训练，添加$\lambda$参数正则项之后的loss函数为：

$$
L{\rm{ = }}\sum\limits_{(x,y)} {l(f(x,W,\lambda ),y) + \eta {{\left\| \lambda  \right\|}_1}}
$$
式中，$l(f(x,W,\lambda ),y)$为加入$\lambda$参数后的loss函数，$ \eta {{\left\| \lambda  \right\|}_1}$为$\lambda$参数的L1正则项。

稀疏训练后$\lambda$的排序代表残差模块的重要性排序，根据此顺序确定λ剪枝阈值，剪掉小于阈值的$\lambda$对应的残差模块。

##### 2.2 卷积通道剪枝的具体流程

卷积通道剪枝的具体流程如下：

<p align="center"><img src="https://github.com/DRL-CASIA/Perception/blob/master/images/yolo/snap01716..jpg" width="80%" align=middle />

在通道剪枝中，用每层卷积层后的BN层的$\gamma$系数作为稀疏训练的对象，BN层的计算公式为：

$$
\hat z = \frac{{{z_{in}} - {\mu _B}}}{{\sqrt {\sigma _B^2 + \varepsilon } }},{z_{out}} = \gamma \hat z + \beta
$$
对$\gamma$实现L1正则化，对其进行稀疏训练，添加*$\gamma$*正则项之后的loss函数为：

$$
L = \sum\limits_{(x,y)} {l(f(x,W),y) + \xi {{\left\| \gamma  \right\|}_1}}
$$
式中，$l(f(x,W),y)$为原始loss函数，$\xi {{\left\| \gamma  \right\|}_1}$为*$\gamma$*的L1正则项。

稀疏训练后的*$\gamma$*值的排序代表其对应通道的重要性排序，根据此排序确定阈值，剪掉小于阈值的$\gamma$对应的卷积通道。此过程可以迭代进行，直到剪到合适的计算量和精度。

#### 3 模型检测结果

<p align="center"><img src="https://github.com/DRL-CASIA/Perception/blob/master/images/yolo/snap01735..jpg" width="55%" align=middle />

表中的剪枝yolov3-boosting-1模型是进行1次残差模块剪枝1次卷积通道剪枝的结果；剪枝yolov3-boosting-2s模型是进行了1次残差模块剪枝2次卷积通道剪枝的结果。


模型运行效果：

<center class="half">
    <img src="https://github.com/DRL-CASIA/Perception/blob/master/images/yolo/0820_00_00_21-00_00_34.gif" width="45%"/>
    <img src="https://github.com/DRL-CASIA/Perception/blob/master/images/yolo/0820_test_5 00_00_21-00_00_34.gif" width="45%"/>
</center>