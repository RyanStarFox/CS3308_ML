# HW1-part2

## 3 (10 points) k-mean vs CL

实现了EM-RPCL，效果如下：

在k值大于实际k值时，多余的cluster将会被推远，饿死





![emrpcl](./images/rpcl_em_comparison.png)

原始数据中，有3簇

当使用5簇去拟合的时候，依旧拟合出了存活的3簇和饿死的2簇，符合预期。



## 4 (20 points) model selection of GMM

实验流程：

```mermaid
flowchart LR
A["通过GMM构造数据"]-->B[EM算法<br>训练]-->C[AIC/BIC<br>确定簇数]-->D[分析比较]
A-->E["VBEM算法<br>一边训练一边确定簇数"]-->D
```

- AIC/BIC：在不同的$k$值下训练，再选择合适的k值
  - 惩罚函数：
    - $\text{AIC} = -\ln p + d$
    - $\text{BIC} = -\ln p+\dfrac{d\ln N}2$
    - $p$为最大似然，$d$为参数量，$N$为数据点的数量
- VBEM算法：在训练过程中通过后验分布自动压缩不必要的簇

算法比较：

| 方法 |       训练次数        |        倾向        |          自动选择簇数          |
| :--: | :-------------------: | :----------------: | :----------------------------: |
| AIC  | 与候选$k$的数量一样多 | 偏过拟合，簇数偏大 |       需要给k的取值范围        |
| BIC  | 与候选$k$的数量一样多 |  偏简单，簇数偏小  |       需要给k的取值范围        |
| VBEM |  一次训练中动态选择k  |         /          | 自动选择<br>可以给上限$k_\max$ |

因此从算力节约和最终效果上来看，使用VBEM最好。

以下例子中，sample_size = 100：

RandomSeed = 100，原始k = 5时与上文的分析一致，如下：

![image1](./images/overall_plotting_100_5_10.png)



同时，也有例外，

例如RandomSeed = 42，原始k = 5时，AIC与BIC范围均为[2,15] 时，AIC和BIC对k的估计同时偏高，如下图：

![image1](./images/overall_plotting_42_5_10.png)

例如RandomSeed = 100，原始k = 7时，AIC与BIC范围均为[2,15] 时，AIC和BIC对k的估计同时偏小，如下图：

![image1](./images/overall_plotting_100_7_15.png)