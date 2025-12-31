# HW2-part2

## 4 (30 points) Dimensionality Reduction by FA

实现了用AIC和BIC选择合适的隐变量数。最终发现AIC和BIC在不同情况下都可以较成功地找到正确的m。

![fa_multiple_experiments](./.part2.photoasset/fa_multiple_experiments.png)

其中观察到，随着m数量的增加，不论在AIC还是在BIC下，J都是先迅速升高，但是在到达真实m之后再增加m的数量，J仅仅是微微减小。

![image-20251210161010641](./.part2.photoasset/image-20251210161010641.png)

可以看出，即使都是微微减小，BIC减小的程度更大，因此更能区分正确的m与更大的m。这是因为两者J-方程不同：

- $\text{AIC} = \ln p - d$
- $\text{BIC} =\ln p-\dfrac{d\ln N}2$

可以看出，$\text{BIC}$中多了系数$\dfrac{\ln N}2$，所以随模型参数量更大，惩罚更多。

虽然实验中没有遇到AIC/BIC算法出错的情况，但我倾向于认为BIC算法的准确性比AIC算法略高一筹。
