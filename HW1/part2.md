# HW1-part2

## 4 (20 points) model selection of GMM

实验流程：

```mermaid
flowchart LR
A["通过GMM构造数据"]-->B[EM算法<br>训练]-->C[BIC/AIC<br>确定簇数]-->D[分析比较]
A-->E["VBEM算法<br>一边训练一边确定簇数"]-->D
```

