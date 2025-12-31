#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
因子分析(FA)数据生成器
根据FA模型生成模拟数据：x = Ay + µ + e
其中 y ~ N(0, I), e ~ N(0, σ²I)
"""

import numpy as np


class FADataGenerator:
    """
    因子分析数据生成器
    按照题目要求生成FA模型数据
    """
    
    def __init__(self, N=100, n=10, m=3, sigma2=0.1, mu=None, random_state=42):
        """
        初始化FA数据生成器
        
        Parameters:
        -----------
        N : int, default=100
            样本数量
        n : int, default=10
            观测变量维度
        m : int, default=3
            潜在因子数量
        sigma2 : float, default=0.1
            噪声方差 σ²
        mu : array-like, shape (n,), optional
            均值向量，如果为None则使用零向量
        random_state : int, default=42
            随机种子
        """
        self.N = N
        self.n = n
        self.m = m
        self.sigma2 = sigma2
        self.random_state = random_state
        
        if mu is None:
            self.mu = np.zeros(n)
        else:
            self.mu = np.array(mu)
            if self.mu.shape[0] != n:
                raise ValueError(f"mu维度 {self.mu.shape[0]} 与 n={n} 不匹配")
        
        # 真实参数（用于评估）
        self.A_true = None
        self.mu_true = self.mu.copy()
        self.sigma2_true = sigma2
        
        np.random.seed(self.random_state)
    
    def generate_A(self, method='random'):
        """
        生成因子载荷矩阵 A (n×m)
        
        Parameters:
        -----------
        method : str, default='random'
            生成方法，'random'表示随机生成
            
        Returns:
        --------
        A : array-like, shape (n, m)
            因子载荷矩阵
        """
        if method == 'random':
            # 随机生成，值在[-2, 2]范围内
            A = np.random.uniform(-2, 2, size=(self.n, self.m))
        else:
            raise ValueError(f"未知的生成方法: {method}")
        
        return A
    
    def generate_data(self, A=None, return_params=False):
        """
        按照题目流程生成FA数据集
        
        Parameters:
        -----------
        A : array-like, shape (n, m), optional
            因子载荷矩阵，如果为None则随机生成
        return_params : bool, default=False
            是否返回真实参数
            
        Returns:
        --------
        X : array-like, shape (N, n)
            生成的数据矩阵
        params : dict, optional
            真实参数字典，包含A_true, mu_true, sigma2_true
        """
        # 生成或使用给定的因子载荷矩阵
        if A is None:
            self.A_true = self.generate_A()
        else:
            A = np.array(A)
            if A.shape != (self.n, self.m):
                raise ValueError(f"A矩阵形状 {A.shape} 与期望的 ({self.n}, {self.m}) 不匹配")
            self.A_true = A.copy()
        
        # 初始化数据矩阵
        X = np.zeros((self.N, self.n))
        
        # 对每个样本生成数据
        for t in range(self.N):
            # (1) 采样 y_t ~ N(0, I_m)
            y_t = np.random.multivariate_normal(
                mean=np.zeros(self.m),
                cov=np.eye(self.m)
            )
            
            # (2) 采样 e_t ~ N(0, σ²I_n)
            e_t = np.random.multivariate_normal(
                mean=np.zeros(self.n),
                cov=self.sigma2 * np.eye(self.n)
            )
            
            # (3) 计算 x_t = A*y_t + µ + e_t
            x_t = self.A_true @ y_t + self.mu + e_t
            X[t, :] = x_t
        
        if return_params:
            params = {
                'A_true': self.A_true.copy(),
                'mu_true': self.mu_true.copy(),
                'sigma2_true': self.sigma2_true,
                'N': self.N,
                'n': self.n,
                'm': self.m
            }
            return X, params
        else:
            return X
    
    def get_true_params(self):
        """
        获取真实参数
        
        Returns:
        --------
        params : dict
            真实参数字典
        """
        if self.A_true is None:
            raise ValueError("尚未生成数据，请先调用generate_data()")
        
        return {
            'A_true': self.A_true.copy(),
            'mu_true': self.mu_true.copy(),
            'sigma2_true': self.sigma2_true,
            'N': self.N,
            'n': self.n,
            'm': self.m
        }


def example_usage():
    """使用示例"""
    print("=== FA数据生成器使用示例 ===\n")
    
    # 1. 使用默认参数生成数据
    print("1. 使用默认参数生成数据")
    generator = FADataGenerator(N=100, n=10, m=3, sigma2=0.1, random_state=42)
    X, params = generator.generate_data(return_params=True)
    
    print(f"生成数据形状: {X.shape}")
    print(f"真实因子数量: {params['m']}")
    print(f"因子载荷矩阵A形状: {params['A_true'].shape}")
    print(f"噪声方差: {params['sigma2_true']}")
    print(f"数据均值: {np.mean(X, axis=0)[:5]}...")  # 显示前5个维度
    
    # 2. 使用自定义参数生成数据
    print("\n2. 使用自定义参数生成数据")
    generator2 = FADataGenerator(N=200, n=20, m=5, sigma2=0.5, random_state=123)
    X2 = generator2.generate_data()
    print(f"生成数据形状: {X2.shape}")
    
    # 3. 使用给定的A矩阵生成数据
    print("\n3. 使用给定的A矩阵生成数据")
    A_custom = np.random.randn(10, 3)
    generator3 = FADataGenerator(N=100, n=10, m=3, sigma2=0.1, random_state=456)
    X3 = generator3.generate_data(A=A_custom)
    print(f"生成数据形状: {X3.shape}")
    print(f"使用的A矩阵:\n{generator3.A_true[:3, :]}")  # 显示前3行
    
    return generator, generator2, generator3


if __name__ == "__main__":
    # 运行示例
    generators = example_usage()
    
    print("\n=== 使用说明 ===")
    print("1. 创建FADataGenerator实例，设置参数N, n, m, sigma2等")
    print("2. 调用generate_data()方法生成数据")
    print("3. 可选：使用return_params=True获取真实参数用于评估")
    print("\n详细参数说明请查看类文档字符串")


