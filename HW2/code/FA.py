#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
因子分析(FA)模型的EM算法实现
实现FA模型的参数估计：A, µ, σ²
"""

import numpy as np
from scipy.linalg import inv, pinv


class FAModel:
    """
    因子分析模型
    使用EM算法估计参数
    """
    
    def __init__(self, n_factors=3, max_iter=100, tol=1e-4, random_state=42):
        """
        初始化FA模型
        
        Parameters:
        -----------
        n_factors : int, default=3
            潜在因子数量 m
        max_iter : int, default=100
            最大迭代次数
        tol : float, default=1e-4
            收敛阈值
        random_state : int, default=42
            随机种子
        """
        self.n_factors = n_factors
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state
        
        # 模型参数
        self.A = None  # 因子载荷矩阵 (n×m)
        self.mu = None  # 均值向量 (n,)
        self.sigma2 = None  # 噪声方差 (标量)
        
        # 数据维度
        self.n = None  # 观测变量维度
        self.N = None  # 样本数量
        
        # 训练状态
        self.is_fitted = False
        self.n_iter_ = 0
        self.converged_ = False
        self.log_likelihood_history = []
        
        np.random.seed(self.random_state)
    
    def _initialize_parameters(self, X):
        """
        初始化模型参数
        
        Parameters:
        -----------
        X : array-like, shape (N, n)
            输入数据
        """
        self.N, self.n = X.shape
        
        # 初始化µ为数据均值
        self.mu = np.mean(X, axis=0)
        
        # 初始化A：使用PCA的前m个主成分作为初始值
        X_centered = X - self.mu
        # 计算协方差矩阵
        cov_X = np.cov(X_centered.T)
        # 特征值分解
        eigenvals, eigenvecs = np.linalg.eigh(cov_X)
        # 选择前m个最大的特征值对应的特征向量
        idx = np.argsort(eigenvals)[::-1][:self.n_factors]
        # 初始化A为特征向量乘以特征值的平方根
        # eigenvecs[:, idx] 是 (n, m)，需要乘以 (m,) 的特征值平方根
        sqrt_eigenvals = np.sqrt(np.maximum(eigenvals[idx], 0))
        self.A = eigenvecs[:, idx] * sqrt_eigenvals[np.newaxis, :]
        
        # 初始化σ²为剩余方差的平均值
        # σ²应该等于总方差减去因子解释的方差
        total_var = np.trace(cov_X)
        factor_var = np.trace(self.A @ self.A.T)
        self.sigma2 = max((total_var - factor_var) / self.n, 0.01)
    
    def _e_step(self, X):
        """
        E步：计算后验分布 q(y|x) = N(y|μ_y|x, Σ_y|x)
        
        使用公式：
        - M = (A^T A + σ²I)^(-1)
        - E[y|x] = M A^T (x - µ)
        - Cov[y|x] = σ² M
        - E[yy^T|x] = Cov[y|x] + E[y|x] E[y|x]^T
        
        Parameters:
        -----------
        X : array-like, shape (N, n)
            输入数据
            
        Returns:
        --------
        E_y : array-like, shape (N, m)
            后验均值 E[y|x]
        E_yyT : array-like, shape (N, m, m)
            后验二阶矩 E[yy^T|x]
        """
        # 中心化数据
        X_centered = X - self.mu  # (N, n)
        
        # 计算 M = (A^T A + σ²I)^(-1)
        ATA = self.A.T @ self.A  # (m, m)
        try:
            M = inv(ATA + self.sigma2 * np.eye(self.n_factors))
        except np.linalg.LinAlgError:
            # 如果矩阵奇异，使用伪逆
            M = pinv(ATA + self.sigma2 * np.eye(self.n_factors))
        
        # 计算后验协方差 Cov[y|x] = σ² M
        Sigma_y_given_x = self.sigma2 * M  # (m, m)
        
        # 对于每个样本计算后验均值和二阶矩
        E_y = np.zeros((self.N, self.n_factors))
        E_yyT = np.zeros((self.N, self.n_factors, self.n_factors))
        
        for i in range(self.N):
            x_i = X_centered[i, :]  # (n,)
            # E[y|x] = M A^T (x - µ)
            # 其中 M = (A^T A + σ²I)^(-1)
            mu_y_given_x = M @ self.A.T @ x_i
            E_y[i, :] = mu_y_given_x
            
            # E[yy^T|x] = Cov[y|x] + E[y|x] E[y|x]^T
            E_yyT[i, :, :] = Sigma_y_given_x + np.outer(mu_y_given_x, mu_y_given_x)
        
        return E_y, E_yyT
    
    def _m_step(self, X, E_y, E_yyT):
        """
        M步：更新参数 A, µ, σ²
        
        Parameters:
        -----------
        X : array-like, shape (N, n)
            输入数据
        E_y : array-like, shape (N, m)
            后验均值
        E_yyT : array-like, shape (N, m, m)
            后验二阶矩
        """
        # 更新µ：µ_new = mean(X)
        self.mu = np.mean(X, axis=0)
        
        # 中心化数据
        X_centered = X - self.mu  # (N, n)
        
        # 更新A：A_new = (Σ_xy)(Σ_y)^(-1)
        # 其中 Σ_xy = (1/N) Σ_t (x_t - µ) E[y_t|x_t]^T
        # 和 Σ_y = (1/N) Σ_t E[y_t y_t^T|x_t]
        Sigma_xy = (X_centered.T @ E_y) / self.N  # (n, m)
        Sigma_y = np.mean(E_yyT, axis=0)  # (m, m)
        
        # A = Σ_xy Σ_y^(-1)
        try:
            self.A = Sigma_xy @ inv(Sigma_y)
        except np.linalg.LinAlgError:
            # 如果矩阵奇异，使用伪逆
            self.A = Sigma_xy @ pinv(Sigma_y)
        
        # 更新σ²：使用E-step的结果
        # σ² = (1/nN) Σ_t trace[(x_t - µ)(x_t - µ)^T - A E[y_t|x_t] (x_t - µ)^T]
        # 等价于：σ² = (1/n) trace[Σ_x - A Σ_xy^T]
        # 其中 Σ_xy = (1/N) Σ_t (x_t - µ) E[y_t|x_t]^T
        Sigma_x = (X_centered.T @ X_centered) / self.N  # (n, n)
        # Sigma_xy已经在上面计算过了：Sigma_xy = (X_centered.T @ E_y) / self.N
        
        # σ² = (1/n) * trace(Σ_x - A Σ_xy^T)
        residual_cov = Sigma_x - self.A @ Sigma_xy.T
        self.sigma2 = np.trace(residual_cov) / self.n
        
        # 确保σ²为正
        self.sigma2 = max(self.sigma2, 1e-6)
    
    def compute_log_likelihood(self, X):
        """
        计算对数似然 ln[p(X|Θ)]
        
        Parameters:
        -----------
        X : array-like, shape (N, n)
            输入数据
            
        Returns:
        --------
        log_likelihood : float
            对数似然值
        """
        if self.A is None or self.mu is None or self.sigma2 is None:
            raise ValueError("模型参数尚未初始化，请先调用fit()方法")
        
        # 中心化数据
        X_centered = X - self.mu  # (N, n)
        
        # FA模型的协方差矩阵：Σ_x = A A^T + σ²I
        Sigma_x = self.A @ self.A.T + self.sigma2 * np.eye(self.n)
        
        # 计算对数似然
        # ln p(X|Θ) = Σ_t ln N(x_t|µ, Σ_x)
        # = -N/2 * [n*ln(2π) + ln|Σ_x|] - 1/2 * Σ_t (x_t - µ)^T Σ_x^(-1) (x_t - µ)
        try:
            Sigma_x_inv = inv(Sigma_x)
            log_det_Sigma = np.log(np.linalg.det(Sigma_x))
        except np.linalg.LinAlgError:
            # 如果矩阵奇异，使用伪逆和行列式的对数
            Sigma_x_inv = pinv(Sigma_x)
            eigenvals = np.linalg.eigvals(Sigma_x)
            log_det_Sigma = np.sum(np.log(eigenvals[eigenvals > 1e-10]))
        
        # 计算二次型（使用向量化计算，更高效且数值稳定）
        # quad_form = Σ_t (x_t - µ)^T Σ_x^(-1) (x_t - µ)
        # 可以写成：trace((X_centered @ Sigma_x_inv) @ X_centered^T)
        quad_form = np.trace(X_centered @ Sigma_x_inv @ X_centered.T)
        
        # 对数似然
        # ln p(X|Θ) = -N/2 * [n*ln(2π) + ln|Σ_x|] - 1/2 * Σ_t (x_t - µ)^T Σ_x^(-1) (x_t - µ)
        log_likelihood = -0.5 * self.N * (self.n * np.log(2 * np.pi) + log_det_Sigma) \
                        - 0.5 * quad_form
        
        return log_likelihood
    
    def count_free_parameters(self):
        """
        计算自由参数数量 d_m = n*m + n + 1
        
        Returns:
        --------
        d_m : int
            自由参数数量
        """
        if self.n is None or self.n_factors is None:
            raise ValueError("模型尚未初始化，无法计算自由参数数量")
        
        # A矩阵：n*m个参数
        # µ向量：n个参数
        # σ²标量：1个参数
        d_m = self.n * self.n_factors + self.n + 1
        
        return d_m
    
    def fit(self, X):
        """
        使用EM算法拟合FA模型
        
        Parameters:
        -----------
        X : array-like, shape (N, n)
            输入数据
            
        Returns:
        --------
        self : FAModel
            训练好的模型
        """
        print(f"开始FA模型EM算法训练，因子数量: {self.n_factors}")
        print(f"数据形状: {X.shape}")
        
        # 初始化参数
        self._initialize_parameters(X)
        
        # EM迭代
        prev_log_likelihood = -np.inf
        
        for iteration in range(self.max_iter):
            # E步：计算后验分布
            E_y, E_yyT = self._e_step(X)
            
            # M步：更新参数
            self._m_step(X, E_y, E_yyT)
            
            # 计算对数似然
            current_log_likelihood = self.compute_log_likelihood(X)
            self.log_likelihood_history.append(current_log_likelihood)
            
            # 检查收敛（使用相对变化）
            if prev_log_likelihood != -np.inf:
                relative_change = abs(current_log_likelihood - prev_log_likelihood) / (abs(prev_log_likelihood) + 1e-10)
                if relative_change < self.tol:
                    self.converged_ = True
                    break
            
            prev_log_likelihood = current_log_likelihood
            
            # 打印进度
            if (iteration + 1) % 10 == 0:
                print(f"迭代 {iteration + 1}: 对数似然 = {current_log_likelihood:.4f}")
        
        self.n_iter_ = iteration + 1
        self.is_fitted = True
        
        print(f"EM算法训练完成")
        print(f"收敛: {self.converged_}")
        print(f"迭代次数: {self.n_iter_}")
        print(f"最终对数似然: {current_log_likelihood:.4f}")
        
        return self
    
    def get_params(self):
        """
        获取估计的参数
        
        Returns:
        --------
        params : dict
            参数字典，包含A, mu, sigma2
        """
        if not self.is_fitted:
            raise ValueError("模型尚未训练，请先调用fit()方法")
        
        return {
            'A': self.A.copy(),
            'mu': self.mu.copy(),
            'sigma2': self.sigma2,
            'n_factors': self.n_factors,
            'n': self.n,
            'N': self.N
        }
    
    def transform(self, X):
        """
        将观测数据转换到潜在因子空间
        
        Parameters:
        -----------
        X : array-like, shape (N, n)
            输入数据
            
        Returns:
        --------
        Y : array-like, shape (N, m)
            潜在因子表示
        """
        if not self.is_fitted:
            raise ValueError("模型尚未训练，请先调用fit()方法")
        
        X_centered = X - self.mu
        ATA = self.A.T @ self.A
        M = inv(ATA + self.sigma2 * np.eye(self.n_factors))
        
        # E[y|x] = M A^T (x - µ)
        Y = (M @ self.A.T @ X_centered.T).T
        
        return Y


def example_usage():
    """使用示例"""
    from data_generate import FADataGenerator
    
    print("=== FA模型EM算法使用示例 ===\n")
    
    # 生成数据
    print("1. 生成FA数据")
    generator = FADataGenerator(N=100, n=10, m=3, sigma2=0.1, random_state=42)
    X, true_params = generator.generate_data(return_params=True)
    
    print(f"数据形状: {X.shape}")
    print(f"真实因子数量: {true_params['m']}")
    
    # 训练FA模型
    print("\n2. 训练FA模型")
    fa_model = FAModel(n_factors=3, max_iter=100, tol=1e-4, random_state=42)
    fa_model.fit(X)
    
    # 获取参数
    print("\n3. 获取估计参数")
    params = fa_model.get_params()
    print(f"估计的A矩阵形状: {params['A'].shape}")
    print(f"估计的µ向量形状: {params['mu'].shape}")
    print(f"估计的σ²: {params['sigma2']:.4f}")
    
    # 计算对数似然
    print("\n4. 计算对数似然")
    log_likelihood = fa_model.compute_log_likelihood(X)
    print(f"对数似然: {log_likelihood:.4f}")
    
    # 计算自由参数数量
    print("\n5. 计算自由参数数量")
    d_m = fa_model.count_free_parameters()
    print(f"自由参数数量 d_m: {d_m}")
    
    return fa_model, true_params


if __name__ == "__main__":
    # 运行示例
    fa_model, true_params = example_usage()
    
    print("\n=== 使用说明 ===")
    print("1. 创建FAModel实例，设置n_factors（因子数量）")
    print("2. 调用fit(X)方法训练模型")
    print("3. 使用get_params()获取估计的参数")
    print("4. 使用compute_log_likelihood(X)计算对数似然")
    print("5. 使用count_free_parameters()计算自由参数数量")

