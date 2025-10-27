#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
RPCL EM算法实现GMM聚类
实现类RPCL的EM算法，包含奖励和惩罚机制
"""

import numpy as np
from data_generate import GMMDataGenerator

class RPCL_EMModel:
    """
    RPCL EM算法GMM模型
    实现类RPCL的EM算法，包含奖励和惩罚机制
    """

    def __init__(self, alpha=0.1, beta=0.1, max_iter=100, tol=1e-4, random_state=42):
        """
        初始化RPCL EM模型
        
        Parameters:
        -----------
        alpha : float, default=0.1
            奖励率，用于第一名cluster
        beta : float, default=0.1
            惩罚率，用于第二名cluster
        max_iter : int, default=100
            最大迭代次数
        tol : float, default=1e-4
            收敛阈值
        random_state : int, default=42
            随机种子
        """
        self.alpha = alpha
        self.beta = beta
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state
        
        # 模型参数
        self.means_ = None
        self.covariances_ = None
        self.weights_ = None
        self.n_components_ = None
        self.n_features_ = None
        self.is_fitted = False
        
        # 训练历史
        self.log_likelihood_history = []
        self.n_iter_ = 0
        self.converged_ = False

    def _initialize_parameters(self, X, n_components):
        """
        初始化模型参数
        
        Parameters:
        -----------
        X : array-like, shape (n_samples, n_features)
            输入数据
        n_components : int
            聚类数量
        """
        n_samples, n_features = X.shape
        self.n_components_ = n_components
        self.n_features_ = n_features
        
        # 使用简单的随机初始化均值
        np.random.seed(self.random_state)
        # 随机选择n_components个数据点作为初始中心
        indices = np.random.choice(n_samples, n_components, replace=False)
        self.means_ = X[indices].copy()
        
        # 初始化协方差矩阵
        self.covariances_ = np.array([np.cov(X.T) for _ in range(n_components)])
        
        # 初始化权重
        self.weights_ = np.ones(n_components) / n_components

    def _compute_responsibilities(self, X):
        """
        计算责任度（E步）
        
        Parameters:
        -----------
        X : array-like, shape (n_samples, n_features)
            输入数据
            
        Returns:
        --------
        responsibilities : array-like, shape (n_samples, n_components)
            责任度矩阵
        """
        n_samples = X.shape[0]
        responsibilities = np.zeros((n_samples, self.n_components_))
        
        for k in range(self.n_components_):
            # 计算多元高斯分布的概率密度
            diff = X - self.means_[k]
            inv_cov = np.linalg.inv(self.covariances_[k])
            
            # 计算马氏距离
            mahalanobis_dist = np.sum(diff @ inv_cov * diff, axis=1)
            
            # 计算概率密度
            det_cov = np.linalg.det(self.covariances_[k])
            prob_density = (1.0 / np.sqrt((2 * np.pi) ** self.n_features_ * det_cov)) * \
                          np.exp(-0.5 * mahalanobis_dist)
            
            responsibilities[:, k] = self.weights_[k] * prob_density
        
        # 归一化
        responsibilities_sum = responsibilities.sum(axis=1, keepdims=True)
        responsibilities_sum[responsibilities_sum == 0] = 1e-10  # 避免除零
        responsibilities = responsibilities / responsibilities_sum
        
        return responsibilities

    def _compute_rpcl_responsibilities(self, responsibilities):
        """
        计算RPCL修正后的责任度
        
        Parameters:
        -----------
        responsibilities : array-like, shape (n_samples, n_components)
            原始责任度矩阵
            
        Returns:
        --------
        rpcl_responsibilities : array-like, shape (n_samples, n_components)
            RPCL修正后的责任度矩阵
        """
        n_samples, n_components = responsibilities.shape
        rpcl_responsibilities = responsibilities.copy()
        
        for n in range(n_samples):
            # 找到第一名和第二名
            sorted_indices = np.argsort(responsibilities[n])[::-1]  # 降序排列
            first_idx = sorted_indices[0]  # 第一名
            second_idx = sorted_indices[1]  # 第二名
            
            # 应用RPCL修正
            # 第一名：奖励 (1 + alpha) * gamma
            rpcl_responsibilities[n, first_idx] = (1 + self.alpha) * responsibilities[n, first_idx]
            
            # 第二名：惩罚 -beta * gamma
            rpcl_responsibilities[n, second_idx] = -self.beta * responsibilities[n, second_idx]
            
            # 其他保持不变
        
        return rpcl_responsibilities

    def _update_parameters(self, X, rpcl_responsibilities):
        """
        更新模型参数（M步）
        
        Parameters:
        -----------
        X : array-like, shape (n_samples, n_features)
            输入数据
        rpcl_responsibilities : array-like, shape (n_samples, n_components)
            RPCL修正后的责任度矩阵
        """
        n_samples = X.shape[0]
        
        for k in range(self.n_components_):
            # 计算有效样本数
            effective_samples = np.sum(rpcl_responsibilities[:, k])
            
            if effective_samples > 1e-10:  # 避免除零
                # 更新均值：使用RPCL修正后的责任度
                self.means_[k] = np.sum(rpcl_responsibilities[:, k].reshape(-1, 1) * X, axis=0) / effective_samples
                
                # 更新协方差矩阵
                diff = X - self.means_[k]
                weighted_diff = rpcl_responsibilities[:, k].reshape(-1, 1) * diff
                self.covariances_[k] = (weighted_diff.T @ diff) / effective_samples
                
                # 添加正则化项避免奇异矩阵
                self.covariances_[k] += 1e-6 * np.eye(self.n_features_)
                
                # 更新权重
                self.weights_[k] = effective_samples / n_samples
            else:
                # 如果有效样本数太少，重新初始化这个cluster
                self.means_[k] = X[np.random.randint(n_samples)]
                self.covariances_[k] = np.cov(X.T) + 1e-6 * np.eye(self.n_features_)
                self.weights_[k] = 1.0 / self.n_components_

    def _compute_log_likelihood(self, X):
        """
        计算对数似然
        
        Parameters:
        -----------
        X : array-like, shape (n_samples, n_features)
            输入数据
            
        Returns:
        --------
        log_likelihood : float
            对数似然值
        """
        n_samples = X.shape[0]
        log_likelihood = 0.0
        
        for n in range(n_samples):
            sample_likelihood = 0.0
            for k in range(self.n_components_):
                # 计算多元高斯分布的概率密度
                diff = X[n] - self.means_[k]
                inv_cov = np.linalg.inv(self.covariances_[k])
                
                mahalanobis_dist = diff @ inv_cov @ diff
                det_cov = np.linalg.det(self.covariances_[k])
                
                prob_density = (1.0 / np.sqrt((2 * np.pi) ** self.n_features_ * det_cov)) * \
                              np.exp(-0.5 * mahalanobis_dist)
                
                sample_likelihood += self.weights_[k] * prob_density
            
            log_likelihood += np.log(sample_likelihood + 1e-10)  # 避免log(0)
        
        return log_likelihood

    def fit(self, X, n_clusters):
        """
        使用RPCL EM算法拟合GMM模型
        
        Parameters:
        -----------
        X : array-like, shape (n_samples, n_features)
            输入数据（不带标签）
        n_clusters : int
            聚类数量
            
        Returns:
        --------
        self : RPCL_EMModel
            训练好的模型
        """
        print(f"开始RPCL EM算法训练，聚类数量: {n_clusters}")
        print(f"数据形状: {X.shape}")
        print(f"奖励率α: {self.alpha}, 惩罚率β: {self.beta}")
        
        # 初始化参数
        self._initialize_parameters(X, n_clusters)
        
        # EM迭代
        prev_log_likelihood = -np.inf
        
        for iteration in range(self.max_iter):
            # E步：计算责任度
            responsibilities = self._compute_responsibilities(X)
            
            # RPCL修正：计算修正后的责任度
            rpcl_responsibilities = self._compute_rpcl_responsibilities(responsibilities)
            
            # M步：更新参数
            self._update_parameters(X, rpcl_responsibilities)
            
            # 计算对数似然
            current_log_likelihood = self._compute_log_likelihood(X)
            self.log_likelihood_history.append(current_log_likelihood)
            
            # 检查收敛
            if abs(current_log_likelihood - prev_log_likelihood) < self.tol:
                self.converged_ = True
                break
            
            prev_log_likelihood = current_log_likelihood
            
            # 打印进度
            if (iteration + 1) % 10 == 0:
                print(f"迭代 {iteration + 1}: 对数似然 = {current_log_likelihood:.4f}")
        
        self.n_iter_ = iteration + 1
        self.is_fitted = True
        
        print(f"RPCL EM算法训练完成")
        print(f"收敛: {self.converged_}")
        print(f"迭代次数: {self.n_iter_}")
        print(f"最终对数似然: {current_log_likelihood:.4f}")
        
        return self

    def predict(self, X):
        """
        预测数据点的cluster标签
        
        Parameters:
        -----------
        X : array-like, shape (n_samples, n_features)
            输入数据
            
        Returns:
        --------
        labels : array-like, shape (n_samples,)
            预测的cluster标签
        """
        if not self.is_fitted:
            raise ValueError("模型尚未训练，请先调用fit()方法")
        
        responsibilities = self._compute_responsibilities(X)
        return np.argmax(responsibilities, axis=1)

    def predict_proba(self, X):
        """
        预测数据点属于每个cluster的概率
        
        Parameters:
        -----------
        X : array-like, shape (n_samples, n_features)
            输入数据
            
        Returns:
        --------
        probabilities : array-like, shape (n_samples, n_components)
            每个数据点属于每个cluster的概率
        """
        if not self.is_fitted:
            raise ValueError("模型尚未训练，请先调用fit()方法")
        
        return self._compute_responsibilities(X)

    def score_samples(self, X):
        """
        计算每个样本的对数似然
        
        Parameters:
        -----------
        X : array-like, shape (n_samples, n_features)
            输入数据
            
        Returns:
        --------
        log_likelihood : array-like, shape (n_samples,)
            每个样本的对数似然
        """
        if not self.is_fitted:
            raise ValueError("模型尚未训练，请先调用fit()方法")
        
        n_samples = X.shape[0]
        log_likelihood = np.zeros(n_samples)
        
        for n in range(n_samples):
            sample_likelihood = 0.0
            for k in range(self.n_components_):
                # 计算多元高斯分布的概率密度
                diff = X[n] - self.means_[k]
                inv_cov = np.linalg.inv(self.covariances_[k])
                
                mahalanobis_dist = diff @ inv_cov @ diff
                det_cov = np.linalg.det(self.covariances_[k])
                
                prob_density = (1.0 / np.sqrt((2 * np.pi) ** self.n_features_ * det_cov)) * \
                              np.exp(-0.5 * mahalanobis_dist)
                
                sample_likelihood += self.weights_[k] * prob_density
            
            log_likelihood[n] = np.log(sample_likelihood + 1e-10)
        
        return log_likelihood

    def get_model_params(self):
        """
        获取模型参数
        
        Returns:
        --------
        params : dict
            包含means, covariances, weights的字典
        """
        if not self.is_fitted:
            raise ValueError("模型尚未训练，请先调用fit()方法")
        
        return {
            'means': self.means_,
            'covariances': self.covariances_,
            'weights': self.weights_,
            'alpha': self.alpha,
            'beta': self.beta
        }

    def evaluate(self, X, true_labels=None):
        """
        评估模型性能
        
        Parameters:
        -----------
        X : array-like, shape (n_samples, n_features)
            输入数据
        true_labels : array-like, shape (n_samples,), optional
            真实标签
            
        Returns:
        --------
        metrics : dict
            评估指标
        """
        if not self.is_fitted:
            raise ValueError("模型尚未训练，请先调用fit()方法")
        
        predicted_labels = self.predict(X)
        log_likelihood = self._compute_log_likelihood(X)
        
        # 计算AIC和BIC
        n_params = self.n_components_ * (self.n_features_ + self.n_features_ * (self.n_features_ + 1) / 2) + self.n_components_ - 1
        n_samples = X.shape[0]
        
        aic = 2 * n_params - 2 * log_likelihood
        bic = np.log(n_samples) * n_params - 2 * log_likelihood
        
        metrics = {
            'log_likelihood': log_likelihood,
            'aic': aic,
            'bic': bic
        }
        
        # 如果有真实标签，计算简单的准确率
        if true_labels is not None:
            # 简单的聚类准确率计算（通过标签匹配）
            from collections import defaultdict
            label_mapping = defaultdict(list)
            for i, (true_label, pred_label) in enumerate(zip(true_labels, predicted_labels)):
                label_mapping[(true_label, pred_label)].append(i)
            
            # 找到最佳匹配
            max_correct = 0
            for mapping in label_mapping.values():
                max_correct = max(max_correct, len(mapping))
            
            metrics['accuracy'] = max_correct / len(true_labels)
        
        return metrics


def run_rpcl_em_algorithm(data, labels, n_components=3, alpha=0.1, beta=0.1, random_state=42):
    """
    运行RPCL EM算法的完整流程
    
    Parameters:
    -----------
    data : array-like, shape (n_samples, n_features)
        输入数据
    labels : array-like, shape (n_samples,)
        真实标签（用于评估）
    n_components : int, default=3
        聚类数量
    alpha : float, default=0.1
        奖励率
    beta : float, default=0.1
        惩罚率
    random_state : int, default=42
        随机种子
        
    Returns:
    --------
    rpcl_model : RPCL_EMModel
        训练好的RPCL EM模型
    predicted_labels : array-like
        预测的标签
    metrics : dict
        评估指标
    """
    print("=" * 50)
    print("RPCL EM算法GMM聚类")
    print("=" * 50)
    
    # 创建RPCL EM模型并训练
    rpcl_model = RPCL_EMModel(alpha=alpha, beta=beta, random_state=random_state)
    rpcl_model.fit(data, n_clusters=n_components)
    
    # 预测
    predicted_labels = rpcl_model.predict(data)
    
    # 评估
    metrics = rpcl_model.evaluate(data, labels)
    
    print("\n评估结果:")
    print(f"对数似然: {metrics['log_likelihood']:.4f}")
    print(f"AIC: {metrics['aic']:.4f}")
    print(f"BIC: {metrics['bic']:.4f}")
    if 'accuracy' in metrics:
        print(f"聚类准确率: {metrics['accuracy']:.4f}")
    
    # 显示聚类结果统计
    print(f"\n聚类结果统计:")
    unique, counts = np.unique(predicted_labels, return_counts=True)
    for cluster_id, count in zip(unique, counts):
        print(f"Cluster {cluster_id}: {count} 个点")
    
    return rpcl_model, predicted_labels, metrics


if __name__ == "__main__":
    # 生成带标签的测试数据（用于验证）
    generator = GMMDataGenerator(n_clusters=3, random_state=42)
    data_with_labels, true_labels = generator.generate_data(n_samples=1000, return_labels=True)
    
    # 生成不带标签的数据（用于RPCL EM算法训练）
    data_without_labels = generator.generate_data(n_samples=1000, return_labels=False)
    
    print("=== 实验数据 ===")
    print(f"带标签数据形状: {data_with_labels.shape}")
    print(f"不带标签数据形状: {data_without_labels.shape}")
    print(f"真实cluster数量: {len(np.unique(true_labels))}")
    
    # 使用不带标签的数据进行RPCL EM算法训练
    rpcl_model, predicted_labels, metrics = run_rpcl_em_algorithm(
        data_without_labels, true_labels, 
        n_components=3, alpha=0.1, beta=0.1
    )
    
    print("\n" + "=" * 50)
    print("实验完成！")
    print("=" * 50)
    print("实验流程:")
    print("1. data_generate.py 生成带标签和不带标签的虚拟数据")
    print("2. RPCL_EMModel 读取不带标签的数据进行RPCL EM算法训练")
    print("3. 实现第一名奖励、第二名惩罚的竞争学习机制")
    print("4. 验证RPCL EM算法对GMM模型的影响")
