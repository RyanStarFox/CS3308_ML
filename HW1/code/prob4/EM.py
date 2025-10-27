#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
EM算法实现GMM聚类
使用sklearn的GaussianMixture进行EM算法训练
包含AIC和BIC模型选择功能
"""

import numpy as np
from sklearn.mixture import GaussianMixture
from sklearn.metrics import adjusted_rand_score, silhouette_score
from data_generate import GMMDataGenerator

class EMModel:
    """
    EM算法GMM模型
    用于训练GMM和模型选择
    """

    def __init__(self, random_state=42):
        """
        初始化EM模型
        
        Parameters:
        -----------
        random_state : int, default=42
            随机种子
        """
        self.random_state = random_state
        self.gmm = None
        self.is_fitted = False

    def fit(self, X, n_clusters):
        """
        使用EM算法拟合GMM模型
        
        Parameters:
        -----------
        X : array-like, shape (n_samples, n_features)
            输入数据（不带标签）
        n_clusters : int
            聚类数量
            
        Returns:
        --------
        self : EMModel
            训练好的模型
        """
        print(f"开始EM算法训练，聚类数量: {n_clusters}")
        print(f"数据形状: {X.shape}")
        
        # 使用sklearn的GaussianMixture进行EM算法训练
        self.gmm = GaussianMixture(
            n_components=n_clusters,
            random_state=self.random_state,
            init_params='kmeans'
        )
        self.gmm.fit(X)
        self.is_fitted = True
        
        print(f"EM算法训练完成")
        print(f"收敛: {self.gmm.converged_}")
        print(f"迭代次数: {self.gmm.n_iter_}")
        print(f"对数似然: {self.gmm.score(X):.4f}")
        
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
        
        return self.gmm.predict(X)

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
        
        return self.gmm.predict_proba(X)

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
        
        return self.gmm.score_samples(X)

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
            'means': self.gmm.means_,
            'covariances': self.gmm.covariances_,
            'weights': self.gmm.weights_,
            'log_likelihood': self.gmm.score(self.gmm.means_)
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
        
        metrics = {
            'log_likelihood': self.gmm.score(X),
            'aic': self.gmm.aic(X),
            'bic': self.gmm.bic(X),
            'silhouette_score': silhouette_score(X, predicted_labels)
        }
        
        if true_labels is not None:
            metrics['adjusted_rand_score'] = adjusted_rand_score(true_labels, predicted_labels)
        
        return metrics

    def select_best_k_aic(self, data, k_range=range(2, 11)):
        """
        使用AIC选择最佳K值
        
        Parameters:
        -----------
        data : array-like, shape (n_samples, n_features)
            输入数据
        k_range : range, default=range(2, 11)
            要测试的K值范围
            
        Returns:
        --------
        best_k : int
            最佳K值
        best_model : EMModel
            最佳模型
        results : dict
            所有K值的结果
        """
        print("AIC模型选择")
        print("=" * 40)
        print(f"测试K值范围: {list(k_range)}")
        print(f"数据形状: {data.shape}")
        
        results = {}
        
        for k in k_range:
            print(f"\n测试 K = {k}")
            print("-" * 20)
            
            # 创建EM模型并训练
            em_model = EMModel(random_state=self.random_state)
            em_model.fit(data, n_clusters=k)
            
            # 计算AIC和其他指标
            metrics = em_model.evaluate(data)
            
            result = {
                'k': k,
                'aic': metrics['aic'],
                'bic': metrics['bic'],
                'log_likelihood': metrics['log_likelihood'],
                'silhouette_score': metrics['silhouette_score'],
                'model': em_model
            }
            
            results[k] = result
            
            print(f"AIC: {metrics['aic']:.4f}")
            print(f"BIC: {metrics['bic']:.4f}")
            print(f"对数似然: {metrics['log_likelihood']:.4f}")
            print(f"轮廓系数: {metrics['silhouette_score']:.4f}")
        
        # 找到最佳K（AIC最小）
        best_k = min(results.keys(), key=lambda k: results[k]['aic'])
        best_model = results[best_k]['model']
        
        print(f"\n最佳K值: {best_k} (AIC最小)")
        print(f"最佳AIC: {results[best_k]['aic']:.4f}")
        
        return best_k, best_model, results

    def select_best_k_bic(self, data, k_range=range(2, 11)):
        """
        使用BIC选择最佳K值
        
        Parameters:
        -----------
        data : array-like, shape (n_samples, n_features)
            输入数据
        k_range : range, default=range(2, 11)
            要测试的K值范围
            
        Returns:
        --------
        best_k : int
            最佳K值
        best_model : EMModel
            最佳模型
        results : dict
            所有K值的结果
        """
        print("BIC模型选择")
        print("=" * 40)
        print(f"测试K值范围: {list(k_range)}")
        print(f"数据形状: {data.shape}")
        
        results = {}
        
        for k in k_range:
            print(f"\n测试 K = {k}")
            print("-" * 20)
            
            # 创建EM模型并训练
            em_model = EMModel(random_state=self.random_state)
            em_model.fit(data, n_clusters=k)
            
            # 计算BIC和其他指标
            metrics = em_model.evaluate(data)
            
            result = {
                'k': k,
                'aic': metrics['aic'],
                'bic': metrics['bic'],
                'log_likelihood': metrics['log_likelihood'],
                'silhouette_score': metrics['silhouette_score'],
                'model': em_model
            }
            
            results[k] = result
            
            print(f"BIC: {metrics['bic']:.4f}")
            print(f"AIC: {metrics['aic']:.4f}")
            print(f"对数似然: {metrics['log_likelihood']:.4f}")
            print(f"轮廓系数: {metrics['silhouette_score']:.4f}")
        
        # 找到最佳K（BIC最小）
        best_k = min(results.keys(), key=lambda k: results[k]['bic'])
        best_model = results[best_k]['model']
        
        print(f"\n最佳K值: {best_k} (BIC最小)")
        print(f"最佳BIC: {results[best_k]['bic']:.4f}")
        
        return best_k, best_model, results


def run_em_algorithm(data, labels, n_components=3, random_state=42):
    """
    运行EM算法的完整流程
    
    Parameters:
    -----------
    data : array-like, shape (n_samples, n_features)
        输入数据
    labels : array-like, shape (n_samples,)
        真实标签（用于评估）
    n_components : int, default=3
        聚类数量
    random_state : int, default=42
        随机种子
        
    Returns:
    --------
    em_model : EMModel
        训练好的EM模型
    predicted_labels : array-like
        预测的标签
    metrics : dict
        评估指标
    """
    print("=" * 50)
    print("EM算法GMM聚类")
    print("=" * 50)
    
    # 创建EM模型并训练
    em_model = EMModel(random_state=random_state)
    em_model.fit(data, n_clusters=n_components)
    
    # 预测
    predicted_labels = em_model.predict(data)
    
    # 评估
    metrics = em_model.evaluate(data, labels)
    
    print("\n评估结果:")
    print(f"对数似然: {metrics['log_likelihood']:.4f}")
    print(f"AIC: {metrics['aic']:.4f}")
    print(f"BIC: {metrics['bic']:.4f}")
    print(f"轮廓系数: {metrics['silhouette_score']:.4f}")
    if 'adjusted_rand_score' in metrics:
        print(f"调整兰德指数: {metrics['adjusted_rand_score']:.4f}")
    
    # 显示聚类结果统计
    print(f"\n聚类结果统计:")
    unique, counts = np.unique(predicted_labels, return_counts=True)
    for cluster_id, count in zip(unique, counts):
        print(f"Cluster {cluster_id}: {count} 个点")
    
    return em_model, predicted_labels, metrics


def demo_em_algorithm(data, true_labels):
    """EM算法演示"""
    print("EM算法GMM聚类演示")
    print("=" * 50)
    
    print(f"数据形状: {data.shape}")
    print(f"真实cluster数量: {len(np.unique(true_labels))}")
    
    # 运行EM算法
    em_model, predicted_labels, metrics = run_em_algorithm(
        data, true_labels, n_components=3, random_state=42
    )
    
    # 使用AIC选择最佳K
    print("\n" + "=" * 50)
    print("AIC模型选择")
    print("=" * 50)
    temp_em_model = EMModel(random_state=42)
    aic_k, aic_model, aic_results = temp_em_model.select_best_k_aic(data, k_range=range(2, 6))
    
    # 使用BIC选择最佳K
    print("\n" + "=" * 50)
    print("BIC模型选择")
    print("=" * 50)
    bic_k, bic_model, bic_results = temp_em_model.select_best_k_bic(data, k_range=range(2, 6))
    
    print(f"\n最终结果:")
    print(f"AIC选择的K值: {aic_k}")
    print(f"BIC选择的K值: {bic_k}")
    print(f"真实K值: {len(np.unique(true_labels))}")
    
    return em_model, predicted_labels, metrics, aic_results, bic_results


if __name__ == "__main__":
    # 生成带标签的测试数据（用于验证）
    generator = GMMDataGenerator(n_clusters=3, random_state=42)
    data_with_labels, true_labels = generator.generate_data(n_samples=1000, return_labels=True)
    
    # 生成不带标签的数据（用于EM算法训练）
    data_without_labels = generator.generate_data(n_samples=1000, return_labels=False)
    
    print("=== 实验数据 ===")
    print(f"带标签数据形状: {data_with_labels.shape}")
    print(f"不带标签数据形状: {data_without_labels.shape}")
    print(f"真实cluster数量: {len(np.unique(true_labels))}")
    
    # 使用不带标签的数据进行EM算法训练和模型选择
    em_model, predicted_labels, metrics, aic_results, bic_results = demo_em_algorithm(data_without_labels, true_labels)
    
    print("\n" + "=" * 50)
    print("实验完成！")
    print("=" * 50)
    print("实验流程:")
    print("1. data_generate.py 生成带标签和不带标签的虚拟数据")
    print("2. EMModel 读取不带标签的数据进行EM算法训练")
    print("3. 验证不同k值对GMM模型的影响")
    print("4. 使用AIC和BIC筛选最佳k值")
