#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
绘图函数集合
包含所有GMM相关的可视化功能
"""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

class GMMPlotter:
    """
    GMM绘图器
    集合所有GMM相关的绘图功能
    """
    
    def __init__(self, figsize=(15, 6)):
        """
        初始化绘图器
        
        Parameters:
        -----------
        figsize : tuple, default=(15, 6)
            默认图像大小
        """
        self.figsize = figsize
        
    def plot_generated_data(self, data, labels, title="Generated GMM Data", 
                           show_centers=False, centers=None, figsize=None):
        """
        绘制生成的GMM数据
        
        Parameters:
        -----------
        data : array-like, shape (n_samples, n_features)
            数据点
        labels : array-like, shape (n_samples,)
            数据标签
        title : str, default="Generated GMM Data"
            图表标题
        show_centers : bool, default=False
            是否显示中心点
        centers : array-like, optional
            中心点坐标
        figsize : tuple, optional
            图像大小
        """
        if figsize is None:
            figsize = self.figsize
            
        plt.figure(figsize=figsize)
        
        # 绘制散点图
        scatter = plt.scatter(data[:, 0], data[:, 1], c=labels, cmap='viridis', alpha=0.7, s=50)
        plt.colorbar(scatter, label='Cluster')
        
        # 显示中心点
        if show_centers and centers is not None:
            plt.scatter(centers[:, 0], centers[:, 1], c='black', marker='o', s=200, 
                       linewidths=2, label='True Centers', edgecolors='white')
            plt.legend()
        
        plt.xlabel('X')
        plt.ylabel('Y')
        plt.title(title)
        plt.grid(True, alpha=0.3)
        plt.show()
    
    def plot_predicted_data(self, data, predicted_labels, title="Predicted GMM Data",
                           show_centers=False, centers=None, figsize=None):
        """
        绘制预测的GMM数据
        
        Parameters:
        -----------
        data : array-like, shape (n_samples, n_features)
            数据点
        predicted_labels : array-like, shape (n_samples,)
            预测标签
        title : str, default="Predicted GMM Data"
            图表标题
        show_centers : bool, default=False
            是否显示中心点
        centers : array-like, optional
            中心点坐标
        figsize : tuple, optional
            图像大小
        """
        if figsize is None:
            figsize = self.figsize
            
        plt.figure(figsize=figsize)
        
        # 绘制散点图
        scatter = plt.scatter(data[:, 0], data[:, 1], c=predicted_labels, cmap='viridis', alpha=0.7, s=50)
        plt.colorbar(scatter, label='Predicted Cluster')
        
        # 显示中心点
        if show_centers and centers is not None:
            plt.scatter(centers[:, 0], centers[:, 1], c='black', marker='o', s=200, 
                       linewidths=2, label='Cluster Centers', edgecolors='white')
            plt.legend()
        
        plt.xlabel('X')
        plt.ylabel('Y')
        plt.title(title)
        plt.grid(True, alpha=0.3)
        plt.show()
    
    def plot_comparison(self, data, true_labels, predicted_labels, 
                       true_centers=None, predicted_centers=None, 
                       save_path=None, figsize=None):
        """
        绘制原始分布和RPCL EM结果的对比图
        
        Parameters:
        -----------
        data : array-like, shape (n_samples, n_features)
            数据点
        true_labels : array-like, shape (n_samples,)
            真实标签
        predicted_labels : array-like, shape (n_samples,)
            预测标签
        true_centers : array-like, optional
            真实中心点
        predicted_centers : array-like, optional
            预测中心点
        save_path : str, optional
            保存路径
        figsize : tuple, optional
            图像大小
        """
        if figsize is None:
            figsize = self.figsize
            
        fig, axes = plt.subplots(1, 2, figsize=figsize)
        
        # 左图：原始分布
        scatter1 = axes[0].scatter(data[:, 0], data[:, 1], c=true_labels, cmap='viridis', alpha=0.7, s=50)
        axes[0].set_title('原始数据分布')
        axes[0].set_xlabel('X')
        axes[0].set_ylabel('Y')
        axes[0].grid(True, alpha=0.3)
        
        if true_centers is not None:
            axes[0].scatter(true_centers[:, 0], true_centers[:, 1], c='black', marker='o', 
                           s=200, linewidths=2, label='真实中心', edgecolors='white')
            axes[0].legend()
        
        # 右图：RPCL EM结果
        scatter2 = axes[1].scatter(data[:, 0], data[:, 1], c=predicted_labels, cmap='viridis', alpha=0.7, s=50)
        axes[1].set_title('RPCL EM聚类结果')
        axes[1].set_xlabel('X')
        axes[1].set_ylabel('Y')
        axes[1].grid(True, alpha=0.3)
        
        if predicted_centers is not None:
            axes[1].scatter(predicted_centers[:, 0], predicted_centers[:, 1], c='black', marker='o', 
                           s=200, linewidths=2, label='聚类中心', edgecolors='white')
            axes[1].legend()
        
        # 添加颜色条
        plt.colorbar(scatter1, ax=axes[0], label='真实Cluster')
        plt.colorbar(scatter2, ax=axes[1], label='预测Cluster')
        
        plt.tight_layout()
        
        # 保存图片
        if save_path is not None:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"图片已保存到: {save_path}")
        
        plt.show()
    
    def plot_density_distribution(self, data, gmm_model, title="GMM Density Distribution", figsize=None):
        """
        绘制GMM密度分布
        
        Parameters:
        -----------
        data : array-like, shape (n_samples, n_features)
            数据点
        gmm_model : GaussianMixture
            训练好的GMM模型
        title : str, default="GMM Density Distribution"
            图表标题
        figsize : tuple, optional
            图像大小
        """
        if figsize is None:
            figsize = (12, 5)
            
        plt.figure(figsize=figsize)
        
        # 创建网格
        x_min, x_max = data[:, 0].min() - 1, data[:, 0].max() + 1
        y_min, y_max = data[:, 1].min() - 1, data[:, 1].max() + 1
        xx, yy = np.meshgrid(np.linspace(x_min, x_max, 100),
                             np.linspace(y_min, y_max, 100))
        
        # 计算密度
        grid_points = np.c_[xx.ravel(), yy.ravel()]
        density = np.exp(gmm_model.score_samples(grid_points))
        density = density.reshape(xx.shape)
        
        # 绘制密度图
        plt.subplot(1, 2, 1)
        plt.contourf(xx, yy, density, levels=20, cmap='viridis', alpha=0.8)
        plt.colorbar(label='Density')
        plt.scatter(data[:, 0], data[:, 1], c='white', s=1, alpha=0.5)
        plt.title('Density Distribution')
        plt.xlabel('X')
        plt.ylabel('Y')
        
        # 绘制3D密度图
        ax = plt.subplot(1, 2, 2, projection='3d')
        ax.plot_surface(xx, yy, density, cmap='viridis', alpha=0.8)
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Density')
        ax.set_title('3D Density Distribution')
        
        plt.tight_layout()
        plt.show()
    
    def plot_model_selection_curves(self, k_values, aic_values, bic_values, 
                                   best_k_aic=None, best_k_bic=None, figsize=None):
        """
        绘制模型选择曲线
        
        Parameters:
        -----------
        k_values : list
            K值列表
        aic_values : list
            AIC值列表
        bic_values : list
            BIC值列表
        best_k_aic : int, optional
            最佳AIC K值
        best_k_bic : int, optional
            最佳BIC K值
        figsize : tuple, optional
            图像大小
        """
        if figsize is None:
            figsize = (12, 5)
            
        fig, axes = plt.subplots(1, 2, figsize=figsize)
        
        # AIC曲线
        axes[0].plot(k_values, aic_values, 'bo-', linewidth=2, markersize=8, label='AIC')
        if best_k_aic is not None:
            axes[0].axvline(x=best_k_aic, color='red', linestyle='--', alpha=0.7, 
                           label=f'最佳K={best_k_aic}')
        axes[0].set_xlabel('K (聚类数量)')
        axes[0].set_ylabel('AIC')
        axes[0].set_title('AIC vs K')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # BIC曲线
        axes[1].plot(k_values, bic_values, 'ro-', linewidth=2, markersize=8, label='BIC')
        if best_k_bic is not None:
            axes[1].axvline(x=best_k_bic, color='red', linestyle='--', alpha=0.7, 
                           label=f'最佳K={best_k_bic}')
        axes[1].set_xlabel('K (聚类数量)')
        axes[1].set_ylabel('BIC')
        axes[1].set_title('BIC vs K')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
    
    def plot_confusion_matrix(self, true_labels, predicted_labels, figsize=None):
        """
        绘制混淆矩阵
        
        Parameters:
        -----------
        true_labels : array-like, shape (n_samples,)
            真实标签
        predicted_labels : array-like, shape (n_samples,)
            预测标签
        figsize : tuple, optional
            图像大小
        """
        if figsize is None:
            figsize = (8, 6)
            
        # 计算混淆矩阵
        cm = confusion_matrix(true_labels, predicted_labels)
        
        plt.figure(figsize=figsize)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=range(len(np.unique(predicted_labels))),
                   yticklabels=range(len(np.unique(true_labels))))
        plt.title('Confusion Matrix')
        plt.xlabel('Predicted Cluster')
        plt.ylabel('True Cluster')
        plt.show()
    
    def plot_cluster_statistics(self, data, labels, title="Cluster Statistics", figsize=None):
        """
        绘制聚类统计信息
        
        Parameters:
        -----------
        data : array-like, shape (n_samples, n_features)
            数据点
        labels : array-like, shape (n_samples,)
            数据标签
        title : str, default="Cluster Statistics"
            图表标题
        figsize : tuple, optional
            图像大小
        """
        if figsize is None:
            figsize = (12, 8)
            
        fig, axes = plt.subplots(2, 2, figsize=figsize)
        
        # 聚类大小分布
        unique, counts = np.unique(labels, return_counts=True)
        axes[0, 0].bar(unique, counts, color='skyblue', alpha=0.7)
        axes[0, 0].set_xlabel('Cluster ID')
        axes[0, 0].set_ylabel('Number of Points')
        axes[0, 0].set_title('Cluster Size Distribution')
        axes[0, 0].grid(True, alpha=0.3)
        
        # X坐标分布
        for cluster_id in unique:
            cluster_data = data[labels == cluster_id]
            axes[0, 1].hist(cluster_data[:, 0], alpha=0.6, label=f'Cluster {cluster_id}', bins=20)
        axes[0, 1].set_xlabel('X Coordinate')
        axes[0, 1].set_ylabel('Frequency')
        axes[0, 1].set_title('X Coordinate Distribution by Cluster')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # Y坐标分布
        for cluster_id in unique:
            cluster_data = data[labels == cluster_id]
            axes[1, 0].hist(cluster_data[:, 1], alpha=0.6, label=f'Cluster {cluster_id}', bins=20)
        axes[1, 0].set_xlabel('Y Coordinate')
        axes[1, 0].set_ylabel('Frequency')
        axes[1, 0].set_title('Y Coordinate Distribution by Cluster')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        
        # 散点图
        scatter = axes[1, 1].scatter(data[:, 0], data[:, 1], c=labels, cmap='viridis', alpha=0.7)
        axes[1, 1].set_xlabel('X')
        axes[1, 1].set_ylabel('Y')
        axes[1, 1].set_title('Data Distribution')
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
    
    def plot_3d_data(self, data, labels, title="3D GMM Data", figsize=None):
        """
        绘制3D数据
        
        Parameters:
        -----------
        data : array-like, shape (n_samples, n_features)
            数据点（至少3维）
        labels : array-like, shape (n_samples,)
            数据标签
        title : str, default="3D GMM Data"
            图表标题
        figsize : tuple, optional
            图像大小
        """
        if data.shape[1] < 3:
            raise ValueError("数据维度必须至少为3维")
            
        if figsize is None:
            figsize = (10, 8)
            
        fig = plt.figure(figsize=figsize)
        ax = fig.add_subplot(111, projection='3d')
        
        scatter = ax.scatter(data[:, 0], data[:, 1], data[:, 2], c=labels, cmap='viridis', alpha=0.7)
        
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        ax.set_title(title)
        
        plt.colorbar(scatter, label='Cluster')
        plt.show()
    
    def plot_convergence_history(self, convergence_history, title="EM Convergence History", figsize=None):
        """
        绘制EM算法收敛历史
        
        Parameters:
        -----------
        convergence_history : list
            收敛历史
        title : str, default="EM Convergence History"
            图表标题
        figsize : tuple, optional
            图像大小
        """
        if figsize is None:
            figsize = (10, 6)
            
        plt.figure(figsize=figsize)
        plt.plot(convergence_history, 'bo-', linewidth=2, markersize=6)
        plt.xlabel('Iteration')
        plt.ylabel('Log Likelihood')
        plt.title(title)
        plt.grid(True, alpha=0.3)
        plt.show()
    
    def plot_algorithm_comparison(self, data, labels, em_model, aic_model, bic_model, 
                            vbem_model, aic_k, bic_k, aic_values, bic_values, 
                            n_clusters, k_values, figsize=(18, 12)):
        """
        绘制算法综合对比图
        
        Parameters:
        -----------
        data : array-like, shape (n_samples, n_features)
            输入数据
        labels : array-like, shape (n_samples,)
            真实标签
        em_model : EMModel
            EM模型
        aic_model : EMModel
            AIC选择的最佳EM模型
        bic_model : EMModel
            BIC选择的最佳EM模型
        vbem_model : VBEMModel
            VBEM模型
        aic_k : int
            AIC选择的最佳K值
        bic_k : int
            BIC选择的最佳K值
        aic_values : list
            AIC值列表
        bic_values : list
            BIC值列表
        n_clusters : int
            初始聚类数量
        k_values : list
            K值列表
        figsize : tuple, default=(18, 12)
            图像大小
        """
        # 创建综合对比图
        fig, axes = plt.subplots(2, 3, figsize=figsize)
        fig.suptitle('GMM聚类算法对比分析', fontsize=16, fontweight='bold')
        
        # 第一行：生成分布、预测分布和模型选择曲线
        # 1. 生成分布
        ax1 = axes[0, 0]  # 第一行左边
        unique_labels = np.unique(labels)
        colors = plt.cm.Set3(np.linspace(0, 1, len(unique_labels)))
        
        for i, label in enumerate(unique_labels):
            mask = labels == label
            ax1.scatter(data[mask, 0], data[mask, 1], c=[colors[i]], 
                    label=f'Cluster {label}', alpha=0.7, s=20)
        ax1.set_title(f'1. 原始生成分布 (K={len(unique_labels)})', fontsize=12, fontweight='bold')
        ax1.set_xlabel('特征 1')
        ax1.set_ylabel('特征 2')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 2. EM预测分布
        ax2 = axes[0, 1]  # 第一行中间
        em_predicted_labels = em_model.predict(data)
        unique_pred_labels = np.unique(em_predicted_labels)
        colors_pred = plt.cm.Set3(np.linspace(0, 1, len(unique_pred_labels)))
        
        for i, label in enumerate(unique_pred_labels):
            mask = em_predicted_labels == label
            ax2.scatter(data[mask, 0], data[mask, 1], c=[colors_pred[i]], 
                    label=f'Cluster {label}', alpha=0.7, s=20)
        ax2.set_title(f'2. EM算法预测分布 (K={len(unique_pred_labels)})', fontsize=12, fontweight='bold')
        ax2.set_xlabel('特征 1')
        ax2.set_ylabel('特征 2')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # 3. AIC/BIC模型选择曲线
        ax3 = axes[0, 2]  # 第一行右边
        ax3.plot(k_values, aic_values, 'bo-', linewidth=2, markersize=6, label='AIC')
        ax3.plot(k_values, bic_values, 'ro-', linewidth=2, markersize=6, label='BIC')
        
        # 标记最佳K值
        ax3.axvline(x=aic_k, color='blue', linestyle='--', alpha=0.7, 
                label=f'AIC最佳K={aic_k}')
        ax3.axvline(x=bic_k, color='red', linestyle='--', alpha=0.7, 
                label=f'BIC最佳K={bic_k}')
        
        ax3.set_xlabel('K (聚类数量)')
        ax3.set_ylabel('信息准则值')
        ax3.set_title('3. AIC/BIC模型选择曲线', fontsize=12, fontweight='bold')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # 第二行：AIC、BIC、VBEM删减后分布
        # 4. AIC删减后分布
        ax4 = axes[1, 0]  # 第二行左边
        aic_predicted_labels = aic_model.predict(data)
        unique_aic_labels = np.unique(aic_predicted_labels)
        colors_aic = plt.cm.Set3(np.linspace(0, 1, len(unique_aic_labels)))
        
        for i, label in enumerate(unique_aic_labels):
            mask = aic_predicted_labels == label
            ax4.scatter(data[mask, 0], data[mask, 1], c=[colors_aic[i]], 
                    label=f'Cluster {label}', alpha=0.7, s=20)
        ax4.set_title(f'4. AIC删减后分布 (K={aic_k})', fontsize=12, fontweight='bold')
        ax4.set_xlabel('特征 1')
        ax4.set_ylabel('特征 2')
        ax4.legend()
        ax4.grid(True, alpha=0.3)
        
        # 5. BIC删减后分布
        ax5 = axes[1, 1]  # 第二行中间
        bic_predicted_labels = bic_model.predict(data)
        unique_bic_labels = np.unique(bic_predicted_labels)
        colors_bic = plt.cm.Set3(np.linspace(0, 1, len(unique_bic_labels)))
        
        for i, label in enumerate(unique_bic_labels):
            mask = bic_predicted_labels == label
            ax5.scatter(data[mask, 0], data[mask, 1], c=[colors_bic[i]], 
                    label=f'Cluster {label}', alpha=0.7, s=20)
        ax5.set_title(f'5. BIC删减后分布 (K={bic_k})', fontsize=12, fontweight='bold')
        ax5.set_xlabel('特征 1')
        ax5.set_ylabel('特征 2')
        ax5.legend()
        ax5.grid(True, alpha=0.3)
        
        # 6. VBEM后分布
        ax6 = axes[1, 2]  # 第二行右边
        vbem_predicted_labels = vbem_model.predict(data)
        unique_vbem_labels = np.unique(vbem_predicted_labels)
        colors_vbem = plt.cm.Set3(np.linspace(0, 1, len(unique_vbem_labels)))
        
        for i, label in enumerate(unique_vbem_labels):
            mask = vbem_predicted_labels == label
            ax6.scatter(data[mask, 0], data[mask, 1], c=[colors_vbem[i]], 
                    label=f'Cluster {label}', alpha=0.7, s=20)
        
        # 获取VBEM实际预测的聚类数量（而不是有效组件数量）
        n_vbem_clusters = len(unique_vbem_labels)
        
        ax6.set_title(f'6. VBEM后分布 (K={n_vbem_clusters})', fontsize=12, fontweight='bold')
        ax6.set_xlabel('特征 1')
        ax6.set_ylabel('特征 2')
        ax6.legend()
        ax6.grid(True, alpha=0.3)
        
        # 调整子图间距
        plt.tight_layout()
        plt.subplots_adjust(top=0.93, hspace=0.3, wspace=0.3)
        
        # 添加总结信息
        summary_text = f"""
        算法对比总结:
        • 原始数据: {len(unique_labels)} 个真实cluster
        • EM算法: {len(unique_pred_labels)} 个预测cluster (初始K={n_clusters})
        • AIC选择: {aic_k} 个cluster (AIC={aic_values[aic_k-2]:.1f})
        • BIC选择: {bic_k} 个cluster (BIC={bic_values[bic_k-2]:.1f})
        • VBEM算法: {n_vbem_clusters} 个cluster (自动确定)
        """
        
        fig.text(0.02, 0.02, summary_text, fontsize=10, 
                bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgray", alpha=0.8))
        plt.savefig('overall_plotting.png')
        plt.show()
        print("\n" + "="*60)
        print("综合对比图已生成！")
        print("="*60)
        print(f"原始数据cluster数量: {len(unique_labels)}")
        print(f"EM算法预测cluster数量: {len(unique_pred_labels)}")
        print(f"AIC选择的最佳K: {aic_k}")
        print(f"BIC选择的最佳K: {bic_k}")
        print(f"VBEM自动确定的cluster数量: {n_vbem_clusters}")

def plot_comprehensive_analysis(data, true_labels, predicted_labels, gmm_model, 
                               k_values=None, aic_values=None, bic_values=None,
                               best_k_aic=None, best_k_bic=None):
    """
    绘制综合分析图
    
    Parameters:
    -----------
    data : array-like
        数据点
    true_labels : array-like
        真实标签
    predicted_labels : array-like
        预测标签
    gmm_model : GaussianMixture
        GMM模型
    k_values : list, optional
        K值列表
    aic_values : list, optional
        AIC值列表
    bic_values : list, optional
        BIC值列表
    best_k_aic : int, optional
        最佳AIC K值
    best_k_bic : int, optional
        最佳BIC K值
    """
    plotter = GMMPlotter()
    
    print("绘制综合分析图...")
    
    # 1. 数据对比
    plotter.plot_comparison(data, true_labels, predicted_labels)
    
    # 2. 密度分布
    plotter.plot_density_distribution(data, gmm_model)
    
    # 3. 聚类统计
    plotter.plot_cluster_statistics(data, predicted_labels)
    
    # 4. 混淆矩阵
    plotter.plot_confusion_matrix(true_labels, predicted_labels)
    
    # 5. 模型选择曲线（如果有数据）
    if k_values is not None and aic_values is not None and bic_values is not None:
        plotter.plot_model_selection_curves(k_values, aic_values, bic_values, 
                                           best_k_aic, best_k_bic)


def demo_plotting():
    """绘图功能演示"""
    print("GMM绘图功能演示")
    print("=" * 50)
    
    # 生成测试数据
    from data_generate import GMMDataGenerator
    generator = GMMDataGenerator(n_clusters=3, random_state=42)
    data, true_labels = generator.generate_data(n_samples=1000)
    
    # 训练GMM模型
    from sklearn.mixture import GaussianMixture
    gmm = GaussianMixture(n_components=3, random_state=42)
    gmm.fit(data)
    predicted_labels = gmm.predict(data)
    
    # 创建绘图器
    plotter = GMMPlotter()
    
    # 绘制各种图
    plotter.plot_generated_data(data, true_labels, "Generated Data")
    plotter.plot_predicted_data(data, predicted_labels, "Predicted Data")
    plotter.plot_comparison(data, true_labels, predicted_labels)
    plotter.plot_density_distribution(data, gmm)
    plotter.plot_cluster_statistics(data, predicted_labels)
    plotter.plot_confusion_matrix(true_labels, predicted_labels)
    
    print("演示完成！")


if __name__ == "__main__":
    # 运行演示
    demo_plotting()
    
    print("\n" + "=" * 50)
    print("绘图功能说明")
    print("=" * 50)
    print("主要功能:")
    print("1. plot_generated_data() - 绘制生成的数据")
    print("2. plot_predicted_data() - 绘制预测的数据")
    print("3. plot_comparison() - 绘制对比图")
    print("4. plot_density_distribution() - 绘制密度分布")
    print("5. plot_model_selection_curves() - 绘制模型选择曲线")
    print("6. plot_confusion_matrix() - 绘制混淆矩阵")
    print("7. plot_cluster_statistics() - 绘制聚类统计")
    print("8. plot_3d_data() - 绘制3D数据")
    print("9. plot_convergence_history() - 绘制收敛历史")
