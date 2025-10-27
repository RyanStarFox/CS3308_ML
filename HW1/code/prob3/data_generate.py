import numpy as np
import matplotlib.pyplot as plt
from sklearn.mixture import GaussianMixture
from sklearn.datasets import make_blobs
from sklearn.preprocessing import StandardScaler
import seaborn as sns
import pandas as pd
from scipy import stats

class GMMDataGenerator:
    """
    高斯混合模型数据生成器
    可以自定义cluster数量、每个cluster的参数和生成点的个数
    """
    
    def __init__(self, n_clusters=3, random_state=42):
        """
        初始化GMM数据生成器
        
        Parameters:
        -----------
        n_clusters : int, default=3
            聚类数量
        random_state : int, default=42
            随机种子
        """
        self.n_clusters = n_clusters
        self.random_state = random_state
        self.gmm = None
        self.data = None
        self.labels = None
        self.centers = None
        
    def generate_data_sklearn(self, n_samples=1000, cluster_params=None):
        """
        使用sklearn的make_blobs生成GMM数据
        
        Parameters:
        -----------
        n_samples : int, default=1000
            生成样本的总数
        cluster_params : dict, optional
            自定义cluster参数，格式如下：
            {
                'centers': [[0, 0], [3, 3], [-2, 2]],
                'cluster_std': [1.0, 0.5, 1.2],
                'center_box': (-5, 5)
            }
        
        Returns:
        --------
        data : array-like, shape (n_samples, n_features)
            生成的数据点
        labels : array-like, shape (n_samples,)
            每个数据点对应的cluster标签
        """
        np.random.seed(self.random_state)
        
        if cluster_params is None:
            # 使用默认参数
            centers = np.random.uniform(-5, 5, (self.n_clusters, 2))
            cluster_std = np.random.uniform(0.5, 2.0, self.n_clusters)
        else:
            centers = np.array(cluster_params.get('centers', np.random.uniform(-5, 5, (self.n_clusters, 2))))
            cluster_std = np.array(cluster_params.get('cluster_std', np.random.uniform(0.5, 2.0, self.n_clusters)))
        
        # 使用sklearn的make_blobs生成数据
        data, labels = make_blobs(
            n_samples=n_samples,
            centers=centers,
            cluster_std=cluster_std,
            random_state=self.random_state,
            center_box=cluster_params.get('center_box', (-5, 5)) if cluster_params else (-5, 5)
        )
        
        self.data = data
        self.labels = labels
        self.centers = centers
        
        return self.data, self.labels
    
    def get_centers(self):
        """
        获取生成数据的中心点
        
        Returns:
        --------
        centers : array-like, shape (n_clusters, n_features)
            各cluster的中心点坐标
        """
        return self.centers
    
    def generate_data(self, n_samples=1000, cluster_params=None, return_labels=True):
        """
        生成GMM数据
        
        Parameters:
        -----------
        n_samples : int, default=1000
            生成样本的总数
        cluster_params : dict, optional
            自定义cluster参数，格式如下：
            {
                'centers': [[0, 0], [3, 3], [-2, 2]],
                'cluster_std': [1.0, 0.5, 1.2],
                'center_box': (-5, 5)
            }
        return_labels : bool, default=True
            是否返回标签
            
        Returns:
        --------
        data : array-like, shape (n_samples, n_features)
            生成的数据点
        labels : array-like, shape (n_samples,), optional
            每个数据点对应的cluster标签（如果return_labels=True）
        """
        data, labels = self.generate_data_sklearn(n_samples, cluster_params)
        
        if return_labels:
            return data, labels
        else:
            return data

def example_usage():
    """使用示例"""
    print("=== GMM数据生成器使用示例 ===\n")
    
    # 1. 使用默认参数生成数据
    print("1. 使用默认参数生成数据")
    generator = GMMDataGenerator(n_clusters=3, random_state=42)
    data, labels = generator.generate_data(n_samples=1000)
    print(f"生成了 {len(data)} 个数据点，维度为 {data.shape[1]}")
    print(f"包含 {len(np.unique(labels))} 个cluster")
    
    # 绘制数据
    generator.plot_data(title="GMM Data Generated with Default Parameters")
    
    # 2. 使用自定义参数生成数据
    print("\n2. 使用自定义参数生成数据")
    custom_params = {
        'centers': [[0, 0], [4, 4], [-3, 2]],
        'cluster_std': [1.0, 0.8, 1.2],
        'center_box': (-5, 5)
    }
    
    generator2 = GMMDataGenerator(n_clusters=3, random_state=123)
    data2, labels2 = generator2.generate_data(n_samples=1500, cluster_params=custom_params)
    generator2.plot_data(title="GMM Data Generated with Custom Parameters")
    
    # 3. 拟合GMM并绘制密度分布
    print("\n3. 拟合GMM并绘制密度分布")
    generator2.fit_gmm()
    generator2.plot_density(title="Fitted GMM Density Distribution")
    
    # 4. 数据统计和分析
    print("\n4. 数据统计和分析")
    stats = generator2.get_data_statistics()
    print("数据统计信息:")
    print(f"样本数量: {stats['n_samples']}")
    print(f"特征维度: {stats['n_features']}")
    print(f"聚类数量: {stats['n_clusters']}")
    print(f"聚类大小: {stats['cluster_sizes']}")
    
    # 绘制数据分布
    generator2.plot_data_distribution()
    
    # 5. 数据标准化
    print("\n5. 数据标准化")
    normalized_data, scaler = generator2.normalize_data(method='standard')
    print(f"标准化后数据形状: {normalized_data.shape}")
    print(f"标准化后数据均值: {np.mean(normalized_data, axis=0)}")
    print(f"标准化后数据标准差: {np.std(normalized_data, axis=0)}")
    
    # 6. 保存数据
    print("\n6. 保存数据")
    generator2.save_data('gmm_data.csv', format='csv')
    generator2.save_data('gmm_data.npy', format='npy')
    
    # 7. 生成更多cluster的数据
    print("\n7. 生成5个cluster的数据")
    generator3 = GMMDataGenerator(n_clusters=5, random_state=456)
    data3, labels3 = generator3.generate_data(n_samples=2000)
    generator3.plot_data(title="GMM Data Generated with 5 Clusters")
    
    return generator, generator2, generator3

if __name__ == "__main__":
    # 运行示例
    generators = example_usage()
    
    print("\n=== 使用说明 ===")
    print("1. 创建GMMDataGenerator实例")
    print("2. 调用generate_data()方法生成数据")
    print("3. 可选：调用fit_gmm()拟合GMM模型")
    print("4. 使用plot_data()和plot_density()可视化结果")
    print("\n详细参数说明请查看类文档字符串")
