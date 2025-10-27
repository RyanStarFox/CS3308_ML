import numpy as np
import matplotlib.pyplot as plt
from sklearn.mixture import GaussianMixture
import seaborn as sns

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
        
    def generate_data(self, n_samples=1000, cluster_params=None):
        """
        生成GMM数据
        
        Parameters:
        -----------
        n_samples : int, default=1000
            生成样本的总数
        cluster_params : dict, optional
            自定义cluster参数，格式如下：
            {
                0: {'mean': [0, 0], 'cov': [[1, 0], [0, 1]], 'weight': 0.3},
                1: {'mean': [3, 3], 'cov': [[0.5, 0.2], [0.2, 0.5]], 'weight': 0.4},
                2: {'mean': [-2, 2], 'cov': [[1.2, -0.3], [-0.3, 0.8]], 'weight': 0.3}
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
            cluster_params = self._get_default_params()
        
        # 验证参数
        self._validate_params(cluster_params)
        
        # 生成数据
        data_list = []
        labels_list = []
        
        for cluster_id, params in cluster_params.items():
            n_points = int(n_samples * params['weight'])
            if n_points == 0:
                continue
                
            # 生成该cluster的数据
            cluster_data = np.random.multivariate_normal(
                mean=params['mean'],
                cov=params['cov'],
                size=n_points
            )
            
            data_list.append(cluster_data)
            labels_list.extend([cluster_id] * n_points)
        
        # 合并所有数据
        self.data = np.vstack(data_list)
        self.labels = np.array(labels_list)
        
        # 打乱数据顺序
        indices = np.random.permutation(len(self.data))
        self.data = self.data[indices]
        self.labels = self.labels[indices]
        
        return self.data, self.labels
    
    def _get_default_params(self):
        """获取默认的cluster参数"""
        default_params = {}
        
        for i in range(self.n_clusters):
            # 随机生成mean和cov
            mean = np.random.uniform(-5, 5, 2)
            # 生成正定协方差矩阵
            A = np.random.randn(2, 2)
            cov = A @ A.T + np.eye(2) * 0.1
            weight = 1.0 / self.n_clusters
            
            default_params[i] = {
                'mean': mean.tolist(),
                'cov': cov.tolist(),
                'weight': weight
            }
        
        return default_params
    
    def _validate_params(self, cluster_params):
        """验证参数的有效性"""
        total_weight = sum(params['weight'] for params in cluster_params.values())
        if not np.isclose(total_weight, 1.0, atol=1e-6):
            raise ValueError(f"所有权重之和必须为1，当前为{total_weight}")
        
        for cluster_id, params in cluster_params.items():
            mean = np.array(params['mean'])
            cov = np.array(params['cov'])
            
            if mean.ndim != 1:
                raise ValueError(f"Cluster {cluster_id}的mean必须是1维向量")
            
            if cov.ndim != 2 or cov.shape[0] != cov.shape[1]:
                raise ValueError(f"Cluster {cluster_id}的cov必须是方阵")
            
            if not np.allclose(cov, cov.T):
                raise ValueError(f"Cluster {cluster_id}的cov必须是对称矩阵")
            
            # 检查正定性
            try:
                np.linalg.cholesky(cov)
            except np.linalg.LinAlgError:
                raise ValueError(f"Cluster {cluster_id}的cov必须是正定矩阵")
    
    def fit_gmm(self, data=None):
        """
        使用sklearn的GMM拟合数据
        
        Parameters:
        -----------
        data : array-like, optional
            要拟合的数据，如果为None则使用生成的数据
        
        Returns:
        --------
        gmm : GaussianMixture
            拟合好的GMM模型
        """
        if data is None:
            data = self.data
        
        if data is None:
            raise ValueError("没有数据可供拟合，请先生成数据")
        
        self.gmm = GaussianMixture(
            n_components=self.n_clusters,
            random_state=self.random_state
        )
        self.gmm.fit(data)
        
        return self.gmm
    
    def plot_data(self, data=None, labels=None, title="GMM生成的数据"):
        """
        可视化生成的数据
        
        Parameters:
        -----------
        data : array-like, optional
            要绘制的数据
        labels : array-like, optional
            数据标签
        title : str
            图表标题
        """
        if data is None:
            data = self.data
        if labels is None:
            labels = self.labels
        
        if data is None:
            raise ValueError("没有数据可供绘制，请先生成数据")
        
        plt.figure(figsize=(10, 8))
        
        # 绘制散点图
        scatter = plt.scatter(data[:, 0], data[:, 1], c=labels, cmap='viridis', alpha=0.7)
        plt.colorbar(scatter, label='Cluster')
        
        plt.xlabel('X')
        plt.ylabel('Y')
        plt.title(title)
        plt.grid(True, alpha=0.3)
        
        # 添加cluster中心
        if self.gmm is not None:
            centers = self.gmm.means_
            plt.scatter(centers[:, 0], centers[:, 1], c='red', marker='x', s=200, linewidths=3, label='GMM Centers')
            plt.legend()
        
        plt.show()
    
    def plot_density(self, data=None, title="GMM Density Distribution"):
        """
        绘制GMM的密度分布
        
        Parameters:
        -----------
        data : array-like, optional
            要绘制的数据
        title : str
            图表标题
        """
        if data is None:
            data = self.data
        
        if data is None:
            raise ValueError("没有数据可供绘制，请先生成数据")
        
        if self.gmm is None:
            raise ValueError("请先拟合GMM模型")
        
        plt.figure(figsize=(12, 5))
        
        # 创建网格
        x_min, x_max = data[:, 0].min() - 1, data[:, 0].max() + 1
        y_min, y_max = data[:, 1].min() - 1, data[:, 1].max() + 1
        xx, yy = np.meshgrid(np.linspace(x_min, x_max, 100),
                             np.linspace(y_min, y_max, 100))
        
        # 计算密度
        grid_points = np.c_[xx.ravel(), yy.ravel()]
        density = np.exp(self.gmm.score_samples(grid_points))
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
        0: {
            'mean': [0, 0],
            'cov': [[1, 0.5], [0.5, 1]],
            'weight': 0.4
        },
        1: {
            'mean': [4, 4],
            'cov': [[0.8, -0.3], [-0.3, 0.8]],
            'weight': 0.3
        },
        2: {
            'mean': [-3, 2],
            'cov': [[1.2, 0], [0, 0.6]],
            'weight': 0.3
        }
    }
    
    generator2 = GMMDataGenerator(n_clusters=3, random_state=123)
    data2, labels2 = generator2.generate_data(n_samples=1500, cluster_params=custom_params)
    generator2.plot_data(title="GMM Data Generated with Custom Parameters")
    
    # 3. 拟合GMM并绘制密度分布
    print("\n3. 拟合GMM并绘制密度分布")
    generator2.fit_gmm()
    generator2.plot_density(title="Fitted GMM Density Distribution")
    
    # 4. 生成更多cluster的数据
    print("\n4. 生成5个cluster的数据")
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
