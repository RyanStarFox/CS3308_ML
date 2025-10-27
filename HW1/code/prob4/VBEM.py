import numpy as np
from sklearn.mixture import BayesianGaussianMixture
from sklearn.metrics import adjusted_rand_score, silhouette_score
from data_generate import GMMDataGenerator

class VBEMModel:
    """
    变分贝叶斯EM算法GMM模型
    用于训练GMM和模型选择
    """

    def __init__(self, random_state=42, max_components=None, 
                 weight_concentration_prior_type='dirichlet_process',
                 weight_concentration_prior=0.01):
        """
        初始化VBEM模型
        
        Parameters:
        -----------
        random_state : int, default=42
            随机种子
        max_components : int, optional
            最大组件数量，如果为None则使用数据维度
        weight_concentration_prior_type : str, default='dirichlet_process'
            权重集中先验类型
        weight_concentration_prior : float, default=0.01
            权重集中先验参数
        """
        self.random_state = random_state
        self.max_components = max_components
        self.weight_concentration_prior_type = weight_concentration_prior_type
        self.weight_concentration_prior = weight_concentration_prior
        self.bgmm = None
        self.is_fitted = False

    def fit(self, X, n_clusters=None):
        """
        使用VBEM算法拟合GMM模型
        
        Parameters:
        -----------
        X : array-like, shape (n_samples, n_features)
            输入数据（不带标签）
        n_clusters : int, optional
            聚类数量，如果为None则自动确定
            
        Returns:
        --------
        self : VBEMModel
            训练好的模型
        """
        print(f"开始VBEM算法训练")
        print(f"数据形状: {X.shape}")
        
        # 设置最大组件数量
        if self.max_components is None:
            self.max_components = min(X.shape[0], X.shape[1] * 2)
        
        if n_clusters is not None:
            self.max_components = n_clusters
        
        print(f"最大组件数量: {self.max_components}")
        
        # 使用sklearn的BayesianGaussianMixture进行VBEM算法训练
        self.bgmm = BayesianGaussianMixture(
            n_components=self.max_components,
            random_state=self.random_state,
            weight_concentration_prior_type=self.weight_concentration_prior_type,
            weight_concentration_prior=self.weight_concentration_prior,
            init_params='kmeans',
            max_iter=100,
            tol=1e-3
        )
        self.bgmm.fit(X)
        self.is_fitted = True
        
        # 获取实际使用的组件数量
        n_components_used = np.sum(self.bgmm.weights_ > 1e-6)
        
        print(f"VBEM算法训练完成")
        print(f"收敛: {self.bgmm.converged_}")
        print(f"迭代次数: {self.bgmm.n_iter_}")
        print(f"实际使用的组件数量: {n_components_used}")
        print(f"对数似然: {self.bgmm.score(X):.4f}")
        print(f"变分下界: {self.bgmm.lower_bound_:.4f}")
        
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
        
        return self.bgmm.predict(X)

    def predict_proba(self, X):
        """
        预测数据点属于每个cluster的概率
        
        Parameters:
        -----------
        X : array-like, shape (n_samples, n_features)
            输入数据
            
        Returns:
        --------
        proba : array-like, shape (n_samples, n_components)
            每个数据点属于每个cluster的概率
        """
        if not self.is_fitted:
            raise ValueError("模型尚未训练，请先调用fit()方法")
        
        return self.bgmm.predict_proba(X)

    def evaluate(self, X, true_labels):
        """
        评估模型性能
        
        Parameters:
        -----------
        X : array-like, shape (n_samples, n_features)
            输入数据
        true_labels : array-like, shape (n_samples,)
            真实标签
            
        Returns:
        --------
        metrics : dict
            包含各种评估指标的字典
        """
        if not self.is_fitted:
            raise ValueError("模型尚未训练，请先调用fit()方法")
        
        predicted_labels = self.predict(X)
        
        # 计算各种评估指标
        log_likelihood = self.bgmm.score(X)
        lower_bound = self.bgmm.lower_bound_
        silhouette = silhouette_score(X, predicted_labels)
        ari = adjusted_rand_score(true_labels, predicted_labels)
        
        # 计算变分信息准则 (VIC)
        n_samples, n_features = X.shape
        n_components_used = np.sum(self.bgmm.weights_ > 1e-6)
        
        # VIC = -2 * lower_bound + penalty
        # penalty = 2 * (n_components_used * (n_features + 1) + n_features * (n_features + 1) / 2)
        penalty = 2 * (n_components_used * (n_features + 1) + n_features * (n_features + 1) / 2)
        vic = -2 * lower_bound + penalty
        
        metrics = {
            'log_likelihood': log_likelihood,
            'lower_bound': lower_bound,
            'vic': vic,
            'silhouette_score': silhouette,
            'adjusted_rand_score': ari,
            'n_components_used': n_components_used,
            'converged': self.bgmm.converged_,
            'n_iter': self.bgmm.n_iter_
        }
        
        return metrics

    def select_best_k_vic(self, data, k_range=range(2, 11)):
        """
        使用变分信息准则(VIC)选择最佳K值
        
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
        best_model : VBEMModel
            最佳模型
        results : dict
            所有K值的详细结果
        """
        print("VIC模型选择")
        print("=" * 50)
        print(f"测试K值范围: {list(k_range)}")
        print(f"数据形状: {data.shape}")
        print()
        
        results = {}
        best_vic = float('inf')
        best_k = None
        best_model = None
        
        for k in k_range:
            print(f"测试 K = {k}")
            print("-" * 20)
            
            # 创建VBEM模型并训练
            vbem_model = VBEMModel(random_state=self.random_state)
            vbem_model.fit(data, n_clusters=k)
            
            # 评估模型
            metrics = vbem_model.evaluate(data, data)  # 使用数据本身作为"真实标签"来计算VIC
            
            result = {
                'vic': metrics['vic'],
                'lower_bound': metrics['lower_bound'],
                'log_likelihood': metrics['log_likelihood'],
                'silhouette_score': metrics['silhouette_score'],
                'n_components_used': metrics['n_components_used'],
                'model': vbem_model
            }
            
            results[k] = result
            
            print(f"VIC: {metrics['vic']:.4f}")
            print(f"变分下界: {metrics['lower_bound']:.4f}")
            print(f"对数似然: {metrics['log_likelihood']:.4f}")
            print(f"轮廓系数: {metrics['silhouette_score']:.4f}")
            print(f"实际使用组件数: {metrics['n_components_used']}")
            print()
            
            # 更新最佳模型
            if metrics['vic'] < best_vic:
                best_vic = metrics['vic']
                best_k = k
                best_model = vbem_model
        
        print(f"最佳K值: {best_k} (VIC最小)")
        print(f"最佳VIC: {best_vic:.4f}")
        
        return best_k, best_model, results

    def get_component_info(self):
        """
        获取组件信息
        
        Returns:
        --------
        info : dict
            包含组件权重、均值、协方差等信息
        """
        if not self.is_fitted:
            raise ValueError("模型尚未训练，请先调用fit()方法")
        
        # 获取有效组件（权重大于阈值的组件）
        effective_components = self.bgmm.weights_ > 1e-6
        
        info = {
            'weights': self.bgmm.weights_[effective_components],
            'means': self.bgmm.means_[effective_components],
            'covariances': self.bgmm.covariances_[effective_components],
            'n_effective_components': np.sum(effective_components),
            'all_weights': self.bgmm.weights_,
            'all_means': self.bgmm.means_,
            'all_covariances': self.bgmm.covariances_
        }
        
        return info


def run_vbem_algorithm(data, labels, n_components=3, random_state=42):
    """
    运行VBEM算法的完整流程
    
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
    vbem_model : VBEMModel
        训练好的VBEM模型
    predicted_labels : array-like
        预测标签
    metrics : dict
        评估指标
    """
    print("=" * 50)
    print("VBEM算法GMM聚类")
    print("=" * 50)
    
    # 创建VBEM模型并训练
    vbem_model = VBEMModel(random_state=random_state)
    vbem_model.fit(data, n_clusters=n_components)
    
    # 预测
    predicted_labels = vbem_model.predict(data)
    
    # 评估
    metrics = vbem_model.evaluate(data, labels)
    
    print(f"\n评估结果:")
    print(f"调整兰德指数: {metrics['adjusted_rand_score']:.4f}")
    print(f"轮廓系数: {metrics['silhouette_score']:.4f}")
    print(f"变分下界: {metrics['lower_bound']:.4f}")
    print(f"VIC: {metrics['vic']:.4f}")
    print(f"实际使用组件数: {metrics['n_components_used']}")
    
    return vbem_model, predicted_labels, metrics


def demo_vbem_algorithm(data, true_labels):
    """
    VBEM算法演示
    
    Parameters:
    -----------
    data : array-like, shape (n_samples, n_features)
        输入数据
    true_labels : array-like, shape (n_samples,)
        真实标签
        
    Returns:
    --------
    vbem_model : VBEMModel
        训练好的VBEM模型
    predicted_labels : array-like
        预测标签
    metrics : dict
        评估指标
    vic_results : dict
        VIC选择结果
    """
    print("=" * 50)
    print("VBEM算法演示")
    print("=" * 50)
    
    # 运行VBEM算法
    vbem_model, predicted_labels, metrics = run_vbem_algorithm(
        data, true_labels, n_components=3, random_state=42
    )
    
    # 使用VIC选择最佳K
    print("\n" + "=" * 50)
    print("VIC模型选择")
    print("=" * 50)
    temp_vbem_model = VBEMModel(random_state=42)
    vic_k, vic_model, vic_results = temp_vbem_model.select_best_k_vic(data, k_range=range(2, 6))
    
    print(f"\n最终结果:")
    print(f"VIC选择的K值: {vic_k}")
    print(f"真实K值: {len(np.unique(true_labels))}")
    
    return vbem_model, predicted_labels, metrics, vic_results


if __name__ == "__main__":
    # 生成带标签的测试数据（用于验证）
    generator = GMMDataGenerator(n_clusters=3, random_state=42)
    data_with_labels, true_labels = generator.generate_data(n_samples=1000, return_labels=True)
    
    # 生成不带标签的数据（用于VBEM算法训练）
    data_without_labels = generator.generate_data(n_samples=1000, return_labels=False)
    
    print("=== 实验数据 ===")
    print(f"带标签数据形状: {data_with_labels.shape}")
    print(f"不带标签数据形状: {data_without_labels.shape}")
    print(f"真实cluster数量: {len(np.unique(true_labels))}")
    
    # 使用不带标签的数据进行VBEM算法训练和模型选择
    vbem_model, predicted_labels, metrics, vic_results = demo_vbem_algorithm(data_without_labels, true_labels)
    
    print("\n" + "=" * 50)
    print("实验完成！")
    print("=" * 50)
    print("实验流程:")
    print("1. data_generate.py 生成带标签和不带标签的虚拟数据")
    print("2. VBEMModel 读取不带标签的数据进行VBEM算法训练")
    print("3. 验证不同k值对GMM模型的影响")
    print("4. 使用VIC筛选最佳k值")