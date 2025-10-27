from data_generate import GMMDataGenerator
from EM_RPCL import RPCL_EMModel
from plot import GMMPlotter

if __name__ == "__main__":
    # 生成数据
    generator = GMMDataGenerator(n_clusters=3, random_state=100)
    data, labels = generator.generate_data(n_samples=1000)
    
    # 创建绘图器并绘制生成的数据
    plotter = GMMPlotter()
    # 定义初始分类数量
    n_clusters = 5

    # 创建EM_RPCL模型并训练
    em_rpcl_model = RPCL_EMModel(random_state=42)
    em_rpcl_model.fit(data, n_clusters)
    # 预测并绘制结果
    predicted_labels = em_rpcl_model.predict(data)
    # 获取模型参数中的中心点
    model_params = em_rpcl_model.get_model_params()
    predicted_centers = model_params['means']
    
    # 获取真实中心点
    true_centers = generator.get_centers()
    
    # 绘制对比图并保存
    plotter.plot_comparison(data, labels, predicted_labels, 
                           true_centers=true_centers, 
                           predicted_centers=predicted_centers,
                           save_path="rpcl_em_comparison.png")
    
    # 评估模型性能
    metrics = em_rpcl_model.evaluate(data, labels)
    print(f"模型评估结果: {metrics}")