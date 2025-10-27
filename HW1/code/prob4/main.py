from data_generate import GMMDataGenerator
from EM import EMModel
from VBEM import VBEMModel
from plot import GMMPlotter

if __name__ == "__main__":
    # 生成数据
    generator = GMMDataGenerator(n_clusters=5, random_state=42)
    data, labels = generator.generate_data(n_samples=1000)
    
    # 创建绘图器并绘制生成的数据
    plotter = GMMPlotter()
    # 定义初始分类数量
    n_clusters = 10

    # AIC and BIC model selection
    # 创建EM模型并训练
    em_model = EMModel(random_state=42)
    em_model.fit(data, n_clusters)
    # 预测并绘制结果
    predicted_labels = em_model.predict(data)
    
    # 评估模型性能
    metrics = em_model.evaluate(data, labels)
    print(f"模型评估结果: {metrics}")
    
    # AIC和BIC选择最佳K
    aic_k, aic_model, aic_results = em_model.select_best_k_aic(data, k_range=range(2, 10))
    bic_k, bic_model, bic_results = em_model.select_best_k_bic(data, k_range=range(2, 10))

    # 提取绘图所需的数据
    k_values = list(aic_results.keys())
    aic_values = [aic_results[k]['aic'] for k in k_values]
    bic_values = [bic_results[k]['bic'] for k in k_values]
    
    # 绘制模型选择曲线
 
    # 绘制AIC和BIC选择的最佳模型结果
    
    print(f"AIC选择的最佳K: {aic_k}")
    print(f"BIC选择的最佳K: {bic_k}")
    
    # VBEM
    vbem_model = VBEMModel(random_state=100)
    vbem_model.fit(data, n_clusters)
    predicted_labels = vbem_model.predict(data)
    
    # 评估模型性能
    metrics = vbem_model.evaluate(data, labels)
    print(f"模型评估结果: {metrics}")

    # overall plotting - 综合对比图
    plotter.plot_algorithm_comparison(
        data=data,
        labels=labels,
        em_model=em_model,
        aic_model=aic_model,
        bic_model=bic_model,
        vbem_model=vbem_model,
        aic_k=aic_k,
        bic_k=bic_k,
        aic_values=aic_values,
        bic_values=bic_values,
        n_clusters=n_clusters,
        k_values=k_values
    )
    