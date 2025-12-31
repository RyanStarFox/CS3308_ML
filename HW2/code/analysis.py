#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
AIC和BIC模型选择分析
用于选择最优的因子数量m*
"""

import numpy as np
from FA import FAModel


class ModelSelector:
    """
    模型选择器
    使用AIC和BIC选择最优的因子数量
    """
    
    def __init__(self, max_iter=100, tol=1e-4, random_state=42):
        """
        初始化模型选择器
        
        Parameters:
        -----------
        max_iter : int, default=100
            EM算法最大迭代次数
        tol : float, default=1e-4
            EM算法收敛阈值
        random_state : int, default=42
            随机种子
        """
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state
    
    def select_by_aic(self, X, m_range):
        """
        使用AIC选择最优因子数量
        
        AIC准则：J_AIC(m) = ln[p(X|Θ_m)] - d_m
        选择使J_AIC最大的m
        
        Parameters:
        -----------
        X : array-like, shape (N, n)
            输入数据
        m_range : range or list
            要测试的因子数量范围，例如range(1, 6)
            
        Returns:
        --------
        best_m : int
            最优因子数量
        best_model : FAModel
            最优模型
        results : dict
            所有m值的结果，包含log_likelihood, aic, model等
        """
        print("=" * 50)
        print("AIC模型选择")
        print("=" * 50)
        print(f"测试因子数量范围: {list(m_range)}")
        print(f"数据形状: {X.shape}")
        
        N, n = X.shape
        results = {}
        
        for m in m_range:
            print(f"\n测试 m = {m}")
            print("-" * 30)
            
            # 创建并训练FA模型
            fa_model = FAModel(
                n_factors=m,
                max_iter=self.max_iter,
                tol=self.tol,
                random_state=self.random_state
            )
            fa_model.fit(X)
            
            # 计算对数似然
            log_likelihood = fa_model.compute_log_likelihood(X)
            
            # 计算自由参数数量
            d_m = fa_model.count_free_parameters()
            
            # 计算AIC：J_AIC(m) = ln[p(X|Θ_m)] - d_m
            aic = log_likelihood - d_m
            
            result = {
                'm': m,
                'log_likelihood': log_likelihood,
                'd_m': d_m,
                'aic': aic,
                'model': fa_model,
                'converged': fa_model.converged_,
                'n_iter': fa_model.n_iter_
            }
            
            results[m] = result
            
            print(f"对数似然: {log_likelihood:.4f}")
            print(f"自由参数数量 d_m: {d_m}")
            print(f"AIC (J_AIC): {aic:.4f}")
            print(f"收敛: {fa_model.converged_}")
        
        # 找到最优m（AIC最大）
        best_m = max(results.keys(), key=lambda m: results[m]['aic'])
        best_model = results[best_m]['model']
        
        print(f"\n{'='*50}")
        print(f"最优因子数量 m* = {best_m} (AIC最大)")
        print(f"最优AIC: {results[best_m]['aic']:.4f}")
        print(f"{'='*50}")
        
        return best_m, best_model, results
    
    def select_by_bic(self, X, m_range):
        """
        使用BIC选择最优因子数量
        
        BIC准则：J_BIC(m) = ln[p(X|Θ_m)] - (ln N / 2) * d_m
        选择使J_BIC最大的m
        
        Parameters:
        -----------
        X : array-like, shape (N, n)
            输入数据
        m_range : range or list
            要测试的因子数量范围，例如range(1, 6)
            
        Returns:
        --------
        best_m : int
            最优因子数量
        best_model : FAModel
            最优模型
        results : dict
            所有m值的结果，包含log_likelihood, bic, model等
        """
        print("=" * 50)
        print("BIC模型选择")
        print("=" * 50)
        print(f"测试因子数量范围: {list(m_range)}")
        print(f"数据形状: {X.shape}")
        
        N, n = X.shape
        results = {}
        
        for m in m_range:
            print(f"\n测试 m = {m}")
            print("-" * 30)
            
            # 创建并训练FA模型
            fa_model = FAModel(
                n_factors=m,
                max_iter=self.max_iter,
                tol=self.tol,
                random_state=self.random_state
            )
            fa_model.fit(X)
            
            # 计算对数似然
            log_likelihood = fa_model.compute_log_likelihood(X)
            
            # 计算自由参数数量
            d_m = fa_model.count_free_parameters()
            
            # 计算BIC：J_BIC(m) = ln[p(X|Θ_m)] - (ln N / 2) * d_m
            bic = log_likelihood - (np.log(N) / 2) * d_m
            
            result = {
                'm': m,
                'log_likelihood': log_likelihood,
                'd_m': d_m,
                'bic': bic,
                'model': fa_model,
                'converged': fa_model.converged_,
                'n_iter': fa_model.n_iter_
            }
            
            results[m] = result
            
            print(f"对数似然: {log_likelihood:.4f}")
            print(f"自由参数数量 d_m: {d_m}")
            print(f"BIC (J_BIC): {bic:.4f}")
            print(f"收敛: {fa_model.converged_}")
        
        # 找到最优m（BIC最大）
        best_m = max(results.keys(), key=lambda m: results[m]['bic'])
        best_model = results[best_m]['model']
        
        print(f"\n{'='*50}")
        print(f"最优因子数量 m* = {best_m} (BIC最大)")
        print(f"最优BIC: {results[best_m]['bic']:.4f}")
        print(f"{'='*50}")
        
        return best_m, best_model, results
    
    def select_both(self, X, m_range):
        """
        同时使用AIC和BIC进行模型选择
        
        Parameters:
        -----------
        X : array-like, shape (N, n)
            输入数据
        m_range : range or list
            要测试的因子数量范围
            
        Returns:
        --------
        aic_best_m : int
            AIC选择的最优因子数量
        aic_best_model : FAModel
            AIC选择的最优模型
        aic_results : dict
            AIC结果
        bic_best_m : int
            BIC选择的最优因子数量
        bic_best_model : FAModel
            BIC选择的最优模型
        bic_results : dict
            BIC结果
        """
        # AIC选择
        aic_best_m, aic_best_model, aic_results = self.select_by_aic(X, m_range)
        
        # BIC选择
        bic_best_m, bic_best_model, bic_results = self.select_by_bic(X, m_range)
        
        return (aic_best_m, aic_best_model, aic_results,
                bic_best_m, bic_best_model, bic_results)


def example_usage():
    """使用示例"""
    from data_generate import FADataGenerator
    
    print("=== 模型选择使用示例 ===\n")
    
    # 生成数据
    print("1. 生成FA数据")
    generator = FADataGenerator(N=100, n=10, m=3, sigma2=0.1, random_state=42)
    X, true_params = generator.generate_data(return_params=True)
    
    print(f"数据形状: {X.shape}")
    print(f"真实因子数量: {true_params['m']}")
    
    # 模型选择
    print("\n2. 进行模型选择")
    selector = ModelSelector(max_iter=100, tol=1e-4, random_state=42)
    
    m_range = range(1, 6)
    aic_best_m, aic_model, aic_results, \
    bic_best_m, bic_model, bic_results = selector.select_both(X, m_range)
    
    # 输出结果
    print("\n3. 结果总结")
    print(f"真实因子数量: {true_params['m']}")
    print(f"AIC选择的最优m*: {aic_best_m}")
    print(f"BIC选择的最优m*: {bic_best_m}")
    
    # 显示所有m的AIC和BIC值
    print("\n4. 所有m的AIC和BIC值")
    print("m\t对数似然\tAIC\t\tBIC")
    print("-" * 50)
    for m in m_range:
        if m in aic_results and m in bic_results:
            ll = aic_results[m]['log_likelihood']
            aic = aic_results[m]['aic']
            bic = bic_results[m]['bic']
            print(f"{m}\t{ll:.2f}\t\t{aic:.2f}\t\t{bic:.2f}")
    
    return selector, aic_results, bic_results


if __name__ == "__main__":
    # 运行示例
    selector, aic_results, bic_results = example_usage()
    
    print("\n=== 使用说明 ===")
    print("1. 创建ModelSelector实例")
    print("2. 调用select_by_aic()或select_by_bic()进行模型选择")
    print("3. 或调用select_both()同时进行AIC和BIC选择")
    print("4. 返回最优m*、最优模型和所有结果")


