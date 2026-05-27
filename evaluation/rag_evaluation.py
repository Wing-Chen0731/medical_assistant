# RAG检索质量评估脚本
# 评估指标：Hit Rate, MRR, NDCG, 召回率

import json
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from medical_retrieval_tool import medical_knowledge_retriever, build_medical_db, embedding_model
from langchain_community.vectorstores import FAISS
from typing import List, Dict
import numpy as np


def load_test_cases(filepath: str) -> List[Dict]:
    """加载测试用例"""
    with open(filepath, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return data['test_cases']


def hit_rate_at_k(retrieved_docs: List[str], expected_keywords: List[str], k: int = 5) -> int:
    """
    计算Hit Rate@K：前K个检索结果中是否包含期望关键词
    
    Args:
        retrieved_docs: 检索到的文档列表
        expected_keywords: 期望的关键词列表
        k: 考虑前K个结果
    
    Returns:
        1表示命中，0表示未命中
    """
    top_k_docs = retrieved_docs[:k]
    for doc in top_k_docs:
        for keyword in expected_keywords:
            if keyword in doc:
                return 1
    return 0


def mrr_at_k(retrieved_docs: List[str], expected_keywords: List[str], k: int = 5) -> float:
    """
    计算MRR@K (Mean Reciprocal Rank)
    
    Returns:
        第一个命中结果的排名倒数，未命中返回0
    """
    top_k_docs = retrieved_docs[:k]
    for rank, doc in enumerate(top_k_docs, 1):
        for keyword in expected_keywords:
            if keyword in doc:
                return 1.0 / rank
    return 0.0


def dcg_at_k(relevances: List[int], k: int) -> float:
    """计算DCG@K"""
    relevances = relevances[:k]
    dcg = 0.0
    for i, rel in enumerate(relevances):
        dcg += (2 ** rel - 1) / np.log2(i + 2)  # i+2因为log2(1)=0
    return dcg


def ndcg_at_k(retrieved_docs: List[str], expected_keywords: List[str], k: int = 5) -> float:
    """
    计算NDCG@K (Normalized Discounted Cumulative Gain)
    
    Returns:
        NDCG值，范围[0, 1]
    """
    # 计算相关性分数
    relevances = []
    for doc in retrieved_docs[:k]:
        relevance = 0
        for keyword in expected_keywords:
            if keyword in doc:
                relevance = 1
                break
        relevances.append(relevance)
    
    # 计算DCG
    dcg = dcg_at_k(relevances, k)
    
    # 计算理想DCG
    ideal_relevances = sorted(relevances, reverse=True)
    idcg = dcg_at_k(ideal_relevances, k)
    
    if idcg == 0:
        return 0.0
    return dcg / idcg


def recall_at_k(retrieved_docs: List[str], all_relevant: List[str], k: int = 5) -> float:
    """
    计算召回率@K
    
    Args:
        retrieved_docs: 检索到的文档列表
        all_relevant: 所有相关文档（简化版：使用期望关键词匹配）
        k: 考虑前K个结果
    
    Returns:
        召回率
    """
    top_k_docs = retrieved_docs[:k]
    relevant_retrieved = 0
    
    for keyword in all_relevant:
        for doc in top_k_docs:
            if keyword in doc:
                relevant_retrieved += 1
                break
    
    return relevant_retrieved / len(all_relevant) if all_relevant else 0.0


def evaluate_retrieval(test_cases: List[Dict], top_k: int = 5) -> Dict:
    """
    评估RAG检索质量
    
    Args:
        test_cases: 测试用例列表
        top_k: 检索返回的文档数量
    
    Returns:
        评估指标字典
    """
    hit_rates = []
    mrrs = []
    ndcgs = []
    recalls = []
    
    print(f"\n{'='*60}")
    print(f"RAG检索质量评估 (Top-{top_k})")
    print(f"{'='*60}")
    print(f"测试用例数: {len(test_cases)}")
    print("-" * 60)
    
    for case in test_cases:
        symptom = case['symptom']
        expected_diseases = case['expected_diseases']
        
        # 执行检索
        retrieved_docs = medical_knowledge_retriever(symptom, top_k=top_k)
        
        # 计算各项指标
        hr = hit_rate_at_k(retrieved_docs, expected_diseases, top_k)
        mrr = mrr_at_k(retrieved_docs, expected_diseases, top_k)
        ndcg = ndcg_at_k(retrieved_docs, expected_diseases, top_k)
        recall = recall_at_k(retrieved_docs, expected_diseases, top_k)
        
        hit_rates.append(hr)
        mrrs.append(mrr)
        ndcgs.append(ndcg)
        recalls.append(recall)
    
    # 计算平均值
    avg_hit_rate = np.mean(hit_rates)
    avg_mrr = np.mean(mrrs)
    avg_ndcg = np.mean(ndcgs)
    avg_recall = np.mean(recalls)
    
    results = {
        'total_cases': len(test_cases),
        'top_k': top_k,
        'hit_rate': round(avg_hit_rate, 4),
        'mrr': round(avg_mrr, 4),
        'ndcg': round(avg_ndcg, 4),
        'recall': round(avg_recall, 4)
    }
    
    print(f"\n评估结果:")
    print(f"  Hit Rate@{top_k}: {avg_hit_rate:.4f} ({avg_hit_rate*100:.2f}%)")
    print(f"  MRR@{top_k}:      {avg_mrr:.4f}")
    print(f"  NDCG@{top_k}:     {avg_ndcg:.4f}")
    print(f"  Recall@{top_k}:   {avg_recall:.4f} ({avg_recall*100:.2f}%)")
    print("=" * 60)
    
    return results


def evaluate_by_category(test_cases: List[Dict], top_k: int = 5) -> Dict:
    """按类别评估检索质量"""
    categories = {}
    
    for case in test_cases:
        category = case['category']
        if category not in categories:
            categories[category] = []
        categories[category].append(case)
    
    print(f"\n{'='*60}")
    print("按类别评估检索质量")
    print("=" * 60)
    
    category_results = {}
    for category, cases in categories.items():
        results = evaluate_retrieval(cases, top_k)
        category_results[category] = results
        print(f"{category}: Hit Rate={results['hit_rate']:.4f}, Recall={results['recall']:.4f}")
    
    return category_results


def evaluate_by_severity(test_cases: List[Dict], top_k: int = 5) -> Dict:
    """按严重程度评估检索质量"""
    severities = {}
    
    for case in test_cases:
        severity = case.get('severity', '未知')
        if severity not in severities:
            severities[severity] = []
        severities[severity].append(case)
    
    print(f"\n{'='*60}")
    print("按严重程度评估检索质量")
    print("=" * 60)
    
    severity_results = {}
    for severity, cases in severities.items():
        results = evaluate_retrieval(cases, top_k)
        severity_results[severity] = results
    
    return severity_results


def run_full_evaluation():
    """运行完整评估"""
    # 加载测试用例
    test_cases = load_test_cases('evaluation/test_cases.json')
    
    # 确保知识库已构建
    try:
        medical_knowledge_retriever("测试", top_k=1)
    except:
        print("首次运行，正在构建知识库...")
        build_medical_db()
    
    # 运行评估
    print("\n" + "=" * 60)
    print("开始RAG检索质量完整评估")
    print("=" * 60)
    
    # 整体评估（不同K值）
    all_results = {}
    for k in [1, 3, 5, 10]:
        all_results[f'top_{k}'] = evaluate_retrieval(test_cases, top_k=k)
    
    # 按类别评估
    category_results = evaluate_by_category(test_cases, top_k=5)
    
    # 按严重程度评估
    severity_results = evaluate_by_severity(test_cases, top_k=5)
    
    # 保存结果
    final_results = {
        'overall': all_results,
        'by_category': category_results,
        'by_severity': severity_results
    }
    
    with open('evaluation/rag_evaluation_results.json', 'w', encoding='utf-8') as f:
        json.dump(final_results, f, ensure_ascii=False, indent=2)
    
    print("\n评估结果已保存至 evaluation/rag_evaluation_results.json")
    
    return final_results


if __name__ == "__main__":
    run_full_evaluation()
