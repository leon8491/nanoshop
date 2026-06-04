#!/bin/bash
# NanoShop Agent 启动脚本

# --- RAG 配置 ---
export RAG_INDEX_DIR=/Users/zhangyiyan/githubproject/full_rag_data
export RAG_DENSE_BACKEND=faiss_ivf
export RAG_TOP_K=10
export RAG_FAISS_NPROBE=16

# --- 数据集路径 ---
export KINDRED_DATASET_PATH=/Users/zhangyiyan/githubproject/kindred-ecommerce-merchant-deals-dataset

# --- 启动 ---
conda run -n nanobot311 --no-capture-output nanobot agent
