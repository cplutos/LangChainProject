import ast

import pandas as pd
import numpy as np
from langchain_huggingface import HuggingFaceEmbeddings

model_name = "BAAI/bge-small-zh-v1.5"
model_kwargs = {'device': 'cpu'}
encode_kwargs = {'normalize_embeddings': True}  # set True to compute cosine similarity


bge_hf_embedding = HuggingFaceEmbeddings(
    model_name=model_name,
    model_kwargs=model_kwargs,
    encode_kwargs=encode_kwargs,
    cache_folder=r"D:Workspace/model_caches/huggingface_cache"
)


def text_2_embedding(text):
    resp = bge_hf_embedding.embed_documents(
        [text]
    )
    return resp[0]


def embedding_2_file(source_file, output_file):
    """读取原始的美食评论数据，通过调用Embedding模型"""
    # 步骤：1. 准备数据并读取
    df = pd.read_csv(source_file, index_col=0)

    df = df[['Time', 'ProductId', 'UserId', 'Score', 'Summary', 'Text']]

    print(df.read(2))

    # 步骤2：清洗数据和合并数据
    # df = df.dropna()
    # 把评论的摘要和内容字段合并成 一个字段（方便后续处理）
    df['text_context'] = 'Summary: ' + df.Summary.str.strip() + ' Text: ' + df.Text.str.strip()
    print(df.read(2))  # 增加一个text_content

    # 步骤3：向量化，存到一个新的文件中
    df['embedding'] = df.text_context.apply(lambda x: text_2_embedding(x))
    df.to_csv(output_file)


if __name__ == '__main__':
    embedding_2_file('../datas/fine_food_reviews_1k.csv', '../datas/output_embedding.csv')
