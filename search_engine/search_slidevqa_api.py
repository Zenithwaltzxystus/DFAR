# from fastapi import FastAPI, Query, HTTPException
# from pydantic import BaseModel
# import uvicorn
# from typing import List, Dict, Any
# from search_limited import SearchEngineLimited
# import os

# dataset_dir = './search_engine/corpus'

# # 创建 FastAPI 应用实例
# app = FastAPI(
#     title="Limited Hybrid Search Engine API",
#     description="Provides file-limited search functionality using Jina V4 or ColQwen2 embeddings.",
#     version="1.0.0",
# )

# # 全局变量，用于存储 SearchEngineLimited 实例
# search_engine = None


# # Request model for batch search
# class SearchRequest(BaseModel):
#     queries: List[str]
#     file_hashes: List[str]
#     top_k: int = 10
    
#     class Config:
#         json_schema_extra = {
#             "example": {
#                 "queries": ["document analysis", "financial report"],
#                 "file_hashes": [
#                     "03c7d62afbcc088cad1c810c09a71df29a29c968",
#                     "03c7d62afbcc088cad1c810c09a71df29a29c968"
#                 ],
#                 "top_k": 10
#             }
#         }


# # 在应用启动时初始化 SearchEngineLimited
# @app.on_event("startup")
# async def startup_event():
#     global search_engine
#     print("Initializing SearchEngineLimited with ColQwen2...")
    
#     # ============================================================
#     # ColQwen2 Configuration (Current - Active)
#     # ============================================================
#     model_path = "DFAR/models/colqwen2-v1.0"
#     search_engine = SearchEngineLimited(
#         dataset_dir=dataset_dir,
#         node_dir_prefix='colqwen_ingestion',  # Use ColQwen2 embeddings
#         embed_model_name=model_path,
#         model_type='colqwen',  # Use ColQwen2 model
#         device='cuda'  # or 'cuda:0', 'cuda:1', 'cpu'
#     )
    
#     # ============================================================
#     # JINA V4 Configuration (Original - Commented Out)
#     # ============================================================
#     # Uncomment below to switch back to Jina V4
#     # model_path = "DFAR/models/jina-embeddings-v4"
#     # search_engine = SearchEngineLimited(
#     #     dataset_dir=dataset_dir,
#     #     node_dir_prefix='jina_ingestion',  # Use Jina embeddings
#     #     embed_model_name=model_path,
#     #     model_type='jina',  # Use Jina model
#     #     device='cuda'
#     # )
    
#     print(f"[API] SearchEngineLimited initialized successfully!")
#     print(f"[API] Model type: {search_engine.model_type}")
#     print(f"[API] Node directory: {search_engine.node_dir}")
#     print(f"[API] Number of images: {search_engine.image_nums}")
#     print(f"[API] Number of indexed files: {len(search_engine.file_to_nodes)}")


# # 定义搜索 API 端点
# @app.post(
#     "/search_limited",
#     summary="Perform a file-limited search query.",
#     description="Executes a search using the initialized SearchEngineLimited and returns results limited to specific PDF files.",
#     response_model=List[List[Dict[str, Any]]]
# )
# async def search_limited(request: SearchRequest):
#     """
#     执行文件限制的搜索操作。
    
#     Args:
#         request: SearchRequest containing:
#             - queries: 搜索查询字符串列表
#             - file_hashes: 对应的文件哈希列表（PDF文件名去除.pdf后缀）
#             - top_k: 每个查询返回的最大结果数（默认10）

#     Returns:
#         搜索结果列表。每个query返回一个结果列表，每个结果包含idx和image_file。
#     """
#     # Validate input
#     if len(request.queries) != len(request.file_hashes):
#         raise HTTPException(
#             status_code=400,
#             detail=f"Number of queries ({len(request.queries)}) must match number of file_hashes ({len(request.file_hashes)})"
#         )
    
#     # Call search engine
#     try:
#         results_batch = search_engine.batch_search_limited(
#             request.queries, 
#             request.file_hashes, 
#             top_k=request.top_k
#         )
#     except Exception as e:
#         raise HTTPException(status_code=500, detail=f"Search failed: {str(e)}")
    
#     # Format results
#     formatted_results = [
#         [
#             dict(
#                 idx=idx,
#                 image_file=os.path.join(f'./search_engine/corpus/img', file)
#             ) 
#             for idx, file in enumerate(query_results)
#         ] 
#         for query_results in results_batch
#     ]
    
#     return formatted_results


# # 健康检查端点
# @app.get("/health")
# async def health_check():
#     """健康检查端点"""
#     return {
#         "status": "healthy",
#         "model_type": search_engine.model_type if search_engine else None,
#         "num_images": search_engine.image_nums if search_engine else 0,
#         "num_files": len(search_engine.file_to_nodes) if search_engine else 0
#     }


# # 获取文件信息端点
# @app.get("/file_info/{file_hash}")
# async def get_file_info(file_hash: str):
#     """
#     获取特定文件的图片数量信息
    
#     Args:
#         file_hash: PDF文件哈希（不含.pdf后缀）
        
#     Returns:
#         文件信息，包含图片数量
#     """
#     if file_hash not in search_engine.file_to_nodes:
#         raise HTTPException(status_code=404, detail=f"File hash '{file_hash}' not found")
    
#     node_indices = search_engine.file_to_nodes[file_hash]
#     image_files = [search_engine.nodes[idx].metadata['file_name'] for idx in node_indices]
    
#     return {
#         "file_hash": file_hash,
#         "num_images": len(node_indices),
#         "image_files": image_files[:10]  # Return first 10 as sample
#     }


# if __name__ == "__main__":
#     uvicorn.run(app, host="0.0.0.0", port=8003)



from fastapi import FastAPI, Query, HTTPException
from pydantic import BaseModel
import uvicorn
from typing import List, Dict, Any
from search_slidevqa import SearchEngineLimited
import os

dataset_dir = './search_engine/corpus_slidevqa'

# 创建 FastAPI 应用实例
app = FastAPI(
    title="Limited Hybrid Search Engine API",
    description="Provides file-limited search functionality using Jina V4 or ColQwen2 embeddings.",
    version="1.0.0",
)

# 全局变量，用于存储 SearchEngineLimited 实例
search_engine = None


# Request model for batch search
class SearchRequest(BaseModel):
    queries: List[str]
    file_hashes: List[str]
    top_k: int = 10
    
    class Config:
        json_schema_extra = {
            "example": {
                "queries": ["document analysis", "financial report"],
                "file_hashes": [
                    "03c7d62afbcc088cad1c810c09a71df29a29c968",
                    "03c7d62afbcc088cad1c810c09a71df29a29c968"
                ],
                "top_k": 10
            }
        }


# 在应用启动时初始化 SearchEngineLimited
@app.on_event("startup")
async def startup_event():
    global search_engine
    print("Initializing SearchEngineLimited with Jina V4...")
    
    # ============================================================
    # Jina V4 Configuration (Current - Active)
    # ============================================================
    model_path = "DFAR/models/jina-embeddings-v4"
    search_engine = SearchEngineLimited(
        dataset_dir=dataset_dir,
        node_dir_prefix='jina_ingestion',  # Use Jina V4 embeddings
        embed_model_name=model_path,
        model_type='jina',  # Use Jina V4 model
        device='cuda'  # or 'cuda:0', 'cuda:1', 'cpu'
    )
    
    # ============================================================
    # ColQwen2 Configuration (Alternative - Commented Out)
    # ============================================================
    # Uncomment below to switch to ColQwen2
    # model_path = "DFAR/models/colqwen2-v1.0"
    # search_engine = SearchEngineLimited(
    #     dataset_dir=dataset_dir,
    #     node_dir_prefix='colqwen_ingestion',  # Use ColQwen2 embeddings
    #     embed_model_name=model_path,
    #     model_type='colqwen',  # Use ColQwen2 model
    #     device='cuda'
    # )
    
    print(f"[API] SearchEngineLimited initialized successfully!")
    print(f"[API] Model type: {search_engine.model_type}")
    print(f"[API] Node directory: {search_engine.node_dir}")
    print(f"[API] Number of images: {search_engine.image_nums}")
    print(f"[API] Number of indexed files: {len(search_engine.file_to_nodes)}")


# 定义搜索 API 端点
@app.post(
    "/search_limited",
    summary="Perform a file-limited search query.",
    description="Executes a search using the initialized SearchEngineLimited and returns results limited to specific PDF files.",
    response_model=List[List[Dict[str, Any]]]
)
async def search_limited(request: SearchRequest):
    """
    执行文件限制的搜索操作。
    
    Args:
        request: SearchRequest containing:
            - queries: 搜索查询字符串列表
            - file_hashes: 对应的文件哈希列表（PDF文件名去除.pdf后缀）
            - top_k: 每个查询返回的最大结果数（默认10）

    Returns:
        搜索结果列表。每个query返回一个结果列表，每个结果包含idx和image_file。
    """
    # Validate input
    if len(request.queries) != len(request.file_hashes):
        raise HTTPException(
            status_code=400,
            detail=f"Number of queries ({len(request.queries)}) must match number of file_hashes ({len(request.file_hashes)})"
        )
    
    # Call search engine
    try:
        results_batch = search_engine.batch_search_limited(
            request.queries, 
            request.file_hashes, 
            top_k=request.top_k
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Search failed: {str(e)}")
    
    # Format results
    formatted_results = [
        [
            dict(
                idx=idx,
                image_file=os.path.join(f'./search_engine/corpus_slidevqa/img', file)
            ) 
            for idx, file in enumerate(query_results)
        ] 
        for query_results in results_batch
    ]
    
    return formatted_results


# 健康检查端点
@app.get("/health")
async def health_check():
    """健康检查端点"""
    return {
        "status": "healthy",
        "model_type": search_engine.model_type if search_engine else None,
        "num_images": search_engine.image_nums if search_engine else 0,
        "num_files": len(search_engine.file_to_nodes) if search_engine else 0
    }


# 获取文件信息端点
@app.get("/file_info/{file_hash}")
async def get_file_info(file_hash: str):
    """
    获取特定文件的图片数量信息
    
    Args:
        file_hash: PDF文件哈希（不含.pdf后缀）
        
    Returns:
        文件信息，包含图片数量
    """
    if file_hash not in search_engine.file_to_nodes:
        raise HTTPException(status_code=404, detail=f"File hash '{file_hash}' not found")
    
    node_indices = search_engine.file_to_nodes[file_hash]
    image_files = [search_engine.nodes[idx].metadata['file_name'] for idx in node_indices]
    
    return {
        "file_hash": file_hash,
        "num_images": len(node_indices),
        "image_files": image_files[:10]  # Return first 10 as sample
    }


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8005)
