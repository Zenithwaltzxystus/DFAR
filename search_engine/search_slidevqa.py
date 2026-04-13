# import os
# from concurrent.futures import ThreadPoolExecutor, as_completed
# from typing import Optional, List, Mapping, Any, Dict
# import json
# from tqdm import tqdm
# import torch
# import numpy as np

# from llama_index.core.schema import TextNode, NodeRelationship, RelatedNodeInfo, ImageNode

# # Import Jina embedder
# try:
#     from ingestion_jina import JinaV4Embedder
#     JINA_AVAILABLE = True
#     print("[INFO] Using ingestion_jina.JinaV4Embedder")
# except ImportError as e:
#     JINA_AVAILABLE = False
#     print(f"[WARNING] JinaV4Embedder not available: {e}")
#     print("[WARNING] Will use VL_Embedding for ColQwen2 only")


# def nodefile2node(input_file):
#     """Load nodes from a .node file."""
#     nodes = []
#     for doc in json.load(open(input_file, 'r')):
#         if doc['class_name'] == 'TextNode' and doc['text'] != '':
#             nodes.append(TextNode.from_dict(doc))
#         elif doc['class_name'] == 'ImageNode':
#             nodes.append(ImageNode.from_dict(doc))
#         else:
#             continue
#     return nodes


# class SearchEngineLimited:
#     """
#     Limited search engine that restricts search to images from specific PDF files.
    
#     This is designed for training scenarios where each question is associated with
#     a specific PDF file, and we only want to search within images from that file.
#     """
    
#     def __init__(
#         self, 
#         dataset_dir='search_engine/corpus', 
#         node_dir_prefix='colqwen_ingestion',  # Changed to ColQwen2
#         embed_model_name='DFAR/models/colqwen2-v1.0',  # Changed to ColQwen2 local model
#         model_type='colqwen',  # 'jina' or 'colqwen'
#         device='cuda'
#     ):
#         """
#         Initialize SearchEngineLimited with Jina or ColQwen2 embeddings.
        
#         Args:
#             dataset_dir: Directory containing corpus data
#             node_dir_prefix: Subdirectory with .node files ('jina_ingestion' or 'colqwen_ingestion')
#             embed_model_name: Path to embedding model
#             model_type: 'jina' for Jina V4, 'colqwen' for ColQwen2
#             device: Device to run model on ('cuda', 'cuda:0', 'cpu')
#         """
#         self.workers = 1
#         self.dataset_dir = dataset_dir
#         self.node_dir = os.path.join(self.dataset_dir, node_dir_prefix)
#         self.model_type = model_type
#         self.device = device
        
#         print(f"[SearchEngineLimited] Initializing with {model_type} model...")
#         print(f"[SearchEngineLimited] Node directory: {self.node_dir}")
#         print(f"[SearchEngineLimited] Model: {embed_model_name}")
#         print(f"[SearchEngineLimited] Device: {device}")
        
#         # Initialize embedding model based on type
#         if model_type == 'jina':
#             if not JINA_AVAILABLE:
#                 raise RuntimeError("Jina embedder not available. Please check ingestion_jina.py")
#             self.vector_embed_model = JinaV4Embedder(
#                 model_path=embed_model_name,
#                 device=device
#             )
#         else:  # colqwen
#             from vl_embedding import VL_Embedding
#             self.vector_embed_model = VL_Embedding(model=embed_model_name, mode='image')
        
#         self.query_engine = self.load_query_engine()

#     def load_nodes(self):
#         """Load all nodes from .node files."""
#         files = os.listdir(self.node_dir)
#         parsed_files = []
#         max_workers = 10
        
#         if max_workers == 1:
#             for file in tqdm(files, desc="Loading nodes"):
#                 input_file = os.path.join(self.node_dir, file)
#                 suffix = input_file.split('.')[-1]
#                 if suffix != 'node':
#                     continue
#                 nodes = nodefile2node(input_file)
#                 parsed_files.extend(nodes)
#         else:
#             def parse_file(file, node_dir):
#                 input_file = os.path.join(node_dir, file)
#                 suffix = input_file.split('.')[-1]
#                 if suffix != 'node':
#                     return []
#                 return nodefile2node(input_file)
            
#             with ThreadPoolExecutor(max_workers=max_workers) as executor:
#                 results = list(tqdm(
#                     executor.map(parse_file, files, [self.node_dir]*len(files)), 
#                     total=len(files),
#                     desc="Loading nodes"
#                 ))
#             # Merge results
#             for result in results:
#                 parsed_files.extend(result)
        
#         return parsed_files
        
#     def load_query_engine(self):
#         """Load nodes and embeddings, and build file-based index."""
#         print('[SearchEngineLimited] Loading nodes...')
#         self.nodes = self.load_nodes()
#         print(f'[SearchEngineLimited] Loaded {len(self.nodes)} nodes')
        
#         # Build file-based index: map file_hash -> list of node indices
#         self.file_to_nodes = {}
#         for idx, node in enumerate(self.nodes):
#             file_name = node.metadata.get('file_name', '')
#             if file_name:
#                 # Extract file hash (remove .jpg extension and page number)
#                 # Actual format: "03c7d62afbcc088cad1c810c09a71df29a29c968_4.jpg"
#                 # -> "03c7d62afbcc088cad1c810c09a71df29a29c968"
#                 # Remove .jpg extension first
#                 file_name_no_ext = file_name.replace('.jpg', '')
#                 # Split by underscore and take all parts except the last one (page number)
#                 parts = file_name_no_ext.split('_')
#                 if len(parts) > 1:
#                     # Rejoin all parts except the last one (which is the page number)
#                     file_hash = '_'.join(parts[:-1])
#                 else:
#                     # Fallback: use the whole filename without extension
#                     file_hash = file_name_no_ext
                
#                 if file_hash not in self.file_to_nodes:
#                     self.file_to_nodes[file_hash] = []
#                 self.file_to_nodes[file_hash].append(idx)
        
#         print(f'[SearchEngineLimited] Indexed {len(self.file_to_nodes)} unique PDF files')
        
#         # Load embeddings based on model type
#         if self.model_type == 'jina':
#             # Jina: Single-vector embeddings (1024-dim)
#             self.embedding_img = []
#             for node in tqdm(self.nodes, desc="Loading Jina Embeddings"):
#                 emb = torch.tensor(node.embedding, dtype=torch.float32)
#                 self.embedding_img.append(emb)
            
#             # Stack into matrix and move to device
#             self.embedding_img = torch.stack(self.embedding_img).to(self.device)
#             print(f'[SearchEngineLimited] Jina embeddings shape: {self.embedding_img.shape}')
            
#         else:  # colqwen
#             # ColQwen2: Multi-vector embeddings (num_patches x 128)
#             self.embedding_img = [
#                 torch.tensor(node.embedding).view(-1, 128).bfloat16() 
#                 for node in tqdm(self.nodes, desc="Creating ColQwen Embeddings")
#             ]
#             self.embedding_img = [
#                 tensor.to(self.vector_embed_model.embed_model.device) 
#                 for tensor in tqdm(self.embedding_img, desc="Moving to Device")
#             ]
        
#         self.image_nums = len(self.nodes)
#         print(f'[SearchEngineLimited] Ready to search {self.image_nums} images')

#     def batch_search_limited(self, queries: List[str], file_hashes: List[str], top_k: int = 10):
#         """
#         Search for images matching the queries, limited to specific PDF files.
        
#         Args:
#             queries: List of query strings
#             file_hashes: List of file hashes (PDF names without .pdf extension)
#                         Each query is paired with its corresponding file_hash
#             top_k: Number of top results to return per query
            
#         Returns:
#             List of lists of file names (top-k results for each query)
#         """
#         if len(queries) != len(file_hashes):
#             raise ValueError(f"Number of queries ({len(queries)}) must match number of file_hashes ({len(file_hashes)})")
        
#         if self.model_type == 'jina':
#             return self._batch_search_limited_jina(queries, file_hashes, top_k)
#         else:
#             return self._batch_search_limited_colqwen(queries, file_hashes, top_k)
    
#     def _batch_search_limited_jina(self, queries: List[str], file_hashes: List[str], top_k: int = 10):
#         """Search using Jina single-vector embeddings (cosine similarity), limited by file."""
#         # Encode all queries at once
#         query_embeddings = self.vector_embed_model.encode_text(queries, prompt_name="query")
#         query_embeddings = torch.tensor(query_embeddings, dtype=torch.float32).to(self.device)
#         query_embeddings = torch.nn.functional.normalize(query_embeddings, p=2, dim=1)
        
#         # Normalize image embeddings once
#         image_embeddings_normalized = torch.nn.functional.normalize(self.embedding_img, p=2, dim=1)
        
#         recall_results = []
        
#         # Process each query with its file constraint
#         for query_idx, (query, file_hash) in enumerate(zip(queries, file_hashes)):
#             # Get node indices for this file
#             node_indices = self.file_to_nodes.get(file_hash, [])
            
#             if not node_indices:
#                 print(f"[WARNING] No images found for file_hash: {file_hash}")
#                 recall_results.append([])
#                 continue
            
#             # Get embeddings for this file's images
#             file_embeddings = image_embeddings_normalized[node_indices]
            
#             # Compute cosine similarity for this query
#             query_emb = query_embeddings[query_idx:query_idx+1]  # Keep batch dimension
#             scores = torch.matmul(query_emb, file_embeddings.T).squeeze(0)
            
#             # Get top-k results
#             k = min(len(node_indices), top_k)
#             values, indices = torch.topk(scores, k=k)
            
#             # Map back to original node indices and extract file names
#             result_files = [
#                 self.nodes[node_indices[idx]].metadata['file_name'] 
#                 for idx in indices.cpu().tolist()
#             ]
#             recall_results.append(result_files)
        
#         return recall_results
    
#     def _batch_search_limited_colqwen(self, queries: List[str], file_hashes: List[str], top_k: int = 10):
#         """Search using ColQwen2 multi-vector embeddings (MaxSim), limited by file."""
#         # Encode all queries
#         batch_queries = self.vector_embed_model.processor.process_queries(queries).to(
#             self.vector_embed_model.embed_model.device
#         )
#         with torch.no_grad():
#             query_embeddings = self.vector_embed_model.embed_model(**batch_queries)
        
#         recall_results = []
        
#         # Process each query with its file constraint
#         for query_idx, file_hash in enumerate(file_hashes):
#             # Get node indices for this file
#             node_indices = self.file_to_nodes.get(file_hash, [])
            
#             if not node_indices:
#                 print(f"[WARNING] No images found for file_hash: {file_hash}")
#                 recall_results.append([])
#                 continue
            
#             # Get embeddings for this file's images
#             file_embeddings = [self.embedding_img[idx] for idx in node_indices]
            
#             # Compute scores for this query
#             query_emb = query_embeddings[query_idx:query_idx+1]
#             scores = self.vector_embed_model.processor.score_multi_vector(
#                 query_emb, 
#                 file_embeddings, 
#                 batch_size=256, 
#                 device=self.vector_embed_model.embed_model.device
#             ).squeeze(0)
            
#             # Get top-k results
#             k = min(len(node_indices), top_k)
#             values, indices = torch.topk(scores, k=k)
            
#             # Map back to original node indices and extract file names
#             result_files = [
#                 self.nodes[node_indices[idx]].metadata['file_name'] 
#                 for idx in indices.cpu().tolist()
#             ]
#             recall_results.append(result_files)
        
#         return recall_results


# if __name__ == '__main__':
#     # ============================================================
#     # Test with ColQwen2 (Current)
#     # ============================================================
#     print("\n" + "="*60)
#     print("Testing SearchEngineLimited with ColQwen2")
#     print("="*60)
    
#     search_engine = SearchEngineLimited(
#         dataset_dir='search_engine/corpus',
#         node_dir_prefix='colqwen_ingestion',
#         embed_model_name='DFAR/models/colqwen2-v1.0',
#         model_type='colqwen',
#         device='cuda'
#     )
    
#     # Test with example queries and file hashes
#     test_queries = ['document analysis', 'financial report']
#     test_file_hashes = [
#         '03c7d62afbcc088cad1c810c09a71df29a29c968',  # Example file hash
#         '03c7d62afbcc088cad1c810c09a71df29a29c968'   # Same file for second query
#     ]
    
#     results = search_engine.batch_search_limited(test_queries, test_file_hashes, top_k=10)
    
#     print(f"\nSearch results:")
#     for i, (query, file_hash, result) in enumerate(zip(test_queries, test_file_hashes, results)):
#         print(f"  Query {i+1}: '{query}' in file '{file_hash}'")
#         print(f"    Top 3 results: {result[:3]}")



import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Optional, List, Mapping, Any, Dict
import json
from tqdm import tqdm
import torch
import numpy as np

from llama_index.core.schema import TextNode, NodeRelationship, RelatedNodeInfo, ImageNode

# Import Jina embedder
try:
    from ingestion_jina import JinaV4Embedder
    JINA_AVAILABLE = True
    print("[INFO] Using ingestion_jina.JinaV4Embedder")
except ImportError as e:
    JINA_AVAILABLE = False
    print(f"[WARNING] JinaV4Embedder not available: {e}")
    print("[WARNING] Will use VL_Embedding for ColQwen2 only")


def nodefile2node(input_file):
    """Load nodes from a .node file."""
    nodes = []
    for doc in json.load(open(input_file, 'r')):
        if doc['class_name'] == 'TextNode' and doc['text'] != '':
            nodes.append(TextNode.from_dict(doc))
        elif doc['class_name'] == 'ImageNode':
            nodes.append(ImageNode.from_dict(doc))
        else:
            continue
    return nodes


class SearchEngineLimited:
    """
    Limited search engine that restricts search to images from specific PDF files.
    
    This is designed for training scenarios where each question is associated with
    a specific PDF file, and we only want to search within images from that file.
    """
    
    def __init__(
        self, 
        dataset_dir='search_engine/corpus_slidevqa', 
        node_dir_prefix='jina_ingestion',  # Changed to Jina V4
        embed_model_name='DFAR/models/jina-embeddings-v4',  # Changed to Jina V4 local model
        model_type='jina',  # 'jina' or 'colqwen'
        device='cuda'
    ):
        """
        Initialize SearchEngineLimited with Jina or ColQwen2 embeddings.
        
        Args:
            dataset_dir: Directory containing corpus data
            node_dir_prefix: Subdirectory with .node files ('jina_ingestion' or 'colqwen_ingestion')
            embed_model_name: Path to embedding model
            model_type: 'jina' for Jina V4, 'colqwen' for ColQwen2
            device: Device to run model on ('cuda', 'cuda:0', 'cpu')
        """
        self.workers = 1
        self.dataset_dir = dataset_dir
        self.node_dir = os.path.join(self.dataset_dir, node_dir_prefix)
        self.model_type = model_type
        self.device = device
        
        print(f"[SearchEngineLimited] Initializing with {model_type} model...")
        print(f"[SearchEngineLimited] Node directory: {self.node_dir}")
        print(f"[SearchEngineLimited] Model: {embed_model_name}")
        print(f"[SearchEngineLimited] Device: {device}")
        
        # Initialize embedding model based on type
        if model_type == 'jina':
            if not JINA_AVAILABLE:
                raise RuntimeError("Jina embedder not available. Please check ingestion_jina.py")
            self.vector_embed_model = JinaV4Embedder(
                model_path=embed_model_name,
                device=device
            )
        else:  # colqwen
            from vl_embedding import VL_Embedding
            self.vector_embed_model = VL_Embedding(model=embed_model_name, mode='image')
        
        self.query_engine = self.load_query_engine()

    def load_nodes(self):
        """Load all nodes from .node files."""
        files = os.listdir(self.node_dir)
        parsed_files = []
        max_workers = 10
        
        if max_workers == 1:
            for file in tqdm(files, desc="Loading nodes"):
                input_file = os.path.join(self.node_dir, file)
                suffix = input_file.split('.')[-1]
                if suffix != 'node':
                    continue
                nodes = nodefile2node(input_file)
                parsed_files.extend(nodes)
        else:
            def parse_file(file, node_dir):
                input_file = os.path.join(node_dir, file)
                suffix = input_file.split('.')[-1]
                if suffix != 'node':
                    return []
                return nodefile2node(input_file)
            
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                results = list(tqdm(
                    executor.map(parse_file, files, [self.node_dir]*len(files)), 
                    total=len(files),
                    desc="Loading nodes"
                ))
            # Merge results
            for result in results:
                parsed_files.extend(result)
        
        return parsed_files
        
    def load_query_engine(self):
        """Load nodes and embeddings, and build file-based index."""
        print('[SearchEngineLimited] Loading nodes...')
        self.nodes = self.load_nodes()
        print(f'[SearchEngineLimited] Loaded {len(self.nodes)} nodes')
        
        # Build file-based index: map file_hash -> list of node indices
        self.file_to_nodes = {}
        for idx, node in enumerate(self.nodes):
            file_name = node.metadata.get('file_name', '')
            if file_name:
                # Extract file hash (remove .jpg extension and page number)
                # Actual format: "03c7d62afbcc088cad1c810c09a71df29a29c968_4.jpg"
                # -> "03c7d62afbcc088cad1c810c09a71df29a29c968"
                # Remove .jpg extension first
                file_name_no_ext = file_name.replace('.jpg', '')
                # Split by underscore and take all parts except the last one (page number)
                parts = file_name_no_ext.split('_')
                if len(parts) > 1:
                    # Rejoin all parts except the last one (which is the page number)
                    file_hash = '_'.join(parts[:-1])
                else:
                    # Fallback: use the whole filename without extension
                    file_hash = file_name_no_ext
                
                if file_hash not in self.file_to_nodes:
                    self.file_to_nodes[file_hash] = []
                self.file_to_nodes[file_hash].append(idx)
        
        print(f'[SearchEngineLimited] Indexed {len(self.file_to_nodes)} unique PDF files')
        
        # Load embeddings based on model type
        if self.model_type == 'jina':
            # Jina: Single-vector embeddings (1024-dim)
            self.embedding_img = []
            for node in tqdm(self.nodes, desc="Loading Jina Embeddings"):
                emb = torch.tensor(node.embedding, dtype=torch.float32)
                self.embedding_img.append(emb)
            
            # Stack into matrix and move to device
            self.embedding_img = torch.stack(self.embedding_img).to(self.device)
            print(f'[SearchEngineLimited] Jina embeddings shape: {self.embedding_img.shape}')
            
        else:  # colqwen
            # ColQwen2: Multi-vector embeddings (num_patches x 128)
            self.embedding_img = [
                torch.tensor(node.embedding).view(-1, 128).bfloat16() 
                for node in tqdm(self.nodes, desc="Creating ColQwen Embeddings")
            ]
            self.embedding_img = [
                tensor.to(self.vector_embed_model.embed_model.device) 
                for tensor in tqdm(self.embedding_img, desc="Moving to Device")
            ]
        
        self.image_nums = len(self.nodes)
        print(f'[SearchEngineLimited] Ready to search {self.image_nums} images')

    def batch_search_limited(self, queries: List[str], file_hashes: List[str], top_k: int = 10):
        """
        Search for images matching the queries, limited to specific PDF files.
        
        Args:
            queries: List of query strings
            file_hashes: List of file hashes (PDF names without .pdf extension)
                        Each query is paired with its corresponding file_hash
            top_k: Number of top results to return per query
            
        Returns:
            List of lists of file names (top-k results for each query)
        """
        if len(queries) != len(file_hashes):
            raise ValueError(f"Number of queries ({len(queries)}) must match number of file_hashes ({len(file_hashes)})")
        
        if self.model_type == 'jina':
            return self._batch_search_limited_jina(queries, file_hashes, top_k)
        else:
            return self._batch_search_limited_colqwen(queries, file_hashes, top_k)
    
    def _batch_search_limited_jina(self, queries: List[str], file_hashes: List[str], top_k: int = 10):
        """Search using Jina single-vector embeddings (cosine similarity), limited by file."""
        # Encode all queries at once
        query_embeddings = self.vector_embed_model.encode_text(queries, prompt_name="query")
        query_embeddings = torch.tensor(query_embeddings, dtype=torch.float32).to(self.device)
        query_embeddings = torch.nn.functional.normalize(query_embeddings, p=2, dim=1)
        
        # Normalize image embeddings once
        image_embeddings_normalized = torch.nn.functional.normalize(self.embedding_img, p=2, dim=1)
        
        recall_results = []
        
        # Process each query with its file constraint
        for query_idx, (query, file_hash) in enumerate(zip(queries, file_hashes)):
            # Get node indices for this file
            node_indices = self.file_to_nodes.get(file_hash, [])
            
            if not node_indices:
                print(f"[WARNING] No images found for file_hash: {file_hash}")
                recall_results.append([])
                continue
            
            # Get embeddings for this file's images
            file_embeddings = image_embeddings_normalized[node_indices]
            
            # Compute cosine similarity for this query
            query_emb = query_embeddings[query_idx:query_idx+1]  # Keep batch dimension
            scores = torch.matmul(query_emb, file_embeddings.T).squeeze(0)
            
            # Get top-k results
            k = min(len(node_indices), top_k)
            values, indices = torch.topk(scores, k=k)
            
            # Map back to original node indices and extract file names
            result_files = [
                self.nodes[node_indices[idx]].metadata['file_name'] 
                for idx in indices.cpu().tolist()
            ]
            recall_results.append(result_files)
        
        return recall_results
    
    def _batch_search_limited_colqwen(self, queries: List[str], file_hashes: List[str], top_k: int = 10):
        """Search using ColQwen2 multi-vector embeddings (MaxSim), limited by file."""
        # Encode all queries
        batch_queries = self.vector_embed_model.processor.process_queries(queries).to(
            self.vector_embed_model.embed_model.device
        )
        with torch.no_grad():
            query_embeddings = self.vector_embed_model.embed_model(**batch_queries)
        
        recall_results = []
        
        # Process each query with its file constraint
        for query_idx, file_hash in enumerate(file_hashes):
            # Get node indices for this file
            node_indices = self.file_to_nodes.get(file_hash, [])
            
            if not node_indices:
                print(f"[WARNING] No images found for file_hash: {file_hash}")
                recall_results.append([])
                continue
            
            # Get embeddings for this file's images
            file_embeddings = [self.embedding_img[idx] for idx in node_indices]
            
            # Compute scores for this query
            query_emb = query_embeddings[query_idx:query_idx+1]
            scores = self.vector_embed_model.processor.score_multi_vector(
                query_emb, 
                file_embeddings, 
                batch_size=256, 
                device=self.vector_embed_model.embed_model.device
            ).squeeze(0)
            
            # Get top-k results
            k = min(len(node_indices), top_k)
            values, indices = torch.topk(scores, k=k)
            
            # Map back to original node indices and extract file names
            result_files = [
                self.nodes[node_indices[idx]].metadata['file_name'] 
                for idx in indices.cpu().tolist()
            ]
            recall_results.append(result_files)
        
        return recall_results


if __name__ == '__main__':
    # ============================================================
    # Test with Jina V4 (Current)
    # ============================================================
    print("\n" + "="*60)
    print("Testing SearchEngineLimited with Jina V4")
    print("="*60)
    
    search_engine = SearchEngineLimited(
        dataset_dir='search_engine/corpus_slidevqa',
        node_dir_prefix='jina_ingestion',
        embed_model_name='DFAR/models/jina-embeddings-v4',
        model_type='jina',
        device='cuda'
    )
    
    # Test with example queries and file hashes
    test_queries = ['document analysis', 'financial report']
    test_file_hashes = [
        '03c7d62afbcc088cad1c810c09a71df29a29c968',  # Example file hash
        '03c7d62afbcc088cad1c810c09a71df29a29c968'   # Same file for second query
    ]
    
    results = search_engine.batch_search_limited(test_queries, test_file_hashes, top_k=10)
    
    print(f"\nSearch results:")
    for i, (query, file_hash, result) in enumerate(zip(test_queries, test_file_hashes, results)):
        print(f"  Query {i+1}: '{query}' in file '{file_hash}'")
        print(f"    Top 3 results: {result[:3]}")
