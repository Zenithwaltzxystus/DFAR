"""
Simplified Jina V4 Ingestion Script
Uses direct model loading without LlamaIndex wrapper to avoid transformers version issues
"""

import os
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
from typing import List, Union
import torch
import numpy as np
from PIL import Image
from transformers import AutoModel, AutoTokenizer


class JinaV4Embedder:
    """Simple Jina V4 embedder without LlamaIndex dependencies."""
    
    def __init__(
        self,
        model_path: str = "DFAR/models/jina-embeddings-v4",
        task: str = "retrieval",
        device: str = "cuda",
    ):
        self.model_path = model_path
        self.task = task
        self.device = device
        
        print(f"[JinaV4Embedder] Loading model from {model_path}...")
        print(f"[JinaV4Embedder] Device: {device}")
        
        # CRITICAL FIX: Clear Hugging Face cache for Jina model to avoid transformers version issues
        import shutil
        cache_dir = os.path.expanduser("~/.cache/huggingface/modules/transformers_modules/jina-embeddings-v4")
        if os.path.exists(cache_dir):
            print(f"[JinaV4Embedder] Clearing cached Jina modules...")
            try:
                shutil.rmtree(cache_dir)
            except Exception as e:
                print(f"[JinaV4Embedder] Failed to clear cache: {e}")
        
        # Load the model (tokenizer_config.json has been fixed with fix_mistral_regex=True)
        print(f"[JinaV4Embedder] Loading model...")
        self.model = AutoModel.from_pretrained(
            model_path,
            trust_remote_code=True,
            device_map=device
        )
        print(f"[JinaV4Embedder] Model loaded successfully!")
    
    def encode_image(self, images: Union[str, List[str]]) -> Union[List[float], List[List[float]]]:
        """Encode images to embeddings."""
        # Normalize input
        if isinstance(images, str):
            images = [images]
            single = True
        else:
            single = False
        
        # Load images
        pil_images = []
        for img_path in images:
            if isinstance(img_path, str):
                img = Image.open(img_path).convert('RGB')
            else:
                img = img_path
            pil_images.append(img)
        
        # Encode
        with torch.no_grad():
            embeddings = self.model.encode_image(
                images=pil_images,
                task=self.task,
            )
            embeddings = torch.stack(embeddings).to('cpu').numpy().astype('float32')
        
        # Return
        if single:
            return embeddings[0].tolist()
        return embeddings.tolist()
    
    def encode_text(self, texts: Union[str, List[str]], prompt_name: str = "passage") -> Union[List[float], List[List[float]]]:
        """Encode texts to embeddings."""
        # Normalize input
        if isinstance(texts, str):
            texts = [texts]
            single = True
        else:
            single = False
        
        # Encode
        with torch.no_grad():
            embeddings = self.model.encode_text(
                texts=texts,
                task=self.task,
                prompt_name=prompt_name,
            )
            embeddings = torch.stack(embeddings).to('cpu').numpy().astype('float32')
        
        # Return
        if single:
            return embeddings[0].tolist()
        return embeddings.tolist()


class SimpleJinaIngestion:
    """Simple ingestion pipeline for Jina V4 embeddings."""
    
    def __init__(
        self,
        dataset_dir: str,
        input_prefix: str = 'img',
        output_prefix: str = 'jina_ingestion',
        model_path: str = "DFAR/models/jina-embeddings-v4",
        device: str = "cuda",
        workers: int = 5,
    ):
        self.dataset_dir = dataset_dir
        self.input_dir = os.path.join(dataset_dir, input_prefix)
        self.output_dir = os.path.join(dataset_dir, output_prefix)
        self.workers = workers
        self.model_path = model_path
        self.device = device
        
        print(f"\n{'='*60}")
        print(f"[SimpleJinaIngestion] Configuration:")
        print(f"  Input directory:  {self.input_dir}")
        print(f"  Output directory: {self.output_dir}")
        print(f"  Model path:       {self.model_path}")
        print(f"  Device:           {self.device}")
        print(f"  Workers:          {self.workers}")
        print(f"{'='*60}\n")
        
        # Initialize embedder
        self.embedder = JinaV4Embedder(
            model_path=model_path,
            device=device
        )
    
    def process_single_image(self, input_file: str, output_file: str) -> bool:
        """Process a single image and save embedding to .node file."""
        try:
            # Get image info
            file_name = os.path.basename(input_file)
            
            # Compute embedding
            embedding = self.embedder.encode_image(input_file)
            
            # Create node structure (compatible with LlamaIndex format)
            node = {
                "class_name": "ImageNode",
                "id_": f"image_{file_name}",
                "embedding": embedding,
                "metadata": {
                    "file_path": input_file,
                    "file_name": file_name
                },
                "text": "",
                "relationships": {}
            }
            
            # Save to .node file
            with open(output_file, 'w') as f:
                json.dump([node], f, indent=2, ensure_ascii=False)
            
            return True
            
        except Exception as e:
            print(f"[ERROR] Failed to process {input_file}: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    def run(self):
        """Run ingestion on all images."""
        # Create output directory
        os.makedirs(self.output_dir, exist_ok=True)
        
        # Find files to process
        file_to_process = []
        supported_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.gif']
        
        print(f"[SimpleJinaIngestion] Scanning input directory...")
        for file in os.listdir(self.input_dir):
            file_prefix, ext = os.path.splitext(file)
            
            # Only process image files
            if ext.lower() not in supported_extensions:
                continue
            
            input_file = os.path.join(self.input_dir, file)
            output_file = os.path.join(self.output_dir, file_prefix) + '.node'
            
            # Skip if already processed
            if not os.path.exists(output_file):
                file_to_process.append((input_file, output_file))
        
        print(f"[SimpleJinaIngestion] Found {len(file_to_process)} files to process")
        
        if len(file_to_process) == 0:
            print("[SimpleJinaIngestion] No files to process. All files already have embeddings.")
            return
        
        # Process files
        success_count = 0
        failed_count = 0
        
        if self.workers == 1:
            # Single-threaded processing
            print(f"\n[SimpleJinaIngestion] Processing files (single-threaded)...")
            for input_file, output_file in tqdm(file_to_process, desc='Processing'):
                if self.process_single_image(input_file, output_file):
                    success_count += 1
                else:
                    failed_count += 1
        else:
            # Multi-threaded processing
            print(f"\n[SimpleJinaIngestion] Processing files ({self.workers} workers)...")
            with ThreadPoolExecutor(max_workers=self.workers) as executor:
                future_to_file = {
                    executor.submit(self.process_single_image, input_file, output_file): (input_file, output_file)
                    for input_file, output_file in file_to_process
                }
                
                for future in tqdm(as_completed(future_to_file), total=len(file_to_process), desc='Processing'):
                    input_file, output_file = future_to_file[future]
                    try:
                        if future.result():
                            success_count += 1
                        else:
                            failed_count += 1
                    except Exception as e:
                        print(f"[ERROR] {os.path.basename(input_file)}: {e}")
                        failed_count += 1
        
        # Summary
        print(f"\n{'='*60}")
        print(f"[SimpleJinaIngestion] Processing Complete!")
        print(f"  Total files:    {len(file_to_process)}")
        print(f"  Success:        {success_count}")
        print(f"  Failed:         {failed_count}")
        print(f"  Output dir:     {self.output_dir}")
        print(f"{'='*60}\n")


def main():
    """Main function."""
    # Configuration
    dataset_dir = './search_engine/corpus_mmlongdoc'
    model_path = "DFAR/models/jina-embeddings-v4"
    device = "cuda"  # or "cuda:0", "cuda:1", "cpu"
    workers = 5
    
    # Create ingestion instance
    ingestion = SimpleJinaIngestion(
        dataset_dir=dataset_dir,
        input_prefix='img',
        output_prefix='jina_ingestion',
        model_path=model_path,
        device=device,
        workers=workers
    )
    
    # Run ingestion
    ingestion.run()


if __name__ == '__main__':
    main()
