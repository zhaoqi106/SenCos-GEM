import os
import torch
import json
import numpy as np
from collections import defaultdict

from torch.utils.data import Dataset, Subset
from pahelix.datasets.inmemory_dataset import InMemoryDataset

class ChunkedZincDataset(Dataset):
    def __init__(self, data_path, chunk_cache_size=1):
        super().__init__()
        self.data_path = data_path
        self.chunk_cache_size = chunk_cache_size # Number of chunks to cache
        self._loaded_chunks = {} # Cache for loaded InMemoryDataset chunks
        self._cache_keys = [] # To manage LRU cache

        # Check for metadata.json in two possible locations for compatibility
        metadata_file_path_direct = os.path.join(self.data_path, "metadata.json")
        metadata_file_path_processed = os.path.join(self.data_path, "processed", "metadata.json")
        
        if os.path.exists(metadata_file_path_direct):
            metadata_file_path = metadata_file_path_direct
        elif os.path.exists(metadata_file_path_processed):
            metadata_file_path = metadata_file_path_processed
        else:
            raise FileNotFoundError(
                f"Metadata file not found in either '{metadata_file_path_direct}' "
                f"or '{metadata_file_path_processed}'. Please run the preprocessing script first."
            )
        
        with open(metadata_file_path, 'r') as f:
            metadata = json.load(f)
        
        self.chunk_file_paths = metadata["chunk_file_paths"]
        self.total_items = metadata["total_items"]
        self.chunk_lengths = metadata["chunk_lengths"] 

        self._chunk_boundaries = [0]
        current_size = 0
        for length in self.chunk_lengths: 
            current_size += length
            self._chunk_boundaries.append(current_size)

    def __len__(self):
        return self.total_items

    def _load_chunk(self, chunk_idx):
        if chunk_idx in self._loaded_chunks:
            self._cache_keys.remove(chunk_idx)
            self._cache_keys.append(chunk_idx)
            return self._loaded_chunks[chunk_idx]

        if len(self._cache_keys) >= self.chunk_cache_size:
            oldest_chunk_idx = self._cache_keys.pop(0)
            del self._loaded_chunks[oldest_chunk_idx]

        chunk_path = self.chunk_file_paths[chunk_idx]
        chunk = torch.load(chunk_path)
        if isinstance(chunk, tuple):
            chunk = chunk[0]
        self._loaded_chunks[chunk_idx] = chunk
        self._cache_keys.append(chunk_idx)
        return chunk

    def __getitem__(self, idx):
        if isinstance(idx, (int, np.integer)):
            # Handle single index
            for chunk_idx in range(len(self.chunk_file_paths)):
                if self._chunk_boundaries[chunk_idx] <= idx < self._chunk_boundaries[chunk_idx + 1]:
                    break
            
            chunk = self._load_chunk(chunk_idx)
            local_idx = idx - self._chunk_boundaries[chunk_idx]
            return chunk[local_idx]
        elif isinstance(idx, (list, np.ndarray)):
            # Return a Subset for a list of indices to avoid loading all data at once
            return Subset(self, idx)
        else:
            raise TypeError(f"Index type not supported: {type(idx)}")
