"""
Storage package for DrugAffinity.
Provides abstract interface and concrete storage adapters.
"""

from backend.storage.base import BaseStorageAdapter
from backend.storage.csv_adapter import CSVStorageAdapter

__all__ = ["BaseStorageAdapter", "CSVStorageAdapter"]
