"""Data loading modules for knowledge graph embedding."""
from .wn18rr import WN18RRDataset
from .loaders import create_dataloaders

__all__ = ['WN18RRDataset', 'create_dataloaders']