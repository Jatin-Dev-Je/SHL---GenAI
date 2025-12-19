"""
SHL Catalog Data Loader

Responsibility:
- Load SHL assessment catalog from CSV
- Normalize and clean data fields
- Convert rows into structured dictionaries
- Provide catalog access interface

No embeddings, no API logic - pure data loading only.
"""

import pandas as pd
from pathlib import Path
from typing import List, Dict, Any


class CatalogLoader:
    """
    Loads and manages SHL assessment catalog data.
    
    Handles CSV parsing, data normalization, and structured access
    to assessment records.
    """
    
    def __init__(self, catalog_path: str):
        """
        Initialize the catalog loader.
        
        Args:
            catalog_path: Path to the SHL catalog CSV file
        """
        self.catalog_path = Path(catalog_path)
        self.catalog_data: pd.DataFrame = None
        self.catalog_items: List[Dict[str, Any]] = []
    
    def load(self) -> None:
        """
        Load the catalog CSV file into memory.
        
        Raises:
            FileNotFoundError: If catalog CSV doesn't exist
            pd.errors.EmptyDataError: If CSV is empty
        """
        if not self.catalog_path.exists():
            raise FileNotFoundError(f"Catalog file not found: {self.catalog_path}")
        
        # Read CSV with proper handling of quoted fields
        self.catalog_data = pd.read_csv(
            self.catalog_path,
            encoding='utf-8',
            skipinitialspace=True
        )
        
        # Convert to structured items
        self._normalize_data()
    
    def _normalize_data(self) -> None:
        """
        Convert DataFrame rows into clean dictionaries.
        
        Performs:
        - String field cleaning (strip whitespace, lowercase)
        - List field parsing (semicolon-separated to lists)
        - Boolean conversion
        - Integer conversion for numeric fields
        """
        self.catalog_items = []
        
        for _, row in self.catalog_data.iterrows():
            # Create clean item dictionary with lowercased text fields
            item = {
                'assessment_id': str(row['assessment_id']).strip().lower(),
                'assessment_name': str(row['assessment_name']).strip().lower(),
                'description': str(row['description']).strip().lower(),
                
                # Parse semicolon-separated lists (converted to lowercase)
                'skills': self._parse_list_field(row['skills']),
                'job_roles': self._parse_list_field(row['job_roles']),
                'job_level': self._parse_list_field(row['job_level']),
                
                # Metadata fields (lowercased)
                'assessment_type': str(row['assessment_type']).strip().lower(),
                'duration_minutes': int(row['duration_minutes']),
                'languages': str(row['languages']).strip().lower(),
                
                # Boolean flags
                'remote_proctored': self._parse_bool(row['remote_proctored']),
                'adaptive': self._parse_bool(row['adaptive']),
            }
            
            self.catalog_items.append(item)
    
    def _parse_list_field(self, field_value: str) -> List[str]:
        """
        Parse semicolon-separated string into list with lowercase normalization.
        
        Args:
            field_value: Semicolon-separated string (e.g., "skill1;skill2")
        
        Returns:
            List of cleaned, lowercased string values
        """
        if pd.isna(field_value) or not field_value:
            return []
        
        return [item.strip().lower() for item in str(field_value).split(';') if item.strip()]
    
    def _parse_bool(self, value: Any) -> bool:
        """
        Convert various boolean representations to Python bool.
        
        Args:
            value: Boolean-like value (true, True, 1, etc.)
        
        Returns:
            Parsed boolean value
        """
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            return value.lower() in ('true', '1', 'yes')
        return bool(value)
    
    def get_all_items(self) -> List[Dict[str, Any]]:
        """
        Get all catalog items as structured dictionaries.
        
        Returns:
            List of assessment dictionaries
        
        Raises:
            RuntimeError: If catalog hasn't been loaded yet
        """
        if not self.catalog_items:
            raise RuntimeError("Catalog not loaded. Call load() first.")
        
        return self.catalog_items
    
    def get_item_by_id(self, assessment_id: str) -> Dict[str, Any]:
        """
        Retrieve a single assessment by ID.
        
        Args:
            assessment_id: The assessment identifier (e.g., "SHL-001")
        
        Returns:
            Assessment dictionary
        
        Raises:
            KeyError: If assessment ID not found
        """
        for item in self.catalog_items:
            if item['assessment_id'] == assessment_id:
                return item
        
        raise KeyError(f"Assessment not found: {assessment_id}")
    
    def get_catalog_size(self) -> int:
        """
        Get the total number of assessments in catalog.
        
        Returns:
            Count of catalog items
        """
        return len(self.catalog_items)


# Convenience function for quick loading
def load_catalog(catalog_path: str) -> List[Dict[str, Any]]:
    """
    Load catalog and return items in one call.
    
    Args:
        catalog_path: Path to SHL catalog CSV
    
    Returns:
        List of assessment dictionaries
    """
    loader = CatalogLoader(catalog_path)
    loader.load()
    return loader.get_all_items()
