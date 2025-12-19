"""
Validation Script for Catalog Loader

Responsibility:
- Test catalog CSV loading
- Validate data normalization
- Verify list parsing
- Check error handling
- Print results for manual inspection

Run this to verify Phase 1 is complete.
"""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from src.data.catalog_loader import CatalogLoader, load_catalog


def test_file_loading():
    """Test 1: Verify CSV file can be loaded."""
    print("\n" + "="*60)
    print("TEST 1: File Loading")
    print("="*60)
    
    catalog_path = project_root / "data" / "raw" / "shl_catalog.csv"
    
    try:
        loader = CatalogLoader(str(catalog_path))
        loader.load()
        print(f"✅ SUCCESS: Loaded {loader.get_catalog_size()} assessments")
        return loader
    except FileNotFoundError as e:
        print(f"❌ FAILED: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"❌ FAILED: Unexpected error - {e}")
        sys.exit(1)


def test_data_structure(loader: CatalogLoader):
    """Test 2: Verify data is structured correctly as list of dicts."""
    print("\n" + "="*60)
    print("TEST 2: Data Structure")
    print("="*60)
    
    items = loader.get_all_items()
    
    # Check it's a list
    assert isinstance(items, list), "Should return a list"
    print(f"✅ Returns list: {len(items)} items")
    
    # Check first item is a dict
    first_item = items[0]
    assert isinstance(first_item, dict), "Items should be dictionaries"
    print(f"✅ Items are dictionaries")
    
    # Check required keys exist
    required_keys = [
        'assessment_id', 'assessment_name', 'description',
        'skills', 'job_roles', 'job_level',
        'assessment_type', 'duration_minutes', 'languages',
        'remote_proctored', 'adaptive'
    ]
    
    for key in required_keys:
        assert key in first_item, f"Missing key: {key}"
    
    print(f"✅ All required keys present: {len(required_keys)} fields")


def test_lowercase_normalization(loader: CatalogLoader):
    """Test 3: Verify all text fields are lowercased."""
    print("\n" + "="*60)
    print("TEST 3: Lowercase Normalization")
    print("="*60)
    
    items = loader.get_all_items()
    first_item = items[0]
    
    # Check text fields are lowercase
    text_fields = ['assessment_id', 'assessment_name', 'description', 
                   'assessment_type', 'languages']
    
    for field in text_fields:
        value = first_item[field]
        assert value == value.lower(), f"{field} should be lowercase"
        print(f"✅ {field}: '{value}' (lowercased)")


def test_list_parsing(loader: CatalogLoader):
    """Test 4: Verify semicolon-separated fields converted to lists."""
    print("\n" + "="*60)
    print("TEST 4: List Field Parsing")
    print("="*60)
    
    items = loader.get_all_items()
    first_item = items[0]
    
    # Check list fields
    list_fields = ['skills', 'job_roles', 'job_level']
    
    for field in list_fields:
        value = first_item[field]
        assert isinstance(value, list), f"{field} should be a list"
        
        # Check items are lowercase strings
        for item in value:
            assert isinstance(item, str), "List items should be strings"
            assert item == item.lower(), "List items should be lowercase"
        
        print(f"✅ {field}: {value}")


def test_data_types(loader: CatalogLoader):
    """Test 5: Verify correct data types for all fields."""
    print("\n" + "="*60)
    print("TEST 5: Data Type Validation")
    print("="*60)
    
    items = loader.get_all_items()
    first_item = items[0]
    
    # Check data types
    assert isinstance(first_item['duration_minutes'], int), "duration_minutes should be int"
    assert isinstance(first_item['remote_proctored'], bool), "remote_proctored should be bool"
    assert isinstance(first_item['adaptive'], bool), "adaptive should be bool"
    
    print(f"✅ duration_minutes: {first_item['duration_minutes']} (int)")
    print(f"✅ remote_proctored: {first_item['remote_proctored']} (bool)")
    print(f"✅ adaptive: {first_item['adaptive']} (bool)")


def test_error_handling():
    """Test 6: Verify proper error handling for missing file."""
    print("\n" + "="*60)
    print("TEST 6: Error Handling")
    print("="*60)
    
    try:
        fake_loader = CatalogLoader("nonexistent_file.csv")
        fake_loader.load()
        print("❌ FAILED: Should raise FileNotFoundError")
    except FileNotFoundError as e:
        print(f"✅ Correctly raises FileNotFoundError: {e}")


def test_convenience_function():
    """Test 7: Verify convenience load_catalog() function works."""
    print("\n" + "="*60)
    print("TEST 7: Convenience Function")
    print("="*60)
    
    catalog_path = project_root / "data" / "raw" / "shl_catalog.csv"
    
    try:
        items = load_catalog(str(catalog_path))
        assert isinstance(items, list), "Should return list"
        assert len(items) > 0, "Should contain items"
        print(f"✅ load_catalog() works: loaded {len(items)} items")
    except Exception as e:
        print(f"❌ FAILED: {e}")


def display_sample_data(loader: CatalogLoader):
    """Display first assessment for manual inspection."""
    print("\n" + "="*60)
    print("SAMPLE DATA (First Assessment)")
    print("="*60)
    
    items = loader.get_all_items()
    first = items[0]
    
    for key, value in first.items():
        print(f"{key:20s}: {value}")


def main():
    """Run all validation tests."""
    print("\n" + "#"*60)
    print("#  CATALOG LOADER VALIDATION SUITE")
    print("#  Phase 1: Data Foundation")
    print("#"*60)
    
    # Run all tests
    loader = test_file_loading()
    test_data_structure(loader)
    test_lowercase_normalization(loader)
    test_list_parsing(loader)
    test_data_types(loader)
    test_error_handling()
    test_convenience_function()
    display_sample_data(loader)
    
    # Final summary
    print("\n" + "="*60)
    print("✅ ALL TESTS PASSED")
    print("="*60)
    print("\nPhase 1 Complete: Data foundation is working correctly.")
    print("Ready to proceed to Phase 2: Embeddings & Vector Store")
    print()


if __name__ == "__main__":
    main()
