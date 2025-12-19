"""
API Validation Script

Responsibility:
- Test the FastAPI recommendation endpoint
- Send sample POST request
- Validate response format
- Print results for manual inspection

Prerequisites:
- API must be running (python src/main.py)
- Port 8000 must be available

Run this to verify Phase 4 is complete.
"""

import requests
import json
import sys


def print_header(text: str):
    """Print formatted section header."""
    print("\n" + "=" * 70)
    print(f"  {text}")
    print("=" * 70)


def test_health_endpoint():
    """Test 1: Check if API is running."""
    print_header("TEST 1: Health Check")
    
    url = "http://localhost:8000/health"
    
    try:
        response = requests.get(url, timeout=5)
        
        print(f"URL: {url}")
        print(f"Status Code: {response.status_code}")
        
        if response.status_code == 200:
            data = response.json()
            print(f"\n✅ API is healthy")
            print(f"   Status: {data.get('status')}")
            print(f"   Index Loaded: {data.get('index_loaded')}")
            print(f"   Total Assessments: {data.get('total_assessments')}")
            return True
        else:
            print(f"\n❌ Health check failed")
            print(f"Response: {response.text}")
            return False
    
    except requests.exceptions.ConnectionError:
        print(f"\n❌ FAILED: Cannot connect to API")
        print(f"   Make sure API is running: python src/main.py")
        return False
    except Exception as e:
        print(f"\n❌ FAILED: {e}")
        return False


def test_recommend_endpoint():
    """Test 2: Send recommendation request."""
    print_header("TEST 2: Recommendation Endpoint")
    
    url = "http://localhost:8000/recommend"
    
    # Sample payload: entry-level software engineer looking for cognitive assessment
    payload = {
        "job_role": "software engineer",
        "job_level": "entry",
        "skills": ["numerical reasoning"],
        "assessment_type": "cognitive",
        "top_k": 3
    }
    
    print(f"URL: {url}")
    print(f"\nRequest Payload:")
    print(json.dumps(payload, indent=2))
    
    try:
        response = requests.post(url, json=payload, timeout=30)
        
        print(f"\nStatus Code: {response.status_code}")
        
        if response.status_code == 200:
            data = response.json()
            
            print(f"\n✅ Recommendation request successful")
            print(f"\nResponse:")
            print(f"   Query: {data.get('query')}")
            print(f"   Total Results: {data.get('total_results')}")
            
            # Display recommendations
            recommendations = data.get('recommendations', [])
            
            if recommendations:
                print(f"\n   Recommendations:")
                for idx, rec in enumerate(recommendations, 1):
                    print(f"\n   {idx}. {rec.get('assessment_name', 'N/A').upper()}")
                    print(f"      ID: {rec.get('assessment_id')}")
                    print(f"      Type: {rec.get('assessment_type')}")
                    print(f"      Similarity Score: {rec.get('similarity_score'):.4f}")
                    print(f"      Skills: {', '.join(rec.get('skills', [])[:3])}")
                    print(f"      Job Levels: {', '.join(rec.get('job_level', []))}")
                    print(f"      Duration: {rec.get('duration_minutes')} minutes")
            else:
                print(f"\n   ⚠️  No recommendations returned")
            
            return True
        
        elif response.status_code == 400:
            print(f"\n❌ Bad Request (400)")
            print(f"Response: {response.json()}")
            return False
        
        else:
            print(f"\n❌ Request failed")
            print(f"Response: {response.text}")
            return False
    
    except requests.exceptions.Timeout:
        print(f"\n❌ FAILED: Request timeout (>30s)")
        print(f"   API may be processing slowly or stuck")
        return False
    except Exception as e:
        print(f"\n❌ FAILED: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_invalid_request():
    """Test 3: Test error handling with invalid request."""
    print_header("TEST 3: Error Handling (Empty Request)")
    
    url = "http://localhost:8000/recommend"
    
    # Empty payload (should return 400)
    payload = {
        "top_k": 3
    }
    
    print(f"URL: {url}")
    print(f"\nRequest Payload (empty criteria):")
    print(json.dumps(payload, indent=2))
    
    try:
        response = requests.post(url, json=payload, timeout=5)
        
        print(f"\nStatus Code: {response.status_code}")
        
        if response.status_code == 400:
            data = response.json()
            print(f"\n✅ Error handling works correctly")
            print(f"   Error: {data.get('detail')}")
            return True
        else:
            print(f"\n⚠️  Expected 400 Bad Request, got {response.status_code}")
            return False
    
    except Exception as e:
        print(f"\n❌ FAILED: {e}")
        return False


def test_docs_endpoint():
    """Test 4: Check if API documentation is accessible."""
    print_header("TEST 4: API Documentation")
    
    urls = {
        "Swagger UI": "http://localhost:8000/docs",
        "ReDoc": "http://localhost:8000/redoc",
        "OpenAPI": "http://localhost:8000/openapi.json"
    }
    
    all_success = True
    
    for name, url in urls.items():
        try:
            response = requests.get(url, timeout=5)
            if response.status_code == 200:
                print(f"✅ {name}: {url}")
            else:
                print(f"❌ {name}: {url} (status: {response.status_code})")
                all_success = False
        except Exception as e:
            print(f"❌ {name}: {url} (error: {e})")
            all_success = False
    
    return all_success


def print_summary(results: list):
    """Print test summary."""
    print_header("API VALIDATION SUMMARY")
    
    total = len(results)
    passed = sum(results)
    
    print(f"\nTests Passed: {passed}/{total}")
    
    if all(results):
        print("\n✅ ALL TESTS PASSED")
        print("\n" + "=" * 70)
        print("Phase 4 Complete: FastAPI Service Working")
        print("Ready to proceed to Phase 5: Evaluation & README")
        print("=" * 70 + "\n")
    else:
        print("\n❌ SOME TESTS FAILED")
        print("Review errors above and fix issues before proceeding")


def main():
    """Run all API validation tests."""
    print("\n" + "#" * 70)
    print("#  API VALIDATION SUITE")
    print("#  Phase 4: FastAPI Service")
    print("#" * 70)
    print("\nNOTE: Make sure API is running (python src/main.py)")
    
    # Run tests
    results = []
    
    results.append(test_health_endpoint())
    
    if results[0]:  # Only continue if health check passed
        results.append(test_recommend_endpoint())
        results.append(test_invalid_request())
        results.append(test_docs_endpoint())
    else:
        print("\n⚠️  Skipping remaining tests (API not responding)")
        sys.exit(1)
    
    print_summary(results)


if __name__ == "__main__":
    main()
