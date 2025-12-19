"""Quick API test with extended timeout"""
import requests
import json

url = "http://localhost:8000/recommend"

payload = {
    "job_role": "software engineer",
    "job_level": "entry",
    "skills": ["numerical reasoning"],
    "assessment_type": "cognitive",
    "top_k": 3
}

print("Sending request (may take 30-60 seconds on first call due to model loading)...")
print(f"Payload: {json.dumps(payload, indent=2)}\n")

try:
    response = requests.post(url, json=payload, timeout=120)
    
    print(f"Status Code: {response.status_code}")
    
    if response.status_code == 200:
        data = response.json()
        print(f"\n✅ SUCCESS\n")
        print(f"Query: {data['query']}")
        print(f"Total Results: {data['total_results']}\n")
        
        for idx, rec in enumerate(data['recommendations'], 1):
            print(f"{idx}. {rec['assessment_name'].upper()}")
            print(f"   Similarity Score: {rec['similarity_score']:.4f}")
            print(f"   Type: {rec['assessment_type']}")
            print(f"   Skills: {', '.join(rec['skills'][:3])}\n")
    else:
        print(f"Error: {response.text}")
        
except Exception as e:
    print(f"Error: {e}")
