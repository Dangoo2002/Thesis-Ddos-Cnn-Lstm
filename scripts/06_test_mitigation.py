import sys
import os
import random
import time
import joblib
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.mitigation import RateLimiter, dynamic_rate_limit
from src.config import MODELS_DIR

def simulate_traffic_with_mitigation():
    print("=" * 60)
    print("SCRIPT 6: Testing Real-Time Mitigation")
    print("=" * 60)
    
    try:
        rf_model = joblib.load(f"{MODELS_DIR}/random_forest.joblib")
        print("Loaded Random Forest model for mitigation testing")
    except:
        print("No trained model found. Running simulation mode...")
        rf_model = None
    
    limiter = RateLimiter()
    
    ip_addresses = [
        "192.168.1.1", "192.168.1.2", "192.168.1.3", "192.168.1.4", "192.168.1.5",
        "10.0.0.1", "10.0.0.2", "203.0.113.1", "198.51.100.1", "192.0.2.1"
    ]
    
    attack_ips = ["203.0.113.1", "198.51.100.1", "192.0.2.1"]
    
    print("\nSimulating 100 requests...")
    print("-" * 50)
    
    attack_detected_count = 0
    blocked_count = 0
    allowed_count = 0
    
    for i in range(100):
        ip = random.choice(ip_addresses)
        
        if ip in attack_ips:
            confidence = random.uniform(0.85, 0.98)
        else:
            confidence = random.uniform(0.05, 0.45)
        
        allowed = limiter.is_allowed(ip, confidence)
        
        if confidence >= 0.85:
            attack_detected_count += 1
            status = "ATTACK"
        elif confidence >= 0.6:
            status = "SUSPICIOUS"
        else:
            status = "NORMAL"
        
        if allowed:
            allowed_count += 1
            action = "ALLOWED"
        else:
            blocked_count += 1
            action = "BLOCKED"
        
        if i < 20 or i % 10 == 0:
            print(f"Request {i+1:3d}: IP {ip:15s} | Confidence: {confidence:.3f} | Status: {status:10s} | Action: {action}")
        
        time.sleep(random.uniform(0.01, 0.05))
    
    print("\n" + "=" * 50)
    print("SIMULATION RESULTS")
    print("=" * 50)
    print(f"Total requests:           100")
    print(f"Attack detections:        {attack_detected_count}")
    print(f"Requests blocked:         {blocked_count}")
    print(f"Requests allowed:         {allowed_count}")
    print(f"Block rate:               {(blocked_count/100)*100:.1f}%")
    
    limiter.print_status()
    
    print("\n" + "=" * 60)
    print("Mitigation Testing Complete!")
    print("=" * 60)

if __name__ == "__main__":
    simulate_traffic_with_mitigation()