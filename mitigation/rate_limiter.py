"""
Dynamic rate limiting module for real-time DDoS mitigation.
"""

import time
import threading
from collections import defaultdict
from datetime import datetime

class RateLimiter:
    """
    Dynamic rate limiter that adjusts limits based on detection confidence scores.
    
    Attributes:
        default_limit: Maximum requests per second for normal traffic
        attack_limit: Maximum requests per second when attack is suspected
        mitigation_duration: How long to block an IP after attack detection
        confidence_threshold: Minimum confidence to trigger full mitigation
    """
    
    def __init__(self, default_limit=100, attack_limit=10, 
                 mitigation_duration=300, confidence_threshold=0.85):
        self.default_limit = default_limit
        self.attack_limit = attack_limit
        self.mitigation_duration = mitigation_duration
        self.confidence_threshold = confidence_threshold
        
        self.request_counts = defaultdict(list)
        self.mitigated_ips = {}
        self.suspicious_ips = defaultdict(int)
        self.lock = threading.Lock()
        
        self.total_requests = 0
        self.blocked_requests = 0
        self.allowed_requests = 0
    
    def is_allowed(self, ip_address, confidence_score):
        """
        Determine if a request from an IP should be allowed.
        
        Args:
            ip_address: Source IP address as string
            confidence_score: Model confidence (0-1) that this is an attack
        
        Returns:
            True if request should be allowed, False if blocked
        """
        with self.lock:
            current_time = time.time()
            self.total_requests += 1
            
            # Check if IP is already under active mitigation
            if ip_address in self.mitigated_ips:
                mitigation_end = self.mitigated_ips[ip_address]
                if current_time < mitigation_end:
                    self.blocked_requests += 1
                    return False
                else:
                    # Mitigation period expired
                    del self.mitigated_ips[ip_address]
            
            # High confidence attack detection - trigger immediate mitigation
            if confidence_score >= self.confidence_threshold:
                self.mitigated_ips[ip_address] = current_time + self.mitigation_duration
                self.suspicious_ips[ip_address] += 1
                self.blocked_requests += 1
                return False
            
            # Determine rate limit based on confidence score
            if confidence_score >= 0.6:
                current_limit = self.attack_limit
            else:
                current_limit = self.default_limit
            
            # Clean old request records (older than 1 second)
            request_times = self.request_counts[ip_address]
            request_times = [t for t in request_times if current_time - t < 1.0]
            self.request_counts[ip_address] = request_times
            
            # Check if rate limit exceeded
            if len(request_times) >= current_limit:
                self.suspicious_ips[ip_address] += 1
                
                # If repeatedly exceeding limit, apply mitigation
                if self.suspicious_ips[ip_address] >= 5:
                    self.mitigated_ips[ip_address] = current_time + self.mitigation_duration
                
                self.blocked_requests += 1
                return False
            
            # Request allowed
            self.request_counts[ip_address].append(current_time)
            self.allowed_requests += 1
            return True
    
    def get_stats(self):
        """Return current rate limiter statistics."""
        with self.lock:
            return {
                'total_requests': self.total_requests,
                'blocked_requests': self.blocked_requests,
                'allowed_requests': self.allowed_requests,
                'active_mitigations': len(self.mitigated_ips),
                'suspicious_ips': len(self.suspicious_ips),
                'block_rate': (self.blocked_requests / self.total_requests * 100) if self.total_requests > 0 else 0
            }
    
    def print_status(self):
        """Print current rate limiter status to console."""
        stats = self.get_stats()
        print("\n" + "=" * 50)
        print("RATE LIMITER STATUS")
        print("=" * 50)
        print(f"Total requests processed:    {stats['total_requests']}")
        print(f"Requests allowed:            {stats['allowed_requests']}")
        print(f"Requests blocked:            {stats['blocked_requests']}")
        print(f"Block rate:                  {stats['block_rate']:.1f}%")
        print(f"Active IP mitigations:       {stats['active_mitigations']}")
        print(f"Suspicious IPs tracked:      {stats['suspicious_ips']}")
        print("=" * 50)
    
    def clear_expired(self):
        """Remove expired mitigation entries."""
        with self.lock:
            current_time = time.time()
            expired = [ip for ip, expiry in self.mitigated_ips.items() if current_time >= expiry]
            for ip in expired:
                del self.mitigated_ips[ip]
            
            # Also clean old suspicious entries
            old_ips = [ip for ip, count in self.suspicious_ips.items() if count > 0 and ip not in self.request_counts]
            for ip in old_ips:
                del self.suspicious_ips[ip]
    
    def reset(self):
        """Reset all rate limiter state (for testing)."""
        with self.lock:
            self.request_counts.clear()
            self.mitigated_ips.clear()
            self.suspicious_ips.clear()
            self.total_requests = 0
            self.blocked_requests = 0
            self.allowed_requests = 0


class TokenBucket:
    """
    Token bucket algorithm for smooth rate limiting.
    
    Alternative rate limiter that allows bursts up to capacity
    while maintaining average rate.
    """
    
    def __init__(self, rate=100, capacity=200):
        self.rate = rate
        self.capacity = capacity
        self.tokens = capacity
        self.last_refill = time.time()
        self.lock = threading.Lock()
    
    def _refill(self):
        """Add tokens based on elapsed time."""
        now = time.time()
        elapsed = now - self.last_refill
        new_tokens = elapsed * self.rate
        
        if new_tokens > 0:
            self.tokens = min(self.capacity, self.tokens + new_tokens)
            self.last_refill = now
    
    def consume(self, tokens=1):
        """
        Consume tokens from the bucket.
        
        Args:
            tokens: Number of tokens to consume (default 1)
        
        Returns:
            True if tokens were available, False otherwise
        """
        with self.lock:
            self._refill()
            
            if self.tokens >= tokens:
                self.tokens -= tokens
                return True
            return False
    
    def get_token_count(self):
        """Return current number of tokens available."""
        with self.lock:
            self._refill()
            return self.tokens