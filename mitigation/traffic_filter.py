"""
Traffic filtering module for blocking malicious IPs.
"""

import time
import threading
import subprocess
import platform
from collections import defaultdict

class TrafficFilter:
    """
    Traffic filter that blocks IP addresses using system firewall rules.
    
    This class can either simulate blocking (for testing) or
    execute actual iptables commands on Linux systems.
    """
    
    def __init__(self, simulate=True):
        """
        Initialize the traffic filter.
        
        Args:
            simulate: If True, only log blocks. If False, execute iptables.
        """
        self.simulate = simulate
        self.blocked_ips = {}
        self.block_history = defaultdict(list)
        self.lock = threading.Lock()
        
        self.total_blocks = 0
        self.active_blocks = 0
    
    def block_ip(self, ip_address, duration_seconds=300, reason="DDoS attack detected"):
        """
        Block an IP address for a specified duration.
        
        Args:
            ip_address: Source IP address to block
            duration_seconds: How long to block (seconds)
            reason: Human-readable reason for logging
        
        Returns:
            True if block was successful, False otherwise
        """
        with self.lock:
            current_time = time.time()
            expiry = current_time + duration_seconds
            
            # Check if already blocked
            if ip_address in self.blocked_ips:
                old_expiry = self.blocked_ips[ip_address]
                if current_time < old_expiry:
                    # Extend the block
                    self.blocked_ips[ip_address] = max(expiry, old_expiry)
                    self.block_history[ip_address].append({
                        'time': current_time,
                        'action': 'extended',
                        'duration': duration_seconds,
                        'reason': reason
                    })
                    return True
            
            # Apply the block
            self.blocked_ips[ip_address] = expiry
            self.total_blocks += 1
            self.active_blocks += 1
            
            self.block_history[ip_address].append({
                'time': current_time,
                'action': 'blocked',
                'duration': duration_seconds,
                'reason': reason
            })
            
            # Execute actual block if not in simulation mode
            if not self.simulate and platform.system() == 'Linux':
                self._execute_iptables_block(ip_address)
            
            print(f"[FILTER] {'[SIM] ' if self.simulate else ''}Blocked {ip_address} for {duration_seconds}s - {reason}")
            
            return True
    
    def unblock_ip(self, ip_address):
        """
        Manually unblock an IP address.
        
        Args:
            ip_address: Source IP address to unblock
        
        Returns:
            True if unblock was successful, False otherwise
        """
        with self.lock:
            if ip_address not in self.blocked_ips:
                return False
            
            del self.blocked_ips[ip_address]
            self.active_blocks -= 1
            
            self.block_history[ip_address].append({
                'time': time.time(),
                'action': 'unblocked',
                'duration': 0,
                'reason': 'Manual unblock'
            })
            
            # Execute actual unblock if not in simulation mode
            if not self.simulate and platform.system() == 'Linux':
                self._execute_iptables_unblock(ip_address)
            
            print(f"[FILTER] {'[SIM] ' if self.simulate else ''}Unblocked {ip_address}")
            
            return True
    
    def _execute_iptables_block(self, ip_address):
        """Execute iptables command to block IP (Linux only)."""
        try:
            subprocess.run(
                ['iptables', '-A', 'INPUT', '-s', ip_address, '-j', 'DROP'],
                check=True,
                capture_output=True
            )
            return True
        except subprocess.CalledProcessError as e:
            print(f"[FILTER] ERROR executing iptables block: {e}")
            return False
    
    def _execute_iptables_unblock(self, ip_address):
        """Execute iptables command to unblock IP (Linux only)."""
        try:
            subprocess.run(
                ['iptables', '-D', 'INPUT', '-s', ip_address, '-j', 'DROP'],
                check=True,
                capture_output=True
            )
            return True
        except subprocess.CalledProcessError as e:
            print(f"[FILTER] ERROR executing iptables unblock: {e}")
            return False
    
    def is_blocked(self, ip_address):
        """
        Check if an IP address is currently blocked.
        
        Args:
            ip_address: Source IP address to check
        
        Returns:
            True if blocked and still within duration, False otherwise
        """
        with self.lock:
            if ip_address not in self.blocked_ips:
                return False
            
            expiry = self.blocked_ips[ip_address]
            if time.time() >= expiry:
                # Block expired
                del self.blocked_ips[ip_address]
                self.active_blocks -= 1
                return False
            
            return True
    
    def clear_expired(self):
        """Remove expired blocks from the filter."""
        with self.lock:
            current_time = time.time()
            expired = [ip for ip, expiry in self.blocked_ips.items() if current_time >= expiry]
            
            for ip in expired:
                del self.blocked_ips[ip]
                self.active_blocks -= 1
                
                # Execute actual unblock if not in simulation mode
                if not self.simulate and platform.system() == 'Linux':
                    self._execute_iptables_unblock(ip)
                
                print(f"[FILTER] Auto-unblocked {ip} (expired)")
            
            return len(expired)
    
    def get_stats(self):
        """Return current filter statistics."""
        with self.lock:
            return {
                'total_blocks': self.total_blocks,
                'active_blocks': self.active_blocks,
                'blocked_ips': list(self.blocked_ips.keys()),
                'total_block_history': sum(len(h) for h in self.block_history.values())
            }
    
    def print_status(self):
        """Print current filter status to console."""
        stats = self.get_stats()
        print("\n" + "=" * 50)
        print("TRAFFIC FILTER STATUS")
        print("=" * 50)
        print(f"Total blocks executed:     {stats['total_blocks']}")
        print(f"Active blocks:             {stats['active_blocks']}")
        print(f"Currently blocked IPs:     {stats['blocked_ips'][:5]}..." if len(stats['blocked_ips']) > 5 else f"Currently blocked IPs:     {stats['blocked_ips']}")
        print(f"Simulation mode:           {self.simulate}")
        print("=" * 50)
    
    def reset(self):
        """Reset all filter state and remove all blocks."""
        with self.lock:
            # Unblock all IPs if in real mode
            if not self.simulate and platform.system() == 'Linux':
                for ip in list(self.blocked_ips.keys()):
                    self._execute_iptables_unblock(ip)
            
            self.blocked_ips.clear()
            self.block_history.clear()
            self.total_blocks = 0
            self.active_blocks = 0


class PacketInspector:
    """
    Simple packet inspector for live traffic analysis.
    
    Note: Full packet capture requires root privileges and scapy.
    This class provides the interface for integration.
    """
    
    def __init__(self, interface="eth0"):
        self.interface = interface
        self.packet_count = 0
        self.suspicious_packets = 0
        self.is_capturing = False
    
    def start_capture(self, callback=None):
        """
        Start capturing packets on the specified interface.
        
        Args:
            callback: Function to call for each packet with signature
                     callback(ip_src, ip_dst, protocol, packet_size)
        """
        try:
            from scapy.all import sniff
            self.is_capturing = True
            
            def process_packet(packet):
                self.packet_count += 1
                
                try:
                    if packet.haslayer('IP'):
                        ip_src = packet['IP'].src
                        ip_dst = packet['IP'].dst
                        protocol = packet['IP'].proto
                        packet_size = len(packet)
                        
                        if callback:
                            callback(ip_src, ip_dst, protocol, packet_size)
                except Exception as e:
                    print(f"Error processing packet: {e}")
            
            sniff(iface=self.interface, prn=process_packet, store=False)
            
        except ImportError:
            print("Scapy not installed. Install with: pip install scapy")
            print("Running in simulation mode.")
            self._simulate_capture(callback)
        except PermissionError:
            print("Permission denied. Run with sudo to capture packets.")
            print("Running in simulation mode.")
            self._simulate_capture(callback)
    
    def _simulate_capture(self, callback):
        """Simulate packet capture for testing without root privileges."""
        import random
        import time
        
        test_ips = ["192.168.1.1", "192.168.1.2", "203.0.113.1", "198.51.100.1", "10.0.0.1"]
        
        while self.is_capturing:
            ip_src = random.choice(test_ips)
            ip_dst = "192.168.1.100"
            protocol = random.choice([6, 17, 1])  # TCP, UDP, ICMP
            packet_size = random.randint(64, 1500)
            
            if callback:
                callback(ip_src, ip_dst, protocol, packet_size)
            
            time.sleep(0.01)  # Simulate 100 packets per second
    
    def stop_capture(self):
        """Stop packet capture."""
        self.is_capturing = False
        print(f"Packet capture stopped. Processed {self.packet_count} packets.")