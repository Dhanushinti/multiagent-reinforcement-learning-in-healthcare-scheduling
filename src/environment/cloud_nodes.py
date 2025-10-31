"""
Healthcare Computing Infrastructure - Simplified Version
Core functionality for processing medical tasks on different server types
"""

import random
import time
from typing import Dict, List, Optional
from dataclasses import dataclass
from config import COMPUTE_NODES
from .task_generator import HealthcareTask 

@dataclass
class ProcessingResult:
    """Result of processing a healthcare task"""
    task_id: int
    success: bool
    processing_time: float
    cost: float
    node_id: str

class ComputeNode:
    """
    Single compute server (cloud/edge/local)
    
    Core functionality:
    - Process tasks with realistic timing and costs
    - Track current load and availability
    - Include network latency in calculations
    """
    
    def __init__(self, node_id: str, node_config: Dict):
        self.node_id = node_id
        self.node_type = self._determine_node_type(node_id)
        
        # Performance characteristics
        self.processing_speed = node_config['processing_speed_mb_per_sec']
        self.cost_per_mb = node_config['cost_per_mb'] 
        self.max_concurrent_tasks = node_config['max_concurrent_tasks']
        self.network_latency = node_config['network_latency_sec']
        self.reliability = node_config['reliability']
        
        # Current state
        self.current_load = 0
        
        # Basic statistics
        self.total_processed = 0
        self.total_failed = 0
        self.total_cost = 0.0
    
    def _determine_node_type(self, node_id: str) -> str:
        """Determine if this is cloud, edge, or local node"""
        if 'CLOUD' in node_id or 'AWS' in node_id:
            return 'cloud'
        elif 'EDGE' in node_id or 'HOSPITAL' in node_id:
            return 'edge'
        else:
            return 'local'
    
    def can_accept_task(self) -> bool:
        """Check if node can accept new task"""
        return self.current_load < self.max_concurrent_tasks
    
    def get_estimated_processing_time(self, task: HealthcareTask) -> float:
        """Estimate total processing time including network latency"""
        if not self.can_accept_task():
            return float('inf')
        
        # Core calculation: processing time + network latency
        processing_time = task.data_size_mb / self.processing_speed
        total_time = processing_time + self.network_latency
        
        # Add load-based slowdown
        load_factor = 1 + (self.current_load / self.max_concurrent_tasks) * 0.2
        total_time *= load_factor
        
        return total_time
    
    def process_task(self, task: HealthcareTask, current_time: float) -> ProcessingResult:
        """
        Process healthcare task and return result
        
        Core logic:
        1. Calculate processing time (data_size / speed + latency)
        2. Calculate cost (data_size * cost_per_mb)
        3. Check if completed within deadline
        4. Update node statistics
        """
        
        if not self.can_accept_task():
            return ProcessingResult(
                task_id=task.task_id,
                success=False,
                processing_time=0.0,
                cost=0.0,
                node_id=self.node_id
            )
        
        # Calculate processing time
        base_time = task.data_size_mb / self.processing_speed
        total_time = base_time + self.network_latency
        
        # Add some realistic variation
        total_time *= random.uniform(0.9, 1.1)
        
        # Calculate cost
        cost = task.data_size_mb * self.cost_per_mb
        
        # Check if task completes within deadline
        completion_time = current_time + total_time
        deadline = task.arrival_time + task.deadline_seconds
        success = completion_time <= deadline
        
        # Simulate rare random failures
        if random.random() > self.reliability:
            success = False
        
        # Update node state
        self.current_load += 1
        if success:
            self.total_processed += 1
            self.total_cost += cost
        else:
            self.total_failed += 1
        
        # Simulate task completion (decrease load after processing)
        self.current_load = max(0, self.current_load - 1)
        
        return ProcessingResult(
            task_id=task.task_id,
            success=success,
            processing_time=total_time,
            cost=cost if success else 0.0,
            node_id=self.node_id
        )
    
    def get_utilization(self) -> float:
        """Current utilization percentage"""
        return (self.current_load / self.max_concurrent_tasks) * 100

class ComputeInfrastructure:
    """
    Manages all compute nodes
    
    Core functionality:
    - Initialize all servers from config
    - Process tasks on specified nodes
    - Provide system state for AI agent
    """
    
    def __init__(self):
        self.nodes = {}
        self.node_list = []  # For indexed access by AI agent
        self._setup_nodes()
        
        print(f"Healthcare Computing Infrastructure initialized")
        print(f"Total nodes: {len(self.nodes)}")
    
    def _setup_nodes(self):
        """Create all compute nodes from configuration"""
        for node_id, config in COMPUTE_NODES.items():
            node = ComputeNode(node_id, config)
            self.nodes[node_id] = node
            self.node_list.append(node)
    
    def get_node_by_index(self, index: int) -> Optional[ComputeNode]:
        """Get node by index (for AI agent actions)"""
        if 0 <= index < len(self.node_list):
            return self.node_list[index]
        return None
    
    def process_task(self, task: HealthcareTask, node_index: int, current_time: float) -> ProcessingResult:
        """Process task on specified node"""
        node = self.get_node_by_index(node_index)
        if not node:
            return ProcessingResult(
                task_id=task.task_id,
                success=False, 
                processing_time=0.0,
                cost=0.0,
                node_id=f"INVALID_NODE_{node_index}"
            )
        
        return node.process_task(task, current_time)
    
    def get_system_state(self) -> List[float]:
        """
        Get current system state for AI agent observation
        Returns: [node1_utilization, node1_speed, node1_cost, node2_util, ...]
        """
        state = []
        for node in self.node_list:
            state.extend([
                node.get_utilization() / 100.0,  # Normalize to 0-1
                node.processing_speed / 1000.0,  # Normalize to 0-1 
                node.cost_per_mb * 10.0  # Scale up for better representation
            ])
        return state
    
    def get_summary_stats(self) -> Dict:
        """Get basic performance summary"""
        total_processed = sum(node.total_processed for node in self.nodes.values())
        total_failed = sum(node.total_failed for node in self.nodes.values())
        total_cost = sum(node.total_cost for node in self.nodes.values())
        
        return {
            'total_tasks': total_processed + total_failed,
            'success_rate': total_processed / max(1, total_processed + total_failed),
            'total_cost': total_cost,
            'avg_utilization': sum(node.get_utilization() for node in self.nodes.values()) / len(self.nodes)
        }
    
    def reset(self):
        """Reset all nodes for new episode"""
        for node in self.nodes.values():
            node.current_load = 0
            node.total_processed = 0
            node.total_failed = 0
            node.total_cost = 0.0

# Simple test
if __name__ == "__main__":
    print("Testing Healthcare Computing Infrastructure")
    
    # Create infrastructure
    infrastructure = ComputeInfrastructure()
    
    # Show node summary
    for i, node in enumerate(infrastructure.node_list):
        print(f"Node {i}: {node.node_id} ({node.node_type})")
        print(f"  Speed: {node.processing_speed} MB/s, Cost: ${node.cost_per_mb}/MB")
    
    print("Infrastructure ready for use!")