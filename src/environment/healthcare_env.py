"""
Healthcare Environment - Main Coordinator
Connects task generation with server processing for RL training

ROLE: Like a hospital's central command center that:
- Receives medical emergencies from devices
- Presents situation to AI agents 
- Executes AI decisions
- Calculates rewards (lives saved/lost)
- Tracks performance metrics
"""

import numpy as np
import time
from typing import Dict, List, Tuple, Optional
from .task_generator import HealthcareTaskGenerator, HealthcareTask  # FIXED: relative import
from .cloud_nodes import ComputeInfrastructure, ProcessingResult 

from config import REWARD_CONFIG, TRAINING_CONFIG

class HealthcareEnvironment:
    """
    Main environment for training healthcare scheduling agents
    
    WORKFLOW:
    1. Generate medical emergency 
    2. Present state to AI agent
    3. Agent chooses server
    4. Execute task processing
    5. Calculate reward
    6. Return results to agent
    """
    
    def __init__(self):
        # Core components
        self.task_generator = HealthcareTaskGenerator("Training Hospital")
        self.infrastructure = ComputeInfrastructure()
        
        # Current state
        self.current_task = None
        self.current_time = 0.0
        self.episode_step = 0
        
        # Episode tracking
        self.episode_tasks = []
        self.episode_rewards = []
        self.total_cost = 0.0
        
        # Performance metrics
        self.metrics = {
            'tasks_completed': 0,
            'tasks_failed': 0,
            'emergency_successes': 0,
            'emergency_failures': 0,
            'total_processing_time': 0.0,
            'lives_saved': 0,
            'cost_efficiency_score': 0.0
        }
        
        print(f"Healthcare Environment initialized")
        print(f"Servers available: {len(self.infrastructure.node_list)}")
    
    def reset(self) -> np.ndarray:
        """
        Reset environment for new training episode
        Returns: Initial observation state
        """
        # Reset all components
        self.task_generator.reset()
        self.infrastructure.reset()
        
        # Reset episode state
        self.current_time = 0.0
        self.episode_step = 0
        self.episode_tasks.clear()
        self.episode_rewards.clear()
        self.total_cost = 0.0
        
        # Generate first task
        self.current_task = self._generate_next_task()
        
        # Return initial state
        return self._get_observation()
    
    def step(self, action: int) -> Tuple[np.ndarray, float, bool, Dict]:
        """
        Execute one step in the environment
        
        Args:
            action: Server index chosen by AI agent (0-4)
            
        Returns:
            observation: New state after action
            reward: Reward for the action
            done: Whether episode is finished
            info: Additional information
        """
        
        if self.current_task is None:
            raise ValueError("No current task - call reset() first")
        
        # Execute task on chosen server
        result = self.infrastructure.process_task(
            self.current_task, 
            action, 
            self.current_time
        )
        
        # Calculate reward
        reward = self._calculate_reward(self.current_task, result)
        
        # Update metrics
        self._update_metrics(self.current_task, result)
        
        # Track episode data
        self.episode_tasks.append(self.current_task)
        self.episode_rewards.append(reward)
        self.total_cost += result.cost
        
        # Advance time and generate next task
        self.current_time += result.processing_time + np.random.uniform(10, 60)  # 10-60 seconds between tasks
        self.episode_step += 1
        
        # Check if episode is done
        done = self.episode_step >= TRAINING_CONFIG['max_steps_per_episode']
        
        if not done:
            self.current_task = self._generate_next_task()
        
        # Prepare return values
        observation = self._get_observation() if not done else np.zeros(self._get_observation_size())
        info = self._get_info_dict(result)
        
        return observation, reward, done, info
    
    def _generate_next_task(self) -> HealthcareTask:
        """Generate next medical task"""
        tasks = self.task_generator.generate_tasks(self.current_time)
        
        if tasks:
            return tasks[0]  # Take first task
        else:
            # Fallback: create routine task if no tasks generated
            return self._create_fallback_task()
    
    def _create_fallback_task(self) -> HealthcareTask:
        """Create routine task when no tasks are generated"""
        from task_generator import HealthcareTask
        
        return HealthcareTask(
            task_id=self.task_generator.task_counter + 1,
            task_type='ROUTINE_VITALS',
            patient_id=f"ROUTINE_PATIENT_{self.episode_step}",
            device_id="FALLBACK_DEVICE",
            priority=3,
            data_size_mb=10.0,
            deadline_seconds=300.0,
            arrival_time=self.current_time,
            description="Routine patient monitoring"
        )
    
    def _get_observation(self) -> np.ndarray:
        """
        Create observation state for AI agent
        
        State includes:
        - Task characteristics (priority, size, deadline)
        - Server utilizations and capabilities
        - Time pressure indicators
        """
        
        if self.current_task is None:
            return np.zeros(self._get_observation_size())
        
        # Task features
        task_features = [
            self.current_task.priority / 3.0,  # Normalize priority (1-3 -> 0.33-1.0)
            min(self.current_task.data_size_mb / 500.0, 1.0),  # Normalize size
            min(self.current_task.deadline_seconds / 600.0, 1.0),  # Normalize deadline
            1.0 if self.current_task.is_critical() else 0.0,  # Is emergency?
        ]
        
        # Server state
        server_features = self.infrastructure.get_system_state()
        
        # Time pressure
        time_remaining = self.current_task.time_remaining(self.current_time)
        urgency = max(0.0, 1.0 - (time_remaining / self.current_task.deadline_seconds))
        
        time_features = [urgency]
        
        # Combine all features
        observation = np.array(task_features + server_features + time_features, dtype=np.float32)
        
        return observation
    
    def _get_observation_size(self) -> int:
        """Calculate total observation size"""
        task_features = 4
        server_features = len(self.infrastructure.node_list) * 3  # util, speed, cost per server
        time_features = 1
        return task_features + server_features + time_features
    
    def _calculate_reward(self, task: HealthcareTask, result: ProcessingResult) -> float:
        """
        Calculate reward for task processing result
        
        Reward logic:
        - Big reward for saving lives (emergency tasks completed on time)
        - Small reward for routine tasks
        - Penalty for failures and delays
        - Cost consideration
        """
        
        reward = 0.0
        
        if result.success:
            # Base success reward
            reward += REWARD_CONFIG['successful_task_completion']
            
            # Emergency bonus
            if task.is_critical():
                reward += REWARD_CONFIG['emergency_task_success']
                
                # Speed bonus for fast emergency response
                if result.processing_time <= 2.0:  # Very fast
                    reward += REWARD_CONFIG['fast_response_bonus']
            
            # Cost efficiency bonus (for using cheaper servers appropriately)
            if not task.is_critical() and result.cost < 1.0:  # Cheap processing for routine
                reward += REWARD_CONFIG['cost_efficiency_bonus']
        
        else:
            # Failure penalties
            reward += REWARD_CONFIG['task_failure_penalty']
            
            if task.is_critical():
                # Severe penalty for emergency failure
                reward += REWARD_CONFIG['emergency_failure_penalty']
        
        # Cost penalty
        reward += result.cost * REWARD_CONFIG['cost_penalty_multiplier']
        
        return reward
    
    def _update_metrics(self, task: HealthcareTask, result: ProcessingResult):
        """Update performance metrics"""
        if result.success:
            self.metrics['tasks_completed'] += 1
            self.metrics['total_processing_time'] += result.processing_time
            
            if task.is_critical():
                self.metrics['emergency_successes'] += 1
                self.metrics['lives_saved'] += 1
        else:
            self.metrics['tasks_failed'] += 1
            
            if task.is_critical():
                self.metrics['emergency_failures'] += 1
    
    def _get_info_dict(self, result: ProcessingResult) -> Dict:
        """Create info dictionary with episode details"""
        return {
            'task_type': self.current_task.task_type if self.current_task else 'None',
            'task_priority': self.current_task.priority if self.current_task else 0,
            'processing_success': result.success,
            'processing_time': result.processing_time,
            'processing_cost': result.cost,
            'server_used': result.node_id,
            'episode_step': self.episode_step,
            'total_episode_cost': self.total_cost,
            'lives_saved': self.metrics['lives_saved']
        }
    
    def get_episode_summary(self) -> Dict:
        """Get summary of completed episode"""
        total_tasks = len(self.episode_tasks)
        if total_tasks == 0:
            return {}
        
        success_rate = self.metrics['tasks_completed'] / total_tasks
        emergency_tasks = sum(1 for task in self.episode_tasks if task.is_critical())
        emergency_success_rate = self.metrics['emergency_successes'] / max(1, emergency_tasks)
        
        return {
            'total_tasks': total_tasks,
            'success_rate': success_rate,
            'emergency_tasks': emergency_tasks,
            'emergency_success_rate': emergency_success_rate,
            'lives_saved': self.metrics['lives_saved'],
            'total_cost': self.total_cost,
            'avg_cost_per_task': self.total_cost / total_tasks,
            'total_reward': sum(self.episode_rewards)
        }
    
    def render(self, mode='human'):
        """Display current state (for debugging)"""
        if self.current_task is None:
            print("No current task")
            return
        
        print(f"\n=== Hospital Emergency Status ===")
        print(f"Time: {self.current_time:.1f}s")
        print(f"Task: {self.current_task.task_type}")
        print(f"Priority: {self.current_task.priority} ({'CRITICAL' if self.current_task.is_critical() else 'ROUTINE'})")
        print(f"Data Size: {self.current_task.data_size_mb:.1f} MB")
        print(f"Deadline: {self.current_task.deadline_seconds:.1f}s")
        print(f"Description: {self.current_task.description}")
        
        print(f"\n--- Server Status ---")
        for i, node in enumerate(self.infrastructure.node_list):
            print(f"[{i}] {node.node_id}: {node.get_utilization():.1f}% load")


# Quick test
if __name__ == "__main__":
    print("Testing Healthcare Environment")
    
    # Create environment
    env = HealthcareEnvironment()
    
    # Test one episode
    state = env.reset()
    print(f"Initial state shape: {state.shape}")
    
    # Test a few steps
    for step in range(3):
        action = np.random.randint(0, 5)  # Random server choice
        state, reward, done, info = env.step(action)
        
        print(f"Step {step + 1}:")
        print(f"  Action: {action} (Server: {info['server_used']})")
        print(f"  Reward: {reward:.2f}")
        print(f"  Success: {info['processing_success']}")
        
        if done:
            break
    
    # Show episode summary
    summary = env.get_episode_summary()
    print(f"\nEpisode Summary:")
    print(f"  Tasks: {summary.get('total_tasks', 0)}")
    print(f"  Success Rate: {summary.get('success_rate', 0):.2%}")
    print(f"  Lives Saved: {summary.get('lives_saved', 0)}")
    
    print("Environment test complete!")