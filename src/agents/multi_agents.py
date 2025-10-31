"""
Multi-Agent Healthcare Scheduling System
Team of 3 specialist AI agents that collaborate on scheduling decisions

TEAM COMPOSITION:
- Emergency Specialist: Focuses on saving lives (speed priority)
- Efficiency Expert: Balances performance and resources
- Cost Controller: Minimizes expenses while maintaining quality

REAL ANALOGY: Like a hospital committee where different specialists
contribute their expertise to make the best patient care decisions
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
from dqn_agent import DQNAgent
from config import AGENT_CONFIG

class EmergencySpecialist(DQNAgent):
    """
    AI Agent specialized in handling medical emergencies
    
    PERSONALITY:
    - Prioritizes patient safety above all else
    - Prefers fast, reliable servers for critical tasks
    - Less concerned about costs during emergencies
    - Heavily weights deadline compliance
    """
    
    def __init__(self, state_size: int, action_size: int):
        super().__init__(state_size, action_size, "Dr_Emergency")
        
        # Specialist characteristics
        self.priority_weight = AGENT_CONFIG['agent_roles']['emergency_specialist']['priority_weight']
        self.cost_sensitivity = AGENT_CONFIG['agent_roles']['emergency_specialist']['cost_sensitivity']
        
        # Modify learning to focus on emergency scenarios
        self.emergency_bonus_weight = 2.0
    
    def calculate_specialized_reward(self, base_reward: float, task_info: Dict) -> float:
        """Modify reward based on emergency specialist priorities"""
        modified_reward = base_reward
        
        # Boost reward for emergency successes
        if task_info.get('is_emergency', False) and task_info.get('success', False):
            modified_reward *= self.emergency_bonus_weight
        
        # Reduce cost penalty sensitivity
        if 'cost_penalty' in task_info:
            modified_reward += task_info['cost_penalty'] * (1 - self.cost_sensitivity)
        
        return modified_reward
    
    def get_action_preferences(self, state: np.ndarray) -> np.ndarray:
        """Return preference weights for different servers"""
        is_emergency = state[3] > 0.5  # Emergency flag
        urgency = state[-1]  # Urgency level
        
        if is_emergency or urgency > 0.7:
            # Prefer fast cloud servers for emergencies
            return np.array([0.8, 0.7, 0.5, 0.3, 0.1])  # AWS > Edge > Local
        else:
            # Normal preferences for routine tasks
            return np.array([0.3, 0.4, 0.6, 0.5, 0.2])

class EfficiencyExpert(DQNAgent):
    """
    AI Agent specialized in resource optimization
    
    PERSONALITY:
    - Balances speed, cost, and reliability
    - Considers overall system utilization
    - Optimizes for long-term sustainability
    - Good at load balancing
    """
    
    def __init__(self, state_size: int, action_size: int):
        super().__init__(state_size, action_size, "Dr_Efficiency")
        
        self.priority_weight = AGENT_CONFIG['agent_roles']['efficiency_optimizer']['priority_weight']
        self.cost_sensitivity = AGENT_CONFIG['agent_roles']['efficiency_optimizer']['cost_sensitivity']
        
        # Track system load patterns
        self.load_history = []
    
    def calculate_specialized_reward(self, base_reward: float, task_info: Dict) -> float:
        """Modify reward based on efficiency priorities"""
        modified_reward = base_reward
        
        # Bonus for balanced resource usage
        if task_info.get('server_utilization', 0) < 0.8:  # Good utilization
            modified_reward += 5.0
        
        # Bonus for appropriate server selection
        task_size = task_info.get('data_size_mb', 0)
        server_speed = task_info.get('server_speed', 0)
        
        # Reward efficient matching of task to server capability
        if self._is_good_match(task_size, server_speed):
            modified_reward += 10.0
        
        return modified_reward
    
    def _is_good_match(self, task_size: float, server_speed: float) -> bool:
        """Check if task size matches server capability well"""
        # Simple heuristic: don't use overpowered servers for small tasks
        if task_size < 50 and server_speed > 500:  # Small task on fast server
            return False
        if task_size > 200 and server_speed < 100:  # Large task on slow server
            return False
        return True
    
    def get_action_preferences(self, state: np.ndarray) -> np.ndarray:
        """Return preference weights considering system efficiency"""
        task_size = state[1] * 500  # Denormalize data size
        server_loads = state[4:9]  # Server utilization features
        
        preferences = np.array([0.5, 0.5, 0.5, 0.5, 0.5])  # Start neutral
        
        # Prefer less loaded servers
        for i, load in enumerate(server_loads[:5]):  # First 5 servers
            if load < 0.5:  # Low load
                preferences[i] += 0.3
            elif load > 0.8:  # High load
                preferences[i] -= 0.4
        
        return np.clip(preferences, 0.1, 1.0)

class CostController(DQNAgent):
    """
    AI Agent specialized in cost optimization
    
    PERSONALITY:
    - Minimizes operational costs
    - Prefers local/edge servers when possible
    - Still considers patient safety but cost-conscious
    - Looks for cost-effective solutions
    """
    
    def __init__(self, state_size: int, action_size: int):
        super().__init__(state_size, action_size, "Dr_Budget")
        
        self.priority_weight = AGENT_CONFIG['agent_roles']['cost_controller']['priority_weight']
        self.cost_sensitivity = AGENT_CONFIG['agent_roles']['cost_controller']['cost_sensitivity']
        
        # Track cost savings
        self.cost_savings_achieved = 0.0
    
    def calculate_specialized_reward(self, base_reward: float, task_info: Dict) -> float:
        """Modify reward based on cost optimization priorities"""
        modified_reward = base_reward
        
        # Strong bonus for cost savings
        cost = task_info.get('processing_cost', 0)
        if cost < 1.0:  # Cheap processing
            modified_reward += 15.0
        elif cost < 2.0:  # Moderate cost
            modified_reward += 8.0
        
        # Track cost savings
        baseline_cost = task_info.get('baseline_cost', cost)
        if cost < baseline_cost:
            savings = baseline_cost - cost
            self.cost_savings_achieved += savings
            modified_reward += savings * 5  # Reward savings
        
        return modified_reward
    
    def get_action_preferences(self, state: np.ndarray) -> np.ndarray:
        """Return preference weights favoring cost-effective servers"""
        is_emergency = state[3] > 0.5
        
        if is_emergency:
            # Even for emergencies, slightly prefer cheaper fast options
            return np.array([0.6, 0.8, 0.7, 0.5, 0.3])  # AWS Standard > Edge
        else:
            # Strongly prefer local/edge for routine tasks
            return np.array([0.2, 0.3, 0.6, 0.8, 0.9])  # Local > Edge > Cloud

class MultiAgentSystem:
    """
    Coordinates multiple specialist agents for healthcare scheduling
    
    COORDINATION METHODS:
    1. Weighted Voting: Each agent votes, weights based on task type
    2. Experience Sharing: Agents learn from each other's experiences
    3. Consensus Building: Agents can discuss complex cases
    """
    
    def __init__(self, state_size: int, action_size: int):
        self.state_size = state_size
        self.action_size = action_size
        
        # Create specialist agents
        self.emergency_specialist = EmergencySpecialist(state_size, action_size)
        self.efficiency_expert = EfficiencyExpert(state_size, action_size)
        self.cost_controller = CostController(state_size, action_size)
        
        self.agents = [self.emergency_specialist, self.efficiency_expert, self.cost_controller]
        
        # Team coordination settings
        self.coordination_method = AGENT_CONFIG.get('coordination_method', 'weighted_voting')
        self.communication_enabled = AGENT_CONFIG.get('communication_enabled', True)
        self.experience_sharing = AGENT_CONFIG.get('experience_sharing', True)
        
        # Team statistics
        self.team_decisions = 0
        self.unanimous_decisions = 0
        self.emergency_decisions = 0
        
        print(f"Multi-Agent Healthcare Team initialized")
        print(f"Team members: {[agent.agent_id for agent in self.agents]}")
        print(f"Coordination method: {self.coordination_method}")
    
    def team_decision(self, state: np.ndarray) -> Tuple[int, Dict]:
        """
        Make team decision using specialist input
        
        PROCESS:
        1. Each specialist analyzes the situation
        2. Weight votes based on task characteristics
        3. Make final decision
        4. Return decision with explanation
        """
        
        # Get individual agent decisions
        emergency_action = self.emergency_specialist.choose_action(state)
        efficiency_action = self.efficiency_expert.choose_action(state)
        cost_action = self.cost_controller.choose_action(state)
        
        actions = [emergency_action, efficiency_action, cost_action]
        
        # Determine task characteristics for weighting
        is_emergency = state[3] > 0.5
        urgency = state[-1]
        
        # Calculate voting weights based on task type
        if is_emergency or urgency > 0.8:
            # Emergency case - emergency specialist leads
            weights = [0.7, 0.2, 0.1]
            self.emergency_decisions += 1
        elif urgency < 0.3:
            # Routine case - cost controller leads
            weights = [0.1, 0.3, 0.6]
        else:
            # Balanced case - efficiency expert leads
            weights = [0.25, 0.5, 0.25]
        
        # Weighted voting
        final_action = self._weighted_vote(actions, weights, state)
        
        # Check if decision was unanimous
        if len(set(actions)) == 1:
            self.unanimous_decisions += 1
        
        self.team_decisions += 1
        
        # Create decision explanation
        explanation = self._create_decision_explanation(
            actions, weights, final_action, state
        )
        
        return final_action, explanation
    
    def _weighted_vote(self, actions: List[int], weights: List[float], state: np.ndarray) -> int:
        """Implement weighted voting with agent preferences"""
        
        if self.coordination_method == 'weighted_voting':
            # Get preference scores from each agent
            emergency_prefs = self.emergency_specialist.get_action_preferences(state)
            efficiency_prefs = self.efficiency_expert.get_action_preferences(state)
            cost_prefs = self.cost_controller.get_action_preferences(state)
            
            # Calculate weighted scores for each possible action
            action_scores = np.zeros(self.action_size)
            
            for action_idx in range(self.action_size):
                action_scores[action_idx] = (
                    weights[0] * emergency_prefs[action_idx] +
                    weights[1] * efficiency_prefs[action_idx] +
                    weights[2] * cost_prefs[action_idx]
                )
            
            return np.argmax(action_scores)
        
        else:
            # Simple majority vote fallback
            action_counts = np.bincount(actions, minlength=self.action_size)
            return np.argmax(action_counts)
    
    def _create_decision_explanation(self, actions: List[int], weights: List[float], 
                                   final_action: int, state: np.ndarray) -> Dict:
        """Create detailed explanation of team decision"""
        
        server_names = ["AWS_Cloud_Fast", "AWS_Cloud_Standard", "Hospital_Edge_Fast",
                       "Hospital_Edge_Standard", "Local_Workstation"]
        
        is_emergency = state[3] > 0.5
        urgency = state[-1]
        
        explanation = {
            'task_type': 'EMERGENCY' if is_emergency else 'ROUTINE',
            'urgency_level': f"{urgency:.2f}",
            'individual_votes': {
                'Dr_Emergency': server_names[actions[0]],
                'Dr_Efficiency': server_names[actions[1]], 
                'Dr_Budget': server_names[actions[2]]
            },
            'vote_weights': {
                'Dr_Emergency': f"{weights[0]:.1%}",
                'Dr_Efficiency': f"{weights[1]:.1%}",
                'Dr_Budget': f"{weights[2]:.1%}"
            },
            'final_decision': server_names[final_action],
            'decision_reasoning': self._get_reasoning(final_action, is_emergency, urgency),
            'team_consensus': len(set(actions)) == 1
        }
        
        return explanation
    
    def _get_reasoning(self, action: int, is_emergency: bool, urgency: float) -> str:
        """Generate reasoning for the decision"""
        server_types = ["cloud_fast", "cloud_standard", "edge_fast", "edge_standard", "local"]
        chosen_type = server_types[action]
        
        if is_emergency and chosen_type.startswith('cloud'):
            return "Emergency task requires fast cloud processing for patient safety"
        elif is_emergency and chosen_type.startswith('edge'):
            return "Emergency task using hospital edge server for balance of speed and cost"
        elif not is_emergency and chosen_type == 'local':
            return "Routine task efficiently handled by local resources"
        elif not is_emergency and chosen_type.startswith('edge'):
            return "Routine task using hospital servers for good performance at reasonable cost"
        else:
            return "Balanced decision considering task requirements and resource availability"
    
    def team_learn(self, state: np.ndarray, action: int, reward: float, 
                   next_state: np.ndarray, done: bool, task_info: Dict):
        """All agents learn from the experience with specialized rewards"""
        
        for i, agent in enumerate(self.agents):
            # Calculate specialized reward for each agent
            specialized_reward = agent.calculate_specialized_reward(reward, task_info)
            
            # Store experience
            agent.remember(state, action, specialized_reward, next_state, done)
            
            # Learn from experience
            agent.replay()
        
        # Share experiences between agents if enabled
        if self.experience_sharing:
            self._share_experiences()
    
    def _share_experiences(self):
        """Allow agents to learn from each other's experiences"""
        # Simple implementation: occasionally sample from other agents' memories
        if self.team_decisions % 50 == 0:  # Every 50 decisions
            for i, agent in enumerate(self.agents):
                # Sample from other agents' memories
                for j, other_agent in enumerate(self.agents):
                    if i != j and len(other_agent.memory) > 10:
                        # Share a few experiences
                        shared_experiences = list(other_agent.memory)[-5:]
                        for exp in shared_experiences:
                            agent.memory.append(exp)
    
    def update_target_networks(self):
        """Update target networks for all agents"""
        for agent in self.agents:
            agent.update_target_network()
    
    def get_team_stats(self) -> Dict:
        """Get comprehensive team statistics"""
        return {
            'team_decisions': self.team_decisions,
            'unanimous_decisions': self.unanimous_decisions,
            'consensus_rate': self.unanimous_decisions / max(1, self.team_decisions),
            'emergency_decisions': self.emergency_decisions,
            'agent_stats': {
                agent.agent_id: agent.get_learning_stats() 
                for agent in self.agents
            },
            'cost_savings': getattr(self.cost_controller, 'cost_savings_achieved', 0.0)
        }
    
    def save_team_models(self, base_filepath: str):
        """Save all agent models"""
        for agent in self.agents:
            filepath = f"{base_filepath}_{agent.agent_id}.pth"
            agent.save_model(filepath)
    
    def load_team_models(self, base_filepath: str):
        """Load all agent models"""
        for agent in self.agents:
            filepath = f"{base_filepath}_{agent.agent_id}.pth"
            agent.load_model(filepath)


# Test the multi-agent system
if __name__ == "__main__":
    print("Testing Multi-Agent Healthcare System")
    
    # Create team
    state_size = 15
    action_size = 5
    team = MultiAgentSystem(state_size, action_size)
    
    # Test decision making
    test_states = [
        # Emergency scenario
        np.array([1.0, 0.8, 0.1, 1.0] + [0.3]*10 + [0.9]),  # High priority, urgent
        # Routine scenario  
        np.array([0.3, 0.2, 0.8, 0.0] + [0.5]*10 + [0.2])   # Low priority, not urgent
    ]
    
    for i, state in enumerate(test_states):
        action, explanation = team.team_decision(state)
        print(f"\nScenario {i+1}:")
        print(f"Task Type: {explanation['task_type']}")
        print(f"Individual Votes: {explanation['individual_votes']}")
        print(f"Vote Weights: {explanation['vote_weights']}")
        print(f"Final Decision: {explanation['final_decision']}")
        print(f"Reasoning: {explanation['decision_reasoning']}")
        print(f"Consensus: {explanation['team_consensus']}")
    
    # Test learning
    dummy_task_info = {
        'is_emergency': True,
        'success': True,
        'processing_cost': 2.5,
        'server_utilization': 0.6,
        'data_size_mb': 100,
        'server_speed': 500
    }
    
    team.team_learn(test_states[0], action, 25.0, test_states[1], False, dummy_task_info)
    
    # Show team stats
    stats = team.get_team_stats()
    print(f"\nTeam Statistics:")
    print(f"Total Decisions: {stats['team_decisions']}")
    print(f"Consensus Rate: {stats['consensus_rate']:.2%}")
    print(f"Emergency Decisions: {stats['emergency_decisions']}")
    
    print("Multi-Agent System test complete!")