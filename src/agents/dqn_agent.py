"""
Deep Q-Network Agent for Healthcare Scheduling
Simple AI agent that learns to assign medical tasks to optimal servers

ROLE: Like an AI doctor that learns through experience:
- Observes medical situations (heart attack, routine checkup, etc.)
- Decides which server to use (cloud, edge, local)
- Learns from outcomes (patient saved/lost, cost efficiency)
- Improves decision-making over time
"""

import numpy as np
import random
import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque
from typing import List, Tuple, Optional
from config import NEURAL_NETWORK_CONFIG

class SimpleNeuralNetwork(nn.Module):
    """
    Simple neural network for decision making
    
    BRAIN STRUCTURE:
    Input → Hidden Layer 1 → Hidden Layer 2 → Output (5 servers)
    
    Like a doctor's decision process:
    Input: Patient condition, server status
    Hidden: Complex medical reasoning
    Output: Best server choice
    """
    
    def __init__(self, input_size: int, output_size: int):
        super(SimpleNeuralNetwork, self).__init__()
        
        hidden_sizes = NEURAL_NETWORK_CONFIG['hidden_layers']
        
        self.network = nn.Sequential(
            nn.Linear(input_size, hidden_sizes[0]),
            nn.ReLU(),
            nn.Dropout(NEURAL_NETWORK_CONFIG['dropout_rate']),
            
            nn.Linear(hidden_sizes[0], hidden_sizes[1]),
            nn.ReLU(),
            nn.Dropout(NEURAL_NETWORK_CONFIG['dropout_rate']),
            
            nn.Linear(hidden_sizes[1], hidden_sizes[2]),
            nn.ReLU(),
            
            nn.Linear(hidden_sizes[2], output_size)
        )
    
    def forward(self, x):
        """Process input through network"""
        return self.network(x)

class DQNAgent:
    """
    AI Agent that learns healthcare scheduling decisions
    
    LEARNING PROCESS:
    1. Observe medical situation
    2. Choose server (explore vs exploit)
    3. Get reward based on outcome
    4. Learn from experience
    5. Improve future decisions
    """
    
    def __init__(self, state_size: int, action_size: int, agent_id: str = "HealthcareAI"):
        self.agent_id = agent_id
        self.state_size = state_size
        self.action_size = action_size
        
        # Learning parameters
        self.learning_rate = NEURAL_NETWORK_CONFIG['learning_rate']
        self.epsilon = NEURAL_NETWORK_CONFIG['epsilon_start']  # Exploration rate
        self.epsilon_min = NEURAL_NETWORK_CONFIG['epsilon_end']
        self.epsilon_decay = NEURAL_NETWORK_CONFIG['epsilon_decay']
        self.batch_size = NEURAL_NETWORK_CONFIG['batch_size']
        
        # Experience memory
        self.memory = deque(maxlen=NEURAL_NETWORK_CONFIG['memory_size'])
        
        # Neural networks
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device = device
        
        self.q_network = SimpleNeuralNetwork(state_size, action_size).to(device)
        self.target_network = SimpleNeuralNetwork(state_size, action_size).to(device)
        self.optimizer = optim.Adam(self.q_network.parameters(), lr=self.learning_rate)
        
        # Copy weights to target network
        self.update_target_network()
        
        # Training statistics
        self.training_step = 0
        self.total_reward = 0.0
        self.episode_count = 0
        
        print(f"DQN Agent '{agent_id}' initialized")
        print(f"State size: {state_size}, Action size: {action_size}")
        print(f"Device: {device}")
    
    def choose_action(self, state: np.ndarray) -> int:
        """
        Choose server for current medical situation
        
        DECISION LOGIC:
        - Early training: Random choices (exploration)
        - Later training: Use learned knowledge (exploitation)
        - Balance between trying new things and using what works
        """
        
        # Convert to tensor
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        
        if random.random() < self.epsilon:
            # Explore: Random action
            action = random.randint(0, self.action_size - 1)
            decision_type = "EXPLORE"
        else:
            # Exploit: Use neural network
            with torch.no_grad():
                q_values = self.q_network(state_tensor)
                action = q_values.argmax().item()
            decision_type = "EXPLOIT"
        
        return action
    
    def remember(self, state: np.ndarray, action: int, reward: float, 
                 next_state: np.ndarray, done: bool):
        """Store experience in memory for learning"""
        self.memory.append((state, action, reward, next_state, done))
    
    def replay(self) -> Optional[float]:
        """
        Learn from past experiences
        
        LEARNING PROCESS:
        1. Sample random batch of experiences
        2. Calculate expected rewards for actions taken
        3. Update neural network to predict better rewards
        4. Gradually improve decision-making
        """
        
        if len(self.memory) < self.batch_size:
            return None
        
        # Sample random batch
        batch = random.sample(self.memory, self.batch_size)
        states = torch.FloatTensor([e[0] for e in batch]).to(self.device)
        actions = torch.LongTensor([e[1] for e in batch]).to(self.device)
        rewards = torch.FloatTensor([e[2] for e in batch]).to(self.device)
        next_states = torch.FloatTensor([e[3] for e in batch]).to(self.device)
        dones = torch.BoolTensor([e[4] for e in batch]).to(self.device)
        
        # Current Q-values
        current_q_values = self.q_network(states).gather(1, actions.unsqueeze(1))
        
        # Target Q-values
        with torch.no_grad():
            next_q_values = self.target_network(next_states).max(1)[0]
            target_q_values = rewards + (0.99 * next_q_values * ~dones)
        
        # Calculate loss
        loss = nn.MSELoss()(current_q_values.squeeze(), target_q_values)
        
        # Update network
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        # Update exploration rate
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay
        
        self.training_step += 1
        
        return loss.item()
    
    def update_target_network(self):
        """Copy weights from main network to target network"""
        self.target_network.load_state_dict(self.q_network.state_dict())
    
    def get_action_explanation(self, state: np.ndarray, action: int) -> str:
        """Explain why agent chose this action"""
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            q_values = self.q_network(state_tensor).cpu().numpy()[0]
        
        server_names = ["AWS_Cloud_Fast", "AWS_Cloud_Standard", "Hospital_Edge_Fast", 
                       "Hospital_Edge_Standard", "Local_Workstation"]
        
        # Interpret state features
        task_priority = int(state[0] * 3)  # Denormalize priority
        is_emergency = state[3] > 0.5
        urgency = state[-1]  # Last feature is urgency
        
        explanation = f"DECISION REASONING:\n"
        explanation += f"Task Priority: {task_priority} ({'EMERGENCY' if is_emergency else 'ROUTINE'})\n"
        explanation += f"Time Urgency: {urgency:.2f}\n"
        explanation += f"Chosen Server: {server_names[action]}\n"
        explanation += f"Confidence Scores: {q_values}\n"
        
        if is_emergency and action <= 1:  # Cloud servers
            explanation += "LOGIC: Emergency task → chose fast cloud server"
        elif not is_emergency and action >= 3:  # Local servers
            explanation += "LOGIC: Routine task → chose cost-effective local server"
        else:
            explanation += "LOGIC: Balanced choice considering task requirements"
        
        return explanation
    
    def get_learning_stats(self) -> dict:
        """Get current learning statistics"""
        return {
            'episode_count': self.episode_count,
            'training_steps': self.training_step,
            'epsilon': self.epsilon,
            'memory_size': len(self.memory),
            'total_reward': self.total_reward,
            'avg_reward': self.total_reward / max(1, self.episode_count)
        }
    
    def save_model(self, filepath: str):
        """Save trained model"""
        torch.save({
            'q_network_state_dict': self.q_network.state_dict(),
            'target_network_state_dict': self.target_network.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'epsilon': self.epsilon,
            'episode_count': self.episode_count,
            'training_step': self.training_step
        }, filepath)
        print(f"Model saved to {filepath}")
    
    def load_model(self, filepath: str):
        """Load trained model"""
        checkpoint = torch.load(filepath, map_location=self.device)
        
        self.q_network.load_state_dict(checkpoint['q_network_state_dict'])
        self.target_network.load_state_dict(checkpoint['target_network_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.epsilon = checkpoint['epsilon']
        self.episode_count = checkpoint['episode_count']
        self.training_step = checkpoint['training_step']
        
        print(f"Model loaded from {filepath}")
    
    def episode_finished(self, episode_reward: float):
        """Called when episode ends"""
        self.total_reward += episode_reward
        self.episode_count += 1


# Simple test
if __name__ == "__main__":
    print("Testing DQN Agent")
    
    # Test agent creation
    state_size = 10  # Example state size
    action_size = 5   # 5 servers
    
    agent = DQNAgent(state_size, action_size, "TestAgent")
    
    # Test action selection
    test_state = np.random.random(state_size)
    action = agent.choose_action(test_state)
    print(f"Test action: {action}")
    
    # Test explanation
    explanation = agent.get_action_explanation(test_state, action)
    print(f"\n{explanation}")
    
    # Test memory and learning
    next_state = np.random.random(state_size)
    agent.remember(test_state, action, 10.0, next_state, False)
    
    # Add more experiences for testing
    for _ in range(100):
        s = np.random.random(state_size)
        a = random.randint(0, 4)
        r = random.uniform(-10, 50)
        ns = np.random.random(state_size)
        d = random.random() < 0.1
        agent.remember(s, a, r, ns, d)
    
    # Test learning
    loss = agent.replay()
    print(f"Training loss: {loss}")
    
    # Test stats
    stats = agent.get_learning_stats()
    print(f"Learning stats: {stats}")
    
    print("DQN Agent test complete!")