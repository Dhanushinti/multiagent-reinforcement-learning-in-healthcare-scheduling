import numpy as np
import matplotlib.pyplot as plt
import sys
import os
from tqdm import tqdm
import json

# Add src directory to path for imports
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.environment.healthcare_env import HealthcareEnvironment
from src.agents.dqn_agent import DQNAgent
from src.agents.multi_agents import MultiAgentSystem
from src.utils.logger import Logger
from src.utils.visualizer import Visualizer

class HealthcareAITrainer:
    def __init__(self):
        """Initialize the healthcare AI training system"""
        print("🏥 Initializing Healthcare AI Training System...")
        
        self.env = HealthcareEnvironment()
        self.state_size = 12  # Medical situation features
        self.action_size = 5  # Number of servers
        
        # Initialize single agent
        self.agent = DQNAgent(
            state_size=self.state_size,
            action_size=self.action_size,
            learning_rate=0.001
        )
        
        # Initialize multi-agent system
        self.multi_agent_system = MultiAgentSystem()
        
        self.logger = Logger(log_dir="training_logs")
        self.visualizer = Visualizer(self.logger)
        
        # Training parameters
        self.episodes = 1000
        self.max_steps_per_episode = 100
        self.training_history = []
        
        # Performance tracking
        self.episode_rewards = []
        self.episode_success_rates = []
        self.episode_costs = []
        self.episode_lives_saved = []
    
    def get_state_representation(self, medical_case, server_status):
        """Convert medical case and server status to state vector"""
        state = np.zeros(self.state_size)
        
        # Medical case features (6 features)
        state[0] = medical_case.get('priority', 0)  # 0 or 1
        state[1] = medical_case.get('size', 0) / 100.0  # Normalized size
        state[2] = medical_case.get('deadline', 0) / 60.0  # Normalized deadline
        state[3] = 1.0 if medical_case.get('type', '').lower() in ['heart attack', 'stroke'] else 0.0
        state[4] = len(medical_case.get('type', '')) / 20.0  # Normalized type length
        state[5] = medical_case.get('device_priority', 0.5)  # Device priority
        
        # Server status features (5 features - one per server)
        for i in range(5):
            if i < len(server_status):
                state[6 + i] = server_status[i].get('load', 0.5)  # Server load
            else:
                state[6 + i] = 1.0  # Server unavailable
        
        # Time-based feature
        state[11] = np.sin(2 * np.pi * (medical_case.get('hour', 12) / 24.0))  # Time of day
        
        return state
    
    def train_single_agent(self):
        """Train single DQN agent"""
        print(f"🚀 Starting Single Agent Training for {self.episodes} episodes...")
        
        best_reward = -np.inf
        
        for episode in tqdm(range(self.episodes), desc="Training Episodes"):
            state = self.env.reset()
            episode_reward = 0
            episode_successes = 0
            episode_cost = 0
            lives_saved = 0
            
            for step in range(self.max_steps_per_episode):
                # Convert environment state to agent state
                medical_case, server_status = self.env.get_current_situation()
                agent_state = self.get_state_representation(medical_case, server_status)
                
                # Agent chooses action
                action = self.agent.choose_action(agent_state)
                
                # Execute action in environment
                next_state, reward, done, info = self.env.step(action)
                
                # Convert next state
                if not done:
                    next_medical_case, next_server_status = self.env.get_current_situation()
                    next_agent_state = self.get_state_representation(next_medical_case, next_server_status)
                else:
                    next_agent_state = np.zeros(self.state_size)
                
                # Store experience and learn
                self.agent.remember(agent_state, action, reward, next_agent_state, done)
                self.agent.replay()
                
                # Track performance
                episode_reward += reward
                episode_cost += info.get('cost', 0)
                
                if info.get('success', False):
                    episode_successes += 1
                    if medical_case.get('priority', 0) == 1:  # Emergency
                        lives_saved += 1
                
                if done:
                    break
            
            # Update exploration rate
            self.agent.update_exploration()
            
            # Track episode performance
            success_rate = (episode_successes / self.max_steps_per_episode) * 100
            self.episode_rewards.append(episode_reward)
            self.episode_success_rates.append(success_rate)
            self.episode_costs.append(episode_cost)
            self.episode_lives_saved.append(lives_saved)
            
            # Log training progress
            episode_data = {
                'episode': episode + 1,
                'total_reward': episode_reward,
                'success_rate': success_rate,
                'cost': episode_cost,
                'lives_saved': lives_saved,
                'exploration_rate': self.agent.epsilon,
                'avg_reward': np.mean(self.episode_rewards[-100:]),  # Last 100 episodes
                'loss': self.agent.get_last_loss()
            }
            self.training_history.append(episode_data)
            
            # Save best model
            if episode_reward > best_reward:
                best_reward = episode_reward
                self.agent.save_model(f"models/best_healthcare_ai_episode_{episode+1}.pth")
            
            # Print progress every 100 episodes
            if (episode + 1) % 100 == 0:
                avg_reward = np.mean(self.episode_rewards[-100:])
                avg_success = np.mean(self.episode_success_rates[-100:])
                avg_lives = np.mean(self.episode_lives_saved[-100:])
                
                print(f"\nEpisode {episode + 1}/{self.episodes}")
                print(f"Average Reward (last 100): {avg_reward:.2f}")
                print(f"Average Success Rate: {avg_success:.1f}%")
                print(f"Average Lives Saved: {avg_lives:.1f}")
                print(f"Exploration Rate: {self.agent.epsilon:.3f}")
        
        print("✅ Single Agent Training Completed!")
        return self.training_history
    
    def train_multi_agent(self):
        """Train multi-agent system"""
        print(f"🤖 Starting Multi-Agent Training for {self.episodes} episodes...")
        
        for episode in tqdm(range(self.episodes), desc="Multi-Agent Training"):
            state = self.env.reset()
            episode_rewards = {'emergency': 0, 'efficiency': 0, 'budget': 0}
            
            for step in range(self.max_steps_per_episode):
                medical_case, server_status = self.env.get_current_situation()
                agent_state = self.get_state_representation(medical_case, server_status)
                
                # Multi-agent decision
                action = self.multi_agent_system.team_decision(agent_state, medical_case)
                
                # Execute action
                next_state, reward, done, info = self.env.step(action)
                
                # Train individual agents
                self.multi_agent_system.train_agents(agent_state, action, reward, done)
                
                # Track rewards for each specialist
                if medical_case.get('priority', 0) == 1:
                    episode_rewards['emergency'] += reward
                episode_rewards['efficiency'] += reward * 0.5
                episode_rewards['budget'] += -info.get('cost', 0) * 10
                
                if done:
                    break
            
            # Update exploration rates
            self.multi_agent_system.update_exploration()
        
        print("✅ Multi-Agent Training Completed!")
    
    def evaluate_performance(self):
        """Evaluate trained model performance"""
        print("📊 Evaluating Model Performance...")
        
        # Test scenarios
        test_episodes = 100
        test_results = {
            'random': {'success': 0, 'cost': 0, 'lives': 0},
            'always_fast': {'success': 0, 'cost': 0, 'lives': 0},
            'always_cheap': {'success': 0, 'cost': 0, 'lives': 0},
            'our_ai': {'success': 0, 'cost': 0, 'lives': 0}
        }
        
        for strategy in test_results.keys():
            print(f"Testing {strategy.replace('_', ' ').title()} Strategy...")
            
            for episode in range(test_episodes):
                state = self.env.reset()
                episode_success = 0
                episode_cost = 0
                episode_lives = 0
                
                for step in range(self.max_steps_per_episode):
                    medical_case, server_status = self.env.get_current_situation()
                    
                    if strategy == 'random':
                        action = np.random.randint(0, self.action_size)
                    elif strategy == 'always_fast':
                        action = 0  # Always AWS (fastest)
                    elif strategy == 'always_cheap':
                        action = 4  # Always local (cheapest)
                    else:  # our_ai
                        agent_state = self.get_state_representation(medical_case, server_status)
                        action = self.agent.choose_action(agent_state, training=False)
                    
                    next_state, reward, done, info = self.env.step(action)
                    
                    episode_cost += info.get('cost', 0)
                    if info.get('success', False):
                        episode_success += 1
                        if medical_case.get('priority', 0) == 1:
                            episode_lives += 1
                    
                    if done:
                        break
                
                test_results[strategy]['success'] += episode_success
                test_results[strategy]['cost'] += episode_cost
                test_results[strategy]['lives'] += episode_lives
        
        # Calculate averages and print results
        print("\n🏆 PERFORMANCE COMPARISON:")
        print("-" * 60)
        for strategy, results in test_results.items():
            success_rate = (results['success'] / (test_episodes * self.max_steps_per_episode)) * 100
            avg_cost = results['cost'] / test_episodes
            avg_lives = results['lives'] / test_episodes
            
            print(f"{strategy.replace('_', ' ').title():15}: "
                  f"{success_rate:5.1f}% success | "
                  f"${avg_cost:6.2f} avg cost | "
                  f"{avg_lives:4.1f} avg lives saved")
        
        return test_results
    
    def save_training_results(self):
        """Save all training results"""
        print("💾 Saving Training Results...")
        
        # Create models directory
        os.makedirs("models", exist_ok=True)
        os.makedirs("results", exist_ok=True)
        
        # Save final model
        self.agent.save_model("models/final_healthcare_ai.pth")
        
        # Save training history
        with open("results/training_history.json", 'w') as f:
            json.dump(self.training_history, f, indent=2)
        
        # Save performance metrics
        performance_data = {
            'episode_rewards': self.episode_rewards,
            'episode_success_rates': self.episode_success_rates,
            'episode_costs': self.episode_costs,
            'episode_lives_saved': self.episode_lives_saved,
            'final_exploration_rate': self.agent.epsilon
        }
        
        with open("results/performance_metrics.json", 'w') as f:
            json.dump(performance_data, f, indent=2)
        
        print("✅ Training Results Saved Successfully!")
    
    def generate_training_visualizations(self):
        """Generate training visualization charts"""
        print("🎨 Generating Training Visualizations...")
        self.visualizer.create_training_report(self.training_history)
        self.visualizer.save_all_visualizations(self.training_history)

def main():
    """Main training function"""
    print("🏥 Healthcare AI Training System")
    print("=" * 50)
    
    # Create trainer
    trainer = HealthcareAITrainer()
    
    try:
        # Train the model
        print("Starting training process...")
        training_history = trainer.train_single_agent()
        
        # Optional: Train multi-agent system
        multi_agent_choice = input("\nTrain multi-agent system? (y/n): ").lower().strip()
        if multi_agent_choice == 'y':
            trainer.train_multi_agent()
        
        # Evaluate performance
        evaluation_choice = input("\nEvaluate performance against baselines? (y/n): ").lower().strip()
        if evaluation_choice == 'y':
            trainer.evaluate_performance()
        
        # Save results
        trainer.save_training_results()
        
        # Generate visualizations
        viz_choice = input("\nGenerate training visualizations? (y/n): ").lower().strip()
        if viz_choice == 'y':
            trainer.generate_training_visualizations()
        
        print("\n🎉 Training Process Completed Successfully!")
        print("📁 Check the following directories for results:")
        print("   • models/ - Trained AI models")
        print("   • results/ - Training data and metrics")
        print("   • visualizations/ - Performance charts")
        print("   • training_logs/ - Detailed training logs")
        
    except KeyboardInterrupt:
        print("\n⏹️ Training interrupted by user.")
        print("Saving partial results...")
        trainer.save_training_results()
    except Exception as e:
        print(f"\n❌ Error during training: {e}")
        print("Attempting to save partial results...")
        try:
            trainer.save_training_results()
        except:
            print("Could not save partial results.")

if __name__ == "__main__":
    main()