import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import json
import sys
import os
from datetime import datetime
import seaborn as sns

# Add src directory to path for imports
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.environment.healthcare_env import HealthcareEnvironment
from src.agents.dqn_agent import DQNAgent
from src.utils.logger import Logger
from src.utils.visualizer import Visualizer

class HealthcareAIEvaluator:
    def __init__(self, model_path=None):
        """Initialize the healthcare AI evaluation system"""
        print("📊 Initializing Healthcare AI Evaluation System...")
        
        self.env = HealthcareEnvironment()
        self.logger = Logger(log_dir="evaluation_logs")
        self.visualizer = Visualizer(self.logger)
        
        # Initialize agent
        self.agent = DQNAgent(state_size=12, action_size=5, learning_rate=0.001)
        
        # Load trained model if available
        if model_path and os.path.exists(model_path):
            print(f"Loading trained model from {model_path}")
            self.agent.load_model(model_path)
        else:
            print("No trained model found. Using random baseline for comparison.")
        
        self.evaluation_results = {}
        self.test_scenarios = self.create_test_scenarios()
    
    def create_test_scenarios(self):
        """Create comprehensive test scenarios"""
        scenarios = {
            'emergency_scenarios': [
                {'type': 'Heart Attack', 'priority': 1, 'size': 45.0, 'deadline': 2.0},
                {'type': 'Stroke', 'priority': 1, 'size': 38.0, 'deadline': 3.0},
                {'type': 'Cardiac Arrest', 'priority': 1, 'size': 52.0, 'deadline': 1.5},
                {'type': 'Respiratory Failure', 'priority': 1, 'size': 41.0, 'deadline': 2.5},
                {'type': 'Trauma', 'priority': 1, 'size': 67.0, 'deadline': 4.0},
            ],
            'routine_scenarios': [
                {'type': 'X-Ray Analysis', 'priority': 0, 'size': 15.0, 'deadline': 30.0},
                {'type': 'Blood Test', 'priority': 0, 'size': 8.0, 'deadline': 45.0},
                {'type': 'MRI Scan', 'priority': 0, 'size': 25.0, 'deadline': 60.0},
                {'type': 'Routine Checkup', 'priority': 0, 'size': 12.0, 'deadline': 120.0},
                {'type': 'Lab Results', 'priority': 0, 'size': 6.0, 'deadline': 180.0},
            ],
            'stress_scenarios': [
                {'type': 'Mass Casualty', 'priority': 1, 'size': 85.0, 'deadline': 1.0},
                {'type': 'Multiple Emergencies', 'priority': 1, 'size': 95.0, 'deadline': 2.0},
                {'type': 'System Overload', 'priority': 0, 'size': 150.0, 'deadline': 10.0},
            ]
        }
        return scenarios
    
    def get_state_representation(self, medical_case, server_status):
        """Convert medical case and server status to state vector"""
        state = np.zeros(12)
        
        # Medical case features
        state[0] = medical_case.get('priority', 0)
        state[1] = medical_case.get('size', 0) / 100.0
        state[2] = medical_case.get('deadline', 0) / 60.0
        state[3] = 1.0 if medical_case.get('type', '').lower() in ['heart attack', 'stroke'] else 0.0
        state[4] = len(medical_case.get('type', '')) / 20.0
        state[5] = medical_case.get('device_priority', 0.5)
        
        # Server status features
        for i in range(5):
            if i < len(server_status):
                state[6 + i] = server_status[i].get('load', 0.5)
            else:
                state[6 + i] = 1.0
        
        state[11] = np.sin(2 * np.pi * (medical_case.get('hour', 12) / 24.0))
        
        return state
    
    def evaluate_strategy(self, strategy_name, strategy_func, test_episodes=100):
        """Evaluate a specific strategy"""
        print(f"🧪 Testing {strategy_name}...")
        
        results = {
            'success_count': 0,
            'total_cost': 0,
            'total_reward': 0,
            'lives_saved': 0,
            'emergency_success': 0,
            'routine_success': 0,
            'emergency_count': 0,
            'routine_count': 0,
            'response_times': [],
            'costs_per_case': [],
            'scenario_results': {scenario: [] for scenario in self.test_scenarios.keys()}
        }
        
        for episode in range(test_episodes):
            # Test on different scenario types
            for scenario_type, scenarios in self.test_scenarios.items():
                for scenario in scenarios:
                    # Create medical case
                    medical_case = {
                        'type': scenario['type'],
                        'priority': scenario['priority'],
                        'size': scenario['size'],
                        'deadline': scenario['deadline'],
                        'patient_id': f"TEST-{episode}-{scenario_type}",
                        'timestamp': datetime.now(),
                        'device_id': f"TestDevice-{episode}",
                        'hour': np.random.randint(0, 24)
                    }
                    
                    # Generate server status
                    server_status = [
                        {'load': np.random.uniform(0.1, 0.9), 'available': True},
                        {'load': np.random.uniform(0.1, 0.8), 'available': True},
                        {'load': np.random.uniform(0.1, 0.8), 'available': True},
                        {'load': np.random.uniform(0.1, 0.7), 'available': True},
                        {'load': np.random.uniform(0.1, 0.7), 'available': True}
                    ]
                    
                    # Get action from strategy
                    action = strategy_func(medical_case, server_status)
                    
                    # Simulate execution
                    execution_result = self.simulate_execution(medical_case, action, server_status)
                    
                    # Update results
                    if execution_result['success']:
                        results['success_count'] += 1
                        if medical_case['priority'] == 1:
                            results['emergency_success'] += 1
                            results['lives_saved'] += 1
                        else:
                            results['routine_success'] += 1
                    
                    if medical_case['priority'] == 1:
                        results['emergency_count'] += 1
                    else:
                        results['routine_count'] += 1
                    
                    results['total_cost'] += execution_result['cost']
                    results['total_reward'] += execution_result['reward']
                    results['response_times'].append(execution_result['processing_time'])
                    results['costs_per_case'].append(execution_result['cost'])
                    
                    # Store scenario-specific results
                    results['scenario_results'][scenario_type].append({
                        'scenario': scenario['type'],
                        'success': execution_result['success'],
                        'time': execution_result['processing_time'],
                        'cost': execution_result['cost']
                    })
        
        # Calculate final metrics
        total_cases = results['emergency_count'] + results['routine_count']
        results['overall_success_rate'] = (results['success_count'] / total_cases * 100) if total_cases > 0 else 0
        results['emergency_success_rate'] = (results['emergency_success'] / results['emergency_count'] * 100) if results['emergency_count'] > 0 else 0
        results['routine_success_rate'] = (results['routine_success'] / results['routine_count'] * 100) if results['routine_count'] > 0 else 0
        results['avg_cost_per_case'] = results['total_cost'] / total_cases if total_cases > 0 else 0
        results['avg_response_time'] = np.mean(results['response_times']) if results['response_times'] else 0
        
        return results
    
    def simulate_execution(self, medical_case, action, server_status):
        """Simulate the execution of a decision"""
        server_names = ["AWS Cloud", "Hospital Edge 1", "Hospital Edge 2", "Local Computer 1", "Local Computer 2"]
        server_speeds = [1000, 300, 300, 80, 80]  # MB/s
        server_costs = [0.08, 0.02, 0.02, 0.005, 0.005]  # $/MB
        network_delays = [0.15, 0.05, 0.05, 0.01, 0.01]  # seconds
        
        # Ensure action is valid
        action = max(0, min(action, 4))
        
        server_load = server_status[action]['load']
        
        # Calculate processing time
        base_processing_time = medical_case['size'] / server_speeds[action]
        load_factor = 1 + (server_load * 0.5)
        network_delay = network_delays[action]
        total_time = base_processing_time * load_factor + network_delay
        
        # Calculate cost
        cost = medical_case['size'] * server_costs[action]
        
        # Determine success
        success = total_time <= medical_case['deadline']
        
        # Calculate reward
        if medical_case['priority'] == 1:  # Emergency
            if success:
                reward = 50 + (10 * max(0, medical_case['deadline'] - total_time))
            else:
                reward = -100
        else:  # Routine
            if success:
                reward = 15 - (cost * 2)
            else:
                reward = -20
        
        return {
            'server_name': server_names[action],
            'processing_time': total_time,
            'cost': cost,
            'success': success,
            'reward': reward
        }
    
    def run_comprehensive_evaluation(self):
        """Run comprehensive evaluation of different strategies"""
        print("🏆 Running Comprehensive Strategy Evaluation...")
        
        strategies = {
            'Random Assignment': lambda case, servers: np.random.randint(0, 5),
            'Always Cheapest': lambda case, servers: 4,  # Always local
            'Always Fastest': lambda case, servers: 0,   # Always AWS
            'Load Balancing': lambda case, servers: np.argmin([s['load'] for s in servers]),
            'Priority Based': self.priority_based_strategy,
            'Our AI System': self.ai_strategy
        }
        
        results = {}
        for strategy_name, strategy_func in strategies.items():
            results[strategy_name] = self.evaluate_strategy(strategy_name, strategy_func)
        
        self.evaluation_results = results
        return results
    
    def priority_based_strategy(self, medical_case, server_status):
        """Simple priority-based strategy for comparison"""
        if medical_case['priority'] == 1:  # Emergency
            # Use fastest available server
            return 0 if server_status[0]['load'] < 0.9 else 1
        else:  # Routine
            # Use cheapest available server
            return 4 if server_status[4]['load'] < 0.8 else 3
    
    def ai_strategy(self, medical_case, server_status):
        """Our trained AI strategy"""
        state = self.get_state_representation(medical_case, server_status)
        return self.agent.choose_action(state, training=False)
    
    def generate_evaluation_report(self):
        """Generate comprehensive evaluation report"""
        print("📋 Generating Evaluation Report...")
        
        if not self.evaluation_results:
            print("No evaluation results available. Run evaluation first.")
            return
        
        # Create comparison table
        comparison_data = []
        for strategy_name, results in self.evaluation_results.items():
            comparison_data.append({
                'Strategy': strategy_name,
                'Overall Success Rate (%)': f"{results['overall_success_rate']:.1f}",
                'Emergency Success Rate (%)': f"{results['emergency_success_rate']:.1f}",
                'Lives Saved': results['lives_saved'],
                'Avg Cost per Case ($)': f"{results['avg_cost_per_case']:.2f}",
                'Avg Response Time (s)': f"{results['avg_response_time']:.2f}",
                'Total Reward': f"{results['total_reward']:.0f}"
            })
        
        df = pd.DataFrame(comparison_data)
        print("\n" + "="*100)
        print("🏆 STRATEGY COMPARISON RESULTS")
        print("="*100)
        print(df.to_string(index=False))
        print("="*100)
        
        # Save to CSV
        os.makedirs("evaluation_results", exist_ok=True)
        df.to_csv("evaluation_results/strategy_comparison.csv", index=False)
        
        # Generate detailed analysis
        self.generate_detailed_analysis()
        
        # Create visualizations
        self.create_evaluation_visualizations()
    
    def generate_detailed_analysis(self):
        """Generate detailed analysis of results"""
        print("\n🔍 DETAILED ANALYSIS:")
        print("-" * 50)
        
        if 'Our AI System' in self.evaluation_results:
            ai_results = self.evaluation_results['Our AI System']
            
            print(f"Our AI System Performance:")
            print(f"• Overall Success Rate: {ai_results['overall_success_rate']:.1f}%")
            print(f"• Emergency Success Rate: {ai_results['emergency_success_rate']:.1f}%")
            print(f"• Lives Saved: {ai_results['lives_saved']}")
            print(f"• Cost Efficiency: ${ai_results['avg_cost_per_case']:.2f} per case")
            print(f"• Response Time: {ai_results['avg_response_time']:.2f} seconds average")
            
            # Compare with best baseline
            best_baseline = None
            best_score = 0
            
            for name, results in self.evaluation_results.items():
                if name != 'Our AI System':
                    score = results['overall_success_rate'] + (results['lives_saved'] * 2)
                    if score > best_score:
                        best_score = score
                        best_baseline = name
            
            if best_baseline:
                baseline_results = self.evaluation_results[best_baseline]
                print(f"\nComparison with best baseline ({best_baseline}):")
                
                success_improvement = ai_results['overall_success_rate'] - baseline_results['overall_success_rate']
                cost_difference = ai_results['avg_cost_per_case'] - baseline_results['avg_cost_per_case']
                lives_difference = ai_results['lives_saved'] - baseline_results['lives_saved']
                
                print(f"• Success Rate: {'+' if success_improvement > 0 else ''}{success_improvement:.1f}% difference")
                print(f"• Cost: {'+$' if cost_difference > 0 else '-$'}{abs(cost_difference):.2f} per case")
                print(f"• Lives Saved: {'+' if lives_difference > 0 else ''}{lives_difference} more lives")
        
        # Scenario-specific analysis
        print(f"\n📊 SCENARIO-SPECIFIC PERFORMANCE:")
        for scenario_type in self.test_scenarios.keys():
            print(f"\n{scenario_type.replace('_', ' ').title()}:")
            
            if 'Our AI System' in self.evaluation_results:
                scenario_results = self.evaluation_results['Our AI System']['scenario_results'][scenario_type]
                success_rate = (sum(1 for r in scenario_results if r['success']) / len(scenario_results) * 100) if scenario_results else 0
                avg_time = np.mean([r['time'] for r in scenario_results]) if scenario_results else 0
                avg_cost = np.mean([r['cost'] for r in scenario_results]) if scenario_results else 0
                
                print(f"  Success Rate: {success_rate:.1f}%")
                print(f"  Avg Response Time: {avg_time:.2f}s")
                print(f"  Avg Cost: ${avg_cost:.2f}")
    
    def create_evaluation_visualizations(self):
        """Create evaluation visualization charts"""
        print("🎨 Creating Evaluation Visualizations...")
        
        if not self.evaluation_results:
            return
        
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle('🏆 Healthcare AI System - Evaluation Results', fontsize=16, fontweight='bold')
        
        strategies = list(self.evaluation_results.keys())
        
        # 1. Overall Success Rates
        success_rates = [self.evaluation_results[s]['overall_success_rate'] for s in strategies]
        axes[0, 0].bar(strategies, success_rates, color='skyblue', alpha=0.8)
        axes[0, 0].set_title('Overall Success Rate (%)')
        axes[0, 0].set_ylabel('Success Rate (%)')
        axes[0, 0].tick_params(axis='x', rotation=45)
        
        # 2. Emergency Success Rates
        emergency_rates = [self.evaluation_results[s]['emergency_success_rate'] for s in strategies]
        axes[0, 1].bar(strategies, emergency_rates, color='lightcoral', alpha=0.8)
        axes[0, 1].set_title('Emergency Success Rate (%)')
        axes[0, 1].set_ylabel('Success Rate (%)')
        axes[0, 1].tick_params(axis='x', rotation=45)
        
        # 3. Lives Saved
        lives_saved = [self.evaluation_results[s]['lives_saved'] for s in strategies]
        axes[0, 2].bar(strategies, lives_saved, color='lightgreen', alpha=0.8)
        axes[0, 2].set_title('Lives Saved')
        axes[0, 2].set_ylabel('Number of Lives')
        axes[0, 2].tick_params(axis='x', rotation=45)
        
        # 4. Average Cost per Case
        avg_costs = [self.evaluation_results[s]['avg_cost_per_case'] for s in strategies]
        axes[1, 0].bar(strategies, avg_costs, color='gold', alpha=0.8)
        axes[1, 0].set_title('Average Cost per Case ($)')
        axes[1, 0].set_ylabel('Cost ($)')
        axes[1, 0].tick_params(axis='x', rotation=45)
        
        # 5. Average Response Time
        response_times = [self.evaluation_results[s]['avg_response_time'] for s in strategies]
        axes[1, 1].bar(strategies, response_times, color='mediumpurple', alpha=0.8)
        axes[1, 1].set_title('Average Response Time (s)')
        axes[1, 1].set_ylabel('Time (seconds)')
        axes[1, 1].tick_params(axis='x', rotation=45)
        
        # 6. Total Reward
        total_rewards = [self.evaluation_results[s]['total_reward'] for s in strategies]
        axes[1, 2].bar(strategies, total_rewards, color='orange', alpha=0.8)
        axes[1, 2].set_title('Total Reward Score')
        axes[1, 2].set_ylabel('Reward Points')
        axes[1, 2].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        plt.savefig('evaluation_results/evaluation_comparison.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # Create additional detailed charts
        self.create_scenario_performance_chart()
    
    def create_scenario_performance_chart(self):
        """Create scenario-specific performance chart"""
        if 'Our AI System' not in self.evaluation_results:
            return
        
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        fig.suptitle('📊 AI System Performance by Scenario Type', fontsize=14, fontweight='bold')
        
        scenario_types = list(self.test_scenarios.keys())
        ai_results = self.evaluation_results['Our AI System']
        
        for i, scenario_type in enumerate(scenario_types):
            scenario_results = ai_results['scenario_results'][scenario_type]
            
            if scenario_results:
                success_rate = (sum(1 for r in scenario_results if r['success']) / len(scenario_results) * 100)
                avg_time = np.mean([r['time'] for r in scenario_results])
                avg_cost = np.mean([r['cost'] for r in scenario_results])
                
                # Create metrics for this scenario
                metrics = ['Success Rate (%)', 'Avg Time (s)', 'Avg Cost ($)']
                values = [success_rate, avg_time, avg_cost]
                
                axes[i].bar(metrics, values, color=['green', 'blue', 'red'], alpha=0.7)
                axes[i].set_title(f'{scenario_type.replace("_", " ").title()}')
                
                # Add value labels
                for j, v in enumerate(values):
                    axes[i].text(j, v + v*0.05, f'{v:.1f}', ha='center', va='bottom', fontweight='bold')
        
        plt.tight_layout()
        plt.savefig('evaluation_results/scenario_performance.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def save_evaluation_results(self):
        """Save evaluation results to files"""
        print("💾 Saving Evaluation Results...")
        
        os.makedirs("evaluation_results", exist_ok=True)
        
        # Save detailed results as JSON
        with open("evaluation_results/detailed_results.json", 'w') as f:
            # Convert numpy types to Python types for JSON serialization
            serializable_results = {}
            for strategy, results in self.evaluation_results.items():
                serializable_results[strategy] = {}
                for key, value in results.items():
                    if key == 'scenario_results':
                        serializable_results[strategy][key] = value
                    elif isinstance(value, (list, np.ndarray)):
                        serializable_results[strategy][key] = [float(x) if isinstance(x, (np.integer, np.floating)) else x for x in value]
                    elif isinstance(value, (np.integer, np.floating)):
                        serializable_results[strategy][key] = float(value)
                    else:
                        serializable_results[strategy][key] = value
            
            json.dump(serializable_results, f, indent=2)
        
        print("✅ Evaluation Results Saved Successfully!")

def main():
    """Main evaluation function"""
    print("📊 Healthcare AI System - Model Evaluation")
    print("=" * 50)
    
    # Check for trained model
    model_path = "models/final_healthcare_ai.pth"
    if not os.path.exists(model_path):
        model_path = "models/best_healthcare_ai.pth"
        if not os.path.exists(model_path):
            model_path = None
            print("⚠️  No trained model found. Will use random baseline for comparison.")
    
    # Create evaluator
    evaluator = HealthcareAIEvaluator(model_path)
    
    try:
        # Run evaluation
        print("Starting comprehensive evaluation...")
        results = evaluator.run_comprehensive_evaluation()
        
        # Generate report
        evaluator.generate_evaluation_report()
        
        # Save results
        evaluator.save_evaluation_results()
        
        print("\n🎉 Evaluation Process Completed Successfully!")
        print("📁 Check the 'evaluation_results/' directory for detailed results and visualizations.")
        
    except Exception as e:
        print(f"\n❌ Error during evaluation: {e}")

if __name__ == "__main__":
    main()