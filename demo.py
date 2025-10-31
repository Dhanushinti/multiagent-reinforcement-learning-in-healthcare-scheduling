import time
import random
import numpy as np
from datetime import datetime
from typing import Dict, Any
import sys
import os

# Add src directory to path for imports
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.environment.healthcare_env import HealthcareEnvironment
from src.agents.dqn_agent import DQNAgent
from src.agents.multi_agents import MultiAgentSystem
from src.utils.logger import Logger
from src.utils.visualizer import Visualizer

class HealthcareAIDemo:
    def __init__(self, use_trained_model=False):
        """
        Initialize the healthcare AI demonstration system
        
        Args:
            use_trained_model: Whether to use a pre-trained model or random decisions
        """
        print("🏥 Initializing Healthcare AI Demonstration System...")
        
        self.env = HealthcareEnvironment()
        self.logger = Logger()
        self.visualizer = Visualizer(self.logger)
        
        # Initialize AI agents
        if use_trained_model:
            print("Loading trained AI model...")
            self.agent = DQNAgent(state_size=12, action_size=5, learning_rate=0.001)
            # In real implementation, you would load pre-trained weights here
            # self.agent.load_model("trained_models/healthcare_ai.pth")
        else:
            print("Using demonstration mode with simulated AI decisions...")
            self.agent = None
        
        self.multi_agent_system = MultiAgentSystem()
        self.demo_running = True
        self.emergency_types = [
            "Heart Attack", "Stroke", "Cardiac Arrest", "Respiratory Failure",
            "Trauma", "Sepsis", "Pulmonary Embolism", "Diabetic Emergency"
        ]
        self.routine_types = [
            "X-Ray Analysis", "Blood Test", "MRI Scan", "Routine Checkup",
            "Lab Results", "CT Scan", "Ultrasound", "ECG Analysis"
        ]
    
    def generate_emergency(self) -> Dict[str, Any]:
        """Generate a realistic medical emergency scenario"""
        is_emergency = random.random() < 0.3  # 30% chance of emergency
        
        if is_emergency:
            emergency_type = random.choice(self.emergency_types)
            priority = 1  # High priority
            deadline = random.uniform(1.0, 5.0)  # 1-5 seconds
            data_size = random.uniform(20.0, 100.0)  # Large data for emergencies
            patient_name = f"Emergency-{random.randint(1000, 9999)}"
        else:
            emergency_type = random.choice(self.routine_types)
            priority = 0  # Normal priority
            deadline = random.uniform(10.0, 60.0)  # 10-60 seconds
            data_size = random.uniform(5.0, 50.0)  # Smaller data for routine
            patient_name = f"Patient-{random.randint(1000, 9999)}"
        
        return {
            "type": emergency_type,
            "priority": priority,
            "deadline": deadline,
            "size": data_size,
            "patient_id": patient_name,
            "timestamp": datetime.now(),
            "device_id": f"Device_{random.randint(1, 20)}"
        }
    
    def simulate_ai_decision(self, medical_case: Dict[str, Any]) -> Dict[str, Any]:
        """Simulate AI decision-making process"""
        # Get current server loads (simulated)
        server_loads = [
            random.uniform(0.1, 0.9),  # AWS load
            random.uniform(0.1, 0.8),  # Edge server 1
            random.uniform(0.1, 0.8),  # Edge server 2
            random.uniform(0.1, 0.7),  # Local computer 1
            random.uniform(0.1, 0.7)   # Local computer 2
        ]
        
        # Simple decision logic for demo (in real implementation, this would be the trained neural network)
        if medical_case["priority"] == 1:  # Emergency
            if server_loads[0] < 0.8:  # AWS not overloaded
                chosen_server = 0  # AWS Cloud
                reasoning = "Emergency case: prioritizing speed over cost using AWS cloud"
            elif min(server_loads[1:3]) < 0.7:  # Edge servers available
                chosen_server = 1 if server_loads[1] < server_loads[2] else 2
                reasoning = "Emergency case: AWS overloaded, using hospital edge server"
            else:
                chosen_server = np.argmin(server_loads[3:]) + 3  # Best local server
                reasoning = "Emergency case: cloud servers overloaded, using local server"
        else:  # Routine
            # For routine cases, prefer cost-effective options
            if min(server_loads[3:]) < 0.6:  # Local servers available
                chosen_server = np.argmin(server_loads[3:]) + 3
                reasoning = "Routine case: using cost-effective local server"
            elif min(server_loads[1:3]) < 0.7:  # Edge servers available
                chosen_server = 1 if server_loads[1] < server_loads[2] else 2
                reasoning = "Routine case: local servers busy, using hospital edge server"
            else:
                chosen_server = 0  # AWS as last resort
                reasoning = "Routine case: all local/edge servers busy, using AWS cloud"
        
        return {
            "server_id": chosen_server,
            "server_loads": server_loads,
            "reasoning": reasoning,
            "confidence": random.uniform(0.7, 0.95)
        }
    
    def execute_decision(self, medical_case: Dict[str, Any], decision: Dict[str, Any]) -> Dict[str, Any]:
        """Simulate the execution of the AI's decision"""
        server_names = ["AWS Cloud", "Hospital Edge 1", "Hospital Edge 2", "Local Computer 1", "Local Computer 2"]
        server_speeds = [1000, 300, 300, 80, 80]  # MB/s
        server_costs = [0.08, 0.02, 0.02, 0.005, 0.005]  # $/MB
        network_delays = [0.15, 0.05, 0.05, 0.01, 0.01]  # seconds
        
        chosen_server = decision["server_id"]
        server_load = decision["server_loads"][chosen_server]
        
        # Calculate processing time
        base_processing_time = medical_case["size"] / server_speeds[chosen_server]
        load_factor = 1 + (server_load * 0.5)  # Load increases processing time
        network_delay = network_delays[chosen_server]
        total_time = base_processing_time * load_factor + network_delay
        
        # Calculate cost
        cost = medical_case["size"] * server_costs[chosen_server]
        
        # Determine success
        success = total_time <= medical_case["deadline"]
        
        # Calculate reward
        if medical_case["priority"] == 1:  # Emergency
            if success:
                reward = 50 + (10 * (medical_case["deadline"] - total_time))  # Bonus for speed
            else:
                reward = -100  # Heavy penalty for emergency failure
        else:  # Routine
            if success:
                reward = 15 - (cost * 2)  # Reward efficiency
            else:
                reward = -20  # Mild penalty for routine failure
        
        return {
            "server_name": server_names[chosen_server],
            "processing_time": total_time,
            "cost": cost,
            "success": success,
            "reward": reward,
            "outcome_type": "LIFE_SAVED" if success and medical_case["priority"] == 1 else 
                           "SUCCESS" if success else "DELAYED_TREATMENT"
        }
    
    def print_demo_header(self):
        """Print demonstration header"""
        print("\n" + "="*80)
        print("🏥 HEALTHCARE AI SYSTEM - LIVE DEMONSTRATION")
        print("="*80)
        print("This demonstration shows how our AI system makes real-time decisions")
        print("for medical emergencies and routine procedures in a hospital setting.")
        print("="*80)
    
    def run_interactive_demo(self, num_cases=10):
        """Run interactive demonstration"""
        self.print_demo_header()
        
        print(f"\n🚀 Starting demonstration with {num_cases} medical cases...")
        print("Press Ctrl+C to stop the demonstration early.\n")
        
        try:
            for case_num in range(1, num_cases + 1):
                print(f"\n{'='*20} CASE #{case_num} {'='*20}")
                
                # Generate medical emergency
                medical_case = self.generate_emergency()
                
                print(f"⏰ TIMESTAMP: {medical_case['timestamp'].strftime('%H:%M:%S')}")
                print(f"🏥 DEVICE: {medical_case['device_id']}")
                print(f"🆔 PATIENT: {medical_case['patient_id']}")
                print(f"🚨 CONDITION: {medical_case['type']}")
                print(f"📊 PRIORITY: {'🔴 EMERGENCY' if medical_case['priority'] == 1 else '🟢 ROUTINE'}")
                print(f"💾 DATA SIZE: {medical_case['size']:.1f} MB")
                print(f"⏱️  DEADLINE: {medical_case['deadline']:.1f} seconds")
                
                # AI makes decision
                print(f"\n🤖 AI ANALYZING SITUATION...")
                time.sleep(1)  # Simulate thinking time
                
                decision = self.simulate_ai_decision(medical_case)
                
                print(f"🧠 AI DECISION: {['AWS Cloud', 'Hospital Edge 1', 'Hospital Edge 2', 'Local Computer 1', 'Local Computer 2'][decision['server_id']]}")
                print(f"💭 REASONING: {decision['reasoning']}")
                print(f"📈 CONFIDENCE: {decision['confidence']:.1%}")
                
                # Execute decision
                print(f"\n⚙️  EXECUTING DECISION...")
                time.sleep(1)  # Simulate processing time
                
                result = self.execute_decision(medical_case, decision)
                
                # Show results
                print(f"\n📋 RESULTS:")
                print(f"🖥️  SERVER USED: {result['server_name']}")
                print(f"⏱️  PROCESSING TIME: {result['processing_time']:.3f} seconds")
                print(f"💰 COST: ${result['cost']:.2f}")
                
                if result["success"]:
                    print(f"✅ OUTCOME: {result['outcome_type']}")
                    print(f"🎯 REWARD: +{result['reward']:.0f} points")
                else:
                    print(f"❌ OUTCOME: DEADLINE MISSED ({result['processing_time']:.1f}s > {medical_case['deadline']:.1f}s)")
                    print(f"⚠️  PENALTY: {result['reward']:.0f} points")
                
                # Log the decision
                self.logger.log_decision(medical_case, result)
                
                # Wait before next case
                if case_num < num_cases:
                    print(f"\n⏳ Next case in 3 seconds...")
                    time.sleep(3)
        
        except KeyboardInterrupt:
            print(f"\n\n⏹️  Demonstration stopped by user after {case_num} cases.")
        
        # Show summary
        self.show_demo_summary()
    
    def show_demo_summary(self):
        """Show demonstration summary"""
        print(f"\n{'='*60}")
        print("📊 DEMONSTRATION SUMMARY")
        print(f"{'='*60}")
        
        stats = self.logger.daily_stats
        print(f"Total Cases Processed: {stats['total_cases']}")
        print(f"Emergency Cases: {stats['emergency_cases']}")
        print(f"Routine Cases: {stats['routine_cases']}")
        print(f"Lives Saved: {stats['lives_saved']}")
        print(f"Successful Treatments: {stats['successful_treatments']}")
        print(f"Failed Treatments: {stats['failed_treatments']}")
        
        if stats['total_cases'] > 0:
            success_rate = (stats['successful_treatments'] / stats['total_cases']) * 100
            print(f"Overall Success Rate: {success_rate:.1f}%")
            print(f"Total Cost: ${stats['total_cost']:.2f}")
            print(f"Average Cost per Case: ${stats['total_cost'] / stats['total_cases']:.2f}")
        
        print(f"\nServer Usage:")
        for server, count in stats['server_usage'].items():
            percentage = (count / stats['total_cases'] * 100) if stats['total_cases'] > 0 else 0
            print(f"  {server}: {count} cases ({percentage:.1f}%)")
        
        print(f"{'='*60}")
    
    def run_continuous_demo(self):
        """Run continuous demonstration mode"""
        self.print_demo_header()
        print("\n🔄 CONTINUOUS DEMONSTRATION MODE")
        print("Generating medical cases every 5 seconds...")
        print("Press Ctrl+C to stop.\n")
        
        case_num = 0
        try:
            while self.demo_running:
                case_num += 1
                medical_case = self.generate_emergency()
                decision = self.simulate_ai_decision(medical_case)
                result = self.execute_decision(medical_case, decision)
                
                # Quick summary display
                status = "✅" if result["success"] else "❌"
                priority_icon = "🔴" if medical_case["priority"] == 1 else "🟢"
                
                print(f"[{datetime.now().strftime('%H:%M:%S')}] Case #{case_num} {status} "
                      f"{priority_icon} {medical_case['type']} → {result['server_name']} "
                      f"({result['processing_time']:.2f}s, ${result['cost']:.2f})")
                
                self.logger.log_decision(medical_case, result)
                
                time.sleep(5)  # Wait 5 seconds between cases
        
        except KeyboardInterrupt:
            print(f"\n⏹️  Continuous demo stopped after {case_num} cases.")
            self.show_demo_summary()
    
    def run_presentation_mode(self):
        """Run presentation mode for hospital administrators"""
        self.print_demo_header()
        print("\n👥 PRESENTATION MODE FOR HOSPITAL ADMINISTRATORS")
        print("Demonstrating key capabilities and benefits...\n")
        
        # Simulate different scenarios
        scenarios = [
            {"name": "Critical Heart Attack", "priority": 1, "type": "Heart Attack", "size": 45.0},
            {"name": "Routine X-Ray", "priority": 0, "type": "X-Ray Analysis", "size": 15.0},
            {"name": "Mass Casualty Event", "priority": 1, "type": "Multiple Trauma", "size": 80.0},
            {"name": "Lab Results Processing", "priority": 0, "type": "Blood Test", "size": 8.0}
        ]
        
        for i, scenario in enumerate(scenarios, 1):
            print(f"\n📋 SCENARIO {i}: {scenario['name']}")
            print("-" * 40)
            
            # Create medical case
            medical_case = {
                "type": scenario["type"],
                "priority": scenario["priority"],
                "size": scenario["size"],
                "deadline": 2.0 if scenario["priority"] == 1 else 30.0,
                "patient_id": f"DEMO-{i:03d}",
                "timestamp": datetime.now(),
                "device_id": f"ICU-Monitor-{i}"
            }
            
            decision = self.simulate_ai_decision(medical_case)
            result = self.execute_decision(medical_case, decision)
            
            print(f"Patient: {medical_case['patient_id']}")
            print(f"Condition: {medical_case['type']}")
            print(f"AI Decision: {result['server_name']}")
            print(f"Result: {result['outcome_type']}")
            print(f"Time: {result['processing_time']:.3f}s (vs {medical_case['deadline']:.1f}s deadline)")
            print(f"Cost: ${result['cost']:.2f}")
            
            self.logger.log_decision(medical_case, result)
            
            time.sleep(2)
        
        print(f"\n🎯 KEY BENEFITS DEMONSTRATED:")
        print(f"• Intelligent resource allocation based on urgency")
        print(f"• Cost optimization for routine procedures")
        print(f"• Real-time decision making under pressure")
        print(f"• Consistent high performance across scenarios")
        
        self.show_demo_summary()

def main():
    """Main demo function with command line options"""
    print("🏥 Healthcare AI System - Demo Options")
    print("1. Interactive Demo (10 cases)")
    print("2. Continuous Demo (runs until stopped)")
    print("3. Presentation Mode (4 key scenarios)")
    print("4. Generate Visualizations")
    
    try:
        choice = input("\nSelect demo mode (1-4): ").strip()
        
        demo = HealthcareAIDemo(use_trained_model=False)
        
        if choice == "1":
            num_cases = input("Number of cases (default 10): ").strip()
            num_cases = int(num_cases) if num_cases.isdigit() else 10
            demo.run_interactive_demo(num_cases)
        
        elif choice == "2":
            demo.run_continuous_demo()
        
        elif choice == "3":
            demo.run_presentation_mode()
        
        elif choice == "4":
            print("🎨 Generating visualization charts...")
            demo.visualizer.save_all_visualizations()
        
        else:
            print("Invalid choice. Running interactive demo...")
            demo.run_interactive_demo()
        
        # Save final logs
        demo.logger.save_daily_summary()
        print("\n💾 All logs saved successfully!")
        
    except KeyboardInterrupt:
        print("\n👋 Demo terminated by user.")
    except Exception as e:
        print(f"\n❌ Error during demo: {e}")

if __name__ == "__main__":
    main()