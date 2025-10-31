"""
Test script to verify our project setup is working correctly
Run this to make sure all dependencies are installed and config is loaded properly
"""

import sys
import traceback
from pathlib import Path

def test_imports():
    """Test that all required libraries are installed"""
    print(" Testing imports...")
    
    try:
        import torch
        print(f" PyTorch {torch.__version__} - Neural networks ready!")
        
        import numpy as np
        print(f" NumPy {np.__version__} - Math operations ready!")
        
        import matplotlib.pyplot as plt
        print(" Matplotlib - Plotting ready!")
        
        import pandas as pd
        print(f" Pandas {pd.__version__} - Data handling ready!")
        
        import gym
        print(f" Gym {gym.__version__} - RL environment ready!")
        
        print(" All imports successful!")
        return True
        
    except ImportError as e:
        print(f"Import failed: {e}")
        print("Please run: pip install -r requirements.txt")
        return False

def test_config():
    """Test that our configuration loads correctly"""
    print("\n Testing configuration...")
    
    try:
        from config import HEALTHCARE_TASKS, COMPUTE_NODES, AGENT_CONFIG
        
        # Test healthcare tasks
        print(f" Loaded {len(HEALTHCARE_TASKS)} healthcare task types:")
        for task_name, task_info in HEALTHCARE_TASKS.items():
            priority = task_info['priority']
            deadline = task_info['deadline_seconds']
            print(f"   - {task_name}: Priority {priority}, {deadline}s deadline")
        
        # Test compute nodes
        print(f"\n Loaded {len(COMPUTE_NODES)} compute node types:")
        for node_name, node_info in COMPUTE_NODES.items():
            speed = node_info['processing_speed_mb_per_sec']
            cost = node_info['cost_per_mb']
            print(f"   - {node_name}: {speed} MB/s, ${cost}/MB")
        
        # Test agent config
        print(f"\n Agent configuration:")
        print(f"   - Number of agents: {AGENT_CONFIG['num_agents']}")
        print(f"   - Coordination method: {AGENT_CONFIG['coordination_method']}")
        
        return True
        
    except Exception as e:
        print(f" Configuration test failed: {e}")
        traceback.print_exc()
        return False

def test_directories():
    """Test that all required directories exist"""
    print("\nTesting directory structure...")
    
    required_dirs = [
        'src',
        'src/environment',
        'src/agents', 
        'src/networks',
        'src/utils',
        'results',
        'results/plots',
        'results/models',
        'results/logs'
    ]
    
    all_exist = True
    for dir_name in required_dirs:
        dir_path = Path(dir_name)
        if dir_path.exists():
            print(f" Directory exists: {dir_name}")
        else:
            print(f" Directory missing: {dir_name}")
            print(f"   Creating directory: {dir_name}")
            dir_path.mkdir(parents=True, exist_ok=True)
            all_exist = False
    
    if all_exist:
        print(" All directories exist!")
    else:
        print(" Created missing directories!")
    
    return True

def simulate_hospital_scenario():
    """Test our understanding with a simple hospital scenario"""
    print("\n Testing hospital scenario simulation...")
    
    try:
        from config import HEALTHCARE_TASKS, COMPUTE_NODES, REWARD_CONFIG
        import random
        
        # Simulate a heart attack emergency
        heart_attack = HEALTHCARE_TASKS['HEART_ATTACK_ALERT']
        task_size = random.uniform(heart_attack['min_size_mb'], heart_attack['max_size_mb'])
        deadline = heart_attack['deadline_seconds']
        
        print(f" EMERGENCY SCENARIO:")
        print(f"   Patient: Heart attack detected!")
        print(f"   Data size: {task_size:.1f} MB")
        print(f"   Deadline: {deadline} seconds")
        
        # Test each compute node
        print(f"\n Testing compute options:")
        
        for node_name, node_info in COMPUTE_NODES.items():
            processing_time = task_size / node_info['processing_speed_mb_per_sec']
            total_time = processing_time + node_info['network_latency_sec']
            cost = task_size * node_info['cost_per_mb']
            
            if total_time <= deadline:
                status = "CAN SAVE PATIENT"
                reward = REWARD_CONFIG['emergency_task_success']
            else:
                status = "TOO SLOW - PATIENT AT RISK"
                reward = REWARD_CONFIG['emergency_failure_penalty']
            
            print(f"   {node_name}:")
            print(f"     Time: {total_time:.2f}s, Cost: ${cost:.2f}")
            print(f"     Result: {status} (Reward: {reward})")
        
        print(f"\n AI DECISION LOGIC:")
        print(f"   Emergency task → Choose fastest node regardless of cost")
        print(f"   Routine task → Choose cheapest node that meets deadline")
        
        return True
        
    except Exception as e:
        print(f" Scenario test failed: {e}")
        traceback.print_exc()
        return False

def main():
    """Run all tests"""
    print(" Healthcare IoT Scheduler - Setup Verification")
    print("=" * 60)
    
    tests = [
        ("Import Test", test_imports),
        ("Configuration Test", test_config),
        ("Directory Test", test_directories),
        ("Hospital Scenario Test", simulate_hospital_scenario)
    ]
    
    passed = 0
    total = len(tests)
    
    for test_name, test_func in tests:
        print(f"\n{'='*20} {test_name} {'='*20}")
        if test_func():
            passed += 1
            print(f" {test_name} PASSED")
        else:
            print(f"{test_name} FAILED")
    
    print(f"\n{'='*60}")
    print(f" FINAL RESULT: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 SETUP COMPLETE! Ready to build the AI system!")
        print("\nNext steps:")
        print("1. Build task generator (simulates medical devices)")
        print("2. Build compute nodes (simulates hospital servers)")
        print("3. Build AI agents (the intelligent decision makers)")
        print("4. Train the system to save lives and reduce costs!")
    else:
        print("  Some tests failed. Please fix issues before continuing.")
    
    return passed == total

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)