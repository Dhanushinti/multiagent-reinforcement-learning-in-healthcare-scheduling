"""
Healthcare IoT Scheduler Configuration
This file defines our "virtual hospital" - what kinds of medical emergencies we handle,
what computing resources we have, and how our AI agents should learn.

Think of this as the hospital's blueprint and operating manual.
"""

import os
from pathlib import Path

# ==================== PROJECT PATHS ====================
# Where to save our results, models, and logs
BASE_DIR = Path(__file__).parent
RESULTS_DIR = BASE_DIR / 'results'
PLOTS_DIR = RESULTS_DIR / 'plots'
MODELS_DIR = RESULTS_DIR / 'models'
LOGS_DIR = RESULTS_DIR / 'logs'

# Create directories if they don't exist
for directory in [RESULTS_DIR, PLOTS_DIR, MODELS_DIR, LOGS_DIR]:
    directory.mkdir(exist_ok=True)

# ==================== HOSPITAL MEDICAL TASKS ====================
# These are the real medical emergencies and tasks our system handles
# Each task type has different urgency levels and requirements

HEALTHCARE_TASKS = {
    'HEART_ATTACK_ALERT': {
        'priority': 1,              # Highest priority (life-threatening)
        'min_size_mb': 30,          # ECG data size range
        'max_size_mb': 80,          
        'deadline_seconds': 2.0,    # Must process in 2 seconds or patient dies
        'arrival_rate': 0.02,       # 2% chance per minute (rare but critical)
        'description': 'ECG shows heart attack - immediate intervention needed'
    },
    
    'STROKE_DETECTION': {
        'priority': 1,              # Also critical
        'min_size_mb': 100,         # Brain scan data
        'max_size_mb': 300,
        'deadline_seconds': 5.0,    # Brain damage occurs quickly
        'arrival_rate': 0.01,       # 1% chance per minute
        'description': 'Brain scan showing possible stroke'
    },
    
    'XRAY_FRACTURE': {
        'priority': 2,              # Important but not life-threatening
        'min_size_mb': 150,         # X-ray image data
        'max_size_mb': 400,
        'deadline_seconds': 30.0,   # Should process within 30 seconds
        'arrival_rate': 0.08,       # 8% chance per minute
        'description': 'X-ray image needs fracture analysis'
    },
    
    'BLOOD_TEST_URGENT': {
        'priority': 2,
        'min_size_mb': 20,          # Lab test data
        'max_size_mb': 60,
        'deadline_seconds': 60.0,   # 1 minute is acceptable
        'arrival_rate': 0.12,       # 12% chance per minute
        'description': 'Urgent blood work analysis'
    },
    
    'ROUTINE_VITALS': {
        'priority': 3,              # Lowest priority
        'min_size_mb': 5,           # Small vital signs data
        'max_size_mb': 15,
        'deadline_seconds': 300.0,  # 5 minutes is fine
        'arrival_rate': 0.25,       # 25% chance per minute (very common)
        'description': 'Regular patient vital signs monitoring'
    },
    
    'ROUTINE_CHECKUP': {
        'priority': 3,
        'min_size_mb': 10,          # Basic health data
        'max_size_mb': 30,
        'deadline_seconds': 600.0,  # 10 minutes is acceptable
        'arrival_rate': 0.15,       # 15% chance per minute
        'description': 'Regular health monitoring and checkup data'
    }
}


COMPUTE_NODES = {
    #  CLOUD SERVERS - Fastest but most expensive
    'AWS_CLOUD_HIGH_PERFORMANCE': {
        'processing_speed_mb_per_sec': 1000,    # Very fast - 1 GB per second
        'cost_per_mb': 0.08,                    # Expensive - 8 cents per MB
        'max_concurrent_tasks': 50,             # Can handle many tasks
        'network_latency_sec': 0.15,            # 150ms to reach cloud
        'reliability': 0.999,                   # 99.9% uptime
        'location': 'AWS Mumbai',
        'description': 'Premium cloud - use for critical emergencies only'
    },
    
    'AWS_CLOUD_STANDARD': {
        'processing_speed_mb_per_sec': 500,     # Fast - 500 MB per second
        'cost_per_mb': 0.04,                    # Medium cost - 4 cents per MB
        'max_concurrent_tasks': 30,
        'network_latency_sec': 0.20,            # 200ms to reach cloud
        'reliability': 0.995,                   # 99.5% uptime
        'location': 'AWS Mumbai',
        'description': 'Standard cloud - good for urgent tasks'
    },
    
    # HOSPITAL EDGE SERVERS - Good balance of speed and cost
    'HOSPITAL_EDGE_FAST': {
        'processing_speed_mb_per_sec': 300,     # Good speed - 300 MB per second
        'cost_per_mb': 0.02,                    # Cheaper - 2 cents per MB
        'max_concurrent_tasks': 25,
        'network_latency_sec': 0.05,            # 50ms internal network
        'reliability': 0.98,                    # 98% uptime
        'location': 'Hospital Server Room',
        'description': 'Hospital servers - good for most tasks'
    },
    
    'HOSPITAL_EDGE_STANDARD': {
        'processing_speed_mb_per_sec': 150,     # Medium speed
        'cost_per_mb': 0.015,                   # Low cost
        'max_concurrent_tasks': 20,
        'network_latency_sec': 0.03,            # Very fast internal network
        'reliability': 0.95,                    # 95% uptime
        'location': 'Hospital Server Room',
        'description': 'Standard hospital servers'
    },
    
    'LOCAL_WORKSTATION': {
        'processing_speed_mb_per_sec': 80,      # Slow - 80 MB per second
        'cost_per_mb': 0.005,                   # Very cheap - 0.5 cents per MB
        'max_concurrent_tasks': 10,
        'network_latency_sec': 0.01,            # Almost instant
        'reliability': 0.90,                    # 90% uptime
        'location': 'Nurse Station',
        'description': 'Local computers - use for routine tasks only'
    }
}

# ==================== AI AGENT CONFIGURATION ====================

AGENT_CONFIG = {
    'num_agents': 3,                    # 3 specialist agents working together
    
    # Agent specializations (like different types of doctors)
    'agent_roles': {
        'emergency_specialist': {
            'focus': 'critical_tasks',
            'priority_weight': 10.0,    # Heavily weights saving lives
            'cost_sensitivity': 0.1     # Doesn't care much about cost for emergencies
        },
        'efficiency_optimizer': {
            'focus': 'load_balancing',
            'priority_weight': 5.0,     # Balances urgency and efficiency
            'cost_sensitivity': 0.5     # Moderately cost-conscious
        },
        'cost_controller': {
            'focus': 'cost_optimization',
            'priority_weight': 2.0,     # Less focused on urgency
            'cost_sensitivity': 0.9     # Very cost-conscious
        }
    },
    
    # How agents coordinate (like doctors consulting each other)
    'coordination_method': 'weighted_voting',  # Agents vote, weighted by expertise
    'communication_enabled': True,             # Agents share information
    'experience_sharing': True                 # Agents learn from each other
}

# ==================== NEURAL NETWORK CONFIGURATION ====================
# The "brain" architecture for our AI agents

NEURAL_NETWORK_CONFIG = {
    # Network structure (like layers of thinking in a doctor's brain)
    'hidden_layers': [256, 128, 64],    # 3 layers: complex → medium → simple thinking
    'activation_function': 'relu',       # How neurons activate (like brain cells firing)
    'dropout_rate': 0.1,                # Prevents overfitting (like avoiding tunnel vision)
    
    # Learning parameters
    'learning_rate': 0.0003,            # How fast the AI learns (not too fast, not too slow)
    'batch_size': 64,                   # How many experiences to learn from at once
    'memory_size': 100000,              # How many past experiences to remember
    
    # Exploration vs exploitation (trying new things vs using known good strategies)
    'epsilon_start': 1.0,               # Start very exploratory (100% random decisions)
    'epsilon_end': 0.05,                # End mostly exploitative (5% random decisions)
    'epsilon_decay': 0.995              # Gradually become less random
}

# ==================== TRAINING CONFIGURATION ====================
# How we teach our AI to make good decisions

TRAINING_CONFIG = {
    'num_episodes': 2000,               # Train for 2000 simulated hospital days
    'max_steps_per_episode': 100,       # Up to 100 medical tasks per day
    'target_network_update': 100,       # Update target network every 100 steps
    
    # When to save progress
    'save_frequency': 200,              # Save model every 200 episodes
    'evaluation_frequency': 50,         # Test performance every 50 episodes
    'log_frequency': 10,                # Log progress every 10 episodes
    
    # Success criteria
    'target_success_rate': 0.95,        # Want 95% of tasks handled successfully
    'target_emergency_response': 1.5,   # Emergency tasks processed in <1.5 seconds
    'max_cost_per_task': 2.0            # Keep average cost under $2 per task
}

# ==================== REWARD SYSTEM ====================
# How we teach the AI what "good" and "bad" decisions look like

REWARD_CONFIG = {
    # Positive rewards (what we want the AI to do)
    'successful_task_completion': 10.0,     # Good job completing any task
    'emergency_task_success': 50.0,        # EXCELLENT job saving a life!
    'cost_efficiency_bonus': 5.0,          # Bonus for using cheaper resources appropriately
    'fast_response_bonus': 15.0,           # Bonus for very fast emergency response
    
    # Negative rewards (what we want the AI to avoid)
    'task_failure_penalty': -20.0,         # Bad - failed to complete task
    'emergency_failure_penalty': -100.0,   # TERRIBLE - might have cost a life
    'deadline_miss_penalty': -30.0,        # Bad - task completed too late
    'resource_waste_penalty': -10.0,       # Bad - used expensive resources unnecessarily
    
    # Additional factors
    'cost_penalty_multiplier': -0.1,       # Small penalty for each dollar spent
    'queue_overload_penalty': -25.0        # Penalty for overloading servers
}

# ==================== EVALUATION METRICS ====================
# How we measure if our AI system is actually helping the hospital

EVALUATION_METRICS = {
    'primary_metrics': [
        'task_success_rate',           # % of tasks completed successfully
        'emergency_response_time',     # Average time for critical tasks
        'cost_per_task',              # Average cost per medical task
        'system_utilization'          # How efficiently we use resources
    ],
    
    'secondary_metrics': [
        'lives_potentially_saved',     # Emergencies handled within deadline
        'cost_savings_vs_baseline',   # Money saved vs simple scheduling
        'doctor_satisfaction_score',   # Would doctors trust this system?
        'system_reliability'          # How often does the system work correctly?
    ]
}

# ==================== SIMULATION SETTINGS ====================
# Parameters for our hospital simulation

SIMULATION_CONFIG = {
    'hospital_name': 'Virtual Apollo Hospital',
    'simulation_hours': 24,             # Simulate 24-hour hospital operation
    'base_task_arrival_rate': 0.8,     # Base rate of medical tasks
    
    # Realistic time-of-day variations (hospitals are busier at certain times)
    'hourly_multipliers': {
        'night_shift': (22, 6, 0.6),    # 22:00-06:00, 60% normal activity
        'morning_rush': (7, 11, 1.4),   # 07:00-11:00, 140% normal activity  
        'afternoon': (12, 17, 1.2),     # 12:00-17:00, 120% normal activity
        'evening': (18, 21, 0.9)        # 18:00-21:00, 90% normal activity
    },
    
    # Emergency scenarios (like mass casualty events)
    'emergency_scenarios': {
        'cardiac_emergency_wave': {
            'probability': 0.001,        # 0.1% chance per hour
            'duration_minutes': 30,      # Lasts 30 minutes
            'task_multiplier': 3.0       # 3x more heart attack alerts
        },
        'accident_victims': {
            'probability': 0.0005,       # 0.05% chance per hour  
            'duration_minutes': 60,      # Lasts 1 hour
            'task_types': ['XRAY_FRACTURE', 'BLOOD_TEST_URGENT']
        }
    }
}