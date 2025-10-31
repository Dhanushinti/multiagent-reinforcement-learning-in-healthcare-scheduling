"""
Healthcare IoT Task Generator
Simulates real medical IoT devices generating tasks with realistic patterns

REAL-WORLD ANALOGY:
This simulates medical devices in a hospital:
- Heart monitors in ICU generating ECG alerts
- X-ray machines creating fracture analysis tasks  
- Blood analyzers producing lab results
- Vital sign monitors tracking patient health

Each device generates tasks with different:
- Priorities (emergency vs routine)
- Data sizes (ECG = 50MB, X-ray = 300MB)
- Deadlines (heart attack = 2 seconds, routine = 5 minutes)
- Arrival patterns (more emergencies at night, more routine during day)
"""

import random
import numpy as np
import time
import json
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
from datetime import datetime, timedelta
from config import HEALTHCARE_TASKS, SIMULATION_CONFIG

@dataclass
class HealthcareTask:
    """
    Represents a single medical task from an IoT device
    
    REAL EXAMPLE:
    - Patient Mr. Sharma has chest pain
    - Heart monitor detects irregular rhythm  
    - Creates task: ECG_ALERT, 45MB data, must process in 2 seconds
    """
    task_id: int                    # Unique identifier
    task_type: str                  # Type: HEART_ATTACK_ALERT, XRAY_FRACTURE, etc.
    patient_id: str                 # Which patient (for tracking)
    device_id: str                  # Which IoT device generated this
    priority: int                   # 1=Critical, 2=Urgent, 3=Routine
    data_size_mb: float            # How much data to process
    deadline_seconds: float         # Maximum time allowed
    arrival_time: float            # When task was created
    description: str               # Human-readable description
    
    # Processing tracking
    assigned_node: Optional[str] = None      # Which server processes this
    start_processing_time: Optional[float] = None
    completion_time: Optional[float] = None
    processing_cost: Optional[float] = None
    success: Optional[bool] = None
    
    def is_critical(self) -> bool:
        """Check if this is a life-threatening emergency"""
        return self.priority == 1
    
    def time_remaining(self, current_time: float) -> float:
        """How much time left before deadline"""
        elapsed = current_time - self.arrival_time
        return max(0, self.deadline_seconds - elapsed)
    
    def is_overdue(self, current_time: float) -> bool:
        """Has this task missed its deadline?"""
        return self.time_remaining(current_time) <= 0
    
    def to_dict(self) -> Dict:
        """Convert to dictionary for logging and analysis"""
        return {
            'task_id': self.task_id,
            'task_type': self.task_type,
            'patient_id': self.patient_id,
            'device_id': self.device_id,
            'priority': self.priority,
            'data_size_mb': self.data_size_mb,
            'deadline_seconds': self.deadline_seconds,
            'arrival_time': self.arrival_time,
            'description': self.description,
            'assigned_node': self.assigned_node,
            'completion_time': self.completion_time,
            'processing_cost': self.processing_cost,
            'success': self.success
        }

class MedicalDevice:
    """
    Represents a single medical IoT device
    
    REAL EXAMPLES:
    - Phillips IntelliVue heart monitor in ICU-201
    - GE X-ray machine in Radiology-A
    - Abbott blood analyzer in Lab-3
    """
    
    def __init__(self, device_id: str, device_type: str, location: str, task_types: List[str]):
        self.device_id = device_id
        self.device_type = device_type  # "heart_monitor", "xray_machine", etc.
        self.location = location        # "ICU-201", "Radiology-A", etc.
        self.task_types = task_types    # What tasks this device can generate
        
        # Device health and reliability
        self.operational = True
        self.reliability = random.uniform(0.95, 0.99)  # 95-99% uptime
        self.last_maintenance = time.time()
        
        # Task generation patterns
        self.base_generation_rate = self._calculate_base_rate()
        self.total_tasks_generated = 0
        
    def _calculate_base_rate(self) -> float:
        """Calculate how often this device generates tasks"""
        # Different devices have different activity levels
        device_rates = {
            'heart_monitor': 0.8,      # Very active - continuous monitoring
            'xray_machine': 0.3,       # Medium - on-demand usage
            'blood_analyzer': 0.4,     # Medium - regular lab work
            'vital_monitor': 0.6,      # Active - frequent checks
            'mri_scanner': 0.1         # Low - expensive, scheduled use
        }
        return device_rates.get(self.device_type, 0.5)
    
    def should_generate_task(self, current_time: float) -> bool:
        """Decide if device should generate a task right now"""
        if not self.operational:
            return False
        
        # Base probability
        base_prob = self.base_generation_rate
        
        # Time-of-day effects (more emergencies at night, more routine during day)
        hour = int(current_time) % 24
        time_multiplier = self._get_time_multiplier(hour)
        
        # Device-specific patterns
        device_multiplier = self._get_device_pattern_multiplier(hour)
        
        final_probability = base_prob * time_multiplier * device_multiplier
        
        return random.random() < final_probability
    
    def _get_time_multiplier(self, hour: int) -> float:
        """Realistic time-of-day patterns in hospitals"""
        if 22 <= hour or hour <= 6:      # Night shift (10 PM - 6 AM)
            return 0.7   # Less staff, but more emergencies
        elif 7 <= hour <= 11:            # Morning rush (7 AM - 11 AM)  
            return 1.4   # Busy morning rounds
        elif 12 <= hour <= 17:           # Afternoon (12 PM - 5 PM)
            return 1.2   # Steady patient flow
        else:                            # Evening (6 PM - 9 PM)
            return 0.9   # Winding down
    
    def _get_device_pattern_multiplier(self, hour: int) -> float:
        """Device-specific activity patterns"""
        if self.device_type == 'heart_monitor':
            # Heart problems more common at night
            if 22 <= hour or hour <= 6:
                return 1.3
        elif self.device_type == 'xray_machine':
            # X-rays mostly during day shift
            if 8 <= hour <= 18:
                return 1.5
            else:
                return 0.3  # Emergency X-rays only at night
        elif self.device_type == 'blood_analyzer':
            # Lab work during day shift
            if 6 <= hour <= 22:
                return 1.2
            else:
                return 0.4  # Emergency labs only at night
        
        return 1.0  # Default: no pattern

class HealthcareTaskGenerator:
    """
    Main task generation system - simulates entire hospital's IoT devices
    
    REAL-WORLD ANALOGY:
    Like a hospital's central monitoring system that tracks all medical devices
    and the tasks they generate throughout the day
    """
    
    def __init__(self, hospital_name: str = "Virtual General Hospital"):
        self.hospital_name = hospital_name
        self.devices = []
        self.task_counter = 0
        self.generated_tasks = []
        self.current_patients = {}
        
        # Statistics tracking
        self.stats = {
            'total_generated': 0,
            'by_priority': {1: 0, 2: 0, 3: 0},
            'by_task_type': {task_type: 0 for task_type in HEALTHCARE_TASKS.keys()},
            'by_hour': {hour: 0 for hour in range(24)},
            'emergency_events': 0
        }
        
        # Initialize hospital devices
        self._setup_hospital_devices()
        
        print(f" {hospital_name} Task Generator initialized")
        print(f" {len(self.devices)} medical devices online")
    
    def _setup_hospital_devices(self):
        """Create realistic medical devices for our virtual hospital"""
        
        # ICU Heart Monitors (most critical)
        for i in range(10):
            device = MedicalDevice(
                device_id=f"ICU_HEART_MONITOR_{i+1}",
                device_type="heart_monitor", 
                location=f"ICU-{201+i}",
                task_types=['HEART_ATTACK_ALERT', 'STROKE_DETECTION']
            )
            self.devices.append(device)
        
        # X-ray Machines
        for i in range(5):
            device = MedicalDevice(
                device_id=f"XRAY_MACHINE_{i+1}",
                device_type="xray_machine",
                location=f"Radiology-{chr(65+i)}",  # A, B, C, D, E
                task_types=['XRAY_FRACTURE']
            )
            self.devices.append(device)
        
        # Blood Analyzers  
        for i in range(3):
            device = MedicalDevice(
                device_id=f"BLOOD_ANALYZER_{i+1}",
                device_type="blood_analyzer",
                location=f"Lab-{i+1}",
                task_types=['BLOOD_TEST_URGENT']
            )
            self.devices.append(device)
        
        # Vital Sign Monitors (most common)
        for ward in ['A', 'B', 'C']:
            for room in range(1, 21):  # 20 rooms per ward
                device = MedicalDevice(
                    device_id=f"VITAL_MONITOR_WARD_{ward}_{room}",
                    device_type="vital_monitor",
                    location=f"Ward-{ward}-{room}",
                    task_types=['ROUTINE_VITALS', 'ROUTINE_CHECKUP']
                )
                self.devices.append(device)
        
        print(f"Hospital devices setup complete:")
        print(f"    Heart monitors: 10 (ICU)")
        print(f"    X-ray machines: 5 (Radiology)")  
        print(f"    Blood analyzers: 3 (Lab)")
        print(f"    Vital monitors: 60 (Wards)")
    
    def generate_tasks(self, current_time: float) -> List[HealthcareTask]:
        """
        Generate tasks from all devices for current timestep
        
        REAL SCENARIO:
        It's 3:15 AM at the hospital:
        - Most devices are quiet (patients sleeping)
        - Suddenly ICU heart monitor detects irregular rhythm
        - Creates HEART_ATTACK_ALERT task
        - Meanwhile, routine vital monitors still checking patients
        - Emergency room X-ray handles accident victim
        """
        
        new_tasks = []
        hour = int(current_time) % 24
        
        # Check each device for task generation
        for device in self.devices:
            if device.should_generate_task(current_time):
                task = self._create_task_from_device(device, current_time)
                if task:
                    new_tasks.append(task)
                    self.generated_tasks.append(task)
        
        # Update statistics
        for task in new_tasks:
            self.stats['total_generated'] += 1
            self.stats['by_priority'][task.priority] += 1
            self.stats['by_task_type'][task.task_type] += 1
            self.stats['by_hour'][hour] += 1
        
        # Rare emergency scenarios (like mass casualty events)
        if self._should_trigger_emergency_scenario():
            emergency_tasks = self._generate_emergency_scenario(current_time)
            new_tasks.extend(emergency_tasks)
            self.stats['emergency_events'] += 1
        
        return new_tasks
    
    def _create_task_from_device(self, device: MedicalDevice, current_time: float) -> Optional[HealthcareTask]:
        """Create a specific task from a medical device"""
        
        # Choose task type based on device capabilities
        task_type = random.choice(device.task_types)
        task_config = HEALTHCARE_TASKS[task_type]
        
        # Generate realistic parameters
        data_size = random.uniform(task_config['min_size_mb'], task_config['max_size_mb'])
        deadline = task_config['deadline_seconds']
        
        # Add some realistic variation
        data_size *= random.uniform(0.8, 1.2)  # ±20% variation
        deadline *= random.uniform(0.9, 1.1)   # ±10% variation
        
        # Create patient info
        patient_id = self._get_or_create_patient(device.location)
        
        # Create task
        self.task_counter += 1
        task = HealthcareTask(
            task_id=self.task_counter,
            task_type=task_type,
            patient_id=patient_id,
            device_id=device.device_id,
            priority=task_config['priority'],
            data_size_mb=data_size,
            deadline_seconds=deadline,
            arrival_time=current_time,
            description=self._generate_task_description(task_type, device, patient_id)
        )
        
        device.total_tasks_generated += 1
        return task
    
    def _get_or_create_patient(self, location: str) -> str:
        """Get existing patient or create new one for this location"""
        if location not in self.current_patients:
            # Create new patient
            patient_names = ['Sharma', 'Patel', 'Kumar', 'Singh', 'Gupta', 'Reddy', 'Jain', 'Agarwal']
            first_names = ['Amit', 'Priya', 'Raj', 'Sunita', 'Vikram', 'Anita', 'Suresh', 'Meera']
            
            first_name = random.choice(first_names)
            last_name = random.choice(patient_names)
            patient_id = f"{first_name}_{last_name}_{random.randint(1000, 9999)}"
            
            self.current_patients[location] = patient_id
        
        return self.current_patients[location]
    
    def _generate_task_description(self, task_type: str, device: MedicalDevice, patient_id: str) -> str:
        """Generate human-readable task description"""
        descriptions = {
            'HEART_ATTACK_ALERT': f" CRITICAL: {patient_id} cardiac emergency detected by {device.device_id} in {device.location}",
            'STROKE_DETECTION': f" CRITICAL: {patient_id} possible stroke, brain scan from {device.location}",
            'XRAY_FRACTURE': f" URGENT: {patient_id} fracture analysis from {device.device_id}",
            'BLOOD_TEST_URGENT': f" URGENT: {patient_id} critical lab results from {device.location}",
            'ROUTINE_VITALS': f" ROUTINE: {patient_id} vital signs check from {device.location}",
            'ROUTINE_CHECKUP': f" ROUTINE: {patient_id} general health monitoring"
        }
        
        return descriptions.get(task_type, f"Medical task from {device.device_id}")
    
    def _should_trigger_emergency_scenario(self) -> bool:
        """Decide if we should trigger a mass casualty or emergency event"""
        # Very low probability - about once every 1000 timesteps
        return random.random() < 0.001
    
    def _generate_emergency_scenario(self, current_time: float) -> List[HealthcareTask]:
        """Generate emergency scenario like multiple heart attacks or accident victims"""
        scenario_type = random.choice(['cardiac_wave', 'accident_victims', 'infectious_outbreak'])
        emergency_tasks = []
        
        if scenario_type == 'cardiac_wave':
            # Multiple heart attacks (rare but happens)
            num_cases = random.randint(3, 6)
            for _ in range(num_cases):
                self.task_counter += 1
                task = HealthcareTask(
                    task_id=self.task_counter,
                    task_type='HEART_ATTACK_ALERT',
                    patient_id=f"EMERGENCY_PATIENT_{self.task_counter}",
                    device_id=f"ICU_HEART_MONITOR_{random.randint(1, 10)}",
                    priority=1,
                    data_size_mb=random.uniform(40, 70),
                    deadline_seconds=random.uniform(1.5, 2.5),
                    arrival_time=current_time + random.uniform(0, 60),  # Spread over 1 minute
                    description=f" MASS CASUALTY: Multiple cardiac emergencies"
                )
                emergency_tasks.append(task)
        
        elif scenario_type == 'accident_victims':
            # Multiple fractures from accident
            num_victims = random.randint(4, 8)
            for _ in range(num_victims):
                self.task_counter += 1
                task = HealthcareTask(
                    task_id=self.task_counter,
                    task_type='XRAY_FRACTURE',
                    patient_id=f"ACCIDENT_VICTIM_{self.task_counter}",
                    device_id=f"XRAY_MACHINE_{random.randint(1, 5)}",
                    priority=2,
                    data_size_mb=random.uniform(200, 400),
                    deadline_seconds=random.uniform(20, 40),
                    arrival_time=current_time + random.uniform(0, 300),  # Spread over 5 minutes
                    description=f"ACCIDENT: Multiple trauma victims"
                )
                emergency_tasks.append(task)
        
        print(f" EMERGENCY SCENARIO: {scenario_type} - {len(emergency_tasks)} additional tasks")
        return emergency_tasks
    
    def get_statistics(self) -> Dict:
        """Get comprehensive statistics about task generation"""
        total = self.stats['total_generated']
        if total == 0:
            return {}
        
        return {
            'total_tasks': total,
            'priority_distribution': {
                'critical': (self.stats['by_priority'][1], f"{self.stats['by_priority'][1]/total*100:.1f}%"),
                'urgent': (self.stats['by_priority'][2], f"{self.stats['by_priority'][2]/total*100:.1f}%"),
                'routine': (self.stats['by_priority'][3], f"{self.stats['by_priority'][3]/total*100:.1f}%")
            },
            'task_type_distribution': {
                task_type: (count, f"{count/total*100:.1f}%") 
                for task_type, count in self.stats['by_task_type'].items()
            },
            'busiest_hours': sorted(self.stats['by_hour'].items(), key=lambda x: x[1], reverse=True)[:5],
            'emergency_events': self.stats['emergency_events'],
            'devices_status': {
                'total_devices': len(self.devices),
                'operational': sum(1 for d in self.devices if d.operational),
                'most_active': max(self.devices, key=lambda d: d.total_tasks_generated).device_id
            }
        }
    
    def simulate_device_failure(self, device_id: str = None):
        """Simulate medical device going offline (for testing system robustness)"""
        if device_id:
            device = next((d for d in self.devices if d.device_id == device_id), None)
        else:
            device = random.choice(self.devices)
        
        if device:
            device.operational = False
            print(f" DEVICE FAILURE: {device.device_id} in {device.location} is offline")
            return device.device_id
        return None
    
    def reset(self):
        """Reset generator for new training episode"""
        self.task_counter = 0
        self.generated_tasks.clear()
        self.current_patients.clear()
        self.stats = {
            'total_generated': 0,
            'by_priority': {1: 0, 2: 0, 3: 0},
            'by_task_type': {task_type: 0 for task_type in HEALTHCARE_TASKS.keys()},
            'by_hour': {hour: 0 for hour in range(24)},
            'emergency_events': 0
        }
        
        # Reset device counters
        for device in self.devices:
            device.total_tasks_generated = 0
            device.operational = True

# Example usage and testing
if __name__ == "__main__":
    print(" Healthcare Task Generator - Test Mode")
    print("=" * 60)
    
    # Create task generator
    generator = HealthcareTaskGenerator("Apollo Hospital Mumbai")
    
    # Simulate 1 hour of hospital operation
    current_time = 0.0
    all_tasks = []
    
    print(f"\n Simulating hospital operation...")
    for minute in range(60):  # 1 hour = 60 minutes
        current_time = minute * 60.0  # Convert to seconds
        
        # Generate tasks for this minute
        tasks = generator.generate_tasks(current_time)
        all_tasks.extend(tasks)
        
        # Print interesting tasks
        for task in tasks:
            if task.is_critical():
                print(f" {task.description}")
            elif len(tasks) > 5:  # Busy period
                print(f" Busy minute {minute}: {len(tasks)} tasks generated")
                break
    
    # Show statistics
    print(f"\n SIMULATION RESULTS:")
    print(f"Total tasks generated: {len(all_tasks)}")
    
    stats = generator.get_statistics()
    print(f"\nPriority breakdown:")
    for priority, (count, percent) in stats['priority_distribution'].items():
        print(f"  {priority.capitalize()}: {count} tasks ({percent})")
    
    print(f"\nMost common task types:")
    sorted_types = sorted(stats['task_type_distribution'].items(), key=lambda x: x[1][0], reverse=True)
    for task_type, (count, percent) in sorted_types[:3]:
        print(f"  {task_type}: {count} tasks ({percent})")
    
    # Test emergency scenario
    print(f"\n Testing emergency scenario...")
    emergency_tasks = generator._generate_emergency_scenario(current_time)
    print(f"Generated {len(emergency_tasks)} emergency tasks")
    
    print(f"\n Task Generator test completed successfully!")