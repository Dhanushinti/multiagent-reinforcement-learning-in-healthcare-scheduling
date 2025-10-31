import json
import csv
import os
from datetime import datetime
from typing import Dict, Any, List

class Logger:
    def __init__(self, log_dir: str = "logs"):
        """
        Initialize the healthcare logging system
        
        Args:
            log_dir: Directory to store log files
        """
        self.log_dir = log_dir
        self.create_log_directory()
        self.decision_log_file = os.path.join(log_dir, "medical_decisions.json")
        self.performance_log_file = os.path.join(log_dir, "performance_metrics.csv")
        self.daily_summary_file = os.path.join(log_dir, "daily_summary.json")
        
        # Initialize CSV file with headers if it doesn't exist
        self.initialize_csv_file()
        
        # Daily statistics
        self.daily_stats = {
            "date": datetime.now().strftime("%Y-%m-%d"),
            "total_cases": 0,
            "emergency_cases": 0,
            "routine_cases": 0,
            "lives_saved": 0,
            "successful_treatments": 0,
            "failed_treatments": 0,
            "total_cost": 0.0,
            "avg_response_time": 0.0,
            "server_usage": {"AWS": 0, "Edge": 0, "Local": 0}
        }
    
    def create_log_directory(self):
        """Create log directory if it doesn't exist"""
        if not os.path.exists(self.log_dir):
            os.makedirs(self.log_dir)
    
    def initialize_csv_file(self):
        """Initialize CSV file with headers"""
        if not os.path.exists(self.performance_log_file):
            with open(self.performance_log_file, 'w', newline='') as file:
                writer = csv.writer(file)
                writer.writerow([
                    'timestamp', 'patient_id', 'condition', 'priority', 
                    'data_size_mb', 'deadline', 'chosen_server', 
                    'processing_time', 'cost', 'outcome', 'reward'
                ])
    
    def log_decision(self, patient_case: Dict[str, Any], decision_info: Dict[str, Any]):
        """
        Log a medical decision with detailed information
        
        Args:
            patient_case: Information about the patient case
            decision_info: Information about the AI's decision and outcome
        """
        timestamp = datetime.now().isoformat()
        
        # Detailed JSON log entry
        log_entry = {
            "timestamp": timestamp,
            "patient_info": {
                "patient_id": patient_case.get("patient_id", f"P{self.daily_stats['total_cases']+1:04d}"),
                "condition": patient_case.get("type", "Unknown"),
                "priority": patient_case.get("priority", 0),
                "data_size_mb": patient_case.get("size", 0),
                "deadline_seconds": patient_case.get("deadline", 0)
            },
            "ai_decision": {
                "chosen_server": decision_info.get("server_name", "Unknown"),
                "server_id": decision_info.get("server_id", -1),
                "reasoning": decision_info.get("reasoning", "No reasoning provided"),
                "confidence": decision_info.get("confidence", 0.0)
            },
            "outcome": {
                "processing_time": decision_info.get("processing_time", 0.0),
                "cost": decision_info.get("cost", 0.0),
                "success": decision_info.get("success", False),
                "outcome_type": decision_info.get("outcome_type", "Unknown"),
                "reward": decision_info.get("reward", 0)
            }
        }
        
        # Write to JSON log
        with open(self.decision_log_file, 'a') as file:
            file.write(json.dumps(log_entry) + '\n')
        
        # Write to CSV log
        csv_row = [
            timestamp,
            log_entry["patient_info"]["patient_id"],
            log_entry["patient_info"]["condition"],
            log_entry["patient_info"]["priority"],
            log_entry["patient_info"]["data_size_mb"],
            log_entry["patient_info"]["deadline_seconds"],
            log_entry["ai_decision"]["chosen_server"],
            log_entry["outcome"]["processing_time"],
            log_entry["outcome"]["cost"],
            log_entry["outcome"]["outcome_type"],
            log_entry["outcome"]["reward"]
        ]
        
        with open(self.performance_log_file, 'a', newline='') as file:
            writer = csv.writer(file)
            writer.writerow(csv_row)
        
        # Update daily statistics
        self.update_daily_stats(patient_case, decision_info)
        
        # Print real-time log (console output)
        self.print_real_time_log(log_entry)
    
    def update_daily_stats(self, patient_case: Dict[str, Any], decision_info: Dict[str, Any]):
        """Update daily statistics"""
        self.daily_stats["total_cases"] += 1
        
        if patient_case.get("priority", 0) == 1:  # Emergency
            self.daily_stats["emergency_cases"] += 1
            if decision_info.get("success", False):
                self.daily_stats["lives_saved"] += 1
        else:
            self.daily_stats["routine_cases"] += 1
        
        if decision_info.get("success", False):
            self.daily_stats["successful_treatments"] += 1
        else:
            self.daily_stats["failed_treatments"] += 1
        
        self.daily_stats["total_cost"] += decision_info.get("cost", 0.0)
        
        # Update server usage
        server_name = decision_info.get("server_name", "Unknown")
        if "AWS" in server_name:
            self.daily_stats["server_usage"]["AWS"] += 1
        elif "Edge" in server_name:
            self.daily_stats["server_usage"]["Edge"] += 1
        elif "Local" in server_name:
            self.daily_stats["server_usage"]["Local"] += 1
    
    def print_real_time_log(self, log_entry: Dict[str, Any]):
        """Print formatted log to console"""
        print(f"\n{'='*60}")
        print(f"MEDICAL CASE LOG - {log_entry['timestamp'][:19]}")
        print(f"{'='*60}")
        print(f"Patient: {log_entry['patient_info']['patient_id']}")
        print(f"Condition: {log_entry['patient_info']['condition']}")
        print(f"Priority: {'EMERGENCY' if log_entry['patient_info']['priority'] == 1 else 'ROUTINE'}")
        print(f"Data Size: {log_entry['patient_info']['data_size_mb']} MB")
        print(f"Deadline: {log_entry['patient_info']['deadline_seconds']} seconds")
        print(f"\nAI DECISION: {log_entry['ai_decision']['chosen_server']}")
        print(f"Processing Time: {log_entry['outcome']['processing_time']:.3f} seconds")
        print(f"Cost: ${log_entry['outcome']['cost']:.2f}")
        print(f"Outcome: {log_entry['outcome']['outcome_type']}")
        if log_entry['outcome']['success']:
            print(f"✅ SUCCESS - Reward: +{log_entry['outcome']['reward']}")
        else:
            print(f"❌ FAILURE - Penalty: {log_entry['outcome']['reward']}")
        print(f"{'='*60}")
    
    def save_daily_summary(self):
        """Save daily summary statistics"""
        if self.daily_stats["total_cases"] > 0:
            self.daily_stats["success_rate"] = (
                self.daily_stats["successful_treatments"] / 
                self.daily_stats["total_cases"] * 100
            )
            self.daily_stats["avg_cost_per_case"] = (
                self.daily_stats["total_cost"] / 
                self.daily_stats["total_cases"]
            )
        
        with open(self.daily_summary_file, 'w') as file:
            json.dump(self.daily_stats, file, indent=2)
        
        print(f"\n🏥 DAILY SUMMARY SAVED:")
        print(f"Total Cases: {self.daily_stats['total_cases']}")
        print(f"Lives Saved: {self.daily_stats['lives_saved']}")
        print(f"Success Rate: {self.daily_stats.get('success_rate', 0):.1f}%")
        print(f"Total Cost: ${self.daily_stats['total_cost']:.2f}")
    
    def get_performance_metrics(self) -> Dict[str, Any]:
        """Get current performance metrics"""
        return {
            "daily_stats": self.daily_stats.copy(),
            "log_files": {
                "decisions": self.decision_log_file,
                "performance": self.performance_log_file,
                "summary": self.daily_summary_file
            }
        }
    
    def load_historical_data(self) -> List[Dict]:
        """Load historical decision data for analysis"""
        historical_data = []
        
        if os.path.exists(self.decision_log_file):
            with open(self.decision_log_file, 'r') as file:
                for line in file:
                    try:
                        historical_data.append(json.loads(line.strip()))
                    except json.JSONDecodeError:
                        continue
        
        return historical_data