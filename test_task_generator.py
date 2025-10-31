"""
Simple test for task generator
Run this from main project directory
"""

import sys
import os

sys.path.append('src')

def test_task_generator():
    """Test the healthcare task generator"""
    print("Healthcare Task Generator Test")
    print("=" * 50)
    
    try:
        # Import our task generator
        from environment.task_generator import HealthcareTaskGenerator
        
        # Create task generator
        generator = HealthcareTaskGenerator("Test Hospital")
        
        # Generate some tasks
        current_time = 0.0
        all_tasks = []
        
        print("Simulating 10 minutes of hospital operation...")
        
        for minute in range(10):
            current_time = minute * 60.0
            tasks = generator.generate_tasks(current_time)
            all_tasks.extend(tasks)
            
            # Show critical tasks
            for task in tasks:
                if task.priority == 1:  # Critical task
                    print(f"CRITICAL TASK: {task.task_type} - {task.data_size_mb:.1f}MB")
        
        print(f"\nResults:")
        print(f"Total tasks generated: {len(all_tasks)}")
        print(f"Devices online: {len(generator.devices)}")
        
        # Count by priority
        critical = sum(1 for t in all_tasks if t.priority == 1)
        urgent = sum(1 for t in all_tasks if t.priority == 2)
        routine = sum(1 for t in all_tasks if t.priority == 3)
        
        print(f"Critical tasks: {critical}")
        print(f"Urgent tasks: {urgent}")
        print(f"Routine tasks: {routine}")
        
        print("\nTask Generator test completed successfully!")
        return True
        
    except Exception as e:
        print(f"Test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_task_generator()
    if success:
        print("\nNext: We'll build the compute nodes to process these tasks")
    else:
        print("\nCheck that config.py exists in the same directory as this test file")