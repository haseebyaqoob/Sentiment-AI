"""
Quick test to verify Celery can dispatch and process tasks
Run this while Celery worker is running
"""

import sys
import time
from pathlib import Path

# Add current directory to path
sys.path.insert(0, str(Path(__file__).parent))

def test_celery_dispatch():
    print("="*60)
    print("TESTING CELERY TASK DISPATCH")
    print("="*60)
    
    try:
        # Import the Celery task
        print("\n1. Importing Celery task...")
        from tasks import run_sentiment_pipeline, celery_app
        print("   [OK] Task imported successfully")
        
        # Create a test job
        print("\n2. Creating test job...")
        test_job_id = "test-job-123"
        test_urls = ["https://example.com"]
        test_config = {}
        
        # Dispatch the task
        print("\n3. Dispatching task to Celery...")
        result = run_sentiment_pipeline.apply_async(
            args=[test_job_id, test_urls, test_config],
            task_id=test_job_id,
            queue='high_priority'
        )
        
        print(f"   [OK] Task dispatched!")
        print(f"   Task ID: {result.id}")
        print(f"   Task State: {result.state}")
        
        # Wait and check status
        print("\n4. Monitoring task status...")
        for i in range(10):
            time.sleep(2)
            state = result.state
            print(f"   [{i*2}s] Task state: {state}")
            
            if state == 'SUCCESS':
                print("\n   [SUCCESS] Task completed!")
                print(f"   Result: {result.result}")
                return True
            elif state == 'FAILURE':
                print("\n   [ERROR] Task failed!")
                print(f"   Error: {result.info}")
                return False
            elif state != 'PENDING':
                print(f"   Task is processing... ({state})")
        
        print("\n   [WARNING] Task still pending after 20 seconds")
        print("   This suggests Celery worker is not picking up tasks")
        return False
        
    except Exception as e:
        print(f"\n   [ERROR] Test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def check_celery_worker():
    """Check if Celery worker is running and responsive"""
    print("\n" + "="*60)
    print("CHECKING CELERY WORKER")
    print("="*60)
    
    try:
        from tasks import celery_app
        
        inspect = celery_app.control.inspect()
        
        # Check active workers
        print("\n1. Checking for active workers...")
        active = inspect.active()
        
        if active:
            print(f"   [OK] Found {len(active)} active worker(s):")
            for worker_name in active.keys():
                print(f"   - {worker_name}")
        else:
            print("   [ERROR] No active workers found!")
            print("\n   ACTION REQUIRED:")
            print("   1. Open a new terminal")
            print("   2. Navigate to: D:\\AGNETIC AI\\4_Src_Code")
            print("   3. Run: celery -A tasks worker --loglevel=info --pool=solo")
            return False
        
        # Check registered tasks
        print("\n2. Checking registered tasks...")
        registered = inspect.registered()
        
        if registered:
            for worker_name, tasks in registered.items():
                print(f"   Worker: {worker_name}")
                pipeline_tasks = [t for t in tasks if 'pipeline' in t]
                if pipeline_tasks:
                    print(f"   [OK] Found pipeline tasks:")
                    for task in pipeline_tasks:
                        print(f"     - {task}")
                else:
                    print("   [WARNING] No pipeline tasks registered!")
        
        return True
        
    except Exception as e:
        print(f"   [ERROR] Failed to check worker: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    # First check if worker is running
    worker_ok = check_celery_worker()
    
    if worker_ok:
        print("\n" + "="*60)
        input("Press Enter to test task dispatch...")
        
        # Test task dispatch
        success = test_celery_dispatch()
        
        if success:
            print("\n" + "="*60)
            print("ALL TESTS PASSED!")
            print("Your Celery setup is working correctly.")
            print("="*60)
        else:
            print("\n" + "="*60)
            print("TESTS FAILED")
            print("Check the errors above and fix them.")
            print("="*60)
    else:
        print("\n" + "="*60)
        print("START CELERY WORKER FIRST!")
        print("="*60)