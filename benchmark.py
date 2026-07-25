import os
import sys
import time
import argparse
import numpy as np

def run_benchmark(model_path, device_arg, num_runs, warmup_runs):
    # Check if file exists
    if not os.path.exists(model_path):
        print(f"\n[ERROR] Model file not found at: {os.path.abspath(model_path)}")
        print("Please copy your trained weight files into the 'models/' directory.")
        print("Expected files: 'lc_yolov8_s_100pct.pt' or 'lc_yolo26_m_100pct.pt'")
        sys.exit(1)

    print("\n" + "="*50)
    print("BPH-YOLO INFRASTRUCTURE BENCHMARK")
    print("="*50)
    
    # Import torch and ultralytics here to ensure we print load times
    print("Loading PyTorch and Ultralytics...")
    t_start = time.perf_counter()
    import torch
    from ultralytics import YOLO
    print(f"Libraries loaded in {time.perf_counter() - t_start:.2f}s")
    print(f"PyTorch Version: {torch.__version__}")
    
    # Device detection and selection
    cuda_available = torch.cuda.is_available()
    print(f"NVIDIA GPU (CUDA) physically available: {cuda_available}")
    if cuda_available:
        print(f"GPU Device Name: {torch.cuda.get_device_name(0)}")
        
    if device_arg.lower() == 'auto':
        device = 'cuda' if cuda_available else 'cpu'
    else:
        device = device_arg.lower()
        if device == 'cuda' and not cuda_available:
            print("[WARNING] CUDA was requested but torch.cuda.is_available() is False. Falling back to 'cpu'.")
            device = 'cpu'
            
    print(f"Selected Device for Benchmark: '{device.upper()}'")
    print(f"Loading model: {model_path} ...")
    
    # Create dummy image (standard YOLO size: 640x640x3)
    print("\nGenerating dummy 640x640 input image...")
    dummy_img = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)

    t_model_load = time.perf_counter()
    model = YOLO(model_path)
    
    # Try moving model to device and running a test pass to verify it works
    try:
        model.to(device)
        _ = model(dummy_img, verbose=False, device=device)
        print(f"Model loaded onto {device.upper()} successfully.")
    except Exception as e:
        if device == 'cuda':
            print(f"\n[WARNING] CUDA execution failed: {e}")
            print("Falling back to CPU...")
            device = 'cpu'
            model.to(device)
        else:
            raise e

    print(f"Model loaded onto final device {device.upper()} in {time.perf_counter() - t_model_load:.2f}s")
    
    # Warm-up phase
    print(f"Starting Warm-up Phase ({warmup_runs} iterations)...")
    for i in range(warmup_runs):
        _ = model(dummy_img, verbose=False, device=device)
    if device == 'cuda':
        torch.cuda.synchronize()
    print("Warm-up complete.")
    
    # Benchmark phase
    print(f"Starting Benchmark Phase ({num_runs} iterations)...")
    
    app_latencies = []
    preprocess_times = []
    inference_times = []
    postprocess_times = []
    
    for i in range(num_runs):
        t0 = time.perf_counter()
        
        # Run inference
        results = model(dummy_img, verbose=False, device=device)
        
        if device == 'cuda':
            torch.cuda.synchronize()
            
        t1 = time.perf_counter()
        
        # Calculate end-to-end application latency (includes PyTorch call overhead)
        app_latencies.append((t1 - t0) * 1000.0) # in ms
        
        # Extract Ultralytics internal speed measurements (in ms)
        if len(results) > 0 and hasattr(results[0], 'speed'):
            speed = results[0].speed
            preprocess_times.append(speed.get('preprocess', 0.0))
            inference_times.append(speed.get('inference', 0.0))
            postprocess_times.append(speed.get('postprocess', 0.0))
            
    # Calculate statistics
    mean_app = np.mean(app_latencies)
    std_app = np.std(app_latencies)
    fps_app = 1000.0 / mean_app
    
    print("\n" + "="*50)
    print("BENCHMARK RESULTS")
    print("="*50)
    print(f"Model:                {os.path.basename(model_path)}")
    print(f"Device:               {device.upper()}")
    print(f"Runs:                 {num_runs}")
    print("-"*50)
    print(f"App-Level Latency (End-to-End):")
    print(f"  Mean:               {mean_app:.2f} ms")
    print(f"  Std Dev:            {std_app:.2f} ms")
    print(f"  Throughput (FPS):   {fps_app:.2f} FPS")
    print("-"*50)
    
    if preprocess_times:
        mean_pre = np.mean(preprocess_times)
        mean_inf = np.mean(inference_times)
        mean_post = np.mean(postprocess_times)
        total_internal = mean_pre + mean_inf + mean_post
        fps_internal = 1000.0 / total_internal
        
        print("Model-Internal Latency (Ultralytics break-down):")
        print(f"  Pre-process:        {mean_pre:.2f} ms")
        print(f"  Inference:          {mean_inf:.2f} ms")
        print(f"  Post-process:       {mean_post:.2f} ms")
        print(f"  Total Internal:     {total_internal:.2f} ms (approx {fps_internal:.2f} FPS)")
    else:
        print("No model-internal speed breakdown available.")
    print("="*50 + "\n")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Benchmark BPH-YOLO models.")
    parser.add_argument('--model', type=str, default='models/lc_yolov8_s_100pct.pt',
                        help="Path to the model weight file (default: models/lc_yolov8_s_100pct.pt)")
    parser.add_argument('--device', type=str, default='auto',
                        choices=['auto', 'cpu', 'cuda'],
                        help="Device to run inference on (default: auto)")
    parser.add_argument('--runs', type=int, default=100,
                        help="Number of benchmark iterations (default: 100)")
    parser.add_argument('--warmup', type=int, default=10,
                        help="Number of warm-up iterations (default: 10)")
    
    args = parser.parse_args()
    run_benchmark(args.model, args.device, args.runs, args.warmup)
