import os
import numpy as np
import torch
from tqdm import tqdm
from tracking_reid.libs.tracking.tracker import Tracker
from collections import defaultdict
from tracking_reid.libs.utils.roi_align_feature_extraction import extract_reid_features_at_roi

def convert_to_kitti_format(tracker_outputs, output_dir, sequence_name, sequence_scales):

    final_output_dir = os.path.join(output_dir, 'data')
    os.makedirs(final_output_dir, exist_ok=True)
    output_file = os.path.join(final_output_dir, f"{sequence_name:04d}.txt")
    
    try:
        with open(output_file, 'w') as f:
            # Sort frames for consistent output
            for frame_id in sorted(tracker_outputs.keys()):
                tracks = tracker_outputs[frame_id]
                
                # Handle both single track and multiple tracks
                if len(tracks.shape) == 1:
                    tracks = tracks.reshape(1, -1)
                
                scale_x, scale_y = sequence_scales[frame_id]
                for track in tracks:
                    if len(track) >= 6:
                        # Extract required info from [x1,y1,x2,y2,track_id,class_id] format
                        x1, y1, x2, y2, track_id, class_id = track[:6]
                        x1 /= scale_x
                        y1 /= scale_y
                        x2 /= scale_x
                        y2 /= scale_y
                        
                        # Determine class type (0 = Car, 1 = Pedestrian)
                        obj_type = "Pedestrian" if int(class_id) == 1 else "Car"
                        
                        # Set default values for KITTI format
                        truncated = -1
                        occluded = -1
                        alpha = -1
                        h, w, l = -1, -1, -1  # 3D size
                        x, y, z = -1, -1, -1  # 3D position
                        rotation_y = -1
                        
                        # Write in KITTI format (space-separated)
                        f.write(f"{frame_id} {int(track_id)} {obj_type} {truncated} {occluded} {alpha} "
                                f"{x1:.2f} {y1:.2f} {x2:.2f} {y2:.2f} {h} {w} {l} {x} {y} {z} {rotation_y} {rotation_y}\n")
        
        print(f"Successfully saved tracking results to {output_file}")
    except Exception as e:
        print(f"Error saving tracking results to {output_file}: {e}")
        # Create empty file to avoid issues
        with open(output_file, 'w') as f:
            pass

# Evaluate tracking using TrackEval
def evaluate_tracking(pred_dir, gt_dir, seqmap_file=None):
    """
    Evaluate tracking performance on KITTI dataset using TrackEval API
    
    Returns:
        metrics: Dictionary of simple metrics
    """
    try:
        import trackeval
        
        # Evaluation settings
        eval_config = {
            'USE_PARALLEL': False,
            'NUM_PARALLEL_CORES': 1,
            'PRINT_RESULTS': True,
            'PRINT_ONLY_COMBINED': True,
            'PRINT_CONFIG': True,
            'TIME_PROGRESS': True,
            'OUTPUT_SUMMARY': True,
            'OUTPUT_DETAILED': False,
            'PLOT_CURVES': False,
            'BREAK_ON_ERROR': True
        }
        
        # KITTI dataset settings
        dataset_config = {
            'GT_FOLDER': gt_dir,
            'TRACKERS_FOLDER': os.path.dirname(pred_dir),
            'TRACKERS_TO_EVAL': [os.path.basename(pred_dir)],
            'SPLIT_TO_EVAL': 'training',  # KITTI uses 'training' split
            'CLASSES_TO_EVAL': ['car', 'pedestrian'],  # KITTI classes
            'PRINT_CONFIG': True,
        }
        
        if seqmap_file and os.path.exists(seqmap_file):
            dataset_config['SEQMAP_FILE'] = seqmap_file
        
        # Run evaluation
        evaluator = trackeval.Evaluator(eval_config)
        dataset = trackeval.datasets.Kitti2DBox(dataset_config)  # Use KITTI dataset
        metrics = [
            trackeval.metrics.HOTA(),
            trackeval.metrics.CLEAR(),
            trackeval.metrics.Identity()
        ]
        
        results, _ = evaluator.evaluate([dataset], metrics)
        
        # Parse results - safe handling
        try:
            # Print results structure for debugging
            print("Results structure:", results.keys())
            
            # If results is a tuple, use first element
            if isinstance(results, tuple) and len(results) > 0:
                results = results[0]
            
            # Safely extract results
            tracker_name = os.path.basename(pred_dir)
            
            # Initialize metrics result
            metrics_result = {
                'IDF1': {
                    'car': 0.0,
                    'pedestrian': 0.0,
                    'average': 0.0
                }
            }

            if 'Kitti2DBox' in results and tracker_name in results['Kitti2DBox']:
                tracker_results = results['Kitti2DBox'][tracker_name]['COMBINED_SEQ']
                
                # Extract car results if available
                if 'car' in tracker_results:
                    car_results = tracker_results['car']
                    
                    if 'Identity' in car_results and 'IDF1' in car_results['Identity']:
                        metrics_result['IDF1']['car'] = car_results['Identity']['IDF1']
                
                # Extract pedestrian results if available
                if 'pedestrian' in tracker_results:
                    ped_results = tracker_results['pedestrian']
                    
                    if 'Identity' in ped_results and 'IDF1' in ped_results['Identity']:
                        metrics_result['IDF1']['pedestrian'] = ped_results['Identity']['IDF1']

                # Calculate averages
                metrics_result['IDF1']['average'] = (metrics_result['IDF1']['car'] + metrics_result['IDF1']['pedestrian']) / 2
            
            return metrics_result
        
        except Exception as e:
            print(f"Error during results parsing: {e}")
            print("Results type:", type(results))
            if hasattr(results, 'items'):
                print("Results keys:", results.keys())
            return {
                'IDF1': {'car': 0.0, 'pedestrian': 0.0, 'average': 0.0}
            }
        
    except Exception as e:
        print(f"Tracking evaluation failed: {e}")
        import traceback
        traceback.print_exc()
        return {
            'IDF1': {'car': 0.0, 'pedestrian': 0.0, 'average': 0.0}
        }

def track_sequence(model,batch,tracker=None,tracker_outputs=None,device='cuda:0',max_age=30,n_init=3):

    if (tracker is None) and (tracker_outputs is None):
        tracker = Tracker(
            model=model,
            max_age=max_age,
            n_init=n_init,
            max_iou_distance=0.5,
            max_cosine_distance=0.2,
            max_mahalanobis_distance=9.4877,
            nn_budget=100,
            use_cuda=True if device.type == 'cuda' else False,
        )
        tracker_outputs = {}

        # Set the trained model
        if model is not None:
            tracker.model = model.to(device)
            tracker.model.eval()
            tracker.device = device
    

    image = batch['images'].to(device)
    bboxes = [batch['bboxes'][0].detach().cpu().numpy()]
    classes = batch['classes'][0].detach().cpu().numpy()
    frame_id = batch['frame_ids'][0]

    # Update tracker with detections
    if len(bboxes) > 0:
        tracks = tracker.update(model, bboxes, classes, image)
    else:
        tracks = tracker.update(model, np.array([]),np.array([]), image)
    # Save results by frame
    if len(tracks) > 0:
        if isinstance(tracks, torch.Tensor): 
            tracker_outputs[frame_id] = tracks.detach().cpu().numpy()
        else: # If numpy
            tracker_outputs[frame_id] = tracks
    
    return tracker, tracker_outputs

def run_trackeval_evaluation(sequence_results, tracker_output_dir):
    """
    Helper function to run TrackEval on generated tracking results.
    """
    # Run evaluation if we have any valid tracking results
    if any(count > 0 for count in sequence_results.values()):
        print(f"\nRunning evaluation for tracker...")
        try:
            gt_dir = os.path.join("tracking_reid", "track_label")
            seqmap_file = os.path.join(gt_dir, "evaluate_tracking.seqmap.training")
            
            if not os.path.exists(gt_dir):
                print(f"Warning: Ground truth directory not found: {gt_dir}")
                return {'IDF1': {'car': 0.0, 'pedestrian': 0.0, 'average': 0.0}}
            
            results = evaluate_tracking(
                pred_dir=tracker_output_dir,
                gt_dir=gt_dir,
                seqmap_file=seqmap_file if os.path.exists(seqmap_file) else None
            )
            
            print(f"  Evaluation Results:")
            print(f"  Car IDF1: {results['IDF1']['car']:.4f}")
            print(f"  Pedestrian IDF1: {results['IDF1']['pedestrian']:.4f}")
            print(f"  Average IDF1: {results['IDF1']['average']:.4f}")
            return results
            
        except Exception as e:
            print(f"Error during evaluation for tracking: {e}")
            import traceback
            traceback.print_exc()
            return {'IDF1': {'car': 0.0, 'pedestrian': 0.0, 'average': 0.0}}
    else:
        print(f"No valid tracking results found. Skipping evaluation.")
        return {'IDF1': {'car': 0.0, 'pedestrian': 0.0, 'average': 0.0}}


def evaluate_model(model,val_loader,output_dir,device,max_age=30,n_init=3):

    if val_loader.batch_size != 1:
        raise ValueError(f"val_loader batch_size must be 1 for sequential evaluation. Got {val_loader.batch_size}")

    model.eval()
    sequence_results = {}
    current_sequence_id = None
    tracker = None
    tracker_outputs = None

    sequence_scales = {}

    tracker_output_dir = os.path.join(output_dir, "tracking")
    os.makedirs(tracker_output_dir, exist_ok=True)

    for batch in tqdm(val_loader, desc="Feature extraction"):

        seq_id = batch['seq_ids'][0]

        if current_sequence_id is None: ## Frist sequence
            current_sequence_id = seq_id
            print(f"--- Processing Sequence ID: {seq_id} ---")

        elif current_sequence_id != seq_id:

            ## Handling previous tracking results
            previous_sequence_id = current_sequence_id
            if len(tracker_outputs) > 0:
                convert_to_kitti_format(tracker_outputs, tracker_output_dir, previous_sequence_id, sequence_scales)
                sequence_results[f"{previous_sequence_id:04d}"] = len(tracker_outputs)        
            else:
                print(f"  Warning: No tracking results for sequence {previous_sequence_id:04d}")
                sequence_results[f"{previous_sequence_id:04d}"] = 0
            
            ## New sequence incoming
            current_sequence_id = seq_id
            print(f"--- Processing Sequence ID: {seq_id} ---")
            tracker = None # Re-Initialize tracker
            tracker_outputs = None # Re-Initialize tracker outputs
            sequence_scales = {} # Re-Initialize sequence scale factor

        batch_size = len(batch['seq_ids'])
        for b_idx in range(batch_size):
            frame_id = batch['frame_ids'][b_idx]
            sequence_scales[frame_id] = (batch['scale_xs'][b_idx], batch['scale_ys'][b_idx])
        tracker, tracker_outputs = track_sequence(model,batch,tracker,tracker_outputs,device,max_age,n_init)

    ## Last sequences
    if len(tracker_outputs) > 0:
        convert_to_kitti_format(tracker_outputs, tracker_output_dir, seq_id, sequence_scales)
        sequence_results[f"{seq_id:04d}"] = len(tracker_outputs)
    else:
        print(f"  Warning: No tracking results for sequence {seq_id:04d}")
        sequence_results[f"{seq_id:04d}"] = 0
        
    return run_trackeval_evaluation(sequence_results, tracker_output_dir)

def evaluate_model_V2(model, val_loader, output_dir, device, max_age=30, n_init=3):
    """
    Optimized evaluation pipeline decoupling feature extraction from tracking.
    """
    model.eval()

    feature_cache = defaultdict(dict) # feature_cache[seq_id][frame_id] = {bboxes, classes, features}

    with torch.no_grad():
        for batch in tqdm(val_loader, desc="Feature extraction V2"):
            images = batch['images'].to(device)
            reid_feature_map = model(images)

            # Deconstruct batch into individual frames for caching
            batch_size = len(batch['seq_ids'])
            for b_idx in range(batch_size):
                seq_id = batch['seq_ids'][b_idx]
                frame_id = batch['frame_ids'][b_idx]
                bbox_single = batch['bboxes'][b_idx]
                class_single = batch['classes'][b_idx].detach().cpu().numpy()

                scale_x_single = batch['scale_xs'][b_idx]
                scale_y_single = batch['scale_ys'][b_idx]

                if len(bbox_single) == 0:
                    feature_cache[seq_id][frame_id] = {
                        'bboxes': np.empty((0, 4)),
                        'classes': np.empty((0,)),
                        'features': np.empty((0, 128), dtype=np.float32),
                        'scale_x': scale_x_single,
                        'scale_y': scale_y_single
                    }
                    continue

                single_feat_map = reid_feature_map[b_idx:b_idx+1]
                features = extract_reid_features_at_roi(
                    single_feat_map, 
                    [bbox_single], 
                    scale_factor=8,
                    output_size=(7, 7),
                    sampling_ratio=2
                )
                
                feature_cache[seq_id][frame_id] = {
                    'bboxes': bbox_single.detach().cpu().numpy(),
                    'classes': class_single,
                    'features': features.cpu(),
                    'scale_x': scale_x_single,
                    'scale_y': scale_y_single
                }

    # Monitoring Caching logic
    print("\n>>> Feature Caching Summary:")
    total_cached_frames = 0
    for seq_id in sorted(feature_cache.keys()):
        num_frames = len(feature_cache[seq_id])
        total_cached_frames += num_frames
        print(f"  Sequence {seq_id:04d}: {num_frames} frames successfully cached.")
    print(f"  Total cached frames across all sequences: {total_cached_frames}\n")

    sequence_results = {}
    tracker_output_dir = os.path.join(output_dir, "tracking")
    os.makedirs(tracker_output_dir, exist_ok=True)

    for seq_id in sorted(feature_cache.keys()):
        print(f"--- Processing Sequence ID: {seq_id}---")
        
        tracker = Tracker(
            model=None, 
            max_age=max_age,
            n_init=n_init,
            max_iou_distance=0.5,
            max_cosine_distance=0.2,
            max_mahalanobis_distance=9.4877,
            nn_budget=100,
            use_cuda=False 
        )
        tracker_outputs = {}
        sequence_scales = {}  # To pass into convert_to_kitti_format

        # Guarantee sequential tracking by sorting frame IDs
        frame_dict = feature_cache[seq_id]
        for frame_id in sorted(frame_dict.keys()):
            frame_data = frame_dict[frame_id]
            sequence_scales[frame_id] = (frame_data['scale_x'], frame_data['scale_y'])

            # Inject features to update tracker without model inference
            tracks = tracker.update_with_features(
                bboxes=frame_data['bboxes'],
                classes=frame_data['classes'],
                pre_features=frame_data['features']
            )
            
            if len(tracks) > 0:
                tracker_outputs[frame_id] = tracks
        
        # Convert and save tracking results to KITTI format
        if len(tracker_outputs) > 0:
            convert_to_kitti_format(tracker_outputs, tracker_output_dir, seq_id, sequence_scales)
            sequence_results[f"{seq_id:04d}"] = len(tracker_outputs)
        else:
            print(f"  Warning: No tracking results for sequence {seq_id:04d}")
            sequence_results[f"{seq_id:04d}"] = 0

    return run_trackeval_evaluation(sequence_results, tracker_output_dir)