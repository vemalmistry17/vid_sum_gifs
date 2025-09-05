import os
import subprocess
import imageio
import numpy as np
import cv2
import time
from concurrent.futures import ThreadPoolExecutor
import tempfile
import asyncio
import logging
import math
from datetime import datetime, timedelta
import psutil
import json
import threading
import argparse

def calculate_video_duration(path):
  try:
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    duration = total_frames / fps

    cap.release()
    return math.floor(duration), fps, int(total_frames)
  except Exception as e:
    print(f"Error calculating video info for {path}: {e}")
    return 0, 0, 0

def calculate_time_difference(start_time, end_time):
    start_datetime = datetime.strptime(start_time, "%H:%M:%S.%f")
    end_datetime = datetime.strptime(end_time, "%H:%M:%S.%f")
    time_difference = end_datetime - start_datetime
    return time_difference.total_seconds()


def format_time(time_seconds):
    """
    Format time in seconds into a time string with milliseconds.

    Args:
        time_seconds (float): Time in seconds.

    Returns:
        str: Time formatted as a string.
    """
    formatted_time = str(timedelta(seconds=time_seconds)).split('.', 1)[0] + ".000"
    if formatted_time[0] == "0":
        formatted_time = "0" + formatted_time
    return formatted_time


def split_video_into_chunks(MAX_NUM_CHUNKS, total_duration):
    """
    Split the video duration into equal chunks.

    Args:
        MAX_NUM_CHUNKS (int): Maximum number of chunks.
        total_duration (float): Total duration of the video.

    Returns:
        tuple: Lists of start times and end times for each chunk.
    """
    chunk_duration = total_duration / MAX_NUM_CHUNKS
    start_times = []
    end_times = []
    for i in range(MAX_NUM_CHUNKS):
        start_time_seconds = i * chunk_duration
        end_time_seconds = (i + 1) * chunk_duration if i != MAX_NUM_CHUNKS else total_duration
        start_times.append(format_time(start_time_seconds))
        end_times.append(format_time(end_time_seconds))
    return start_times, end_times


def adjust_end_times(start_times, end_times, max_duration=24):
    """
    Adjust end times so that no time difference exceeds the max_duration.

    Args:
        start_times (list): List of start times.
        end_times (list): List of end times.
        max_duration (int, optional): Maximum duration in seconds. Defaults to 24.

    Returns:
        list: Adjusted end times.
    """
    time_differences = [calculate_time_difference(start, end) for start, end in zip(start_times, end_times)]
    max_difference = max(time_differences)
    if max_difference > max_duration:
        for i in range(len(end_times)):
            end_datetime = datetime.strptime(end_times[i], "%H:%M:%S.%f")
            start_datetime = datetime.strptime(start_times[i], "%H:%M:%S.%f")
            adjusted_end_time = start_datetime + timedelta(seconds=max_duration)
            end_times[i] = adjusted_end_time.strftime("%H:%M:%S.%f")[:-3]
    return end_times


#  ------------------ MEMORY / CPU / GPU MONITORING ------------------ #


def monitor_load_and_adjust_chunks(current_chunks):
    """
    Monitor memory usage and adjust the number of chunks dynamically.

    Args:
        current_chunks (int): Current number of chunks.

    Returns:
        int: Adjusted number of chunks.
    """
    memory_info = psutil.virtual_memory()
    if memory_info.percent > MEMORY_THRESHOLD:
        print(f"Memory usage high: {memory_info.percent}%. Reducing chunks to avoid overload.")
        return max(1, current_chunks - 1)  # Reduce chunks but never go below 1
    return current_chunks  # No adjustment if below the threshold

def memory_monitor_thread(current_chunks):
    """
    Start a background thread to monitor memory usage.
    """
    def monitor():
        nonlocal current_chunks
        while True:
            current_chunks = monitor_load_and_adjust_chunks(current_chunks)
            time.sleep(1)  # Add a sleep to avoid CPU overuse
    monitor_thread = threading.Thread(target=monitor, daemon=True)
    monitor_thread.start()

def get_optimal_worker_count():
    """
    Calculate the optimal number of workers for thread execution based on CPU, GPU, and memory resources.

    Returns:
        int: Optimal number of workers.
    """
    cpu_count = os.cpu_count()
    #gpus = pynvml.nvmlDeviceGetCount()
    #gpu_memory_total = sum([pynvml.nvmlDeviceGetMemoryInfo(pynvml.nvmlDeviceGetHandleByIndex(i)).total for i in range(gpus)])
    system_memory_total = psutil.virtual_memory().total
    return cpu_count #min(cpu_count, gpus, int(system_memory_total / (gpu_memory_total // gpus)))



def log_cpu_and_gpu_usage():
    """
    Log the CPU and GPU usage during video processing.

    Returns:
        tuple: (cpu_usage, gpu_info)
    """
    cpu_usage = psutil.cpu_percent(interval=None)
    '''
    gpus = pynvml.nvmlDeviceGetCount()
    gpu_info = []
    for i in range(gpus):
        handle = pynvml.nvmlDeviceGetHandleByIndex(i)
        utilization = pynvml.nvmlDeviceGetUtilizationRates(handle)
        memory = pynvml.nvmlDeviceGetMemoryInfo(handle)
        gpu_info.append({
            'id': i,
            'gpu_load': utilization.gpu,
            'memory_used': memory.used / (1024 ** 2),
            'memory_total': memory.total / (1024 ** 2)
        })
    '''
    return cpu_usage#, gpu_info

#  Initialize NVML
#pynvml.nvmlInit()

CONCURRENCY_LIMIT = 5
GPU_ENABLED = True
MAX_DURATION = 10
MAX_LOOP = 1
MEMORY_THRESHOLD = 80  # Memory usage threshold in percentage
DEFAULT_CHUNKS = 5
semaphore = asyncio.Semaphore(CONCURRENCY_LIMIT)

def calc_max_chunk_tiles(total_duration):
    """
    Determine the maximum number of chunks and tiles based on the total duration of a video.

    Parameters:
    total_duration (int): The total duration of the video in seconds.

    Returns:
    tuple: A tuple containing two integers:
        - MAX_NUM_CHUNKS (int): The maximum number of chunks the video should be split into.
        - MAX_TILES (int): The maximum number of tiles for the final output.

    This function uses predefined ranges to determine the appropriate values for
    MAX_NUM_CHUNKS and MAX_TILES based on the given total_duration. If the duration
    exceeds all predefined ranges, it defaults to 25 for both MAX_NUM_CHUNKS and MAX_TILES.
    """
    ranges = [
        (20, 2, 2),
        (40, 4, 4),
        (60, 6, 6),
        (80, 8, 8),
        (90, 9, 9),
        (120, 12, 12),
        (240, 12, 12),
        (300, 15, 15)
    ]

    for upper_bound, max_chunks, max_tiles in ranges:
        if total_duration <= upper_bound:
            print(max_chunks, max_tiles)
            return max_chunks, max_tiles

    # Default case if total_duration is greater than all upper bounds
    max_chunks = 25
    max_tiles = 25
    print(max_chunks, max_tiles)

    return max_chunks, max_tiles


def create_gifs(video_path, start_times, end_times, output_folder, gpu_enabled=False):
    """
    Create GIFs from the given video chunks.

    Args:
        video_path (str): Path to the video file.
        start_times (list): List of start times for chunks.
        end_times (list): List of end times for chunks.
        output_folder (str): Folder to save the output GIFs.
        gpu_enabled (bool, optional): Whether to use GPU for acceleration. Defaults to False.
    """
    def create_single_gif(index, start_time, end_time):

        output_gif = os.path.join(output_folder,
                                  f"{os.path.splitext(os.path.basename(video_path))[0]}_{index}.gif")
        print(f"Creating GIF {output_gif}...")
        try:
            # Check video resolution
            cap = cv2.VideoCapture(video_path)
            width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
            height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)

            frames = []
            while True:
              ret, frame = cap.read()
              if not ret:
                break
            frames.append(frame)
            cap.release()

            # Simplified ffmpeg command for low-resolution videos
            if width <= 320 and height <= 240:
                ffmpeg_command = [
                    "ffmpeg",
                    "-y",
                    "-i", video_path,
                    "-ss", start_time,
                    "-to", end_time,
                    "-vf", "fps=10,scale=320:-1",
                    output_gif
                ]
            else:
                #"-hwaccel", "cuda" if gpu_enabled else "none",
                #"-c:v", "h264_cuvid" if gpu_enabled else "libx264",  # NVDEC for decoding
                #"split[s0][s1];[s0]palettegen[p];[s1][p]paletteuse",

                ffmpeg_command = [
                    "ffmpeg",
                    "-y",
                    "-err_detect", "ignore_err",
                    "-ss", start_time,
                    "-i", video_path,
                    "-to", end_time,
                    "-filter_complex", "[0:v]fps=10,scale=320:-1,split[x][y];[x]palettegen[p];[y][p]paletteuse",
                    "-loop", "0",
                    output_gif
                ]

            subprocess.run(ffmpeg_command, check=True, timeout=600)  # Timeout set to 10 minutes

        except subprocess.TimeoutExpired:
            print(f"Timeout error while processing {output_gif}. Skipping GIF creation.")
        except subprocess.CalledProcessError as e:
            print(f"Error creating GIF {output_gif}: {e}")
        except Exception as e:
            print(f"Unexpected error creating GIF {output_gif}: {e}")
    '''
    # Process GIFs sequentially
    for i, (start, end) in enumerate(zip(start_times, end_times), start=1):
        create_single_gif(i, start, end)
    '''
    # Process GIFs in parallel
    with ThreadPoolExecutor(max_workers=int(os.cpu_count() * 0.75)) as executor:
        executor.map(create_single_gif, range(1, len(start_times) + 1), start_times, end_times)


def create_tiles(final_folder, max_tiles, max_duration, max_loop, filename, output_gif_folder, batch_size=50):

    gif_files = [file for file in os.listdir(output_gif_folder) if file.lower().endswith(".gif")]
    gif_files = gif_files[:min(25, len(gif_files))]

    if not gif_files:
        print("No GIF files found in the output folder.")
        return

    # Initialize readers for the GIF files
    gif_readers = []
    for gif_file in gif_files:
        try:
            reader = imageio.get_reader(os.path.join(output_gif_folder, gif_file))
            gif_readers.append(reader)
        except Exception as e:
            print(f"Error reading GIF {gif_file}: {e}")
    if not gif_readers:
        print("No valid GIF readers were created.")
        return

    try:
        # Determine the common frame shape and number of frames
        common_shape = gif_readers[0].get_next_data().shape
        number_of_frames = min(reader.get_length() for reader in gif_readers)
    except Exception as e:
        print(f"Error determining common frame shape or number of frames: {e}")
        return
    num_rows = int(np.ceil(np.sqrt(len(gif_readers))))
    num_cols = int(np.ceil(len(gif_readers) / num_rows))
    output_gif_path = f"{final_folder}/{filename}.gif"
    with imageio.get_writer(output_gif_path, duration=max_duration, loop=max_loop) as new_gif:
        for batch_start in range(0, number_of_frames, batch_size):
            images_batch = []
            for frame_number in range(batch_start, min(batch_start + batch_size, number_of_frames)):
                images = []
                for reader in gif_readers:
                    try:
                        image = reader.get_data(frame_number)
                    except (EOFError, IndexError):
                        image = np.zeros(common_shape, dtype=np.uint8)

                    if image.shape != common_shape:
                        padded_image = np.zeros(common_shape, dtype=image.dtype)
                        padded_image[:image.shape[0], :image.shape[1], :image.shape[2]] = image
                        image = padded_image

                    images.append(image)

                while len(images) < len(gif_readers):
                    images.append(np.zeros(common_shape, dtype=np.uint8))

                # Confirm all shapes are identical before stacking
                for idx, img in enumerate(images):
                    if img.shape != common_shape:
                        print(f"Image {idx} shape mismatch: {img.shape} vs {common_shape}")

                row_images = []
                for i in range(0, len(images), num_cols): ########### 4 then 8 ????
                    row = np.hstack(images[i:i + num_cols])
                    row_images.append(row)
                final_frame = np.vstack(row_images) ######### 2 then 3 ????
                images_batch.append(final_frame)

            # Write batch to GIF
            for image in images_batch:
                new_gif.append_data(image)

# --- Process Video in Batches (Parallel Video Processing) ---
def process_batch(video_paths, final_folder, logs):
    def process_video(video_path):
        filename = os.path.splitext(os.path.basename(video_path))[0]
        #try:
        if True:
            start_time = time.time()
            file_size = os.path.getsize(video_path)

            if file_size < 500 * 1024 * 1024: # Less than 500MB
                max_workers = int(os.cpu_count() * 0.3)
            elif file_size < 1 * 1024 * 1024 * 1024: # 500MB - 1GB
                max_workers = int(os.cpu_count() * 0.5)
            else:
                max_workers = os.cpu_count()

            print(f"Processing {filename} with {max_workers}...")

            print(f"Calculating video duration for {filename}...")
            total_duration, fps, total_frames = calculate_video_duration(video_path)

            if total_duration == 0:
                print(f"Skipping video {video_path} due to corruption.")
                return

            # Process only the first 10 minutes if video is longer than 30 minutes
            max_process_duration = 600
            long_video_threshold = 1800
            if total_duration > long_video_threshold:
                total_duration = max_process_duration

            max_chunks, max_tiles = calc_max_chunk_tiles(total_duration)

            # Adjust chunks based on memory load
            max_chunks = monitor_load_and_adjust_chunks(max_chunks)

            # Split video into chunks
            start_times, end_times = split_video_into_chunks(max_chunks, total_duration)
            end_times = adjust_end_times(start_times, end_times, MAX_DURATION)

            #with tempfile.TemporaryDirectory() as output_gif_folder:
            output_gif_folder = os.path.join(final_folder, os.path.splitext(filename)[0])
            os.makedirs(output_gif_folder, exist_ok=True)
            create_gifs(video_path, start_times, end_times, output_gif_folder, GPU_ENABLED) # TODO THIS LINE
            create_tiles(final_folder, max_tiles, MAX_DURATION, MAX_LOOP, filename, output_gif_folder)
            time_elapsed = time.time() - start_time
            cpu_usage = log_cpu_and_gpu_usage()
            logs.append({
                'filename': filename,
                'total_duration': total_duration,
                'fps': fps,
                'total_frames': total_frames,
                'cpu_usage': cpu_usage,
                'time_elapsed': time_elapsed
            })

            print(f"Finished processing {filename}. Time elapsed: {time_elapsed:.2f} seconds")
    '''
        except Exception as e:
            print(f"Error processing {video_path}: {e}")
    '''

    for i in video_paths:
        process_video(i)