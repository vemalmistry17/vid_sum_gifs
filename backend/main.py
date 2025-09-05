from fastapi import FastAPI, UploadFile, File
from fastapi.responses import FileResponse
from starlette.background import BackgroundTask
from vid_sum_gifs import memory_monitor_thread, process_batch, DEFAULT_CHUNKS
import os
import tempfile
import shutil

app = FastAPI()

def cleanup(temp_dir):
    shutil.rmtree(temp_dir)

@app.get("/")
def read_root():
    return {"message": "FastAPI backend is running"}

@app.post("/process/")
async def process_video(file: UploadFile = File(...)):
    temp_dir = tempfile.mkdtemp()
    input_path = os.path.join(temp_dir, file.filename)
    with open(input_path, "wb") as buffer:
        buffer.write(file.file.read())

    output_dir = os.path.join(temp_dir, "output")
    os.makedirs(output_dir)

    memory_monitor_thread(current_chunks=DEFAULT_CHUNKS)

    logs = []
    process_batch([input_path], output_dir, logs)

    filename = os.path.splitext(file.filename)[0]
    output_path = os.path.join(output_dir, f"{filename}.gif")

    return FileResponse(output_path, media_type="image/gif", filename=f"{filename}.gif", background=BackgroundTask(cleanup, temp_dir))