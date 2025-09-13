#!/usr/bin/env python
import os
import sys
import json
import time
import uuid
import logging
import traceback
import urllib.request
import tempfile
import asyncio
import base64
from typing import Dict, List, Any, Optional
from datetime import datetime

import uvicorn
import boto3
from fastapi import FastAPI, Request, HTTPException, BackgroundTasks
from fastapi.responses import JSONResponse

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# AWS Configuration
AWS_REGION = os.environ.get('AWS_REGION', 'ap-south-1')
S3_BUCKET = os.environ.get('S3_BUCKET', 'transcription-audio-files')
S3_PREFIX = 'label-studio-transcriptions/'

# Initialize AWS clients
try:
    s3_client = boto3.client('s3', region_name=AWS_REGION)
    transcribe_client = boto3.client('transcribe', region_name=AWS_REGION)
    logger.info("AWS clients initialized successfully")
except Exception as e:
    logger.error(f"Error initializing AWS clients: {e}")
    raise

# Create a FastAPI app
app = FastAPI()

# Store job information - global cache to track jobs by task_id
transcription_jobs = {}
task_to_job_mapping = {}

class TranscriptionJob:
    def __init__(self, task_id: str, job_name: str, audio_url: str):
        self.task_id = task_id
        self.job_name = job_name
        self.audio_url = audio_url
        self.status = "IN_PROGRESS"
        self.result = None
        self.start_time = time.time()
        self.last_updated = time.time()
        
    def elapsed_time(self):
        return time.time() - self.start_time

# Background tasks for asynchronous processing
background_tasks = set()

# Global error handler
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.error(f"Unhandled exception: {str(exc)}")
    logger.error(traceback.format_exc())
    return JSONResponse(
        status_code=500,
        content={"message": f"Server error: {str(exc)}"}
    )

# Simple root endpoint
@app.get("/")
@app.post("/")
def read_root(request: Request):
    logger.info(f"Root endpoint called with method: {request.method}")
    return {"message": "AWS Transcribe ML Backend with Speaker Diarization is running"}

# Define setup response data - we'll reuse this for multiple endpoints
def get_setup_data():
    return {
        "model_version": "aws_transcribe_diarization_v1",
        "title": "AWS Transcribe with Speaker Diarization",
        "description": "Transcribes audio files with speaker diarization using AWS Transcribe",
        "input_interfaces": [
            {
                "type": "audio",
                "name": "audio",
                "description": "Audio files for transcription"
            }
        ],
        "input_values": {
            "audio": {"type": "url", "name": "audio", "required": True}
        },
        "output_interfaces": [
            {
                "name": "speaker",
                "type": "labels",
                "description": "Speaker labels for audio segments"
            },
            {
                "name": "transcription",
                "type": "textarea",
                "description": "Transcribed text for audio segments"
            }
        ],
        "output_values": {
            "speaker": {"type": "labels"},
            "transcription": {"type": "text"}
        }
    }

# IMPORTANT: Add all the setup endpoints required by Label Studio
@app.get("/setup")
@app.post("/setup")
async def setup(request: Request):
    logger.info(f"Setup endpoint called with method: {request.method}")
    return get_setup_data()

@app.get("/setup/setup")
@app.post("/setup/setup")
async def setup_setup(request: Request):
    logger.info(f"Setup/setup endpoint called with method: {request.method}")
    return get_setup_data()

@app.get("/setup/health")
@app.post("/setup/health")
def setup_health(request: Request):
    logger.info(f"Setup/health endpoint called with method: {request.method}")
    return {"status": "UP"}

# Standard health check endpoint
@app.get("/health")
@app.post("/health")
def health_check(request: Request):
    logger.info(f"Health check called with method: {request.method}")
    return {"status": "UP"}

# Support for Data Explorer API
@app.get("/data-explorer")
@app.post("/data-explorer")
async def data_explorer(request: Request):
    logger.info(f"Data explorer endpoint called with method: {request.method}")
    return {
        "available": True,
        "results": []
    }

# Job status endpoint - this allows checking job status without triggering new processing
@app.get("/job_status/{task_id}")
@app.post("/job_status/{task_id}")
async def job_status(task_id: str):
    if task_id in task_to_job_mapping:
        job_name = task_to_job_mapping[task_id]
        job = transcription_jobs.get(job_name)
        if job:
            elapsed_time = job.elapsed_time()
            return {
                "status": job.status,
                "elapsed_seconds": elapsed_time,
                "job_name": job_name
            }
    return {"status": "NOT_FOUND"}

async def prepare_audio_for_transcription(url: str) -> str:
    """Process an audio URL and return an S3 URI ready for AWS Transcribe"""
    logger.info(f"Processing audio from: {url}")

    # Check for Label Studio's internal URL format
    if url.startswith('/tasks/'):
        logger.warning(f"Label Studio internal URL detected: {url}")
        # We can't process this directly, return a specific error
        raise ValueError(f"Cannot process Label Studio internal URL. Please use direct S3 URLs, HTTP URLs, or upload files directly.")

    # Check if this is already an S3 URL
    if url.startswith('s3://'):
        logger.info("URL is already an S3 URI")
        return url

    # For presigned S3 URLs
    if 'amazonaws.com' in url and '.s3.' in url:
        try:
            # Extract bucket and key from presigned URL
            parts = url.split('?')[0].split('/')
            s3_index = next(i for i, part in enumerate(parts) if '.s3.' in part)
            bucket = parts[s3_index].split('.s3.')[0]
            key = '/'.join(parts[s3_index+1:])

            logger.info(f"Extracted bucket: {bucket}, key: {key} from presigned URL")
            return f"s3://{bucket}/{key}"
        except Exception as e:
            logger.warning(f"Failed to extract bucket/key from presigned URL: {e}")

    # For regular URLs (http/https), download and upload to S3
    try:
        # Create a temporary file
        temp_file = tempfile.NamedTemporaryFile(delete=False, suffix='.mp3')
        temp_file_path = temp_file.name
        temp_file.close()

        # Download the file
        logger.info(f"Downloading audio to temporary file: {temp_file_path}")
        urllib.request.urlretrieve(url, temp_file_path)
 
        # Upload to S3
        object_name = f"{S3_PREFIX}{uuid.uuid4()}.mp3"
        logger.info(f"Uploading to S3: s3://{S3_BUCKET}/{object_name}")
        s3_client.upload_file(temp_file_path, S3_BUCKET, object_name)
        return f"s3://{S3_BUCKET}/{object_name}"
    except Exception as e:
        logger.error(f"Failed to process audio URL: {e}")
        raise

async def start_transcription_job(s3_uri: str, task_id: str, audio_url: str) -> str:
    """Start an AWS Transcribe job with speaker diarization and return the job name"""
    job_name = f"label-studio-{uuid.uuid4()}"

    try:
        logger.info(f"Starting transcription job {job_name} for {s3_uri}")

        # Configure speaker diarization settings
        settings = {
            'ShowSpeakerLabels': True,
            'MaxSpeakerLabels': 10  # Adjust based on your needs
        }

        # Extract media format from the URI
        media_format = s3_uri.split('.')[-1].lower()
        if media_format not in ['mp3', 'mp4', 'wav', 'flac', 'ogg', 'amr', 'webm']:
            media_format = 'mp3'  # Default to mp3 if we can't determine format

        response = transcribe_client.start_transcription_job(
            TranscriptionJobName=job_name,
            Media={'MediaFileUri': s3_uri},
            MediaFormat=media_format,
            LanguageCode='en-US',  # You can make this configurable
            OutputBucketName=S3_BUCKET,
            OutputKey=f"{S3_PREFIX}output/{job_name}.json",
            Settings=settings
        )

        # Store job information
        job = TranscriptionJob(task_id, job_name, audio_url)
        transcription_jobs[job_name] = job
        task_to_job_mapping[task_id] = job_name

        logger.info(f"Transcription job started: {job_name}")
        return job_name
    except Exception as e:
        logger.error(f"Failed to start transcription job: {e}")
        raise

async def get_transcription_result(job_name: str) -> dict:
    """Get the transcription result from a completed job with speaker diarization"""
    try:
        response = transcribe_client.get_transcription_job(
            TranscriptionJobName=job_name
        )

        status = response['TranscriptionJob']['TranscriptionJobStatus']

        if status == 'COMPLETED':
            # Get the transcript file URL
            transcript_uri = response['TranscriptionJob']['Transcript']['TranscriptFileUri']

            # If this is an S3 URL, we can get it directly from S3
            if 'amazonaws.com' in transcript_uri:
                object_key = f"{S3_PREFIX}output/{job_name}.json"
                response = s3_client.get_object(Bucket=S3_BUCKET, Key=object_key)
                transcript_data = json.loads(response['Body'].read().decode('utf-8'))
                return transcript_data
            else:
                # Download the transcript file
                with urllib.request.urlopen(transcript_uri) as f:
                    transcript_data = json.loads(f.read().decode('utf-8'))
                    return transcript_data
        elif status == 'FAILED':
            error = response['TranscriptionJob'].get('FailureReason', 'Unknown failure')
            raise Exception(f"Transcription job failed: {error}")
        else:
            return None  # Job still in progress
    except Exception as e:
        logger.error(f"Failed to get transcription result: {e}")
        raise

async def poll_transcription_job(job_name: str, max_retries: int = 60, delay: int = 5) -> dict:
    """Poll the transcription job until it completes or fails"""
    for i in range(max_retries):
        try:
            response = transcribe_client.get_transcription_job(
                TranscriptionJobName=job_name
            )
 
            status = response['TranscriptionJob']['TranscriptionJobStatus']
            
            # Update job status for immediate feedback
            if job_name in transcription_jobs:
                transcription_jobs[job_name].last_updated = time.time()

            if status == 'COMPLETED':
                logger.info(f"Job {job_name} completed")
                return await get_transcription_result(job_name)
            elif status == 'FAILED':
                error = response['TranscriptionJob'].get('FailureReason', 'Unknown failure')
                if job_name in transcription_jobs:
                    transcription_jobs[job_name].status = "FAILED"
                raise Exception(f"Transcription job failed: {error}")
            else:
                logger.info(f"Job {job_name} still in progress, polling again in {delay} seconds")
                await asyncio.sleep(delay)
        except Exception as e:
            if "not found" in str(e).lower():
                logger.error(f"Job {job_name} not found")
                raise
            logger.error(f"Error polling job {job_name}: {e}")
            await asyncio.sleep(delay)
 
    raise TimeoutError(f"Transcription job {job_name} did not complete within the timeout period")

def format_for_label_studio(transcript_data: dict, task_id: str) -> dict:
    """Format AWS Transcribe output to match Label Studio format WITHOUT segment limiting"""
    try:
        # Extract original transcript and speaker segments
        transcript_text = transcript_data['results'].get('transcripts', [{}])[0].get('transcript', '')

        # Check if speaker labels exist
        if 'speaker_labels' not in transcript_data['results']:
            # No speaker diarization, return simple format
            return {
                "result": [{
                    "from_name": "transcription",
                    "to_name": "audio",
                    "type": "textarea",
                    "value": {
                        "text": transcript_text
                    }
                }]
            }

        # Extract speaker segments
        segments = transcript_data['results']['speaker_labels']['segments']
        items = transcript_data['results'].get('items', [])

        # Map content items to their start time for easy lookup
        content_map = {item.get('start_time'): item for item in items if 'start_time' in item}

        # Generate results in Label Studio format
        results = []

        # Audio duration, if available
        audio_duration = float(transcript_data['results']['speaker_labels'].get('audio_duration', 1880.0))

        # Log total segments (but don't limit them)
        total_segments = len(segments)
        logger.info(f"Total segments from AWS Transcribe: {total_segments}")

        # Process ALL segments by speaker without any limiting
        for segment in segments:
            speaker_label = segment.get('speaker_label', 'Unknown')
            start_time = float(segment.get('start_time', 0))
            end_time = float(segment.get('end_time', 0))

            # Skip very short segments
            if end_time - start_time < 0.1:
                continue

            # Extract text for this segment
            segment_items = segment.get('items', [])
            segment_text = []

            for item in segment_items:
                start = item.get('start_time')
                if start in content_map:
                    content_item = content_map[start]
                    if 'alternatives' in content_item and len(content_item['alternatives']) > 0:
                        segment_text.append(content_item['alternatives'][0].get('content', ''))

            segment_text_str = ' '.join(segment_text)
            if not segment_text_str:
                segment_text_str = f"Speaker {speaker_label.replace('spk_', '')}"

            # Create speaker label result
            speaker_result = {
                "original_length": audio_duration,
                "value": {
                    "start": start_time,
                    "end": end_time,
                    "channel": 0,
                    "labels": [
                        f"Speaker {speaker_label.replace('spk_', '')}"
                    ]
                },
                "id": f"spk_{uuid.uuid4().hex[:5]}",
                "from_name": "speaker",
                "to_name": "audio",
                "type": "labels",
                "origin": "prediction"
            }

            # Create transcription result
            transcription_result = {
                "original_length": audio_duration,
                "value": {
                    "start": start_time,
                    "end": end_time,
                    "channel": 0,
                    "text": [
                        segment_text_str
                    ]
                },
                "id": speaker_result["id"],  # Use same ID to link them
                "from_name": "transcription",
                "to_name": "audio",
                "type": "textarea",
                "origin": "prediction"
            }

            results.append(speaker_result)
            results.append(transcription_result)

        # Create the full response structure
        label_studio_format = {
            "model_version": "aws_transcribe_diarization_v1",
            "result": results
        }

        logger.info(f"Returning {len(results)} result items")
        return label_studio_format

    except Exception as e:
        logger.error(f"Error formatting transcription for Label Studio: {e}")
        logger.error(traceback.format_exc())
        # Return simple format as fallback
        return {
            "model_version": "aws_transcribe_v1",
            "result": [{
                "from_name": "transcription",
                "to_name": "audio",
                "type": "textarea",
                "value": {
                    "text": transcript_data['results']['transcripts'][0]['transcript']
                }
            }]
        }

# This function runs in the background to process audio
async def process_audio_in_background(audio_url: str, task_id: str):
    job_name = None

    try:
        logger.info(f"Background processing of task {task_id} with audio {audio_url[:100]}...")
        
        # Handle the audio URL and get an S3 URI
        s3_uri = await prepare_audio_for_transcription(audio_url)
        
        # Start transcription job
        job_name = await start_transcription_job(s3_uri, task_id, audio_url)
        
        # Poll for the result
        transcript_data = await poll_transcription_job(job_name)
        
        # Format for Label Studio
        formatted_result = format_for_label_studio(transcript_data, task_id)
        
        # Update job status
        if job_name in transcription_jobs:
            transcription_jobs[job_name].status = "COMPLETED"
            transcription_jobs[job_name].result = formatted_result
        
        logger.info(f"Background processing complete for task {task_id}")
        
    except Exception as e:
        logger.error(f"Background processing failed for task {task_id}: {e}")
        logger.error(traceback.format_exc())
        if job_name and job_name in transcription_jobs:
            transcription_jobs[job_name].status = "FAILED"

# This function checks if a job is already running and returns the appropriate response
async def get_or_create_prediction(audio_url: str, task_id: str, background_tasks: BackgroundTasks):
    # Check if we're already processing this task
    if task_id in task_to_job_mapping:
        job_name = task_to_job_mapping[task_id]
        job = transcription_jobs.get(job_name)
        
        if job:
            # Job exists, check status
            if job.status == "COMPLETED" and job.result:
                # Transcription complete, return the result
                logger.info(f"Returning cached result for task {task_id}")
                return job.result
            
            elif job.status == "FAILED":
                # Job failed, return error message
                logger.info(f"Returning error for failed job on task {task_id}")
                return {
                    "model_version": "aws_transcribe_error",
                    "result": [{
                        "from_name": "transcription",
                        "to_name": "audio",
                        "type": "textarea",
                        "value": {
                            "text": ["Transcription failed. Please try again."]
                        }
                    }]
                }
            
            else:
                # Job is still in progress
                elapsed_time = job.elapsed_time()
                minutes = int(elapsed_time / 60)
                seconds = int(elapsed_time % 60)
                
                # Return a processing message
                logger.info(f"Returning progress message for task {task_id} (elapsed: {minutes}m {seconds}s)")
                return {
                    "model_version": "aws_transcribe_processing",
                    "result": [{
                        "from_name": "transcription",
                        "to_name": "audio",
                        "type": "textarea",
                        "value": {
                            "text": [
                                f"⏳ Transcription in progress... ({minutes}m {seconds}s)\n"
                                f"This may take several minutes for long audio files.\n"
                                f"Please refresh the page to check for updates."
                            ]
                        }
                    }]
                }
    
    # No job exists for this task, start a new one
    logger.info(f"Starting new transcription job for task {task_id}")
    
    # Create a background task for processing
    task = asyncio.create_task(process_audio_in_background(audio_url, task_id))
    background_tasks.add(task)
    
    # Return an initial processing message
    return {
        "model_version": "aws_transcribe_processing",
        "result": [{
            "from_name": "transcription",
            "to_name": "audio",
            "type": "textarea",
            "value": {
                "text": [
                    "⏳ Transcription started...\n"
                    "This may take several minutes for long audio files.\n"
                    "Please refresh the page to check for updates."
                ]
            }
        }]
    }

# Predict endpoint with the fixed format for Label Studio
@app.post("/predict")
async def predict(request: Request, background_tasks: BackgroundTasks):
    try:
        # Parse the request from Label Studio
        data = await request.json()
        logger.info(f"Received predict request: {json.dumps(data)[:200]}...")
        
        tasks = data.get('tasks', [])
        if not tasks:
            logger.error("No tasks found in request")
            return {"error": "No tasks found in request"}

        task = tasks[0]  # Get the first task
        task_id = str(task.get('id'))  # Convert to string for consistent lookup
        audio_url = None
 
        if 'data' in task and 'audio' in task['data']:
            audio_url = task['data']['audio']
            logger.info(f"Found audio URL: {audio_url}")
        else:
            logger.error("No audio URL found in task data")
            return {"error": "No audio URL found in task data"}
            
        # Handle task to get or create prediction
        result = await get_or_create_prediction(audio_url, task_id, background_tasks)
        
        # Label Studio ML Backend expects this exact format
        prediction = {
            "model_version": result.get("model_version", "aws_transcribe_diarization_v1"),
            "score": 0.9,
            "result": result["result"],
            "id": task_id
        }
        
        # Return results wrapped in the expected format
        response = {"results": [prediction]}
        
        # Log the size for debugging
        response_json = json.dumps(response)
        response_size_kb = len(response_json) / 1024
        logger.info(f"Response size: {response_size_kb:.2f} KB with {len(prediction['result'])} segments")
        
        # Warn if response is very large
        if response_size_kb > 1000:  # 1MB warning
            logger.warning(f"Very large response: {response_size_kb:.2f} KB. This may cause rendering issues in Label Studio.")
        
        return response
        
    except Exception as e:
        logger.error(f"Prediction failed: {e}")
        logger.error(traceback.format_exc())
        return {"error": str(e)}

if __name__ == "__main__":
    # Validate S3 bucket
    if not S3_BUCKET:
        logger.warning("S3_BUCKET environment variable not set. Please set it to your S3 bucket name.")
 
    port = int(os.environ.get("PORT", 9090))
    logger.info(f"Starting server on port {port}")
    uvicorn.run(app, host="0.0.0.0", port=port)
