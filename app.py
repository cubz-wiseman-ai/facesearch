import os
import face_recognition
import numpy as np
from flask import Flask, request, render_template, jsonify, send_from_directory, Response
from PIL import Image
import io
import base64
import json
import atexit
import signal
import gc
import multiprocessing
from flask_swagger_ui import get_swaggerui_blueprint

app = Flask(__name__)

# Configure upload folder
UPLOAD_FOLDER = 'uploads'
IMAGES_FOLDER = 'images'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Configure Swagger UI
SWAGGER_URL = '/swagger'
API_YAML_PATH = '/swagger-spec'
swaggerui_blueprint = get_swaggerui_blueprint(
    SWAGGER_URL,
    API_YAML_PATH,
    config={
        'app_name': "Face Search API"
    }
)
app.register_blueprint(swaggerui_blueprint, url_prefix=SWAGGER_URL)

@app.route('/swagger-spec')
def swagger_spec():
    # Serve the OpenAPI spec directly as a JSON object
    openapi_spec = {
        "openapi": "3.0.0",
        "info": {
            "title": "Face Search API",
            "description": "API for searching and matching faces in images",
            "version": "1.0.0"
        },
        "servers": [
            {
                "url": "http://localhost:3000",
                "description": "Local development server"
            }
        ],
        "paths": {
            "/": {
                "get": {
                    "summary": "Home page",
                    "description": "Returns the face search web interface",
                    "responses": {
                        "200": {
                            "description": "HTML page with the face search interface",
                            "content": {
                                "text/html": {
                                    "schema": {
                                        "type": "string"
                                    }
                                }
                            }
                        }
                    }
                }
            },
            "/uploads/{filename}": {
                "get": {
                    "summary": "Serve uploaded file",
                    "description": "Serves a file from the uploads directory",
                    "parameters": [
                        {
                            "name": "filename",
                            "in": "path",
                            "required": True,
                            "schema": {
                                "type": "string"
                            },
                            "description": "Name of the file to serve"
                        }
                    ],
                    "responses": {
                        "200": {
                            "description": "The requested file",
                            "content": {
                                "image/*": {
                                    "schema": {
                                        "type": "string",
                                        "format": "binary"
                                    }
                                }
                            }
                        },
                        "404": {
                            "description": "File not found"
                        }
                    }
                }
            },
            "/images/{filename}": {
                "get": {
                    "summary": "Serve image file",
                    "description": "Serves an image from the images directory",
                    "parameters": [
                        {
                            "name": "filename",
                            "in": "path",
                            "required": True,
                            "schema": {
                                "type": "string"
                            },
                            "description": "Name of the image to serve"
                        }
                    ],
                    "responses": {
                        "200": {
                            "description": "The requested image",
                            "content": {
                                "image/*": {
                                    "schema": {
                                        "type": "string",
                                        "format": "binary"
                                    }
                                }
                            }
                        },
                        "404": {
                            "description": "Image not found"
                        }
                    }
                }
            },
            "/search": {
                "post": {
                    "summary": "Search for face matches",
                    "description": "Compare an uploaded face image to a database of faces and return all matches at once",
                    "requestBody": {
                        "required": True,
                        "content": {
                            "multipart/form-data": {
                                "schema": {
                                    "type": "object",
                                    "properties": {
                                        "face": {
                                            "type": "string",
                                            "format": "binary",
                                            "description": "The face image to search for"
                                        }
                                    },
                                    "required": ["face"]
                                }
                            }
                        }
                    },
                    "responses": {
                        "200": {
                            "description": "Successful operation",
                            "content": {
                                "application/json": {
                                    "schema": {
                                        "type": "object",
                                        "properties": {
                                            "matches": {
                                                "type": "array",
                                                "items": {
                                                    "type": "object",
                                                    "properties": {
                                                        "filename": {
                                                            "type": "string",
                                                            "description": "Name of the matched image file"
                                                        },
                                                        "path": {
                                                            "type": "string",
                                                            "description": "Path to access the matched image"
                                                        },
                                                        "confidence": {
                                                            "type": "number",
                                                            "format": "float",
                                                            "description": "Confidence score (0-100) for the match"
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        },
                        "400": {
                            "description": "Bad request",
                            "content": {
                                "application/json": {
                                    "schema": {
                                        "type": "object",
                                        "properties": {
                                            "error": {
                                                "type": "string",
                                                "description": "Error message"
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            },
            "/search_stream": {
                "post": {
                    "summary": "Stream face matches as they're found",
                    "description": "Compare an uploaded face image to a database of faces and stream results as they are found using Server-Sent Events",
                    "requestBody": {
                        "required": True,
                        "content": {
                            "multipart/form-data": {
                                "schema": {
                                    "type": "object",
                                    "properties": {
                                        "face": {
                                            "type": "string",
                                            "format": "binary",
                                            "description": "The face image to search for"
                                        }
                                    },
                                    "required": ["face"]
                                }
                            }
                        }
                    },
                    "responses": {
                        "200": {
                            "description": "Successful operation - returns a stream of Server-Sent Events",
                            "content": {
                                "text/event-stream": {
                                    "schema": {
                                        "type": "string",
                                        "description": "Stream of server-sent events, each containing a single match result"
                                    }
                                }
                            }
                        },
                        "400": {
                            "description": "Bad request",
                            "content": {
                                "application/json": {
                                    "schema": {
                                        "type": "object",
                                        "properties": {
                                            "error": {
                                                "type": "string",
                                                "description": "Error message"
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        },
        "components": {
            "schemas": {
                "Match": {
                    "type": "object",
                    "properties": {
                        "filename": {
                            "type": "string",
                            "description": "Name of the matched image file"
                        },
                        "path": {
                            "type": "string",
                            "description": "Path to access the matched image"
                        },
                        "confidence": {
                            "type": "number",
                            "format": "float",
                            "description": "Confidence score (0-100) for the match"
                        }
                    },
                    "required": ["filename", "path", "confidence"]
                }
            }
        }
    }
    return jsonify(openapi_spec)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/uploads/<path:filename>')
def serve_upload(filename):
    return send_from_directory(UPLOAD_FOLDER, filename)

@app.route('/images/<path:filename>')
def serve_image(filename):
    return send_from_directory(IMAGES_FOLDER, filename)

@app.route('/download')
def download_image():
    filename = request.args.get('file')
    if not filename:
        return jsonify({'error': 'No filename provided'}), 400

    # Validate filename to prevent directory traversal attacks
    if '..' in filename or filename.startswith('/'):
        return jsonify({'error': 'Invalid filename'}), 400

    # Check if file exists
    file_path = os.path.join(IMAGES_FOLDER, filename)
    if not os.path.isfile(file_path):
        return jsonify({'error': 'File not found'}), 404

    # Set headers to force download
    return send_from_directory(
        IMAGES_FOLDER,
        filename,
        as_attachment=True,
        download_name=filename
    )

@app.route('/search', methods=['POST'])
def search():
    if 'face' not in request.files:
        return jsonify({'error': 'No face image provided'}), 400
    
    # Get the uploaded face image
    face_file = request.files['face']
    face_img = face_recognition.load_image_file(face_file)
    
    # Find face encodings in the uploaded image
    face_encodings = face_recognition.face_encodings(face_img)
    
    if not face_encodings:
        return jsonify({'error': 'No face detected in the uploaded image'}), 400
    
    # Use the first face found in the uploaded image
    search_face_encoding = face_encodings[0]
    
    # Get all images from the images folder
    image_files = [f for f in os.listdir(IMAGES_FOLDER) 
                  if os.path.isfile(os.path.join(IMAGES_FOLDER, f)) and 
                  f.lower().endswith(('.png', '.jpg', '.jpeg', '.webp'))]
    
    matches = []
    
    for image_file in image_files:
        try:
            # Load the image
            image_path = os.path.join(IMAGES_FOLDER, image_file)
            image = face_recognition.load_image_file(image_path)
            
            # Find faces in the image
            face_encodings = face_recognition.face_encodings(image)
            
            # Compare with the search face
            if face_encodings:
                for encoding in face_encodings:
                    # Compare faces - returns True/False for each comparison
                    match = face_recognition.compare_faces([search_face_encoding], encoding, tolerance=0.6)
                    
                    # Get distance measure - lower means more similar
                    face_distance = face_recognition.face_distance([search_face_encoding], encoding)[0]
                    
                    if match[0]:
                        confidence = round((1 - face_distance) * 100, 2)
                        matches.append({
                            'filename': image_file,
                            'path': f'/images/{image_file}',
                            'confidence': confidence
                        })
        except Exception as e:
            print(f"Error processing {image_file}: {e}")
    
    # Sort by confidence (highest first)
    matches.sort(key=lambda x: x['confidence'], reverse=True)
    
    return jsonify({'matches': matches})

@app.route('/search_stream', methods=['POST'])
def search_stream():
    if 'face' not in request.files:
        return jsonify({'error': 'No face image provided'}), 400

    # Get the uploaded face image
    face_file = request.files['face']
    face_img = face_recognition.load_image_file(face_file)

    # Find face encodings in the uploaded image
    face_encodings = face_recognition.face_encodings(face_img)

    if not face_encodings:
        return jsonify({'error': 'No face detected in the uploaded image'}), 400

    # Use the first face found in the uploaded image
    search_face_encoding = face_encodings[0]

    # Get all images from the images folder
    image_files = [f for f in os.listdir(IMAGES_FOLDER)
                  if os.path.isfile(os.path.join(IMAGES_FOLDER, f)) and
                  f.lower().endswith(('.png', '.jpg', '.jpeg', '.webp'))]

    # This function generates the response chunks
    def generate():
        try:
            for image_file in image_files:
                try:
                    # Load the image
                    image_path = os.path.join(IMAGES_FOLDER, image_file)
                    image = face_recognition.load_image_file(image_path)

                    # Find faces in the image
                    face_encodings = face_recognition.face_encodings(image)

                    # Compare with the search face
                    if face_encodings:
                        for encoding in face_encodings:
                            # Compare faces - returns True/False for each comparison
                            match = face_recognition.compare_faces([search_face_encoding], encoding, tolerance=0.6)

                            # Get distance measure - lower means more similar
                            face_distance = face_recognition.face_distance([search_face_encoding], encoding)[0]

                            if match[0]:
                                confidence = round((1 - face_distance) * 100, 2)
                                match_data = {
                                    'filename': image_file,
                                    'path': f'/images/{image_file}',
                                    'confidence': confidence
                                }
                                # Send this match immediately as SSE data
                                data = json.dumps(match_data)
                                yield f"data: {data}\n\n"
                except Exception as e:
                    print(f"Error processing {image_file}: {e}")

                # Free memory after processing each image
                gc.collect()

            # Send an event to signal the end of processing
            yield "event: complete\ndata: {}\n\n"
        finally:
            # Clean up resources at the end of streaming
            gc.collect()

    # Return a streaming response with proper headers
    response = Response(generate(), mimetype='text/event-stream')
    response.headers['Cache-Control'] = 'no-cache'
    response.headers['Connection'] = 'keep-alive'
    response.headers['X-Accel-Buffering'] = 'no'
    return response

# Resource cleanup handler
def cleanup_resources():
    """
    Clean up any multiprocessing resources that might be left over.
    This helps prevent the 'leaked semaphore objects' warning.
    """
    # Force garbage collection
    gc.collect()

    # If we're in a multiprocessing context, try to clean up resources
    if hasattr(multiprocessing, 'resource_tracker'):
        try:
            # Close and join any active pools
            if hasattr(multiprocessing, 'active_children'):
                for child in multiprocessing.active_children():
                    child.terminate()
                    child.join()
        except:
            pass

# Register cleanup handlers
atexit.register(cleanup_resources)
signal.signal(signal.SIGTERM, lambda signum, frame: cleanup_resources())
signal.signal(signal.SIGINT, lambda signum, frame: cleanup_resources())

if __name__ == '__main__':
    # Set lower thread count for face_recognition to avoid resource issues
    os.environ["OMP_THREAD_LIMIT"] = "1"

    try:
        app.run(debug=True, host='0.0.0.0', port=3000)
    finally:
        # Ensure resources are cleaned up even if there's an error
        cleanup_resources()