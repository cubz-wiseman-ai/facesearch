# Facial Recognition Image Search

This application allows you to search through your photos by uploading a face image.

## Setup Instructions

1. Make sure you have Python 3.8+ installed

2. Install the required packages:
   ```
   pip install -r requirements.txt
   ```

3. Place your photos in the `images` folder

4. Run the application:
   ```
   python app.py
   ```

5. Open your browser and go to `http://localhost:5000`

## Usage

1. Upload a face image using the form on the homepage
2. The application will search through all photos in the `images` folder
3. Any photos containing a face that matches the uploaded face will be displayed
4. Results are sorted by confidence score (highest match first)

## Requirements

- flask
- face_recognition (requires dlib)
- numpy
- pillow

## Notes

- The application uses a tolerance of 0.6 for face matching (lower is more strict)
- For best results, use clear face images for searching
- The face_recognition library may take some time to process large images