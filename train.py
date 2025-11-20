from flask import Flask, request, render_template, jsonify, send_from_directory, url_for
import os
import cv2
import torch
import numpy as np
import easyocr
import sqlite3
from datetime import datetime
from werkzeug.utils import secure_filename
from ultralytics import YOLO
import pytesseract
import re
import urllib.parse

app = Flask(__name__)

UPLOAD_FOLDER = r"C:\Users\konda\Downloads\Automatic-Number-Plate-Recognition--ANPR--main (1)\Automatic-Number-Plate-Recognition--ANPR--main\uploads"
RESULTS_FOLDER = r"C:\Users\konda\Downloads\Automatic-Number-Plate-Recognition--ANPR--main (1)\Automatic-Number-Plate-Recognition--ANPR--main\results"
DATABASE = r"C:\Users\konda\Downloads\Automatic-Number-Plate-Recognition--ANPR--main (1)\Automatic-Number-Plate-Recognition--ANPR--main\database.db"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULTS_FOLDER, exist_ok=True)

reader = easyocr.Reader(['en'], gpu=True)

MODEL_PATH = r"C:\Users\konda\Downloads\Automatic-Number-Plate-Recognition--ANPR--main (1)\Automatic-Number-Plate-Recognition--ANPR--main\ultralytics\runs\detect\train_model\weights\best.pt"
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError("Model file not found! Please check the path.")

model = YOLO(MODEL_PATH)

def init_db():
    conn = sqlite3.connect(DATABASE)
    cursor = conn.cursor()
    cursor.execute('''CREATE TABLE IF NOT EXISTS plates (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        plate_text TEXT UNIQUE,
                        cropped_image TEXT,
                        accuracy REAL,
                        timestamp TEXT
                      )''')
    conn.commit()
    conn.close()

init_db()

def filter_plate(text):
    pattern = r"[A-Z]{2}[0-9]{2}[A-Z]{1,2}[0-9]{4}"
    match = re.findall(pattern, text)
    return match[0] if match else text

pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'

def perform_ocr(cropped_img):
    cropped_img = cv2.resize(cropped_img, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    gray = cv2.cvtColor(cropped_img, cv2.COLOR_BGR2GRAY)
    gray = cv2.fastNlMeansDenoising(gray, h=30)
    sharpen_kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
    img = cv2.filter2D(gray, -1, sharpen_kernel)
    img = cv2.convertScaleAbs(img, alpha=1.5, beta=10)
    detected = reader.readtext(img, detail=True, allowlist="0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ")
    if not detected:
        return "Text not detected", 0.0
    full_text = " ".join([text[1].strip() for text in detected if len(text[1].strip()) > 2])
    full_text = re.sub(r'[^A-Za-z0-9]', '', full_text)
    confidences = [text[2] for text in detected if len(text[1].strip()) > 2]
    final_confidence = max(confidences) if confidences else 0.0
    tesseract_text = pytesseract.image_to_string(img, config='--psm 7')
    tesseract_text = re.sub(r'[^A-Za-z0-9]', '', tesseract_text)
    if len(tesseract_text) > len(full_text):
        full_text = tesseract_text
    if len(full_text) < 6:
        return "Text not detected", 0.0
    return full_text, final_confidence

def save_to_db(plate_text, cropped_image, confidence):
    conn = sqlite3.connect(DATABASE)
    cursor = conn.cursor()
    cursor.execute("SELECT accuracy FROM plates WHERE plate_text = ?", (plate_text,))
    existing_record = cursor.fetchone()
    if existing_record is None or (existing_record and confidence > existing_record[0]):
        cursor.execute("""
            INSERT INTO plates (plate_text, cropped_image, accuracy, timestamp)
            VALUES (?, ?, ?, datetime('now'))
            ON CONFLICT(plate_text) DO UPDATE SET 
                accuracy = excluded.accuracy,
                timestamp = datetime('now');
        """, (plate_text, cropped_image, confidence))
    conn.commit()
    conn.close()

def process_image(image_path, confidence=0.7):
    img = cv2.imread(image_path)
    if img is None:
        return [{"plate_text": "Invalid image", "cropped_image": "", "accuracy": 0.0}]
    results = model(image_path)
    detected_plates = []
    seen_plates = {}
    for result in results:
        detections = result.boxes.data.cpu().numpy() if hasattr(result, 'boxes') else result.cpu().numpy()
        for detection in detections:
            x_min, y_min, x_max, y_max, conf, cls_id = detection[:6]
            conf = float(conf)
            cls_id = int(cls_id)
            if conf < confidence:
                continue
            cropped_plate = img[int(y_min):int(y_max), int(x_min):int(x_max)]
            if cropped_plate.size == 0:
                continue
            extracted_text, accuracy = perform_ocr(cropped_plate)
            if extracted_text in seen_plates and accuracy <= seen_plates[extracted_text]:
                continue
            seen_plates[extracted_text] = accuracy
            cropped_filename = f"plate_{int(x_min)}_{int(y_min)}.jpg"
            cropped_filepath = os.path.join(RESULTS_FOLDER, cropped_filename)
            cv2.imwrite(cropped_filepath, cropped_plate)
            save_to_db(extracted_text, cropped_filename, accuracy)
            detected_plates.append({
                "plate_text": extracted_text,
                "cropped_image": url_for('send_result', filename=cropped_filename),
                "accuracy": accuracy
            })
    if not detected_plates:
        return [{"plate_text": "No plates detected", "cropped_image": "", "accuracy": 0.0}]
    return detected_plates

def process_video(video_path):
    cap = cv2.VideoCapture(video_path)
    detected_plates = []
    seen_plates = {}
    frame_count = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        if frame_count % 30 == 0:
            temp_path = f"frame_{frame_count}.jpg"
            cv2.imwrite(temp_path, frame)
            results = process_image(temp_path)
            for plate in results:
                plate_text = plate["plate_text"]
                accuracy = plate["accuracy"]
                if plate_text not in seen_plates or accuracy > seen_plates[plate_text]["accuracy"]:
                    seen_plates[plate_text] = plate
            os.remove(temp_path)
        frame_count += 1
    detected_plates = list(seen_plates.values())
    cap.release()
    return detected_plates

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/upload', methods=['GET', 'POST'])
def upload():
    if request.method == 'POST':
        if 'file' not in request.files:
            return jsonify({"error": "No file uploaded"})
        file = request.files['file']
        if file.filename == '':
            return jsonify({"error": "No selected file"})
        filename = secure_filename(file.filename)
        filepath = os.path.join(UPLOAD_FOLDER, filename)
        file.save(filepath)
        is_video = filename.lower().endswith(('.mp4', '.avi', '.mov'))
        detected_plates = process_video(filepath) if is_video else process_image(filepath)
        return jsonify({"detected_plates": detected_plates})
    return render_template('upload.html')

@app.route('/history')
def history():
    conn = sqlite3.connect(DATABASE)
    cursor = conn.cursor()
    cursor.execute("SELECT plate_text, cropped_image, accuracy, timestamp FROM plates ORDER BY timestamp DESC")
    plates = cursor.fetchall()
    conn.close()
    formatted_plates = [(p[0], p[1], float(p[2]), p[3]) for p in plates]
    return render_template("history.html", plates=formatted_plates)

@app.route('/results/<filename>')
def send_result(filename):
    return send_from_directory(RESULTS_FOLDER, filename)

@app.route('/delete_record/<plate>', methods=['DELETE'])
def delete_record(plate):
    try:
        plate = urllib.parse.unquote(plate)
        conn = sqlite3.connect(DATABASE)
        cursor = conn.cursor()
        cursor.execute("DELETE FROM plates WHERE plate_text = ?", (plate,))
        conn.commit()
        if cursor.rowcount == 0:
            return jsonify({"error": "Record not found"}), 404
        return jsonify({"message": "Record deleted successfully"}), 200
    except Exception as e:
        return jsonify({"error": str(e)}), 500
    finally:
        conn.close()

@app.route('/delete_all_records', methods=['DELETE'])
def delete_all_records():
    try:
        conn = sqlite3.connect(DATABASE)
        cursor = conn.cursor()
        cursor.execute("DELETE FROM plates")
        conn.commit()
        return jsonify({"message": "All records deleted successfully"}), 200
    except Exception as e:
        return jsonify({"error": str(e)}), 500
    finally:
        conn.close()

@app.route('/results/<filename>')
def get_image(filename):
    filepath = os.path.join(os.getcwd(), "results", filename)
    if not os.path.exists(filepath):
        return jsonify({"error": "Image not found"}), 404
    return send_from_directory(os.path.join(os.getcwd(), "results"), filename)

@app.route('/result')
def result():
    return render_template("result.html")

if __name__ == '__main__':
    app.run(debug=True)
