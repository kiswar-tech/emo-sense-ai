from flask import Flask, render_template, request, redirect, url_for, Response
import cv2
from deepface import DeepFace

app = Flask(__name__)
camera = None

def generate_frames():
    global camera
    if camera is None: camera = cv2.VideoCapture(0)
    frame_count = 0
    last_emotion, last_x, last_y, last_w, last_h = "Detecting...", 0, 0, 0, 0
    
    while camera and camera.isOpened():
        success, frame = camera.read()
        if not success: break
        
        if frame_count % 10 == 0:
            try:
                results = DeepFace.analyze(frame, actions=['emotion'], enforce_detection=False, detector_backend='mtcnn')
                last_emotion = results[0]['dominant_emotion']
                region = results[0]['region']
                last_x, last_y, last_w, last_h = region['x'], region['y'], region['w'], region['h']
            except: pass
                
        cv2.rectangle(frame, (last_x, last_y), (last_x+last_w, last_y+last_h), (255, 0, 0), 2)
        cv2.putText(frame, last_emotion, (last_x, last_y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        
        frame_count += 1
        ret, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()
        yield (b'--frame\r\n' b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

@app.route('/', methods=['GET', 'POST'])
def login():
    if request.method == 'POST': 
        return redirect(url_for('emotion_page'))
    return render_template('login.html')

@app.route('/emotion')
def emotion_page(): 
    return render_template('emotion.html')

@app.route('/video_feed')
def video_feed(): 
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/stop_camera')
def stop_camera():
    global camera
    if camera:
        camera.release()
        camera = None
    return "Camera stopped"

if __name__ == '__main__': 
    app.run(debug=True)