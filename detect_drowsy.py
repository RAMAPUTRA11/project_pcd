import cv2
import dlib
import imutils
from imutils import face_utils
from scipy.spatial import distance as dist
import time
import winsound  # Khusus Windows. Gunakan pygame jika di OS lain.

def eye_aspect_ratio(eye):
    # Hitung jarak vertikal antara dua pasang titik (x, y)
    A = dist.euclidean(eye[1], eye[5])
    B = dist.euclidean(eye[2], eye[4])
    # Hitung jarak horizontal antara titik (x, y)
    C = dist.euclidean(eye[0], eye[3])
    # Hitung nilai EAR
    ear = (A + B) / (2.0 * C)
    return ear

# --- KONFIGURASI PARAMETER ---
# Ambang batas EAR (jika di bawah ini, mata dianggap tertutup)
EYE_AR_THRESH = 0.25
# Berapa frame mata harus tertutup terus menerus untuk memicu alarm
EYE_AR_CONSEC_FRAMES = 20 

# Inisialisasi variabel counter
COUNTER = 0
ALARM_ON = False

# --- LOAD MODEL ---
print("[INFO] Memuat predictor landmark wajah...")
detector = dlib.get_frontal_face_detector()
# Sesuaikan path dengan struktur folder Anda
predictor = dlib.shape_predictor("models/shape_predictor_68_face_landmarks.dat")

# Ambil indeks titik landmark untuk mata kiri dan kanan
(lStart, lEnd) = face_utils.FACIAL_LANDMARKS_IDXS["left_eye"]
(rStart, rEnd) = face_utils.FACIAL_LANDMARKS_IDXS["right_eye"]

# --- MULAI VIDEO STREAM ---
print("[INFO] Memulai kamera...")
vs = cv2.VideoCapture(0)
time.sleep(1.0)

while True:
    ret, frame = vs.read()
    if not ret:
        break
        
    frame = imutils.resize(frame, width=600)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Deteksi wajah dalam gambar grayscale
    rects = detector(gray, 0)

    for rect in rects:
        # Tentukan landmark wajah lalu ubah ke koordinat NumPy
        shape = predictor(gray, rect)
        shape = face_utils.shape_to_np(shape)

        # Ekstrak koordinat mata
        leftEye = shape[lStart:lEnd]
        rightEye = shape[rStart:rEnd]
        
        # Hitung EAR untuk kedua mata
        leftEAR = eye_aspect_ratio(leftEye)
        rightEAR = eye_aspect_ratio(rightEye)
        ear = (leftEAR + rightEAR) / 2.0

        # Visualisasi area mata (opsional)
        leftEyeHull = cv2.convexHull(leftEye)
        rightEyeHull = cv2.convexHull(rightEye)
        cv2.drawContours(frame, [leftEyeHull], -1, (0, 255, 0), 1)
        cv2.drawContours(frame, [rightEyeHull], -1, (0, 255, 0), 1)

        # Logika Deteksi Kantuk
        if ear < EYE_AR_THRESH:
            COUNTER += 1
            if COUNTER >= EYE_AR_CONSEC_FRAMES:
                if not ALARM_ON:
                    ALARM_ON = True
                    # Putar file alarm.wav (Pastikan file ada di folder yang sama)
                    # winsound.PlaySound("alarm.wav", winsound.SND_ASYNC)
                
                cv2.putText(frame, "PERINGATAN: ANDA MENGANTUK!", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        else:
            COUNTER = 0
            ALARM_ON = False

        # Tampilkan nilai EAR di layar untuk debugging
        cv2.putText(frame, "EAR: {:.2f}".format(ear), (300, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
 
    cv2.imshow("Frame", frame)
    key = cv2.waitKey(1) & 0xFF
 
    if key == ord("q"):
        break

cv2.destroyAllWindows()
vs.release()