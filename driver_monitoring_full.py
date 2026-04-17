# DRIVER MONITORING SYSTEM - MERGED & FIXED
# PDE smoothing + Convex Optimization + Markov Prediction
# plus immediate EAR-based drowsiness detection and reliable mesh drawing

import cv2 
import mediapipe as mp 
import numpy as np 
from cvxopt import matrix, solvers 

# 1. MEDIAPIPE SETUP

mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(static_image_mode=False,
                                  max_num_faces=1,
                                  refine_landmarks=True)
mp_draw = mp.solutions.drawing_utils
drawing_spec = mp_draw.DrawingSpec(thickness=1, circle_radius=1)

LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]

def calculate_EAR(landmarks, eye_points, w, h):
    pts = [(int(landmarks[i].x * w), int(landmarks[i].y * h)) for i in eye_points]
    A = np.linalg.norm(np.array(pts[1]) - np.array(pts[5]))
    B = np.linalg.norm(np.array(pts[2]) - np.array(pts[4]))
    C = np.linalg.norm(np.array(pts[0]) - np.array(pts[3]))
    if C == 0:
        return 0.0
    return (A + B) / (2.0 * C)


# 2. PDE SMOOTHING FUNCTION

def smooth_signal(signal, D=0.25, iterations=8):
    sm = signal.astype(float).copy()
    n = len(sm)
    if n < 3:
        return sm
    for _ in range(iterations):
        tmp = sm.copy()
        for i in range(1, n-1):
            tmp[i] = sm[i] + D*(sm[i+1] - 2*sm[i] + sm[i-1])
        sm = tmp
    return sm

# 3. CONVEX OPTIMIZATION MODULE


def optimize_fatigue(ear_mean, ear_std):
    ear_mean = float(np.nan_to_num(ear_mean)) 
    ear_std = float(np.nan_to_num(ear_std))

    P = matrix(np.array([[2.0, 0.0], [0.0, 0.1]], dtype=float))
    q = matrix(np.array([-ear_mean, ear_std], dtype=float))

    G = matrix(np.array([[-1.0, 0.0],
                         [ 1.0, 0.0],
                         [ 0.0,-1.0]], dtype=float))
    h = matrix(np.array([0.0, 1.0, 0.0], dtype=float))

    solvers.options['show_progress'] = False
    try:
        sol = solvers.qp(P, q, G, h)
        fatigue_level = float(sol['x'][0]) if 'x' in sol and len(sol['x'])>0 else 0.0
    except Exception:
        fatigue_level = 0.0

    return float(np.clip(fatigue_level, 0.0, 1.0))


# 4. MARKOV CHAIN MODULE

def next_state_probs(current_state):
    P = np.array([[0.85, 0.15, 0.0],
                  [0.3,  0.5,  0.2],
                  [0.1,  0.3,  0.6]])
    st = np.array(current_state, dtype=float).reshape(1,3)
    return (st @ P).ravel()


# 5. IMMEDIATE EAR FALLBACK SETTINGS

EAR_THRESHOLD = 0.25
CONSEC_FRAMES = 12
closed_eyes_frame = 0


# 6. MAIN VIDEO LOOP

cap = cv2.VideoCapture(0)
EAR_HISTORY = []
state = np.array([1.0, 0.0, 0.0])  # start Awake

while cap.isOpened(): # main loop 
    ret, frame = cap.read() # Capture a frame:
    if not ret:
        break
    h, w = frame.shape[:2]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)# Convert BGR → RGB:
    res = face_mesh.process(rgb) # Run Mediapipe face mesh:

    if res.multi_face_landmarks:
        face_landmarks = res.multi_face_landmarks[0]

        mp_draw.draw_landmarks(frame,
                               face_landmarks,
                               mp_face_mesh.FACEMESH_CONTOURS,
                               landmark_drawing_spec=drawing_spec,
                               connection_drawing_spec=drawing_spec)

        left_ear = calculate_EAR(face_landmarks.landmark, LEFT_EYE, w, h)
        right_ear = calculate_EAR(face_landmarks.landmark, RIGHT_EYE, w, h)
        ear = (left_ear + right_ear) / 2.0

        EAR_HISTORY.append(ear)
        if len(EAR_HISTORY) > 30:
            EAR_HISTORY.pop(0)

        arr = np.array(EAR_HISTORY, dtype=float)
        smoothed = smooth_signal(arr) if len(arr) >= 3 else arr
        ear_mean = float(np.mean(smoothed))
        ear_std = float(np.std(smoothed))

        if ear < EAR_THRESHOLD:
            closed_eyes_frame += 1
        else:
            closed_eyes_frame = 0

        fatigue = optimize_fatigue(ear_mean, ear_std)

        if closed_eyes_frame >= CONSEC_FRAMES:
            fatigue = max(fatigue, 0.85)

        # markov update
        if fatigue < 0.4:
            base_state = np.array([1.0, 0.0, 0.0])
        elif fatigue < 0.6:
            base_state = np.array([0.0, 1.0, 0.0])
        else:
            base_state = np.array([0.0, 0.0, 1.0])
        state = next_state_probs(base_state)

        status = ["Awake", "Drowsy", "Asleep"][int(np.argmax(state))]
        color = (0,255,0) if status == "Awake" else (0,255,255) if status == "Drowsy" else (0,0,255)

        # overlays
        cv2.putText(frame, f"Status: {status}", (24,40), cv2.FONT_HERSHEY_SIMPLEX, 1.1, color, 3)
        cv2.putText(frame, f"EAR={ear:.3f}  Smoothed={ear_mean:.3f}", (24,80), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
        cv2.putText(frame, f"Fatigue={fatigue:.2f}", (24,110), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
        if closed_eyes_frame >= CONSEC_FRAMES:
            cv2.putText(frame, "DROWSY! Eyes closed", (24,150), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,255), 3)

    cv2.imshow("Driver Monitoring - Fixed", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
