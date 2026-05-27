import cv2
import mediapipe as mp

# Inicializar los módulos de MediaPipe
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

# Configurar el detector de manos utilizando un contexto 'with' para asegurar la liberación de recursos
with mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.5
) as hands:

    # Iniciar la captura de video
    cap = cv2.VideoCapture(0)
    print("Presiona la tecla 'q' para salir...")

    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            print("No se pudo acceder a la cámara o el feed ha terminado.")
            break

        # 1. Efecto espejo e inversión de color BGR a RGB
        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # 2. Procesar la imagen con MediaPipe
        results = hands.process(rgb_frame)

        # 3. Si se detectan manos...
        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                
                # Dibujar el esqueleto de la mano (Puntos verdes, líneas azules)
                mp_drawing.draw_landmarks(
                    frame, 
                    hand_landmarks, 
                    mp_hands.HAND_CONNECTIONS,
                    mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=4),
                    mp_drawing.DrawingSpec(color=(255, 0, 0), thickness=2)
                )
                
                # Obtener dimensiones del frame para desempaquetar coordenadas píxel
                alto, ancho, _ = frame.shape
                
                # Ejemplo: Punta del dedo índice (ID 8)
                punto_indice = hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_TIP]
                cx, cy = int(punto_indice.x * ancho), int(punto_indice.y * alto)
                
                # Dibujar círculo rojo en la punta del índice
                cv2.circle(frame, (cx, cy), 10, (0, 0, 255), cv2.FILLED)

        # Mostrar el resultado en la ventana
        cv2.imshow("Sensor de Manos - MediaPipe", frame)

        # Romper el bucle si se presiona 'q'
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

# Limpieza automática de 'hands' gracias al 'with'. Solo resta liberar hardware:
cap.release()
cv2.destroyAllWindows()
