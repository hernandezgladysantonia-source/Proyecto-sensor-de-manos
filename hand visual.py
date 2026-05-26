import cv2
import mediapipe as mp

# Inicializar los módulos de MediaPipe para el dibujo y el rastreo de manos
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

# Configurar el detector de manos
hands = mp_hands.Hands(
    static_image_mode=False,       # Falso para que procese video en tiempo real
    max_num_hands=2,               # Número máximo de manos que quieres detectar
    min_detection_confidence=0.7,  # Confianza mínima para detectar la mano
    min_tracking_confidence=0.5    # Confianza mínima para el seguimiento
)

# Iniciar la captura de video desde la cámara web (0 suele ser la cámara integrada)
cap = cv2.VideoCapture(0)

print("Presiona la tecla 'q' para salir...")

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        print("No se pudo acceder a la cámara.")
        break

    # Invertir la imagen horizontalmente para un efecto espejo más natural
    frame = cv2.flip(frame, 1)

    # MediaPipe trabaja con imágenes en RGB, pero OpenCV lee en BGR. 
    # Hay que hacer la conversión.
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Procesar la imagen y buscar las manos
    results = hands.process(rgb_frame)

    # Si se detecta alguna mano en la pantalla...
    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            # Dibujar las conexiones y los puntos de la mano en el frame original
            mp_drawing.draw_landmarks(
                frame, 
                hand_landmarks, 
                mp_hands.HAND_CONNECTIONS,
                mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=4), # Color de puntos
                mp_drawing.DrawingSpec(color=(255, 0, 0), thickness=2)  # Color de líneas
            )
            
            # Opcional: Obtener las coordenadas de un punto específico
            # Por ejemplo, la punta del dedo índice es el ID 8
            punto_indice = hand_landmarks.landmark[8]
            alto, ancho, _ = frame.shape
            cx, cy = int(punto_indice.x * ancho), int(punto_indice.y * alto)
            
            # Dibujar un círculo rojo grande en la punta del dedo índice
            cv2.circle(frame, (cx, cy), 10, (0, 0, 255), cv2.FILLED)

    # Mostrar la ventana con el resultado
    cv2.imshow("Sensor de Manos - MediaPipe", frame)

    # Romper el bucle si se presiona la tecla 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Limpieza final: liberar cámara y cerrar ventanas
cap.release()
cv2.destroyAllWindows()