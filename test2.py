import cv2
import numpy as np
import tensorflow as tf
import time

# --- CONFIGURATION ---
TFLITE_MODEL_PATH = 'tflite_learn_779780_11 copy.tflite'  # Your downloaded .tflite file
CONFIDENCE_THRESHOLD = 0.6 # changed from 0.7 to 0.5 to 0.4
WEBCAM_INDEX = 0

# --- CORRECTED LABEL ORDER ---
# Based on our C-code debugging, this is the true order from the model:
LABELS = ['background', 'With Helmet', 'Without Helmet']

# --- LOAD THE TFLITE MODEL ---
interpreter = tf.lite.Interpreter(model_path=TFLITE_MODEL_PATH)
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()
input_height = input_details[0]['shape'][1]
input_width = input_details[0]['shape'][2]

# --- MAIN VIDEO LOOP ---
cap = cv2.VideoCapture(WEBCAM_INDEX)

while(True):
    start_time = time.time()
    
    ret, frame = cap.read()
    if not ret:
        break

    # --- PRE-PROCESS THE FRAME ---
    original_height, original_width, _ = frame.shape
    image_resized = cv2.resize(frame, (input_width, input_height))
    
    # The model expects RGB, not BGR
    image_rgb = cv2.cvtColor(image_resized, cv2.COLOR_BGR2RGB)
    
    input_data = np.expand_dims(image_rgb, axis=0)
    
    if input_details[0]['dtype'] == np.int8:
        input_data = (input_data.astype(np.float32) - 128).astype(np.int8)

    # --- RUN INFERENCE ---
    interpreter.set_tensor(input_details[0]['index'], input_data)
    interpreter.invoke()
    output_data = interpreter.get_tensor(output_details[0]['index'])[0]

    # --- POST-PROCESS THE OUTPUT (FOMO) ---
    grid_height, grid_width, num_classes = output_data.shape
    output_scale, output_zero_point = output_details[0]['quantization']
    output_data = (output_data.astype(np.float32) - output_zero_point) * output_scale

    for y in range(grid_height):
        for x in range(grid_width):
            winning_class_index = np.argmax(output_data[y][x])
            confidence = output_data[y][x][winning_class_index]
            
            # --- CORRECTED LOGIC ---
            # We only care if the winning class is NOT background (index 0)
            if winning_class_index > 0 and confidence > CONFIDENCE_THRESHOLD:
                label = LABELS[winning_class_index]
                
                cell_size_x = original_width / grid_width
                cell_size_y = original_height / grid_height
                
                x1 = int(x * cell_size_x)
                y1 = int(y * cell_size_y)
                x2 = int(x1 + cell_size_x)
                y2 = int(y1 + cell_size_y)
                
                color = (0, 255, 0) if label == 'With Helmet' else (0, 0, 255) # Green for helmet, Red for no helmet
                
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, f'{label}', (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    # --- DISPLAY THE FINAL FRAME ---
    end_time = time.time()
    fps = 1 / (end_time - start_time)
    cv2.putText(frame, f'FPS: {int(fps)}', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    
    cv2.imshow('Live Helmet Detection - Press "q" to quit', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# --- CLEANUP ---
cap.release()
cv2.destroyAllWindows()