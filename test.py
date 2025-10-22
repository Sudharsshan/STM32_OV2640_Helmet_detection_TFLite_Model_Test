import cv2
import numpy as np
import tensorflow as tf
import time

# --- CONFIGURATION ---
TFLITE_MODEL_PATH = 'tflite_learn_779780_11.tflite'  # Your downloaded .tflite file
CONFIDENCE_THRESHOLD = 0.7
WEBCAM_INDEX = 0

LABELS = ['With Helmet', 'Without Helmet', 'background']

# --- LOAD THE TFLITE MODEL ---
interpreter = tf.lite.Interpreter(model_path=TFLITE_MODEL_PATH)
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()
input_height = input_details[0]['shape'][1]
input_width = input_details[0]['shape'][2]

print(f"Model expects input size: {input_width}x{input_height} with 3 channels")

# --- MAIN VIDEO LOOP ---
cap = cv2.VideoCapture(WEBCAM_INDEX)

while(True):
    start_time = time.time()
    
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame")
        break

    # --- PRE-PROCESS THE FRAME (CORRECTED) ---
    original_height, original_width, _ = frame.shape
    
    # 1. Resize the image to what the model expects
    image_resized = cv2.resize(frame, (input_width, input_height))
    
    # 2. Add the batch dimension
    input_data = np.expand_dims(image_resized, axis=0)
    
    # 3. Cast to the correct data type (int8) if the model is quantized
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
            
            if winning_class_index < (len(LABELS) - 1) and confidence > CONFIDENCE_THRESHOLD:
                label = LABELS[winning_class_index]
                
                cell_size_x = original_width / grid_width
                cell_size_y = original_height / grid_height
                
                x1 = int(x * cell_size_x)
                y1 = int(y * cell_size_y)
                x2 = int(x1 + cell_size_x)
                y2 = int(y1 + cell_size_y)
                
                color = (0, 255, 0) if label == 'With Helmet' else (0, 0, 255)
                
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