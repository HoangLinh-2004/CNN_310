import src.data_utils as utils  # các hàm hỗ trợ YOLO
import cv2
import numpy as np


class detectNumberPlate(object):
    def __init__(self, classes_path, config_path, weight_path, threshold=0.5):
        self.weight_path = weight_path
        self.cfg_path = config_path
        self.labels = utils.get_labels(classes_path)  # đọc nhãn lớp từ file yolo.names
        self.threshold = threshold  # ngưỡng confidence để chấp nhận detection

        # Load YOLO model
        self.model = cv2.dnn.readNet(model=self.weight_path, config=self.cfg_path)

    def detect(self, image):
        boxes = []        # lưu bounding box: x_min, y_min, width, height
        classes_id = []   # lưu class index
        confidences = []  # lưu confidence score
        scale = 0.00392   # chuẩn hóa pixel 0-255 → 0-1

        # Tạo blob từ ảnh input để YOLO xử lý
        blob = cv2.dnn.blobFromImage(
            image,
            scalefactor=scale,  # scale ảnh
            size=(416, 416),    # YOLO input size
            mean=(0, 0, 0),     # không trừ mean
            swapRB=True,        # BGR → RGB
            crop=False
        )
        height, width = image.shape[:2]

        # Forward pass qua mạng YOLO
        self.model.setInput(blob)
        outputs = self.model.forward(utils.get_output_layers(self.model))  # lấy output layer YOLO

        # Xử lý kết quả detections
        for output in outputs:
            for i in range(len(output)):
                scores = output[i][5:]               # phần scores của các lớp
                class_id = np.argmax(scores)         # lớp có score cao nhất
                confidence = float(scores[class_id]) # confidence lớp đó

                if confidence > self.threshold:     # nếu confidence > threshold
                    # Chuyển từ bbox chuẩn YOLO sang tọa độ ảnh gốc
                    center_x = int(output[i][0] * width)
                    center_y = int(output[i][1] * height)
                    detected_width = int(output[i][2] * width)
                    detected_height = int(output[i][3] * height)

                    x_min = center_x - detected_width / 2
                    y_min = center_y - detected_height / 2

                    boxes.append([x_min, y_min, detected_width, detected_height])
                    classes_id.append(class_id)
                    confidences.append(confidence)

        # Non-Max Suppression (loại bbox trùng nhau)
        indices = cv2.dnn.NMSBoxes(
            boxes,
            confidences,
            score_threshold=self.threshold,
            nms_threshold=0.4
        )

        coordinates = []
        if len(indices) > 0:
            # Flatten nếu indices là numpy array
            indices = indices.flatten() if isinstance(indices, np.ndarray) else indices
            for index in indices:
                x_min, y_min, width_box, height_box = boxes[index]
                x_min = round(x_min)
                y_min = round(y_min)
                coordinates.append((x_min, y_min, width_box, height_box))  # lưu kết quả cuối

        return coordinates  # trả về danh sách bbox: [(x_min, y_min, w, h), ...]
