import tensorflow.keras as keras
import numpy as np

from src import data_utils  # import các hàm hỗ trợ xử lý dữ liệu (load digits và alphas)

class Datasets(object):
    def __init__(self):
        self.all_data = []  # list chứa toàn bộ dữ liệu sau khi kết hợp

        # Load dữ liệu số và chữ từ file .npy
        self.digits_data = data_utils.get_digits_data('./data/digits.npy')  # list (image, label) cho số
        self.alphas_data = data_utils.get_alphas_data('./data/alphas.npy')  # list (image, label) cho chữ

        # Chuyển đổi dữ liệu thành format chung và gộp vào self.all_data
        self.convert_data_format()

    def gen(self):
        # Xáo trộn dữ liệu để khi train, model không học theo thứ tự cố định
        np.random.shuffle(self.all_data)
        images = []
        labels = []

        # tách dữ liệu thành 2 list: images và labels
        for i in range(len(self.all_data)):
            image, label = self.all_data[i]
            images.append(image)
            labels.append(label)

        # chuyển labels sang dạng one-hot vector (32 lớp: 0-20 là chữ, 21-30 là số, 31 là BG)
        labels = keras.utils.to_categorical(labels, num_classes=32)
        return images, labels  # trả về 2 mảng: images, labels

    def convert_data_format(self):
        # Gộp digits data vào all_data
        for i in range(len(self.digits_data)):
            image = self.digits_data[i][0]
            label = self.digits_data[i][1]
            self.all_data.append((image, label))

        # Gộp alpha data vào all_data
        # Nhân số lượng alpha data lên 8 lần để cân bằng với digits data
        nb_alphas_data = len(self.alphas_data)
        for i in range(nb_alphas_data * 8):
            # dùng modulo để lặp lại alpha data nếu i vượt quá số lượng alpha thực tế
            image = self.alphas_data[i % nb_alphas_data][0]
            label = self.alphas_data[i % nb_alphas_data][1]
            self.all_data.append((image, label))
