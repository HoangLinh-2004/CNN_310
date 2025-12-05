import numpy as np
from tensorflow.keras import optimizers
from tensorflow.keras.layers import Dense, Conv2D, MaxPooling2D, Dropout, Flatten
from tensorflow.keras.callbacks import ReduceLROnPlateau, ModelCheckpoint
from tensorflow.keras.models import Sequential

from src.char_classification import config  # import config chứa BATCH_SIZE, EPOCHS
from src.char_classification.data_provider import Datasets  # import class Datasets xử lý dữ liệu

# Bảng ánh xạ label → ký tự (A-Z, 0-9, Background)
ALPHA_DICT = {0: 'A', 1: 'B', 2: 'C', 3: 'D', 4: 'E', 5: 'F', 6: 'G', 7: 'H', 8: 'K', 9: 'L', 10: 'M', 11: 'N', 12: 'P',
              13: 'R', 14: 'S', 15: 'T', 16: 'U', 17: 'V', 18: 'X', 19: 'Y', 20: 'Z',
              21: '0', 22: '1', 23: '2', 24: '3', 25: '4', 26: '5', 27: '6', 28: '7', 29: '8', 30: '9',
              31: "Background"}


class CNN_Model(object):
    def __init__(self, trainable=True):
        self.batch_size = config.BATCH_SIZE  # batch size khi train
        self.trainable = trainable
        self.num_epochs = config.EPOCHS      # số epoch train

        # Xây dựng model CNN
        self._build_model()

        # Nếu trainable=True thì load dữ liệu và show model summary
        if trainable:
            self.model.summary()
            self.data = Datasets()  # load dữ liệu chữ và số đã được gộp và preprocess

        # Compile model với loss categorical_crossentropy (vì one-hot labels) và Adam optimizer
        self.model.compile(loss="categorical_crossentropy", optimizer=optimizers.Adam(1e-3), metrics=['acc'])

    def _build_model(self):
        # Xây dựng model Sequential CNN
        self.model = Sequential()

        # Block 1
        self.model.add(Conv2D(32, (3, 3), padding='same', activation='relu', input_shape=(28, 28, 1)))
        self.model.add(Conv2D(32, (3, 3), activation='relu'))
        self.model.add(MaxPooling2D(pool_size=(2, 2)))
        self.model.add(Dropout(0.25))  # giảm overfitting

        # Block 2
        self.model.add(Conv2D(64, (3, 3), padding='same', activation='relu'))
        self.model.add(Conv2D(64, (3, 3), activation='relu'))
        self.model.add(MaxPooling2D(pool_size=(2, 2)))
        self.model.add(Dropout(0.25))

        # Block 3
        self.model.add(Conv2D(64, (3, 3), padding='same', activation='relu'))
        self.model.add(Conv2D(64, (3, 3), activation='relu'))
        self.model.add(MaxPooling2D(pool_size=(2, 2)))
        self.model.add(Dropout(0.25))

        # Fully connected layers
        self.model.add(Flatten())
        self.model.add(Dense(512, activation='relu'))
        self.model.add(Dropout(0.5))
        self.model.add(Dense(32, activation='softmax'))  # 32 class output (A-Z + 0-9 + BG)

    def train(self):
        # Callback giảm learning rate khi val_acc không cải thiện
        reduce_lr = ReduceLROnPlateau(monitor='val_acc', factor=0.2, patience=5, verbose=1)
        # Callback lưu model tốt nhất dựa trên val_acc
        cpt_save = ModelCheckpoint('./weight.h5', save_best_only=True, monitor='val_acc', mode='max')

        print("Training......")
        trainX, trainY = self.data.gen()  # lấy dữ liệu images và labels
        trainX = np.array(trainX)

        # Fit model
        self.model.fit(trainX, trainY,
                       validation_split=0.15,  # dùng 15% làm validation
                       callbacks=[cpt_save, reduce_lr],
                       verbose=1,
                       epochs=self.num_epochs,
                       shuffle=True,
                       batch_size=self.batch_size)
