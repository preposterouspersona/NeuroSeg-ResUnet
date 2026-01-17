import os
os.environ['TF_CPP_MIN_LOG_LEVEL']='2'

import numpy as np
import cv2
import glob
from sklearn.utils import shuffle
import tensorflow as tf
from tensorflow.keras.callbacks import ModelCheckpoint, CSVLogger, ReduceLROnPlateau, EarlyStopping, TensorBoard
from tensorflow.keras.optimizers import Adam
from sklearn.model_selection import train_test_split
from model import build_model
from metrics import dice_loss,dice_coeff

H=256
W=256

def create_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)

def load_dataset(path, split=0.2):
    images=sorted(glob.glob(os.path.join(path,"images",'*.png')))
    masks=sorted(glob.glob(os.path.join(path, "masks", '*.png')))

    split_size = int(len(images)*split)
    train_x, temp_x, train_y, temp_y = train_test_split(
        images, masks, test_size=split, random_state=42
    )


    valid_x, test_x, valid_y, test_y = train_test_split(
        temp_x, temp_y, test_size=0.5, random_state=42
    )

    return (train_x, train_y), (valid_x, valid_y), (test_x, test_y)

def read_image(path):
    path=path.decode()
    x=cv2.imread(path,cv2.IMREAD_COLOR)
    x=cv2.resize(x,(W,H))
    x=x/255.0
    x=x.astype(np.float32)
    return x

def read_mask(path):
    path=path.decode()
    x = cv2.imread(path,cv2.IMREAD_GRAYSCALE)
    x = cv2.resize(x, (W, H))
    x = x / 255.0
    x = x.astype(np.float32)
    x=np.expand_dims(x,axis=-1) #converting mask to same dimensions as images
    return x


# Takes in tensor input, converts to numpy for img reading, converts numpy output to tensors.
def tf_parse(x,y):
    def _parse(x,y):
        x=read_image(x)
        y=read_mask(y)
        return x,y
    x,y=tf.numpy_function(_parse,[x,y],[tf.float32,tf.float32])
    x.set_shape([H,W,3]) # image
    y.set_shape([H,W,1]) # mask
    return x,y

def tf_dataset(X, Y, batch=1):
    dataset = tf.data.Dataset.from_tensor_slices((X, Y))
    dataset = dataset.map(tf_parse)
    dataset = dataset.batch(batch)
    dataset = dataset.prefetch(5)
    return dataset

if __name__=='__main__':
    np.random.seed(42)
    tf.random.set_seed(42)

    create_dir('files')

    #hyperparameters
    batch_size=8
    lr=1e-4
    num_epochs=50
    model_path=os.path.join('files', 'model.h5')
    csv_path=os.path.join('files', 'log.csv')

    # loading the dataset, 80,10,10 split.
    dataset_path="/home/pranav/Desktop/Brain_Tumor_Segementation"
    (train_x, train_y), (valid_x, valid_y), (test_x, test_y) = load_dataset(dataset_path)
    print(f"Train: {len(train_x)} - {len(train_y)}")
    print(f"Valid: {len(valid_x)} - {len(valid_y)}")
    print(f"Test : {len(test_x)} - {len(test_y)}")

    train_dataset = tf_dataset(train_x, train_y,batch=batch_size)
    valid_dataset = tf_dataset(valid_x, valid_y,batch=batch_size)

    #MODEL
    model = build_model((H,W,3))
    model.compile(loss=dice_loss,optimizer=Adam(lr),metrics=[dice_coeff])

    callbacks = [
        ModelCheckpoint(filepath=model_path, verbose=1, save_best_only=True),
        ReduceLROnPlateau(mode='min',monitor='val_loss', factor=0.1, patience=5, min_lr=1e-7, verbose=1),
        CSVLogger(csv_path),
        EarlyStopping(monitor='val_loss', patience=20,restore_best_weights=True),
    ]

    model.fit(
        train_dataset,
        epochs=num_epochs,
        validation_data=valid_dataset,
        callbacks=callbacks
    )