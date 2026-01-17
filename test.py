import os
os.environ["TF_CPP_MIN_LOG_LEVEL"]="2"

import numpy as np
import cv2
import pandas as pd
from glob import glob
import tqdm
import tensorflow as tf
from tensorflow.keras.utils import CustomObjectScope
from sklearn.metrics import f1_score, jaccard_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from metrics import dice_loss,dice_coeff
from train import load_dataset
from model import build_model

H=256
W=256

def create_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)

def save_results(image, mask, y_pred, save_image_path):
    mask = np.expand_dims(mask, axis=-1)
    mask = np.concatenate([mask, mask, mask], axis=-1)

    y_pred = np.expand_dims(y_pred, axis=-1)
    y_pred = np.concatenate([y_pred, y_pred, y_pred], axis=-1)
    y_pred = y_pred * 255

    line = np.ones((H, 10, 3)) * 255

    cat_images = np.concatenate([image, line, mask, line, y_pred], axis=1)
    cv2.imwrite(save_image_path, cat_images)


if __name__=='__main__':
    np.random.seed(42)
    tf.random.set_seed(42)

    create_dir("results")


    model = build_model((256,256,3))


    model.load_weights(os.path.join("files", "model.h5"))

    model.compile(
        optimizer="adam",
        loss=dice_loss,
        metrics=[dice_coeff]
    )

    dataset_path = "/home/pranav/Desktop/Brain_Tumor_Segementation"
    (train_x, train_y), (valid_x, valid_y), (test_x, test_y) = load_dataset(dataset_path)

    SCORE=[]
    for x,y in tqdm.tqdm(zip(test_x,test_y), total=len(test_y)):
        name=x.split("/")[-1]

        image=cv2.imread(x,cv2.IMREAD_COLOR)
        image=cv2.resize(image,(H,W))
        x=image/255.0
        x=np.expand_dims(x,axis=0)

        mask=cv2.imread(y,cv2.IMREAD_GRAYSCALE)
        mask=cv2.resize(mask,(H,W))

        y_pred=model.predict(x,verbose=0)
        y_pred=np.squeeze(y_pred,axis=-1)
        y_pred=np.squeeze(y_pred,axis=0)
        y_pred=y_pred>=0.5
        y_pred=y_pred.astype(np.int32)

        save_image_path = os.path.join("results",name)
        save_results(image, mask, y_pred, save_image_path)

        mask = mask / 255.0
        mask = (mask > 0.5).astype(np.int32).flatten()
        y_pred = y_pred.flatten()

        f1_value = f1_score(mask, y_pred, labels=[0, 1], average="binary")
        jac_value = jaccard_score(mask, y_pred, labels=[0, 1], average="binary")
        recall_value = recall_score(mask, y_pred, labels=[0, 1], average="binary", zero_division=0)
        precision_value = precision_score(mask, y_pred, labels=[0, 1], average="binary", zero_division=0)
        SCORE.append([name, f1_value, jac_value, recall_value, precision_value])

    score = [s[1:] for s in SCORE]
    score = np.mean(score, axis=0)
    print(f"F1: {score[0]:0.5f}")
    print(f"Jaccard: {score[1]:0.5f}")
    print(f"Recall: {score[2]:0.5f}")
    print(f"Precision: {score[3]:0.5f}")

    df = pd.DataFrame(SCORE, columns=["Image", "F1", "Jaccard", "Recall", "Precision"])
    df.to_csv("files/score.csv")