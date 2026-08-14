import os
import pandas as pd 
import numpy as np


DATASET_FOLDER = '/home/hp/Workspace/projects/68e8d1d70b66d_student_resource/student_resource/dataset/'
train = pd.read_csv(os.path.join(DATASET_FOLDER, 'train.csv'))
test = pd.read_csv(os.path.join(DATASET_FOLDER, 'test.csv'))
sample_test = pd.read_csv(os.path.join(DATASET_FOLDER, 'sample_test.csv'))
sample_test_out = pd.read_csv(os.path.join(DATASET_FOLDER, 'sample_test_out.csv'))

from utils import download_images
download_images(train['image_link'], '/home/hp/Workspace/projects/68e8d1d70b66d_student_resource/student_resource/images')

assert len(os.listdir('../images')) > 0