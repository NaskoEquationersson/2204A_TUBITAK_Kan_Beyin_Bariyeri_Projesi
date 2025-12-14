import pandas as pd
import numpy as np

def read_doc(adress):

    data = pd.read_csv(adress)
    data = data.fillna(0)

    data = np.array(data)

    return data

def data_initializer(data, data_split_length):
    
    m, n = data.shape
    np.random.shuffle(data)
    
    data_dev = data[0:int(data_split_length)].T
    if data_dev.size == 0:
        Y_dev = np.array([])
        X_dev = np.empty((0,0))
    else:
        Y_dev = data_dev[0].astype(float)
        X_dev = data_dev[1:].astype(float)
    #X_dev = (X_dev - X_dev.mean(axis=1, keepdims=True)) / (X_dev.std(axis=1, keepdims=True) + 1e-8)

    data_train = data[int(data_split_length):m].T
    Y_train = data_train[0].astype(float)
    X_train = data_train[1:].astype(float)
    #X_train = (X_train - X_train.mean(axis=1, keepdims=True)) / (X_train.std(axis=1, keepdims=True) + 1e-8)
    _, m_train = X_train.shape

    return Y_dev, X_dev, Y_train, X_train, m_train

#vstack
#def combiner(arr1, arr2):

    #return np.vstack((arr1,arr2))




