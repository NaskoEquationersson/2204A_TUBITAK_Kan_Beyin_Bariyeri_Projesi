import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from b_converter import read_doc, data_initializer
from mlnasko import NeuralNetwork
from mlbformat import data as new_data


m, n = new_data.shape
Y_dev, X_dev, Y_train, X_train, m_train = data_initializer(new_data, 0)

N = NeuralNetwork(Y_dev, X_dev, Y_train, X_train, m_train)

print("\n1. Çalışmanın Başı.\n ")

iter_size = 1000
batch_size = 10
combined_loss_set = []
W1, b1, W2, b2, _ = N.gradient_descent(X = X_train, Y = Y_train, alpha = 0.001, iterations = batch_size)
W1_depo = np.zeros_like(W1)
b1_depo = np.zeros_like(b1)
W2_depo = np.zeros_like(W2)
b2_depo = np.zeros_like(b2)
for _ in range(1, iter_size):

    W1, b1, W2, b2, loss_set = N.gradient_descent(X = X_train, Y = Y_train, alpha = 0.001, iterations = batch_size)
    W1_depo += W1
    b1_depo += b1
    W2_depo += W2
    b2_depo += b2
    combined_loss_set.extend(loss_set)
    if _ % 100 == 0:
        
        print(f"Adım Sayısı: {_}, Hata Fonksiyonu: { -loss_set[-1] }")

W1_depo /= iter_size
b1_depo /= iter_size
W2_depo /= iter_size
b2_depo /= iter_size
        
#W1, b1, W2, b2, loss_set = N.gradient_descent(X = X_train, Y = Y_train, alpha = 0.001, iterations = 1000)

combined_loss_set = [-loss for loss in combined_loss_set]

plt.plot(range(1, len(combined_loss_set) + 1), combined_loss_set, label = "Hata Fonksiyonu", color = "RED")
plt.xlabel("Eğitimde Adım Sayısı")
plt.ylabel("Öğrenme Kaybı")
plt.legend()
plt.semilogy()
plt.semilogx()
plt.show()


