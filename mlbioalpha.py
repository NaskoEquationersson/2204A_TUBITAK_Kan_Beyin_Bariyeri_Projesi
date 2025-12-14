
# NOTE TO THE READER:
# Alpha has nothing to do with learning rate in this code.
# So, do not expect a linear relationship between alpha and learning rate in loglog.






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

iter_size = 1001

new_loss_set = []

alpha = 1

for _ in range(1, iter_size):

    W1, b1, W2, b2, loss_set = N.gradient_descent(X = X_train, Y = Y_train, alpha = alpha, iterations = 1001)
    alpha -= 1e-5  # Prevent division by zero
    new_loss_set.append(-loss_set[-1])
    
    if _ % 1000 == 0:
        
        print(f"Alpha Değeri: {alpha}, Hata Fonksiyonu: { -loss_set[-1] }")


plt.plot(range(0, len(new_loss_set)), new_loss_set, label = "Yapay Örnekler Eklendikten Sonra Hata Fonksiyonu", color = "GREEN")
plt.xlabel("Alpha Değeri")
plt.ylabel("Öğrenme Kaybı")
plt.legend()
plt.semilogy()
plt.semilogx()
plt.show()



