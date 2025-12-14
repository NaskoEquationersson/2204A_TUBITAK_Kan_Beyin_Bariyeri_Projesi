import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from b_converter import read_doc, data_initializer
from mlnasko import NeuralNetwork
from mlbformat import data as new_data


#data = read_doc("veri_analizi1.csv")
#data = np.delete(data, [0, 3, 13], axis=1)
#i, j = 0, 1
#data = data[:, [j if x == i else i if x == j else x for x in range(data.shape[1])]]
#m, n = data.shape
#print(data, " \n")
m, n = new_data.shape
Y_dev, X_dev, Y_train, X_train, m_train = data_initializer(new_data, 0)
X_cont, Y_cont = X_train.T.copy(), Y_train.T.copy()

#print(X_train, "\n", Y_train, "\n")

N = NeuralNetwork(Y_dev, X_dev, Y_train, X_train, m_train)

print("\n1. Çalışmanın Başı.\n ")

W1, b1, W2, b2, loss_set = N.gradient_descent(X = X_train, Y = Y_train, alpha = 0.001, iterations = 1000001)

old_W1, old_b1, old_W2, old_b2 = W1.copy(), b1.copy(), W2.copy(), b2.copy()

loss_set = [-loss for loss in loss_set]

new_X, new_Y = N.generate_example(X_train, Y_train, num_examples=1000)

X_train, Y_train = N.add_example(X_train, Y_train, new_X, new_Y)

W1, b1, W2, b2, loss_set1 = N.gradient_descent(X = X_train, Y = Y_train, alpha = 0.001, iterations = 1000001)

loss_set1 = [-loss for loss in loss_set1]

print("\n2. Çalışmanın Sonu.\n ")
print("Orijinal eğitim verisinin tahmini: \n", N.make_predictions(X_cont.T, old_W1, old_b1, old_W2, old_b2).T)
print("Yapay örnekler eklendikten sonraki eğitim verisinin tahmini: \n", N.make_predictions(X_cont.T, W1, b1, W2, b2).T)
print("Orijinal eğitim verisinin gerçek etiketleri: \n", Y_cont.T)

plt.plot(range(0, len(loss_set)), loss_set, label = "Hata Fonksiyony", color = "RED")
plt.plot(range(0, len(loss_set1)), loss_set1, label = "Yapay Örnekler Eklendikten Sonra Hata Fonksiyonu", color = "BLUE")
plt.xlabel("Eğitimde Adım Sayısı")
plt.ylabel("Öğrenme Kaybı")
plt.legend()
plt.title("Adım Sayısının Öğrenme Kaybına Etkisi")
plt.semilogy()
plt.semilogx()
plt.show()


