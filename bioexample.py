import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from b_converter import read_doc, data_initializer
from mlnasko import NeuralNetwork
from mlbformat import data as new_data

m, n = new_data.shape
Y_dev, X_dev, Y_train, X_train, m_train = data_initializer(new_data, 0)


#X_copy, Y_copy = X_train.copy(), Y_train.copy()
N = NeuralNetwork(Y_dev, X_dev, Y_train, X_train, m_train)

print("\n1. Çalışmanın Başı.\n ")

iter_size = 10001

confidence_intervals = [1, 0.7, 0.5, 0.3, 0.1, 0.01]

combined_loss_set = []

for confidence_interval in confidence_intervals:
    
    print(f"\nGüven Aralığı: {confidence_interval}\n")
    
    X_copy, Y_copy = X_train.copy(), Y_train.copy()
    
    new_loss_set = []
    
    for _ in range(1, iter_size):
        
        W1, b1, W2, b2, loss_set = N.gradient_descent(X = X_copy, Y = Y_copy, alpha = 0.001, iterations = 10)
        X_new, Y_new = N.generate_example(X_copy, Y_copy, num_examples=1, confidence_interval=confidence_interval)
        X_copy, Y_copy = N.add_example(X_copy, Y_copy, X_new, Y_new)
        new_loss_set.append(-loss_set[-1])
        
        if _ % 1000 == 0:
            
            print(f"Yapay Örnek Sayısı: {_}, Hata Fonksiyonu: { -loss_set[-1] }")
        
    combined_loss_set.append(new_loss_set)

combined_int_set = []
    
print("\nint denemesi\n ")
    
X_copy, Y_copy = X_train.copy(), Y_train.copy()
new_int_set = []    
for _ in range(1, iter_size):

    W1, b1, W2, b2, loss_set = N.gradient_descent(X = X_copy, Y = Y_copy, alpha = 0.001, iterations = 10)
    X_new, Y_new = N.generate_example_int(X_copy, Y_copy, num_examples=1)
    X_copy, Y_copy = N.add_example(X_copy, Y_copy, X_new, Y_new)
    new_int_set.append(-loss_set[-1])
        
    if _ % 1000 == 0:
            
        print(f"Yapay Örnek Sayısı: {_}, Hata Fonksiyonu: { -loss_set[-1] }")
        
combined_int_set.append(new_int_set)
#Yapay Örnekler Eklendikten Sonra Hata Fonksiyonu
colors = ['RED', 'BLUE', 'PURPLE', 'PINK', 'YELLOW', 'MAGENTA']
for i in range(0, len(confidence_intervals)):
    
    plt.plot(range(1, len(combined_loss_set[i]) + 1), combined_loss_set[i], label = rf"$\gamma = {confidence_intervals[i]}$", color = colors[i])

plt.plot(range(1, len(new_int_set) + 1), new_int_set, label = r"$\gamma = $int", color = "GREEN")
#plt.plot(range(1, len(newer_loss_set) + 1), newer_loss_set, label = "Daha Az Güven Aralığıyla Yapay Örnekler Eklendikten Sonra Hata Fonksiyonu", color = "ORANGE")
plt.xlabel("Oluşturulan Yapay Örnek Sayısı")
plt.ylabel("Öğrenme Kaybı")
plt.legend()
plt.semilogy()
plt.semilogx()
plt.show()



