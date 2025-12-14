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

#iter_size = 1000001
#alpha = 0.01
#new_loss_set = []

#for _ in range(1, iter_size):
    
    #if _ % 10000 == 0:
        
        #X_new, Y_new = N.generate_example(X_train, Y_train, num_examples=10, confidence_interval=0.7)
        #X_train, Y_train = N.add_example(X_train, Y_train, X_new, Y_new)
    
    #W1, b1, W2, b2, loss_set = N.gradient_descent(X = X_train, Y = Y_train, alpha = alpha, iterations = 10)
    
    #new_loss_set.append(-loss_set[-1])
    
    #if _ % 200000 == 0:
            
        #alpha = alpha / 10
    
    #if _ % 1000 == 0:
        
        #print(f"Adım Sayısı: {_}, Yapay Örnek Sayısı: {_ // 1000}, alpha: {alpha}, Hata Fonksiyonu: { -loss_set[-1] }")
    
# use fewer iterations for quick verification; revert to larger value when satisfied
W1, b1, W2, b2, new_loss_set = N.opt_gradient_descent(X = X_train, Y = Y_train, alpha = 0.01, iterations = 1000000, confidence_interval=0.9, num_examples=1)

new_loss_set = [-val for val in new_loss_set]

# quick numeric checks for verification
#print(f"Loss entries: {len(new_loss_set)}")
#print("First 5 loss values:", new_loss_set[:5])
#print("Last 5 loss values:", new_loss_set[-5:])
#if len(new_loss_set) > 1:
#    diffs = np.diff(new_loss_set)
#    print("Mean diff:", diffs.mean())
#    print("Decreasing steps:", int(np.sum(diffs < 0)), "Increasing steps:", int(np.sum(diffs > 0)))

plt.plot(range(1, len(new_loss_set) + 1), new_loss_set, label = "En Optimize Yöntemle Hata Fonksiyonu", color = "GREEN")
plt.xlabel("Adım Sayısı")
plt.ylabel("Öğrenme Kaybı")
plt.title("Yapay Örnekler Eklenerek ve Öğrenme Hızı Azaltılarak Hata Fonksiyonu")
plt.legend()
plt.semilogy()
plt.semilogx()
plt.show()



