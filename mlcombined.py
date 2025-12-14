import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from b_converter import read_doc, data_initializer
from mlnasko import NeuralNetwork
from mlbformat import data as new_data

#----------------------------------------------------------------------------#

# General Structure of the Code to Demonstrate Neural Network Functionality

#1. Data Loading and Initialization, Graph Setup

#2. Training on Iterations

#3. Generating Synthetic Examples and Adding to Training Set with Relative Confidence Intervals and int

#4. Optimized Training with Synthetic Examples, Confidence Intervals, int and Learning Rate Adjustment

#5. Plotting Loss Curves

#----------------------------------------------------------------------------#

# Terminolohy Note:

# Iteration = Eta (η in Greek)

# Synthetic Example = Chi (χ in Greek)

# Alpha = alpha (Learning Rate) (α in Greek)

# Confidence Interval = Gamma (γ in Greek)

# Learning Loss = LL

#----------------------------------------------------------------------------#
# This part is to demonstrate the basic functionality of the neural network.


#data = read_doc("veri_analizi1.csv")
#data = np.delete(data, [0, 3, 13], axis=1)
#i, j = 0, 1
#data = data[:, [j if x == i else i if x == j else x for x in range(data.shape[1])]]
#m, n = data.shape
#print(data, " \n")
m, n = new_data.shape
Y_dev, X_dev, Y_train, X_train, m_train = data_initializer(new_data, 0)

#print(X_train, "\n", Y_train, "\n")

N = NeuralNetwork(Y_dev, X_dev, Y_train, X_train, m_train)

'''
fig, axd = plt.subplot_mosaic([['upleft', 'upright'], ['low', 'low']], layout='constrained')
axiter = axd['upleft']
axexmpl = axd['upright']
axeopt = axd['low']
axiter.set_title('Grafik 1: Eğitimde Adım Sayısı Arttırılan Model Grafiği')
axexmpl.set_title('Grafik 2: Eğitimde Güven Aralıklarına ve Örnek Kabul Etme Yollarına Göre Yapay Örnekler Eklenen Model Grafiği')
axeopt.set_title('Grafik 3: Yapay Örnekler Eklenerek, Öğrenme Hızı Azaltılarak ve Adım Sayısı Arttırılarak Optimize Edilen Model Grafiği')

axiter.set_xlabel(r"Eğitimde Adım Sayısı ($\eta$)")
axiter.set_ylabel("Öğrenme Kaybı (LL)")
axexmpl.set_xlabel(r"Oluşturulan Yapay Örnek Sayısı ($\chi$)")
axexmpl.set_ylabel("Öğrenme Kaybı (LL)")
axeopt.set_xlabel(r"Adım Sayısı ($\eta$)")
axeopt.set_ylabel("Öğrenme Kaybı (LL)")
axiter.loglog()
axeopt.loglog()
axexmpl.loglog()
axiter.legend()
axexmpl.legend()
axeopt.legend()
'''

fig, axd = plt.subplot_mosaic([['upleft', 'upright'], ['low', 'low']], layout='constrained')
axiter = axd['upleft']
axexmpl = axd['upright']
axeopt = axd['low']


#----------------------------------------------------------------------------#

print("\nİterasyon Kısmı\n ")

W1, b1, W2, b2, loss_set = N.gradient_descent(X = X_train, Y = Y_train, alpha = 0.001, iterations = 1000000)

loss_set = [-loss for loss in loss_set]

#print("\İterasyon Sonu\n ")

#----------------------------------------------------------------------------#
# This part is to demonstrate the effect of adding synthetic examples to the training set.
#----------------------------------------------------------------------------#

#new_X, new_Y = N.generate_example(X_train, Y_train, num_examples=1000)

#X_train, Y_train = N.add_example(X_train, Y_train, new_X, new_Y)

#W1, b1, W2, b2, loss_set1 = N.gradient_descent(X = X_train, Y = Y_train, alpha = 0.001, iterations = 1001)

#loss_set1 = [-loss for loss in loss_set1]

#----------------------------------------------------------------------------#

#print("\nİterasyon Grafik Kısmı\n ")

axiter.plot(range(1, len(loss_set) + 1), loss_set, label = "Hata Fonksiyonu", color = "RED")
#plt.plot(range(0, len(loss_set1)), loss_set1, label = "Yapay Örnekler Eklendikten Sonra Hata Fonksiyonu", color = "BLUE")
#plt.xlabel("Eğitimde Adım Sayısı")
#plt.ylabel("Öğrenme Kaybı")
#plt.legend()
#plt.semilogy()
#plt.semilogx()

print("\nİterasyon Sonu\n ")

#----------------------------------------------------------------------------#

print("\nSentetkik Örnek Kısmı\n ")

#X_copy, Y_copy, m_train_copy = X_train.copy(), Y_train.copy(), m_train
N = NeuralNetwork(Y_dev, X_dev, Y_train, X_train, m_train)

print("\n1. Çalışmanın Başı.\n ")

#iter_size = 10001

#new_loss_set = []

#for _ in range(1, iter_size):

    #W1, b1, W2, b2, loss_set = N.gradient_descent(X = X_train, Y = Y_train, alpha = 0.001, iterations = 10)
    #X_new, Y_new = N.generate_example(X_train, Y_train, num_examples=1, confidence_interval=0.7)
    #X_train, Y_train = N.add_example(X_train, Y_train, X_new, Y_new)
    #new_loss_set.append(-loss_set[-1])
    
    #if _ % 1000 == 0:
        
        #print(f"Yapay Örnek Sayısı: {_}, Hata Fonksiyonu: { -loss_set[-1] }")
     
     
#newer_loss_set = []
        
#for _ in range(1, iter_size):

    #W1, b1, W2, b2, loss_set_1 = N.gradient_descent(X = X_copy, Y = Y_copy, alpha = 0.001, iterations = 10)
    #X_new, Y_new = N.generate_example(X_copy, Y_copy, num_examples=1, confidence_interval=0.5)
    #X_train, Y_train = N.add_example(X_copy, Y_copy, X_new, Y_new)
    #newer_loss_set.append(-loss_set_1[-1])
    
    #if _ % 1000 == 0:
        
        #print(f"Yapay Örnek Sayısı: {_}, Hata Fonksiyonu: { -loss_set_1[-1] }")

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
    
    axexmpl.plot(range(1, len(combined_loss_set[i]) + 1), combined_loss_set[i], label = rf"$\gamma = {confidence_intervals[i]}$", color = colors[i])

axexmpl.plot(range(1, len(new_int_set) + 1), new_int_set, label = r"$\gamma = $int", color = "GREEN")


#plt.plot(range(1, len(new_loss_set) + 1), new_loss_set, label = "Yapay Örnekler Eklendikten Sonra Hata Fonksiyonu", color = "GREEN")
#plt.plot(range(1, len(newer_loss_set) + 1), newer_loss_set, label = "Daha Az Güven Aralığıyla Yapay Örnekler Eklendikten Sonra Hata Fonksiyonu", color = "ORANGE")
#plt.xlabel("Oluşturulan Yapay Örnek Sayısı")
#plt.ylabel("Öğrenme Kaybı")
#plt.legend()
#plt.semilogy()
#plt.semilogx()

print("\nSentetkik Örnek Sonu\n ")

#----------------------------------------------------------------------------#

print("\nOptimize Model Kısmı\n ")

print("\n1. Çalışmanın Başı.\n ")

#iter_size = 1000001
#alpha = 1
#new_loss_set = []

#for _ in range(1, iter_size):
    
    #if _ % 20000 == 0:
        #alpha = alpha / 10
    
    #W1, b1, W2, b2, loss_set = N.gradient_descent(X = X_train, Y = Y_train, alpha = alpha, iterations = 11)

    #if _ % 10000 == 0:
        
        #X_new, Y_new = N.generate_example(X_train, Y_train, num_examples=10)
        #X_train, Y_train = N.add_example(X_train, Y_train, X_new, Y_new)

    #new_loss_set.append(-loss_set[-1])
    
    #if _ % 1000 == 0:
        
        #print(f"Adım Sayısı: {_}, Yapay Örnek Sayısı: {_ // 1000}, alpha: {alpha}, Hata Fonksiyonu: { -loss_set[-1] }")

W1, b1, W2, b2, new_loss_set = N.opt_gradient_descent(X = X_train, Y = Y_train, alpha = 0.01, iterations = 1000000, confidence_interval=0.9, num_examples=1)

new_loss_set = [-val for val in new_loss_set]

axeopt.plot(range(1, len(new_loss_set) + 1), new_loss_set, label = "Optimize Yöntemle Hata Fonksiyonu", color = "RED")
#plt.xlabel("Adım Sayısı")
#plt.ylabel("Öğrenme Kaybı")
#plt.title("Yapay Örnekler Eklenerek ve Öğrenme Hızı Azaltılarak Hata Fonksiyonu")
#plt.legend()
#plt.semilogy()
#plt.semilogx()

#----------------------------------------------------------------------------#

axiter.set_title('Grafik 1: Eğitimde Adım Sayısı Arttırılan Model')
axexmpl.set_title('Grafik 2: Eğitimde Güven Aralıklarına ve Örnek Kabul Etme Yollarına Göre Yapay Örnekler Eklenen Model')
axeopt.set_title('Grafik 3: Yapay Örnekler Eklenerek, Öğrenme Hızı Azaltılarak ve Adım Sayısı Arttırılarak Optimize Edilen Model')
axiter.set_xlabel(r"Eğitimde Adım Sayısı ($\eta$)")
axiter.set_ylabel("Öğrenme Kaybı (LL)")
axexmpl.set_xlabel(r"Oluşturulan Yapay Örnek Sayısı ($\chi$)")
axexmpl.set_ylabel("Öğrenme Kaybı (LL)")
axeopt.set_xlabel(r"Adım Sayısı ($\eta$)")
axeopt.set_ylabel("Öğrenme Kaybı (LL)")
axiter.loglog()
axeopt.loglog()
axexmpl.loglog()
axiter.legend()
axexmpl.legend()
axeopt.legend()



plt.show()

plt.savefig("saved_final.png")
#----------------------------------------------------------------------------#

