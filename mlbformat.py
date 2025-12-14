import pandas as pd
import numpy as np

data = pd.read_csv("veri_analizi2.csv").to_numpy()

#Turn all 'yes' into 1 and 'no' into 0
for i in range(data.shape[0]):
    for j in range(data.shape[1]):
        if data[i][j] == 'yes':
            data[i][j] = 1
        elif data[i][j] == 'no':
            data[i][j] = 0

data = np.delete(data, [0, 1, 14], axis=1)

i, j = 0, 2
data = data[:, [j if x == i else i if x == j else x for x in range(data.shape[1])]]

if __name__ == "__main__":
    print(data)
