import numpy as np

class NeuralNetwork:

    def __init__(self, Y_dev, X_dev, Y_train, X_train, m_train):

        self.Y_dev = Y_dev
        self.X_dev = X_dev
        self.Y_train = Y_train
        self.X_train = X_train
        self.m_train = m_train

    def init_params(self):

        input_size = self.X_train.shape[0]
        hidden_size = 50
        # ensure output_size matches the class count (handles non-consecutive labels)
        output_size = int(np.max(self.Y_train)) + 1

        W1 = np.random.rand(hidden_size, input_size) - 0.5
        b1 = np.random.rand(hidden_size, 1) - 0.5
        W2 = np.random.rand(output_size, hidden_size) - 0.5
        b2 = np.random.rand(output_size, 1) - 0.5
        return W1, b1, W2, b2

    def ReLU(self, Z):
        return np.maximum(Z,0)
    
    def softmax(self, Z):
        expZ = np.exp(Z - np.max(Z, axis=0, keepdims=True))
        return expZ / np.sum(expZ, axis=0, keepdims=True)

    def forward_prop(self, W1, b1, W2, b2, X):
        Z1 = W1.dot(X) + b1
        A1 = self.ReLU(Z1)
        Z2 = W2.dot(A1) + b2
        A2 = self.softmax(Z2)
        return Z1, A1, Z2, A2
    
    def ReLU_deriv(self, Z):
        return Z > 0
    
    def one_hot(self, Y, A2):
        Y = Y.astype(int)
        num_classes = np.max(Y) + 1
        one_hot_Y = np.zeros((num_classes, Y.size))
        one_hot_Y[Y, np.arange(Y.size)] = 1
        return one_hot_Y
    
    def backward_prop(self, Z1, A1, Z2, A2, W1, W2, X, Y):
        # Use current batch size for gradient normalization (not the initial training size)
        one_hot_Y = self.one_hot(Y, A2)
        m = Y.size
        dZ2 = A2 - one_hot_Y
        dW2 = 1 / m * dZ2.dot(A1.T)
        db2 = 1 / m * np.sum(dZ2, axis=1, keepdims=True)
        dZ1 = W2.T.dot(dZ2) * self.ReLU_deriv(Z1)
        dW1 = 1 / m * dZ1.dot(X.T)
        db1 = 1 / m * np.sum(dZ1, axis=1, keepdims=True)
        return dW1, db1, dW2, db2
    
    def update_params(self, W1, b1, W2, b2, dW1, db1, dW2, db2, alpha):
        W1 = W1 - alpha * dW1
        W2 = W2 - alpha * dW2
        b1 = b1 - alpha * db1
        b2 = b2 - alpha * db2
        return W1, b1, W2, b2
    
    def get_predictions(self, A2):
        return np.argmax(A2, 0)
        
    def get_accuracy(self, predictions, Y, print = True):
        if print == True:
            print(predictions, Y)
        return np.sum(predictions == Y) / Y.size
    
    def gradient_descent(self, X, Y, alpha, iterations):
        loss_set = []
        W1, b1, W2, b2 = self.init_params()
        for _ in range(iterations + 1):
            Z1, A1, Z2, A2 = self.forward_prop(W1, b1, W2, b2, X)
            dW1, db1, dW2, db2 = self.backward_prop(Z1, A1, Z2, A2, W1, W2, X, Y)
            W1, b1, W2, b2 = self.update_params(W1, b1, W2, b2, dW1, db1, dW2, db2, alpha)
            one_hot_Y = self.one_hot(Y, A2)
            # average log-likelihood (should increase during training)
            loss = 1 / Y.size * np.sum(one_hot_Y * np.log(A2 + 1e-15))
            loss_set.append(loss)

        return W1, b1, W2, b2, loss_set
    
    def make_predictions(self, X, W1, b1, W2, b2):
        _, _, _, A2 = self.forward_prop(W1, b1, W2, b2, X)
        predictions = self.get_predictions(A2)
        return predictions
    
    def add_example(self, X_train, Y_train, new_X, new_Y):
        X_combined = np.column_stack((X_train, new_X))
        Y_combined = np.append(Y_train, new_Y)
        return X_combined, Y_combined
    
    #def generate_example(self, X_train, Y_train, num_examples):
        #random_index = np.random.randint(0, X_train.shape[1], size=num_examples)
        #input_size = X_train.shape[0]
        
        #random_vectors = X_train[:, random_index]
        #new_X = random_vectors + np.random.normal(0, 0.1, random_vectors.shape)
        #new_Y = Y_train[random_index]
        #for vec in new_X:

            #W1, b1, W2, b2, _ = self.gradient_descent(X = X_train, Y = Y_train, alpha = 0.001, iterations = 101)
            #Y_vec = self.make_predictions(vec, W1, b1, W2, b2)
            #Y_vec.combi(Y_vec[0])
            #new_Y = Y_vec if 'new_Y' not in locals() else np.append(new_Y, Y_vec)

        #new_Y = 0.5 * (self.make_predictions(new_X, W1, b1, W2, b2) + Y_train[random_index])

        #return new_X, new_Y
        
    def generate_example(self, X_train, Y_train, num_examples, confidence_interval=0.5):
        random_index = np.random.randint(0, X_train.shape[1], size=num_examples)
        random_vectors = X_train[:, random_index]
        new_X = random_vectors + np.random.normal(0, 0.1, random_vectors.shape)

        # create container for labels for each generated example
        new_Y = np.empty(num_examples, dtype=int)

        # evaluate each new example (as a column vector) using a briefly trained model
        for i in range(num_examples):
            vec = new_X[:, i:i+1]                      # ensure column shape (features,1)
            W1, b1, W2, b2, _ = self.gradient_descent(X = X_train, Y = Y_train, alpha = 0.001, iterations = 11)
            Y_vec = self.make_predictions(vec, W1, b1, W2, b2)  # returns shape (1,) for single col
            new_Y[i] = np.round(Y_vec[0] - confidence_interval + 0.5)  

        return new_X, new_Y
    
    def generate_example_int(self, X_train, Y_train, num_examples, confidence_interval=0.5):
        random_index = np.random.randint(0, X_train.shape[1], size=num_examples)
        random_vectors = X_train[:, random_index]
        new_X = random_vectors + np.random.normal(0, 0.1, random_vectors.shape)

        # create container for labels for each generated example
        new_Y = np.empty(num_examples, dtype=int)

        # evaluate each new example (as a column vector) using a briefly trained model
        for i in range(num_examples):
            vec = new_X[:, i:i+1]                      # ensure column shape (features,1)
            W1, b1, W2, b2, _ = self.gradient_descent(X = X_train, Y = Y_train, alpha = 0.001, iterations = 11)
            Y_vec = self.make_predictions(vec, W1, b1, W2, b2)  # returns shape (1,) for single col
            new_Y[i] = int(Y_vec[0])

        return new_X, new_Y
    
    def opt_gradient_descent(self, X, Y, alpha, iterations, confidence_interval=0.7, num_examples=10):
        loss_set = []
        W1, b1, W2, b2 = self.init_params()
        for _ in range(iterations + 1):
            if _ % 100 == 0:
                alpha = alpha * 0.99  # Decrease learning rate over time
            if _ % 500 == 0:
                alpha = alpha * 1.01  # Slightly increase learning rate periodically
            if _ % 10000 == 0:
                X_new, Y_new = self.generate_example(X, Y, num_examples=10, confidence_interval=confidence_interval)
                X, Y = self.add_example(X, Y, X_new, Y_new)
            Z1, A1, Z2, A2 = self.forward_prop(W1, b1, W2, b2, X)
            dW1, db1, dW2, db2 = self.backward_prop(Z1, A1, Z2, A2, W1, W2, X, Y)
            W1, b1, W2, b2 = self.update_params(W1, b1, W2, b2, dW1, db1, dW2, db2, alpha)
            one_hot_Y = self.one_hot(Y, A2)
            # average log-likelihood (should increase during training)
            loss = 1 / Y.size * np.sum(one_hot_Y * np.log(A2 + 1e-15))
            loss_set.append(loss)

        return W1, b1, W2, b2, loss_set
    
    def opt_gradient_descent_int(self, X, Y, alpha, iterations, confidence_interval=0.7, num_examples=10):
        loss_set = []
        W1, b1, W2, b2 = self.init_params()
        for _ in range(iterations + 1):
            if _ % 100000 == 0:
                alpha = alpha * 0.99  # Decrease learning rate over time
            #if _ % 500 == 0:
                #alpha = alpha * 1.01  # Slightly increase learning rate periodically
            if _ % 100000 == 0:
                X_new, Y_new = self.generate_example_int(X, Y, num_examples=10, confidence_interval=confidence_interval)
                X, Y = self.add_example(X, Y, X_new, Y_new)
            Z1, A1, Z2, A2 = self.forward_prop(W1, b1, W2, b2, X)
            dW1, db1, dW2, db2 = self.backward_prop(Z1, A1, Z2, A2, W1, W2, X, Y)
            W1, b1, W2, b2 = self.update_params(W1, b1, W2, b2, dW1, db1, dW2, db2, alpha)
            one_hot_Y = self.one_hot(Y, A2)
            # average log-likelihood (should increase during training)
            loss = 1 / Y.size * np.sum(one_hot_Y * np.log(A2 + 1e-15))
            loss_set.append(loss)

        return W1, b1, W2, b2, loss_set