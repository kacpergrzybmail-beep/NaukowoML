import numpy as np
import random
import inspect

class Perceptron:
    def __init__(self, num_weights: int):
        self.weights = np.zeros(num_weights)
        self.bias = float(0)
        self.lr = 0.001

    def forward_pass(self, x: np.array):
        return x.dot(self.weights) + self.bias

    def formula(self):
        terms = [
            f"{weight:.4f} * x{i}"
            for i, weight in enumerate(self.weights, start=1)
        ]
        terms.append(f"{self.bias:.4f}")
        return "y = " + " + ".join(terms).replace("+ -", "- ")

    def backward(self, x: np.array, y: np.array, repeat=10):
        for i in range(len(self.weights)):
            for j in range(repeat):
                temp_lr = self.lr * 1/(2**j)

                w_0 = self.weights[i]
                w_1 = w_0 + temp_lr
                w_m1 = w_0 - temp_lr

                loss_0 = self.loss(x, y)

                self.weights[i] = w_1
                loss_1 = self.loss(x, y)

                self.weights[i] = w_m1
                loss_m1 = self.loss(x, y)

                # print(loss_0, loss_1, loss_m1)

                self.weights[i] = w_0

                if loss_0 > loss_1:
                    self.weights[i] = w_1
                if  loss_1 > loss_m1:
                    self.weights[i] = w_m1

        return None

    def loss(self, X, Y):
        Y_pred = []

        for x in X:
            Y_pred.append(self.forward_pass(x))

        loss_vec = np.array(Y_pred)-Y

        return float(0.5*np.sum(loss_vec * loss_vec))

# test
import sets
func_1 = lambda x, w: 10*x+2*w+20
func_1p5 = lambda x1, x2, x3, x4:(
        2*x1 + 5*x2 + 20*x3 - 48*x4 + 281)
func_2 = lambda x1, x2, x3, x4, x5, x6, x7, x8, x9, x10:(
        2*x1 + 3*x2 + 90*x3 + 8*x4 + 10*x5 + x6 + 12*x7 + (-20)*x8 + (-3)*x9 + (-4)*x10 - 200)

pass_func = func_1p5

num_params = len(inspect.signature(pass_func).parameters)
size = 100
num_batch = 10
epochs = 10000

X_1, y_1 = sets.create_set(pass_func, set_size=size)
perceptron = Perceptron(num_weights=num_params)

my_X, my_Y = X_1, y_1
for i in range(size):
    print(f"X={my_X[i]} y={my_Y[i]}")

X_batches = np.array_split(X_1, num_batch)
y_batches = np.array_split(y_1, num_batch)
batches = list(zip(X_batches, y_batches))

for e in range(epochs):
    for b in range(num_batch):
        X_batch, y_batch = batches[b]
        perceptron.backward(X_batch, y_batch)

    epoch_loss = perceptron.loss(np.array(X_1), np.array(y_1))
    print(f"Epoka {e + 1} | loss = {epoch_loss} | {perceptron.formula()}")
