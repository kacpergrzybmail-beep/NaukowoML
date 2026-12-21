import random
import numpy as np
import math

# sigmoid = lambda x: 1 / (1 + math.exp(-x))
class Perceptron:
    def __init__(self, num_weights: int):
        self.weights = np.zeros(num_weights)
        self.bias = float(0)
        self.func = lambda x: x
        self.lr = 1

    def forward_pass(self, x: np.array):
        return self.func(x.dot(self.weights) + self.bias)

    def backward(self):
        return None

    def loss(self, X, Y):
        Y_pred = []

        for x in X:
            Y_pred.append(self.forward_pass(x))

        loss_vec = np.array(Y_pred)-Y

        return 0.5*np.sum(loss_vec * loss_vec)

    def random_walk(self, X, Y):
        loss_orginal = self.loss(X, Y)
        print(self.weights)
        print(self.bias)

        bias_orginal = self.bias
        self.bias = bias_orginal - self.lr
        loss_compare = self.loss(X, Y)

        if loss_compare >= loss_orginal:
            self.bias = bias_orginal + self.lr

            loss_compare = self.loss(X, Y)
            if loss_compare >= loss_orginal:
                self.bias = bias_orginal

        for w_index in range(len(self.weights)):
            w_orginal = self.weights[w_index]

            self.weights[w_index] = self.lr + w_orginal
            loss_compare = self.loss(X, Y)

            if loss_compare >= loss_orginal:
                self.weights[w_index] = w_orginal - self.lr

                loss_compare = self.loss(X, Y)
                if loss_compare >= loss_orginal:
                    self.weights[w_index] = w_orginal


if __name__ == '__main__':
    my_x_1_1 = [random.randint(0, 12) for i in range(100)]
    my_func_1 = [my_x_1_1[i]**2+2 for i in range(100)]
    my_x_1_1 = np.array(my_x_1_1).reshape(100, 1)
    my_func_1 = np.array(my_func_1).reshape(100, 1)

    my_x_2 = []
    len_temp = 100
    for i in range(len_temp):
        sample = [random.randint(0, 10), random.randint(0, 20),
                  random.randint(0, 90), random.randint(0, 30),
                  random.randint(-200, -100)]
        my_x_2.append(sample)

    temp_f = lambda x: x
    my_func_2 = [temp_f(2*my_x_2[i][4] - 3*my_x_2[i][3] + 12*my_x_2[i][2] + -2*my_x_2[i][1] + my_x_2[i][0])
                 for i in range(len_temp)]
    my_x_1_2 = np.array(my_x_2).reshape(len_temp, 5)
    my_func_2 = np.array(my_func_2).reshape(len_temp, 1)

    my_perc_1 = Perceptron(5)

    X = my_x_1_2
    Y = my_func_2
    for epoch in range(10000):
        my_perc_1.random_walk(X, Y)
        print(f'epoch {epoch}: {my_perc_1.loss(X, Y)}')
    pass
