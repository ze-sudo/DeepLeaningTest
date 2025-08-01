import sys, os
sys.path.append(os.pardir)
import numpy as np
from softmax_func import softmax
from neural_learn import cross_entropy_error
from numerical_gradient import numerical_gradient

class simpleNet:
    def __init__(self):
        # Initialize weights and biases
        self.W = np.random.randn(2, 3)


    def predict(self, x):
        return np.dot(x, self.W)
    
    def loss(self, x, t):
        z = self.predict(x)
        y = softmax(z)
        loss = cross_entropy_error(y, t)
        return loss
