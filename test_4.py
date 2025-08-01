import numpy as np
from numerical_gradient import numerical_gradient
from gradient_simplenet import simpleNet

net = simpleNet()
x = np.array([0.6, 0.9])
t = np.array([0, 0, 1])  # One-hot encoded target

def f(W):
    return net.loss(x, t)

dW = numerical_gradient(f, net.W)
print(dW)





# def function_2(x):
#     return x[0]**2 + x[1]**2

# init_x = np.array([-3.0, 4.0])
# test = gradient_descent(function_2, init_x=init_x, lr=0.1, step_num=100)
# print(test)
