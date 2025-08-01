import sys, os
sys.path.append('/Users/kubotazen/Downloads/code/python/deep_learning/dataset')
from dataset.mnist import load_mnist

(x_train, t_train), (x_test, t_test) = load_mnist(normalize=True, flatten=True)

print("x_train shape:", x_train.shape)
print("t_train shape:", t_train.shape)
print("x_test shape:", x_test.shape)
print("t_test shape:", t_test.shape)