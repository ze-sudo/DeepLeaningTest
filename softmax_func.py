import numpy as np

def softmax(x):
    x = x - np.max(x, axis=-1, keepdims=True)   # オーバーフロー対策
    return np.exp(x) / np.sum(np.exp(x), axis=-1, keepdims=True)


a  = np.array([0.3, 2.9, 4.0])
y = softmax(a)
print("Softmax:", y)