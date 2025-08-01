import sys, os
import numpy as np
import pickle
from sigmoid_func import sigmoid
from softmax_func import softmax
# ディレクトリパスを指定（ファイルパスではない）
sys.path.append('/Users/kubotazen/Downloads/code/python/deep_learning')
from dataset.mnist import load_mnist

def get_data():
    (x_train, t_train), (x_test, t_test) = load_mnist(normalize=True, flatten=True, one_hot_label=False)
    return x_test, t_test


def init_network():
    # sample_weight.pklの正しいパスを指定
    with open("/Users/kubotazen/Downloads/code/python/deep_learning/sample_weight.pkl", 'rb') as f:
        network = pickle.load(f)
    return network


def predict(network, x):
    w1, w2, w3 = network['W1'], network['W2'], network['W3']
    b1, b2, b3 = network['b1'], network['b2'], network['b3']

    a1 = np.dot(x, w1) + b1
    z1 = sigmoid(a1)
    a2 = np.dot(z1, w2) + b2
    z2 = sigmoid(a2)
    a3 = np.dot(z2, w3) + b3
    y = softmax(a3)

    return y

x, t = get_data()
network = init_network()

batch_size = 100
accuracy_cnt = 0

for i in range(0, len(x), batch_size):
    x_batch = x[i:i + batch_size]
    y_batch = predict(network, x_batch)

    p = np.argmax(y_batch, axis=1)  # 最大値のインデックスを取得
    accuracy_cnt += np.sum(p == t[i:i + batch_size])  # 正解数をカウント

print("Accuracy:", accuracy_cnt / len(x))