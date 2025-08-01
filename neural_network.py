import numpy as np

# シグモイド活性化関数
# 入力値を0から1の範囲に変換する関数
def sigmoid(x):
    return 1 / (1 + np.exp(-x))

# 恒等関数（出力層で使用）
# 入力値をそのまま出力する関数（回帰問題の出力層でよく使用）
def identity_function(x):
    return x

# ニューラルネットワークの重みとバイアスを初期化
# 3層のニューラルネットワーク（入力層2ノード、隠れ層1は3ノード、隠れ層2は2ノード、出力層2ノード）
def init_network():
    network = {}
    # 第1層の重み（2×3行列）とバイアス（3要素のベクトル）
    network['W1'] = np.array([[0.1, 0.3, 0.5],[0.2, 0.4, 0.6]])
    network['b1'] = np.array([0.1, 0.2, 0.3])
    # 第2層の重み（3×2行列）とバイアス（2要素のベクトル）
    network['W2'] = np.array([[0.1, 0.4],[0.2, 0.5],[0.3, 0.6]])
    network['b2'] = np.array([0.1, 0.2])
    # 第3層（出力層）の重み（2×2行列）とバイアス（2要素のベクトル）
    network['W3'] = np.array([[0.1, 0.3],[0.2, 0.4]])
    network['b3'] = np.array([0.1, 0.2])

    return network

# 順伝播（フォワードプロパゲーション）の実装
# 入力から出力までの信号の流れを計算
def forward(network, x):
    # ネットワークの重みとバイアスを取得
    W1, W2, W3 = network['W1'], network['W2'], network['W3']
    b1, b2, b3 = network['b1'], network['b2'], network['b3']
    
    # 第1層の計算：重み付き和 + バイアス
    a1 = np.dot(x, W1) + b1
    # 第1層の活性化関数（シグモイド）適用
    z1 = sigmoid(a1)
    # 第2層の計算：重み付き和 + バイアス
    a2 = np.dot(z1, W2) + b2
    # 第2層の活性化関数（シグモイド）適用
    z2 = sigmoid(a2)
    # 第3層（出力層）の計算：重み付き和 + バイアス
    a3 = np.dot(z2, W3) + b3
    # 出力層の活性化関数（恒等関数）適用
    y = identity_function(a3)

    return y

# ニューラルネットワークの実行例
network = init_network()  # ネットワークを初期化
x = np.array([1.0, 0.5])  # 入力データ（2次元ベクトル）
y = forward(network, x)   # 順伝播で出力を計算
print("Output of the neural network:", y)  # 結果