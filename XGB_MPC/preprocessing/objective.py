import numpy as np


def gradient_hessian(y_train, y_predict, loss_type="CrossEntropy"):

    if loss_type == "MSE":
        print("计算 MSE 的梯度和 Hessian")
        gradient = y_predict - y_train
        hessian = np.ones_like(y_train)
    elif loss_type == "CrossEntropy":
        p = 1.0 / (1.0 + np.exp(-y_predict))
        gradient = p - y_train
        hessian = p * (1.0 - p)
    else:
        raise ValueError(f"不支持的损失函数类型 '{loss_type}'")
    return gradient, hessian


def update_predict(y_predict, delta, weight):

    return y_predict + weight * delta


def binary_cross_entropy(y_true, y_predict):

    p = 1.0 / (1.0 + np.exp(-y_predict))
    p = np.clip(p, 1e-15, 1.0 - 1e-15)
    return -np.mean(y_true * np.log(p) + (1.0 - y_true) * np.log(1.0 - p))


def split_gain(G_node, H_node, G_all, H_all, lambda_value):

    G_R = G_all - G_node
    H_R = H_all - H_node
    return 0.5 * (
        (G_node**2 / (H_node + lambda_value))
        + (G_R**2 / (H_R + lambda_value))
        - (G_all**2 / (H_all + lambda_value))
    )
