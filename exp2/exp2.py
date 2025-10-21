import numpy as np
import struct
import matplotlib.pyplot as plt
import time

# 读取MNIST数据集
def load_mnist(images_path, labels_path, num_images=None):
    # 读取图像数据
    with open(images_path, 'rb') as f:
        magic, size, rows, cols = struct.unpack('>IIII', f.read(16))
        if num_images is None:
            num_images = size
        images = np.fromfile(f, dtype=np.uint8).reshape(size, rows*cols)
        images = images[:num_images] / 255.0  # 归一化到0-1
    
    # 读取标签数据
    with open(labels_path, 'rb') as f:
        magic, size = struct.unpack('>II', f.read(8))
        labels = np.fromfile(f, dtype=np.uint8)
        labels = labels[:num_images]
    
    # 将标签转换为one-hot编码
    one_hot_labels = np.zeros((num_images, 10))
    for i in range(num_images):
        one_hot_labels[i][labels[i]] = 1
    
    return images, one_hot_labels

# 定义激活函数
def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def sigmoid_derivative(x):
    return x * (1 - x)

# 定义ReLU激活函数
def relu(x):
    return np.maximum(0, x)

def relu_derivative(x):
    return np.where(x > 0, 1, 0)

# 定义softmax函数
def softmax(x):
    exp_x = np.exp(x - np.max(x, axis=1, keepdims=True))  # 数值稳定性
    return exp_x / np.sum(exp_x, axis=1, keepdims=True)

# BP神经网络类（改进版）
class BPNeuralNetwork:
    def __init__(self, input_size, hidden_size1, hidden_size2, output_size, learning_rate=0.01):
        # 初始化权重和偏置
        self.weights1 = np.random.randn(input_size, hidden_size1) * np.sqrt(1.0 / input_size)  # Xavier初始化
        self.bias1 = np.zeros((1, hidden_size1))
        self.weights2 = np.random.randn(hidden_size1, hidden_size2) * np.sqrt(1.0 / hidden_size1)
        self.bias2 = np.zeros((1, hidden_size2))
        self.weights3 = np.random.randn(hidden_size2, output_size) * np.sqrt(1.0 / hidden_size2)
        self.bias3 = np.zeros((1, output_size))
        self.learning_rate = learning_rate
        self.loss_history = []
        self.val_accuracy_history = []
    
    # 前向传播
    def forward(self, x):
        self.z1 = np.dot(x, self.weights1) + self.bias1
        self.a1 = relu(self.z1)  # 第一隐藏层使用ReLU激活函数
        
        self.z2 = np.dot(self.a1, self.weights2) + self.bias2
        self.a2 = relu(self.z2)  # 第二隐藏层使用ReLU激活函数
        
        self.z3 = np.dot(self.a2, self.weights3) + self.bias3
        self.a3 = softmax(self.z3)  # 输出层使用softmax激活函数
        return self.a3
    
    # 反向传播
    def backward(self, x, y):
        # 计算损失（交叉熵损失）
        m = y.shape[0]
        
        # 输出层梯度
        dz3 = self.a3 - y
        dweights3 = np.dot(self.a2.T, dz3) / m
        dbias3 = np.sum(dz3, axis=0, keepdims=True) / m
        
        # 第二隐藏层梯度
        dz2 = np.dot(dz3, self.weights3.T) * relu_derivative(self.z2)
        dweights2 = np.dot(self.a1.T, dz2) / m
        dbias2 = np.sum(dz2, axis=0, keepdims=True) / m
        
        # 第一隐藏层梯度
        dz1 = np.dot(dz2, self.weights2.T) * relu_derivative(self.z1)
        dweights1 = np.dot(x.T, dz1) / m
        dbias1 = np.sum(dz1, axis=0, keepdims=True) / m
        
        # 更新权重和偏置
        self.weights3 -= self.learning_rate * dweights3
        self.bias3 -= self.learning_rate * dbias3
        self.weights2 -= self.learning_rate * dweights2
        self.bias2 -= self.learning_rate * dbias2
        self.weights1 -= self.learning_rate * dweights1
        self.bias1 -= self.learning_rate * dbias1
        
        # 计算交叉熵损失
        loss = -np.mean(np.sum(y * np.log(self.a3 + 1e-10), axis=1))
        return loss
    
    # 训练函数
    def train(self, x_train, y_train, x_val, y_val, epochs, batch_size):
        num_samples = x_train.shape[0]
        for epoch in range(epochs):
            epoch_loss = 0
            # 随机打乱训练数据
            indices = np.random.permutation(num_samples)
            x_train_shuffled = x_train[indices]
            y_train_shuffled = y_train[indices]
            
            # 分批训练
            for i in range(0, num_samples, batch_size):
                x_batch = x_train_shuffled[i:i+batch_size]
                y_batch = y_train_shuffled[i:i+batch_size]
                
                # 前向传播和反向传播
                self.forward(x_batch)
                batch_loss = self.backward(x_batch, y_batch)
                epoch_loss += batch_loss
            
            # 计算平均损失
            epoch_loss /= (num_samples // batch_size + 1)
            self.loss_history.append(epoch_loss)
            
            # 在验证集上计算准确率
            val_predictions = self.predict(x_val)
            val_labels = np.argmax(y_val, axis=1)
            val_accuracy = np.mean(val_predictions == val_labels)
            self.val_accuracy_history.append(val_accuracy)
            
            print(f"Epoch {epoch+1}/{epochs}, Loss: {epoch_loss:.6f}, Validation Accuracy: {val_accuracy:.4f}")
    
    # 预测函数
    def predict(self, x):
        output = self.forward(x)
        return np.argmax(output, axis=1)
    
    # 测试函数
    def test(self, x_test, y_test):
        predictions = self.predict(x_test)
        true_labels = np.argmax(y_test, axis=1)
        accuracy = np.mean(predictions == true_labels)
        return accuracy, predictions, true_labels
    
    # 绘制损失曲线
    def plot_loss(self):
        plt.figure(figsize=(12, 5))
        
        # 绘制损失曲线
        plt.subplot(1, 2, 1)
        plt.plot(self.loss_history)
        plt.title('Training Loss')
        plt.xlabel('Epochs')
        plt.ylabel('Loss')
        plt.grid(True)
        
        # 绘制验证准确率曲线
        plt.subplot(1, 2, 2)
        plt.plot(self.val_accuracy_history)
        plt.title('Validation Accuracy')
        plt.xlabel('Epochs')
        plt.ylabel('Accuracy')
        plt.grid(True)
        plt.ylim(0, 1)
        
        plt.tight_layout()
        plt.savefig('training_metrics.png')
        plt.close()

# 主函数
def main():
    # 数据路径
    data_dir = './MNIST_data/'
    train_images_path = data_dir + 'train-images.idx3-ubyte'
    train_labels_path = data_dir + 'train-labels.idx1-ubyte'
    test_images_path = data_dir + 't10k-images.idx3-ubyte'
    test_labels_path = data_dir + 't10k-labels.idx1-ubyte'
    
    # 加载数据
    print("Loading MNIST dataset...")
    train_images, train_labels = load_mnist(train_images_path, train_labels_path)
    test_images, test_labels = load_mnist(test_images_path, test_labels_path)
    
    # 划分训练集和验证集（55000训练，5000验证）
    x_train, y_train = train_images[:55000], train_labels[:55000]
    x_val, y_val = train_images[55000:], train_labels[55000:]
    
    print(f"Dataset loaded. Train: {x_train.shape[0]}, Validation: {x_val.shape[0]}, Test: {test_images.shape[0]}")
    
    # 初始化神经网络（两层隐藏层）
    input_size = 28 * 28  # MNIST图像大小为28x28
    hidden_size1 = 256    # 第一隐藏层神经元数量
    hidden_size2 = 128    # 第二隐藏层神经元数量
    output_size = 10      # 输出层神经元数量（数字0-9）
    learning_rate = 0.01  # 降低学习率以稳定训练
    
    model = BPNeuralNetwork(input_size, hidden_size1, hidden_size2, output_size, learning_rate)
    
    # 训练参数
    epochs = 20           # 增加训练轮数
    batch_size = 64       # 减小批次大小
    
    # 开始训练
    print(f"Starting training with {epochs} epochs and batch size {batch_size}...")
    start_time = time.time()
    model.train(x_train, y_train, x_val, y_val, epochs, batch_size)
    end_time = time.time()
    
    print(f"Training completed in {end_time - start_time:.2f} seconds.")
    
    # 测试模型
    test_accuracy, test_predictions, test_true_labels = model.test(test_images, test_labels)
    print(f"Test Accuracy: {test_accuracy:.4f}")
    
    # 绘制损失和准确率曲线
    model.plot_loss()
    print("Training metrics plot saved as 'training_metrics.png'")
    
    # 可视化部分错误预测
    plot_wrong_predictions(test_images, test_predictions, test_true_labels)

# 可视化错误预测
def plot_wrong_predictions(images, predictions, true_labels, num_examples=10):
    wrong_indices = np.where(predictions != true_labels)[0]
    if len(wrong_indices) > 0:
        plt.figure(figsize=(15, 6))
        num_to_plot = min(num_examples, len(wrong_indices))
        for i in range(num_to_plot):
            idx = wrong_indices[i]
            plt.subplot(2, num_to_plot//2 + num_to_plot%2, i+1)
            plt.imshow(images[idx].reshape(28, 28), cmap='gray')
            plt.title(f"True: {true_labels[idx]}, Pred: {predictions[idx]}")
            plt.axis('off')
        plt.tight_layout()
        plt.savefig('wrong_predictions.png')
        plt.close()
        print(f"Wrong predictions visualized and saved as 'wrong_predictions.png'")
    else:
        print("No wrong predictions found!")

if __name__ == "__main__":
    main()