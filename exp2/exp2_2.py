import numpy as np
import struct
import matplotlib.pyplot as plt
import time
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns

class MNISTDataLoader:
    """MNIST数据集加载器"""
    def __init__(self, data_dir='./MNIST_data/'):
        self.data_dir = data_dir
        
    def load_data(self, num_train=None, num_test=None):
        """
        加载MNIST数据集并划分训练集、验证集和测试集
        返回格式: (x_train, y_train), (x_val, y_val), (x_test, y_test)
        """
        # 数据文件路径
        train_images_path = self.data_dir + 'train-images.idx3-ubyte'
        train_labels_path = self.data_dir + 'train-labels.idx1-ubyte'
        test_images_path = self.data_dir + 't10k-images.idx3-ubyte'
        test_labels_path = self.data_dir + 't10k-labels.idx1-ubyte'
        
        # 加载训练数据
        train_images, train_labels = self._read_mnist(train_images_path, train_labels_path, num_train)
        # 加载测试数据
        test_images, test_labels = self._read_mnist(test_images_path, test_labels_path, num_test)
        
        # 划分训练集和验证集（55000训练，5000验证）
        if num_train is None or num_train > 55000:
            x_train, y_train = train_images[:55000], train_labels[:55000]
            x_val, y_val = train_images[55000:], train_labels[55000:]
        else:
            # 如果指定了较小的训练集大小，则不划分验证集
            x_train, y_train = train_images, train_labels
            x_val, y_val = None, None
        
        print(f"Dataset loaded:")
        print(f"  Training set: {x_train.shape[0]} samples")
        if x_val is not None:
            print(f"  Validation set: {x_val.shape[0]} samples")
        print(f"  Test set: {test_images.shape[0]} samples")
        
        return (x_train, y_train), (x_val, y_val), (test_images, test_labels)
    
    def _read_mnist(self, images_path, labels_path, num_images=None):
        """读取MNIST二进制文件格式的数据"""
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

class ActivationFunctions:
    """激活函数集合"""
    
    @staticmethod
    def relu(x):
        """ReLU激活函数"""
        return np.maximum(0, x)
    
    @staticmethod
    def relu_derivative(x):
        """ReLU导数"""
        return np.where(x > 0, 1, 0)
    
    @staticmethod
    def softmax(x):
        """Softmax激活函数（带数值稳定性处理）"""
        exp_x = np.exp(x - np.max(x, axis=1, keepdims=True))
        return exp_x / np.sum(exp_x, axis=1, keepdims=True)

class LossFunctions:
    """损失函数集合"""
    
    @staticmethod
    def cross_entropy(y_pred, y_true):
        """交叉熵损失"""
        epsilon = 1e-10  # 防止log(0)
        return -np.mean(np.sum(y_true * np.log(y_pred + epsilon), axis=1))
    
    @staticmethod
    def cross_entropy_derivative(y_pred, y_true):
        """交叉熵损失导数（与softmax配合使用时的简化形式）"""
        return y_pred - y_true

class BPTrainingConfig:
    """BP神经网络训练配置"""
    def __init__(self, epochs=20, batch_size=64, learning_rate=0.01, 
                 early_stopping=True, patience=5, validation_freq=1):
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.early_stopping = early_stopping
        self.patience = patience
        self.validation_freq = validation_freq

class BPNeuralNetwork:
    """BP神经网络模型"""
    def __init__(self, input_size, hidden_sizes, output_size, learning_rate=0.01):
        """
        初始化BP神经网络
        
        参数:
        - input_size: 输入层大小
        - hidden_sizes: 隐藏层大小列表，例如[256, 128]表示两个隐藏层
        - output_size: 输出层大小
        - learning_rate: 学习率
        """
        self.input_size = input_size
        self.hidden_sizes = hidden_sizes
        self.output_size = output_size
        self.learning_rate = learning_rate
        
        # 初始化权重和偏置
        self.weights = []
        self.biases = []
        
        # 输入层到第一个隐藏层
        prev_size = input_size
        for hidden_size in hidden_sizes:
            # 使用Xavier初始化
            weight = np.random.randn(prev_size, hidden_size) * np.sqrt(1.0 / prev_size)
            bias = np.zeros((1, hidden_size))
            self.weights.append(weight)
            self.biases.append(bias)
            prev_size = hidden_size
        
        # 最后一个隐藏层到输出层
        weight = np.random.randn(prev_size, output_size) * np.sqrt(1.0 / prev_size)
        bias = np.zeros((1, output_size))
        self.weights.append(weight)
        self.biases.append(bias)
        
        # 用于存储训练历史
        self.training_history = {
            'loss': [],
            'val_loss': [],
            'val_accuracy': []
        }
    
    def forward(self, x):
        """
        前向传播
        
        返回:
        - activations: 各层的激活值列表
        - z_values: 各层的加权输入值列表
        """
        activations = [x]  # 输入层作为第一个激活值
        z_values = []
        
        # 计算隐藏层
        for i in range(len(self.hidden_sizes)):
            z = np.dot(activations[-1], self.weights[i]) + self.biases[i]
            a = ActivationFunctions.relu(z)
            z_values.append(z)
            activations.append(a)
        
        # 计算输出层
        z = np.dot(activations[-1], self.weights[-1]) + self.biases[-1]
        a = ActivationFunctions.softmax(z)
        z_values.append(z)
        activations.append(a)
        
        return activations, z_values
    
    def backward(self, x, y, activations, z_values):
        """
        反向传播算法
        
        参数:
        - x: 输入数据
        - y: 真实标签
        - activations: 前向传播的激活值
        - z_values: 前向传播的加权输入值
        
        返回:
        - gradients: 各层权重和偏置的梯度
        - loss: 当前批次的损失值
        """
        m = x.shape[0]  # 批次大小
        gradients = {'weights': [], 'biases': []}
        
        # 计算损失
        loss = LossFunctions.cross_entropy(activations[-1], y)
        
        # 输出层梯度
        delta = LossFunctions.cross_entropy_derivative(activations[-1], y)
        dw = np.dot(activations[-2].T, delta) / m
        db = np.sum(delta, axis=0, keepdims=True) / m
        gradients['weights'].insert(0, dw)
        gradients['biases'].insert(0, db)
        
        # 隐藏层梯度（从后向前）
        for i in range(len(self.hidden_sizes) - 1, -1, -1):
            delta = np.dot(delta, self.weights[i+1].T) * ActivationFunctions.relu_derivative(z_values[i])
            dw = np.dot(activations[i].T, delta) / m
            db = np.sum(delta, axis=0, keepdims=True) / m
            gradients['weights'].insert(0, dw)
            gradients['biases'].insert(0, db)
        
        return gradients, loss
    
    def update_parameters(self, gradients):
        """更新模型参数"""
        for i in range(len(self.weights)):
            self.weights[i] -= self.learning_rate * gradients['weights'][i]
            self.biases[i] -= self.learning_rate * gradients['biases'][i]
    
    def train(self, x_train, y_train, x_val=None, y_val=None, config=None):
        """
        训练模型
        
        参数:
        - x_train, y_train: 训练数据和标签
        - x_val, y_val: 验证数据和标签
        - config: 训练配置对象
        """
        if config is None:
            config = BPTrainingConfig()
        
        best_val_accuracy = 0
        patience_counter = 0
        total_start_time = time.time()
        
        print(f"Starting model training...")
        print(f"  Training parameters: epochs={config.epochs}, batch_size={config.batch_size}, learning_rate={config.learning_rate}")
        
        for epoch in range(config.epochs):
            epoch_start_time = time.time()
            epoch_loss = 0
            
            # 随机打乱训练数据
            indices = np.random.permutation(x_train.shape[0])
            x_train_shuffled = x_train[indices]
            y_train_shuffled = y_train[indices]
            
            # 批量训练
            num_batches = (x_train.shape[0] + config.batch_size - 1) // config.batch_size
            for batch_idx in range(num_batches):
                # 获取当前批次
                start_idx = batch_idx * config.batch_size
                end_idx = min(start_idx + config.batch_size, x_train.shape[0])
                x_batch = x_train_shuffled[start_idx:end_idx]
                y_batch = y_train_shuffled[start_idx:end_idx]
                
                # 前向传播
                activations, z_values = self.forward(x_batch)
                
                # 反向传播
                gradients, batch_loss = self.backward(x_batch, y_batch, activations, z_values)
                
                # 更新参数
                self.update_parameters(gradients)
                
                # 累积损失
                epoch_loss += batch_loss * x_batch.shape[0]
            
            # 计算平均损失
            epoch_loss /= x_train.shape[0]
            self.training_history['loss'].append(epoch_loss)
            
            # 验证
            val_accuracy = 0
            val_loss = 0
            if x_val is not None and y_val is not None and (epoch + 1) % config.validation_freq == 0:
                val_predictions, val_activations = self.predict(x_val, return_activations=True)
                val_loss = LossFunctions.cross_entropy(val_activations, y_val)
                val_labels = np.argmax(y_val, axis=1)
                val_accuracy = np.mean(val_predictions == val_labels)
                
                self.training_history['val_loss'].append(val_loss)
                self.training_history['val_accuracy'].append(val_accuracy)
                
                # 早停检查
                if config.early_stopping:
                    if val_accuracy > best_val_accuracy:
                        best_val_accuracy = val_accuracy
                        patience_counter = 0
                    else:
                        patience_counter += 1
                        if patience_counter >= config.patience:
                            print(f"Early stopping triggered! Epoch {epoch+1}/{config.epochs}")
                            break
            
            epoch_time = time.time() - epoch_start_time
            
            # 打印轮次信息
            if x_val is not None and (epoch + 1) % config.validation_freq == 0:
                print(f"Epoch {epoch+1}/{config.epochs}, Loss: {epoch_loss:.6f}, "
                      f"Val Loss: {val_loss:.6f}, "
                      f"Val Accuracy: {val_accuracy:.4f}, "
                      f"Time: {epoch_time:.2f}s")
            else:
                print(f"Epoch {epoch+1}/{config.epochs}, Loss: {epoch_loss:.6f}, "
                      f"Time: {epoch_time:.2f}s")
        
        total_time = time.time() - total_start_time
        print(f"Training completed! Total time: {total_time:.2f}s")
        
        return self.training_history
    
    def predict(self, x, return_activations=False):
        """
        预测函数
        
        参数:
        - x: 输入数据
        - return_activations: 是否返回激活值
        
        返回:
        - 预测的类别
        - 如果return_activations=True，还返回输出层激活值
        """
        activations, _ = self.forward(x)
        predictions = np.argmax(activations[-1], axis=1)
        
        if return_activations:
            return predictions, activations[-1]
        return predictions
    
    def evaluate(self, x_test, y_test, plot_confusion_matrix=True):
        """
        评估模型性能
        
        参数:
        - x_test, y_test: 测试数据和标签
        - plot_confusion_matrix: 是否绘制混淆矩阵
        
        返回:
        - 评估指标字典
        """
        print("Evaluating model performance...")
        
        # 预测
        predictions, activations = self.predict(x_test, return_activations=True)
        true_labels = np.argmax(y_test, axis=1)
        
        # 计算基本指标
        accuracy = np.mean(predictions == true_labels)
        loss = LossFunctions.cross_entropy(activations, y_test)
        
        # 计算每个类别的准确率
        class_accuracy = []
        for i in range(10):
            class_indices = np.where(true_labels == i)[0]
            if len(class_indices) > 0:
                class_acc = np.mean(predictions[class_indices] == i)
                class_accuracy.append(class_acc)
            else:
                class_accuracy.append(0)
        
        # 生成分类报告
        class_report = classification_report(true_labels, predictions, target_names=[str(i) for i in range(10)])
        
        # 绘制混淆矩阵
        if plot_confusion_matrix:
            cm = confusion_matrix(true_labels, predictions)
            plt.figure(figsize=(10, 8))
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                        xticklabels=[str(i) for i in range(10)], 
                        yticklabels=[str(i) for i in range(10)])
            plt.title('Confusion Matrix')
            plt.xlabel('Predicted Label')
            plt.ylabel('True Label')
            plt.savefig('confusion_matrix.png')
            plt.close()
            print("Confusion matrix saved as 'confusion_matrix.png'")
        
        # Output evaluation results
        print(f"Test Accuracy: {accuracy:.4f}")
        print(f"Test Loss: {loss:.6f}")
        print("\nClass-wise Accuracy:")
        for i, acc in enumerate(class_accuracy):
            print(f"  Digit {i}: {acc:.4f}")
        print("\nClassification Report:")
        print(class_report)
        
        # 返回评估指标
        metrics = {
            'accuracy': accuracy,
            'loss': loss,
            'class_accuracy': class_accuracy,
            'classification_report': class_report
        }
        
        return metrics
    
    def plot_training_history(self):
        """绘制训练历史"""
        plt.figure(figsize=(15, 5))
        
        # 绘制损失曲线
        plt.subplot(1, 2, 1)
        plt.plot(self.training_history['loss'], label='Training Loss')
        if self.training_history['val_loss']:
            # 调整验证损失的索引以匹配训练轮次
            val_indices = np.arange(0, len(self.training_history['loss']), 1)[:len(self.training_history['val_loss'])]
            plt.plot(val_indices, self.training_history['val_loss'], label='Validation Loss')
        plt.title('Training and Validation Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()
        plt.grid(True)
        
        # 绘制准确率曲线
        plt.subplot(1, 2, 2)
        if self.training_history['val_accuracy']:
            val_indices = np.arange(0, len(self.training_history['loss']), 1)[:len(self.training_history['val_accuracy'])]
            plt.plot(val_indices, self.training_history['val_accuracy'], label='Validation Accuracy')
        plt.title('Validation Accuracy')
        plt.xlabel('Epoch')
        plt.ylabel('Accuracy')
        plt.ylim(0, 1)
        plt.legend()
        plt.grid(True)
        
        plt.tight_layout()
        plt.savefig('training_history.png')
        plt.close()
        print("Training history plot saved as 'training_history.png'")
    
    def analyze_wrong_predictions(self, x_test, y_test, num_examples=16):
        """
        分析错误预测并可视化
        
        参数:
        - x_test, y_test: 测试数据和标签
        - num_examples: 要展示的错误示例数量
        """
        predictions = self.predict(x_test)
        true_labels = np.argmax(y_test, axis=1)
        
        # 找出错误预测的索引
        wrong_indices = np.where(predictions != true_labels)[0]
        
        if len(wrong_indices) == 0:
            print("No wrong predictions found!")
            return
        
        print(f"Found {len(wrong_indices)} wrong predictions, displaying first {min(num_examples, len(wrong_indices))}:")
        
        # 可视化错误预测
        num_to_plot = min(num_examples, len(wrong_indices))
        rows = int(np.ceil(np.sqrt(num_to_plot)))
        cols = int(np.ceil(num_to_plot / rows))
        
        plt.figure(figsize=(cols * 3, rows * 3))
        for i in range(num_to_plot):
            idx = wrong_indices[i]
            plt.subplot(rows, cols, i + 1)
            plt.imshow(x_test[idx].reshape(28, 28), cmap='gray')
            plt.title(f"True: {true_labels[idx]}\nPred: {predictions[idx]}")
            plt.axis('off')
        
        plt.tight_layout()
        plt.savefig('wrong_predictions_analysis.png')
        plt.close()
        print("Wrong predictions analysis plot saved as 'wrong_predictions_analysis.png'")

class MLPExperiment:
    """多层感知机实验类"""
    def __init__(self, data_dir='./MNIST_data/'):
        self.data_dir = data_dir
        self.loader = MNISTDataLoader(data_dir)
        self.model = None
        self.metrics = None
    
    def run(self, hidden_sizes=[256, 128], learning_rate=0.01, 
            epochs=20, batch_size=64, early_stopping=True):
        """
        运行完整的实验流程
        
        参数:
        - hidden_sizes: 隐藏层大小列表
        - learning_rate: 学习率
        - epochs: 训练轮数
        - batch_size: 批次大小
        - early_stopping: 是否使用早停
        """
        # 加载数据
        (x_train, y_train), (x_val, y_val), (x_test, y_test) = self.loader.load_data()
        
        # 创建模型
        input_size = x_train.shape[1]
        output_size = 10
        self.model = BPNeuralNetwork(input_size, hidden_sizes, output_size, learning_rate)
        
        # 配置训练参数
        config = BPTrainingConfig(epochs=epochs, batch_size=batch_size, 
                                 learning_rate=learning_rate, early_stopping=early_stopping)
        
        # 训练模型
        self.model.train(x_train, y_train, x_val, y_val, config)
        
        # 绘制训练历史
        self.model.plot_training_history()
        
        # 评估模型
        self.metrics = self.model.evaluate(x_test, y_test)
        
        # 分析错误预测
        self.model.analyze_wrong_predictions(x_test, y_test)
        
        # 生成模型分析报告
        self.generate_analysis_report()
        
        return self.metrics
    
    def generate_analysis_report(self):
        """生成模型分析报告"""
        if self.metrics is None or self.model is None:
            print("Cannot generate analysis report: Model not trained or evaluated")
            return
        
        print("\n===== Model Analysis Report =====")
        print(f"Model Architecture: {self.model.input_size} -> {self.model.hidden_sizes} -> {self.model.output_size}")
        print(f"Test Accuracy: {self.metrics['accuracy']:.4f}")
        
        # 分析性能最好和最差的类别
        best_class = np.argmax(self.metrics['class_accuracy'])
        worst_class = np.argmin(self.metrics['class_accuracy'])
        print(f"Best Performing Class: Digit {best_class} ({self.metrics['class_accuracy'][best_class]:.4f})")
        print(f"Worst Performing Class: Digit {worst_class} ({self.metrics['class_accuracy'][worst_class]:.4f})")
        
        # Provide improvement suggestions
        print("\nImprovement Suggestions:")
        if self.metrics['accuracy'] < 0.95:
            print("1. 增加模型复杂度（更多隐藏层或神经元）")
            print("2. 增加训练轮数")
            print("3. 尝试不同的学习率调度策略")
        
        # 检查是否存在过拟合
        if len(self.model.training_history['val_loss']) > 0:
            train_loss = self.model.training_history['loss'][-1]
            val_loss = self.model.training_history['val_loss'][-1]
            if val_loss > train_loss * 1.5:
                print("4. 模型可能存在过拟合，建议添加正则化（如L2正则化）")
                print("5. 考虑使用Dropout技术")
        
        print("6. 尝试数据增强技术提升模型泛化能力")
        print("7. 使用不同的优化器（如Adam）可能会加速收敛")
        print("========================\n")

if __name__ == "__main__":
    # 创建并运行实验
    experiment = MLPExperiment()
    experiment.run(
        hidden_sizes=[256, 128],  # 两层隐藏层
        learning_rate=0.01,       # 学习率
        epochs=20,                # 训练轮数
        batch_size=64,            # 批次大小
        early_stopping=True       # 启用早停
    )