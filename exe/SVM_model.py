import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import itertools
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC, SVR
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             mean_squared_error, r2_score, mean_absolute_error,
                             roc_curve, auc,)
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import GridSearchCV
from sklearn.inspection import permutation_importance
from PyQt5.QtWidgets import QMessageBox, QApplication

plt.rcParams['font.sans-serif'] = 'Microsoft YaHei'

svm_dict = {'高斯核函数（Gaussian Kernel）- \"RBF\" ': 'rbf',
            '多项式核函数（Polynomial Kernel）- \"Poly\"': 'poly',
            'Sigmoid核函数（Sigmoid Kernel）- \"Sigmoid\"': 'Sigmoid',
            '线性核函数（Linear Kernel）- \"Linear\"': 'Linear'}

# 定义绘制混淆矩阵的函数
def plot_confusion_matrix_custom(cm, classes, normalize=False, title='支持向量机分类模型混淆矩阵', cmap=plt.cm.Blues):
    if normalize:
        cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

    plt.imshow(cm, interpolation='nearest', cmap=cmap)
    plt.title(title, fontsize=18)
    plt.colorbar()
    tick_marks = np.arange(len(classes))
    plt.xticks(tick_marks, classes, rotation=45)
    plt.yticks(tick_marks, classes)

    fmt = '.2f' if normalize else 'd'
    thresh = cm.max() / 2.
    for i, j in itertools.product(range(cm.shape[0]), range(cm.shape[1])):
        plt.text(j, i, format(cm[i, j], fmt),
                 horizontalalignment="center",
                 color="white" if cm[i, j] > thresh else "black")

    plt.tight_layout()
    plt.ylabel('实际标签', fontsize=18)
    plt.xlabel('预测标签', fontsize=18)
    plt.show()

# 新增零一变量列
def add_binary_column(df, column_name):

    # 根据指定列的值创建一个新的二进制序列
    binary_series = (df[column_name] != 0).astype(int)

    # 获取指定列在DataFrame中的位置
    column_index = df.columns.get_loc(column_name)

    # 在指定列的右侧插入新的二进制列
    df.insert(column_index + 1, f"{column_name}_binary", binary_series)

    return df

# 训练SVM分类模型
def train_svm_classification(X, y, Penalty_Parameter, Kernel_Type, gamma):
    # 将数据分为训练集和测试集
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # 创建SVM分类模型
    svm_class_model = SVC(kernel=svm_dict[Kernel_Type], C=Penalty_Parameter, gamma=gamma, probability=True)

    # 训练模型
    svm_class_model.fit(X_train, y_train)

    # 进行预测
    y_pred = svm_class_model.predict(X_test)
    y_pred_proba = svm_class_model.predict_proba(X_test)[:, 1]

    # 输出ROC曲线
    fpr, tpr, thresholds = roc_curve(y_test, y_pred_proba)
    roc_auc = auc(fpr, tpr)
    plt.figure()
    plt.plot(fpr, tpr, color='darkred', lw=2, label='ROC curve (AUC = %0.2f)' % roc_auc)
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('假阳性率', fontsize=18)
    plt.ylabel('真阳性率', fontsize=18)
    plt.title('支持向量机分类模型ROC曲线',  fontsize=18)
    plt.legend(loc="lower right")
    plt.show()

    # 输出混淆矩阵
    cm = confusion_matrix(y_test, y_pred)
    classes = np.unique(y)
    plot_confusion_matrix_custom(cm, classes)
    plt.show()

    # # 输出三个指标：准确率、精确度、召回率
    # print("分类模型的准确率 Accuracy:", accuracy_score(y_test, y_pred))
    # print("分类模型的精确度 Precision:", precision_score(y_test, y_pred, average='weighted'))
    # print("分类模型的召回率 Recall:", recall_score(y_test, y_pred, average='weighted', zero_division=1))

    # app = QApplication([])  # 创建一个应用程序对象

    # 计算准确率、精确度和召回率
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average='weighted')
    recall = recall_score(y_test, y_pred, average='weighted', zero_division=1)

    # # 创建一个消息框对象
    # message_box = QMessageBox()
    # message_box.setWindowTitle("分类模型评估结果")
    # message_box.setText(f"准确率 Accuracy: {accuracy}\n"
    #                     f"精确度 Precision: {precision}\n"
    #                     f"召回率 Recall: {recall}")
    # message_box.setIcon(QMessageBox.Information)
    #
    # # 显示消息框，并等待用户响应
    # message_box.exec_()

    # # 计算SVC特征重要性
    # result_c = permutation_importance(svm_class_model, X, y, scoring='accuracy', n_repeats=2, random_state=42)
    # feature_importance_c = result_c.importances_mean
    #
    # # 对重要性指标进行排序，并获取对应的特征变量索引
    # indices = np.argsort(feature_importance_c)[::-1]
    #
    # plt.figure()
    # plt.title("各变量对农田灌溉用水量的预测重要性")
    # plt.bar(range(len(indices)), feature_importance_c[indices], align="center")
    # plt.xticks(range(len(indices)), X.columns[indices], rotation=90)
    # plt.xlim([-1, X.shape[1]])
    # plt.xlabel("特征变量")
    # plt.ylabel("重要性")
    # plt.show()

    return accuracy, precision, recall

def train_svm_regression(X, y, Penalty_Parameter, Kernel_Type, gamma):
    # 将数据分为训练集和测试集
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # 创建SVM回归模型实例
    svm_reg_model = SVR(kernel=svm_dict[Kernel_Type], C=Penalty_Parameter, gamma=gamma)
    svm_reg_model.fit(X_train, y_train)

    # 进行预测
    y_pred = svm_reg_model.predict(X_test)

    # 绘制实际值与预测值散点图和1:1直线
    plt.figure()
    plt.scatter(y_test, y_pred, label='预测值')
    plt.plot([min(y_test), max(y_test)], [min(y_test), max(y_test)], color='r', linestyle='--', label='1:1 Line')
    plt.xlabel('灌溉用水量实际值',  fontsize=18)
    plt.ylabel('灌溉用水量预测值',  fontsize=18)
    plt.title('支持向量机回归预测实际值和预测值散点图' ,  fontsize=18)
    plt.legend()
    plt.show()

    # 计算回归模型的性能指标
    mse = mean_squared_error(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    # print('回归模型的决定系数R^2 =', r2)
    # print("回归模型的均方误差MSE =", mse)
    # print("回归模型的平均绝对误差MAE =", mae)
    #
    # app = QApplication([])  # 创建一个应用程序对象

    # # 创建一个消息框对象
    # message_box = QMessageBox()
    # message_box.setWindowTitle("回归模型评估结果")
    # message_box.setText(f"决定系数 R^2: {r2}\n"
    #                     f"均方误差 MSE: {mse}\n"
    #                     f"平均绝对误差 MAE: {mae}")
    # message_box.setIcon(QMessageBox.Information)

    # # 显示消息框，并等待用户响应
    # message_box.exec_()

    # # 计算SVG特征重要性
    # result_g = permutation_importance(svm_reg_model, X, y, scoring='r2', n_repeats=2, random_state=42)
    # feature_importance_r = result_g.importances_mean
    #
    # # 对重要性指标进行排序，并获取对应的特征变量索引
    # indices = np.argsort(feature_importance_r)[::-1]
    #
    # plt.figure()
    # plt.title("各变量对农田灌溉用水量的预测重要性")
    # plt.bar(range(len(indices)), feature_importance_r[indices], align="center")
    # plt.xticks(range(len(indices)), X.columns[indices], rotation=90)
    # plt.xlim([-1, X.shape[1]])
    # plt.xlabel("特征变量")
    # plt.ylabel("重要性")
    # plt.show()

    return mae, mse, r2

# 架构数据预处理的程序
def edit_dataframe(df, remove_cols, delta_cols, binary_col):
    # 从DataFrame中移除指定的列
    for col in remove_cols:
        if col in df.columns:
            df = df.drop(col, axis=1)

  # 为DataFrame添加逐行增量列
    for col in delta_cols:
        if col in df.columns:
            df['delta_' + col] = df[col].diff()

  # 为DataFrame添加零一变量列
    if binary_col in df.columns:
        df[binary_col + '_binary'] = df[binary_col].apply(lambda x: 0 if x == 0 else 1)

    return df

# 架构svm模型的主程序
def Predict(merged_data, y_column_name, Penalty_Parameter_C, Penalty_Parameter_R, Kernel_Type_C, Kernel_Type_R, gamma_C, gamma_R):
    X = merged_data.drop(columns=[f"{y_column_name}",f"{y_column_name}_binary"])

    # 填充缺失值
    X = X.apply(lambda x: x.fillna(0), axis=0)

    y_classification = merged_data[f"{y_column_name}_binary"].astype(int)
    y_regression = merged_data[f"{y_column_name}"]

    # 训练SVM分类模型
    # print("训练SVM分类模型...")
    accuracy_c, precision_c, recall_c = train_svm_classification(X, y_classification, Penalty_Parameter_C, Kernel_Type_C, gamma_C)

    # 训练SVM回归模型，只针对分类结果不为0的行
    # print("\n训练SVM回归模型...")
    X_regression = X[y_classification != 0]
    y_regression = y_regression[y_classification != 0]
    mae_r, mse_r, r2_r = train_svm_regression(X_regression, y_regression, Penalty_Parameter_R, Kernel_Type_R, gamma_R)

    return accuracy_c, precision_c, recall_c, mae_r, mse_r, r2_r


