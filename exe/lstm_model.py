import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import itertools
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             mean_squared_error, r2_score, mean_absolute_error,
                             roc_curve, auc,)
from sklearn.metrics import confusion_matrix
from keras.models import Sequential
from keras.layers import Dense, LSTM
from sklearn.model_selection import train_test_split
import tensorflow as tf
plt.rcParams['font.sans-serif']=['KaiTi']








# 定义绘制混淆矩阵的函数
def plot_confusion_matrix_custom(cm, classes, normalize=False, title='lstm分类模型混淆矩阵', cmap=plt.cm.Blues):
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

#训练lstm模型
name_c=[]
name_h=[]
def train_lstm_classification(X, y, epochs,hidden_units, batch_size):
    name_c=X.columns.tolist()
    # 将数据分为训练集和测试集
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # 将输入数据转换为NumPy数组，并reshape成3D张量，用于LSTM输入
    X_train = np.array(X_train)
    X_train = X_train.reshape((X_train.shape[0], 1, X_train.shape[1]))
    X_test = np.array(X_test)
    X_test = X_test.reshape((X_test.shape[0], 1, X_test.shape[1]))

    # 创建LSTM分类模型
    model = Sequential()
    model.add(LSTM(hidden_units, activation='relu', input_shape=(1, X.shape[1])))
    model.add(Dense(1, activation='sigmoid'))
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    # 训练模型
    model.fit(X_train, y_train, epochs=epochs, batch_size=batch_size, validation_data=(X_test, y_test), verbose=1, shuffle=False)


    # 进行预测
    y_pred = model.predict(X_test)
    y_pred = np.round(y_pred)


    # 输出ROC曲线
    fpr, tpr, thresholds = roc_curve(y_test, y_pred)
    roc_auc = auc(fpr, tpr)
    plt.figure()
    plt.plot(fpr, tpr, color='darkgreen', lw=2, label='ROC curve (AUC = %0.2f)' % roc_auc)
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('假阳性率',  fontsize=18)
    plt.ylabel('真阳性率',  fontsize=18)
    plt.title('LSTM分类模型ROC曲线',  fontsize=18)
    plt.legend(loc="lower right")
    plt.show()


    # 输出混淆矩阵
    plt.figure(figsize=(6.4, 4.8))
    cm = confusion_matrix(y_test, y_pred)
    classes = np.unique(y)
    plot_confusion_matrix_custom(cm, classes)
    plt.show()

    # 输出三个指标：准确率、精确度、召回率
    print("分类模型的准确率 Accuracy:", accuracy_score(y_test, y_pred))
    print("分类模型的精确度 Precision:", precision_score(y_test, y_pred, average='weighted'))
    print("分类模型的召回率 Recall:", recall_score(y_test, y_pred, average='weighted', zero_division=1))
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average='weighted')
    recall = recall_score(y_test, y_pred, average='weighted', zero_division=1)
    #clf = model

    return accuracy, precision, recall


#训练lstm回归模型
def train_lstm_regression(X, y, epochs, hidden_units, batch_size):
    name_h=X.columns.tolist()
    # 将数据分为训练集和测试集
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # 将输入数据转换为NumPy数组，并reshape成3D张量，用于LSTM输入
    X_train = np.array(X_train)
    X_train = X_train.reshape((X_train.shape[0], 1, X_train.shape[1]))
    X_test = np.array(X_test)
    X_test = X_test.reshape((X_test.shape[0], 1, X_test.shape[1]))

    # 创建LSTM回归模型
    model = Sequential()
    model.add(LSTM(hidden_units, activation='relu', input_shape=(1, X.shape[1])))
    model.add(Dense(1))
    model.compile(optimizer='adam', loss='mse')

    # 训练模型
    model.fit(X_train, y_train, epochs=epochs, batch_size=batch_size, validation_data=(X_test, y_test), verbose=0, shuffle=False)
    # 计算特征梯度
    #with tf.GradientTape() as tape:
        # 假设您的模型输入是一个形状为（样本数量，时间步长，特征数量）的张量
       # inputs = tf.convert_to_tensor(X_test, dtype=tf.float32)
       # tape.watch(inputs)  # 监听输入以计算梯度
      #  predictions = model(inputs, training=False)

    # 计算特征梯度
   # feature_gradients = tape.gradient(predictions, inputs)

    # 计算特征重要性得分
   # feature_importance_scores = np.mean(np.abs(feature_gradients), axis=0)

    # 计算每个特征的平均重要性得分
    #average_importance_scores =np.mean(feature_importance_scores, axis=0)

    # 获取特征变量名列表，假设为 feature_names
    #feature_names = name_h  # 特征名称列表

    # 排序特征得分和排名
    #sorted_indices = np.argsort(-average_importance_scores)
    #sorted_importance_scores = average_importance_scores[sorted_indices]
    #sorted_feature_names = [feature_names[idx] for idx in sorted_indices]

    # 绘制排名柱状图
    #plt.figure(figsize=(10, 6))
    #plt.barh(range(len(sorted_feature_names)), sorted_importance_scores, align='center')
    #plt.yticks(range(len(sorted_feature_names)), sorted_feature_names)
    #plt.xlabel('平均特征重要性得分')
    #plt.title('回归模型特征重要性排名')
    #plt.gca().invert_yaxis()  # 反转 y 轴，使得最重要的特征在顶部
    #plt.show()
    # 进行预测
    y_pred = model.predict(X_test)

    # 绘制实际值与预测值散点图和1:1直线
    plt.figure()
    plt.scatter(y_test, y_pred, label='灌溉用水量预测值')
    plt.plot([min(y_test), max(y_test)], [min(y_test), max(y_test)], color='r', linestyle='--', label='1:1 Line')
    plt.xlabel('灌溉用水量的实际值',  fontsize=18)
    plt.ylabel('灌溉用水量的预测值',  fontsize=18)
    plt.title('LSTM回归预测真实值与预测值散点图',  fontsize=18)
    plt.legend()
    plt.show()

    # 计算回归模型的性能指标
    mse = mean_squared_error(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    return mae, mse, r2


# 特征贡献率柱状图绘制函数
#def plot_importance(model, X_train, feature_names):
    #importances = model.feature_importances_
    #std = np.std([tree.feature_importances_ for tree in model.estimators_], axis=0)
    #indices = np.argsort(importances)[::-1]

    #plt.figure()
    #plt.title("各变量对农田灌溉用水量的预测贡献率",  fontsize=18)
    #plt.bar(range(X_train.shape[1]), importances[indices],
           # color="b", yerr=std[indices], align="center")
    #plt.xticks((range(X_train.shape[1])), feature_names[indices], rotation=90)
    #plt.xlim([-1, X_train.shape[1]])
    #plt.show()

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

def Predict(merged_data, y_column_name, epochs_c, hidden_units_c, batch_size_c, epochs_r, hidden_units_r, batch_size_r):
    X = merged_data.drop(columns=[f"{y_column_name}", f"{y_column_name}_binary"])

            # 填充缺失值
    X = X.apply(lambda x: x.fillna(0), axis=0)

    y_classification = merged_data[f"{y_column_name}_binary"].astype(int)
    y_regression = merged_data[f"{y_column_name}"]

            # 训练lstm分类模型
    accuracy_c, precision_c, recall_c = train_lstm_classification(X, y_classification, epochs_c, hidden_units_c, batch_size_c)

            # 训练lstm回归模型，只针对分类结果不为0的行
    X_regression = X[y_classification != 0]
    y_regression = y_regression[y_classification != 0]
    mae_r, mse_r, r2_r = train_lstm_regression(X_regression, y_regression, epochs_r, hidden_units_r, batch_size_r)

    return accuracy_c, precision_c, recall_c, mae_r, mse_r, r2_r