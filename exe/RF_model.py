import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import itertools
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             mean_squared_error, r2_score, mean_absolute_error,
                             roc_curve, auc,)
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import GridSearchCV
from sklearn.inspection import permutation_importance
from PyQt5.QtWidgets import QMessageBox, QApplication

plt.rcParams['font.sans-serif'] = ['KaiTi']

# 读取多个Excel文件中的所有sheets，合并为一个大DataFrame，并删除前三列数据
#def read_excel_data(excel_files):
   # all_data = []

    # 遍历所有Excel文件
    #for excel_file in excel_files:
        #xl = pd.ExcelFile(excel_file)
        #sheet_names = xl.sheet_names

        # 遍历每个Excel文件中的所有sheet
       # for sheet in sheet_names:
           # data = xl.parse(sheet)
           # all_data.append(data)

    # 合并所有sheet的数据
   # merged_data = pd.concat(all_data)
    # 删除前三列
    #merged_data = merged_data.iloc[:, 3:]

    #return merged_data

# 新增零一变量列
def add_binary_column(df, column_name):

    # 根据指定列的值创建一个新的二进制序列
    binary_series = (df[column_name] != 0).astype(int)

    # 获取指定列在DataFrame中的位置
    column_index = df.columns.get_loc(column_name)

    # 在指定列的右侧插入新的二进制列
    df.insert(column_index + 1, f"{column_name}_binary", binary_series)

    return df

# 处理dataframe中的若干个指定列，增加若干个新增列为指定列的逐行差值
def generate_delta_columns(df, column_names, delta_prefix='delta'):
    if not set(column_names).issubset(set(df.columns)):
        return "Error: One or more specified columns not found in dataframe."

    for col_name in column_names:
        new_col_name = f"{delta_prefix} {col_name}"
        df[new_col_name] = df[col_name].diff()

    print(df)

    return df

# 定义绘制混淆矩阵的函数
def plot_confusion_matrix_custom(cm, classes, normalize=False, title='随机森林模型混淆矩阵', cmap=plt.cm.Blues):
    if normalize:
        cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

    plt.imshow(cm, interpolation='nearest', cmap=cmap)
    plt.title(title,  fontsize=18)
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
    plt.ylabel('实际标签',  fontsize=18)
    plt.xlabel('预测标签',  fontsize=18)
    plt.show()


# 训练随机森林分类模型
def train_rf_classification(X, y,n_estimators, random_state,max_depth):
    # 将数据分为训练集和测试集
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # 创建随机森林分类模型
    clf = RandomForestClassifier(n_estimators=n_estimators, random_state=random_state,max_depth=max_depth)
    clf.fit(X_train, y_train)

    # 进行预测
    y_pred = clf.predict(X_test)
    y_pred_proba = clf.predict_proba(X_test)[:, 1]

    # 输出ROC曲线
    fpr, tpr, thresholds = roc_curve(y_test, y_pred_proba)
    roc_auc = auc(fpr, tpr)
    plt.figure()
    plt.plot(fpr, tpr, color='darkgreen', lw=2, label='ROC curve (AUC = %0.2f)' % roc_auc)
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('假阳性率',  fontsize=18)
    plt.ylabel('真阳性率',  fontsize=18)
    plt.title('随机森林分类模型ROC曲线',  fontsize=18)
    plt.legend(loc="lower right")
    plt.show()

    # 输出混淆矩阵
    cm = confusion_matrix(y_test, y_pred)
    classes = np.unique(y)
    plot_confusion_matrix_custom(cm, classes)
    plt.show()

    # 输出三个指标：准确率、精确度、召回率
   # print("分类模型的准确率 Accuracy:", accuracy_score(y_test, y_pred))
    #print("分类模型的精确度 Precision:", precision_score(y_test, y_pred, average='weighted'))
  #  print("分类模型的召回率 Recall:", recall_score(y_test, y_pred, average='weighted', zero_division=1))

    #return clf
    # 计算准确率、精确度和召回率
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average='weighted')
    recall = recall_score(y_test, y_pred, average='weighted', zero_division=1)
    return accuracy, precision, recall


# 训练随机森林回归模型
    # 将数据分为训练集和测试集
def train_rf_regression(X, y,n_estimators, random_state,max_depth):
    # 将数据分为训练集和测试集
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # 创建随机森林回归模型
    regr = RandomForestRegressor(n_estimators=n_estimators, random_state=random_state,max_depth=max_depth)
    regr.fit(X_train, y_train)

    # 进行预测
    y_pred = regr.predict(X_test)

    # 绘制实际值与预测值散点图和1:1直线
    plt.figure()
    plt.scatter(y_test, y_pred, label='灌溉用水量预测值')
    plt.plot([min(y_test), max(y_test)], [min(y_test), max(y_test)], color='r', linestyle='--', label='1:1 Line')
    plt.xlabel('灌溉用水量的实际值',  fontsize=18)
    plt.ylabel('灌溉用水量的预测值',  fontsize=18)
    plt.title('随机森林回归预测真实值与预测值散点图',  fontsize=18)
    plt.legend()
    plt.show()

    # 计算回归模型的性能指标
    mse = mean_squared_error(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    print('回归模型的决定系数R^2 =', r2)
    print("回归模型的均方误差MSE =", mse)
    print("回归模型的平均绝对误差MAE =", mae)

    return regr

# 特征贡献率柱状图绘制函数
#def plot_importance(model, X_train, feature_names):
    #importances = model.feature_importances_
    #std = np.std([tree.feature_importances_ for tree in model.estimators_], axis=0)

   # indices = np.argsort(importances)[::-1]

   # plt.figure()
   # plt.title("各变量对农田灌溉用水量的预测贡献率",  fontsize=18)
    #plt.bar(range(X_train.shape[1]), importances[indices],
           # color="b", yerr=std[indices], align="center")
   # plt.xticks((range(X_train.shape[1])), feature_names[indices], rotation=90)
   # plt.xlim([-1, X_train.shape[1]])
   # plt.show()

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
def Predict(merged_data, y_column_name, n_estimators_C,n_estimators_R, random_state_C,random_state_R,max_depth_C,max_depth_R):
    X = merged_data.drop(columns=[f"{y_column_name}",f"{y_column_name}_binary"])

    # 填充缺失值
    X = X.apply(lambda x: x.fillna(0), axis=0)

    y_classification = merged_data[f"{y_column_name}_binary"].astype(int)
    y_regression = merged_data[f"{y_column_name}"]
    # 训练分类模型
    #print("训练随机森林分类模型...")
    y_classification.to_excel('rf_clf_y1.1.xlsx', index=False)
    accuracy_c, precision_c, recall_c = train_rf_classification(X, y_classification,n_estimators_C, random_state_C,max_depth_C)

    # 绘制分类特征贡献率柱状图
    # X.to_excel('rf_clf_importance_source1.1.xlsx', index=False)
    #feature_names =X.columns
    #plot_importance(rf_classifier, X, feature_names)

    # 训练回归模型，只针对分类结果不为0的行
    #print("\n训练随机森林回N归模型...")
    X_regression = X[y_classification != 0]
    y_regression = y_regression[y_classification != 0]
    y_regression.to_excel('rf_reg_y1.1.xlsx', index=False)
    mae_r, mse_r, r2_r = train_rf_regression(X_regression, y_regression, n_estimators_R, random_state_R,max_depth_R)

    return accuracy_c, precision_c, recall_c, mae_r, mse_r, r2_r

    # 绘制回归特征贡献率柱状图
    # X_regression.to_excel('rf_reg_importance_source1.1.xlsx', index=False)
    #feature_names =X.columns
    #plot_importance(rf_regressor, X_regression, feature_names)

