


from PyQt5 import QtCore, QtGui, QtWidgets
from PyQt5.QtWidgets import QFileDialog
from PyQt5.QtWidgets import QMessageBox
import pandas as pd
import os
import lstm_model


class Ui_lstm_runner(object):
    def setupUi(self, lstm_runner):
        lstm_runner.setObjectName("lstm_runner")
        lstm_runner.resize(1200, 800)
        self.centralwidget = QtWidgets.QWidget(lstm_runner)
        self.centralwidget.setObjectName("centralwidget")
        self.UploadButton = QtWidgets.QPushButton(self.centralwidget)
        self.UploadButton.setGeometry(QtCore.QRect(1000, 50, 150, 30))
        self.UploadButton.setObjectName("UploadButton")
        self.label = QtWidgets.QLabel(self.centralwidget)
        self.label.setGeometry(QtCore.QRect(50, 50, 100, 50))
        self.label.setObjectName("label")
        self.lineEdit = QtWidgets.QLineEdit(self.centralwidget)
        self.lineEdit.setGeometry(QtCore.QRect(200, 50, 750, 30))
        self.lineEdit.setObjectName("lineEdit")
        self.comboBox = QtWidgets.QComboBox(self.centralwidget)
        self.comboBox.setGeometry(QtCore.QRect(220, 100, 150, 30))
        self.comboBox.setContextMenuPolicy(QtCore.Qt.DefaultContextMenu)
        self.comboBox.setObjectName("comboBox")
        self.label_2 = QtWidgets.QLabel(self.centralwidget)
        self.label_2.setGeometry(QtCore.QRect(50, 100, 120, 30))
        self.label_2.setObjectName("label_2")
        self.listWidget = QtWidgets.QListWidget(self.centralwidget)
        self.listWidget.setGeometry(QtCore.QRect(220, 150, 150, 200))
        font = QtGui.QFont()
        font.setFamily("Times New Roman")
        font.setItalic(True)
        font.setPointSize(12)
        self.listWidget.setFont(font)
        self.listWidget.setFrameShape(QtWidgets.QFrame.NoFrame)
        self.listWidget.setFrameShadow(QtWidgets.QFrame.Sunken)
        self.listWidget.setLineWidth(0)
        self.listWidget.setSizeAdjustPolicy(QtWidgets.QAbstractScrollArea.AdjustToContents)
        self.listWidget.setSelectionMode(QtWidgets.QAbstractItemView.MultiSelection)
        self.listWidget.setMovement(QtWidgets.QListView.Static)
        self.listWidget.setFlow(QtWidgets.QListView.TopToBottom)
        self.listWidget.setResizeMode(QtWidgets.QListView.Fixed)
        self.listWidget.setLayoutMode(QtWidgets.QListView.SinglePass)
        self.listWidget.setViewMode(QtWidgets.QListView.ListMode)
        self.listWidget.setWordWrap(False)
        self.listWidget.setSelectionRectVisible(False)
        self.listWidget.setObjectName("listWidget")
        self.label_3 = QtWidgets.QLabel(self.centralwidget)
        self.label_3.setGeometry(QtCore.QRect(50, 150, 120, 30))
        self.label_3.setObjectName("label_3")
        self.groupBox = QtWidgets.QGroupBox(self.centralwidget)
        self.groupBox.setGeometry(QtCore.QRect(460, 100, 700, 240))
        font = QtGui.QFont()
        font.setFamily("仿宋")
        font.setBold(True)
        font.setWeight(75)
        self.groupBox.setFont(font)
        self.groupBox.setFlat(False)
        self.groupBox.setCheckable(False)
        self.groupBox.setObjectName("groupBox")
        self.label_4 = QtWidgets.QLabel(self.groupBox)
        self.label_4.setGeometry(QtCore.QRect(50, 30, 360, 40))
        font = QtGui.QFont()
        font.setFamily("华文中宋")
        font.setPointSize(12)
        font.setBold(False)
        font.setWeight(50)
        self.label_4.setFont(font)
        self.label_4.setObjectName("label_4")


        self.Penalty_Parameter = QtWidgets.QSpinBox(self.groupBox)
        self.Penalty_Parameter.setGeometry(QtCore.QRect(500, 30, 100, 40))
        self.Penalty_Parameter.setMaximum(10000)
        self.Penalty_Parameter.setSingleStep(10)
        self.Penalty_Parameter.setProperty("value", 100)
        self.Penalty_Parameter.setObjectName("Penalty_Parameter")


        self.label_5 = QtWidgets.QLabel(self.groupBox)
        self.label_5.setGeometry(QtCore.QRect(50, 100, 350, 40))
        font = QtGui.QFont()
        font.setFamily("华文中宋")
        font.setPointSize(12)
        font.setBold(False)
        font.setWeight(50)
        self.label_5.setFont(font)
        self.label_5.setObjectName("label_5")
        self.label_6 = QtWidgets.QLabel(self.groupBox)
        self.label_6.setGeometry(QtCore.QRect(50, 170, 360, 40))
        font = QtGui.QFont()
        font.setFamily("华文中宋")
        font.setPointSize(12)
        font.setBold(False)
        font.setWeight(50)
        self.label_6.setFont(font)
        self.label_6.setObjectName("label_6")




        self.Penalty_Parameter_2 = QtWidgets.QSpinBox(self.groupBox)
        self.Penalty_Parameter_2.setGeometry(QtCore.QRect(500, 100, 100, 40))
        self.Penalty_Parameter_2.setMaximum(10000)
        self.Penalty_Parameter_2.setSingleStep(10)
        self.Penalty_Parameter_2.setProperty("value", 100)
        self.Penalty_Parameter_2.setObjectName("Penalty_Parameter")

        self.Penalty_Parameter_3 = QtWidgets.QSpinBox(self.groupBox)
        self.Penalty_Parameter_3.setGeometry(QtCore.QRect(500, 170, 100, 40))
        self.Penalty_Parameter_3.setMaximum(10000)
        self.Penalty_Parameter_3.setSingleStep(10)
        self.Penalty_Parameter_3.setProperty("value", 100)
        self.Penalty_Parameter_3.setObjectName("Penalty_Parameter_3")



        self.groupBox_2 = QtWidgets.QGroupBox(self.centralwidget)
        self.groupBox_2.setGeometry(QtCore.QRect(460, 400, 700, 240))
        font = QtGui.QFont()
        font.setFamily("仿宋")
        font.setBold(True)
        font.setWeight(75)
        self.groupBox_2.setFont(font)
        self.groupBox_2.setFlat(False)
        self.groupBox_2.setCheckable(False)
        self.groupBox_2.setObjectName("groupBox_2")



        self.Penalty_Parameter_4 = QtWidgets.QSpinBox(self.groupBox_2)
        self.Penalty_Parameter_4.setGeometry(QtCore.QRect(500, 30, 100, 40))
        self.Penalty_Parameter_4.setMaximum(10000)
        self.Penalty_Parameter_4.setSingleStep(10)
        self.Penalty_Parameter_4.setProperty("value", 100)
        self.Penalty_Parameter_4.setObjectName("Penalty_Parameter_4")



        self.label_7 = QtWidgets.QLabel(self.groupBox_2)
        self.label_7.setGeometry(QtCore.QRect(50, 30, 350, 40))
        font = QtGui.QFont()
        font.setFamily("华文中宋")
        font.setPointSize(12)
        font.setBold(False)
        font.setWeight(50)
        self.label_7.setFont(font)
        self.label_7.setObjectName("label_7")


        self.Penalty_Parameter_5 = QtWidgets.QSpinBox(self.groupBox_2)
        self.Penalty_Parameter_5.setGeometry(QtCore.QRect(500, 100, 100, 40))
        self.Penalty_Parameter_5.setMaximum(10000)
        self.Penalty_Parameter_5.setSingleStep(10)
        self.Penalty_Parameter_5.setProperty("value", 100)
        self.Penalty_Parameter_5.setObjectName("Penalty_Parameter_5")


        self.label_8 = QtWidgets.QLabel(self.groupBox_2)
        self.label_8.setGeometry(QtCore.QRect(50, 100, 350, 40))
        font = QtGui.QFont()
        font.setFamily("华文中宋")
        font.setPointSize(12)
        font.setBold(False)
        font.setWeight(50)
        self.label_8.setFont(font)
        self.label_8.setObjectName("label_8")
        self.label_9 = QtWidgets.QLabel(self.groupBox_2)
        self.label_9.setGeometry(QtCore.QRect(50, 170, 350, 40))
        font = QtGui.QFont()
        font.setFamily("华文中宋")
        font.setPointSize(12)
        font.setBold(False)
        font.setWeight(50)
        self.label_9.setFont(font)
        self.label_9.setObjectName("label_9")


        self.Penalty_Parameter_6 = QtWidgets.QSpinBox(self.groupBox_2)
        self.Penalty_Parameter_6.setGeometry(QtCore.QRect(500, 170, 100, 40))
        self.Penalty_Parameter_6.setMaximum(10000)
        self.Penalty_Parameter_6.setSingleStep(10)
        self.Penalty_Parameter_6.setProperty("value", 100)
        self.Penalty_Parameter_6.setObjectName("Penalty_Parameter_6")


        self.RunButton = QtWidgets.QPushButton(self.centralwidget)
        self.RunButton.setGeometry(QtCore.QRect(1000, 700, 150, 50))
        self.RunButton.setObjectName("RunButton")
        self.BackButton = QtWidgets.QPushButton(self.centralwidget)
        self.BackButton.setGeometry(QtCore.QRect(50, 700, 150, 50))
        self.BackButton.setObjectName("BackButton")
        self.label_10 = QtWidgets.QLabel(self.centralwidget)
        self.label_10.setGeometry(QtCore.QRect(50, 400, 120, 30))
        self.label_10.setObjectName("label_10")
        self.listWidget_2 = QtWidgets.QListWidget(self.centralwidget)
        self.listWidget_2.setGeometry(QtCore.QRect(220, 400, 150, 200))
        font = QtGui.QFont()
        font.setFamily("Times New Roman")
        font.setItalic(True)
        self.listWidget_2.setFont(font)
        self.listWidget_2.setFrameShape(QtWidgets.QFrame.NoFrame)
        self.listWidget_2.setFrameShadow(QtWidgets.QFrame.Sunken)
        self.listWidget_2.setLineWidth(0)
        self.listWidget_2.setSizeAdjustPolicy(QtWidgets.QAbstractScrollArea.AdjustToContents)
        self.listWidget_2.setSelectionMode(QtWidgets.QAbstractItemView.MultiSelection)
        self.listWidget_2.setMovement(QtWidgets.QListView.Static)
        self.listWidget_2.setFlow(QtWidgets.QListView.TopToBottom)
        self.listWidget_2.setResizeMode(QtWidgets.QListView.Fixed)
        self.listWidget_2.setLayoutMode(QtWidgets.QListView.SinglePass)
        self.listWidget_2.setViewMode(QtWidgets.QListView.ListMode)
        self.listWidget_2.setWordWrap(False)
        self.listWidget_2.setSelectionRectVisible(False)
        self.listWidget_2.setObjectName("listWidget_2")
        lstm_runner.setCentralWidget(self.centralwidget)
        self.statusbar = QtWidgets.QStatusBar(lstm_runner)
        self.statusbar.setObjectName("statusbar")
        lstm_runner.setStatusBar(self.statusbar)

        self.retranslateUi(lstm_runner)
        QtCore.QMetaObject.connectSlotsByName(lstm_runner)

    def retranslateUi(self, lstm_runner):
        _translate = QtCore.QCoreApplication.translate
        lstm_runner.setWindowTitle(_translate("lstm_runner", "请设置lstm"))
        self.UploadButton.setText(_translate("lstm_runner", "选择文件"))
        self.BackButton.setText(_translate("lstm_runner", "返回"))
        self.label.setText(_translate("lstm_runner", "请上传数据"))
        self.label_2.setText(_translate("lstm_runner", "请定义预测列"))
        self.label_3.setText(_translate("lstm_runner", "请添加增量列"))
        self.label_10.setText(_translate("lstm_runner", "请选择删除列"))
        self.listWidget.setSortingEnabled(False)
        __sortingEnabled = self.listWidget.isSortingEnabled()
        self.listWidget.setSortingEnabled(False)
        self.listWidget.setSortingEnabled(__sortingEnabled)
        self.groupBox.setTitle(_translate("lstm_runner", "请设置分类模型参数"))
        self.label_4.setText(_translate("lstm_runner", "隐藏层单元数 (hidden units)"))
        self.label_5.setText(_translate("lstm_runner", "批量大小 (batch size)"))
        self.label_6.setText(_translate("lstm_runner", "迭代次数 (epochs)"))
        self.groupBox_2.setTitle(_translate("lstm_runner", "请设置回归模型参数"))
        self.label_7.setText(_translate("lstm_runner", "隐藏层单元数 (hidden units)"))
        self.label_8.setText(_translate("lstm_runner", "批量大小 (batch size)"))
        self.label_9.setText(_translate("lstm_runner", "迭代次数 (epochs)"))
        self.RunButton.setText(_translate("lstm_runner", "运行"))
        self.listWidget_2.setSortingEnabled(False)
        __sortingEnabled = self.listWidget_2.isSortingEnabled()
        self.listWidget_2.setSortingEnabled(False)
        self.listWidget_2.setSortingEnabled(__sortingEnabled)


class lstmrunner(QtWidgets.QMainWindow, Ui_lstm_runner):

    def __init__(self):
        super().__init__()
        self.ui = Ui_lstm_runner()
        self.ui.setupUi(self)
        self.setDefault()
        self.ui.UploadButton.clicked.connect(self.Upload_files)
        self.ui.BackButton.clicked.connect(self.back_select)
        self.ui.RunButton.clicked.connect(self.runlstm)

    def back_select(self):
        self.hide()
        from ModelSelectWidget import ModelSelectWidget
        self.ModelSelectWidget = ModelSelectWidget()
        self.ModelSelectWidget.show()

    def setDefault(self):
        self.ui.DeleteList = []
        self.ui.DeltaList = []
        self.ui.PredictColumn = ''
        self.ui.Penalty_Parameter_C = 100
        self.ui.Kernel_Type_C = '高斯核函数（Gaussian Kernel）- "RBF" '
        self.ui.gamma_C = 0.005
        self.ui.Penalty_Parameter_R = 100
        self.ui.Kernel_Type_R = '高斯核函数（Gaussian Kernel）- "RBF" '
        self.ui.gamma_R = 0.005
        self.ui.Ready = False
        self.ui.combined_df = pd.DataFrame([])

    def Upload_files(self):
        file_dialog = QFileDialog()
        file_dialog.setFileMode(QFileDialog.ExistingFiles)
        if file_dialog.exec_():
            file_names = file_dialog.selectedFiles()
            self.process_files(file_names)


    def process_files(self, file_names):
        data_frames = []
        for file_name in file_names:
            if file_name.endswith('.xlsx'):
                # 遍历所有sheet，将数据合并成一个DataFrame
                excel_data = pd.read_excel(file_name, sheet_name=None)
                for sheet_name, sheet_data in excel_data.items():
                    data_frames.append(sheet_data)
            else:
                # 如果不是.xlsx文件，显示提示信息
                self.ui.FileListWidget.addItem(f"抱歉，现有版本只能处理.xlsx文件：{file_name}")

        # 合并所有的dataframes
        self.ui.combined_df = pd.concat(data_frames)

        column_names = list(self.ui.combined_df.columns)

        for name in column_names:
            self.ui.comboBox.addItem(name)
            self.ui.listWidget.addItem(name)
            self.ui.listWidget_2.addItem(name)

        # # 获取原文件的路径
        # original_path = os.path.dirname(file_names[0])
        #
        # # 保存合并后的dataframe到csv文件
        # self.ui.combined_df.to_csv(os.path.join(original_path, 'processed_file.csv'), index=False)

        self.Ready = True

    def runlstm(self):
        if self.Ready == True:
            self.ui.epochs_c = int(self.ui.Penalty_Parameter_3.value())
            self.ui.hidden_units_c = int(self.ui.Penalty_Parameter.value())
            self.ui.batch_size_c = int(self.ui.Penalty_Parameter_2.value())
            self.ui.epochs_r = int(self.ui.Penalty_Parameter_6.value())
            self.ui.hidden_units_r = int(self.ui.Penalty_Parameter_4.value())
            self.ui.batch_size_r = int(self.ui.Penalty_Parameter_5.value())
            self.ui.selected_items_delete = self.ui.listWidget_2.selectedItems()
            self.ui.DeleteList = [item.text() for item in self.ui.selected_items_delete]
            self.ui.selected_items_delta = self.ui.listWidget.selectedItems()
            self.ui.DeltaList = [item.text() for item in self.ui.selected_items_delta]
            self.ui.PredictColumn = self.ui.comboBox.currentText()
            self.ui.combined_df = lstm_model.edit_dataframe(self.ui.combined_df, self.ui.DeleteList, self.ui.DeltaList, self.ui.PredictColumn)
            accuracy_c, precision_c, recall_c, mae_r, mse_r, r2_r = lstm_model.Predict(self.ui.combined_df,
                                                                                      self.ui.PredictColumn,
                                                                                      self.ui.epochs_c,
                                                                                      self.ui.hidden_units_c,
                                                                                      self.ui.batch_size_c ,
                                                                                      self.ui.epochs_r,
                                                                                      self.ui.hidden_units_r,
                                                                                      self.ui.batch_size_r)
            # 创建一个消息框对象
            message_box = QMessageBox()
            message_box.setWindowTitle("模型评估结果")
            message_box.setText(f"准确率 Accuracy: {accuracy_c}\n"
                                f"精确度 Precision: {precision_c}\n"
                                f"召回率 Recall: {recall_c}"
                                f"回归决定系数 R^2: {r2_r}\n"
                                f"回归均方误差 MSE: {mse_r}\n"
                                f"回归平均绝对误差 MAE: {mae_r}")
            message_box.setIcon(QMessageBox.Information)

            # 显示消息框，并等待用户响应
            message_box.exec_()
        else:
            pass


if __name__ == "__main__":
    import sys
    app = QtWidgets.QApplication(sys.argv)
    lstm_runner = lstmrunner()
    ui = Ui_lstm_runner()
    ui.setupUi(lstm_runner)
    lstm_runner.show()
    sys.exit(app.exec_())
