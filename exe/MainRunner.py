from PyQt5 import QtWidgets
from FirstWindow import FirstWindow
def main():
    app = QtWidgets.QApplication([])
    first_window = FirstWindow()
    first_window.show()

    app.exec_()


if __name__ == "__main__":
    main()



