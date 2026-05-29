import sys
from idlelib import window

import cv2
from PyQt5.QtCore import QTimer, QThread, pyqtSignal, QRegExp, Qt
from PyQt5.QtGui import QImage, QPixmap, QIcon, QTextCursor, QRegExpValidator
from PyQt5.QtWidgets import QDialog, QApplication, QMainWindow, QMessageBox,QWidget,QTableWidgetItem,QSlider
from PyQt5.uic import loadUi
import time
import re
import torch
import pathlib
import pandas as pd
import anniu_rc
import pygame
class MainWindow(QMainWindow):
    def __init__(self):
        super(MainWindow, self).__init__()
        loadUi('./ui/First.ui', self)
        self.video = cv2.VideoCapture()
        self.video_kaiguan = False
        self.model = torch.hub.load(".", "custom",
                                    path='./weight_file/eye_close_s.pt',
                                    device='cpu', source='local')
        self.qidon_anniu.clicked.connect(self.video_pred)
        self.qidon_anniu_2.clicked.connect(self.video_close)
        self.duilie=[]
        pygame.mixer.init()
        self.music=False
        self.class1={0:"closed_eye",1:"closed_mouth",2:"open_eye",3:"open_mouth"}

    def video_close(self):
        if self.music==True:
            pygame.mixer.music.stop()
            self.music=False
            self.label_4.setText('音乐关闭成功!')
        else:
            self.label_4.setText('尚未开启音乐!')
        self.thread_2 = Thread_jishi()  # 创建线程
        self.thread_2.start()  # 开始线程
    def video_pred(self):

        if self.video_kaiguan == False:
            self.label_4.setText('准备开始检测!')
            self.thread_5 = Thread_jishi()  # 创建线程
            self.thread_5.start()  # 开始线程
            self.video_kaiguan = True
            self.thread_1 = Thread()  # 创建线程
            self.thread_1.start()  # 开始线程

            self.thread_2 = Thread10()  # 创建线程
            self.thread_2.start()  # 开始线程

        else:
            self.video_kaiguan = False
            self.label_4.setText('关闭检测检测!')
            self.thread_5 = Thread_jishi()  # 创建线程
            self.thread_5.start()  # 开始线程

def convert2QImage(img):
    h, w, c = img.shape
    return QImage(img, w, h, w * c, QImage.Format_RGB888)

class Thread_jishi(QThread):  # 计时器

    def __init__(self):
        super().__init__()

    def run(self):
        t1 = time.time()
        while True:
            t2 = time.time()
            if t2 - t1 >= 1:
                window.label_4.clear()
                break

class Thread10(QThread):  # 视频检测

    def __init__(self):
        super().__init__()

    def run(self):
        while window.video_kaiguan:
            len1=len(window.duilie)
            closed_eye=0
            closed_mouth=0
            open_eye=0
            open_mouth=0
            sum=0
            print(window.duilie)
            if len1>15:
                for i in range(len1):
                    for j in range(len(window.duilie[i])):
                        sum=sum+1
                        if window.duilie[i][j]=='closed_eye':
                            closed_eye=closed_eye+1
                        elif window.duilie[i][j]=='closed_mouth':
                            closed_mouth=closed_mouth+1
                        elif window.duilie[i][j]=='open_eye':
                            open_eye=open_eye+1
                        else:
                            open_mouth=open_mouth+1
                if sum<=2*closed_eye and  sum<=open_mouth*4:
                    window.aboutLabel_2.setText('发现疲劳!')
                    if window.music==False:
                        pygame.mixer.music.load('.//music//123.mp3')
                        pygame.mixer.music.play()
                        window.music=True
                        print('音乐播放成功')
                        window.label_4.setText('音乐播放成功!')
                        self.thread_5 = Thread_jishi()  # 创建线程
                        self.thread_5.start()  # 开始线程
                else:
                    window.aboutLabel_2.setText('未发现疲劳!')
            window.duilie=[]
            time.sleep(1)

class Thread(QThread):  # 视频检测

    def __init__(self):
        super().__init__()

    def run(self):
        window.video.open(0)
        while window.video_kaiguan:
            ret, frame = window.video.read()
            if not ret:
                window.timer.stop()  # 没有检测到视频，计时器停止
            else:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                window.model.conf=0.6
                window.model.iou=0.45
                results = window.model(frame)
                image = results.render()[0]  # 推理结果，是个数组
                re=results.xyxy[0]
                res=[]
                for i in range(len(re)):
                    res.append(window.class1[int(re[i][-1])])
                if res!=[]:
                    window.duilie.append(res)
                window.realTimeCaptureLabel.setPixmap(QPixmap.fromImage(convert2QImage(image)))  # 将图片显示到可视化窗口的输出部分
                window.realTimeCaptureLabel.setScaledContents(True)
        else:
            window.realTimeCaptureLabel.clear()
            window.video.release()



if __name__ == '__main__':
    app = QApplication(sys.argv)

    window = MainWindow()

    window.show()

    app.exec()