import onnxruntime
import numpy as np
import cv2
import time
import os

# 禁用obsensor驱动（解决OpenCV摄像头适配问题）
os.environ["OPENCV_VIDEOIO_PRIORITY_OBSENSOR"] = "0"
os.environ["OPENCV_VIDEOIO_PRIORITY_MSMF"] = "0"

# 调色板
palette = np.array([[255, 128, 0], [255, 153, 51], [255, 178, 102], [230, 230, 0], [255, 153, 255],
                    [153, 204, 255], [255, 102, 255], [255, 51, 255], [102, 178, 255], [51, 153, 255],
                    [255, 153, 153], [255, 102, 102], [255, 51, 51], [153, 255, 153], [102, 255, 102],
                    [51, 255, 51], [0, 255, 0], [0, 0, 255], [255, 0, 0], [255, 255, 255]], dtype=np.uint8)

# 21个手部关键点骨架连接
skeleton = [[1, 2], [2, 3], [3, 4], [4, 5], [1, 6], [6, 7], [7, 8], [8, 9], [6, 10], 
            [10, 11], [11, 12], [12, 13], [10, 14], [14, 15], [15, 16], [16, 17], [14, 18], [18, 19], [19, 20],[20,21],[1,18]]
# 骨架颜色
pose_limb_color = palette[[8, 8, 8, 8, 0, 13, 13, 13, 0, 10, 10, 10, 0, 2, 2, 2, 0, 7, 7, 7, 0]]
# 关键点颜色
pose_kpt_color = palette[[0, 16, 16, 16, 16, 0, 16, 16, 16, 0, 16, 16, 16, 0, 16, 16, 16, 0, 16, 16, 16]]

def preprocess_warpAffine(image, dst_width=640, dst_height=640):
    """图像预处理：缩放、加灰条、归一化、转置"""
    scale = min((dst_width / image.shape[1], dst_height / image.shape[0]))
    ox = (dst_width - scale * image.shape[1]) / 2
    oy = (dst_height - scale * image.shape[0]) / 2
    M = np.array([[scale, 0, ox], [0, scale, oy]], dtype=np.float32)
    
    img_pre = cv2.warpAffine(image, M, (dst_width, dst_height), flags=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_CONSTANT, borderValue=(114, 114, 114))
    IM = cv2.invertAffineTransform(M)  # 逆变换矩阵（用于还原坐标）

    img_pre = (img_pre[...,::-1] / 255.0).astype(np.float32)  # BGR转RGB + 归一化
    img_pre = img_pre.transpose(2, 0, 1)[None]  # HWC -> CHW -> BCHW
    return img_pre, IM

def iou(box1, box2):
    """计算IOU（非极大值抑制用）"""
    def area_box(box):
        return (box[2] - box[0]) * (box[3] - box[1])
    left, top = max(box1[:2], box2[:2])
    right, bottom = min(box1[2:4], box2[2:4])
    union = max((right-left), 0) * max((bottom-top), 0)
    cross = area_box(box1) + area_box(box2) - union
    if cross == 0 or union == 0:
        return 0
    return union / cross

def NMS(boxes, iou_thres):
    """非极大值抑制：去除重叠框"""
    remove_flags = [False] * len(boxes)
    keep_boxes = []
    for i, ibox in enumerate(boxes):
        if remove_flags[i]:
            continue
        keep_boxes.append(ibox)
        for j in range(i + 1, len(boxes)):
            if remove_flags[j]:
                continue
            jbox = boxes[j]
            if iou(ibox, jbox) > iou_thres:
                remove_flags[j] = True
    return keep_boxes

def postprocess(pred, IM=[], conf_thres=0.25, iou_thres=0.45):
    """后处理：解析模型输出，还原坐标，NMS"""
    boxes = []
    for img_id, box_id in zip(*np.where(pred[...,4] > conf_thres)):
        item = pred[img_id, box_id]
        cx, cy, w, h, conf = item[:5]
        left = cx - w * 0.5
        top = cy - h * 0.5
        right = cx + w * 0.5
        bottom = cy + h * 0.5

        keypoints = item[5:].reshape(-1, 2)
        keypoints[:, 0] = keypoints[:, 0] * IM[0][0] + IM[0][2]
        keypoints[:, 1] = keypoints[:, 1] * IM[1][1] + IM[1][2]
        boxes.append([left, top, right, bottom, conf, *keypoints.reshape(-1).tolist()])

    if boxes:
        boxes = np.array(boxes)
        lr = boxes[:,[0, 2]]
        tb = boxes[:,[1, 3]]
        boxes[:,[0,2]] = IM[0][0] * lr + IM[0][2]
        boxes[:,[1,3]] = IM[1][1] * tb + IM[1][2]
        boxes = sorted(boxes.tolist(), key=lambda x:x[4], reverse=True)
        return NMS(boxes, iou_thres)
    return []

def hsv2bgr(h, s, v):
    """HSV转BGR（生成随机颜色）"""
    h_i = int(h * 6)
    f = h * 6 - h_i
    p = v * (1 - s)
    q = v * (1 - f * s)
    t = v * (1 - (1 - f) * s)
    r, g, b = 0, 0, 0
    if h_i == 0:
        r, g, b = v, t, p
    elif h_i == 1:
        r, g, b = q, v, p
    elif h_i == 2:
        r, g, b = p, v, t
    elif h_i == 3:
        r, g, b = p, q, v
    elif h_i == 4:
        r, g, b = t, p, v
    elif h_i == 5:
        r, g, b = v, p, q
    return int(b * 255), int(g * 255), int(r * 255)

def random_color(id):
    """生成随机颜色"""
    h_plane = (((id << 2) ^ 0x937151) % 100) / 100.0
    s_plane = (((id << 3) ^ 0x315793) % 100) / 100.0
    return hsv2bgr(h_plane, s_plane, 1)

def find_available_camera(max_index=5):
    """自动检测可用摄像头索引"""
    available_index = -1
    for i in range(max_index):
        # 强制使用CAP_DSHOW后端（Windows），避免obsensor问题
        cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
        if cap.isOpened():
            # 测试读取一帧
            ret, _ = cap.read()
            if ret:
                available_index = i
                cap.release()
                break
            cap.release()
    return available_index

class Keypoint():
    def __init__(self, modelpath):
        """初始化ONNX模型"""
        # 加载ONNX模型（支持CPU/GPU，若有GPU可添加CUDAExecutionProvider）
        self.session = onnxruntime.InferenceSession(
            modelpath, 
            providers=['CPUExecutionProvider']  # 若有GPU：['CUDAExecutionProvider', 'CPUExecutionProvider']
        )
        self.input_name = self.session.get_inputs()[0].name  # 输入节点名称
        self.label_name = self.session.get_outputs()[0].name  # 输出节点名称

    def inference(self, image):
        """ONNX模型推理"""
        # 预处理
        img, IM = preprocess_warpAffine(image)
        # 模型推理
        pred = self.session.run([self.label_name], {self.input_name: img.astype(np.float32)})[0]
        pred = np.transpose(pred, (0,2,1))  # [1,47,8400] -> [1,8400,47]
        # 后处理
        boxes = postprocess(pred, IM)

        # 绘制检测框、关键点、骨架
        for box in boxes:
            left, top, right, bottom = int(box[0]), int(box[1]), int(box[2]), int(box[3])
            confidence = box[4]
            label = 0
            color = random_color(label)
            # 绘制检测框
            cv2.rectangle(image, (left, top), (right, bottom), color, 2, cv2.LINE_AA)
            # 绘制标签
            caption = f"hand {confidence:.2f}"
            w, h = cv2.getTextSize(caption, 0, 1, 2)[0]
            cv2.rectangle(image, (left - 3, top - 33), (left + w + 10, top), color, -1)
            cv2.putText(image, caption, (left, top - 5), 0, 1, (0, 0, 0), 2, 16)

            # 绘制关键点
            keypoints = box[5:]
            keypoints = np.array(keypoints).reshape(-1, 2)
            for i, keypoint in enumerate(keypoints):
                x, y = keypoint
                color_k = [int(c) for c in pose_kpt_color[i]]
                if x != 0 and y != 0:
                    cv2.circle(image, (int(x), int(y)), 5, color_k, -1, lineType=cv2.LINE_AA)

            # 绘制骨架
            for i, sk in enumerate(skeleton):
                pos1 = (int(keypoints[sk[0]-1, 0]), int(keypoints[sk[0]-1, 1]))
                pos2 = (int(keypoints[sk[1]-1, 0]), int(keypoints[sk[1]-1, 1]))
                if pos1[0] == 0 or pos1[1] == 0 or pos2[0] == 0 or pos2[1] == 0:
                    continue
                cv2.line(image, pos1, pos2, [int(c) for c in pose_limb_color[i]], thickness=2, lineType=cv2.LINE_AA)

        return image

if __name__ == '__main__':
    # ONNX模型路径（绝对路径，加r避免转义）
    modelpath = r"D:\SCU\ZNB\SLR\hagrid-Hagrid_v1\dataset\runs\pose\train3\weights\best.onnx"
    # 检查模型文件是否存在
    if not os.path.exists(modelpath):
        raise FileNotFoundError("ONNX模型文件不存在，请先执行pt2onnx.py导出模型！")
    
    # 实例化模型
    keydet = Keypoint(modelpath)
    # 推理模式：1-单张图片，2-摄像头实时
    mode = 2  # 可改为1测试图片推理

    if mode == 1:
        # 单张图片推理
        img_path = r"D:\SCU\ZNB\SLR\hagrid-Hagrid_v1\dataset\test_image\predict_test.jpg"
        image = cv2.imread(img_path)
        if image is None:
            raise FileNotFoundError("测试图片路径错误或图片不存在！")
        
        # 推理并计时
        start = time.time()
        image = keydet.inference(image)
        end = time.time()
        det_time = (end - start) * 1000
        print(f"ONNX模型推理时间：{det_time:.2f} ms")

        # 保存并显示结果
        os.makedirs("imgs", exist_ok=True)  # 新建imgs文件夹（若不存在）
        cv2.imwrite("imgs/res.jpg", image)
        print("推理结果已保存为：imgs/res.jpg")
        
        cv2.namedWindow("ONNX Keypoint", cv2.WINDOW_NORMAL)
        cv2.imshow("ONNX Keypoint", image)
        cv2.waitKey(0)  # 按任意键关闭窗口
        cv2.destroyAllWindows()

    elif mode == 2:
        # 摄像头实时推理（自动检测可用摄像头）
        camera_index = find_available_camera()
        if camera_index == -1:
            print("❌ 未检测到可用摄像头！")
            print("👉 建议：1.检查摄像头是否连接 2.切换到图片推理模式（mode=1） 3.检查摄像头权限")
        else:
            print(f"✅ 找到可用摄像头，索引：{camera_index}")
            cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
            # 设置摄像头参数（提升读取效率）
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # 减小缓冲区，降低延迟
            
            start_time = time.time()
            counter = 0

            while True:
                ret, frame = cap.read()
                if not ret:
                    print("❌ 无法读取摄像头帧，退出...")
                    break
                # 推理
                frame = keydet.inference(frame)
                # 计算FPS
                counter += 1
                fps = counter / (time.time() - start_time)
                cv2.putText(frame, f"FPS: {fps:.1f}", (5, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 255), 1)
                # 显示
                cv2.imshow("ONNX Real-time Keypoint", frame)
                # 按q退出
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break

            cap.release()
            cv2.destroyAllWindows()
    else:
        print("\033[1;91m 模式输入错误，请将mode设为1或2！\033[0m")