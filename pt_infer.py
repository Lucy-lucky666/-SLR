import cv2
import numpy as np
from ultralytics import YOLO
import random


def hsv2bgr(h, s, v):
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
    h_plane = (((id << 2) ^ 0x937151) % 100) / 100.0
    s_plane = (((id << 3) ^ 0x315793) % 100) / 100.0
    return hsv2bgr(h_plane, s_plane, 1)

# 骨架连接（21个关键点的连接关系）
skeleton = [[1, 2], [2, 3], [3, 4], [4, 5], [1, 6], [6, 7], [7, 8], [8, 9], [6, 10], 
            [10, 11], [11, 12], [12, 13], [10, 14], [14, 15], [15, 16], [16, 17], [14, 18], [18, 19], [19, 20],[20,21],[1,18]]
# 调色板
pose_palette = np.array([[255, 128, 0], [255, 153, 51], [255, 178, 102], [230, 230, 0], [255, 153, 255],
                         [153, 204, 255], [255, 102, 255], [255, 51, 255], [102, 178, 255], [51, 153, 255],
                         [255, 153, 153], [255, 102, 102], [255, 51, 51], [153, 255, 153], [102, 255, 102],
                         [51, 255, 51], [0, 255, 0], [0, 0, 255], [255, 0, 0], [255, 255, 255]], dtype=np.uint8)
# 关键点颜色（21个关键点对应颜色，索引匹配）
kpt_color = pose_palette[[0, 16, 16, 16, 16, 0, 16, 16, 16, 0, 16, 16, 16, 0, 16, 16, 16, 0, 16, 16, 16]]
# 骨架颜色（21条骨架对应颜色，索引匹配）
limb_color = pose_palette[[8, 8, 8, 8, 0, 13, 13, 13, 0, 10, 10, 10, 0, 2, 2, 2, 0, 7, 7, 7, 0]]

if __name__ == "__main__":
    # 修正：模型路径加r前缀，避免转义错误
    model = YOLO(r"D:\SCU\ZNB\SLR\hagrid-Hagrid_v1\dataset\runs\pose\train3\weights\best.pt")

    # 测试图片路径（已加r前缀，正确）
    img_path = r"D:\SCU\ZNB\SLR\hagrid-Hagrid_v1\dataset\test_image\predict_test.jpg"
    img = cv2.imread(img_path)
    
    # 新增：图片读取失败的容错处理
    if img is None:
        raise FileNotFoundError(f"无法读取图片，请检查路径是否正确：{img_path}")

    # 模型推理
    results = model(img)[0]
    names = results.names
    boxes = results.boxes.data.tolist()

    # 获取关键点（转换为numpy数组）
    keypoints = results.keypoints.cpu().numpy()

    # 绘制关键点和骨架
    for keypoint in keypoints.data:
        # 绘制关键点
        for i, (x, y) in enumerate(keypoint):
            color_k = [int(c) for c in kpt_color[i]]
            if x != 0 and y != 0:
                cv2.circle(img, (int(x), int(y)), 5, color_k, -1, lineType=cv2.LINE_AA)
        # 绘制骨架
        for i, sk in enumerate(skeleton):
            pos1 = (int(keypoint[sk[0] - 1, 0]), int(keypoint[sk[0] - 1, 1]))
            pos2 = (int(keypoint[sk[1] - 1, 0]), int(keypoint[sk[1] - 1, 1]))
            # 跳过无效的关键点
            if pos1[0] == 0 or pos1[1] == 0 or pos2[0] == 0 or pos2[1] == 0:
                continue
            cv2.line(img, pos1, pos2, [int(c) for c in limb_color[i]], thickness=2, lineType=cv2.LINE_AA)

    # 绘制检测框和标签
    for obj in boxes:
        left, top, right, bottom = int(obj[0]), int(obj[1]), int(obj[2]), int(obj[3])
        confidence = obj[4]
        label = int(obj[5])
        color = random_color(random.randint(1, 100))
        # 绘制检测框
        cv2.rectangle(img, (left, top), (right, bottom), color, thickness=2, lineType=cv2.LINE_AA)
        # 绘制标签背景
        caption = f"{names[label]} {confidence:.2f}"
        w, h = cv2.getTextSize(caption, 0, 1, 2)[0]
        cv2.rectangle(img, (left - 3, top - 33), (left + w + 10, top), color, -1)
        # 绘制标签文字
        cv2.putText(img, caption, (left, top - 5), 0, 1, (0, 0, 0), 2, 16)

    # 保存结果图片（会保存在当前Python文件的同级目录）
    cv2.imwrite("predict-pose.jpg", img)
    print("结果图片已保存为：predict-pose.jpg")
    print("save done")