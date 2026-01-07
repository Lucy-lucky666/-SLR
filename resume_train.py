from ultralytics import YOLO

# 1. 加载本地断点模型（强制跳过yolo11n-pose的默认下载）
model = YOLO(r"D:\SCU\ZNB\SLR\hagrid-Hagrid_v1\dataset\runs\pose\train\weights\last.pt")

# 2. 续训配置（核心：指定data为你的pose.yaml）
results = model.train(
    resume=True,  # 开启断点续训
    device=0,     # 使用GPU 0
    data=r"D:\SCU\ZNB\SLR\hagrid-Hagrid_v1\dataset\pose.yaml",  # 你的自定义数据集配置
    project=r"D:\SCU\ZNB\SLR\hagrid-Hagrid_v1\dataset",
    name="runs/pose/train",
    epochs=100,   # 总轮次与上次一致
    batch=1,      # 保持与上次训练一致的batch大小
    single_cls=True  # 确保单类别（手部）训练，与你的数据集匹配
)