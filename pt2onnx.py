from ultralytics import YOLO

if __name__ == "__main__":
    # 加载训练好的PT模型（绝对路径，加r避免转义）
    model = YOLO(r"D:\SCU\ZNB\SLR\hagrid-Hagrid_v1\dataset\runs\pose\train3\weights\best.pt")
    
    # 导出ONNX模型
    # format='onnx'：指定导出格式为ONNX
    # imgsz=640：输入图片尺寸（与训练时一致）
    # opset=17：指定opset版本（解决版本兼容问题）
    # simplify=True：简化ONNX模型（可选）
    model.export(
        format='onnx',
        imgsz=640,
        opset=17,
        simplify=True
    )
    print("ONNX模型导出成功！模型保存在PT模型同目录下（best.onnx）")